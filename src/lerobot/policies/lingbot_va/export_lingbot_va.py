# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Export LingBot-VA as small programs that run its streaming inference, chunk after chunk.

LingBot-VA predicts a chunk of video latents, then a chunk of actions, with one dual-stream transformer. It keeps
what it saw since the episode began: a KV cache of the latest chunks' observed latents and executed actions, up to
its attention window, the causal cache of its streaming video encoder (VAE), the first chunk's latent, and the
frame index of the next chunk. The bundle keeps them too: the runs of a chunk write them, and the engine carries
them to the next chunk (`RunPlan.carry`). The camera frames the robot sent since the last chunk come from the
bundle's history (`RunPlan.history`), and the two noises the policy draws for a chunk are one flat noise input.

One chunk runs as these programs, which pass their values to each other by name:

::

    encode_next                      encode the frames seen since the last chunk
    slots_video, video_in, video_blocks, write_video        write the observed latents into the KV cache
    slots_action, action_in, action_blocks, write_action    write the executed actions into the KV cache
    advance, start                   the next frame index; the noise -> the starting video latents and actions
    slots_video, (video_in, video_blocks, video_out) x steps, video_in, video_blocks, write_video
                                     denoise the video
    slots_action, (action_in, action_blocks, action_out) x steps, action_in, action_blocks, write_action
                                     denoise the actions
    actions                          the actions in robot units, and the executed actions for the next chunk

The first chunk after a reset encodes the current frame instead, conditions its first frame on it and starts from
an empty cache (`empty_cache`) and the keys and values of the task's text (`text`), which every pass reads; the
second encodes the frames seen since and puts that first latent before them (`first_runs`).
Each stream has a program of its own for the transformer's blocks, since a pass of the actions has far fewer tokens
than one of the video. Both hold the blocks' weights, unless `--weights_as_inputs` has them read one copy. The cache
is static, a ring of the last chunks: the frame index says which slots hold a key and which ones a pass takes, as
the policy's own cache takes and frees them.
"""

from __future__ import annotations

import contextlib
import copy
import functools
import math
from collections.abc import Iterator
from itertools import batched, chain
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from einops import rearrange
from torch import Tensor, nn

from lerobot.bundle import NOISE, ProgramRun
from lerobot.export import (
    FrameBatch,
    Part,
    ProgramCheck,
    RunPlan,
    StatefulChunkRecipe,
    in_float32,
    preprocessor_renames,
    split_draws,
)
from lerobot.processor import PolicyProcessorPipeline
from lerobot.utils.constants import ACTION

from ..common.export_utils import PolicyPart
from .utils import (
    _vae_patchify,
    data_seq_to_patch,
    get_mesh_id,
)

if TYPE_CHECKING:
    from lerobot.export import ExportConfig

    from .modeling_lingbot_va import LingBotVAPolicy
    from .utils import WanAttention, WanRotaryPosEmbed, WanTransformer3DModel

# The Wan2.2 VAE encodes 4 camera frames into one latent frame.
VAE_FRAMES = 4

VALID = "kv_valid"
FRAME_START = "frame_start"
VAE_CACHE = "vae_cache"
FIRST_LATENT = "first_latent"
EXECUTED = "executed"
FIRST, LATER = "first", "later"


class _Encode(nn.Module):
    """Some of the camera frames the robot sent in; their normalized video latents and the encoder's cache out.

    It does what the policy's `_encode_frames` does with its streaming VAE, with the causal cache of the encoder as
    an input and an output instead of a list the VAE keeps, packed in one tensor. The first call after a reset
    starts from no cache and keeps one frame where the later calls keep two; the frame it lacks is zeros, which is
    what the causal convolutions pad with, so every later call takes a cache of the same shape.

    Args:
        policy (`LingBotVAPolicy`):
            The policy, with its frozen VAE loaded.
        batch (`FrameBatch`):
            The policy's batch of one frame of the robot's cameras, in the policy's order.
        frames (`list[int]`):
            Which of each camera's last frames to encode.
        cache_shapes (`list[torch.Size]`):
            The shape of each entry of the encoder's cache after a call that is not the first.
        first (`bool`):
            Whether this is the first call after a reset, which takes no cache.
        first_latent (`bool`):
            Whether to put the first chunk's latent before the latents, as the second chunk does.
    """

    def __init__(
        self,
        policy: LingBotVAPolicy,
        batch: FrameBatch,
        frames: list[int],
        cache_shapes: list[torch.Size],
        first: bool,
        first_latent: bool,
    ):
        super().__init__()
        vae = policy._vae
        self.encoder = vae.encoder
        self.quant_conv = vae.quant_conv
        self.patch_size = getattr(vae.config, "patch_size", None)
        self.entries = len(policy._streaming_vae.feat_cache)
        self.camera_frame = policy._camera_frame
        self.normalize = policy._normalize_vae_latent
        self.keys = list(policy.config.obs_cam_keys)
        self.batch = batch
        self.frames = frames
        self.cache_shapes = cache_shapes
        self.first = first
        self.first_latent = first_latent

    def forward(self, *inputs: Tensor) -> tuple[Tensor, Tensor]:
        histories, rest = inputs[: len(self.keys)], list(inputs[len(self.keys) :])
        cache: list[Tensor | None] = [None] * self.entries
        if not self.first:
            sizes = [math.prod(shape) for shape in self.cache_shapes]
            cache[: len(sizes)] = [
                part.view(shape)
                for part, shape in zip(rest.pop(0).split(sizes), self.cache_shapes, strict=True)
            ]
        per_camera: list[list[Tensor]] = [[] for _ in self.keys]
        for index in self.frames:
            # Each frame goes through the preprocessor as its own control tick did.
            batch = self.batch(*(history[index] for history in histories))
            for frames, key in zip(per_camera, self.keys, strict=True):
                frames.append(self.camera_frame(batch, key))
        videos = torch.cat([torch.cat(frames, dim=2) for frames in per_camera], dim=0)
        if self.patch_size is not None:
            videos = _vae_patchify(videos, self.patch_size)
        encoded = self.quant_conv(self.encoder(videos, feat_cache=cache, feat_idx=[0]))
        latents = self.normalize(encoded)
        latents = torch.cat(latents.split(1, dim=0), dim=-1)
        if self.first_latent:
            latents = torch.cat([rest.pop(0), latents], dim=2)
        entries = [entry for entry in cache if entry is not None]
        packed = torch.cat(
            [
                F.pad(entry, (0, 0, 0, 0, shape[2] - entry.shape[2], 0)).flatten()
                for entry, shape in zip(entries, self.cache_shapes, strict=True)
            ]
        )
        return latents, packed


class _EmptyCache(nn.Module):
    """Every block's keys, then its values, in the KV cache after a reset, and the frame index of the first chunk, 0."""

    def __init__(self, tensors: int, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device):
        super().__init__()
        self.tensors = tensors
        self.shape = shape
        self.dtype = dtype
        self.device = device

    def forward(self) -> tuple[Tensor, ...]:
        # Zeros, not empty memory: the blocks attend over every slot and mask out the free ones, and a NaN in empty
        # memory would leak through the mask.
        cache = [torch.zeros(self.shape, dtype=self.dtype, device=self.device) for _ in range(self.tensors)]
        return *cache, torch.zeros(1, dtype=torch.int64, device=self.device)


class _Text(nn.Module):
    """Every block's keys, then its values, of the task's text, which are fixed with the task.

    The blocks take them as inputs: TensorRT computes attention over a constant key wrong in bfloat16, so Torch-TensorRT
    gives it to PyTorch, which would cut the program in every block.
    """

    def __init__(self, transformer: WanTransformer3DModel, text: Tensor):
        super().__init__()
        with torch.no_grad():
            pairs = [block.attn2.project(text, text, text, None)[1:] for block in transformer.blocks]
        for i, tensor in enumerate(chain(*zip(*pairs, strict=True))):
            # Not persistent, so that `--weights_as_inputs` keeps them in the program: as inputs they would only pass
            # through it and stay on the host, and every pass of the blocks would copy them to the GPU.
            self.register_buffer(f"text_{i}", tensor.transpose(1, 2).contiguous(), persistent=False)

    def forward(self) -> tuple[Tensor, ...]:
        return tuple(text.clone() for text in self.buffers())


class _Advance(nn.Module):
    """The frame index of the chunk after the one the KV cache just observed."""

    def __init__(self, frames: int):
        super().__init__()
        self.frames = frames

    def forward(self, frame_start: Tensor) -> Tensor:
        return frame_start + self.frames


class _Start(nn.Module):
    """The flat noise in; the starting video latents and actions, in the model's dtype, out."""

    def __init__(self, shapes: list[tuple[int, ...]], dtype: torch.dtype):
        super().__init__()
        self.shapes = shapes
        self.dtype = dtype

    def forward(self, noise: Tensor) -> tuple[Tensor, ...]:
        return tuple(draw.to(self.dtype) for draw in split_draws(noise, self.shapes))


class _Slots(nn.Module):
    """The slots of the KV cache that the keys of one pass take, and the slots the pass attends to.

    `WanAttention.allocate_slots` takes the slots of the oldest keys, a chunk's video before its actions, so the
    cache is a ring of `chunks` chunks, each its video tokens and then its actions: a chunk takes the place of the
    one `chunks` before it. While it denoises its video, that chunk's actions are still there.
    """

    def __init__(self, chunks: int, video_tokens: int, action_tokens: int, frames: int, video: bool):
        super().__init__()
        self.chunks, self.frames, self.video = chunks, frames, video
        self.size = video_tokens + action_tokens
        index = torch.arange(chunks * self.size)
        self.register_buffer("place", index // self.size, persistent=False)
        self.register_buffer("is_video", index % self.size < video_tokens, persistent=False)
        tokens = torch.arange(self.size)
        tokens = tokens[:video_tokens] if video else tokens[video_tokens:]
        self.register_buffer("tokens", tokens, persistent=False)

    def forward(self, frame_start: Tensor, predicted: Tensor) -> tuple[Tensor, Tensor]:
        chunk = frame_start // self.frames
        place = chunk % self.chunks
        written = self.place < chunk
        own = written & ~self.is_video & predicted if self.video else self.is_video
        return torch.where(self.place == place, own, written), place * self.size + self.tokens


class _Write(nn.Module):
    """Writes a pass's keys and values of every block into the slots of its KV cache, as `update_cache` does."""

    def forward(self, slots: Tensor, *tensors: Tensor) -> tuple[Tensor, ...]:
        cache, written = batched(tensors, len(tensors) // 2)
        return tuple(x.index_copy(1, slots, new) for x, new in zip(cache, written, strict=True))


def _rotary(rope: WanRotaryPosEmbed, grid: Tensor) -> Tensor:
    """`rope` at the `[3, length]` positions of `grid`, as cosines and sines.

    The angles are computed in float32, not in the policy's float64, which TensorRT does not have: PyTorch and the
    compiled program then round alike.
    """
    bases = (rope.f_freqs_base, rope.h_freqs_base, rope.w_freqs_base)
    angles = torch.cat([x[:, None] * base.to(x) for x, base in zip(grid.float(), bases, strict=True)], dim=-1)
    return torch.stack([angles.cos(), angles.sin()], dim=-1)[None, :, None]


def _euler_step(sample: Tensor, prediction: Tensor, step: Tensor) -> Tensor:
    """`FlowMatchScheduler.step`'s `sample + prediction * step`, rounded as PyTorch rounds it in the model's dtype.

    The policy's step is a float32 number on the CPU, which PyTorch multiplies in float32 before rounding the
    product to the sample's dtype; a step on the device would be rounded to that dtype first.
    """
    product = (prediction.float() * step).to(sample.dtype)
    return (sample.float() + product.float()).to(sample.dtype)


class _VideoIn(PolicyPart):
    """The video latents, the first chunk's latent, the condition flag, the frame index and the timesteps in; the
    tokens `video_blocks` takes out.

    It does what `WanTransformer3DModel.forward` does before its blocks, on the latents repeated for classifier-free
    guidance as `_repeat_input_for_cfg` repeats them. With the condition flag, the first frame is the first chunk's
    latent, as `_prepare_latent_input` sets it; the latents are returned as the step takes them. The text
    projection stays out of the program: `_Text` holds the text already projected.
    """

    def __init__(self, policy: LingBotVAPolicy, latent_shape: tuple[int, int, int], batch: int):
        embedder = "transformer.condition_embedder"
        super().__init__(
            policy,
            ("transformer.patch_embedding_mlp", f"{embedder}.time_embedder", f"{embedder}.time_proj"),
        )
        self.batch = batch
        frames, height, width = latent_shape
        self.height, self.width = height, width
        p = policy.transformer.patch_size
        self.register_buffer(
            "grid", get_mesh_id(frames // p[0], height // p[1], width // p[2], 0, 1, 0)[:3], persistent=False
        )
        self.register_buffer("frame_axis", torch.tensor([[1], [0], [0]]), persistent=False)

    def forward(
        self, sample: Tensor, first_latent: Tensor, condition: Tensor, frame_start: Tensor, timesteps: Tensor
    ) -> tuple[Tensor, ...]:
        conditioned = torch.cat([first_latent[:, :, 0:1].to(sample.dtype), sample[:, :, 1:]], dim=2)
        sample = torch.where(condition, conditioned, sample)
        transformer = self.policy.transformer
        hidden = transformer._input_embed(sample.repeat(self.batch, 1, 1, 1, 1))
        steps = timesteps[None].repeat(self.batch, 1)
        temb, time = transformer._time_embed(steps, self.height, self.width, hidden.dtype)
        return (
            hidden,
            time,
            temb,
            _rotary(transformer.rope, self.grid + self.frame_axis * frame_start),
            sample,
        )


class _ActionIn(PolicyPart):
    """The actions, the condition flag, the frame index and the timesteps in; the tokens `action_blocks` takes out.

    Like [`_VideoIn`] for the action stream. The unused action channels are zeros and, with the condition flag, so
    is the first frame, as `_prepare_latent_input` sets them; the actions are returned as the step takes them.
    """

    def __init__(self, policy: LingBotVAPolicy, keep: Tensor, action_shape: tuple[int, int], batch: int):
        embedder = "transformer.condition_embedder_action"
        super().__init__(
            policy, ("transformer.action_embedder", f"{embedder}.time_embedder", f"{embedder}.time_proj")
        )
        self.batch = batch
        frames, per_frame = action_shape
        self.per_frame = per_frame
        self.register_buffer("keep", keep, persistent=False)
        # One frame's grid holds the offsets of the actions inside a frame exactly. The frame index is added to them
        # as an integer, as get_mesh_id adds it, so the sum is rounded once.
        single = get_mesh_id(1, per_frame, 1, 1, 1, 0, action=True)
        self.register_buffer("frame", torch.arange(frames).repeat_interleave(per_frame), persistent=False)
        self.register_buffer("offset", single[0].repeat(frames), persistent=False)
        self.register_buffer("rest", single[1:3].repeat(1, frames), persistent=False)

    def forward(
        self, sample: Tensor, condition: Tensor, frame_start: Tensor, timesteps: Tensor
    ) -> tuple[Tensor, ...]:
        zeroed = torch.cat([torch.zeros_like(sample[:, :, 0:1]), sample[:, :, 1:]], dim=2)
        sample = torch.where(condition, zeroed, sample) * self.keep
        transformer = self.policy.transformer
        hidden = transformer._input_embed(sample.repeat(self.batch, 1, 1, 1, 1), "action")
        steps = timesteps[None].repeat(self.batch, 1)
        temb, time = transformer._time_embed(steps, self.per_frame, 1, hidden.dtype, action_mode=True)
        frame = (self.frame + frame_start).float() + self.offset
        return (
            hidden,
            time,
            temb,
            _rotary(transformer.rope, torch.cat([frame[None], self.rest])),
            sample,
        )


def _rotate(x: Tensor, rotary: Tensor) -> Tensor:
    """`WanAttention`'s rotary embedding from cosines and sines: many backends have no complex or float64 numbers."""
    real, imag = x.to(torch.float32).reshape(x.shape[0], x.shape[1], x.shape[2], -1, 2).unbind(-1)
    cos, sin = rotary.unbind(-1)
    return torch.stack([real * cos - imag * sin, real * sin + imag * cos], dim=-1).flatten(3).to(x.dtype)


class _Blocks(nn.Module):
    """Every transformer block over the tokens of one pass, which attend to the KV cache and to each other.

    The self-attention is each block's own `attn1` over the valid slots of the cache and the pass's tokens: the keys
    the policy's cache attends to once it has written them. The caches are every block's past keys, then the past
    values, then the keys and then the values of the text. The keys, then the values, of the pass's tokens in every
    block are returned, for a pass that writes them.
    """

    def __init__(self, transformer: WanTransformer3DModel):
        super().__init__()
        blocks = transformer.blocks
        # A copy of the module tree that shares every weight, without what a pass does not run: the layers that make the
        # text's keys and values, and the policy's own KV cache.
        memo: dict[int, Any] = {id(weight): weight for weight in blocks.parameters()}
        for block in blocks:
            text = block.attn2
            memo |= dict.fromkeys(map(id, (text.to_k, text.to_v, text.norm_k, block.attn1.attn_caches)))
        self.blocks = copy.deepcopy(blocks, memo)

    def forward(
        self,
        hidden: Tensor,
        time: Tensor,
        rotary: Tensor,
        valid: Tensor,
        *caches: Tensor,
    ) -> tuple[Tensor, ...]:
        mask = torch.cat([valid, valid.new_ones(hidden.shape[1])])[None, None, None]
        new_keys: list[Tensor] = []
        new_values: list[Tensor] = []
        per_block = zip(self.blocks, *batched(caches, len(self.blocks)), strict=True)
        for block, past_keys, past_values, text_keys, text_values in per_block:

            def self_attention(
                x: Tensor,
                attn: WanAttention = block.attn1,
                past_k: Tensor = past_keys,
                past_v: Tensor = past_values,
            ) -> Tensor:
                query, key, value = attn.project(x, x, x, None)
                query, key = _rotate(query, rotary), _rotate(key, rotary)
                new_keys.append(key)
                new_values.append(value)
                out = F.scaled_dot_product_attention(
                    query.transpose(1, 2),
                    torch.cat([past_k, key], dim=1).transpose(1, 2),
                    torch.cat([past_v, value], dim=1).transpose(1, 2),
                    attn_mask=mask,
                )
                return attn.output(out.transpose(1, 2), query)

            def cross_attention(
                x: Tensor,
                attn: WanAttention = block.attn2,
                key: Tensor = text_keys,
                value: Tensor = text_values,
            ) -> Tensor:
                query = attn.norm_q(attn.to_q(x)).to(x.dtype).unflatten(2, (attn.heads, -1))
                out = F.scaled_dot_product_attention(query.transpose(1, 2), key, value)
                return attn.output(out.transpose(1, 2), query)

            hidden = block.forward_with(hidden, time, self_attention, cross_attention)
        return hidden, *new_keys, *new_values


class _Head(nn.Module):
    """The transformer's output norm, modulated by the time embedding."""

    def __init__(self, transformer: WanTransformer3DModel):
        super().__init__()
        self.norm_out = transformer.norm_out
        self.scale_shift_table = transformer.scale_shift_table

    def forward(self, hidden: Tensor, temb: Tensor) -> Tensor:
        temb_scale_shift_table = self.scale_shift_table[None] + temb[:, :, None, ...]
        shift, scale = rearrange(temb_scale_shift_table, "b l n c -> b n l c").chunk(2, dim=1)
        shift = shift.squeeze(1)
        scale = scale.squeeze(1)
        return (self.norm_out(hidden.float()) * (1.0 + scale) + shift).type_as(hidden)


def _guide(prediction: Tensor, guidance_scale: float) -> Tensor:
    """The prediction with classifier-free guidance, the conditional one first, as `_infer` combines them."""
    if guidance_scale > 1:
        return prediction[1:] + guidance_scale * (prediction[:1] - prediction[1:])
    return prediction[:1]


class _VideoOut(nn.Module):
    """The blocks' output, the latents and the step in; the next latents out.

    They only go into the next `video_in`, which conditions their first frame again.
    """

    def __init__(
        self,
        transformer: WanTransformer3DModel,
        latent_shape: tuple[int, int, int],
        batch: int,
        guidance: float,
    ):
        super().__init__()
        self.head = _Head(transformer)
        self.proj_out = transformer.proj_out
        self.patch_size = transformer.patch_size
        self.latent_shape = latent_shape
        self.batch = batch
        self.guidance = guidance

    def forward(self, hidden: Tensor, temb: Tensor, sample: Tensor, step: Tensor) -> Tensor:
        hidden = self.proj_out(self.head(hidden, temb))
        hidden = rearrange(hidden, "b l (n c) -> b (l n) c", n=math.prod(self.patch_size))
        prediction = data_seq_to_patch(self.patch_size, hidden, *self.latent_shape, batch_size=self.batch)
        return _euler_step(sample, _guide(prediction, self.guidance), step)


class _ActionOut(nn.Module):
    """The blocks' output, the actions and the step in; the next actions out.

    They only go into the next `action_in`, which zeros their first frame again.
    """

    def __init__(self, transformer: WanTransformer3DModel, frames: int, guidance: float):
        super().__init__()
        self.head = _Head(transformer)
        self.action_proj_out = transformer.action_proj_out
        self.frames = frames
        self.guidance = guidance

    def forward(self, hidden: Tensor, temb: Tensor, sample: Tensor, step: Tensor) -> Tensor:
        hidden = self.action_proj_out(self.head(hidden, temb))
        prediction = rearrange(hidden, "b (f n) c -> b c f n 1", f=self.frames)
        return _euler_step(sample, _guide(prediction, self.guidance), step)


class _Actions(nn.Module):
    """The denoised actions in; the actions the robot plays, in robot units, and the executed actions out.

    The first chunk drops its first frame's actions, which its condition frame stands for, as `_predict_chunk` does.
    """

    def __init__(self, postprocessor: PolicyProcessorPipeline, used: list[int], first: bool):
        super().__init__()
        self.postprocessor = postprocessor
        self.register_buffer("used", torch.tensor(used), persistent=False)
        self.first = first

    def forward(self, executed: Tensor) -> tuple[Tensor, Tensor]:
        """The actions `action_in` returns, whose unused channels are zeros already."""
        actions = executed.index_select(1, self.used)
        if self.first:
            actions = actions[:, :, 1:]
        actions = actions.squeeze(-1).flatten(2).transpose(1, 2).contiguous().to(torch.float32)
        return self.postprocessor(actions)[0].float(), executed


class LingBotVAExportRecipe(StatefulChunkRecipe):
    """LingBot-VA as small programs that keep its caches between chunks: see this module's documentation.

    In bfloat16 and float16, each compiled program is also checked on its own (`ProgramCheck`).

    The test case ends before the KV cache is full, which by default takes 15 chunks. The sizes alone decide which
    slots a chunk takes, and a test plays a small cache past its first eviction.
    """

    # In bfloat16, each chunk's 20 video steps run classifier-free guidance at scale 5, and over 4 chunks eager PyTorch
    # with only another attention kernel or cuBLAS's reduced precision reductions moved the actions by up to 0.49,
    # about as much as a bundle whose encoders used a wrong attention head size (0.57). So each part is checked on
    # its own, and the test case only catches a bundle that runs them wrong: lost feedback, swapped keys and values
    # or a zeroed output moved the actions by 1.9.
    bfloat16_tolerance = 1.0
    # The same steps can amplify float32's rounding: another thread count moved eager PyTorch's actions by 2.8e-5 on
    # the test case and by 2.0e-2 on the other random inputs the parts are checked on, and added random rounding of
    # about XNNPACK's size by up to 5.7e-2 there. A stale token in the KV cache or swapped cameras moved them by
    # 0.16 or more. A 1% scale error in one of the 30 blocks can pass: 7.0e-2 and 9.1e-2 in two of them.
    float32_tolerance = 0.1
    policy: LingBotVAPolicy

    def __init__(
        self,
        policy: LingBotVAPolicy,
        preprocessor: PolicyProcessorPipeline,
        postprocessor: PolicyProcessorPipeline,
        cfg: ExportConfig,
    ) -> None:
        """Check that the policy can be exported this way, and make the test case."""
        config = policy.config
        if config.camera_layout != "width_concat":
            raise ValueError(
                f"LingBot-VA's {config.camera_layout!r} camera layout encodes its cameras with two streaming VAEs, "
                "which this export does not do; it exports the 'width_concat' layout."
            )
        if config.frame_chunk_size < 2:
            raise ValueError("LingBot-VA plays no action of its first chunk when frame_chunk_size is 1.")
        if config.action_per_frame % VAE_FRAMES:
            raise ValueError(
                f"LingBot-VA's export needs action_per_frame to be a multiple of {VAE_FRAMES}, the camera frames "
                f"its VAE encodes into one latent frame, not {config.action_per_frame}."
            )
        if config.video_exec_step == 0:
            raise ValueError(
                "With video_exec_step=0 LingBot-VA predicts no video, and its KV cache then frees only part of a "
                "chunk's keys, picked by an unstable sort, which the export cannot match."
            )
        self._frames = config.frame_chunk_size
        self._per_frame = config.action_per_frame
        self._stride = config.action_per_frame // VAE_FRAMES
        self._history_size = config.frame_chunk_size * config.action_per_frame
        super().__init__(policy, preprocessor, postprocessor, cfg)

    @functools.cached_property
    def _cameras(self) -> list[str]:
        renames = preprocessor_renames(self.preprocessor)
        names = {renames.get(name, name): name for name in self.features}
        return [names[key] for key in self.policy.config.obs_cam_keys]

    def _names(self, owner: str) -> list[str]:
        """The names of every block's keys, then of its values, of `owner`: the KV cache, a pass or the text.

        Each is a value of its own: TensorRT copies a stack of them before it slices it, and a program's own check
        then sees a mistake in one block.
        """
        return [
            f"{owner}_{kind}_{i}" for kind in ("keys", "values") for i in range(self.policy.config.num_layers)
        ]

    def execution_steps(self) -> int:
        # Nothing reads it here; it keeps the base from asking `chunk_inference_spec`, which refuses the history.
        return self.policy.config.chunk_size

    def _reads_task(self, frame: dict[str, np.ndarray]) -> bool:
        # The policy reads the task with its own text encoder, which the preprocessor does not show.
        return True

    def random_ticks(self) -> list[dict[str, np.ndarray]]:
        # The first chunk plays no action of its first frame.
        count = self.chunks * self._history_size - self._per_frame
        return [self.random_frame() for _ in range(count)]

    def parts(self) -> Iterator[Part]:
        """The parts, each with its own check in bfloat16 and float16."""
        half = next(self.policy.transformer.parameters()).dtype in (torch.bfloat16, torch.float16)
        for part in super().parts():
            if half:
                check = ProgramCheck.measure(
                    part.module, part.example_inputs, functools.partial(self._float32, part.module)
                )
                if part.name in ("video_blocks", "action_blocks"):
                    # Rounding can change one token of a pass far more than the others: a correct TensorRT program of a
                    # video pass moved a key by 1.05 of the largest one. So only the mean of each output is held to
                    # what rounding moves, which a wrong mask, rotation or cache changes too.
                    check.floor = [(1.0, mean) for _, mean in check.floor]
                part.check = check
            yield part

    @contextlib.contextmanager
    def _float32(self, module: nn.Module) -> Iterator[None]:
        """`module` in float32, with the camera frames the policy converts to its dtype in float32 too."""
        dtype = self.policy.dtype
        self.policy.dtype = torch.float32
        try:
            with in_float32(module):
                yield
        finally:
            self.policy.dtype = dtype

    def plan(self) -> RunPlan:
        """The runs of the first two chunks and of every later one, their constants, carry and camera history."""
        first, second, later = self._chunk_runs()
        return RunPlan(
            runs=later,
            first_runs=[first, second],
            carry=[*self._names("kv"), *self._names("text"), FRAME_START, VAE_CACHE, FIRST_LATENT, EXECUTED],
            constants=self._constants(),
            history=dict.fromkeys(self._cameras, self._history_size),
        )

    def modules(self) -> dict[str, nn.Module]:
        policy = self.policy
        config = policy.config
        transformer = policy.transformer
        dtype = next(transformer.parameters()).dtype
        latent_h, latent_w = policy._latent_hw
        latent_shape = (self._frames, latent_h, latent_w)
        batch = 2 if policy._use_cfg else 1
        p = config.patch_size
        video_tokens = (self._frames // p[0]) * (latent_h // p[1]) * (latent_w // p[2])
        action_tokens = self._frames * self._per_frame
        keep = torch.zeros(config.action_dim, dtype=dtype, device=self.device)
        keep[config.used_action_channel_ids] = 1
        keep = keep.view(1, -1, 1, 1, 1)
        heads, head_dim = config.num_attention_heads, config.attention_head_dim
        ring = (config.attn_window // 2, video_tokens, action_tokens)
        cache_shape = (batch, ring[0] * (video_tokens + action_tokens), heads, head_dim)
        cache_shapes = self._vae_cache_shapes()
        start = range(self._per_frame + self._stride - 1, self._history_size, self._stride)
        later = range(self._stride - 1, self._history_size, self._stride)
        encode = {
            "encode_first": ([self._history_size - 1], True, False),
            "encode_start": (list(start), False, True),
            "encode_next": (list(later), False, False),
        }
        batch_of = FrameBatch(self.preprocessor, self._cameras, self._visual, None)
        modules: dict[str, nn.Module] = {
            name: _Encode(policy, batch_of, frames, cache_shapes, first, first_latent)
            for name, (frames, first, first_latent) in encode.items()
        }
        modules.update(
            empty_cache=_EmptyCache(2 * len(transformer.blocks), cache_shape, dtype, self.device),
            text=_Text(transformer, self._text()),
            advance=_Advance(self._frames),
            start=_Start(self.draw_shapes, dtype),
            slots_video=_Slots(*ring, self._frames, video=True),
            slots_action=_Slots(*ring, self._frames, video=False),
            write_video=_Write(),
            write_action=_Write(),
            video_in=_VideoIn(policy, latent_shape, batch),
            action_in=_ActionIn(policy, keep, (self._frames, self._per_frame), batch),
            video_blocks=_Blocks(transformer),
            action_blocks=_Blocks(transformer),
            video_out=_VideoOut(transformer, latent_shape, batch, config.guidance_scale),
            action_out=_ActionOut(transformer, self._frames, config.action_guidance_scale),
            actions_first=_Actions(self.postprocessor, config.used_action_channel_ids, first=True),
            actions=_Actions(self.postprocessor, config.used_action_channel_ids, first=False),
        )
        # The policy's modules are there already; this moves the tables the parts made.
        return {name: module.to(self.device) for name, module in modules.items()}

    def _vae_cache_shapes(self) -> list[torch.Size]:
        """The shapes of the streaming VAE's cache after a call that is not the first, which later calls keep."""
        frame = self.random_frame()
        batch = self.preprocessor(self.observation(frame, self.task))
        observed = self.policy._extract_raw_obs(batch)
        vae = self.policy._streaming_vae
        vae.clear_cache()
        with torch.no_grad():
            self.policy._encode_frames([observed])
            self.policy._encode_frames([observed] * VAE_FRAMES)
        shapes = [entry.shape for entry in vae.feat_cache if entry is not None]
        vae.clear_cache()
        self.preprocessor.reset()
        return shapes

    def _text(self) -> Tensor:
        """The task's text embeddings as the blocks' cross-attention reads them.

        With classifier-free guidance, the negative prompt's follow them, as `_repeat_input_for_cfg` stacks them.
        """
        policy = self.policy
        dtype = next(policy.transformer.parameters()).dtype
        with torch.no_grad():
            prompt, negative = policy._encode_prompt(self.task)
            text = prompt.to(dtype) if negative is None else torch.cat([prompt.to(dtype), negative.to(dtype)])
            return policy.transformer.condition_embedder.text_embedder(text)

    def _schedules(self) -> dict[str, tuple[list[float], list[float]]]:
        """The timesteps of each stream's passes and the step of each pass but the last, as `_infer` runs them."""
        config = self.policy.config
        streams = {
            "video": (self.policy._scheduler, config.num_inference_steps, config.video_exec_step),
            "action": (self.policy._action_scheduler, config.action_num_inference_steps, -1),
        }
        schedules = {}
        for name, (scheduler, steps, exec_step) in streams.items():
            # `_infer` sets the policy's own schedulers' timesteps the same way at every chunk.
            scheduler.set_timesteps(steps)
            timesteps = F.pad(scheduler.timesteps, (0, 1), mode="constant", value=0)
            if exec_step != -1:
                timesteps = timesteps[:exec_step]
            one, zero = torch.ones(()), torch.zeros(())
            schedules[name] = (
                [float(t) for t in timesteps],
                [float(scheduler.step(one, t, zero)) for t in timesteps[:-1]],
            )
        return schedules

    def _constants(self) -> dict[str, np.ndarray]:
        constants = {
            FIRST: np.array([True]),
            LATER: np.array([False]),
            "predicted": np.array([True]),
            "observed": np.array([False]),
            "feedback_time": np.zeros(self._frames, np.float32),
        }
        for stream, (timesteps, steps) in self._schedules().items():
            for i, t in enumerate(timesteps):
                times: np.ndarray = np.full(self._frames, t, np.float32)
                constants[f"{stream}_time_{i}"] = times
                constants[f"{stream}_time_first_{i}"] = np.concatenate([[0.0], times[1:]]).astype(np.float32)
            for i, step in enumerate(steps):
                constants[f"{stream}_step_{i}"] = np.array([step], np.float32)
        return constants

    def _chunk_runs(self) -> tuple[list[ProgramRun], list[ProgramRun], list[ProgramRun]]:
        """The runs of the first chunk after a reset, of the second, and of every later one."""
        schedules = self._schedules()
        first = [
            ProgramRun("encode_first", list(self._cameras), [FIRST_LATENT, VAE_CACHE]),
            ProgramRun("empty_cache", [], [*self._names("kv"), FRAME_START]),
            ProgramRun("text", [], self._names("text")),
            *self._denoise(schedules, first=True),
            ProgramRun("actions_first", ["action_cond"], [ACTION, EXECUTED]),
        ]
        chunks = []
        for encode, encode_inputs in (
            ("encode_start", [*self._cameras, VAE_CACHE, FIRST_LATENT]),
            ("encode_next", [*self._cameras, VAE_CACHE]),
        ):
            chunks.append(
                [
                    ProgramRun(encode, encode_inputs, ["observed_latents", VAE_CACHE]),
                    *self._pass(
                        "video",
                        ["observed_latents", FIRST_LATENT, LATER, FRAME_START],
                        "feedback_time",
                        "observed",
                    ),
                    self._write("video"),
                    *self._pass(
                        "action",
                        [EXECUTED, LATER, FRAME_START],
                        "feedback_time",
                        "observed",
                    ),
                    self._write("action"),
                    ProgramRun("advance", [FRAME_START], [FRAME_START]),
                    *self._denoise(schedules, first=False),
                    ProgramRun("actions", ["action_cond"], [ACTION, EXECUTED]),
                ]
            )
        return first, chunks[0], chunks[1]

    def _pass(self, stream: str, inputs: list[str], time: str, kind: str) -> list[ProgramRun]:
        """The runs of one transformer pass of `stream`: take slots for its tokens, embed them, run the blocks."""
        return [
            ProgramRun(f"slots_{stream}", [FRAME_START, kind], [VALID, "slots"]),
            ProgramRun(
                f"{stream}_in",
                [*inputs, time],
                ["hidden", "time", "temb", "rotary", f"{stream}_cond"],
            ),
            ProgramRun(
                f"{stream}_blocks",
                ["hidden", "time", "rotary", VALID, *self._names("kv"), *self._names("text")],
                ["hidden_out", *self._names("pass")],
            ),
        ]

    def _write(self, stream: str) -> ProgramRun:
        cache = self._names("kv")
        return ProgramRun(f"write_{stream}", ["slots", *cache, *self._names("pass")], cache)

    def _denoise(
        self, schedules: dict[str, tuple[list[float], list[float]]], first: bool
    ) -> list[ProgramRun]:
        """The runs that start from the noise and denoise the video latents, then the actions."""
        condition = FIRST if first else LATER
        suffix = "_first" if first else ""
        runs = [ProgramRun("start", [NOISE], ["video_sample", "action_sample"])]
        for stream, extra in (
            ("video", [FIRST_LATENT, condition, FRAME_START]),
            ("action", [condition, FRAME_START]),
        ):
            timesteps, steps = schedules[stream]
            sample = f"{stream}_sample"
            for i in range(len(timesteps)):
                pass_runs = self._pass(stream, [sample, *extra], f"{stream}_time{suffix}_{i}", "predicted")
                # The slots are taken once per stream; every pass of it attends as if it wrote there.
                runs += pass_runs if i == 0 else pass_runs[1:]
                if i < len(steps):
                    out_inputs = ["hidden_out", "temb", f"{stream}_cond", f"{stream}_step_{i}"]
                    runs.append(ProgramRun(f"{stream}_out", out_inputs, [sample]))
            runs.append(self._write(stream))
        return runs
