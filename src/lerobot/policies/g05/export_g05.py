# SPDX-License-Identifier: LicenseRef-G0.5-Community-1.0
# Copyright (c) 2026 Galaxea
# Modified for LeRobot in 2026.

"""Export G0.5's System 1 flow head as a chain of programs: a prefix, a flow step run once per step, and the actions.

One action chunk runs as these programs, which pass their values to each other by name:

::

    prefix        the frame -> the keys and values of the backbone's full-attention layers over the prompt, and
                  the state that relative actions start from
    step x10      those keys and values, the noisy actions and a timestep -> the next noisy actions
    actions       the denoised chunk and that state -> the actions to play, in robot units

The prompt holds the task, the cameras' image tokens and a state token. Its token ids do not depend on the frame,
so the programs hold them, the attention masks and the rope positions as constants, and the bundle runs the task
it was exported for. The action expert reads only the cache of the backbone's full-attention layers, so the state
of its linear-attention (Gated DeltaNet) layers stays inside the prefix. The Qwen3.5 vision tower reads its image
grid on the host, which `torch.export` cannot trace, so the prefix runs it on the grid of the export's frames.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
from torch import Tensor

from lerobot.bundle import NOISE, ProgramRun
from lerobot.export import (
    BFLOAT16_STEPS_TOLERANCE,
    ActionChunkRecipe,
    ChunkActions,
    FrameBatch,
    Part,
    repeated_runs,
)
from lerobot.processor import PolicyProcessorPipeline, RenderRuntimeMessagesStep, RenderTrainingMessagesStep
from lerobot.utils.constants import ACTION, OBS_STATE
from lerobot.utils.import_utils import _transformers_available

from ..common.export_utils import PolicyPart
from ..common.qwen_vision import FixedImageGrid
from .modeling_g05 import G05NativeBackend, G05Policy
from .processor_g05 import G05RelativeJointActionsStep, G05TokenizerStep
from .tokenizer_g05 import (
    G05_INPUT_IDS,
    G05_LABELS,
    G05_SPLIT_INDEX,
    G05_TOKEN_TYPES,
    G05SequenceBatch,
    G05TokenType,
)

if TYPE_CHECKING or _transformers_available:
    from transformers import DynamicCache

MODEL = "backend.model"


def _autocast(device: torch.device, dtype: torch.dtype | None) -> torch.autocast:
    """The autocast `G05Policy` runs inference under: bfloat16 on a GPU for a bfloat16 policy."""
    return torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=dtype == torch.bfloat16 and device.type == "cuda"
    )


class G05Prefix(PolicyPart):
    """The frame in, the keys and values of the backbone's full-attention layers over the prompt out.

    It runs what `G05NativeBackend._prefill` runs, with the prompt's token ids, masks and positions held, and the
    vision tower on a fixed image grid. For relative actions it also returns the state they start from, which the
    preprocessor caches in the checkpoint's joint frame.
    """

    def __init__(
        self,
        policy: G05Policy,
        batch: FrameBatch,
        sequence: dict[str, Tensor],
        grids: dict[str, FixedImageGrid],
    ):
        super().__init__(policy, (f"{MODEL}.vision_tower", f"{MODEL}.vlm", f"{MODEL}.proprio_embedder"))
        self.batch = batch
        self.relative = [s for s in batch.preprocessor.get_steps(G05RelativeJointActionsStep) if s.enabled]
        self.cameras = list(policy.config.camera_order)
        self.grids = grids
        self.device = policy.config.device
        self.dtype = policy.config.dtype
        self.full_layers = [
            i
            for i, kind in enumerate(policy.backend.model.vlm.config.layer_types)
            if kind == "full_attention"
        ]
        for name, value in sequence.items():
            self.register_buffer(name, value)

    def forward(self, *frame: Tensor) -> tuple[Tensor, ...]:
        batch = self.batch(*frame)
        model = self.policy.backend.model
        with _autocast(torch.device(self.device), self.dtype):
            images = torch.cat(
                [self.encode_camera(batch[camera], self.grids[camera]) for camera in self.cameras], 1
            )
            text = model.vlm.embed(self.input_ids).to(images.dtype)
            embeddings = torch.where(self.image_mask, images[:, self.image_rows], text)
            proprio = model.proprio_embedder(batch[OBS_STATE][:, None]).to(embeddings.dtype)
            embeddings = torch.where(self.state_mask, proprio[:, self.state_rows], embeddings)
            _, cache = model.vlm(
                embeddings,
                full_attention_mask=self.full_mask,
                linear_attention_mask=self.linear_mask,
                position_ids=self.positions,
            )
        return (
            *(tensor for i in self.full_layers for tensor in (cache.layers[i].keys, cache.layers[i].values)),
            *(cast(Tensor, step.get_cached_state())[0] for step in self.relative),
        )

    def encode_camera(self, image: Tensor, grid: FixedImageGrid) -> Tensor:
        """`G05NativeBackend._encode_camera_transformers` for one frame, on the tower's fixed grid."""
        tower = self.policy.backend.model.vision_tower
        config = tower.config
        patches = G05NativeBackend._patchify(
            image, int(config.patch_size), int(config.temporal_patch_size), int(config.spatial_merge_size)
        )
        features = tower(patches, None, **grid.tower_inputs).pooler_output
        return features.reshape(image.shape[0], -1, features.shape[-1])


class G05Step(PolicyPart):
    """One Euler step of `G05NativeBackend._infer_flow`: the prefix's keys and values, the noisy actions and the
    timestep in, the next noisy actions out."""

    def __init__(self, policy: G05Policy, sequence: dict[str, Tensor], dim_mask: Tensor | None, delta: float):
        super().__init__(policy, (f"{MODEL}.action_expert",))
        self.device = policy.config.device
        self.dtype = policy.config.dtype
        self.delta = delta
        vlm_config = policy.backend.model.vlm.config
        self.vlm_config = vlm_config
        self.full_layers = [i for i, kind in enumerate(vlm_config.layer_types) if kind == "full_attention"]
        self.register_buffer("token_types", sequence["token_types"])
        self.register_buffer("positions", sequence["positions"])
        self.register_buffer("dim_mask", dim_mask)

    def forward(self, *inputs: Tensor) -> Tensor:
        *cache, x_t, timestep = inputs
        vlm_cache = DynamicCache(config=self.vlm_config)
        for i, keys, values in zip(self.full_layers, cache[::2], cache[1::2], strict=True):
            vlm_cache.layers[i].update(keys, values)
        actions = x_t[None]
        if self.dim_mask is not None:
            # The policy zeroes the padded dimensions of its noise, and again after each step. No action reads them.
            actions = actions.masked_fill(self.dim_mask, 0)
        with _autocast(torch.device(self.device), self.dtype):
            velocity = self.policy.backend._velocity(
                actions, timestep, vlm_cache=vlm_cache, token_types=self.token_types, positions=self.positions
            )
        return (actions - self.delta * velocity)[0]


class G05ExportRecipe(ActionChunkRecipe):
    """G0.5's System 1 flow head as a chain of programs: see this module's documentation."""

    # The flow head runs ten denoising steps by default.
    bfloat16_tolerance = BFLOAT16_STEPS_TOLERANCE

    def execution_steps(self) -> int:
        config = self.policy.config
        if config.runtime_system != "system1" or config.action_head != "flow":
            raise ValueError(
                "G0.5 exports its System 1 flow head only: use a checkpoint with runtime_system=system1 and "
                f"action_head=flow, not {config.runtime_system} and {config.action_head}."
            )
        return super().execution_steps()

    def program_preprocessor(self) -> PolicyProcessorPipeline:
        """The preprocessor without the steps that write the prompt and tokenize it, which the programs hold."""
        text_steps = (RenderRuntimeMessagesStep, RenderTrainingMessagesStep, G05TokenizerStep)
        steps = [step for step in self.preprocessor.steps if not isinstance(step, text_steps)]
        return replace(self.preprocessor, steps=steps)

    def parts(self) -> Iterator[Part]:
        """The chain's parts, in the order they run."""
        policy = cast(G05Policy, self.policy)
        sequence, dim_mask, grids = self._prompt()
        prefix = G05Prefix(policy, self.frame_batch(self.program_preprocessor()), sequence, grids)
        cache_names = [f"past_{kind}_{i}" for i in prefix.full_layers for kind in ("key", "value")]
        state_names = ["anchor"] if prefix.relative else []
        steps = int(policy.backend.model_config["fm"]["num_inference_steps"])
        # `_infer_flow` subtracts the step from the time in its dtype, float32 here, one step at a time.
        times = np.subtract.accumulate(np.array([1.0] + [1.0 / steps] * (steps - 1), np.float32))
        step_runs, constants = repeated_runs(
            "step",
            [*cache_names, "x", "timestep"],
            ["x"],
            [{"timestep": time[None]} for time in times],
            start={"x": NOISE},
        )
        modules = {
            "prefix": prefix,
            "step": G05Step(policy, sequence, dim_mask, 1.0 / steps),
            "actions": ChunkActions(self.postprocessor, self.execution_steps(), self._predicted_width),
        }
        runs = [
            ProgramRun("prefix", list(self.features), [*cache_names, *state_names]),
            *step_runs,
            ProgramRun("actions", ["x", *state_names], [ACTION]),
        ]
        # A part whose TensorRT build does not fit the free host memory is built as several engines, one after
        # another, so the parts export on an 8 GB Jetson. With memory to spare, nothing is split.
        options = {"executorch_tensorrt": {"enable_resource_partitioning": True}}
        for part in self.chain_parts(modules, runs, constants):
            yield part if part.name == "actions" else replace(part, compile_options=options)

    def _prompt(self) -> tuple[dict[str, Tensor], Tensor | None, dict[str, FixedImageGrid]]:
        """The prompt's token ids, masks and positions, the padded action dimensions and the cameras' grids."""
        backend = cast(G05Policy, self.policy).backend
        self.reset()
        with torch.no_grad():
            batch = self.preprocessor(self.observation(self.test_case().frame, self.task))
        input_ids, token_types = batch[G05_INPUT_IDS], batch[G05_TOKEN_TYPES]
        dim_mask = batch.get("action_dim_is_pad")
        dim_mask = dim_mask.bool().unsqueeze(1) if isinstance(dim_mask, Tensor) else None

        grids = {}
        patch = int(backend.model.vision_tower.config.patch_size)
        for camera, image in batch["pixel_values"].items():
            height, width = image.shape[-2:]
            grids[camera] = FixedImageGrid.build(
                backend.model.vision_tower, torch.tensor([[1, height // patch, width // patch]])
            )
        with torch.no_grad(), _autocast(self.device, self.policy.config.dtype):
            # The policy's own embedding records the grids its rope positions read.
            embeddings = backend._embed(
                _sequence_batch(batch),
                batch["pixel_values"],
                backend._proprio(list(batch["samples"]), self.device),
            )
            positions = backend._mrope_positions(token_types)
            full_mask, linear_mask = backend._causal_mask(token_types, embeddings.dtype)
        image_mask = token_types == G05TokenType.IMAGE
        state_mask = token_types == G05TokenType.PROPRIO
        sequence = {
            "input_ids": input_ids,
            "token_types": token_types,
            "positions": positions,
            "full_mask": full_mask,
            "linear_mask": linear_mask,
            "image_mask": image_mask[..., None],
            "state_mask": state_mask[..., None],
            # Which image token, and which state row, each position of the prompt takes, as `_embed` gathers them.
            "image_rows": (image_mask.long().cumsum(1) - 1).clamp(min=0)[0],
            "state_rows": (state_mask.long().cumsum(1) - 1).clamp(min=0)[0],
        }
        return sequence, dim_mask, grids


def _sequence_batch(batch: dict[str, Any]) -> G05SequenceBatch:
    """The token sequence of a preprocessed batch, as `G05NativeBackend.predict_action` reads it."""
    return G05SequenceBatch(
        input_ids=batch[G05_INPUT_IDS],
        labels=batch[G05_LABELS],
        token_types=batch[G05_TOKEN_TYPES],
        split_index=batch.get(G05_SPLIT_INDEX),
    )
