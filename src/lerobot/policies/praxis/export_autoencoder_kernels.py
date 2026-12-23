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

"""The norm and SiLU steps and the patch averages of Praxis-1's autoencoder as TensorRT plugins, for its export.

The encoder normalizes each convolution output over its channels (`RMSNorm`), then applies SiLU. Written in
PyTorch, TensorRT runs each such step as about five kernels: two casts to float32, a reduction over the channel
axis, the norm and SiLU, and a cast back, each of which also changes the layout. The patch averages of the
encoder's shortcuts (`AvgDown3D`) copy the clip into a patch-major layout first. Together these steps can take
longer than the encoder's convolutions. As plugins each step is one kernel, which reads and writes the layout of
TensorRT's convolutions, so TensorRT copies nothing between them.

Importing this module registers the operators `lerobot_praxis::autoencoder_norm_silu` and
`lerobot_praxis::autoencoder_add_avg_down` if CUDA is available and the installed Torch-TensorRT makes TensorRT
plugins of Triton kernels (`torch_tensorrt.kernels.triton_op`). `KERNELS` then holds the kernels that call them, by
their fields of `praxis_core.layers.ExportKernels`, and is empty otherwise. A part that traces them names this module
in its `operator_modules`, so that the compile step registers the operators before it loads the program.

The operators' PyTorch sides compute what the encoder's modules compute, so the export's checks run the same
values. The encoder's convolutions run in float16 (its autocast), so its activations, and the operators'
inputs and outputs, are float16.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from .export_triton import _triton_op
from .praxis_core.vae import AvgDown3D

# The channels and positions of the kernels' tiles, the fastest of those measured for the norm on one GPU. The kernels
# take whole blocks of channels, as the encoder's 160, 320 and 640 are.
BLOCK_C, BLOCK_S = 32, 32


def norm_silu_reference(x: Tensor, gamma: Tensor) -> Tensor:
    """``silu(RMSNorm(x))`` of a float16 ``(B, C, T, H, W)`` clip, for the norm's float32 ``(C,)`` ``gamma``.

    The norm plugin's PyTorch side. It computes in float32, as the encoder does under its autocast, and rounds to
    float16, the dtype the convolution after it reads.
    """
    y = F.normalize(x.float(), dim=1) * x.shape[1] ** 0.5 * gamma.view(-1, 1, 1, 1) + 0.0
    return F.silu(y).to(torch.float16)


def add_avg_down_reference(main: Tensor, x: Tensor) -> Tensor:
    """``main`` plus the encoder's ``AvgDown3D`` of the ``(B, C, T, H, W)`` clip ``x`` with 2x2 spatial patches. The
    averaging plugin's PyTorch side.

    The plugin adds the average itself, so its output has the shape of an input: Torch-TensorRT 2.15.0 cannot pass a
    division of shapes to TensorRT.
    """
    return main + AvgDown3D(x.shape[1], main.shape[1], main.shape[1] // x.shape[1], 2)(x)


def _register() -> dict[str, Callable]:
    triton_op = _triton_op()
    # The operators' PyTorch sides run only on CUDA.
    if triton_op is None or not torch.cuda.is_available():
        return {}
    import tensorrt.plugin as trtp
    import triton
    import triton.language as tl

    @triton.jit
    def norm_silu_kernel(x, gamma, positions, blocks, out, BLOCK_C: tl.constexpr, BLOCK_S: tl.constexpr):  # noqa: N803
        # One program normalizes BLOCK_S positions over all channels, `blocks` times BLOCK_C: in the layout of
        # TensorRT's convolutions the channels of a position are contiguous.
        position = tl.program_id(0) * BLOCK_S + tl.arange(0, BLOCK_S)
        inside = (position < positions)[:, None]
        offset = position[:, None].to(tl.int64) * blocks * BLOCK_C + tl.arange(0, BLOCK_C)[None, :]
        squares = tl.zeros([BLOCK_S], tl.float32)
        for block in range(0, blocks):
            value = tl.load(x + offset + block * BLOCK_C, mask=inside, other=0.0).to(tl.float32)
            squares += tl.sum(value * value, axis=1)
        norm = tl.maximum(tl.sqrt_rn(squares), 1e-12)
        scale = tl.sqrt_rn((blocks * BLOCK_C).to(tl.float32))
        for block in range(0, blocks):
            value = tl.load(x + offset + block * BLOCK_C, mask=inside, other=0.0).to(tl.float32)
            g = tl.load(gamma + block * BLOCK_C + tl.arange(0, BLOCK_C))
            y = tl.div_rn(value, norm[:, None]) * scale * g[None, :] + 0.0
            tl.store(out + offset + block * BLOCK_C, (y * tl.sigmoid(y)).to(tl.float16), mask=inside)

    def norm_silu_meta(x: Tensor, gamma: Tensor) -> Tensor:
        return torch.empty_like(x)

    def clip_positions(clip):
        shape = clip.shape_expr
        return shape[0] * shape[2] * shape[3] * shape[4]

    def clip_tiles(inputs, outputs):
        return ((clip_positions(inputs[0]) + BLOCK_S - 1) // BLOCK_S,)

    triton_op(
        "lerobot_praxis::autoencoder_norm_silu",
        norm_silu_kernel,
        {"x": "*fp16", "gamma": "*fp32", "positions": "i32", "blocks": "i32", "out": "*fp16"},
        {"BLOCK_C": BLOCK_C, "BLOCK_S": BLOCK_S},
        grid=clip_tiles,
        meta_fn=norm_silu_meta,
        extra_args_fn=lambda inputs, outputs: [clip_positions(inputs[0]), inputs[0].shape_expr[1] // BLOCK_C],
        eager_fn=norm_silu_reference,
        num_warps=8,
        num_stages=2,
    )

    @triton.jit
    def add_avg_down_kernel(
        main,
        x,
        positions,
        clip_frames,
        height,
        width,
        taps,
        blocks,
        out,
        BLOCK_C: tl.constexpr,  # noqa: N803
        BLOCK_S: tl.constexpr,  # noqa: N803
    ):
        # Output channel c * taps + tap averages channel c over the position's 2x2 patch in frame `tap` of its `taps`
        # frames of the clip `x`, which is padded in front to a multiple of `taps`.
        position = tl.program_id(0) * BLOCK_S + tl.arange(0, BLOCK_S)
        inside = (position < positions)[:, None]
        w = (position % width)[:, None]
        h = (position // width % height)[:, None]
        t = (position // width // height)[:, None]
        frames = (clip_frames + taps - 1) // taps
        channels = blocks * BLOCK_C // taps
        row = position[:, None].to(tl.int64) * blocks * BLOCK_C
        for block in range(0, blocks):
            channel = (block * BLOCK_C + tl.arange(0, BLOCK_C))[None, :]
            frame = t % frames * taps + channel % taps - (frames * taps - clip_frames)
            in_clip = inside & (frame >= 0)
            corner = ((t // frames * clip_frames + frame) * height + h) * 4 * width + 2 * w
            left = x + corner.to(tl.int64) * channels + channel // taps
            total = tl.load(left, mask=in_clip, other=0.0).to(tl.float32)
            total += tl.load(left + channels, mask=in_clip, other=0.0).to(tl.float32)
            left += 2 * width * channels
            total += tl.load(left, mask=in_clip, other=0.0).to(tl.float32)
            total += tl.load(left + channels, mask=in_clip, other=0.0).to(tl.float32)
            value = tl.load(main + row + channel, mask=inside, other=0.0).to(tl.float32) + total * 0.25
            tl.store(out + row + channel, value.to(tl.float16), mask=inside)

    def add_avg_down_meta(main: Tensor, x: Tensor) -> Tensor:
        return torch.empty_like(main)

    def add_avg_down_extras(inputs, outputs):
        main, x = inputs
        _, channels, _, height, width = main.shape_expr
        taps = channels // x.shape_expr[1]
        return [clip_positions(main), x.shape_expr[2], height, width, taps, channels // BLOCK_C]

    triton_op(
        "lerobot_praxis::autoencoder_add_avg_down",
        add_avg_down_kernel,
        {
            "main": "*fp16",
            "x": "*fp16",
            "positions": "i32",
            "clip_frames": "i32",
            "height": "i32",
            "width": "i32",
            "taps": "i32",
            "blocks": "i32",
            "out": "*fp16",
        },
        {"BLOCK_C": BLOCK_C, "BLOCK_S": BLOCK_S},
        grid=clip_tiles,
        meta_fn=add_avg_down_meta,
        extra_args_fn=add_avg_down_extras,
        eager_fn=add_avg_down_reference,
        num_warps=8,
        num_stages=1,
    )

    # DHWC8 is the layout of TensorRT's 3D convolutions in float16. TensorRT gives a plugin that names none the plain one.
    @trtp.autotune("lerobot_praxis::autoencoder_norm_silu")
    def norm_silu_layout(x, gamma, outputs):
        return [trtp.AutoTuneCombination("FP16, FP32, FP16", "DHWC8, LINEAR, DHWC8")]

    @trtp.autotune("lerobot_praxis::autoencoder_add_avg_down")
    def add_avg_down_layout(main, x, outputs):
        return [trtp.AutoTuneCombination("FP16, FP16, FP16", "DHWC8")]

    def norm_silu(x: Tensor, gamma: Tensor) -> Tensor:
        return torch.ops.lerobot_praxis.autoencoder_norm_silu(x.to(torch.float16), gamma.reshape(-1).float())

    def add_avg_down(main: Tensor, x: Tensor) -> Tensor:
        return torch.ops.lerobot_praxis.autoencoder_add_avg_down(main.to(torch.float16), x.to(torch.float16))

    return {"norm_silu": norm_silu, "add_avg_down": add_avg_down}


KERNELS = _register()
