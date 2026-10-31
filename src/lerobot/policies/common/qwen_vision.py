#!/usr/bin/env python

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

"""Shared pieces for running transformers Qwen-VL models under `torch.export` on a fixed image grid.

A Qwen-VL vision tower turns the image grid (`image_grid_thw`) into Python ints on every call, which `torch.export`
cannot trace. A robot's cameras keep their sizes, so what the tower derives from the grid can be computed once, in
eager mode. `FixedImageGrid` holds it, and the tower takes it by keyword instead of computing it.

```python
grid = FixedImageGrid.build(visual, batch["image_grid_thw"])
# `Predict` holds the policy; its forward calls policy.predict_action_chunk(batch, noise=noise, vision_grid=grid)
with torch.no_grad():
    program = torch.export.export(Predict(), (noise, *tensors), strict=False)
```

Decompose a program with `program.run_decompositions()` before you save or lower it.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Self

import torch
from torch import Tensor, nn

from lerobot.utils.import_utils import _transformers_available

if TYPE_CHECKING or _transformers_available:
    from transformers import PretrainedConfig
    from transformers.exporters.utils import precompute_export_inputs
else:
    PretrainedConfig = None
    precompute_export_inputs = None


@dataclass
class FixedImageGrid:
    """An image grid, and what a vision tower derives from it: `visual(pixel_values, None, **grid.tower_inputs)`.

    Nothing in it depends on the tower's weights, so it stays right when they change.
    """

    grid_thw: list[list[int]]
    tower_inputs: dict[str, Any]

    @classmethod
    def build(cls, visual: nn.Module, grid_thw: Tensor) -> Self:
        """Compute what `visual` derives from `grid_thw`; this reads the grid on the host."""
        inputs: dict[str, Any] = {"grid_thw": grid_thw}
        precompute_export_inputs(visual, inputs)
        del inputs["grid_thw"]
        return cls(
            grid_thw=grid_thw.tolist(),
            tower_inputs={
                # The attention reads its chunk lengths back as Python ints, which `torch.export` cannot trace for a
                # tensor. A NumPy array gives them without a trace.
                name: value.cpu().numpy() if name.endswith("seqlens") else value.to(visual.device)
                for name, value in inputs.items()
                if value is not None
            },
        )

    def check(self, image_grid_thw: Tensor | None) -> None:
        """Refuse a batch whose images have other sizes than this grid. A program leaves the check out."""
        if image_grid_thw is None or torch.compiler.is_exporting():
            return
        if (given := image_grid_thw.tolist()) != self.grid_thw:
            raise ValueError(f"The vision grid is for images of {self.grid_thw}, but the batch has {given}.")


def qwen_image_rope_positions(
    input_ids: Tensor,
    attention_mask: Tensor | None,
    image_grid_thw: list[list[int]],
    config: PretrainedConfig,
) -> Tensor:
    """The 3D rope positions of Qwen-VL `get_rope_index` for still images, with tensor ops only.

    Text tokens count up by one. An image's tokens get `(start, start + row, start + col)` and move the
    next start by `max(rows, cols)`. Padding, which no token attends to, gets 0. `image_grid_thw` lists the
    (t, h, w) grid of every image in `input_ids`, in order, as Python ints, and `config` is the Qwen-VL config with
    the token ids and the vision config. Every image keeps its own grid, hidden by `attention_mask` or not. The
    positions equal eager code that drops the grids of hidden images, as long as the visible images stay apart:
    each after its own vision start token, or one visible image per sample.
    """
    spatial_merge_size = config.vision_config.spatial_merge_size
    device = input_ids.device
    valid = torch.ones_like(input_ids, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
    is_image = input_ids == config.image_token_id

    # Per image token, in batch order: its (t, h, w) offset inside the image, and how far the image
    # moves the text position, put on the image's last token so earlier tokens keep the image's start.
    offsets, advances = [], []
    for _, h, w in image_grid_thw:
        h, w = h // spatial_merge_size, w // spatial_merge_size
        rows = torch.arange(h, device=device).repeat_interleave(w)
        cols = torch.arange(w, device=device).repeat(h)
        offsets.append(torch.stack([torch.zeros_like(rows), rows, cols]))
        advance = torch.zeros(h * w, dtype=torch.long, device=device)
        advance[-1] = max(h, w)
        advances.append(advance)

    steps = torch.ones_like(input_ids).masked_scatter(is_image, torch.cat(advances)) * valid
    start = steps.cumsum(dim=1) - steps
    position_ids = torch.stack([start, start, start])
    image_offsets = torch.zeros_like(position_ids).masked_scatter(
        is_image.expand_as(position_ids), torch.cat(offsets, dim=1)
    )
    return (position_ids + image_offsets).masked_fill(~valid, 0)


def marked_token_positions(mask: Tensor, count: int) -> Tensor:
    """The positions of the first `count` True values in each row of `mask`, in order: `[B, count]`.

    The caller checks that every row holds `count` of them. Unlike `nonzero`, the result has a fixed shape under
    `torch.export`.
    """
    length = mask.shape[1]
    positions = torch.arange(length, device=mask.device)
    return torch.where(mask, positions, length).topk(count, dim=1, largest=False).indices
