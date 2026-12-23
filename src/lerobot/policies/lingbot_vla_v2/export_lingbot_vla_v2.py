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

"""Export LingBot-VLA v2 as one program, with its vision tower on the image grid of the export's frames.

The Qwen3-VL vision tower reads the image grid on the host, which `torch.export` cannot trace. With
`precompute_grid_thw`, the policy keeps what the tower derives from the grid of its first call, one of the checks before
the export.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from lerobot.export import ActionChunkRecipe

if TYPE_CHECKING:
    from lerobot.export import ExportConfig

    from .configuration_lingbot_vla_v2 import LingbotVLAV2Config


class LingbotVLAV2ExportRecipe(ActionChunkRecipe):
    """[`ActionChunkRecipe`] with LingBot-VLA v2's image grid kept from its first call."""

    # The router keeps the best experts of each token, and rounding to TF32 can keep others. It moved the actions of
    # lingbot_vla_v2_robotwin by 1.7e-2 on the median of 60 frames.
    tf32 = False
    # Another attention kernel moved lingbot_vla_v2_robotwin's float32 actions by 1.0e-4 in eager PyTorch.
    float32_tolerance = 1e-3

    @classmethod
    def load(cls, cfg: ExportConfig) -> LingbotVLAV2ExportRecipe:
        """The recipe, with `precompute_grid_thw` on."""
        cast("LingbotVLAV2Config", cfg.policy).precompute_grid_thw = True
        return cast(LingbotVLAV2ExportRecipe, super().load(cfg))
