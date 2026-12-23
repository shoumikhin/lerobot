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

"""The FLUX3 export recipe."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace

from lerobot.export import BFLOAT16_TOLERANCE, ActionChunkRecipe, Part


class Flux3ExportRecipe(ActionChunkRecipe):
    """[`ActionChunkRecipe`] with a tolerance for FLUX3's bfloat16 video encoder, and an option for TensorRT."""

    # FLUX3 encodes its cameras in bfloat16 whatever its dtype. Running only that encoder on a Mac's GPU instead of its
    # CPU moved a float32 policy's actions by 2.3e-2 in eager PyTorch, and its MLX bundle differed by 2.1e-2.
    float32_tolerance = BFLOAT16_TOLERANCE

    def parts(self) -> Iterator[Part]:
        """The default part, with weight sharing turned off for TensorRT."""
        for part in super().parts():
            # TensorRT's builder crashes on FLUX3's network when Torch-TensorRT shares one transposed weight
            # between layers (`deduplicate_weights`): NVIDIA/TensorRT#4963.
            yield replace(part, compile_options={"executorch_tensorrt": {"deduplicate_weights": False}})
