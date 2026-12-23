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

"""Export EO-1 as one program: its Qwen2.5-VL prompt made once, its pixel values made on every frame.

EO-1's processor step renders the chat template and tokenizes it, and its default image processor reads the
pixels with NumPy, so a program cannot run it. The recipe wraps that step in [`FixedPromptStep`]. Its per-frame
input is the pixel values, computed with tensor operations exactly as the NumPy image processor computes them.
The state reaches the model through the `<|state_pad|>` embedding, so the prompt does not depend on it.
The vision tower runs on the image grid of the export's frames ([`VisionGridRecipe`]).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import nn

from lerobot.export import BFLOAT16_STEPS_TOLERANCE, VisionGridRecipe
from lerobot.policies import PreTrainedPolicy
from lerobot.processor import EnvTransition, PolicyProcessorPipeline, TransitionKey
from lerobot.utils.import_utils import _transformers_available

from ..common.export_utils import pillow_resize
from ..common.fixed_prompt import FixedPromptStep
from .processor_eo1 import EO1PrepareModelMessagesStep, EO1QwenProcessorStep

if TYPE_CHECKING or _transformers_available:
    from transformers import Qwen2VLImageProcessor
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize


class EO1ExportRecipe(VisionGridRecipe):
    """[`VisionGridRecipe`] with EO-1's processor step made traceable, the vision tower on a fixed grid."""

    # EO-1 runs ten bfloat16 denoising steps.
    bfloat16_tolerance = BFLOAT16_STEPS_TOLERANCE
    # ExecuTorch's Vulkan backend adds up the terms of a matrix product one after another, which rounds more
    # than PyTorch's order. That order in eager PyTorch moved the actions of eo1-base by up to 4.9e-4.
    float32_tolerance = 1e-3

    def program_preprocessor(self) -> PolicyProcessorPipeline:
        """The saved preprocessor with its processor step wrapped in [`FixedPromptStep`]."""
        (messages,) = self.preprocessor.get_steps(EO1PrepareModelMessagesStep)
        return self.with_step(
            EO1QwenProcessorStep, lambda step: FixedPromptStep(step, _PixelValues(step, messages._image_keys))
        )

    def vision_tower(self, policy: PreTrainedPolicy) -> nn.Module:
        """The policy's Qwen vision tower."""
        return policy.model.vlm_backbone.model.visual


class _PixelValues:
    """The pixel values EO-1's processor step computes from the camera images of a frame."""

    def __init__(self, step: EO1QwenProcessorStep, image_keys: list[str]) -> None:
        if step.use_fast_processor:
            raise ValueError(
                "The EO-1 recipe computes the pixels of EO-1's default NumPy image processor, and this "
                "checkpoint uses the fast one (`use_fast_processor=True`)."
            )
        processor = step._processor
        if processor is None:
            raise ValueError("EO-1's processor step has not loaded its Qwen processor.")
        image_processor = processor.image_processor
        self.image_keys = image_keys
        self.factor = image_processor.patch_size * image_processor.merge_size
        self.min_pixels = step.image_min_pixels or image_processor.size["shortest_edge"]
        self.max_pixels = step.image_max_pixels or image_processor.size["longest_edge"]
        # The processor's own rescale and normalize of every uint8 value, so a lookup gives its pixels bit for
        # bit on any device (float32 arithmetic does not: CUDA divides by a number as a multiply by its inverse).
        values = np.tile(np.arange(256, dtype=np.uint8), (3, 1))[:, None]
        rescaled = image_processor.rescale(values, image_processor.rescale_factor)
        normalized = image_processor.normalize(
            rescaled, image_processor.image_mean, image_processor.image_std
        )
        self.table = torch.from_numpy(normalized[:, 0])
        # The NumPy processor's own patch layout, run by its torch twin with the resize and arithmetic off.
        self.patches = Qwen2VLImageProcessor.from_dict(image_processor.to_dict())

    def __call__(self, transition: EnvTransition) -> dict[str, torch.Tensor]:
        observation = transition.get(TransitionKey.OBSERVATION) or {}
        batch_size = len(observation[self.image_keys[0]])
        images = [observation[key][row] for row in range(batch_size) for key in self.image_keys]
        table = self.table.to(images[0].device)
        limits = (self.factor, self.min_pixels, self.max_pixels)
        # The uint8 values EO1PrepareModelMessagesStep makes, in the processor's size, as indices.
        levels = [image.clamp(0, 1).mul(255.0).round() for image in images]
        values = [pillow_resize(x, *smart_resize(*x.shape[-2:], *limits)).long() for x in levels]
        images = [table.gather(1, value.flatten(1)).view(value.shape) for value in values]
        pixels = self.patches(
            images=images, do_resize=False, do_rescale=False, do_normalize=False, return_tensors="pt"
        )
        return {"pixel_values": pixels["pixel_values"]}
