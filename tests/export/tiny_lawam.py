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

"""A tiny LaWAM checkpoint on a tiny random Qwen3-VL, for export tests on the CPU without the Hub."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE

PLACEHOLDER_TOKEN = 20
IMAGE_SIDE = 32
CAMERAS = (f"{OBS_IMAGES}.front", f"{OBS_IMAGES}.wrist")


class Processor:
    """Like Qwen3-VL's processor: the image processor's pixels, and one image token per merged patch."""

    def __init__(self, placeholder: str):
        from transformers import Qwen2VLImageProcessor

        pixels = IMAGE_SIDE * IMAGE_SIDE
        self.image_processor = Qwen2VLImageProcessor(
            patch_size=4,
            merge_size=2,
            temporal_patch_size=2,
            size={"shortest_edge": pixels, "longest_edge": pixels},
        )
        self.placeholder = placeholder

    def apply_chat_template(self, messages, processor_kwargs, **kwargs):
        from tests.policies.common.qwen3_vl_helpers import IMAGE_TOKEN_ID

        content = [block for row in messages for message in row for block in message["content"]]
        images = [block["image"] for block in content if block["type"] == "image"]
        vision = self.image_processor(
            images=images, do_rescale=False, device=processor_kwargs["device"], return_tensors="pt"
        )
        image_tokens = int(vision["image_grid_thw"].prod(-1).sum()) // 4
        texts = [block["text"] for block in content if block["type"] == "text"]
        placeholders = sum(text.count(self.placeholder) for text in texts)
        input_ids = torch.tensor(
            [[1, *[IMAGE_TOKEN_ID] * image_tokens, 3, *[PLACEHOLDER_TOKEN] * placeholders]]
        )
        return {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "pixel_values": vision["pixel_values"],
            "image_grid_thw": vision["image_grid_thw"],
        }


def use_tiny_lawam(patch: Any) -> None:
    """Give LaWAM a tiny random Qwen3-VL with 7 text layers, so its language model takes two parts."""
    from transformers import Qwen3VLForConditionalGeneration

    from lerobot.policies.lawam.processor_lawam import LaWAMQwenInputsProcessorStep
    from lerobot.policies.lawam.vlas import lawam
    from lerobot.policies.lawam.vlas.qwen3vl import remove_lm_head
    from tests.policies.common.qwen3_vl_helpers import tiny_qwen3_vl_config

    def tiny_vlm(cfg, vlm_model_id):
        config = tiny_qwen3_vl_config()
        config.text_config.num_hidden_layers = 7
        vlm = Qwen3VLForConditionalGeneration(config).eval()
        remove_lm_head(vlm)
        return vlm, None, PLACEHOLDER_TOKEN

    patch.setattr(lawam, "_load_vlm_and_processor", tiny_vlm)
    patch.setattr(
        LaWAMQwenInputsProcessorStep,
        "_ensure_processor",
        lambda self: (Processor(self.placeholder_token), PLACEHOLDER_TOKEN),
    )


def save_checkpoint(path: Path, patch: Any, use_state: bool = True) -> None:
    """Save a tiny float32 LaWAM with its processors into `path`."""
    from lerobot.policies.lawam.configuration_lawam import LaWAMConfig
    from lerobot.policies.lawam.modeling_lawam import LaWAMPolicy
    from lerobot.policies.lawam.processor_lawam import make_lawam_pre_post_processors
    from tests.policies.common.qwen3_vl_helpers import tiny_qwen3_vl_config

    use_tiny_lawam(patch)
    identity = NormalizationMode.IDENTITY
    config = LaWAMConfig(
        device="cpu",
        chunk_size=4,
        action_horizon=4,
        n_action_steps=2,
        base_vlm="dummy-qwen",
        normalization_mapping={"VISUAL": identity, "STATE": identity, "ACTION": identity},
        input_features={
            **{
                name: PolicyFeature(type=FeatureType.VISUAL, shape=(3, IMAGE_SIDE, IMAGE_SIDE))
                for name in CAMERAS
            },
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(3,)),
        },
        primary_image_features=[CAMERAS[0]],
        wrist_image_features=[CAMERAS[1]],
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(3,))},
        lam_image_hw=(IMAGE_SIDE, IMAGE_SIDE),
        lam_dim=32,
        lam_num_heads=4,
        lam_ffn_expansion_factor=2,
        lam_enc_layers=1,
        lam_code_dim=8,
        lam_dec_layers=1,
        dinov3_hidden_size=32,
        dinov3_intermediate_size=64,
        dinov3_num_hidden_layers=2,
        dinov3_num_attention_heads=4,
        num_action_queries=1,
        flow_action_num_queries=2,
        flow_hidden_dim=32,
        # The third layer is the first that reads the image features.
        flow_num_layers=4,
        flow_attention_heads=4,
        flow_vlm_dim=tiny_qwen3_vl_config().text_config.hidden_size,
        flow_use_state=use_state,
        flow_num_inference_steps=2,
    )
    torch.manual_seed(0)
    LaWAMPolicy(config).save_pretrained(path)
    for processor in make_lawam_pre_post_processors(config, dataset_meta=SimpleNamespace(fps=10)):
        processor.save_pretrained(path)
