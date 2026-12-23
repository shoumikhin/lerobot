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

"""A tiny VLA-JEPA checkpoint on a tiny Qwen3-VL saved with its processor, for export tests without the Hub."""

from pathlib import Path
from typing import Any

import torch

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE

SPECIAL_TOKENS = [
    "<|im_start|>",
    "<|im_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
]
CHAT_TEMPLATE = (
    "{%- for message in messages -%}<|im_start|>{{ message['role'] }}\n"
    "{% for content in message['content'] %}{% if content['type'] == 'image' %}"
    "<|vision_start|><|image_pad|><|vision_end|>{% elif content['type'] == 'text' %}{{ content['text'] }}"
    "{% endif %}{% endfor %}<|im_end|>\n{% endfor -%}"
)


def save_tiny_qwen(path: Path) -> None:
    """A tiny random Qwen3-VL with a word-level tokenizer and the Qwen3-VL processors, as a local checkpoint."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2VLImageProcessor, Qwen3VLForConditionalGeneration
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

    from tests.policies.common.qwen3_vl_helpers import tiny_qwen3_vl_config

    # The words of the test tasks; the rest of the prompt is unknown words. With the action tokens VLA-JEPA
    # adds, this fits the 32 embedding rows of the tiny model.
    words = ["<|endoftext|>", "[UNK]", "pick", "up", "the", "cube"]
    vocab = {token: i for i, token in enumerate(words + SPECIAL_TOKENS)}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.add_special_tokens(SPECIAL_TOKENS)
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="<|endoftext|>")
    fast.chat_template = CHAT_TEMPLATE
    fast.save_pretrained(path)
    pixels = {"patch_size": 4, "temporal_patch_size": 2, "merge_size": 2}
    Qwen2VLImageProcessor(
        **pixels,
        size={"shortest_edge": 8 * 8, "longest_edge": 16 * 16},
        image_mean=[0.5] * 3,
        image_std=[0.5] * 3,
    ).save_pretrained(path)
    Qwen3VLVideoProcessor(**pixels).save_pretrained(path)
    config = tiny_qwen3_vl_config()
    config.image_token_id = vocab["<|image_pad|>"]
    config.video_token_id = vocab["<|video_pad|>"]
    config.vision_start_token_id = vocab["<|vision_start|>"]
    config.vision_end_token_id = vocab["<|vision_end|>"]
    torch.manual_seed(0)
    Qwen3VLForConditionalGeneration(config).save_pretrained(path)


def save_checkpoint(path: Path, relative_actions: bool = False) -> None:
    """Save a tiny float32 VLA-JEPA without a world model, with its processors, into `path`.

    Its relative actions start from the state, and its gripper snaps to -1 or 1 once the state is added back.
    """
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.vla_jepa.configuration_vla_jepa import VLAJEPAConfig
    from lerobot.policies.vla_jepa.modeling_vla_jepa import VLAJEPAPolicy

    save_tiny_qwen(path.parent / "qwen")
    config = VLAJEPAConfig(
        device="cpu",
        qwen_model_name=str(path.parent / "qwen"),
        enable_world_model=False,
        # The tiny image processor upsamples this camera to 16x16: a grid of 4x4 patches, 4 image tokens.
        input_features={
            f"{OBS_IMAGES}.laptop": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 12, 12)),
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(4,)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(3,))},
        chunk_size=4,
        n_action_steps=2,
        action_dim=3,
        state_dim=4,
        num_action_tokens_per_timestep=2,
        num_embodied_action_tokens_per_instruction=3,
        num_inference_timesteps=2,
        action_hidden_size=16,
        action_model_type="DiT-test",
        action_num_layers=1,
        use_relative_actions=relative_actions,
        binarize_gripper_action=relative_actions,
        gripper_dim=2,
    )
    torch.manual_seed(0)
    VLAJEPAPolicy(config).save_pretrained(path)
    # The model reads the state normalized, so not as the robot sends it.
    stats: dict[str, dict[str, Any]] = {OBS_STATE: {"mean": torch.ones(4), "std": torch.full((4,), 2.0)}}
    for processor in make_pre_post_processors(config, dataset_stats=stats):
        processor.save_pretrained(path)
