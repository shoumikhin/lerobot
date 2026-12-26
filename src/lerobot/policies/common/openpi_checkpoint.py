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

"""Checkpoint loading shared by the OpenPI policies: pi0, pi0.5 and pi0-FAST."""

import gc
import logging
from pathlib import Path
from typing import Any

from torch import Tensor

from lerobot.configs import PreTrainedConfig

from ..checkpoint import SafetensorsCheckpoint
from ..pretrained import T
from ..utils import SkipRandomInit, log_model_loading_keys, rename_legacy_vision_model_keys


def convert_openpi_state_dict(policy: Any, state_dict: dict[str, Tensor]) -> dict[str, Tensor]:
    """Map the names of an OpenPI checkpoint, such as `lerobot/pi0_base`, onto the policy's.

    The token embeddings and `lm_head` can share a tensor.
    """
    if hasattr(policy, "_fix_pytorch_state_dict_keys"):
        state_dict = policy._fix_pytorch_state_dict_keys(state_dict)
    converted = {
        key if key.startswith("model.") else f"model.{key}": value for key, value in state_dict.items()
    }
    rename_legacy_vision_model_keys(policy, converted, "")
    lm_head = converted.get("model.paligemma_with_expert.paligemma.lm_head.weight")
    if lm_head is not None:
        # OpenPI saves the token embeddings only as `lm_head`.
        converted.setdefault(
            "model.paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight", lm_head
        )
    return converted


def load_openpi_checkpoint(
    policy_cls: type[T],
    pretrained_name_or_path: str | Path,
    config: PreTrainedConfig,
    download_kwargs: dict[str, Any],
    **kwargs: Any,
) -> T:
    """Build a policy and load a checkpoint that OpenPI or LeRobot saved.

    A weight that the checkpoint lacks, or holds in another shape, keeps its random start, with a warning.
    """
    # The random start takes minutes, and a complete checkpoint replaces all of it.
    with SkipRandomInit():
        policy = policy_cls(config, **kwargs)
    files = policy_cls._resolve_weight_files(str(pretrained_name_or_path), **download_kwargs)
    state_dict = convert_openpi_state_dict(policy, SafetensorsCheckpoint(files).load_state_dict())
    shapes = {name: tuple(weight.shape) for name, weight in policy.state_dict().items()}
    misfits = {
        name: (tuple(weight.shape), shapes[name])
        for name, weight in state_dict.items()
        if name in shapes and tuple(weight.shape) != shapes[name]
    }
    state_dict = {name: weight for name, weight in state_dict.items() if name not in misfits}
    unfilled = shapes.keys() - state_dict.keys()
    if unfilled == shapes.keys():
        raise ValueError(f"{pretrained_name_or_path} has no weights for {policy_cls.__name__}")
    if misfits:
        logging.warning(f"Key(s) with another shape (checkpoint, policy) when loading model: {misfits}")
    if unfilled:
        # Two policies may not fit in memory. A compiled model refers to itself, so it needs the collector.
        del policy
        gc.collect()
        policy = policy_cls(config, **kwargs)
    _, unexpected_keys = policy.load_state_dict(state_dict, strict=False)
    log_model_loading_keys(sorted(unfilled - misfits.keys()), unexpected_keys)
    return policy
