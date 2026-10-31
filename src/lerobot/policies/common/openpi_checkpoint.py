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
from pathlib import Path
from typing import Any

from safetensors.torch import load_file
from torch import Tensor

from lerobot.configs import PreTrainedConfig

from ..pretrained import T
from ..utils import log_model_loading_keys, rename_legacy_vision_model_keys


def convert_openpi_state_dict(policy: Any, state_dict: dict[str, Tensor]) -> dict[str, Tensor]:
    """Map the keys of an OpenPI checkpoint, such as `lerobot/pi0_base`, onto the policy's. Two of them can share a
    tensor."""
    fixed_state_dict = policy._fix_pytorch_state_dict_keys(state_dict, policy.config)
    return {
        key if key.startswith("model.") else f"model.{key}": value for key, value in fixed_state_dict.items()
    }


def load_openpi_checkpoint(
    policy_cls: type[T],
    pretrained_name_or_path: str | Path,
    config: PreTrainedConfig,
    download_kwargs: dict[str, Any],
    **kwargs: Any,
) -> T:
    """Build a policy and load an OpenPI checkpoint.

    A weight that the checkpoint lacks, or holds in another shape, keeps its random start, with a warning.
    """
    from transformers.initialization import no_init_weights
    from transformers.utils import cached_file

    # The random start takes minutes, and a complete checkpoint replaces all of it.
    with no_init_weights():
        policy = policy_cls(config, **kwargs)
    model_file = cached_file(pretrained_name_or_path, "model.safetensors", **download_kwargs)
    state_dict = convert_openpi_state_dict(policy, load_file(model_file))
    rename_legacy_vision_model_keys(policy, state_dict, "")
    unfilled = [
        name
        for name, own in policy.state_dict().items()
        if name not in state_dict or state_dict[name].shape != own.shape
    ]
    if unfilled:
        state_dict = {name: tensor for name, tensor in state_dict.items() if name not in unfilled}
        # Two of them may not fit in memory. A compiled one holds itself, so it needs the collector.
        del policy
        gc.collect()
        policy = policy_cls(config, **kwargs)
    log_model_loading_keys(unfilled, policy.load_state_dict(state_dict, strict=False).unexpected_keys)
    return policy
