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

"""How the LaWAM export recipe loads the policy. `test_policy_chunks.py` exports and plays it."""

import pytest

pytest.importorskip("transformers")
pytest.importorskip("diffusers")

from safetensors.torch import load_file  # noqa: E402
from torch.testing import assert_close  # noqa: E402

from lerobot.configs import PreTrainedConfig  # noqa: E402
from lerobot.policies.lawam.export_lawam import LaWAMExportRecipe  # noqa: E402
from tests.export.tiny_lawam import save_checkpoint  # noqa: E402


def test_the_policy_loads_without_the_parts_only_training_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    # The latent action model's encoder and state decoder (1.5 GiB in the trained checkpoint) do not fit an 8 GB board.
    save_checkpoint(tmp_path, monkeypatch)
    config = PreTrainedConfig.from_pretrained(tmp_path)
    config.pretrained_path = tmp_path

    loaded = LaWAMExportRecipe.inference_policy(config).state_dict()

    training = ("model.policy_backend.lam.encoder.", "model.policy_backend.lam.state_decoder.")
    saved = load_file(tmp_path / "model.safetensors")
    assert any(name.startswith(training) for name in saved)
    assert_close(
        loaded, {name: x for name, x in saved.items() if not name.startswith(training)}, rtol=0, atol=0
    )
