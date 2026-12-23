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

"""What the VLA-JEPA export recipe refuses. `test_policy_chunks.py` exports and plays it."""

import numpy as np
import pytest

pytest.importorskip("transformers")
pytest.importorskip("diffusers")

from lerobot.export.recipe import ActionChunkRecipe  # noqa: E402
from lerobot.policies.vla_jepa import export_vla_jepa  # noqa: E402
from tests.export.tiny_vla_jepa import save_checkpoint  # noqa: E402
from tests.export.torch_backend import export_in_this_process  # noqa: E402


def test_the_task_must_be_given(tmp_path) -> None:
    # The prompt holds the task, so a program without one would act on an empty task.
    save_checkpoint(tmp_path / "checkpoint")
    with pytest.raises(ValueError, match="reads the task"):
        export_in_this_process(tmp_path / "checkpoint", tmp_path / "bundle")


def test_the_program_is_checked_against_the_inputs_the_policy_makes(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # In rollout the policy makes its own Qwen inputs, which the program's step must match.
    qwen_inputs = export_vla_jepa._qwen_inputs

    def another_task(policy, batch):
        return qwen_inputs(policy, {**batch, "task": [f"{task} slowly" for task in batch["task"]]})

    monkeypatch.setattr(export_vla_jepa, "_qwen_inputs", another_task)
    # The tiny policy's actions hardly follow its prompt, so its check allows no rounding here.
    monkeypatch.setattr(
        ActionChunkRecipe, "_is_rerun", lambda self, again, actions: np.array_equal(again, actions)
    )
    save_checkpoint(tmp_path / "checkpoint")
    with pytest.raises(ValueError, match="lerobot-rollout"):
        export_in_this_process(tmp_path / "checkpoint", tmp_path / "bundle", "--task=pick up the cube")
