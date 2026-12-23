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

"""Plugins that a test installs for the processes it starts, which look for them among the installed packages."""

import os
from pathlib import Path

import pytest

ACT_RECIPE = """
import sys
from tests.export import checked_recipe
sys.modules["lerobot.policies.act.export_act"] = checked_recipe
"""
# What each plugin runs in a process that loads it.
PLUGINS = {
    "lerobot_backend_test_torch": "import tests.export.torch_backend",
    "lerobot_policy_test_act_checked": ACT_RECIPE,
    "lerobot_robot_test_recording": "from tests.export.numpy_bundle import RecordingRobotConfig",
    # As an installed robot plugin may.
    "lerobot_robot_test_torch": "import torch",
}


def use_plugins(monkeypatch: pytest.MonkeyPatch, folder: Path, *names: str) -> None:
    """Install the plugins `names` into `folder`, where the processes the test starts find them."""
    for name in names:
        (folder / f"{name}.py").write_text(PLUGINS[name])
        record = folder / f"{name}-0.0.dist-info"
        record.mkdir()
        (record / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 0.0\n")
    # The plugins import from `tests`, and so does a test bundle's check, which skips the current folder.
    paths = [str(Path(__file__).parents[2]), str(folder), os.environ.get("PYTHONPATH")]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, paths)))
