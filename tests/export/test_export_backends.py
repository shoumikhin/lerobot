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

"""A few policies exported end to end with each backend of `BACKENDS`, on tiny checkpoints.

The export passes only when the bundle reproduces the PyTorch policy's test case. Then each program must run where
its backend runs it, and `lerobot-rollout --bundle.path` must drive a robot with the bundle without PyTorch.
"""

from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pytest
from packaging.version import Version
from safetensors.numpy import load_file

from lerobot.bundle.manifest import TEST_CASE, Bundle
from lerobot.export.configs import ExportBackendConfig
from lerobot.scripts.lerobot_export import export
from lerobot.utils.constants import OBS_STATE
from tests.export import tiny_act, tiny_groot, tiny_pi0, tiny_pi05, tiny_smolvla
from tests.export.backends import BACKENDS, GPU_BACKENDS, INSTALLED
from tests.export.plugins import use_plugins
from tests.export.test_export_history import DIFFUSERS, TRANSFORMERS, diffusion_checkpoint
from tests.export.torch_backend import export_in_this_process
from tests.torch_free import assert_runs_without_torch

TASK = "pick up the cube"


def _release(package: str) -> tuple[int, ...]:
    try:
        return Version(version(package)).release
    except PackageNotFoundError:
        return ()


# Each skips up to the newest release that has the bug, so a newer wheel runs the row again and shows the fix.
TENSORRT_TINY_CONCAT = pytest.mark.skipif(
    max(_release("tensorrt"), _release("tensorrt-cu13")) <= (11, 4, 0, 106),
    reason="TensorRT 11.4.0.106 cannot build an engine for the tiny policy's concatenations (Myelin "
    f"CHECK(def_tactic_desc) failed), which the full-size policy builds ({INSTALLED})",
)
OPENVINO_TINY_ENCODER = pytest.mark.skipif(
    _release("openvino") <= (2026, 5, 1),
    reason="OpenVINO 2026.5.1 crashes while it compiles the tiny policy's image encoder, which the full-size "
    f"policy compiles ({INSTALLED})",
)
KNOWN_BUGS = {
    ("pi0", "executorch_tensorrt"): (TENSORRT_TINY_CONCAT,),
    ("pi05", "executorch_tensorrt"): (TENSORRT_TINY_CONCAT,),
    ("diffusion", "executorch_openvino"): (OPENVINO_TINY_ENCODER,),
}


@dataclass
class Policy:
    """A tiny checkpoint that `save` writes to a path, and how it exports.

    A policy belongs here when no other test compiles its programs with a real compiler. With `in_process`, the
    export's steps run in this process, so they see what `save` patches and import PyTorch once.
    """

    save: Callable[[Path, pytest.MonkeyPatch], object]
    in_process: bool = True
    args: tuple[str, ...] = ()
    marks: tuple[pytest.MarkDecorator, ...] = ()


POLICIES = {
    "act": Policy(lambda path, patch: tiny_act.save_checkpoint(path), in_process=False),
    "diffusion": Policy(lambda path, patch: diffusion_checkpoint(path), marks=(DIFFUSERS,)),
    "pi0": Policy(tiny_pi0.save_checkpoint, marks=(TRANSFORMERS,)),
    "pi05": Policy(tiny_pi05.save_checkpoint, marks=(TRANSFORMERS,)),
    "smolvla": Policy(tiny_smolvla.save_checkpoint, marks=(TRANSFORMERS,)),
    # The tolerance of this random tiny GR00T's chain in tests/export/test_policy_chunks.py.
    "groot": Policy(
        lambda path, patch: tiny_groot.save_checkpoint(path.parent, "torchvision").rename(path),
        args=("--tolerance=1e-4",),
        marks=(TRANSFORMERS, tiny_groot.EXTRAS),
    ),
}


@pytest.fixture(
    scope="module",
    params=[
        pytest.param(
            (name, backend),
            marks=[*policy.marks, mark, *KNOWN_BUGS.get((name, backend), ())],
            id=f"{name}-{backend}",
        )
        for name, policy in POLICIES.items()
        for backend, mark in BACKENDS.items()
    ],
)
def exported(request, tmp_path_factory) -> tuple[str, Bundle]:
    name, backend = request.param
    policy, folder = POLICIES[name], tmp_path_factory.mktemp(f"{name}-{backend}")
    args, checkpoint = [f"--task={TASK}", *policy.args], folder / "checkpoint"
    with pytest.MonkeyPatch.context() as patch:
        policy.save(checkpoint, patch)
        if policy.in_process:
            return backend, export_in_this_process(checkpoint, folder / "bundle", *args, backend=backend)
    export(
        [
            f"--backend.type={backend}",
            f"--policy.path={checkpoint}",
            f"--output_dir={folder / 'bundle'}",
            *args,
        ]
    )
    return backend, Bundle.read(folder / "bundle")


def test_each_program_runs_on_the_backend(exported):
    from executorch.exir._serialize._program import deserialize_pte_binary
    from executorch.exir.schema import DeviceType, Tensor

    backend, bundle = exported
    every = set()
    for files in bundle.manifest.programs.values():
        (plan,) = deserialize_pte_binary((bundle.path / files.file).read_bytes()).program.execution_plan
        delegates = {delegate.id for delegate in plan.delegates}
        every |= delegates
        if backend in GPU_BACKENDS:
            # Nothing runs on the CPU between the GPU's parts, and each program reads and writes GPU memory,
            # so it reads an earlier program's outputs in place.
            assert [operator.name for operator in plan.operators] == [], files.file
            values = [plan.values[index].val for index in [*plan.inputs, *plan.outputs]]
            # ExecuTorch writes no `extra_tensor_info` for a tensor in host memory.
            infos = [value.extra_tensor_info for value in values if isinstance(value, Tensor)]
            assert all(info and info.device_type == DeviceType.CUDA for info in infos), files.file
        if backend == "executorch_tensorrt":
            # An operator TensorRT does not take runs on ExecuTorch's CUDA backend.
            assert delegates and delegates <= {"TensorRTBackend", "CudaBackend"}, (files.file, delegates)
        else:
            assert delegates == {ExportBackendConfig.get_choice_class(backend).delegate}, (
                files.file,
                delegates,
            )
    if backend == "executorch_tensorrt":
        assert "TensorRTBackend" in every, every


ROLLOUT = """
import json
import sys

from lerobot.scripts.lerobot_rollout_entry import main

log, actions = sys.argv[1], int(sys.argv[2])
sys.argv = ["lerobot-rollout", *sys.argv[3:], f"--robot.log={log}"]
main()
events = [json.loads(line) for line in open(log)]
sent = [value for event, value in events if event == "action"]
assert events[0][0] == "connect" and events[-1][0] == "disconnect", events
assert len(sent) >= actions, len(sent)
"""


def test_the_bundle_drives_a_robot_without_torch(exported, tmp_path, monkeypatch):
    """The rollout first replays the bundle's test case, then sends the bundle's actions, at least three chunks of
    the tiny policies' few actions each."""
    _, bundle = exported
    frames = bundle.path / TEST_CASE
    state = load_file(frames)[OBS_STATE]
    # A test case of several control ticks holds a state per tick, as the robot's images do.
    state = (state if state.ndim == 1 else state[-1]).tolist()
    use_plugins(monkeypatch, tmp_path, "lerobot_robot_test_recording")
    assert_runs_without_torch(
        ROLLOUT,
        str(tmp_path / "robot.jsonl"),
        "12",
        f"--bundle.path={bundle.path}",
        "--robot.type=recording_robot",
        f"--robot.frames={frames}",
        f"--robot.n_motors={len(state)}",
        f"--robot.static_values={state}",
        "--fps=50",
        "--duration=2",
        "--return_to_initial_position=false",
        "--status_interval_s=0",
    )
