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

"""A test runtime and backend for bundles, so tests need no compiler: programs are saved `torch.export`
programs, run in PyTorch. A bundle names this module in `runtime_imports`, which registers the runtime, as a
compiler's own module registers its kernels with a real runtime.
"""

import json
import logging
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from safetensors.numpy import save_file
from torch import Tensor, nn

from lerobot.bundle.engine import BundleEngine
from lerobot.bundle.manifest import (
    ACTIONS_MASK,
    NOISE,
    TEST_CASE,
    Bundle,
    BundleManifest,
    ProgramFiles,
    ProgramRun,
)
from lerobot.bundle.runtime import Runtime, register_runtime
from lerobot.export.configs import ExportBackendConfig
from lerobot.utils.constants import ACTION


class TorchProgram:
    """Runs a saved `torch.export` program. A data file, when given, must exist, and one beside it must be given."""

    def __init__(self, path: Path, data: Path | None = None):
        if data is None and path.with_suffix(".bin").exists():
            raise ValueError(f"The {path.stem} program runs only with its data file.")
        if data is not None and not data.is_file():
            raise FileNotFoundError(data)
        self._module = torch.export.load(path).module()

    def __call__(self, *inputs: Any) -> tuple[Tensor, ...]:
        with torch.no_grad():
            outputs = self._module(*(torch.as_tensor(x) for x in inputs))
        return outputs if isinstance(outputs, tuple) else (outputs,)

    def to_numpy(self, value: Tensor) -> np.ndarray:
        return value.numpy()

    def place(self, index: int, value: np.ndarray) -> Tensor:
        return torch.as_tensor(value)


register_runtime("torch_test", Runtime(TorchProgram))


def record_places(monkeypatch) -> list[tuple[int, ...]]:
    """From now on, record the shape of each value the runtime places where a program reads it.

    It records the calls: on this CPU runtime, the tensor it places shares the NumPy array's memory.
    """
    shapes: list[tuple[int, ...]] = []
    place = TorchProgram.place
    monkeypatch.setattr(
        TorchProgram,
        "place",
        lambda self, index, value: shapes.append(value.shape) or place(self, index, value),
    )
    return shapes


def make_bundle(
    folder: Path,
    module: nn.Module,
    frame: dict[str, np.ndarray],
    *,
    noise_shape: tuple[int, ...] | None = None,
    task: str | None = None,
    action_names: list[str] | None = None,
    data: str | None = None,
    expected_offset: float = 0.0,
    history: dict[str, int] | None = None,
    actions_mask: np.ndarray | None = None,
) -> Bundle:
    """Write a one-program bundle of `module`, whose test case expects its actions plus `expected_offset`.

    With `noise_shape`, the program takes a starting noise after the frame. With `data`, the program names
    a data file of that name, written beside it. With `history`, each value of `frame` holds the frames of
    several ticks, and the program takes the last frames of the keys `history` names, as the policies' queues
    keep them: the first frame repeated until the queue is full.
    """
    folder.mkdir(parents=True)
    case = dict(frame)
    values = {}
    for name, value in frame.items():
        if size := (history or {}).get(name):
            value = np.stack([value[0]] * max(size - len(value), 0) + list(value[-size:]))
        elif history:
            value = value[-1]
        values[name] = value
    if noise_shape is not None:
        case[NOISE] = values[NOISE] = np.random.default_rng(0).standard_normal(noise_shape).astype(np.float32)
    inputs = tuple(torch.from_numpy(x) for x in values.values())
    torch.export.save(torch.export.export(module, inputs), folder / "model.pt2")
    if data is not None:
        (folder / data).write_bytes(b"")
    with torch.no_grad():
        actions = module(*inputs).numpy() + expected_offset
    case[ACTION] = actions
    if actions_mask is not None:
        case[ACTIONS_MASK] = actions_mask
    save_file(case, folder / TEST_CASE)
    manifest = BundleManifest(
        backend="torch_test",
        runtime="torch_test",
        runtime_imports=["tests.export.torch_backend"],
        programs={"model": ProgramFiles("model.pt2", data)},
        runs=[ProgramRun("model", list(values), [ACTION])],
        noise_shape=None if noise_shape is None else list(noise_shape),
        history=history or {},
        task=task,
        action_names=action_names,
        action_scale=[1.0] * actions.shape[-1],
        tolerance=1e-4,
    )
    Bundle(folder, manifest).write()
    return Bundle.read(folder)


def check_bundle(args: list[str]) -> subprocess.CompletedProcess:
    """`lerobot-check-bundle` with the command line `args`, in this process."""
    BundleEngine(Bundle.read(Path(args[-1])))
    return subprocess.CompletedProcess(args, 0)


def export_in_this_process(
    checkpoint: str | Path,
    output_dir: str | Path,
    *args: str,
    backend: str = "torch_test",
    check: Callable[[list[str]], subprocess.CompletedProcess] = check_bundle,
) -> Bundle:
    """Export `checkpoint` with each step in the test's process instead of its own, and return the bundle.

    The steps then see the test's patches, such as a tiny backbone, and do not import PyTorch again. `check` runs
    the command line that checks the bundle.
    """
    # Here, so that a command that exports with this backend needs no pytest.
    import pytest

    from lerobot.export import worker
    from lerobot.scripts import lerobot_export

    def run_step(work: Path, name: str, request: dict[str, Any]) -> dict[str, Any]:
        # Through JSON, as between processes.
        return json.loads(json.dumps(worker.STEPS[request["step"]](json.loads(json.dumps(request)))))

    # A step's own process turns TF32 off too.
    with pytest.MonkeyPatch.context() as patch, torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
        patch.setattr(lerobot_export, "_run_step", run_step)
        # It would drop pytest's logging handlers for every later test.
        patch.setattr(worker, "set_log_level", lambda level: None)
        patch.setattr(lerobot_export, "subprocess", SimpleNamespace(run=check))
        lerobot_export.export(
            [f"--backend.type={backend}", f"--policy.path={checkpoint}", f"--output_dir={output_dir}", *args]
        )
    return Bundle.read(output_dir)


def play_beside_policy(
    bundle: Bundle, policy: nn.Module, preprocessor: Any, postprocessor: Any, task: str
) -> tuple[np.ndarray, np.ndarray]:
    """A chunk of `bundle` for another frame than its test case's, and the policy's own under the same noise, as
    lerobot-rollout runs both, in normalized action units."""
    from lerobot.export.recipe import random_frame
    from lerobot.policies import prepare_observation_for_inference

    frame = random_frame(policy.config.input_features, torch.Generator().manual_seed(1))
    steps = policy.config.n_action_steps
    engine = BundleEngine(bundle, task=task)
    np.random.seed(0)
    played = np.stack([engine.get_action(dict(frame)) for _ in range(steps)])
    noise = np.random.RandomState(0).standard_normal(bundle.manifest.noise_shape).astype(np.float32)
    batch = preprocessor(prepare_observation_for_inference(dict(frame), torch.device("cpu"), task))
    with torch.no_grad():
        chunk = policy.eval().predict_action_chunk(batch, noise=torch.from_numpy(noise)[None])
        expected = postprocessor(chunk[:, :steps])[0].numpy()
    scale = np.asarray(bundle.manifest.action_scale)
    return played / scale, expected / scale


class _Offset(nn.Module):
    def __init__(self, module: nn.Module, offset: float):
        super().__init__()
        self.module = module
        self.offset = offset

    def forward(self, *inputs: Tensor) -> Tensor:
        return self.module(*inputs) + self.offset


@ExportBackendConfig.register_subclass("torch_test")
@dataclass
class TorchTestBackend(ExportBackendConfig):
    """Saves the `torch.export` program. A nonzero `offset` is added to its output, which must be one tensor,
    so that a test can put a known drift just inside or just outside a tolerance."""

    runtime = "torch_test"
    file_suffix = ".pt2"
    device = "cpu"
    runtime_imports = ("tests.export.torch_backend",)

    offset: float = 0.0
    # Writes a data file beside each program, as a backend that keeps the weights apart does, and runs a program
    # only with it.
    data_file: bool = False
    # As executorch_tensorrt's setting, for a test of the tolerance the bundle then gets; the programs stay float32.
    tf32: bool | None = False

    def compile(self, program: torch.export.ExportedProgram, path: Path) -> Path | None:
        # As a real compiler logs its own work.
        logging.getLogger("torch_test_compiler").info("Lowering %s", path.stem)
        if self.offset:
            args, _ = program.example_inputs
            program = torch.export.export(_Offset(program.module(), self.offset), args)
        torch.export.save(program, path)
        if not self.data_file:
            return None
        data = path.with_suffix(".bin")
        data.write_bytes(b"")
        return data
