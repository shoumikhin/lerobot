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

"""`lerobot-export` and the bundle it writes, end to end on a tiny ACT, with the test backend and, where they
are installed, real backends."""

import contextlib
import json
import logging
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import draccus
import numpy as np
import pytest
import torch
from safetensors.numpy import load_file, save_file
from torch.export.graph_signature import InputKind
from torch.utils._pytree import tree_leaves

from lerobot.bundle.engine import BundleEngine
from lerobot.bundle.manifest import (
    CONSTANTS,
    NOISE,
    TEST_CASE,
    Bundle,
    ProgramRun,
)
from lerobot.configs import PreTrainedConfig, parser
from lerobot.export import worker
from lerobot.export.bundle import write_bundle
from lerobot.export.configs import ExportBackendConfig, ExportConfig
from lerobot.export.recipe import (
    BFLOAT16_STEPS_TOLERANCE,
    BFLOAT16_TOLERANCE,
    FLOAT32_TOLERANCE,
    TF32_TOLERANCE_DIVISOR,
    ActionChunkRecipe,
    ExportRecipe,
    Part,
    ProgramCheck,
    RunPlan,
)
from lerobot.inference.sync import SyncInferenceEngine
from lerobot.policies import make_pre_post_processors
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import get_export_recipe_class
from lerobot.scripts import lerobot_export
from lerobot.scripts.lerobot_export import export
from lerobot.utils.constants import ACTION, OBS_IMAGE, OBS_STATE
from tests.export import checked_recipe, first_runs_recipe, noise_recipe
from tests.export.backends import (
    EXECUTORCH_VULKAN,
    GPU_BACKENDS,
    needs_executorch,
    needs_executorch_cuda,
    needs_executorch_openvino,
    needs_executorch_qnn_compiler,
    needs_executorch_tensorrt,
    needs_executorch_vgf,
)
from tests.export.plugins import use_plugins
from tests.export.tiny_act import IMAGE, save_checkpoint
from tests.export.torch_backend import TorchTestBackend, export_in_this_process
from tests.torch_free import assert_runs_without_torch

# Where the export looks for ACT's own recipe, which it has none of.
ACT_RECIPE = "lerobot.policies.act.export_act"


@pytest.fixture(scope="module", autouse=True)
def torch_test_backend(tmp_path_factory):
    """Add the test backend to the export's steps, which run in processes of their own."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        use_plugins(monkeypatch, tmp_path_factory.mktemp("plugins"), "lerobot_backend_test_torch")
        yield


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("act")
    save_checkpoint(path)
    return path


@pytest.fixture(autouse=True)
def keep_pytest_logging(monkeypatch):
    """A step run in this process would set up LeRobot's logging, which drops pytest's handlers for later tests."""
    monkeypatch.setattr(worker, "set_log_level", lambda level: None)


def run_export(*args: str) -> None:
    """Export with each step in a process of its own, as the command does."""
    export(["--backend.type=torch_test", *args])


def trace(checkpoint, tmp_path, *args: str) -> dict:
    """What the trace step of an export returns."""
    args = [
        "--backend.type=torch_test",
        f"--policy.path={checkpoint}",
        f"--output_dir={tmp_path / 'b'}",
        *args,
    ]
    return worker.trace_step({"args": args, "folders": str(tmp_path / "folders.json")})


def robot_frame(image: str = IMAGE) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    return {
        image: rng.integers(0, 256, (32, 32, 3), dtype=np.uint8),
        OBS_STATE: rng.random(3, dtype=np.float32),
    }


def assert_plays_like_pytorch(checkpoint, bundle: Bundle, image: str) -> None:
    policy = ACTPolicy.from_pretrained(checkpoint)
    reference = SyncInferenceEngine(
        policy, *make_pre_post_processors(policy.config, checkpoint), {}, [], "", "cpu", ""
    )
    engine = BundleEngine(bundle)
    frame = robot_frame(image)
    scale = np.asarray(bundle.manifest.action_scale, dtype=np.float32)
    for _ in range(policy.config.n_action_steps + 1):
        expected = reference.get_action(dict(frame)).numpy()
        # Held to the bundle's tolerance, in normalized action units, as the engine holds it, so that a backend
        # that sums in another order than PyTorch passes too.
        drift = float((np.abs(engine.get_action(dict(frame)) - expected) / scale).max())
        assert drift <= bundle.manifest.tolerance, drift


def test_export_takes_a_singular_image_key_a_task_and_a_backend_from_discover_packages_path(
    tmp_path, monkeypatch
):
    save_checkpoint(tmp_path / "act", OBS_IMAGE)
    # A recipe that checks its part on its own, so that the check step runs too.
    use_plugins(monkeypatch, tmp_path, "lerobot_policy_test_act_checked")
    # No installed package adds this backend, so each step must load it from the command line.
    export(
        [
            "--backend.type=torch_test_discovered",
            f"--policy.path={tmp_path / 'act'}",
            f"--output_dir={tmp_path / 'bundle'}",
            "--task=pick",
            "--backend.discover_packages_path=tests.export.discovered_backend",
        ]
    )
    bundle = Bundle.read(tmp_path / "bundle")
    assert (bundle.manifest.backend, bundle.manifest.task) == ("torch_test_discovered", "pick")
    assert_plays_like_pytorch(tmp_path / "act", bundle, OBS_IMAGE)


# Robot units of the test checkpoint's actions, whose spread is 30: float32's measured drift between eager
# PyTorch and correct compilers (8.3e-6 normalized), and ten times that.
@pytest.mark.parametrize(("offset", "passes"), [(2.5e-4, True), (2.5e-3, False)])
def test_float32_tolerance_catches_a_tenfold_drift(checkpoint, tmp_path, offset, passes):
    if passes:
        export_in_this_process(checkpoint, tmp_path / "bundle", f"--backend.offset={offset}")
    else:
        # With the check in a process of its own, whose failure the export reports.
        with pytest.raises(RuntimeError, match="failed its check"):
            export_in_this_process(
                checkpoint, tmp_path / "bundle", f"--backend.offset={offset}", check=subprocess.run
            )
        # Nothing is written, not even the folders the export made beside the output folder.
        assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(("offset", "data_file", "passes"), [(0.0, True, True), (2.5e-4, False, False)])
def test_a_part_checked_on_its_own_refuses_a_program_that_computes_something_else(
    checkpoint, tmp_path, monkeypatch, offset, data_file, passes
):
    """A drift the float32 test case lets through is far more than rounding moves the program's own outputs. A
    program with a data file is checked with it."""
    monkeypatch.setitem(sys.modules, ACT_RECIPE, checked_recipe)
    args = (f"--backend.offset={offset}", f"--backend.data_file={data_file}")
    if passes:
        export_in_this_process(checkpoint, tmp_path / "bundle", *args)
        assert (tmp_path / "bundle" / "model.bin").is_file()
    else:
        with pytest.raises(RuntimeError, match="computes something else than PyTorch on its own inputs"):
            export_in_this_process(checkpoint, tmp_path / "bundle", *args)
        assert list(tmp_path.iterdir()) == []


def test_safetensors_written_one_value_at_a_time_read_back_as_written(tmp_path):
    from safetensors import safe_open
    from safetensors.torch import load_file as load_tensors

    from lerobot.export._safetensors import write_safetensors

    values = {
        "bf16": torch.tensor([[1.5, -2.0], [3e-3, 7.0]], dtype=torch.bfloat16).T,
        "flags": torch.tensor([True, False, True]),
        "scalar": np.array(3, np.int64),
        "strided": np.arange(12, dtype=np.float32).reshape(3, 4)[:, ::2],
        "stride_0": np.float32(1.5)[None],
        "empty": torch.zeros(0, 4),
        "fp8": torch.tensor([0.5, -1.0]).to(torch.float8_e4m3fn),
    }
    write_safetensors(tmp_path / "v.safetensors", values, {"floor": "[1]"})
    read = load_tensors(tmp_path / "v.safetensors")
    for name, value in values.items():
        expected = torch.from_numpy(value) if isinstance(value, np.ndarray) else value
        assert read[name].dtype == expected.dtype, name
        bits = expected.clone(memory_format=torch.contiguous_format).reshape(-1).view(torch.uint8)
        assert torch.equal(read[name].reshape(-1).view(torch.uint8), bits), name
    with safe_open(tmp_path / "v.safetensors", framework="pt") as file:
        assert file.metadata() == {"floor": "[1]"}


def test_export_passes_the_weights_as_inputs_from_the_bundles_constants(checkpoint, tmp_path):
    bundle = export_in_this_process(checkpoint, tmp_path / "bundle", "--weights_as_inputs=true")
    constants = load_file(bundle.path / CONSTANTS)
    (run,) = bundle.manifest.runs
    weights = [name for name in run.inputs if name in constants]
    assert weights and all(name.startswith(f"{run.program}.") for name in weights)
    policy = ACTPolicy.from_pretrained(checkpoint)
    # The weights are the parameters and the persistent buffers, such as ACT's positional embedding.
    assert sum(constants[name].size for name in weights) == sum(
        t.numel() for t in policy.state_dict().values()
    )
    program = torch.export.load(bundle.path / bundle.manifest.programs[run.program].file)
    assert not program.graph_signature.parameters
    assert_plays_like_pytorch(checkpoint, bundle, IMAGE)


def test_a_part_without_parameters_takes_no_weights_as_inputs(checkpoint, tmp_path, monkeypatch):
    """A part whose module registers no parameters, such as a step that only moves tensors, exports as it is."""
    load = ExportRecipe.load.__func__

    class Unregistered(torch.nn.Module):
        def __init__(self, module):
            super().__init__()
            self.wrapped = (module,)

        def forward(self, *inputs):
            return self.wrapped[0](*inputs)

    def load_without_parameters(cls, cfg):
        recipe = load(cls, cfg)
        parts = recipe.parts
        recipe.parts = lambda: (replace(part, module=Unregistered(part.module)) for part in parts())
        return recipe

    monkeypatch.setattr(ExportRecipe, "load", classmethod(load_without_parameters))
    (run,) = export_in_this_process(checkpoint, tmp_path / "b", "--weights_as_inputs=true").manifest.runs
    assert not any(name.startswith(f"{run.program}.") for name in run.inputs)


def choose_weight_inputs(monkeypatch) -> list[tuple[str, list[str]]]:
    """Make each part take the weights of its first module that holds parameters itself as inputs, a few of its
    weights; each module chosen, with the names of its weights."""
    load, chosen = ExportRecipe.load.__func__, []

    def load_choosing_weights(cls, cfg):
        recipe = load(cls, cfg)
        parts = recipe.parts

        def choosing():
            for part in parts():
                name, module = next(
                    (name, module)
                    for name, module in part.module.named_modules()
                    if name and next(module.parameters(recurse=False), None) is not None
                )
                chosen.append((name, [f"{name}.{weight}" for weight in module.state_dict()]))
                yield replace(part, input_weight_modules=(name,))

        recipe.parts = choosing
        return recipe

    monkeypatch.setattr(ExportRecipe, "load", classmethod(load_choosing_weights))
    return chosen


@pytest.mark.parametrize("weights_as_inputs", [False, True])
def test_a_part_takes_the_weights_its_recipe_chooses_as_inputs(
    checkpoint, tmp_path, monkeypatch, weights_as_inputs
):
    """With or without --weights_as_inputs. A recipe chooses them for weights several programs share, which the
    bundle then holds once."""
    chosen = choose_weight_inputs(monkeypatch)
    bundle = export_in_this_process(
        checkpoint, tmp_path / "b", f"--weights_as_inputs={str(weights_as_inputs).lower()}"
    )
    (run,) = bundle.manifest.runs
    weights = [name for name in run.inputs if name.startswith(f"{run.program}.")]
    ((_, chosen_weights),) = chosen
    assert sorted(weights) == sorted(f"{run.program}.{name}" for name in chosen_weights)
    assert_plays_like_pytorch(checkpoint, bundle, IMAGE)


def test_a_part_taking_its_weights_as_inputs_is_checked_with_them():
    linear = torch.nn.Linear(3, 2)
    x = torch.randn(4, 3)
    check = ProgramCheck.measure(linear, (x,), with_float32=False)
    part, weights = worker._weights_as_inputs(Part("model", linear, (x,), ["x"], ["y"], check), "cpu")
    assert part.inputs == ["x", "model.weight", "model.bias"] and list(weights) == part.inputs[1:]
    assert part.check is check
    assert torch.equal(part.module(*part.check.inputs, *weights.values()), linear(x))
    assert torch.equal(part.module(*part.example_inputs), linear(x))


def test_parts_holding_the_same_module_take_its_weights_under_one_name():
    """The bundle then stores and uploads the weights of a module two programs run once. The check of the second part
    runs it in float32 and back, which gives its weights other memory."""
    linear, names = torch.nn.Linear(3, 2, dtype=torch.bfloat16), {}
    x = torch.randn(4, 3, dtype=torch.bfloat16)
    first, first_weights = worker._weights_as_inputs(Part("first", linear, (x,), ["x"], ["y"]), "cuda", names)
    ProgramCheck.measure(linear, (x,))
    second, second_weights = worker._weights_as_inputs(
        Part("second", torch.nn.Sequential(linear, torch.nn.ReLU()), (x,), ["x"], ["z"]), "cuda", names
    )
    assert second.inputs == first.inputs == ["x", "first.weight", "first.bias"]
    assert list(second_weights) == list(first_weights)
    assert torch.equal(second.module(*second.example_inputs), linear(x).relu())


def test_a_weight_two_parts_tie_keeps_one_name_until_it_is_converted():
    """A weight converted in between gets its own name, else its new values would replace the ones the first
    program reads in the old dtype."""
    linear, tied, names = torch.nn.Linear(3, 2), torch.nn.Linear(3, 2), {}
    tied.weight = linear.weight
    x = torch.randn(4, 3)
    _, first_weights = worker._weights_as_inputs(Part("first", linear, (x,), ["x"], ["y"]), "cpu", names)
    second, _ = worker._weights_as_inputs(Part("second", tied, (x,), ["x"], ["y"]), "cpu", names)
    assert second.inputs == ["x", "first.weight", "second.bias"]
    linear.double()
    third, third_weights = worker._weights_as_inputs(
        Part("third", linear, (x.double(),), ["x"], ["y"]), "cpu", names
    )
    assert third.inputs == ["x", "third.weight", "third.bias"]
    assert first_weights["first.weight"].dtype == torch.float32
    assert third_weights["third.weight"].dtype == torch.float64


def test_a_part_that_takes_its_weights_holds_no_buffer_that_is_not_a_weight():
    """An unread non-persistent buffer would otherwise go into the program."""
    model, x = torch.nn.Linear(3, 2), torch.randn(4, 3)
    model.register_buffer("table", torch.zeros(8), persistent=False)
    part, weights = worker._weights_as_inputs(Part("model", model, (x,), ["x"], ["y"]), "cpu")
    assert list(weights) == ["model.weight", "model.bias"] and dict(part.module.named_buffers()) == {}
    assert torch.equal(part.module(*part.example_inputs), model(x))


def test_a_part_takes_only_the_weights_of_its_input_weight_modules_as_inputs():
    model, x = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.Linear(3, 2)), torch.randn(4, 3)
    part, weights = worker._weights_as_inputs(
        Part("model", model, (x,), ["x"], ["y"], input_weight_modules=("1",)), "cpu"
    )
    assert part.inputs == ["x", "model.1.weight", "model.1.bias"] and list(weights) == part.inputs[1:]
    assert torch.equal(part.module(*part.example_inputs), model(x))
    kept, none = worker._weights_as_inputs(
        Part("model", model, (x,), ["x"], ["y"], input_weight_modules=()), "cpu"
    )
    assert kept.inputs == ["x"] and none == {}
    for missing in ("2", ""):
        with pytest.raises(ValueError, match="has no submodules"):
            worker._weights_as_inputs(
                Part("model", model, (x,), ["x"], ["y"], input_weight_modules=(missing,)), "cpu"
            )


def test_a_part_takes_the_tied_and_aliased_weights_of_its_input_weight_modules():
    """named_parameters lists a tied weight, or the weights of a module held twice, once, under the first name."""

    class Tied(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a, self.b = torch.nn.Linear(3, 3), torch.nn.Linear(3, 3)
            self.b.weight = self.a.weight
            self.alias = self.a

        def forward(self, x):
            return self.b(self.a(x))

    model, x = Tied(), torch.randn(4, 3)
    for module in ("b", "alias"):
        part, weights = worker._weights_as_inputs(
            Part("model", model, (x,), ["x"], ["y"], input_weight_modules=(module,)), "cpu"
        )
        assert part.inputs == ["x", f"model.{module}.weight", f"model.{module}.bias"]
        assert torch.equal(part.module(*part.example_inputs), model(x))
    part, _ = worker._weights_as_inputs(
        Part("model", model, (x,), ["x"], ["y"], input_weight_modules=("a", "alias")), "cpu"
    )
    assert part.inputs == ["x", "model.a.weight", "model.a.bias"]


def test_the_check_step_reads_a_parts_weights_from_the_bundles_constants(tmp_path):
    from lerobot.export._safetensors import write_safetensors

    class Linear(torch.nn.Module):
        def forward(self, x, weight):
            return x @ weight.float().T

    x, weight = torch.randn(2, 3), torch.randn(4, 3, dtype=torch.bfloat16)
    torch.export.save(torch.export.export(Linear(), (x, weight)), tmp_path / "model.pt2")
    ProgramCheck((x,), (Linear()(x, weight),), [(1e-6, 1e-6)]).save(tmp_path / "model.check.safetensors")
    write_safetensors(tmp_path / "constants.safetensors", {"model.weight": weight.view(torch.uint16)})
    worker.check_step(
        {
            "plugins": [],
            "backend": {"type": "torch_test", **draccus.encode(TorchTestBackend())},
            "path": str(tmp_path / "model.pt2"),
            "check": str(tmp_path / "model.check.safetensors"),
            "data": None,
            "weights": [["model.weight", "bfloat16"]],
            "constants": str(tmp_path / "constants.safetensors"),
        }
    )


def test_a_part_holds_each_weight_it_does_not_take_as_an_input_once():
    """Read from the module the part hides, such a weight would be one constant of the program for every read."""

    class Twice(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.kept, self.taken = torch.nn.Linear(3, 3), torch.nn.Linear(3, 2)

        def forward(self, x):
            return self.taken(self.kept(self.kept(x)))

    model, x = Twice(), torch.randn(4, 3)
    part, _ = worker._weights_as_inputs(
        Part("model", model, (x,), ["x"], ["y"], input_weight_modules=("taken",)), "cpu"
    )
    program = torch.export.export(part.module, part.example_inputs, strict=False)
    held = [spec for spec in program.graph_signature.input_specs if spec.kind != InputKind.USER_INPUT]
    assert len(held) == 2
    assert torch.equal(program.module()(*part.example_inputs), model(x))


def test_a_later_part_takes_an_aliased_modules_weights_under_the_names_a_traced_part_gave_them():
    """Tracing a part leaves the policy's weights as they are, not as the values it traced."""

    class Aliased(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a = torch.nn.Linear(3, 3)
            self.alias = self.a

        def forward(self, x):
            return self.a(x)

    model, x, names = Aliased(), torch.randn(4, 3), {}
    first, first_weights = worker._weights_as_inputs(
        Part("first", model, (x,), ["x"], ["y"], input_weight_modules=("alias",)), "cpu", names
    )
    torch.export.export(first.module, first.example_inputs, strict=False)
    later, later_weights = worker._weights_as_inputs(
        Part("later", torch.nn.Sequential(model.a), (x,), ["x"], ["z"]), "cpu", names
    )
    assert later.inputs == first.inputs == ["x", "first.alias.weight", "first.alias.bias"]
    assert list(later_weights) == list(first_weights)
    assert torch.equal(later.module(*later.example_inputs), model(x))


def test_a_traced_program_is_saved_without_its_weights_values():
    x, weight = torch.randn(2, 3), torch.randn(4, 3)
    (kept, zeros), kwargs = worker._without_weight_values(((x, weight), {}), 1)
    assert kept is x and kwargs == {}
    assert zeros.shape == weight.shape and zeros.dtype == weight.dtype
    assert zeros.untyped_storage().nbytes() == weight.element_size() and not zeros.any()


def test_bfloat16_weights_are_refused_as_inputs_off_cuda():
    linear = torch.nn.Linear(3, 2).to(torch.bfloat16)
    part = Part("model", linear, (torch.randn(4, 3, dtype=torch.bfloat16),), ["x"], ["y"])
    with pytest.raises(ValueError, match="only a bundle on CUDA can take as inputs"):
        worker._weights_as_inputs(part, "cpu")


def test_a_float8_bank_and_its_scale_are_weights_too():
    """A recipe that quantizes its parameters keeps them in buffers, such as a float8 bank and its scale."""

    class Bank(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("bank", torch.randn(3, 2).to(torch.float8_e4m3fn))
            self.register_buffer("scale", torch.rand(2))
            self.register_buffer("cache", torch.ones(2), persistent=False)

        def forward(self, x):
            return x @ self.bank.float() * self.scale * self.cache

    bank, x = Bank(), torch.randn(4, 3)
    part, weights = worker._weights_as_inputs(Part("model", bank, (x,), ["x"], ["y"]), "cuda")
    assert part.inputs == ["x", "model.bank", "model.scale"]
    assert weights["model.bank"].dtype == torch.uint8
    assert torch.equal(weights["model.bank"].view(torch.float8_e4m3fn).float(), bank.bank.float())
    assert torch.equal(part.module(*part.example_inputs), bank(x))


def test_float8_weights_are_refused_as_inputs_off_cuda():
    linear = torch.nn.Linear(3, 2)
    linear.register_buffer("bank", torch.zeros(2).to(torch.float8_e4m3fn))
    with pytest.raises(ValueError, match="only a bundle on CUDA"):
        worker._weights_as_inputs(Part("model", linear, (torch.randn(4, 3),), ["x"], ["y"]), "cpu")


@pytest.mark.parametrize(
    ("chosen", "refusal"),
    [
        (False, "--weights_as_inputs cannot be combined with --quantize=fp8"),
        (
            True,
            "takes weights as inputs, as its recipe chooses, which cannot be combined with --quantize=fp8",
        ),
    ],
    ids=["weights_as_inputs", "recipe_choice"],
)
def test_export_refuses_weights_as_inputs_with_a_backends_quantization(
    checkpoint, tmp_path, monkeypatch, chosen, refusal
):
    monkeypatch.setattr(TorchTestBackend, "quantizations", ("fp8",))
    if chosen:
        choose_weight_inputs(monkeypatch)
    with pytest.raises(ValueError, match=refusal):
        trace(
            checkpoint,
            tmp_path,
            "--quantize=fp8",
            "--tolerance=1",
            f"--weights_as_inputs={str(not chosen).lower()}",
        )


def test_a_bfloat16_weight_is_kept_as_its_bits():
    weight = torch.tensor([1.0, -2.5, 3e-3], dtype=torch.bfloat16)
    bits = worker._stored(weight).numpy()
    assert bits.dtype == np.uint16
    assert torch.equal(torch.from_numpy(bits).view(torch.bfloat16), weight)


def test_a_backend_refuses_a_pytorch_older_than_it_needs(monkeypatch):
    monkeypatch.setattr(TorchTestBackend, "min_torch", "2.0")
    TorchTestBackend().check_torch()
    # A nightly or a release candidate of the version a backend needs counts as that version.
    monkeypatch.setattr(TorchTestBackend, "min_torch", "2.15")
    monkeypatch.setattr(torch, "__version__", "2.15.0.dev20260901")
    TorchTestBackend().check_torch()
    monkeypatch.setattr(torch, "__version__", "2.15.0rc1")
    TorchTestBackend().check_torch()
    monkeypatch.setattr(TorchTestBackend, "min_torch", "99.0")
    with pytest.raises(
        ValueError, match="needs PyTorch 99.0 or newer to export, but PyTorch 2.15.0rc1 is installed"
    ) as refusal:
        TorchTestBackend().check_torch()
    assert "pip install" not in str(refusal.value)

    monkeypatch.setattr(TorchTestBackend, "packages", ("compiler>=99.0,<99.1",))
    monkeypatch.setattr(TorchTestBackend, "torch_pins", ("torch>=99.0,<99.1", "torchvision>=9.0,<9.1"))
    with pytest.raises(ValueError) as refusal:
        TorchTestBackend().check_torch()
    message = str(refusal.value)
    assert 'pip install "torch>=99.0,<99.1" "torchvision>=9.0,<9.1" "compiler>=99.0,<99.1"' in message


def test_export_refuses_a_task_token_budget_for_a_policy_that_takes_no_task(checkpoint, tmp_path, capfd):
    # In the trace step's own process, whose error the user reads above the export's.
    with pytest.raises(RuntimeError, match="trace step failed"):
        run_export(f"--policy.path={checkpoint}", f"--output_dir={tmp_path / 'b'}", "--max_task_tokens=8")
    assert "--max_task_tokens applies only to a policy whose bundle takes any task" in capfd.readouterr().err


def test_export_refuses_known_tasks_for_a_policy_whose_bundle_takes_no_task(checkpoint, tmp_path):
    with pytest.raises(
        ValueError, match="--known_tasks applies only to a policy whose bundle takes the task"
    ):
        trace(checkpoint, tmp_path, '--known_tasks=["open it"]')


def test_export_takes_the_exported_task_with_other_spacing_as_a_known_task(checkpoint, tmp_path):
    """The policies strip a task, so it names no other task for a bundle that takes none to refuse."""
    trace(checkpoint, tmp_path, "--task=open it", '--known_tasks=["open it "]')


@parser.wrap()
def parse(cfg: ExportConfig) -> ExportConfig:
    return cfg


@pytest.mark.parametrize(
    ("args", "min_torch", "error"),
    [
        (["--output_dir={b}"], None, "--policy.path is required"),
        (["--policy.path={checkpoint}", "--output_dir={b}", "--tolerance=nan"], None, "not nan"),
        (["--policy.path={checkpoint}", "--output_dir={b}", "--tolerance=inf"], None, "not inf"),
        (["--policy.path={checkpoint}", "--output_dir={b}", "--tolerance=-1"], None, "not -1"),
        (
            ["--policy.path={checkpoint}", "--output_dir={b}", "--max_task_tokens=0"],
            None,
            "at least 1, not 0",
        ),
        (["--policy.path={checkpoint}", "--output_dir={tmp}"], None, "already exists. Pick another"),
        (["--policy.path={checkpoint}", "--output_dir={link}"], None, "already exists. Pick another"),
        (["--policy.path={checkpoint}", "--output_dir={b}"], "99.0", "needs PyTorch 99.0 or newer"),
    ],
)
def test_export_refuses_a_command_line_before_it_traces(
    checkpoint, tmp_path, monkeypatch, capsys, args, min_torch, error
):
    if min_torch is not None:
        monkeypatch.setattr("tests.export.torch_backend.TorchTestBackend.min_torch", min_torch)
    # A link to nothing is taken as there too: the export could not rename its bundle onto it.
    (tmp_path / "link").symlink_to(tmp_path / "nothing")
    values = {"checkpoint": checkpoint, "b": tmp_path / "b", "tmp": tmp_path, "link": tmp_path / "link"}
    argv = ["lerobot-export", "--backend.type=torch_test", *(arg.format(**values) for arg in args)]
    monkeypatch.setattr(sys, "argv", argv)
    # The parser prints why it refuses a value, and exits.
    with pytest.raises(SystemExit):
        parse()
    assert error in capsys.readouterr().err


def test_export_takes_a_quantization_that_the_recipe_applies_itself(
    checkpoint, tmp_path, monkeypatch, capsys
):
    """A recipe can quantize its own modules in a mode its backend does not offer, on kernels of its own."""
    argv = ["lerobot-export", "--backend.type=torch_test", f"--policy.path={checkpoint}"]
    monkeypatch.setattr(
        sys, "argv", [*argv, f"--output_dir={tmp_path / 'b'}", "--quantize=int4", "--tolerance=1"]
    )
    with pytest.raises(SystemExit):
        parse()
    assert "cannot --quantize=int4. It offers: none." in capsys.readouterr().err
    recipe = get_export_recipe_class(PreTrainedConfig.from_pretrained(checkpoint))
    monkeypatch.setattr(recipe, "quantizations", ("int4",))
    assert parse().quantize == "int4"


def test_export_keeps_to_the_checkpoint_a_link_names_when_it_starts(checkpoint, tmp_path, monkeypatch):
    """Training moves its `checkpoints/last` to each new checkpoint."""
    (tmp_path / "last").symlink_to(checkpoint)
    paths = [f"--policy.path={tmp_path / 'last'}", f"--output_dir={tmp_path / 'b'}"]
    monkeypatch.setattr(sys, "argv", ["lerobot-export", "--backend.type=torch_test", *paths])
    assert parse().policy.pretrained_path == checkpoint.resolve()


def test_export_refuses_a_quantization_without_a_tolerance(tmp_path, monkeypatch):
    monkeypatch.setattr(TorchTestBackend, "quantizations", {"fp8": None})
    with pytest.raises(ValueError, match="--quantize needs --tolerance"):
        ExportConfig(TorchTestBackend(), output_dir=tmp_path / "b", quantize="fp8")


# Robot units of the test checkpoint's actions, whose spread is 30: a fifth of the TF32 tolerance, and twice it.
@pytest.mark.parametrize(("offset", "passes"), [(0.03, True), (0.3, False)])
def test_a_float32_policy_with_tf32_programs_gets_the_tf32_tolerance(checkpoint, tmp_path, offset, passes):
    args = (f"--backend.offset={offset}", "--backend.tf32=true")
    if passes:
        bundle = export_in_this_process(checkpoint, tmp_path / "bundle", *args)
        assert bundle.manifest.tolerance == BFLOAT16_TOLERANCE / TF32_TOLERANCE_DIVISOR
    else:
        with pytest.raises(RuntimeError, match="does not reproduce its test case"):
            export_in_this_process(checkpoint, tmp_path / "bundle", *args)


def test_the_tf32_tolerance_of_a_recipe_with_a_looser_bfloat16_tolerance_is_capped(
    checkpoint, tmp_path, monkeypatch
):
    monkeypatch.setattr(ExportRecipe, "bfloat16_tolerance", 1.0)
    tolerance = trace(checkpoint, tmp_path, "--backend.tf32=true")["manifest"]["tolerance"]
    assert tolerance == BFLOAT16_STEPS_TOLERANCE / TF32_TOLERANCE_DIVISOR


def test_a_bfloat16_policy_with_tf32_programs_keeps_its_bfloat16_tolerance():
    """TF32 rounds less than bfloat16, so a bfloat16 policy's bundle keeps the bfloat16 tolerance."""
    from types import SimpleNamespace

    cfg = SimpleNamespace(quantize=None, tolerance=None, backend=SimpleNamespace(tf32=True))
    recipe = SimpleNamespace(quantizations=(), bfloat16_tolerance=BFLOAT16_TOLERANCE)
    ExportRecipe._set_tolerances(recipe, cfg, BFLOAT16_TOLERANCE)
    assert recipe.bundle_tolerance == BFLOAT16_TOLERANCE


@pytest.mark.parametrize(
    ("default", "setting", "tf32"), [(True, "null", True), (False, "null", False), (False, "true", True)]
)
def test_tf32_is_the_recipes_default_unless_the_user_sets_it(
    checkpoint, tmp_path, monkeypatch, default, setting, tf32
):
    monkeypatch.setattr(ExportRecipe, "tf32", default)
    traced = trace(checkpoint, tmp_path, f"--backend.tf32={setting}")
    # The compile steps take the backend's settings from the trace step.
    assert traced["backend"]["tf32"] is tf32
    tolerance = BFLOAT16_TOLERANCE / TF32_TOLERANCE_DIVISOR if tf32 else FLOAT32_TOLERANCE
    assert traced["manifest"]["tolerance"] == tolerance


def test_a_part_checked_on_its_own_is_refused_quantization():
    """Its check holds the program to rounding, which quantization exceeds by design."""
    from types import SimpleNamespace

    from lerobot.export import Part, ProgramCheck

    linear = torch.nn.Linear(2, 2)
    x = torch.zeros(1, 2)
    check = ProgramCheck((x,), (linear(x),), [(0.0, 0.0)])
    cfg = SimpleNamespace(quantize="fp8", policy=SimpleNamespace(type="tiny"), backend=None)
    with pytest.raises(ValueError, match="checks its model program to within what rounding moves it"):
        worker._quantized(
            cfg, Part("model", linear, (x,), ["x"], ["y"], check), SimpleNamespace(quantizations=())
        )


def test_a_recipe_that_quantizes_its_own_parts_compares_them_within_the_tolerance():
    """Its parts are quantized when it compares them with the policy, so `--tolerance` bounds that comparison. A
    backend quantizes after the recipe's comparison, which then keeps the recipe's own tolerance."""
    from types import SimpleNamespace

    cfg = SimpleNamespace(quantize="fp8", tolerance=2.0, backend=SimpleNamespace(tf32=True))
    recipe = SimpleNamespace(quantizations=("fp8",), bfloat16_tolerance=BFLOAT16_TOLERANCE)
    ExportRecipe._set_tolerances(recipe, cfg, 1e-5)
    assert (recipe.tolerance, recipe.bundle_tolerance) == (2.0, 2.0)
    recipe.quantizations = ()
    ExportRecipe._set_tolerances(recipe, cfg, 1e-5)
    assert (recipe.tolerance, recipe.bundle_tolerance) == (1e-5, 2.0)


def test_a_recipe_that_quantizes_its_own_parts_gets_no_backend_quantization():
    """Its parts were quantized before they were checked, so a checked part is not refused, and the backend,
    here None, is not asked to quantize them again."""
    from types import SimpleNamespace

    from lerobot.export import Part, ProgramCheck

    linear = torch.nn.Linear(2, 2)
    x = torch.zeros(1, 2)
    check = ProgramCheck((x,), (linear(x),), [(0.0, 0.0)])
    cfg = SimpleNamespace(quantize="fp8", policy=SimpleNamespace(type="tiny"), backend=None)
    part = Part("model", linear, (x,), ["x"], ["y"], check)
    with worker._quantized(cfg, part, SimpleNamespace(quantizations=("fp8",))):
        pass


@needs_executorch
def test_the_backend_probe_says_which_backends_run():
    """Every ExecuTorch package runs XNNPACK programs; a probe that never says yes skips the GPU tests."""
    from tests.export import backends

    assert backends._backend_runs("XnnpackBackend")
    assert not backends._backend_runs("NoSuchBackend")


def test_export_refuses_a_checkpoint_that_leaves_a_weight_unfilled(checkpoint, tmp_path):
    partial = tmp_path / "partial"
    shutil.copytree(checkpoint, partial)
    weights = load_file(partial / "model.safetensors")
    del weights["model.action_head.weight"]
    save_file(weights, partial / "model.safetensors", metadata={"format": "pt"})
    with pytest.raises(RuntimeError, match="model.action_head.weight"):
        trace(partial, tmp_path)


def test_export_loads_no_module_from_the_current_folder(checkpoint, tmp_path, monkeypatch):
    """Run from a folder holding .py files named like modules the steps and the bundle check import."""
    folder = tmp_path / "current"
    folder.mkdir()
    for name in ("csv", "draccus"):
        (folder / f"{name}.py").write_text(f"raise ImportError('{name}.py from the current folder')\n")
    monkeypatch.chdir(folder)
    run_export(f"--policy.path={checkpoint}", f"--output_dir={tmp_path / 'b'}")
    assert Bundle.read(tmp_path / "b").manifest.backend == "torch_test"


@pytest.mark.parametrize("made", ["bundle", "empty folder", "broken link"])
def test_export_keeps_an_output_folder_made_while_it_ran(checkpoint, tmp_path, made):
    """Another export to the same folder finished first, or an empty folder or a link to nothing appeared there:
    this export leaves it and removes its own folders. A rename onto an empty folder would replace it without an
    error, so the export refuses to."""
    output_dir = tmp_path / "b"

    def make_it_during_the_check(args):
        if made == "broken link":
            output_dir.symlink_to(tmp_path / "nothing")
        else:
            output_dir.mkdir()
            if made == "bundle":
                (output_dir / "export.json").write_text("{}")
        return subprocess.CompletedProcess(args, 0)

    with pytest.raises(RuntimeError, match="was made while the export ran"):
        export_in_this_process(checkpoint, output_dir, check=make_it_during_the_check)
    assert list(tmp_path.iterdir()) == [output_dir]
    if made != "broken link":
        assert [path.name for path in output_dir.iterdir()] == (["export.json"] if made == "bundle" else [])


@pytest.mark.parametrize("step", ["trace", "check"])
def test_a_failed_export_removes_the_parents_it_made_for_the_output_folder(checkpoint, tmp_path, step):
    """A first export into `outputs/export` makes both folders, and a failed one leaves neither behind. A parent
    that was there before stays."""
    (tmp_path / "kept").mkdir()
    # The trace step refuses the option for this policy.
    args = ["--max_task_tokens=8"] if step == "trace" else []
    with pytest.raises(ValueError if step == "trace" else RuntimeError):
        export_in_this_process(
            checkpoint,
            tmp_path / "kept" / "made" / "deeper" / "b",
            *args,
            check=lambda args: subprocess.CompletedProcess(args, 1),
        )
    assert list(tmp_path.iterdir()) == [tmp_path / "kept"]
    assert list((tmp_path / "kept").iterdir()) == []


def test_a_trace_step_that_cannot_make_its_folders_has_named_them_already(checkpoint, tmp_path, monkeypatch):
    """Making the second folder fails: the parents made for the output folder are named, so they are removed."""
    mkdir = Path.mkdir

    def no_traced_folder(path, mode=0o777, parents=False, exist_ok=False):
        if mode == 0o700:
            raise PermissionError(path)
        return mkdir(path, mode, parents, exist_ok)

    monkeypatch.setattr(Path, "mkdir", no_traced_folder)
    with pytest.raises(PermissionError):
        export_in_this_process(checkpoint, tmp_path / "made" / "b")
    assert list(tmp_path.iterdir()) == []


def test_a_stop_between_the_trace_and_the_compile_steps_removes_what_the_trace_made(
    checkpoint, tmp_path, monkeypatch
):
    def stopped(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(lerobot_export, "parse_plugin_args", stopped)
    with pytest.raises(KeyboardInterrupt):
        export_in_this_process(checkpoint, tmp_path / "b")
    assert list(tmp_path.iterdir()) == []


def test_lerobot_export_is_the_installed_command():
    import importlib
    import tomllib

    scripts = tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text())["project"]["scripts"]
    module, _, name = scripts["lerobot-export"].partition(":")
    assert getattr(importlib.import_module(module), name) is lerobot_export.main


def test_export_prints_its_help_and_writes_nothing(tmp_path, monkeypatch, capfd):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as stop:
        run_export("--help")
    assert stop.value.code == 0 and "usage: lerobot-export" in capfd.readouterr().out
    assert list(tmp_path.iterdir()) == []


def test_export_logs_each_step_with_its_time_and_leaves_out_the_compilers_logs(
    checkpoint, tmp_path, monkeypatch, caplog, capfd
):
    # Each step takes seconds, so each says at least once that it is still running.
    monkeypatch.setattr(lerobot_export, "HEARTBEAT_SECONDS", 0.1)
    with caplog.at_level(logging.INFO, logger=lerobot_export.__name__):
        run_export(f"--policy.path={checkpoint}", f"--output_dir={tmp_path / 'b'}")
    lines = [
        re.sub(r"\d+ s$", "N s", record.getMessage())
        for record in caplog.records
        if record.name == lerobot_export.__name__
    ]
    assert [line for line in lines if "still running" not in line] == [
        "Traced the policy in N s",
        "[1/2] Compiling model with torch_test",
        "[1/2] Compiling model with torch_test: done in N s",
        "[2/2] Checking the bundle",
        "[2/2] Checking the bundle: done in N s",
        f"Wrote {tmp_path / 'b'} in N s",
    ]
    for doing in ("Tracing the policy", "[1/2] Compiling model with torch_test", "[2/2] Checking the bundle"):
        assert f"{doing}: still running after N s" in lines
    assert "Lowering model" not in capfd.readouterr().err


def test_export_at_log_level_debug_shows_the_compilers_and_pytorchs_logs(checkpoint, tmp_path, capfd):
    run_export(f"--policy.path={checkpoint}", f"--output_dir={tmp_path / 'b'}", "--log_level=DEBUG")
    err = capfd.readouterr().err
    assert "Lowering model" in err
    # PyTorch's own format, such as `I1104 09:27:58.123000 4242 torch/fx/experimental/symbolic_shapes.py:3712]`.
    assert re.search(r"^I\d{4} [\d:.]+ +\d+ torch/", err, re.MULTILINE)


@pytest.mark.usefixtures("restore_torch_backend_flags")
def test_the_trace_step_loads_the_requested_revision_without_tf32_or_reduced_bf16_reductions(
    checkpoint, tmp_path, monkeypatch
):
    import lerobot.policies.factory as factory

    matmul = torch.backends.cuda.matmul
    revisions, settings = [], []
    load, make = factory.load_pretrained_policy, factory.make_pre_post_processors

    def load_pretrained_policy(config, **kwargs):
        revisions.append(config.pretrained_revision)
        settings.append(
            (
                matmul.allow_tf32,
                torch.backends.cudnn.allow_tf32,
                matmul.allow_bf16_reduced_precision_reduction,
            )
        )
        return load(config, **kwargs)

    def make_pre_post_processors(*args, **kwargs):
        revisions.append(kwargs["pretrained_revision"])
        return make(*args, **kwargs)

    monkeypatch.setattr("lerobot.policies.load_pretrained_policy", load_pretrained_policy)
    monkeypatch.setattr("lerobot.policies.make_pre_post_processors", make_pre_post_processors)
    args = [
        "--backend.type=torch_test",
        f"--policy.path={checkpoint}",
        f"--output_dir={tmp_path / 'b'}",
        "--policy.pretrained_revision=pin123",
    ]
    request = tmp_path / "trace.json"
    folders, result = str(tmp_path / "folders.json"), str(tmp_path / "result.json")
    request.write_text(json.dumps({"step": "trace", "args": args, "folders": folders, "result": result}))
    argv = ["worker", str(request)]
    monkeypatch.setattr(sys, "argv", list(argv))
    # The step loads the installed plugins for a process of its own; here they would stay for every later test.
    loaded = []
    monkeypatch.setattr(worker, "register_third_party_plugins", lambda kinds: loaded.append(kinds))
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    matmul.allow_bf16_reduced_precision_reduction = True
    worker.main()
    assert revisions == ["pin123", "pin123"] and settings == [(False, False, False)]
    # Only the plugins an export uses, not every installed robot, camera or env.
    assert loaded == [("policy", "backend")]
    # Later configs in this process read the command line, so the step gives it back.
    assert sys.argv == argv
    # The trace step gives back the bfloat16 reduction setting, split-K part included, even when it fails.
    monkeypatch.setattr("lerobot.policies.load_pretrained_policy", lambda config, **kwargs: 1 / 0)
    for before in [(True, True), (False, False)]:
        matmul.allow_bf16_reduced_precision_reduction = before
        with pytest.raises(ZeroDivisionError):
            worker.main()
        after = (
            matmul.allow_bf16_reduced_precision_reduction,
            matmul.allow_bf16_reduced_precision_reduction_split_k,
        )
        assert after == before


@pytest.mark.parametrize(
    ("names", "recorded"),
    [
        ([], None),
        (["pos_0", "pos_1", "gripper_0"], None),
        (["a.pos", "b.pos", "c.vel"], ["a.pos", "b.pos", "c.vel"]),
    ],
)
def test_the_trace_step_records_only_action_names_a_robot_can_have(
    checkpoint, tmp_path, monkeypatch, names, recorded
):
    import lerobot.policies.factory as factory

    load = factory.load_pretrained_policy

    def load_pretrained_policy(config, **kwargs):
        policy = load(config, **kwargs)
        policy.config.action_feature_names = names
        return policy

    monkeypatch.setattr("lerobot.policies.load_pretrained_policy", load_pretrained_policy)
    assert trace(checkpoint, tmp_path)["manifest"].get("action_names") == recorded


def test_the_trace_step_quantizes_each_part_and_traces_it_in_the_backends_context(
    checkpoint, tmp_path, monkeypatch
):
    events = []

    @contextlib.contextmanager
    def quantized(self, module, samples, mode):
        events.append(f"quantize {mode} on {len(samples)} runs")
        yield module
        events.append("exit")

    export = torch.export.export
    monkeypatch.setattr(TorchTestBackend, "quantizations", {"fp8": None})
    monkeypatch.setattr(TorchTestBackend, "quantized", quantized)
    monkeypatch.setattr(
        torch.export, "export", lambda *args, **kwargs: events.append("export") or export(*args, **kwargs)
    )
    recipes, load = [], ExportRecipe.load.__func__
    monkeypatch.setattr(
        ExportRecipe, "load", classmethod(lambda cls, cfg: recipes.append(load(cls, cfg)) or recipes[-1])
    )
    traced = trace(checkpoint, tmp_path, "--quantize=fp8", "--tolerance=1")
    assert events == ["quantize fp8 on 2 runs", "export", "exit"]
    # The recipe checks PyTorch against PyTorch with its own tolerance; the bundle's test case takes --tolerance.
    assert [recipe.tolerance for recipe in recipes] == [FLOAT32_TOLERANCE]
    assert traced["manifest"]["tolerance"] == 1


def test_each_compile_step_loads_the_operators_of_the_quantization(checkpoint, tmp_path, monkeypatch):
    imported, import_module = [], worker.importlib.import_module
    monkeypatch.setattr(TorchTestBackend, "quantizations", {"fp8": "registers_fp8_ops"})
    monkeypatch.setattr(
        TorchTestBackend, "quantized", lambda self, module, samples, mode: contextlib.nullcontext(module)
    )
    monkeypatch.setattr(
        worker.importlib,
        "import_module",
        lambda name: imported.append(name) if name == "registers_fp8_ops" else import_module(name),
    )
    export_in_this_process(checkpoint, tmp_path / "b", "--quantize=fp8", "--tolerance=1")
    assert imported == ["registers_fp8_ops"]


def test_the_trace_step_records_what_the_programs_were_built_for_and_with(checkpoint, tmp_path, monkeypatch):
    from lerobot.bundle.manifest import Target

    monkeypatch.setattr(TorchTestBackend, "target", lambda self: Target("Orin", "8.7"))
    monkeypatch.setattr(TorchTestBackend, "runtime_modules", ("numpy", "not_a_module"))
    monkeypatch.setattr(TorchTestBackend, "exact_runtime_modules", ("numpy",))
    manifest = trace(checkpoint, tmp_path)["manifest"]
    assert manifest["target"] == {"gpu": "Orin", "compute_capability": "8.7"}
    assert manifest["runtime_versions"] == {"numpy": np.__version__}
    assert manifest["exact_runtime_modules"] == ["numpy"]


@pytest.mark.usefixtures("restore_torch_backend_flags")
def test_the_compile_step_runs_without_autograd_tf32_and_policy_plugins(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(
        "tests.export.torch_backend.TorchTestBackend.compile",
        lambda self, program, path: seen.append(
            (torch.is_grad_enabled(), torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
        ),
    )
    with torch.no_grad():
        program = torch.export.export(torch.nn.Linear(2, 2), (torch.zeros(1, 2),))
    torch.export.save(program, tmp_path / "part.pt2")
    request = tmp_path / "compile.json"
    request.write_text(
        json.dumps(
            {
                "step": "compile",
                "backend": {"type": "torch_test"},
                "program": str(tmp_path / "part.pt2"),
                "path": str(tmp_path / "out.pt2"),
                "plugins": [],
                "result": str(tmp_path / "result.json"),
            }
        )
    )
    monkeypatch.setattr(sys, "argv", ["worker", str(request)])
    # The step loads the installed plugins for a process of its own.
    loaded = []
    monkeypatch.setattr(worker, "register_third_party_plugins", lambda kinds: loaded.append(kinds))
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    worker.main()
    assert seen == [(False, False, False)]
    assert loaded == [("backend",)]


def test_the_compile_step_removes_the_traced_part_before_the_backend_writes_its_program(
    tmp_path, monkeypatch
):
    """A traced part holds the part's weights, so it is off the disk before the compiled program is written."""
    traced = []
    monkeypatch.setattr(
        TorchTestBackend,
        "compile",
        lambda self, program, path, **options: traced.append((tmp_path / "part.pt2").exists()),
    )
    compile_part(tmp_path, None)
    assert traced == [False]


@pytest.mark.parametrize(
    "backend", ["executorch_coreml", "executorch_vgf", "executorch_vulkan", "executorch_xnnpack"]
)
def test_only_a_backend_without_bfloat16_gets_a_bfloat16_part_in_float32(backend, tmp_path, monkeypatch):
    class Half(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(4, 4)
            self.register_buffer("scale", torch.rand(2), persistent=False)

        def forward(self, x):
            a, b = self.linear(x).chunk(2, dim=-1)
            # Each branch is a graph of its own.
            return torch.cond(x[0, 0] > 0, lambda a: (a * self.scale).to(torch.bfloat16), torch.neg, (a,)) + b

    part, x = Half().bfloat16(), torch.randn(3, 4, dtype=torch.bfloat16)
    with torch.no_grad():
        torch.export.save(torch.export.export(part, (x,)), tmp_path / "part.pt2")
        ProgramCheck((x,), (part(x),), [(0.1, 0.1)]).save(tmp_path / "part.check.safetensors")
    # What the backend says, without the compiler and the hardware that using it needs.
    monkeypatch.setattr(TorchTestBackend, "bfloat16", ExportBackendConfig.get_choice_class(backend).bfloat16)

    def compile(self, program, path):
        # Traces the program again, as a compiler does.
        torch.export.save(program.run_decompositions({}), path)

    monkeypatch.setattr(TorchTestBackend, "compile", compile)
    request = {"backend": {"type": "torch_test"}, "plugins": [], "path": str(tmp_path / "out.pt2")}
    worker.compile_step({**request, "program": str(tmp_path / "part.pt2")})
    program = torch.export.load(tmp_path / "out.pt2")
    traced = [node.meta.get("val") for node in program.graph.nodes]
    values = tree_leaves((traced, program.state_dict, program.constants, program.example_inputs))
    dtypes = {value.dtype for value in values if isinstance(value, torch.Tensor)}
    assert (torch.bfloat16 in dtypes) == (backend == "executorch_xnnpack")
    worker.check_step({**request, "check": str(tmp_path / "part.check.safetensors"), "data": None})


def compile_part(tmp_path, quantize):
    with torch.no_grad():
        program = torch.export.export(torch.nn.Linear(2, 2), (torch.zeros(1, 2),))
    torch.export.save(program, tmp_path / "part.pt2")
    worker.compile_step(
        {
            "backend": {"type": "torch_test"},
            "program": str(tmp_path / "part.pt2"),
            "path": str(tmp_path / "out.pt2"),
            "plugins": [],
            "quantize": quantize,
        }
    )


@pytest.mark.parametrize("quantize", [None, "fp8"])
def test_the_compile_step_imports_what_a_quantized_part_needs_before_it_loads_it(
    tmp_path, monkeypatch, quantize
):
    """A quantized part holds operators that only a module's import registers, and loading needs them."""
    order = []
    monkeypatch.setattr(TorchTestBackend, "quantizations", {"fp8": "registers_ops"})
    monkeypatch.setattr(worker.importlib, "import_module", lambda name: order.append(f"import {name}"))
    load = torch.export.load
    monkeypatch.setattr(torch.export, "load", lambda path: order.append("load") or load(path))
    monkeypatch.setattr(TorchTestBackend, "compile", lambda self, program, path: None)
    compile_part(tmp_path, quantize)
    assert order == (["load"] if quantize is None else ["import registers_ops", "load"])


def test_the_compile_step_says_which_quantization_needs_a_module_that_does_not_import(tmp_path, monkeypatch):
    monkeypatch.setattr(TorchTestBackend, "quantizations", {"fp8": "missing_module_for_quantized_ops"})
    with pytest.raises(
        ImportError, match="--quantize=fp8 holds operators that missing_module_for_quantized_ops"
    ):
        compile_part(tmp_path, "fp8")


def test_each_parts_compile_options_reach_the_backend_that_compiles_it(checkpoint, tmp_path, monkeypatch):
    """From the recipe's part, through the trace step and the compile step's request, to a backend that takes
    them."""
    load, compile = ExportRecipe.load.__func__, TorchTestBackend.compile
    seen = {}

    def load_with_options(cls, cfg):
        recipe = load(cls, cfg)
        parts = recipe.parts
        options = {"torch_test": {"setting": "ours"}, "executorch_tensorrt": {"setting": "another backend's"}}
        recipe.parts = lambda: (replace(part, compile_options=options) for part in parts())
        return recipe

    def compile_and_record(self, program, path, compile_options=None):
        seen[path.stem] = compile_options
        return compile(self, program, path)

    monkeypatch.setattr(ExportRecipe, "load", classmethod(load_with_options))
    monkeypatch.setattr(TorchTestBackend, "compile", compile_and_record)
    export_in_this_process(checkpoint, tmp_path / "b")
    assert seen == {"model": {"setting": "ours"}}


def test_each_parts_operator_modules_are_imported_before_its_compile_step_loads_it(
    checkpoint, tmp_path, monkeypatch
):
    """A program that holds a custom operator loads only where a module registered it, and the compile step runs
    in a process of its own."""
    load = ExportRecipe.load.__func__

    def load_with_operators(cls, cfg):
        recipe = load(cls, cfg)
        parts = recipe.parts
        recipe.parts = lambda: (
            replace(part, operator_modules=(f"registers_{part.name}",)) for part in parts()
        )
        return recipe

    order = []
    import_module, export_load = worker.importlib.import_module, torch.export.load

    def record_import(name):
        if not name.startswith("registers_"):
            return import_module(name)
        order.append(f"import {name}")

    monkeypatch.setattr(worker.importlib, "import_module", record_import)
    monkeypatch.setattr(torch.export, "load", lambda path: order.append(f"load {path}") or export_load(path))
    monkeypatch.setattr(ExportRecipe, "load", classmethod(load_with_operators))
    export_in_this_process(checkpoint, tmp_path / "b")
    # The bundle's check loads the program again.
    assert [line.split("/")[-1] for line in order[:2]] == ["import registers_model", "model.pt2"]


def test_the_compile_step_names_what_its_backend_needs_installed(tmp_path, monkeypatch):
    def compile_without_its_compiler(self, program, path):
        raise ModuleNotFoundError("No module named 'compiler'")

    monkeypatch.setattr("tests.export.torch_backend.TorchTestBackend.compile", compile_without_its_compiler)
    monkeypatch.setattr("tests.export.torch_backend.TorchTestBackend.packages", ("compiler>=1.0",))
    with torch.no_grad():
        program = torch.export.export(torch.nn.Linear(2, 2), (torch.zeros(1, 2),))
    torch.export.save(program, tmp_path / "part.pt2")
    request = {
        "backend": {"type": "torch_test"},
        "program": str(tmp_path / "part.pt2"),
        "path": str(tmp_path / "out.pt2"),
        "plugins": [],
    }
    message = (
        r"could not import what it needs \(No module named 'compiler'\)\. "
        r'If it is not installed: pip install "compiler>=1.0"'
    )
    with pytest.raises(ImportError, match=message) as error:
        worker.compile_step(request)
    assert isinstance(error.value.__cause__, ModuleNotFoundError)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no SIGKILL")
def test_a_trace_step_killed_while_it_named_its_folders_is_reported_as_killed(tmp_path, monkeypatch):
    def killed_trace(args, **kwargs):
        Path(json.loads(Path(args[-1]).read_text())["folders"]).write_text('{"made": ["')
        return subprocess.CompletedProcess(args, -9)

    monkeypatch.setattr(lerobot_export.subprocess, "run", killed_trace)
    with pytest.raises(RuntimeError, match="trace step crashed with SIGKILL"):
        run_export(f"--output_dir={tmp_path / 'b'}")


def test_a_killed_trace_step_leaves_no_folders_behind(tmp_path, monkeypatch):
    made = [tmp_path / ".b-1", tmp_path / ".b-traced-1"]

    def killed_trace(args, **kwargs):
        request = json.loads(Path(args[-1]).read_text())
        for folder in made:
            folder.mkdir()
        folders = {"made": [str(folder) for folder in made], "parents": []}
        Path(request["folders"]).write_text(json.dumps(folders))
        # 40 is a Linux real-time signal, which Python does not name, and no signal on macOS.
        return subprocess.CompletedProcess(args, -40)

    monkeypatch.setattr(lerobot_export.subprocess, "run", killed_trace)
    with pytest.raises(RuntimeError, match="trace step crashed with signal 40"):
        run_export(f"--output_dir={tmp_path / 'b'}")
    assert not [folder for folder in made if folder.exists()]


@pytest.mark.parametrize(
    ("run", "error"),
    [
        (("stem", [OBS_STATE], [ACTION]), "name 'stem', which is no part of the recipe"),
        (("model", [OBS_STATE, "hidden"], [ACTION]), r"reads \['hidden'\], which neither"),
        (("model", [OBS_STATE], ["hidden"]), "No run writes 'action'"),
    ],
)
def test_runs_that_cannot_work_are_refused_before_a_part_is_compiled(
    checkpoint, tmp_path, monkeypatch, run, error
):
    monkeypatch.setattr(ActionChunkRecipe, "plan", lambda self: RunPlan([ProgramRun(*run)]))
    with pytest.raises(ValueError, match=error):
        trace(checkpoint, tmp_path)


def test_a_bundle_keeps_arrays_that_are_not_contiguous_or_0d_in_files_others_can_read(tmp_path):
    """safetensors writes an array's memory in order, and its save_file makes files only the owner reads.

    A 0-d array keeps its shape.
    """
    frame = {OBS_STATE: np.arange(6, dtype=np.float32).reshape(2, 3).T, "scalar": np.array(0.5, np.float32)}
    constants = {
        "table": np.arange(12, dtype=np.float32).reshape(3, 4)[:, ::2],
        "step": np.array(3, np.int64),
    }
    case = SimpleNamespace(frame=frame, actions=np.zeros((1, 3), np.float32), noise=None, actions_mask=None)
    write_bundle(SimpleNamespace(path=tmp_path, manifest=SimpleNamespace()), case, constants)
    np.testing.assert_array_equal(load_file(tmp_path / "test.safetensors")[OBS_STATE], frame[OBS_STATE])
    np.testing.assert_array_equal(load_file(tmp_path / "constants.safetensors")["table"], constants["table"])
    assert load_file(tmp_path / "test.safetensors")["scalar"].shape == ()
    assert load_file(tmp_path / "constants.safetensors")["step"].shape == ()
    (tmp_path / "new").touch()
    usual = stat.S_IMODE((tmp_path / "new").stat().st_mode)
    for name in ("test.safetensors", "constants.safetensors"):
        assert stat.S_IMODE((tmp_path / name).stat().st_mode) == usual, name


STOPPED_EXPORT = """
import json, os, signal, subprocess, sys, threading, time
from pathlib import Path
from lerobot.scripts import lerobot_export

stage, stop, mode, run = sys.argv[1], getattr(signal, sys.argv[2]), sys.argv[3], subprocess.run
output_dir = Path(next(arg for arg in sys.argv if arg.startswith("--output_dir=")).split("=", 1)[1])
started = os.environ.get("STARTED")
# Writes its pid, then waits as a compile step would.
COMPILE = "import os, sys, time; open(sys.argv[1] + '.new', 'w').write(str(os.getpid())); "
COMPILE += "os.rename(sys.argv[1] + '.new', sys.argv[1]); time.sleep(60)"

def stop_once(found):
    while not found():
        time.sleep(0.01)
    os.kill(os.getpid(), stop)

def run_step(args, **kwargs):
    request = json.loads(Path(args[-1]).read_text()) if args[-1].endswith(".json") else {}
    if request.get("step") != stage:
        return run(args, **kwargs)
    if mode == "ignore":
        os.kill(os.getpid(), stop)
        return run(args, **kwargs)
    if stage == "trace":
        # Once the first part is traced: the trace step names its folders before it fills them, and the export
        # removes what it names.
        traced = lambda: list(output_dir.parent.glob(f".{output_dir.name}-traced-*/*.pt2"))
        threading.Thread(target=stop_once, args=(traced,), daemon=True).start()
        return run(args, **kwargs)
    threading.Thread(target=stop_once, args=(Path(started).exists,), daemon=True).start()
    return run([sys.executable, "-c", COMPILE, started], **kwargs)

lerobot_export.subprocess.run = run_step
# Ignored as nohup starts it, or handled by default even when the test runs under nohup.
signal.signal(stop, signal.SIG_IGN if mode == "ignore" else signal.SIG_DFL)
sys.argv = ["lerobot-export", *sys.argv[4:]]
lerobot_export.main()
"""


@pytest.mark.skipif(sys.platform == "win32", reason="On Windows, os.kill with SIGTERM ends a process at once")
# One handler takes both signals, so each signal is sent once and each step is stopped once.
@pytest.mark.parametrize(("stage", "stop"), [("trace", "SIGTERM"), ("compile", "SIGHUP")])
def test_lerobot_export_stopped_with_a_signal_removes_what_it_made(
    checkpoint, tmp_path, tmp_path_factory, stage, stop
):
    """A signal while a step runs: the export stops it and removes the folders beside the output folder."""
    started = tmp_path_factory.mktemp("compile") / "pid"
    args = ["--backend.type=torch_test", f"--policy.path={checkpoint}", f"--output_dir={tmp_path / 'b'}"]
    result = subprocess.run(
        [sys.executable, "-c", STOPPED_EXPORT, stage, stop, "handle", *args],
        env={**os.environ, "STARTED": str(started)},
        timeout=600,
    )
    assert result.returncode == 128 + getattr(signal, stop)
    assert list(tmp_path.iterdir()) == []
    if stage == "compile":
        # The compile step had started, and is gone.
        with pytest.raises(ProcessLookupError):
            os.kill(int(started.read_text()), 0)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no SIGHUP")
def test_lerobot_export_keeps_running_on_a_signal_it_was_started_ignoring(checkpoint, tmp_path):
    """Under nohup SIGHUP is ignored, so closing the ssh session must not stop the export."""
    args = ["--backend.type=torch_test", f"--policy.path={checkpoint}", f"--output_dir={tmp_path / 'b'}"]
    result = subprocess.run(
        [sys.executable, "-c", STOPPED_EXPORT, "compile", "SIGHUP", "ignore", *args], timeout=600
    )
    assert result.returncode == 0
    assert [path.name for path in tmp_path.iterdir()] == ["b"]


def test_export_names_the_signal_that_killed_the_check(checkpoint, tmp_path):
    with pytest.raises(RuntimeError, match="The bundle crashed with SIGSEGV"):
        export_in_this_process(
            checkpoint, tmp_path / "b", check=lambda args: subprocess.CompletedProcess(args, -11)
        )


@needs_executorch_cuda
def test_a_gpu_bundle_draws_its_noise_on_the_gpu(checkpoint, tmp_path, monkeypatch):
    """ACT exported to start from a noise: each chunk copies only the robot's frame to the GPU, and only the
    actions back."""
    from executorch.runtime import ExecuTorchResult

    from lerobot.bundle.executorch import ExecuTorchProgram

    monkeypatch.setitem(sys.modules, ACT_RECIPE, noise_recipe)
    bundle = export_in_this_process(checkpoint, tmp_path / "b", backend="executorch_cuda")
    assert bundle.manifest.runs[0] == ProgramRun(NOISE, [], [NOISE])
    # Every copy between the host and the GPU, also one that passes a program's output to the next program.
    copies = []
    to_gpu, to_host = ExecuTorchResult.from_host, ExecuTorchResult.to_host
    monkeypatch.setattr(
        ExecuTorchResult,
        "from_host",
        lambda value, device: copies.append(("to GPU", value.shape)) or to_gpu(value, device),
    )
    monkeypatch.setattr(
        ExecuTorchResult,
        "to_host",
        lambda value: copies.append(("to host", tuple(value.shape))) or to_host(value),
    )
    engine = BundleEngine(bundle)
    loaded = len(copies)
    first = np.stack([engine.get_action(robot_frame()) for _ in range(3)])
    second = np.stack([engine.get_action(robot_frame()) for _ in range(3)])
    assert not np.array_equal(first, second)
    assert copies[loaded:] == [("to GPU", (32, 32, 3)), ("to GPU", (3,)), ("to host", (3, 3))] * 2
    # The policy samples from a standard normal, so the noise program must too.
    files = bundle.manifest.programs[NOISE]
    noise = ExecuTorchProgram(
        bundle.path / files.file, None if files.data is None else bundle.path / files.data
    )
    count = 4000 // int(np.prod(bundle.manifest.noise_shape)) + 1
    draws = np.concatenate([noise.to_numpy(noise()[0]).ravel() for _ in range(count)])
    assert abs(draws.mean()) < 0.1 and abs(draws.std() - 1) < 0.1


@needs_executorch
def test_the_compiled_noise_program_draws_another_noise_each_run(tmp_path):
    """A compiler that folded the draw into a constant would play one noise forever."""
    from lerobot.bundle.executorch import ExecuTorchProgram
    from lerobot.export.backends.executorch_xnnpack import ExecuTorchXNNPACKConfig

    program = torch.export.export(worker._DrawNoise((4000,), torch.float32, "cpu"), ())
    with torch.no_grad():
        ExecuTorchXNNPACKConfig().compile(program, tmp_path / "noise.pte")
    noise = ExecuTorchProgram(tmp_path / "noise.pte")
    first, second = (noise.to_numpy(noise()[0]) for _ in range(2))
    assert first.shape == (4000,) and not np.array_equal(first, second)
    assert abs(first.mean()) < 0.1 and abs(first.std() - 1) < 0.1


class MaskedPositions(torch.nn.Module):
    """Adds embeddings of position ids picked with a boolean mask made from constants alone, as SmolVLM does."""

    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(8, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mask = torch.ones(8, dtype=torch.bool)
        ids = torch.zeros(8, dtype=torch.long)
        ids[mask] = torch.arange(8)[mask]
        return x + self.embedding(ids)


@needs_executorch
def test_a_backend_folds_what_a_program_computes_from_constants(tmp_path, monkeypatch):
    """The in-place write of the masked ids is folded too, so no indexing reaches the backend. On a GPU such
    indexing makes a tensor whose size the GPU would read back to the host on every run."""
    import executorch.exir
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner

    from lerobot.export.backends.executorch import lower

    lowered = []
    to_edge = executorch.exir.to_edge_transform_and_lower
    monkeypatch.setattr(
        executorch.exir,
        "to_edge_transform_and_lower",
        lambda program, **kwargs: lowered.append(program) or to_edge(program, **kwargs),
    )
    with torch.no_grad():
        # As the trace step saves it.
        program = torch.export.export(MaskedPositions().eval(), (torch.randn(8, 4),)).run_decompositions({})
    # With no transform, as most backends lower, so the fold before any transform is what this checks.
    lower(program, [XnnpackPartitioner()], tmp_path / "model.pte")
    ops = [str(node.target) for node in lowered[0].graph.nodes if node.op == "call_function"]
    assert not [op for op in ops if "nonzero" in op or "index" in op], ops


@needs_executorch
def test_a_backend_keeps_the_weights_of_a_quantized_program_in_8_bits(tmp_path):
    """Folded into a float32 weight, the layer would also be one that no partitioner takes."""
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
    from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
        XNNPACKQuantizer,
        get_symmetric_quantization_config,
    )
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

    from lerobot.export.backends.executorch import lower

    model, x = torch.nn.Linear(64, 64), torch.randn(2, 64)
    config = get_symmetric_quantization_config(is_per_channel=True, is_dynamic=True)
    prepared = prepare_pt2e(torch.export.export(model, (x,)).module(), XNNPACKQuantizer().set_global(config))
    prepared(x)
    path = tmp_path / "model.pte"
    program = torch.export.export(convert_pt2e(prepared), (x,))
    # A transform, since the constants are folded again after one.
    lower(program, [XnnpackPartitioner()], path, transform=lambda program: program)
    assert path.stat().st_size < model.weight.nbytes


EXECUTORCH_BACKENDS = [
    name for name in ExportBackendConfig.get_known_choices() if name.startswith("executorch_")
]


@pytest.mark.parametrize("backend", EXECUTORCH_BACKENDS)
@pytest.mark.usefixtures("supported_torch")
def test_a_backend_is_refused_before_tracing_where_executorch_cannot_run_it(backend, monkeypatch):
    # Not the real runtime, so the backend is missing on any machine.
    registry = SimpleNamespace(is_available=lambda name: False)
    runtime = SimpleNamespace(Runtime=SimpleNamespace(get=lambda: SimpleNamespace(backend_registry=registry)))
    config = ExportBackendConfig.get_choice_class(backend)()
    for module in config.runtime_imports:
        monkeypatch.setitem(sys.modules, module, SimpleNamespace())
    monkeypatch.setitem(sys.modules, VGF_COMPILER, SimpleNamespace(VgfCompileSpec=_VGFCompileSpec))
    monkeypatch.setitem(sys.modules, "executorch.runtime", runtime)
    with pytest.raises(
        ValueError, match=f"cannot run {backend} programs on this machine: its {config.delegate}"
    ):
        config.check()
    monkeypatch.setitem(sys.modules, "executorch.runtime", None)
    with pytest.raises(ImportError, match=f"The {backend} backend could not import what it needs"):
        config.check()
    # An older PyTorch is refused first, since it may not load ExecuTorch.
    monkeypatch.setattr(torch, "__version__", "2.14.0")
    with pytest.raises(ValueError, match="needs PyTorch 2.15 or newer"):
        config.check()


@needs_executorch
def test_executorch_xnnpack_takes_the_linear_layers_of_a_bfloat16_program(tmp_path, monkeypatch):
    """XNNPACK takes bfloat16 ops only when asked to, and the portable kernels run them many times slower."""
    import executorch.exir
    from executorch.runtime import Runtime

    from lerobot.export.backends.executorch_xnnpack import ExecuTorchXNNPACKConfig

    ops = []
    to_edge = executorch.exir.to_edge_transform_and_lower

    def lower(program, **kwargs):
        edge = to_edge(program, **kwargs)
        ops.extend(
            str(node.target) for node in edge.exported_program().graph.nodes if node.op == "call_function"
        )
        return edge

    monkeypatch.setattr(executorch.exir, "to_edge_transform_and_lower", lower)
    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 2))
    model = model.to(torch.bfloat16).eval()
    x = torch.randn(3, 4, dtype=torch.bfloat16)
    path = tmp_path / "model.pte"
    with torch.no_grad():
        ExecuTorchXNNPACKConfig().compile(torch.export.export(model, (x,)), path)
        expected = model(x)
    assert not [op for op in ops if "executorch_call_delegate" not in op and "getitem" not in op], ops
    (actual,) = Runtime.get().load_program(path).load_method("forward").execute([x])
    # ExecuTorch's own tensor, since the tests load ExecuTorch as a bundle does (see conftest.py).
    torch.testing.assert_close(torch.from_dlpack(actual), expected, rtol=2e-2, atol=2e-2)


@needs_executorch
def test_executorch_xnnpack_prepares_long_wam_frames_with_the_same_bfloat16_pixels(tmp_path):
    from lerobot.bundle.executorch import ExecuTorchProgram
    from lerobot.export.backends.executorch_xnnpack import ExecuTorchXNNPACKConfig
    from lerobot.policies.longwam.processor_longwam import LongWAMObservations

    class Prepare(torch.nn.Module):
        def forward(self, image):
            observation = {"camera": image.float() / 255, OBS_STATE: torch.zeros(1)}
            step = LongWAMObservations(("camera",), (16, 16), "bfloat16")
            return step.observation(observation)["camera"].float()

    image = torch.arange(256, dtype=torch.uint8).repeat(3).view(1, 3, 16, 16)
    path = tmp_path / "prepare.pte"
    ExecuTorchXNNPACKConfig().compile(torch.export.export(Prepare(), (image,)), path)
    program = ExecuTorchProgram(path)
    (actual,) = program(image.numpy())
    np.testing.assert_array_equal(program.to_numpy(actual), Prepare()(image).numpy())


EXPORT_WITHOUT_TORCH = """
import sys
import tempfile
from lerobot.scripts.lerobot_export import export

export([*sys.argv[2:], f"--output_dir={tempfile.mkdtemp(dir=sys.argv[1])}/b"])
"""


@needs_executorch
@pytest.mark.parametrize(
    "backend", [b for b in EXECUTORCH_BACKENDS if ExportBackendConfig.get_choice_class(b).device == "cpu"]
)
def test_a_backend_compiles_a_program_that_it_runs(backend, tmp_path):
    from lerobot.bundle.executorch import ExecuTorchProgram

    # Test machines may have no GPU or Neural Engine for Core ML, and a QNN program is built for one chip.
    options = {"executorch_coreml": {"compute_units": "cpu_only"}, "executorch_qnn": {"soc": "SM8650"}}
    config = ExportBackendConfig.get_choice_class(backend)(**options.get(backend, {}))
    try:
        config.check()
    except (ImportError, ValueError) as error:
        pytest.skip(str(error))
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 2)).eval()
    x = torch.randn(3, 4)
    path = tmp_path / "model.pte"
    config.compile(torch.export.export(model, (x,)), path)
    assert config.delegate.encode() in path.read_bytes()
    program = ExecuTorchProgram(path)
    (actual,) = program(x.numpy())
    # The Hexagon NPU computes in float16.
    tolerance = 1e-2 if backend == "executorch_qnn" else 1e-5
    np.testing.assert_allclose(
        program.to_numpy(actual), model(x).detach().numpy(), rtol=tolerance, atol=tolerance
    )


class _Attention(torch.nn.Module):
    def forward(self, x):
        x = x.unflatten(-1, (4, 8)).transpose(1, 2)
        return torch.nn.functional.scaled_dot_product_attention(x, x, x).transpose(1, 2).flatten(2)


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("executorch_openvino", marks=needs_executorch_openvino),
        pytest.param("executorch_vgf", marks=needs_executorch_vgf),
    ],
)
def test_a_program_holds_no_tensor_as_large_as_the_attention_weights(backend, tmp_path):
    path = tmp_path / "model.pte"
    program = torch.export.export(_Attention(), (torch.randn(1, 512, 32),))
    ExportBackendConfig.get_choice_class(backend)().compile(program, path)
    # 4 heads of 512 by 512 float32 weights are 4 MiB.
    assert path.stat().st_size < 2**20


@needs_executorch_qnn_compiler
def test_executorch_qnn_compiles_for_the_chip_it_is_given(monkeypatch, tmp_path):
    from executorch.backends.qualcomm.serialization.qc_schema import QcomChipset, QnnExecuTorchHtpPrecision
    from executorch.backends.qualcomm.utils import utils as qnn_utils

    from lerobot.export.backends import executorch_qnn

    chips = []

    def compiler_spec(soc_model, backend_options):
        chips.append((soc_model, backend_options.htp_options.precision))
        raise RuntimeError("stopped after the compiler spec")

    monkeypatch.setattr(qnn_utils, "generate_qnn_executorch_compiler_spec", compiler_spec)
    x = torch.randn(3, 4)
    program = torch.export.export(torch.nn.Linear(4, 2), (x,))
    with pytest.raises(RuntimeError, match="stopped after the compiler spec"):
        executorch_qnn.ExecuTorchQNNConfig(soc="QCS9100").compile(program, tmp_path / "model.pte")
    assert chips == [(QcomChipset.QCS9100, QnnExecuTorchHtpPrecision.kHtpFp16)]


@needs_executorch_qnn_compiler
# No chip, a chip ExecuTorch does not know, or QCM6490: a Hexagon v68 NPU, which does not compute in float16.
@pytest.mark.parametrize("options", [{}, {"soc": "SM0000"}, {"soc": "QCM6490"}])
def test_executorch_qnn_refuses_a_chip_it_cannot_run_on_before_tracing(options):
    from lerobot.export.backends.executorch_qnn import ExecuTorchQNNConfig

    with pytest.raises(ValueError, match="--backend.soc must be one of"):
        ExecuTorchQNNConfig(**options).check()


@needs_executorch_qnn_compiler
def test_executorch_qnn_says_why_the_qnn_libraries_do_not_load(monkeypatch):
    from lerobot.export.backends import executorch_qnn

    def missing_libcxx(name):
        raise OSError("libc++.so.1: cannot open shared object file: No such file or directory")

    monkeypatch.setattr(executorch_qnn, "ctypes", SimpleNamespace(CDLL=missing_libcxx))
    with pytest.raises(
        ValueError, match=r"cannot load Qualcomm's QNN libraries \(libc\+\+\.so\.1: cannot open"
    ):
        executorch_qnn.ExecuTorchQNNConfig(soc="SM8650").check()


@pytest.fixture
def supported_torch(monkeypatch):
    """A PyTorch the backends take, so a test reaches the refusal it checks with any PyTorch installed."""
    monkeypatch.setattr(torch, "__version__", "2.15.0")


VGF_COMPILER = "executorch.backends.arm.vgf"


class _VGFCompileSpec:
    """Not ExecuTorch's VGF compile spec: its environment check runs Arm's model converter."""

    def __init__(self, failure=None):
        self.failure = failure

    def validate_environment(self):
        if self.failure:
            raise RuntimeError(f"VGF environment validation failed: {self.failure}")


@pytest.mark.usefixtures("supported_torch")
def test_executorch_vgf_refuses_a_machine_that_fails_executorchs_check_of_its_compiler(monkeypatch):
    from lerobot.export.backends.executorch_vgf import ExecuTorchVGFConfig

    failed = SimpleNamespace(VgfCompileSpec=lambda: _VGFCompileSpec("[FAIL] MLSDK model converter"))
    monkeypatch.setitem(sys.modules, VGF_COMPILER, failed)
    with pytest.raises(ValueError, match="executorch_vgf cannot compile here.*model converter"):
        ExecuTorchVGFConfig().check()


@pytest.mark.parametrize(("bfloat16", "tosa_spec"), [(False, "TOSA-1.0+FP"), (True, "TOSA-1.0+FP+bf16")])
def test_executorch_vgf_compiles_with_tosas_bf16_extension_only_when_asked(
    bfloat16, tosa_spec, monkeypatch, tmp_path
):
    from lerobot.export.backends.executorch_vgf import ExecuTorchVGFConfig

    specs = []

    class VgfCompileSpec(_VGFCompileSpec):
        def __init__(self, tosa_spec=None):
            super().__init__()
            self.tosa_spec = tosa_spec

    def partitioner(compile_spec):
        specs.append(compile_spec.tosa_spec)
        raise RuntimeError("stopped after the compile spec")

    compiler = SimpleNamespace(VgfCompileSpec=VgfCompileSpec, VgfPartitioner=partitioner)
    monkeypatch.setitem(sys.modules, VGF_COMPILER, compiler)
    config = ExecuTorchVGFConfig(bfloat16=bfloat16)
    with pytest.raises(RuntimeError, match="stopped after the compile spec"):
        config.compile(None, tmp_path / "model.pte")
    assert specs == [tosa_spec]


@needs_executorch_vgf
def test_executorch_vgf_lowers_bfloat16_parts_when_asked(tmp_path):
    from executorch.runtime import Runtime

    from lerobot.export.backends.executorch_vgf import ExecuTorchVGFConfig

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 2)).bfloat16()
    x = torch.randn(3, 4, dtype=torch.bfloat16)
    path = tmp_path / "model.pte"
    with torch.no_grad():
        ExecuTorchVGFConfig(bfloat16=True).compile(torch.export.export(model, (x,)), path)
        expected = model(x)
    assert b"VgfBackend" in path.read_bytes()
    (actual,) = Runtime.get().load_program(path).load_method("forward").execute([x])
    # ExecuTorch's own tensor, since the tests load ExecuTorch as a bundle does (see conftest.py).
    torch.testing.assert_close(torch.from_dlpack(actual), expected, rtol=2e-2, atol=2e-2)


@needs_executorch
@pytest.mark.skipif(EXECUTORCH_VULKAN, reason="this ExecuTorch runs Vulkan programs")
def test_a_backend_is_refused_before_tracing_by_an_installed_executorch_without_it():
    with pytest.raises(
        ValueError, match="cannot run executorch_vulkan programs on this machine: its VulkanBackend"
    ):
        ExportBackendConfig.get_choice_class("executorch_vulkan")().check()


@needs_executorch
@pytest.mark.parametrize("backend", ["executorch_vulkan", "executorch_coreml"])
def test_a_backend_lowers_to_float16_only_when_asked(backend, tmp_path):
    if backend == "executorch_coreml":
        pytest.importorskip("coremltools")
    # On Linux, ExecuTorch's package lowers to both but cannot run the programs.
    config = ExportBackendConfig.get_choice_class(backend)
    program = torch.export.export(torch.nn.Linear(64, 64).eval(), (torch.randn(1, 64),))
    compiled = {}
    for precision in ("float32", "float16"):
        config(compute_precision=precision).compile(program, tmp_path / f"{precision}.pte")
        compiled[precision] = (tmp_path / f"{precision}.pte").read_bytes()
    assert all(config.delegate.encode() in data for data in compiled.values())
    # The weights take most of the program, and in float16 half the bytes.
    assert len(compiled["float16"]) < 0.75 * len(compiled["float32"])


@needs_executorch
def test_executorch_vulkan_computes_no_guard_for_attention_without_a_mask(tmp_path):
    from lerobot.export.backends.executorch_vulkan import ExecuTorchVulkanConfig

    path = tmp_path / "model.pte"
    program = torch.export.export(_Attention(), (torch.randn(1, 8, 32),))
    # Its compile step alone: ExecuTorch's package lowers to Vulkan but cannot run the programs.
    ExecuTorchVulkanConfig().compile(program, path)
    assert b"aten._softmax" in path.read_bytes()
    assert b"aten.where" not in path.read_bytes()


def test_export_writes_a_bundle_that_plays_like_pytorch_without_importing_torch(checkpoint, tmp_path):
    """Only the steps import PyTorch, so what one step used is freed before the next starts."""
    args = ["--backend.type=torch_test", f"--policy.path={checkpoint}"]
    assert_runs_without_torch(EXPORT_WITHOUT_TORCH, str(tmp_path), *args)
    runs = list(tmp_path.iterdir())
    (tmp_path / "new").mkdir()
    for run in runs:
        assert sorted(path.name for path in run.iterdir()) == ["b"]
        bundle = Bundle.read(run / "b")
        np.testing.assert_allclose(bundle.manifest.action_scale, [30.0, 30.0, 30.0], rtol=1e-6)
        # The permissions of a new folder, not the private ones of the temporary folder the bundle was.
        assert stat.S_IMODE(bundle.path.stat().st_mode) == stat.S_IMODE((tmp_path / "new").stat().st_mode)
        assert_plays_like_pytorch(checkpoint, bundle, IMAGE)


@pytest.mark.parametrize(
    "backend",
    [
        "torch_test",
        pytest.param("executorch_xnnpack", marks=needs_executorch),
        pytest.param("executorch_cuda", marks=needs_executorch_cuda),
        pytest.param("executorch_tensorrt", marks=needs_executorch_tensorrt),
    ],
)
def test_a_recipe_runs_its_first_chunk_with_a_program_of_its_own(checkpoint, tmp_path, monkeypatch, backend):
    """ACT exported to start the sum of its noises in a first chunk of its own: the check plays three chunks."""
    monkeypatch.setitem(sys.modules, ACT_RECIPE, first_runs_recipe)
    bundle = export_in_this_process(checkpoint, tmp_path / "b", backend=backend)
    manifest = bundle.manifest
    assert manifest.carry == ["noise_total"] and manifest.noise_shape == [4, 1]
    (first,) = manifest.first_runs
    assert first[-1].program == "begin" and manifest.runs[-1].program == "model"
    # On a GPU every chunk draws its noise first, in a run of its own.
    draws = [runs[0].outputs == [NOISE] for runs in (first, manifest.runs)]
    assert draws == [backend in GPU_BACKENDS] * 2
    case = load_file(tmp_path / "b" / TEST_CASE)
    assert (
        case[IMAGE].shape == (9, 32, 32, 3)
        and case[ACTION].shape == (9, 3)
        and case[NOISE].shape == (3, 4, 1)
    )
    engine = BundleEngine(bundle)
    actions = np.stack([engine.get_action(robot_frame()) for _ in range(8)])
    assert actions.shape == (8, 3) and np.isfinite(actions).all()


def test_the_install_hints_name_an_extra_that_lerobot_defines_and_executorch():
    import tomllib

    from packaging.requirements import Requirement

    from lerobot.export import ExecuTorchConfig

    project = tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text())["project"]
    extra, executorch = map(Requirement, ExecuTorchConfig.packages)
    assert extra.name == project["name"] and extra.extras <= set(project["optional-dependencies"])
    assert executorch.name == "executorch"
