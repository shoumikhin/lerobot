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

"""The ExecuTorch runtime of a bundle."""

import importlib
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lerobot.bundle import executorch
from tests.export.backends import needs_executorch


@pytest.mark.parametrize("preset", [None, "torch"])
def test_executorch_returns_its_own_results_without_changing_the_environment(tmp_path, preset):
    # A stand-in for ExecuTorch's bindings that prints the setting they load with.
    (tmp_path / "executorch").mkdir()
    (tmp_path / "executorch" / "__init__.py").write_text("")
    (tmp_path / "executorch" / "runtime.py").write_text(
        f"import os\nExecuTorchResult = None\nprint('loaded with', os.environ.get({executorch.TENSOR_OUTPUT!r}))\n"
    )
    env = {name: value for name, value in os.environ.items() if name != executorch.TENSOR_OUTPUT}
    if preset is not None:
        env[executorch.TENSOR_OUTPUT] = preset
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(tmp_path), env.get("PYTHONPATH")]))
    code = (
        "import os\nfrom lerobot.bundle import executorch\nexecutorch.prepare()\n"
        "print('then', os.environ.get(executorch.TENSOR_OUTPUT))"
    )
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    # The bindings load while the setting holds; a process started later, such as an export, gets PyTorch's tensors.
    assert result.stdout.splitlines() == ["loaded with executorch", f"then {preset}"]


def test_without_executorch_the_bundle_says_why_how_and_where_to_install_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "executorch.runtime", None)
    message = (
        r"which runs it \(.*None in sys\.modules\)\. "
        r".*pip install 'executorch>=[^']+', on Linux .* Apple Silicon"
    )
    with pytest.raises(ImportError, match=message):
        executorch.prepare()


@needs_executorch
def test_a_scalar_input_keeps_its_rank(tmp_path):
    from executorch import exir

    class Double(torch.nn.Module):
        def forward(self, x):
            return x * 2

    program = exir.to_edge(torch.export.export(Double(), (torch.tensor(3.0),))).to_executorch()
    (tmp_path / "double.pte").write_bytes(program.buffer)
    double = executorch.ExecuTorchProgram(tmp_path / "double.pte")
    assert double.to_numpy(double(np.array(3.0, np.float32))[0]).tolist() == 6.0


@needs_executorch
def test_outputs_come_back_as_values_when_executorch_loaded_before_the_bundle_prepared_it(tmp_path):
    """ExecuTorch's bindings then return torch tensors, since they read the setting only as they load, and a
    bfloat16 one comes back as its bits."""
    from executorch import exir

    class Double(torch.nn.Module):
        def forward(self, x):
            return (x * 2).to(torch.bfloat16)

    program = exir.to_edge(torch.export.export(Double(), (torch.ones(1, 2),))).to_executorch()
    (tmp_path / "double.pte").write_bytes(program.buffer)
    env = {name: value for name, value in os.environ.items() if name != executorch.TENSOR_OUTPUT}
    code = (
        "import sys\nfrom pathlib import Path\nimport numpy as np\nimport executorch.runtime\n"
        "from lerobot.bundle import executorch\nexecutorch.prepare()\n"
        "double = executorch.ExecuTorchProgram(Path(sys.argv[1]))\n"
        "value = double.to_numpy(double(np.array([[1.0, 2.0]], np.float32))[0])\nprint(value.dtype, value.tolist())"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path / "double.pte")],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    bits = torch.tensor([[2.0, 4.0]], dtype=torch.bfloat16).view(torch.uint16).tolist()
    assert result.stdout.splitlines()[-1] == f"uint16 {bits}"


def test_an_input_given_as_bits_is_uploaded_in_its_own_dtype():
    """NumPy has no bfloat16 or float8, so a bundle keeps such a constant, such as a weight, as its bits."""
    calls = []
    program = executorch.ExecuTorchProgram.__new__(executorch.ExecuTorchProgram)
    program._from_host = lambda value, index, **dtype: calls.append((value.dtype, index, dtype))
    program._dtypes = ["bfloat16", "float32", "float8_e4m3fn", "uint8", "bool", "float8_e5m2"]
    program._devices = ["cuda:1"] * 6
    program.place(0, np.zeros(2, np.uint16))
    program.place(1, np.zeros(2, np.float32))
    program.place(2, np.zeros(2, np.uint8))
    program.place(3, np.zeros(2, np.uint8))
    # Unsigned, under another name, yet not the bits of a dtype NumPy lacks.
    program.place(4, np.zeros(2, np.uint8))
    program.place(5, np.zeros(2, np.uint8))
    assert calls == [
        (np.uint16, 1, {"dtype": "bfloat16"}),
        (np.float32, 1, {}),
        (np.uint8, 1, {"dtype": "float8_e4m3fn"}),
        (np.uint8, 1, {}),
        (np.uint8, 1, {}),
        (np.uint8, 1, {"dtype": "float8_e5m2"}),
    ]


def load_fake_program(monkeypatch, from_host, devices, dtypes):
    """A program on a stand-in for ExecuTorch whose `ExecuTorchResult.from_host` is `from_host`."""
    metas = [
        SimpleNamespace(device=lambda d=d: d, dtype_name=lambda t=t: t)
        for d, t in zip(devices, dtypes, strict=True)
    ]
    method = SimpleNamespace(
        metadata=SimpleNamespace(num_inputs=lambda: len(metas), input_tensor_meta=metas.__getitem__)
    )
    program = SimpleNamespace(load_method=lambda name: method)
    runtime = SimpleNamespace(get=lambda: SimpleNamespace(load_program=lambda path, data_path: program))
    result = SimpleNamespace(from_host=from_host)
    monkeypatch.setitem(
        sys.modules, "executorch.runtime", SimpleNamespace(ExecuTorchResult=result, Runtime=runtime)
    )
    return executorch.ExecuTorchProgram(Path("model.pte"))


def test_an_executorch_whose_from_host_takes_no_dtype_gets_the_bits_through_pytorch(monkeypatch):
    """ExecuTorch 1.6.0 cannot upload a value kept as its bits, but it takes a torch tensor of any dtype."""
    calls, uploads = [], []

    def from_host(value, index):
        calls.append((value.dtype, index))

    monkeypatch.setattr(executorch, "_upload_bits", lambda *upload: uploads.append(upload) or "uploaded")
    program = load_fake_program(
        monkeypatch, from_host, ["cuda:1"] * 3, ["bfloat16", "float32", "float8_e4m3fn"]
    )
    bits, float8_bits = np.zeros(2, np.uint16), np.zeros(2, np.uint8)
    assert program.place(0, bits) == "uploaded"
    program.place(1, np.zeros(2, np.float32))
    assert program.place(2, float8_bits) == "uploaded"
    assert uploads == [(bits, "bfloat16", "cuda:1"), (float8_bits, "float8_e4m3fn", "cuda:1")]
    assert calls == [(np.float32, 1)]


def test_bits_a_program_never_reads_keep_their_dtype(monkeypatch):
    """Such an input, like a weight the policy never reads, stays on the CPU, and ExecuTorch compares its dtype."""

    def from_host(value, index, dtype):
        return SimpleNamespace(to_host=lambda: (value, dtype))

    program = load_fake_program(monkeypatch, from_host, ["cpu"], ["bfloat16"])
    bits = np.zeros(2, np.uint16)
    assert program.place(0, bits) == (bits, "bfloat16")


def test_a_program_imports_pytorch_only_for_a_value_it_uploads(monkeypatch, caplog):
    """Not as it loads: a value already on the program's device, such as an earlier program's output, passes as it
    is."""
    # A stand-in for PyTorch, so the upload needs no GPU.
    tensor = SimpleNamespace(view=lambda dtype: SimpleNamespace(to=lambda device: (dtype, device)))
    pytorch = SimpleNamespace(bfloat16="bfloat16", from_numpy=lambda bits: tensor)
    imported, import_module = [], importlib.import_module
    monkeypatch.setattr(
        executorch.importlib,
        "import_module",
        lambda name: imported.append(name) or (pytorch if name == "torch" else import_module(name)),
    )
    monkeypatch.delitem(sys.modules, "torch")
    program = load_fake_program(monkeypatch, lambda value, index: value, ["cuda:0"], ["bfloat16"])
    resident = SimpleNamespace(device="cuda:0")
    assert program.place(0, resident) is resident
    assert "torch" not in imported
    assert program.place(0, np.zeros(2, np.uint16)) == ("bfloat16", "cuda:0")
    assert "torch" in imported and "imports PyTorch" in caplog.text


@pytest.mark.parametrize(
    ("dtype", "bits"),
    [
        (torch.bfloat16, np.array([0x3FC0, 0xC000], np.uint16)),
        (torch.float8_e4m3fn, np.array([0x3C, 0xC0], np.uint8)),
        (torch.float8_e5m2, np.array([0x3E, 0xC0], np.uint8)),
    ],
    ids=["bfloat16", "float8_e4m3fn", "float8_e5m2"],
)
def test_bits_uploaded_through_pytorch_keep_their_dtype_and_value(dtype, bits):
    name = str(dtype).removeprefix("torch.")
    tensor = executorch._upload_bits(bits, name, "cpu")
    assert tensor.dtype == dtype
    assert tensor.float().tolist() == [1.5, -2.0]
    # A program on another device gets them through the host, as their bits.
    calls = []
    program = executorch.ExecuTorchProgram.__new__(executorch.ExecuTorchProgram)
    program._from_host = lambda value, index, **dtype: calls.append((value.tolist(), index, dtype))
    program._dtypes, program._devices = [name], ["cuda:1"]
    program.place(0, tensor)
    assert calls == [(bits.tolist(), 1, {"dtype": name})]


def test_an_executorch_older_than_1_6_gets_the_install_hint_and_the_environment_back(tmp_path):
    # A stand-in with `executorch.runtime`, but without the result type that ExecuTorch 1.6 added.
    (tmp_path / "executorch").mkdir()
    (tmp_path / "executorch" / "__init__.py").write_text("")
    (tmp_path / "executorch" / "runtime.py").write_text("")
    env = {name: value for name, value in os.environ.items() if name != executorch.TENSOR_OUTPUT}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(tmp_path), env.get("PYTHONPATH")]))
    code = (
        "import os\nfrom lerobot.bundle import executorch\ntry:\n    executorch.prepare()\n"
        "except ImportError as error:\n    print(error)\nprint('then', os.environ.get(executorch.TENSOR_OUTPUT))"
    )
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert "ExecuTorch 1.6" in result.stdout
    assert result.stdout.splitlines()[-1] == "then None"
