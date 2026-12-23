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

"""ExecuTorch programs that run on Intel hardware through OpenVINO."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from ..configs import ExportBackendConfig
from .executorch import ExecuTorchConfig, lower

if TYPE_CHECKING:
    from torch.export import ExportedProgram


@ExportBackendConfig.register_subclass("executorch_openvino")
@dataclass
class ExecuTorchOpenVINOConfig(ExecuTorchConfig):
    """ExecuTorch programs whose work runs through OpenVINO, Intel's compiler, on the CPU."""

    delegate = "OpenvinoBackend"
    packages = (*ExecuTorchConfig.packages, "executorch[openvino]", "nncf")
    # ExecuTorch's OpenVINO backend loads the OpenVINO runtime that this package installs.
    runtime_imports = ("openvino",)
    runtime_modules = ("executorch", "openvino")

    def compile(self, program: ExportedProgram, path: Path) -> None:
        """Lower `program` to OpenVINO and save it as an ExecuTorch program."""
        from executorch.backends.openvino.partitioner import OpenvinoPartitioner
        from executorch.exir.backend.compile_spec_schema import CompileSpec

        from ._attention import decompose_attention

        # PyTorch's own decomposition of attention makes zeros of the attention weights' shape, for rows that hide
        # every key. OpenVINO stores them in the program once per call, 218 GiB for FLUX.3.
        partitioner = OpenvinoPartitioner([CompileSpec("device", b"CPU")])
        lower(program, [partitioner], path, transform=decompose_attention)
