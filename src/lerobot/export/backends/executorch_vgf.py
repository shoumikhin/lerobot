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

"""ExecuTorch programs that run on Arm GPUs as VGF files, through Arm's ML extensions for Vulkan."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from ..configs import ExportBackendConfig
from .executorch import ExecuTorchConfig, lower

if TYPE_CHECKING:
    from torch.export import ExportedProgram


@ExportBackendConfig.register_subclass("executorch_vgf")
@dataclass
class ExecuTorchVGFConfig(ExecuTorchConfig):
    """ExecuTorch programs whose work runs on an Arm GPU through Arm's machine learning extensions for Vulkan.

    ExecuTorch's backend for Arm lowers each part to TOSA, Arm's standard operator set, and its model
    converter turns that into a VGF file, the format those extensions run. A machine without an Arm GPU runs
    the programs on any Vulkan device through Arm's emulation layer, which `executorch[vgf]` installs and
    which Vulkan loads when `VK_INSTANCE_LAYERS=VK_LAYER_ML_Graph_Emulation:VK_LAYER_ML_Tensor_Emulation` and
    `VK_ADD_LAYER_PATH` name it and its libraries are on `LD_LIBRARY_PATH`.
    """

    delegate = "VgfBackend"
    packages = (*ExecuTorchConfig.packages, "executorch[vgf]")

    bfloat16: bool = False
    """Compute a policy's bfloat16 parts in bfloat16 with TOSA's bf16 extension, which is optional in TOSA, so a
    GPU may not run it. Without it they compute in float32."""

    def check(self) -> None:
        """Also refuse a machine that cannot compile VGF programs, such as one without Arm's model converter."""
        self.check_torch()
        try:
            from executorch.backends.arm.vgf import VgfCompileSpec
        except ImportError as error:
            raise self.install_error(error) from error
        try:
            VgfCompileSpec().validate_environment()
        except RuntimeError as error:
            raise ValueError(f"{self.type} cannot compile here. {error}") from error
        super().check()

    def compile(self, program: ExportedProgram, path: Path) -> None:
        """Lower `program` to VGF and save it as an ExecuTorch program."""
        from executorch.backends.arm.vgf import VgfCompileSpec, VgfPartitioner

        from ._attention import decompose_attention

        spec = VgfCompileSpec("TOSA-1.0+FP+bf16" if self.bfloat16 else "TOSA-1.0+FP")
        # PyTorch's own decomposition of attention makes zeros of the attention weights' shape, for rows that hide
        # every key, which the program would hold once per call.
        lower(program, [VgfPartitioner(spec)], path, transform=decompose_attention)
