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

"""What the backends whose programs ExecuTorch runs have in common."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from lerobot.bundle import EXECUTORCH_PACKAGE

from ..configs import ExportBackendConfig

if TYPE_CHECKING:
    from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
    from executorch.exir import EdgeCompileConfig, ExecutorchBackendConfig, ExecutorchProgramManager
    from executorch.exir.backend.partitioner import Partitioner
    from torch.export import ExportedProgram

EXPORT_EXTRA = "lerobot[export]"


@dataclass
class ExecuTorchConfig(ExportBackendConfig):
    """The base of the backends that compile into ExecuTorch programs. Not a `--backend.type` itself.

    `delegate` is ExecuTorch's name of the backend that runs the programs, such as `XnnpackBackend`, or `None` when
    its own kernels run them.
    """

    delegate: ClassVar[str | None] = None

    runtime = "executorch"
    file_suffix = ".pte"
    device = "cpu"
    runtime_modules: ClassVar[tuple[str, ...]] = ("executorch",)
    packages: ClassVar[tuple[str, ...]] = (EXPORT_EXTRA, EXECUTORCH_PACKAGE)
    min_torch = "2.15"
    torch_pins = ("torch>=2.15,<2.16", "torchvision>=0.29.2,<0.30")

    def check(self) -> None:
        """Also refuse a machine whose ExecuTorch cannot run the programs, since the export ends by running them."""
        # Before importing ExecuTorch, which an older PyTorch may not load.
        super().check()
        try:
            for module in self.runtime_imports:
                importlib.import_module(module)
            from executorch.runtime import Runtime
        except ImportError as error:
            raise self.install_error(error) from error
        if self.delegate and not Runtime.get().backend_registry.is_available(self.delegate):
            raise ValueError(
                f"ExecuTorch cannot run {self.type} programs on this machine: its {self.delegate} is missing or finds "
                "no device. See https://huggingface.co/docs/lerobot/export for what this backend needs."
            )


def lower(
    program: ExportedProgram,
    partitioners: list[Partitioner],
    path: Path,
    compile_config: EdgeCompileConfig | None = None,
    backend_config: ExecutorchBackendConfig | None = None,
    *,
    transform: Callable[[ExportedProgram], ExportedProgram] | None = None,
) -> ExecutorchProgramManager:
    """Lower `program` with `partitioners`, in turn, what it computes from constants alone folded first, into `path`.

    An op that just builds a constant, such as position ids, may be one the backend lacks, so it stays on the
    CPU and splits the program in two, or one whose result size the GPU reads back to the host on every run.
    A backend may also take a linear layer only when its weights are constants, while attention layers slice
    theirs at run time. An optional transform can use the folded constants before partitioning.
    """
    import torch
    from executorch.exir import to_edge_transform_and_lower
    from executorch.exir.operator.util import _QUANT_PRIMITIVES
    from executorch.exir.passes.constant_prop_pass import constant_prop_pass

    # Folding the dequantize in front of an 8-bit weight would make the weight float32 again, and a partitioner
    # takes a quantized layer only with it.
    kept = set(_QUANT_PRIMITIVES)
    # The trace step saved the functional form, which folding needs for a value written in place from
    # constants, as `ids[mask] = ...`.
    program = constant_prop_pass(program, custom_skip_targets=kept)
    if transform is not None:
        # Folded again, so what the transform computes from constants becomes one, and a constant it no longer
        # reads is not written into the program. A `where` turns a bool mask into float32, which takes 4 times
        # the space, so it stays in the program.
        program = constant_prop_pass(
            transform(program), custom_skip_targets={*kept, torch.ops.aten.where.Scalar}
        )
    compiled = to_edge_transform_and_lower(
        program,
        partitioner=partitioners,
        compile_config=compile_config,
    ).to_executorch(backend_config)
    # Streamed piece by piece, so the program is never joined into one more copy in memory.
    with path.open("wb") as file:
        compiled.write_to_file(file)
    return compiled


def gpu_memory_config() -> ExecutorchBackendConfig:
    """Keep a program's inputs and outputs in GPU memory, so a program reads an earlier one's outputs in place."""
    from executorch.exir import ExecutorchBackendConfig
    from executorch.exir.passes.memory_planning_pass import MemoryPlanningPass
    from executorch.exir.passes.propagate_device_pass import PropagateDeviceConfig

    return ExecutorchBackendConfig(
        propagate_device_config=PropagateDeviceConfig(
            skip_h2d_for_method_inputs=True, skip_d2h_for_method_outputs=True
        ),
        enable_non_cpu_memory_planning=True,
        memory_planning_pass=MemoryPlanningPass(alloc_graph_input=False, alloc_graph_output=False),
    )


def cuda_partitioner(name: str) -> CudaPartitioner:
    """The partitioner that hands ExecuTorch's CUDA backend what it takes of the part `name`.

    The backend names the part's weights file after the part.
    """
    from executorch.backends.cuda.cuda_backend import CudaBackend
    from executorch.backends.cuda.cuda_partitioner import CudaPartitioner

    return CudaPartitioner(
        [
            CudaBackend.generate_method_name_compile_spec("forward"),
            CudaBackend.generate_data_name_compile_spec(name),
        ]
    )
