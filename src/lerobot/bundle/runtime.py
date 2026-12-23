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


"""Load a bundle's program files, by the runtime its manifest names."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from . import executorch


class Program(Protocol):
    """One compiled program, loaded by its runtime."""

    def __call__(self, *inputs: Any) -> tuple[Any, ...]:
        """Run the program once.

        Inputs are what `place` returned, or outputs of an earlier program of the same runtime. Outputs stay
        where the program left them, for example in GPU memory, so that the next program reads them without a
        copy. They keep their values when the program runs again.
        """
        ...

    def to_numpy(self, value: Any) -> np.ndarray:
        """`value`, an output of this program, as a NumPy array in host memory."""
        ...

    def place(self, index: int, value: Any) -> Any:
        """`value` where input `index` reads it, to pass on every run without another copy.

        `value` is a NumPy array, or what `place` of a program of the same runtime returned, which stays as it is
        where it already is. An array of unsigned integers for a bfloat16 or float8 input holds its bits. The
        export's check of a part on its own passes PyTorch tensors for such an input, and reads the outputs
        through DLPack.
        """
        ...


@dataclass(frozen=True)
class Runtime:
    """How to load the program files of one runtime.

    Args:
        load (`Callable[[Path, Path | None], Program]`):
            Loads a program file, with its data file if the manifest names one.
        prepare (`Callable[[], None]`, *optional*):
            Runs before the programs load, and before the manifest's `runtime_imports` import when the
            runtime is registered before them. It may run more than once.
        configure (`Callable[[Mapping[str, Mapping[str, bool | int | str]]], None]`, *optional*):
            Applies the manifest's `runtime_options`, after its `runtime_imports` import and before the
            programs load. It runs on each load of a bundle that sets options, so it may run more than once,
            with other options. It should check what it can before it applies any, such as that every backend
            it names exists. `None` for a runtime that takes no options; it refuses a bundle that sets some.
    """

    load: Callable[[Path, Path | None], Program]
    prepare: Callable[[], None] = lambda: None
    configure: Callable[[Mapping[str, Mapping[str, bool | int | str]]], None] | None = None


RUNTIMES: dict[str, Runtime] = {
    "executorch": Runtime(executorch.ExecuTorchProgram, executorch.prepare, executorch.configure)
}
"""The runtimes by name: the ones LeRobot has, and the ones modules added with `register_runtime`."""


def register_runtime(name: str, runtime: Runtime) -> None:
    """Add a runtime, from a module a manifest names in `runtime_imports`.

    Registering must not load the runtime's native code: that waits for `prepare` and `load`.
    """
    if name in RUNTIMES:
        raise ValueError(f"A runtime named {name!r} is already registered.")
    RUNTIMES[name] = runtime


def prepare_runtime(
    runtime: str,
    modules: Sequence[str],
    options: Mapping[str, Mapping[str, bool | int | str]] | None = None,
) -> Runtime:
    """Get the runtime named `runtime` ready, import the modules a bundle needs, and return the runtime.

    The runtime prepares before the modules import, since a module may load native code that reads what
    `prepare` set. One that a module registers prepares once the modules are imported. The bundle's
    `options` apply last, since a module may add what they set.
    """
    registered_early = runtime in RUNTIMES
    if registered_early:
        RUNTIMES[runtime].prepare()
    for module in modules:
        try:
            importlib.import_module(module)
        except ImportError as error:
            raise ImportError(
                f"This bundle could not import the Python module {module!r}, which loads its programs "
                f"({error}). If it is not installed: install it the way the export guide says for the "
                "backend that wrote the bundle, https://huggingface.co/docs/lerobot/export"
            ) from error
    if runtime not in RUNTIMES:
        raise ValueError(f"Unknown runtime {runtime!r}; this version of LeRobot runs {sorted(RUNTIMES)}.")
    if not registered_early:
        RUNTIMES[runtime].prepare()
    if options:
        configure = RUNTIMES[runtime].configure
        if configure is None:
            raise ValueError(
                f"This bundle sets options of the {runtime!r} runtime, which takes none. Upgrade the "
                "package that adds the runtime."
            )
        configure(options)
    return RUNTIMES[runtime]
