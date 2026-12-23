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

"""A part's own check: what its compiled program must compute, within what rounding alone moves it."""

from __future__ import annotations

import contextlib
import functools
import json
import logging
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from ._safetensors import write_safetensors

logger = logging.getLogger(__name__)

# A part checked on its own (`ProgramCheck`) may differ from PyTorch by this many times what rounding alone moves
# it. Correct LingBot-VA programs from TensorRT and ExecuTorch's CUDA backend measured up to 1.85 times; a wrong
# attention head size, swapped keys and values, a skipped layer or a zeroed output measured 9 to 830 times.
PROGRAM_FLOOR_FACTOR = 3.0
# A part checked on its own must compute a floating point output again, with nothing changed, within
# `_RERUN_STEPS` rounding steps of the least precise float type it reads, holds or returns, or
# `_RERUN_TOLERANCE` of its largest value, whichever is larger. The fraction covers float32 sums in an order
# that varies between runs: GPU atomic adds moved a float32 output by 9e-7 on an A100, 7.5 steps. It sits
# halfway, on a log scale, between that and random numbers of 1e-2 of a part's size, which must be refused.
_RERUN_STEPS = 3
_RERUN_TOLERANCE = 1e-4
_HALF = (torch.bfloat16, torch.float16)
_FLOAT8 = (torch.float8_e4m3fn, torch.float8_e5m2)


@dataclass
class ProgramCheck:
    """One call of a part, which its compiled program must reproduce on its own, within what rounding moves.

    A long chain of bfloat16 programs, such as many denoising steps with classifier-free guidance, can amplify
    rounding until two correct compilations play actions as different as a wrong one does, so the bundle's test
    case cannot tell them apart. Fed the inputs the eager chain gave the part, each program is compared with the
    part's own outputs before anything builds up. `measure` makes the check. It is meant for bfloat16 and float16
    parts: a float32 part has no wider rerun to measure its rounding against, so a compiler that orders its float32
    sums otherwise can miss the floor of one rounding step.

    Args:
        inputs (`tuple[Tensor, ...]`):
            The part's inputs, contiguous, as a bundle passes them.
        outputs (`tuple[Tensor, ...]`):
            What the part computes from them in PyTorch.
        floor (`list[tuple[float, float]]`):
            For each output, the largest and the mean relative difference that rounding alone makes (see
            `relative_errors`): the part with other attention kernels and matmul settings, and in float32, and
            at least one rounding step of the output's dtype for the largest. A floating point output that none
            of these moved, such as a copy, gets one rounding step for both; an integer output must match
            exactly.
    """

    inputs: tuple[Tensor, ...]
    outputs: tuple[Tensor, ...]
    floor: list[tuple[float, float]]

    @classmethod
    def measure(
        cls,
        module: nn.Module,
        inputs: Sequence[Tensor],
        float32: Callable[[], contextlib.AbstractContextManager] | None = None,
        *,
        with_float32: bool = True,
    ) -> ProgramCheck:
        """Run `module` on `inputs`, then again with each change that only rounds otherwise, and keep the floor.

        `float32` runs the module in float32, by default with its own weights in float32 (see `in_float32`). A
        recipe whose part also reads a dtype elsewhere, such as from its policy, passes one that sets that too.
        `with_float32=False` leaves the float32 run out, for a part whose float32 copy does not fit beside the
        policy. Only on CUDA do the other changes, other attention kernels and matmul settings, still measure its
        floor; elsewhere only the attention kernel changes, which moves no part without attention. Refuses a
        module whose first rerun, with nothing changed, moves an output more than rounding can.
        """
        inputs = tuple(x.contiguous() for x in inputs)
        wide = tuple(x.float() if x.dtype in _HALF else x for x in inputs)
        with torch.no_grad():
            # Copies, since a part may return a buffer of its own that the reruns write into.
            outputs = tuple(x.clone() for x in _call(module, inputs))
            changes = [
                (change, inputs) for change in [contextlib.nullcontext, *_rounding_changes(outputs[0].device)]
            ]
            if with_float32:
                changes.append((float32 or (lambda: in_float32(module)), wide))
            measured = []
            for change, change_inputs in changes:
                with change():
                    measured.append(relative_errors(_call(module, change_inputs), outputs))
        # The first rerun changes nothing, so it measures what kernels vary between runs, unless the part
        # draws random numbers, which every rerun would then fold into the floor. A part may compute in
        # bfloat16 and return float32, which then varies by bfloat16's steps. Float8 tensors, such as quantized
        # weights, are storage: a part computes with them in its wider dtypes, so they set no step.
        tensors = (*inputs, *module.parameters(), *module.buffers(), *outputs)
        step = max(_step(t) for t in tensors if t.dtype not in _FLOAT8)
        for index, ((again, _), x) in enumerate(zip(measured[0], outputs, strict=True)):
            # An output that holds NaN, or an integer one a rerun moves, is refused below for that reason.
            if x.is_floating_point() and again > rerun_limit(step) and not x.isnan().any():
                raise ValueError(
                    f"Output {index} of the part changes by more than rounding does when it runs again on "
                    "the same inputs, as when it draws random numbers or keeps dropout on, so a compiled "
                    "program cannot be checked against it."
                )
        floor = [(0.0, 0.0)] * len(outputs)
        for errors in measured:
            floor = [(max(a, c), max(b, d)) for (a, b), (c, d) in zip(floor, errors, strict=True)]
        # A compiler may also round the largest value the other way, or contract arithmetic that no rerun moved,
        # such as a multiply and an add into one, by a step.
        floor = [
            (max(a, _step(x)), b) if b > 0 else (_step(x), _step(x))
            for (a, b), x in zip(floor, outputs, strict=True)
        ]
        for index, pair in enumerate(floor):
            # An infinite floor would let any output pass.
            if not np.isfinite(pair).all():
                raise ValueError(
                    f"Output {index} of the part holds NaN in PyTorch, or a rerun that only rounds otherwise "
                    "changes it without bound, such as an integer it computes from rounded values, so a compiled "
                    "program cannot be checked against it."
                )
        return cls(inputs, outputs, floor)

    def failures(self, name: str, outputs: Sequence[Tensor]) -> list[str]:
        """How the compiled program's `outputs` miss this check, empty when they pass. Logs the one nearest its limit."""
        if len(outputs) != len(self.outputs):
            return [f"{name} returns {len(outputs)} outputs, not {len(self.outputs)}"]
        checked = []
        errors = relative_errors(outputs, self.outputs)
        for index, (error, floor) in enumerate(zip(errors, self.floor, strict=True)):
            # Where the floor is 0, the error is 0 or infinite.
            share = max(e / (PROGRAM_FLOOR_FACTOR * f) if f else e for e, f in zip(error, floor, strict=True))
            text = (
                f"{name} output {index}: largest relative difference {error[0]:.3g} and mean {error[1]:.3g}, "
                f"where rounding moves it by up to {floor[0]:.3g} and {floor[1]:.3g}"
            )
            checked.append((share, text))
        logger.info("Checked on its own, the output nearest its limit: %s", max(checked)[1])
        return [text for share, text in checked if share > 1]

    def save(self, path: Path) -> None:
        """Write the check to `path`, for the step that runs the compiled program."""
        tensors = {f"input.{i}": x for i, x in enumerate(self.inputs)}
        tensors.update({f"output.{i}": x for i, x in enumerate(self.outputs)})
        # One value at a time, so that a large part, such as one whose inputs are its weights, needs no second
        # copy of them in host memory.
        write_safetensors(path, tensors, {"floor": json.dumps(self.floor)})

    @classmethod
    def load(cls, path: Path, device: str) -> ProgramCheck:
        """Read a check `save` wrote, its tensors on `device`."""
        with safe_open(path, framework="pt") as file:
            floor = [tuple(pair) for pair in json.loads(file.metadata()["floor"])]
        tensors = load_file(path, device=device)
        return cls(
            tuple(tensors[f"input.{i}"] for i in range(sum(k.startswith("input.") for k in tensors))),
            tuple(tensors[f"output.{i}"] for i in range(len(floor))),
            cast(list[tuple[float, float]], floor),
        )


def relative_errors(outputs: Sequence[Tensor], expected: Sequence[Tensor]) -> list[tuple[float, float]]:
    """For each output, how far it is from `expected`, as two ratios.

    The largest absolute difference over the largest absolute value of `expected`, and the mean absolute
    difference over the mean absolute value. An output of another shape than `expected` counts as infinitely
    far. Where `expected` is not floating point, the output counts as infinitely far unless it is equal. Where
    both hold the same infinity, such as an additive mask, they are equal, and the infinities of `expected`
    count as 0 in its size. Any other infinity or NaN makes the output infinitely far.
    """
    errors = []
    for output, reference in zip(outputs, expected, strict=True):
        output = output.to(reference.device)
        if output.shape != reference.shape:
            errors.append((float("inf"), float("inf")))
        elif not reference.is_floating_point():
            errors.append((0.0, 0.0) if torch.equal(output, reference) else (float("inf"), float("inf")))
        else:
            output, reference = output.double(), reference.double()
            difference = (output - reference).abs().masked_fill(output == reference, 0)
            magnitude = reference.abs().masked_fill(~reference.isfinite(), 0)
            errors.append(
                (
                    _ratio(difference.max(), magnitude.max()) if difference.numel() else 0.0,
                    _ratio(difference.mean(), magnitude.mean()) if difference.numel() else 0.0,
                )
            )
    return errors


def rerun_limit(step: float) -> float:
    """The largest relative difference 2 runs of one computation may have, where its values round by `step`."""
    return max(_RERUN_STEPS * step, _RERUN_TOLERANCE)


def _ratio(difference: Tensor, magnitude: Tensor) -> float:
    if torch.isnan(difference):
        return float("inf")
    if difference == 0:
        return 0.0
    return float(difference / magnitude) if magnitude > 0 else float("inf")


def _call(module: nn.Module, inputs: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
    # A clone each time, since a part may write into an input, such as a cache.
    outputs = module(*(x.clone() for x in inputs))
    return outputs if isinstance(outputs, tuple) else (outputs,)


def _rounding_changes(device: torch.device) -> list[Callable[[], contextlib.AbstractContextManager]]:
    """Settings that change only how a computation rounds: other attention kernels, and more on a GPU.

    On a GPU, besides the attention kernels: TF32, reduced precision reductions in bfloat16 matmuls (PyTorch's
    default, which the trace step turns off), cuDNN's benchmarked convolutions and cuBLASLt's matmuls.
    """
    changes: list[Callable[[], contextlib.AbstractContextManager]] = [
        functools.partial(sdpa_kernel, SDPBackend.MATH)
    ]
    if device.type != "cuda":
        return changes
    for backend in (SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION):
        # A kernel that does not take these inputs leaves them to the math one.
        changes.append(functools.partial(sdpa_kernel, [backend, SDPBackend.MATH]))
    matmul, cudnn = torch.backends.cuda.matmul, torch.backends.cudnn
    for owner, setting, value in (
        (matmul, "allow_tf32", True),
        (cudnn, "allow_tf32", True),
        (cudnn, "benchmark", True),
    ):
        changes.append(functools.partial(_setting, owner, setting, value))
    changes.append(functools.partial(reduced_bfloat16_reductions, True))
    changes.append(_cublaslt)
    return changes


@contextlib.contextmanager
def _setting(owner: Any, name: str, value: Any) -> Iterator[None]:
    saved = getattr(owner, name)
    setattr(owner, name, value)
    try:
        yield
    finally:
        setattr(owner, name, saved)


@contextlib.contextmanager
def _cublaslt() -> Iterator[None]:
    saved = torch.backends.cuda.preferred_blas_library()
    torch.backends.cuda.preferred_blas_library("cublaslt")
    try:
        yield
    finally:
        torch.backends.cuda.preferred_blas_library(saved)


@contextlib.contextmanager
def in_float32(module: nn.Module) -> Iterator[None]:
    """`module` with its bfloat16 and float16 weights in float32, which convert back exactly, and TF32 off."""
    tensors = [t for t in [*module.parameters(), *module.buffers()] if t.dtype in _HALF]
    dtypes = [t.dtype for t in tensors]
    with contextlib.ExitStack() as stack:
        stack.enter_context(_setting(torch.backends.cuda.matmul, "allow_tf32", False))
        stack.enter_context(_setting(torch.backends.cudnn, "allow_tf32", False))
        for tensor in tensors:
            tensor.data = tensor.data.float()
        try:
            yield
        finally:
            for tensor, dtype in zip(tensors, dtypes, strict=True):
                tensor.data = tensor.data.to(dtype)


def _step(x: Tensor) -> float:
    """One rounding step of `x`'s dtype, relative to its values; 0 for one that is not floating point."""
    return float(torch.finfo(x.dtype).eps) if x.is_floating_point() else 0.0


@contextlib.contextmanager
def reduced_bfloat16_reductions(allowed: bool) -> Iterator[None]:
    """Allow or refuse cuBLAS's reduced precision reductions in bfloat16 matmuls, then restore the setting."""
    matmul = torch.backends.cuda.matmul
    saved = matmul.allow_bf16_reduced_precision_reduction
    # PyTorch 2.10 and newer also keep whether those reductions may split K, which setting a bool alone resets.
    split_k = getattr(matmul, "allow_bf16_reduced_precision_reduction_split_k", None)
    matmul.allow_bf16_reduced_precision_reduction = allowed if split_k is None else (allowed, split_k)
    try:
        yield
    finally:
        matmul.allow_bf16_reduced_precision_reduction = saved if split_k is None else (saved, split_k)
