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

"""Write the files of a bundle that the trace step makes, beside its programs and manifest."""

from __future__ import annotations

import json
import shutil
from collections.abc import Collection

import numpy as np
import torch

from lerobot.bundle import (
    ACTION_TOKENIZER,
    ACTIONS_MASK,
    CONSTANTS,
    DECODED_ACTIONS,
    EMBEDDINGS,
    GENERATED_TOKENS,
    KNOWN_TASKS,
    NOISE,
    TASK_EMBEDDINGS,
    TASK_LENGTH,
    TEST_CASE,
    TOKENIZER,
    Bundle,
    BundleManifest,
)
from lerobot.utils.constants import ACTION

from ._safetensors import write_safetensors
from .recipe import ActionTokenData, TaskTokenData, TestCase


def write_bundle(
    bundle: Bundle,
    test_case: TestCase,
    constants: dict[str, np.ndarray | torch.Tensor] | None = None,
    task_tokens: TaskTokenData | None = None,
    action_tokens: ActionTokenData | None = None,
) -> None:
    """Write the test case, the constants, and the task's and the actions' files into the bundle.

    Args:
        bundle (`Bundle`):
            The bundle folder and the manifest it will hold.
        test_case (`TestCase`):
            The frame, noise and actions the programs must reproduce.
        constants (`dict[str, np.ndarray | torch.Tensor]`, *optional*):
            Named arrays the programs read, written to `constants.safetensors` when there are any, one at a time,
            each copied to the host only as it is written.
        task_tokens (`TaskTokenData`, *optional*):
            The tokenizer, embedding table and known tasks, written to the bundle's task token files.
        action_tokens (`ActionTokenData`, *optional*):
            The FAST tokenizer, written to `action_tokenizer.json`.
    """
    folder, manifest = bundle.path, bundle.manifest
    if task_tokens is not None:
        _check_task_tokens(task_tokens, manifest.task, test_case.frame)
    case = {**test_case.frame, ACTION: test_case.actions}
    if test_case.noise is not None:
        case[NOISE] = test_case.noise
    if test_case.actions_mask is not None:
        case[ACTIONS_MASK] = test_case.actions_mask
    write_safetensors(folder / TEST_CASE, case)
    if constants:
        write_safetensors(folder / CONSTANTS, constants)
    if task_tokens is not None:
        if task_tokens.tokenizer is not None:
            shutil.copyfile(task_tokens.tokenizer, folder / TOKENIZER)
        write_safetensors(folder / EMBEDDINGS, {"embeddings": task_tokens.embeddings})
        (folder / KNOWN_TASKS).write_text(json.dumps(task_tokens.known_tasks))
    if action_tokens is not None:
        (folder / ACTION_TOKENIZER).write_text(action_tokens.tokenizer, encoding="utf-8")


def check_runs(manifest: BundleManifest, frame: Collection[str], constants: Collection[str]) -> None:
    """Refuse a recipe's runs that cannot work before any part is compiled, which can take hours.

    Args:
        manifest (`BundleManifest`):
            The programs and their runs.
        frame (`Collection[str]`):
            The names of the values the robot gives.
        constants (`Collection[str]`):
            The names of the bundle's constants.
    """
    given = {*frame, *constants}
    if manifest.noise_shape is not None:
        given.add(NOISE)
    if manifest.task_tokens is not None:
        given |= {TASK_EMBEDDINGS, TASK_LENGTH}
    for runs in (*manifest.first_runs, manifest.runs):
        values = set(given)
        for run in runs:
            if run.program not in manifest.programs:
                raise ValueError(f"The runs name {run.program!r}, which is no part of the recipe.")
            if missing := [name for name in run.inputs if name not in values]:
                raise ValueError(
                    f"A run of {run.program!r} reads {missing}, which neither the frame, the noise, the constants nor "
                    "an earlier run gives."
                )
            values.update(run.outputs)
            if manifest.action_tokens is not None and GENERATED_TOKENS in run.outputs:
                values.add(DECODED_ACTIONS)
        if ACTION not in values:
            raise ValueError(f"No run writes {ACTION!r}, which the last run must give.")
        given |= values & {*manifest.carry}


def _check_task_tokens(task_tokens: TaskTokenData, task: str | None, frame: dict[str, np.ndarray]) -> None:
    """Refuse task tokens that a bundle would first fail on when it runs, before any part is compiled."""
    if task not in task_tokens.known_tasks:
        raise ValueError(
            f"The recipe's known tasks do not hold the exported task {task!r}, so the bundle would need the "
            "tokenizers package to run its own task."
        )
    if given := sorted({TASK_EMBEDDINGS, TASK_LENGTH} & set(frame)):
        raise ValueError(
            f"The recipe's test case frame holds {given}, which the bundle makes from the task. The frame holds "
            "only what the robot sends."
        )
    if task_tokens.embeddings.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(
            f"The recipe's embedding table is {task_tokens.embeddings.dtype}; a bundle reads float32 or bfloat16."
        )
