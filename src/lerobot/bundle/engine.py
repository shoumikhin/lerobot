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

"""Run a bundle written by `lerobot-export`: its programs, its test case, and the check of the robot.

Like the rest of `lerobot.bundle`, this imports no PyTorch.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file

from lerobot.utils.constants import ACTION
from lerobot.utils.latency import LatencyWindow

from .action_tokens import ActionDecoder
from .manifest import (
    ACTIONS_MASK,
    CONSTANTS,
    DECODED_ACTIONS,
    GENERATED_TOKENS,
    NOISE,
    TASK_EMBEDDINGS,
    TASK_LENGTH,
    TEST_CASE,
    Bundle,
)
from .runtime import Program, prepare_runtime
from .target import check_runtime_versions, check_target
from .task_tokens import TaskEncoder

logger = logging.getLogger(__name__)


class BundleEngine:
    """Inline inference with a bundle: one run of its programs per action chunk.

    It plays the chunk one action per call, as [`SyncInferenceEngine`] plays the PyTorch policy's action
    queue, keeps the past frames of a bundle with `history` the way the policy's own queues keep them, and
    passes the values of a bundle's `carry` from each chunk to the next. It counts the chunks since the last
    reset, so the first ones run their `first_runs`. Before it runs, it replays the bundle's test case and
    refuses to start if the actions differ from the ones PyTorch computed by more than the bundle's tolerance.
    Like `SyncInferenceEngine`, it times each run of its programs in `latency` for the status log.
    `chunk_length` is the number of actions of each chunk after the first ones.

    Args:
        bundle (`Bundle`):
            The bundle to run.
        task (`str`, *optional*, defaults to `""`):
            The task, by default the one the bundle was exported for. A bundle exported for a task, without
            `task_tokens`, runs only that task.
        rename_map (`dict[str, str]`, *optional*):
            Renames the keys of the robot's frame to the names the bundle's programs take.
    """

    def __init__(self, bundle: Bundle, task: str = "", rename_map: dict[str, str] | None = None) -> None:
        """Load the bundle's programs and check them against its test case."""
        manifest = bundle.manifest
        # First, so a bundle made for another machine is refused before a new task starts a tokenizer.
        check_target(manifest.target)
        check_runtime_versions(manifest.runtime_versions, manifest.exact_runtime_modules)
        self._fixed_task = manifest.task
        self._task_encoder = (
            None if manifest.task_tokens is None else TaskEncoder(bundle.path, manifest.task_tokens)
        )
        self._action_decoder = (
            None
            if manifest.action_tokens is None
            else ActionDecoder.read(bundle.path, manifest.action_tokens)
        )
        task = task or self._fixed_task or ""
        self._check_task(task)
        self._task = task
        constants = _Constants(bundle.path / CONSTANTS) if (bundle.path / CONSTANTS).is_file() else {}
        self._noise_shape = manifest.noise_shape
        chunks = [*manifest.first_runs, manifest.runs]
        self._action_names = manifest.action_names
        self._scale = np.asarray(manifest.action_scale, dtype=np.float32)
        self._rename = rename_map or {}
        self._actions: deque[np.ndarray] = deque()
        self.latency = LatencyWindow()
        self._chunks = 0
        case = load_file(bundle.path / TEST_CASE)
        expected = case.pop(ACTION)
        mask = case.pop(ACTIONS_MASK, None)
        noise = case.pop(NOISE, None)
        self._frame_dtypes = {name: value.dtype for name, value in case.items()}
        frames = [case]
        if manifest.history or manifest.first_runs:
            # The test case holds the frames of several control ticks.
            ticks = min(len(value) for value in case.values())
            frames = [{name: value[tick] for name, value in case.items()} for tick in range(ticks)]
        self._frame_spec = {name: value.shape for name, value in frames[-1].items()}
        self._history: dict[str, deque[np.ndarray]] = {
            name: deque(maxlen=size) for name, size in manifest.history.items()
        }
        self._carry = manifest.carry
        self._carried: dict[str, Any] = {}
        task_values = self._encode(task)
        runtime = prepare_runtime(manifest.runtime, manifest.runtime_imports, manifest.runtime_options)
        programs = {
            name: runtime.load(
                bundle.path / files.file, None if files.data is None else bundle.path / files.data
            )
            for name, files in manifest.programs.items()
        }
        # The runs of each chunk since a reset; the last list runs for every chunk after the first ones.
        self._chunk_runs = [[(run, programs[run.program]) for run in runs] for runs in chunks]
        # Each run gets the constants once, where its program reads them, rather than a copy on every chunk.
        # So do the values of the task, which stays the same until `set_task`: first those of the exported
        # task, which the test case runs.
        self._placed = self._place(self._encode(self._fixed_task or ""), constants)
        self.chunk_length = self._check(frames, noise, expected, mask, manifest.tolerance)
        if task != (self._fixed_task or ""):
            self._place_task(task_values)
        logger.info("Bundle loaded from %s (backend %s)", bundle.path, manifest.backend)

    def check_frame(self, frame: Mapping[str, np.ndarray]) -> None:
        """Refuse a robot frame whose values have other dtypes than the bundle's programs take.

        A robot names the shape of each camera, which `check_robot` compares, but not its dtype, so this
        checks a frame the robot sent.

        Args:
            frame (`Mapping[str, np.ndarray]`):
                A frame of the robot, before `rename_map`.
        """
        renamed = {self._rename.get(name, name): np.asarray(value) for name, value in frame.items()}
        if problems := [
            f"{name} as {dtype} (the robot gives {renamed[name].dtype})"
            for name, dtype in self._frame_dtypes.items()
            if renamed[name].dtype != dtype
        ]:
            raise ValueError(
                f"The robot's frame does not match the exported policy, which takes {'; '.join(problems)}."
            )

    def check_robot(self, observation_shapes: Mapping[str, tuple[int, ...]], action_names: list[str]) -> None:
        """Refuse a robot whose frame or actions differ from what the bundle takes.

        Args:
            observation_shapes (`Mapping[str, tuple[int, ...]]`):
                The shape of each key of the robot's frame, before `rename_map`.
            action_names (`list[str]`):
                The robot's action components, in the order the actions are sent.
        """
        renamed = [self._rename.get(name, name) for name in observation_shapes]
        if collisions := sorted({name for name in renamed if renamed.count(name) > 1}):
            raise ValueError(
                f"--rename_map gives several of the robot's observations the name {collisions}; each name "
                "must come from one observation."
            )
        shapes = dict(zip(renamed, map(tuple, observation_shapes.values()), strict=True))
        problems = [
            f"{name} {shape} (the robot gives {shapes.get(name)})"
            for name, shape in self._frame_spec.items()
            if shapes.get(name) != shape
        ]
        missing = any(name not in shapes for name in self._frame_spec)
        hint = (
            f" The robot gives {sorted(shapes)}. Use --rename_map to map its names to the bundle's."
            if missing
            else ""
        )
        if self._action_names is not None and list(action_names) != self._action_names:
            problems.append(f"the actions {self._action_names} (the robot takes {list(action_names)})")
        elif len(action_names) != len(self._scale):
            problems.append(f"{len(self._scale)} action components (the robot takes {len(action_names)})")
        if problems:
            raise ValueError(
                f"The robot does not match the exported policy, which takes {'; '.join(problems)}.{hint}"
            )

    def _run_chunk(self, frame: Mapping[str, np.ndarray], noise: np.ndarray | None = None) -> np.ndarray:
        values: dict[str, Any] = self._carried | {
            name: np.stack(self._history[name]) if name in self._history else frame[name]
            for name in self._frame_spec
        }
        chunk = min(self._chunks, len(self._chunk_runs) - 1)
        runs = self._chunk_runs[chunk]
        # Drawn on the host only if no run draws it, as one does on a CUDA device.
        if noise is None and self._noise_shape and not any(NOISE in run.outputs for run, _ in runs):
            noise = np.random.standard_normal(self._noise_shape).astype(np.float32)
        if noise is not None:
            values[NOISE] = noise
        # The program that wrote the generated tokens, which turns them into a host array.
        token_writer: Program | None = None
        tokens_ended = False
        for (run, program), placed in zip(runs, self._placed[chunk], strict=True):
            if NOISE in values and NOISE in run.outputs:
                # The test case's recorded noise stands in for the draw.
                continue
            if GENERATED_TOKENS in run.inputs and GENERATED_TOKENS in run.outputs:
                # It adds a token, which nothing reads after the end marker.
                if not tokens_ended:
                    tokens = cast(Program, token_writer).to_numpy(values[GENERATED_TOKENS])
                    tokens_ended = cast(ActionDecoder, self._action_decoder).ended(tokens)
                if tokens_ended:
                    continue
            if (
                self._action_decoder is not None
                and DECODED_ACTIONS in run.inputs
                and DECODED_ACTIONS not in values
            ):
                tokens = cast(Program, token_writer).to_numpy(values[GENERATED_TOKENS])
                values[DECODED_ACTIONS] = self._action_decoder(tokens)
            inputs = []
            for index, name in enumerate(run.inputs):
                if index in placed and name not in values:
                    inputs.append(placed[index])
                    continue
                if name not in values:
                    raise RuntimeError(f"The bundle holds no value for {name}; {CONSTANTS} may be missing.")
                if isinstance(values[name], np.ndarray):
                    # Placed once per chunk; a later run that reads it on the same device gets this copy.
                    values[name] = program.place(index, values[name])
                inputs.append(values[name])
            values.update(zip(run.outputs, program(*inputs), strict=True))
            if GENERATED_TOKENS in run.outputs:
                token_writer = program
        actions = runs[-1][1].to_numpy(values[ACTION])
        if actions.ndim != 2 or actions.shape[0] == 0 or actions.shape[1] != len(self._scale):
            raise RuntimeError(
                f"The exported policy returned actions shaped {actions.shape}, not [execution_steps, {len(self._scale)}]; "
                "they were not sent."
            )
        if not np.isfinite(actions).all():
            raise RuntimeError("The exported policy returned NaN or infinite actions; they were not sent.")
        # Left where the runs wrote them, so the next chunk reads them without a copy.
        self._carried = {name: values[name] for name in self._carry if name in values}
        self._chunks += 1
        return actions

    def _observe(self, frame: Mapping[str, np.ndarray]) -> None:
        """Keep the frame's values that the programs read with their past ones, as `populate_queues` does."""
        for name, frames in self._history.items():
            # A copy, since a robot may write its next frame into the same array.
            value = np.array(frame[name])
            if frames:
                frames.append(value)
            else:
                frames.extend([value] * cast(int, frames.maxlen))

    def _check(
        self,
        frames: list[dict],
        noise: np.ndarray | None,
        expected: np.ndarray,
        mask: np.ndarray | None,
        tolerance: float,
    ) -> int:
        """Replay the test case as the robot would, and return the number of actions of a chunk."""
        # The test case's noise stands in for a draw when the chunks replay, so each draw runs once here.
        draws = {
            id(program): program for runs in self._chunk_runs for run, program in runs if NOISE in run.outputs
        }
        for program in draws.values():
            noise_draw, again = (program.to_numpy(program()[0]) for _ in range(2))
            _check_noise_draw(noise_draw, self._noise_shape)
            if np.array_equal(noise_draw, again):
                # As when a compiler folded the draw, which reads no input, into a constant.
                raise RuntimeError(
                    "The bundle's noise draw gives the same noise each time, so every chunk would start from it. "
                    "Export the policy again on this device."
                )
        if len(self._chunk_runs) > 1:
            actual, chunk_length = self._play(frames, noise)
        else:
            for frame in frames:
                self._observe(frame)
            actual = self._run_chunk(frames[-1], noise)
            chunk_length = len(actual)
        self.reset()
        if actual.shape != expected.shape:
            raise RuntimeError(
                f"The exported policy returns actions shaped {actual.shape}, but its test case expects "
                f"{expected.shape}. Export it again."
            )
        error = action_difference(actual, expected, self._scale, mask)
        logger.info("Bundle test case: largest difference %.2e (tolerance %g)", error, tolerance)
        if not np.isfinite(error) or error > tolerance:
            raise RuntimeError(
                f"The exported policy does not reproduce its test case ({error:.2e} > {tolerance}). "
                "Export it again on this device."
            )
        return chunk_length

    def _play(self, frames: list[dict], noise: np.ndarray | None) -> tuple[np.ndarray, int]:
        """The action played at each of `frames` from a reset, as `get_action` plays them, and the chunk length.

        Each chunk reads the next of `noise`. The chunk length is the number of actions of the last chunk.
        """
        played = []
        for frame in frames:
            self._observe(frame)
            if not self._actions:
                chunk = self._run_chunk(frame, None if noise is None else noise[self._chunks])
                self._actions.extend(chunk)
            played.append(self._actions.popleft())
        if self._chunks < len(self._chunk_runs):
            raise RuntimeError(
                f"The bundle's test case plays {self._chunks} chunks, all of them first runs, so the runs of every "
                "later chunk would first run on the robot. Export the policy again."
            )
        return np.stack(played), len(chunk)

    def _place(self, *sources: Mapping[str, np.ndarray]) -> list[list[dict[int, Any]]]:
        """The values of `sources` copied, for each run of each chunk, where its program reads them.

        A name in more than one source takes its value from the first. A value is copied for the first run that
        reads it, and each later run gets that copy, which a program on the same device keeps as it is. So a value
        many runs read, such as a weight, is in memory once.
        """
        placed: dict[str, Any] = {}
        chunks = []
        for runs in self._chunk_runs:
            chunk = []
            for run, program in runs:
                inputs = {}
                for index, name in enumerate(run.inputs):
                    source = next((values for values in sources if name in values), None)
                    if source is not None:
                        value = placed[name] if name in placed else source[name]
                        inputs[index] = placed[name] = program.place(index, value)
                chunk.append(inputs)
            chunks.append(chunk)
        return chunks

    def _encode(self, task: str) -> dict[str, np.ndarray]:
        """The values the programs take for `task`: none for a bundle without task tokens."""
        if self._task_encoder is None:
            return {}
        embeddings, length = self._task_encoder(task)
        return {TASK_EMBEDDINGS: embeddings, TASK_LENGTH: length}

    def _check_task(self, task: str) -> None:
        # A bundle with task tokens refuses a task it cannot encode when it encodes it.
        if self._task_encoder is None and self._fixed_task is not None and task != self._fixed_task:
            raise ValueError(
                f"This exported policy runs only the task it was exported for, {self._fixed_task!r}, "
                f"not {task!r}. Export it again for the new task."
            )

    @property
    def task(self) -> str:
        """The task the programs run, set when the bundle loads and by `set_task`."""
        return self._task

    @property
    def frame_dtypes(self) -> dict[str, str]:
        """The observations the bundle reads, by the bundle's names, with the dtype its programs take."""
        return {name: str(dtype) for name, dtype in self._frame_dtypes.items()}

    @property
    def frame_shapes(self) -> dict[str, tuple[int, ...]]:
        """The observations the bundle reads, by the bundle's names, with the shape of one frame.

        A bundle with `history` stacks the past frames of a key on a new first axis for its programs.
        """
        return dict(self._frame_spec)

    @property
    def action_names(self) -> list[str] | None:
        """The components of each action, in order, when the export named them."""
        return self._action_names

    @property
    def action_dim(self) -> int:
        """The number of components of each action."""
        return len(self._scale)

    def set_task(self, task: str) -> None:
        """Run `task` from the next action on, which starts a new chunk as after `reset`.

        A bundle exported for a task, without `task_tokens`, runs only that task.
        """
        self._check_task(task)
        values = self._encode(task)
        self._place_task(values)
        self._task = task
        self.reset()

    def _place_task(self, values: Mapping[str, np.ndarray]) -> None:
        # All placed before any is kept, so a failure leaves the task that runs whole.
        placements = self._place(values)
        for placed_runs, task_placed_runs in zip(self._placed, placements, strict=True):
            for placed, task_placed in zip(placed_runs, task_placed_runs, strict=True):
                placed.update(task_placed)

    def predict_chunk(self, obs_frame: Mapping[str, np.ndarray]) -> np.ndarray:
        """Run the programs once on a frame of the robot and return the whole chunk of actions.

        For a caller that plays the chunk itself, such as a policy server. A bundle with `history` takes each
        call as one control tick.
        """
        frame = {self._rename.get(name, name): value for name, value in obs_frame.items()}
        self._observe(frame)
        return self._run_chunk(frame)

    def reset(self) -> None:
        """Drop the queued actions, the past frames and the carried values, and start the chunks again."""
        self._actions.clear()
        for frames in self._history.values():
            frames.clear()
        self._carried = {}
        self._chunks = 0

    def get_action(self, obs_frame: Mapping[str, np.ndarray]) -> np.ndarray:
        """The next action of the chunk, running the programs when the chunk is used up."""
        frame = {self._rename.get(name, name): value for name, value in obs_frame.items()}
        self._observe(frame)
        if not self._actions:
            started = time.monotonic()
            self._actions.extend(self._run_chunk(frame))
            completed = time.monotonic()
            self.latency.record(completed - started, completed)
        return self._actions.popleft()


def action_difference(
    actions: np.ndarray, expected: np.ndarray, scale: np.ndarray, mask: np.ndarray | None = None
) -> float:
    """The largest difference of `actions` from `expected`, in units of `scale`, where `mask` holds.

    For a policy that thresholds an action, such as a LIBERO gripper to -1 or 1, the mask leaves out the values
    within the tolerance of the threshold, which rounding alone can put on either side. Any flip of a clear
    decision still fails.
    """
    difference = np.abs(actions - expected) / scale
    if mask is not None:
        difference = difference[mask]
    return float(np.concatenate(([0.0], difference.ravel())).max())


def _check_noise_draw(noise: np.ndarray, shape: list[int] | None) -> None:
    """Refuse a noise draw that is not standard normal noise shaped `shape`.

    A true draw passes with a chance above 1 - 1e-8: its sum is within 6 standard deviations of 0 and no value
    is 8 or more away from it.
    """
    if (
        noise.shape != tuple(shape or ())
        or noise.dtype != np.float32
        or not np.isfinite(noise).all()
        or (np.abs(noise) >= 8).any()
        or abs(float(noise.sum())) > 6 * np.sqrt(noise.size)
    ):
        raise RuntimeError(
            f"The bundle's noise draw gives {noise.dtype} values shaped {noise.shape}, from {noise.min():.3g} "
            f"to {noise.max():.3g}, not standard normal noise shaped {shape}. Export the policy again on this "
            "device."
        )


class _Constants(Mapping[str, np.ndarray]):
    """The bundle's constants file, each value read only when asked for.

    A bundle whose programs take their weights as inputs keeps them here. Read one at a time, just before each is
    placed, they are never all in host memory at once.
    """

    def __init__(self, path: Path):
        self._file = safe_open(path, framework="np")
        self._names = set(self._file.keys())

    def __getitem__(self, name: str) -> np.ndarray:
        if name not in self._names:
            raise KeyError(name)
        return self._file.get_tensor(name)

    def __contains__(self, name: object) -> bool:
        return name in self._names

    def __iter__(self) -> Iterator[str]:
        return iter(self._names)

    def __len__(self) -> int:
        return len(self._names)
