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


"""The folder `lerobot-export` writes, and its manifest `export.json`."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import draccus
from draccus.utils import DecodingError, ParsingError

MANIFEST = "export.json"
FORMAT_VERSION = 1
TEST_CASE = "test.safetensors"
CONSTANTS = "constants.safetensors"
# The test case and the programs name the starting noise of a sampling policy this way.
NOISE = "noise"
# The programs of a policy that reads its task take it as these two values (see `TaskTokens`).
TASK_EMBEDDINGS = "task_embeddings"
TASK_LENGTH = "task_length"
# The files of `task_tokens`, as the export writes them.
TOKENIZER = "tokenizer.json"
EMBEDDINGS = "token_embeddings.safetensors"
KNOWN_TASKS = "known_tasks.json"
# The token ids the runs of a policy that writes its actions as tokens generate, and the actions the bundle decodes
# from them (see `ActionTokens`).
GENERATED_TOKENS = "generated_tokens"
DECODED_ACTIONS = "decoded_actions"
# The file of `action_tokens`, as the export writes it.
ACTION_TOKENIZER = "action_tokenizer.json"
# In the test case of a policy whose postprocessor thresholds an action, such as a LIBERO gripper to -1 or 1: where
# its actions are compared (see `engine.action_difference`).
ACTIONS_MASK = "actions_mask"


@dataclass
class ProgramFiles:
    """The files of one compiled program, relative to the bundle folder.

    Args:
        file (`str`):
            The program file.
        data (`str`, *optional*):
            A second file the runtime loads with the program, such as its weights.
    """

    file: str
    data: str | None = None


@dataclass
class ProgramRun:
    """One run of a program. Runs connect to each other by the names of their values.

    Args:
        program (`str`):
            The program it runs: its name, a key of the manifest's `programs`. Several runs may run one
            program.
        inputs (`list[str]`):
            The names of the values it reads, in the order of the program's inputs: keys of the robot's
            frame such as `observation.state`, `noise`, constants, or outputs of an earlier run.
        outputs (`list[str]`):
            The names of the values it writes, in the order of the program's outputs. The last run writes
            `action`.
    """

    program: str
    inputs: list[str]
    outputs: list[str]


@dataclass
class TaskTokens:
    """How the task becomes the `task_embeddings` and `task_length` values the programs take.

    The task text is cleaned and placed in the prompt by `prompt_ops`, the tokenizer splits it into token
    ids, with its special tokens and without padding or truncation, and each id picks its row of the
    embedding table. The programs take `task_embeddings` as float32 `[max_tokens, width]`, with no batch
    dimension: those rows as the table holds them, so a policy that scales them does so in its programs,
    then rows of zeros. `task_length`, int64 `[1]`, counts the real rows.

    The bundle holds the tokenizer file `tokenizer.json`, in the format of the `tokenizers` library, the embedding
    table `token_embeddings.safetensors`, one tensor in float32 or bfloat16, and `known_tasks.json`, which maps each
    task known at export to its token ids, so those tasks never load the tokenizer. A bundle without the tokenizer
    file runs only its known tasks: for a policy whose task rows no tokenizer makes, such as Praxis-1's encoded
    prompts, the table holds every known task's rows and the ids pick them.

    Args:
        prompt_ops (`list[list[str]]`):
            The ops that make the prompt text from the task, in order, each a name and its arguments:
            `["strip"]`, `["lower"]`, `["replace", old, new]`, `["keep", kind, ...]` (keeps the characters of
            each kind: `alnum`, `space`, or one literal character), `["default", text]` (for an empty
            task), and `["template", "... {task} ..."]`.
        max_tokens (`int`):
            The most tokens the programs take.
    """

    prompt_ops: list[list[str]]
    max_tokens: int


@dataclass
class ActionTokens:
    """How the token ids the runs write as `generated_tokens` become the actions later runs read as `decoded_actions`.

    pi0-FAST writes its action chunk as text: `Action: `, the chunk's FAST tokens, then an end marker. FAST quantizes
    the discrete cosine transform (DCT) of each action component over the chunk, writes each coefficient as one
    character, and compresses the characters with byte-pair encoding. The bundle keeps the ids before the first end
    marker, turns each into its FAST token, skips the ones that are none, such as those of `Action: `, joins the
    tokens' characters back into the coefficients and inverts the DCT, without PyTorch (see
    `lerobot.bundle.action_tokens`). It decodes the tokens before the first run that reads `decoded_actions`. The
    bundle holds the FAST tokenizer as `action_tokenizer.json`, a byte-level BPE in the format of the `tokenizers`
    library.

    A run that reads `generated_tokens` and writes them adds one token. Once they hold the end marker, the bundle skips
    these runs, and the values they write keep the values they read, so only such runs and the decoding may read them.

    Args:
        id_offset (`int`):
            The FAST token of a generated id is `id_offset - id`.
        end (`int`):
            The id of the end marker.
        start (`list[int]`):
            The ids the generated tokens must start with, or none for a policy that does not check.
        min_token (`int`):
            The coefficient of the character `chr(0)`.
        scale (`float`):
            What the coefficients were multiplied by before they were rounded.
        horizon (`int`):
            The number of actions the decoding makes: the rows of `decoded_actions`.
        action_dim (`int`):
            The components of one action: the columns of `decoded_actions`.
    """

    id_offset: int
    end: int
    start: list[int]
    min_token: int
    scale: float
    horizon: int
    action_dim: int


@dataclass
class Target:
    """The GPU a bundle's programs were built on, when they run only on that kind of GPU.

    Args:
        gpu (`str`):
            The GPU's name, such as `Orin`.
        compute_capability (`str`):
            Its compute capability, such as `"8.7"`.
    """

    gpu: str
    compute_capability: str


@dataclass(kw_only=True)
class BundleManifest:
    """The contents of a bundle's `export.json`.

    Args:
        format_version (`int`, *optional*, defaults to `1`):
            Changes only when a reader of an older version could not run the bundle.
        backend (`str`):
            The `--backend.type` that compiled the programs.
        runtime (`str`):
            The runtime that loads the programs, such as `executorch`.
        runtime_imports (`list[str]`, *optional*):
            Python modules to import before the programs load, such as one that registers a compiler's
            kernels with the runtime.
        runtime_options (`dict[str, dict[str, bool | int | str]]`, *optional*):
            Settings the runtime applies before the programs load, chosen by the backend that compiled them.
            For ExecuTorch, the options of its backends, by backend name. They hold for the rest of the
            process, so bundles loaded after this one run with them too. LeRobot passes them on as they
            are; what a backend does with an option it does not read is up to the backend.
        programs (`dict[str, ProgramFiles]`):
            The compiled programs, by name.
        runs (`list[ProgramRun]`):
            The runs of the programs, in order.
        first_runs (`list[list[ProgramRun]]`, *optional*):
            For a policy whose first chunks after a reset compute otherwise than the later ones, the runs of each
            of them, one list per chunk. The chunks after them run `runs`. The test case then plays several
            chunks from a reset as a robot would: its frame values hold the frames of every control tick, its
            noise that of each chunk, and its actions the one played at each tick.
        task_tokens (`TaskTokens`, *optional*):
            How the task becomes the programs' `task_embeddings` and `task_length`. A bundle with it can run
            any task; one without it runs only `task`.
        action_tokens (`ActionTokens`, *optional*):
            How the token ids the runs generate become the actions later runs take, for a policy that writes its
            actions as tokens.
        noise_shape (`list[int]`, *optional*):
            The shape of the starting noise the programs take as `noise`. `None` for a policy that takes
            none. A run that writes `noise` draws it; without one, the engine draws it on the host. The test
            case's recorded noise replaces the draw when the bundle checks itself.
        history (`dict[str, int]`, *optional*):
            For each key of the robot's frame that the programs read with its past values, how many: the
            programs take that key as its last N frames, oldest first, stacked on a new first axis. After a
            reset, the first frame stands in for the ones not seen yet. Keys not listed are the current frame
            only. Without `first_runs`, the test case then holds the frames of several control ticks in each
            frame value, oldest first, and the actions computed at the last one.
        carry (`list[str]`, *optional*):
            The values the runs pass from one chunk to the next, such as a cache or the warm start of a planner. The
            runs read one like any value, and what it holds after the last run is what the next chunk reads, in its
            own type and where that run left it. After a reset there are none: the `first_runs` write them.
        task (`str`, *optional*):
            The task the programs were exported for, if any.
        action_names (`list[str]`, *optional*):
            The robot's action components in the order the actions hold them, when the policy records them.
        action_scale (`list[float]`):
            For each action component, the robot units of one step of the policy's normalized actions.
        tolerance (`float`):
            The largest difference allowed between the actions the programs compute for the test case and
            the ones PyTorch computed, in normalized units: robot units divided by `action_scale`.
        target (`Target`, *optional*):
            The GPU the programs were built on, when they run only on that kind of GPU. `None` for every
            other device: programs that run anywhere their runtime does, or on an accelerator the bundle does
            not check, such as a Snapdragon chip's NPU.
        runtime_versions (`dict[str, str]`, *optional*):
            The version of each Python module the programs were built with and need to load, such as
            `executorch`, by module name.
        exact_runtime_modules (`list[str]`, *optional*):
            The modules of `runtime_versions` the programs load only at that exact version, such as `tensorrt`.
        lerobot_version (`str`, *optional*):
            The LeRobot that wrote the bundle, as a record. Nothing reads it.
    """

    format_version: int = FORMAT_VERSION
    backend: str
    runtime: str
    runtime_imports: list[str] = field(default_factory=list)
    # Values as JSON holds them: for `bool | int | str`, draccus would read the text "3" as a number.
    runtime_options: dict[str, dict[str, Any]] = field(default_factory=dict)
    programs: dict[str, ProgramFiles]
    runs: list[ProgramRun]
    first_runs: list[list[ProgramRun]] = field(default_factory=list)
    task_tokens: TaskTokens | None = None
    action_tokens: ActionTokens | None = None
    noise_shape: list[int] | None = None
    history: dict[str, int] = field(default_factory=dict)
    carry: list[str] = field(default_factory=list)
    task: str | None = None
    action_names: list[str] | None = None
    action_scale: list[float]
    tolerance: float
    target: Target | None = None
    runtime_versions: dict[str, str] = field(default_factory=dict)
    exact_runtime_modules: list[str] = field(default_factory=list)
    lerobot_version: str | None = None

    def __post_init__(self) -> None:
        """Refuse a tolerance or a scale that would let any program pass its check."""
        if not math.isfinite(self.tolerance) or self.tolerance < 0:
            raise ValueError(f"The tolerance must be a finite number of at least 0, not {self.tolerance}.")
        if not self.action_scale or not all(math.isfinite(s) and s > 0 for s in self.action_scale):
            raise ValueError(f"The action scale must hold finite numbers above 0, not {self.action_scale}.")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BundleManifest:
        """Read a manifest, refusing one this version of LeRobot cannot run."""
        version = data.get("format_version")
        if not isinstance(version, int) or version != FORMAT_VERSION:
            fix = (
                "Upgrade LeRobot."
                if isinstance(version, int) and version > FORMAT_VERSION
                else "Export the policy again."
            )
            raise ValueError(
                f"This bundle has format version {version}, but this version of LeRobot runs version "
                f"{FORMAT_VERSION}. {fix}"
            )
        try:
            return draccus.decode(cls, data)
        except DecodingError as error:
            # Also for a key it does not know: one added later can change how the programs run.
            raise ValueError(
                "This version of LeRobot cannot read the bundle's manifest: upgrade LeRobot, or export the policy "
                f"again. {error}"
            ) from error
        except ParsingError as error:
            # What `__post_init__` refused.
            raise ValueError(str(error.__cause__)) from error

    def to_dict(self) -> dict[str, Any]:
        """The manifest as JSON-ready data, without the fields left at their default except `format_version`.

        A reader refuses a key it does not know, so a field a later version adds stops this one only in a
        bundle that sets it.
        """
        data = asdict(self, dict_factory=lambda items: {name: v for name, v in items if v is not None})
        return {name: value for name, value in data.items() if value not in ([], {})}


@dataclass
class Bundle:
    """A bundle folder and its manifest.

    Besides the files the manifest names, the folder holds the test case `test.safetensors`: a frame, the noise,
    and the expected actions under `action`. Named arrays the programs read, such as the timesteps of a sampler,
    are in `constants.safetensors`.

    Args:
        path (`Path`):
            The bundle folder.
        manifest (`BundleManifest`):
            Its `export.json`.
    """

    path: Path
    manifest: BundleManifest

    @classmethod
    def read(cls, path: str | Path) -> Bundle:
        """Read the bundle in the folder `path`."""
        path = Path(path)
        return cls(path, BundleManifest.from_dict(json.loads((path / MANIFEST).read_text())))

    def write(self) -> None:
        """Write the manifest into the bundle folder."""
        (self.path / MANIFEST).write_text(json.dumps(self.manifest.to_dict(), indent=2) + "\n")


def is_bundle(path: str | Path) -> bool:
    """Whether `path` is a local folder written by `lerobot-export`, rather than a policy checkpoint."""
    return (Path(path) / MANIFEST).is_file()
