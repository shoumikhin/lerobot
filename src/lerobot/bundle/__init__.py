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

"""The bundle format and its program runtimes.

These modules do not import PyTorch when they load, so the `lerobot-export` parent process and a process that only
runs a bundle's programs can load them without it.
"""

from .action_tokens import ActionDecoder
from .engine import BundleEngine, action_difference
from .executorch import EXECUTORCH_PACKAGE
from .manifest import (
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
    ActionTokens,
    Bundle,
    BundleManifest,
    ProgramFiles,
    ProgramRun,
    Target,
    TaskTokens,
    is_bundle,
)
from .runtime import Program, Runtime, prepare_runtime, register_runtime
from .target import cuda_gpu, runtime_versions
from .task_tokens import clean, tokenize

# NOTE: `main` of lerobot.bundle.rollout (the `lerobot-rollout --bundle.path` command) is intentionally NOT
# re-exported here: that module loads every robot driver and camera config.
# Import it from the module: ``from lerobot.bundle.rollout import main``

__all__ = [
    "ACTIONS_MASK",
    "ACTION_TOKENIZER",
    "ActionDecoder",
    "ActionTokens",
    "Bundle",
    "BundleEngine",
    "BundleManifest",
    "CONSTANTS",
    "DECODED_ACTIONS",
    "EMBEDDINGS",
    "EXECUTORCH_PACKAGE",
    "GENERATED_TOKENS",
    "KNOWN_TASKS",
    "NOISE",
    "Program",
    "ProgramFiles",
    "ProgramRun",
    "Runtime",
    "TASK_EMBEDDINGS",
    "TASK_LENGTH",
    "TEST_CASE",
    "TOKENIZER",
    "Target",
    "TaskTokens",
    "action_difference",
    "clean",
    "cuda_gpu",
    "is_bundle",
    "prepare_runtime",
    "register_runtime",
    "runtime_versions",
    "tokenize",
]
