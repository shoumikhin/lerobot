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

"""Compile a trained policy ahead of time into a bundle that `lerobot-rollout` runs instead of the policy.

A recipe turns the policy into parts, a backend compiles each part into a program file, and the bundle
holds the files with a manifest and a test case. The run side lives in [`lerobot.bundle`].
"""

from .backends.executorch import EXPORT_EXTRA, ExecuTorchConfig, lower
from .backends.executorch_tensorrt import ExecuTorchTensorRTConfig, torch_tensorrt_has_setting
from .configs import ExportBackendConfig, ExportConfig
from .program_check import ProgramCheck, in_float32
from .recipe import (
    BFLOAT16_STEPS_TOLERANCE,
    BFLOAT16_TOLERANCE,
    FLOAT32_TOLERANCE,
    ActionChunkRecipe,
    ActionTokenData,
    ChainRecipe,
    ChunkActions,
    ExportRecipe,
    FrameBatch,
    Part,
    ReplayDraws,
    RunPlan,
    StatefulChunkRecipe,
    TaskTokenData,
    TestCase,
    VisionGridRecipe,
    action_pipelines,
    actions_mask,
    dataset_metadata,
    export_task,
    frame_shapes,
    known_task_tokens,
    load_policy,
    load_processors,
    measure_action_scale,
    play_from_reset,
    preprocessor_renames,
    random_frame,
    refuse_peft_adapter,
    repeated_runs,
    robot_features,
    split_draws,
    to_policy_input,
    whole_policy_fits,
    with_actions_mask,
)

__all__ = [
    "ActionChunkRecipe",
    "ActionTokenData",
    "BFLOAT16_STEPS_TOLERANCE",
    "BFLOAT16_TOLERANCE",
    "ChainRecipe",
    "ChunkActions",
    "EXPORT_EXTRA",
    "ExecuTorchConfig",
    "ExecuTorchTensorRTConfig",
    "ExportBackendConfig",
    "ExportConfig",
    "ExportRecipe",
    "FLOAT32_TOLERANCE",
    "FrameBatch",
    "Part",
    "ProgramCheck",
    "ReplayDraws",
    "RunPlan",
    "StatefulChunkRecipe",
    "TaskTokenData",
    "TestCase",
    "VisionGridRecipe",
    "action_pipelines",
    "actions_mask",
    "dataset_metadata",
    "export_task",
    "frame_shapes",
    "in_float32",
    "known_task_tokens",
    "load_policy",
    "load_processors",
    "lower",
    "measure_action_scale",
    "play_from_reset",
    "preprocessor_renames",
    "random_frame",
    "refuse_peft_adapter",
    "repeated_runs",
    "robot_features",
    "split_draws",
    "to_policy_input",
    "torch_tensorrt_has_setting",
    "whole_policy_fits",
    "with_actions_mask",
]
