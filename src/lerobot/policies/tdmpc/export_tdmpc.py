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

"""Export TD-MPC as one program that plans each chunk with MPPI/CEM, reading its random draws from the noise.

At every chunk TD-MPC samples action sequences, scores them with its world model, and refines a Gaussian over
them for a fixed number of iterations, warm started from the mean its previous plan ended with. The program does
the same: it takes the robot's frame, the noise its draws read and that mean, and returns the actions
`select_action` queues from the plan and the mean for the next one. The bundle passes the mean from chunk to chunk
as its `carry`. The first chunk after a reset reads zeros instead, which the planner treats exactly as no
previous plan.
A policy that does not plan (`use_mpc=False`) acts with its policy network alone, and its program takes only the
frame.
"""

from __future__ import annotations

from dataclasses import replace
from typing import cast

import numpy as np
import torch
from torch import Tensor, nn

from lerobot.bundle import ProgramRun
from lerobot.configs import PolicyFeature
from lerobot.export import FrameBatch, ReplayDraws, RunPlan, StatefulChunkRecipe, TestCase, split_draws
from lerobot.processor import PolicyProcessorPipeline
from lerobot.utils.constants import ACTION

from ..common.export_utils import PolicyPart
from .modeling_tdmpc import TDMPCPolicy

# The mean the program reads and writes, as the bundle carries it from chunk to chunk, and the zeros the first chunk
# reads in its place.
PLAN_MEAN, NO_PLAN = "plan_mean", "no_plan"


class TDMPCExportRecipe(StatefulChunkRecipe):
    """TD-MPC's rollout as one program: the frame, the noise and the previous plan's mean in; the chunk and the
    plan's mean out.

    When the policy plans, the test case's later chunks cover the warm start; without planning it is one chunk with
    no noise.
    """

    # The planner keeps the best of its sampled trajectories, and TF32's rounding changed which: it moved the
    # actions by 9.3e-3 and 3.0e-2 on two test frames of a TD-MPC with random weights.
    tf32 = False

    def execution_steps(self) -> int:
        config = self.policy.config
        # What `select_action` queues from one plan: the first action repeated, or the first few.
        return config.n_action_repeats if config.n_action_repeats > 1 else config.n_action_steps

    def test_case(self) -> TestCase:
        """The case of `make_case`. Without planning, its one chunk reads the first frame alone."""
        case = super().test_case()
        if self.policy.config.use_mpc:
            return case
        frame = {name: ticks[0] for name, ticks in case.frame.items()}
        return replace(case, frame=frame, actions=case.actions[: self.execution_steps()])

    def modules(self) -> dict[str, nn.Module]:
        batch = self.frame_batch(self.program_preprocessor())
        return {
            "model": _TDMPCChunk(
                self.policy, batch, self.postprocessor, self.execution_steps(), self.draw_shapes
            )
        }

    def plan(self) -> RunPlan:
        """One run per chunk, which reads the mean of the previous plan when the policy plans."""
        config = self.policy.config
        if not config.use_mpc:
            return RunPlan(runs=[ProgramRun("model", self.input_names, [ACTION])])
        outputs = [ACTION, PLAN_MEAN]
        # TD-MPC refuses to build without an action feature.
        action = cast(PolicyFeature, config.action_feature)
        return RunPlan(
            runs=[ProgramRun("model", [*self.input_names, PLAN_MEAN], outputs)],
            first_runs=[[ProgramRun("model", [*self.input_names, NO_PLAN], outputs)]],
            constants={NO_PLAN: np.zeros((config.horizon, 1, action.shape[0]), np.float32)},
            carry=[PLAN_MEAN],
        )


class _TDMPCChunk(PolicyPart):
    """The program of [`TDMPCExportRecipe`]."""

    def __init__(
        self,
        policy: TDMPCPolicy,
        batch: FrameBatch,
        postprocessor: PolicyProcessorPipeline,
        execution_steps: int,
        draw_shapes: list[tuple[int, ...]],
    ):
        # The target model and the value head are for training only, and the policy alone runs no planner.
        planner = ("model._dynamics", "model._reward", "model._Qs") if policy.config.use_mpc else ()
        super().__init__(policy, ("model._encoder", "model._pi", *planner))
        self.batch = batch
        self.postprocessor = postprocessor
        self.execution_steps = execution_steps
        self.draw_shapes = draw_shapes

    def forward(self, *inputs: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        config = self.policy.config
        cameras_and_state = len(self.batch.frame_names)
        z = self.policy.model.encode(self.batch(*inputs[:cameras_and_state]))
        mean = None
        if config.use_mpc:
            noise, previous = inputs[cameras_and_state:]
            with ReplayDraws(split_draws(noise, self.draw_shapes)):
                actions, mean = self.policy.plan_with_warm_start(z, previous)
        else:
            actions = self.policy.model.pi(z).unsqueeze(0)
        actions = torch.clamp(actions, -1, +1)
        if config.n_action_repeats > 1:
            chunk = actions[:1].expand(self.execution_steps, -1, -1)
        else:
            chunk = actions[: self.execution_steps]
        robot_actions = self.postprocessor(chunk.transpose(0, 1))[0].float()
        return robot_actions if mean is None else (robot_actions, mean)
