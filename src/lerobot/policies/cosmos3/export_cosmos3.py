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

"""Export Cosmos3 as a chain of programs: an encoder, a solver step run once per timestep, and the actions.

One action chunk runs as these programs, which pass their values to each other by name:

::

    encode        the frame and the flat noise -> the starting state: the noisy video latents and actions, flat
    step x30      the state and the solver's history -> the next state and history
    actions       the denoised state -> the actions to play, in robot units

Cosmos3 denoises the latents of a future video and an action chunk together. The two noises it draws for a chunk
are one flat noise input. Its prompt holds the task and the canvas size, not the frame, so the programs hold the
prompt's token ids and the M-RoPE positions and sequence plan the policy computes from its latent grid on the host.
Each step of its UniPC solver is linear in the state, the network's velocity, the solver's earlier model outputs and
its last sample, with coefficients that depend only on the step. The recipe measures them once on the policy's own
scheduler, and the step runs pass the solver's history to each other. The video is never decoded, so the VAE
decoder is left out, and only the guidance-free sampling exports.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, cast

import numpy as np
import torch
from torch import Tensor, nn

from lerobot.bundle import ProgramRun
from lerobot.export import (
    BFLOAT16_STEPS_TOLERANCE,
    FLOAT32_TOLERANCE,
    ActionChunkRecipe,
    FrameBatch,
    Part,
    repeated_runs,
    split_draws,
)
from lerobot.processor import PolicyProcessorPipeline
from lerobot.utils.constants import ACTION

from ..common.export_utils import PolicyPart
from .configuration_cosmos3 import Cosmos3Config
from .modeling_cosmos3 import Cosmos3Policy, FlowState, SequencePlan

if TYPE_CHECKING:
    from diffusers import UniPCMultistepScheduler

    from lerobot.export import ExportConfig

NETWORK = "model.network"


class Cosmos3Encode(PolicyPart):
    """The frame and the flat noise in, the flat starting state out: the noisy video latents, then the actions.

    It runs what `OmniMoTModel.generate` runs before its solver, with the latent grid and the sequence plan held.
    """

    def __init__(
        self,
        policy: Cosmos3Policy,
        batch: FrameBatch,
        plan: SequencePlan,
        shapes: list[tuple[int, ...]],
    ):
        super().__init__(policy, (f"{NETWORK}.vae.encoder", f"{NETWORK}.vae.quant_conv"))
        self.batch = batch
        self.shapes = shapes
        self.plan = plan

    def forward(self, *inputs: Tensor) -> Tensor:
        *frame, noise = inputs
        batch = self.batch(*frame)
        model = self.policy.model
        *_, frames, height, width = self.shapes[0]
        latents = model.network.encode_content(batch["pixel_values_videos_gen"], height, width)
        latents = nn.functional.pad(latents, (0, 0, 0, 0, 0, frames - latents.shape[2]))
        placeholder = latents.new_zeros(1, self.policy.config.chunk_size, self.policy.config.max_action_dim)
        actions = model.pack_actions(placeholder, self.policy.prepare_state(batch))
        noise = FlowState(*split_draws(noise, self.shapes))
        ones = actions.new_ones(1)
        noisy = model.add_noise(FlowState(latents, actions), noise, ones, ones, self.plan)
        return torch.cat([noisy.video_latents.flatten(), noisy.actions.flatten()])


class Cosmos3Step(PolicyPart):
    """One step of `OmniMoTModel.sample`: the flat state, the solver's history, the timestep and the step's
    coefficients in, the next state and history out.

    The coefficients map the state, the network's velocity and the history to the next state and history.
    """

    def __init__(
        self,
        policy: Cosmos3Policy,
        sequence: dict[str, Tensor],
        plan: SequencePlan,
        shapes: list[tuple[int, ...]],
    ):
        modules = (
            "mot_backbone.model.language_model",
            "time_embedder",
            "vae2llm",
            "llm2vae",
            "action2llm",
            "llm2action",
            "action_modality_embed",
        )
        super().__init__(policy, tuple(f"{NETWORK}.{name}" for name in modules))
        self.shapes = shapes
        for name, value in sequence.items():
            self.register_buffer(name, value)
        self.plan = plan

    def forward(self, *inputs: Tensor) -> tuple[Tensor, ...]:
        state, *history, timestep, coefficients = inputs
        x_t = FlowState(*split_draws(state, self.shapes))
        model = self.policy.model
        velocity = model.predict_velocity(
            x_t, timestep, timestep, self.plan, self.input_ids, self.position_ids, self.attention_mask
        )
        velocity = model.mask_velocity(velocity, self.plan)
        flat_velocity = torch.cat([velocity.video_latents.flatten(), velocity.actions.flatten()])
        terms = torch.stack([state, flat_velocity, *history])
        # Products summed one by one, not a matrix product, which a backend may round to TF32.
        return tuple((row[:, None] * terms).sum(0) for row in coefficients.unbind(0))


class Cosmos3Actions(PolicyPart):
    """The denoised flat state in, the actions to play out, in robot units."""

    def __init__(
        self, policy: Cosmos3Policy, postprocessor: PolicyProcessorPipeline, shapes: list[tuple[int, ...]]
    ):
        super().__init__(policy)
        self.postprocessor = postprocessor
        self.shapes = shapes
        self.execution_steps = policy.chunk_inference_spec().execution_steps

    def forward(self, state: Tensor) -> Tensor:
        _, actions = split_draws(state, self.shapes)
        actions = self.policy.model.unpack_actions(actions)[:, :, : self.policy.config.original_action_dim]
        return self.postprocessor(actions)[0, : self.execution_steps].float()


def solver_coefficients(scheduler: UniPCMultistepScheduler) -> tuple[list[Tensor], list[Tensor]]:
    """Each step's timestep, and the float64 matrix that maps `(state, velocity, *history)` to `(next state, *history)`.

    The history is the scheduler's model outputs, then its last sample. A step is linear in all of them, so a step on
    unit vectors gives its matrix.
    """
    # Shaped like a batch of latents, [batch, channels, elements], as the scheduler takes them.
    state, velocity, *history = torch.eye(3 + len(scheduler.model_outputs), dtype=torch.float64)[
        :, None, :, None
    ]
    timesteps, matrices = [], []
    for timestep in scheduler.timesteps:
        *scheduler.model_outputs, scheduler.last_sample = history
        following = scheduler.step(velocity, timestep, state).prev_sample
        rows = [following, *scheduler.model_outputs, scheduler.last_sample]
        timesteps.append(torch.tensor([float(timestep)], dtype=torch.float32))
        matrices.append(torch.cat(rows).flatten(1))
    return timesteps, matrices


class Cosmos3ExportRecipe(ActionChunkRecipe):
    """Cosmos3 as a chain of programs: see this module's documentation."""

    # The solver runs 30 steps by default.
    bfloat16_tolerance = BFLOAT16_STEPS_TOLERANCE
    # The canvas rounds a float32 bicubic resize to uint8 levels, and a random test frame puts about 1% of the
    # resized values on or very near the halfway point between two levels, where float32 rounding alone picks the
    # level. On Cosmos3-Edge-Policy-LIBERO that moved the actions of an XNNPACK bundle by 1.9e-4 to 3.6e-4 on 4 random
    # frames, and by 3.4e-3 and 0.17 on 2 that `_moved_copies` finds. A 1% scale error in one of its 28 layers moved
    # them by 7.0e-4 to 5.6e-3, and a skipped layer by 1.3e-2.
    float32_tolerance = 1e-3
    # The step sums the solver's terms in another order than the scheduler.
    exact = False

    def execution_steps(self) -> int:
        """The steps rollout plays of a chunk, for a checkpoint that samples without guidance."""
        guidance_scale = cast(Cosmos3Config, self.policy.config).guidance_scale
        if guidance_scale != 1.0:
            raise ValueError(
                "Cosmos3 exports without classifier-free guidance: use a checkpoint with guidance_scale=1, not "
                f"{guidance_scale}."
            )
        return super().execution_steps()

    def _set_tolerances(self, cfg: ExportConfig, default: float) -> None:
        super()._set_tolerances(cfg, default)
        # In PyTorch the canvas rounds the same way in the chain and in the policy, so neither `float32_tolerance` nor
        # --tolerance, which allow for the compiler, loosen the check of the chain. The two matched to 1.9e-6 on
        # Cosmos3-Edge-Policy-LIBERO.
        if self.policy.config.dtype != torch.bfloat16:
            self.tolerance = FLOAT32_TOLERANCE

    def _moved_copies(
        self, frame: dict[str, np.ndarray], noise: np.ndarray | None
    ) -> Iterator[tuple[dict[str, np.ndarray], np.ndarray | None]]:
        """Also a copy whose images have another uint8 level in 1 of 401 values.

        On Cosmos3-Edge-Policy-LIBERO that changes about 700 of the 184,320 levels of the canvas, and ExecuTorch's resize
        about 350.
        """
        yield from super()._moved_copies(frame, noise)
        images = {name: frame[name].copy() for name in self._visual}
        for image in images.values():
            image.flat[::401] ^= 1
        yield frame | images, noise

    def _read_prompt(self, frame: dict[str, np.ndarray]) -> None:
        """Set the prompt's token ids, mask and M-RoPE positions, and the sequence plan.

        No frame changes them, which the checks of the chain on two frames hold.
        """
        model = cast(Cosmos3Policy, self.policy).model
        config = cast(Cosmos3Config, self.policy.config)
        self.reset()
        with torch.no_grad():
            batch = self.preprocessor(self.observation(frame, self.task))
        grid = batch["video_grid_thw_gen"]
        num_actions = config.chunk_size + int(config.use_state)
        self._sequence_plan = model.build_sequence_plan(grid, num_actions)
        self._sequence = {
            "input_ids": batch["input_ids"],
            "attention_mask": batch["attention_mask"],
            "position_ids": model.network.get_rope_index(
                batch["input_ids"],
                grid,
                batch["second_per_grid_ts_gen"],
                num_actions=num_actions,
                action_start_frame_offset=self._sequence_plan.action_start_frame_offset,
                attention_mask=batch["attention_mask"],
                mm_token_type_ids=batch.get("mm_token_type_ids"),
            ),
        }

    def parts(self) -> Iterator[Part]:
        """The encoder, the solver's step and the actions."""
        policy = cast(Cosmos3Policy, self.policy)
        self._read_prompt(self.test_case().frame)
        batch = self.frame_batch(self.preprocessor)
        # The draws are the starting video latents and actions, so they have their shapes.
        shapes = self.draw_shapes
        modules = {
            "encode": Cosmos3Encode(policy, batch, self._sequence_plan, shapes),
            "step": Cosmos3Step(policy, self._sequence, self._sequence_plan, shapes),
            "actions": Cosmos3Actions(policy, self.postprocessor, shapes),
        }
        timesteps, matrices = solver_coefficients(policy.model.make_scheduler())
        history = [f"history_{j}" for j in range(matrices[0].shape[0] - 1)]
        step_runs, constants = repeated_runs(
            "step",
            ["state", *history, "timestep", "coefficients"],
            ["state", *history],
            [
                {"timestep": timestep.numpy(), "coefficients": matrix.float().numpy()}
                for timestep, matrix in zip(timesteps, matrices, strict=True)
            ],
        )
        # What the first step reads, as no step before it wrote the history.
        constants.update({name: np.zeros(self._noise_shape, np.float32) for name in history})
        runs = [
            ProgramRun("encode", self.input_names, ["state"]),
            *step_runs,
            ProgramRun("actions", ["state"], [ACTION]),
        ]
        yield from self.chain_parts(modules, runs, constants)


Cosmos3NanoExportRecipe = Cosmos3ExportRecipe
Cosmos3EdgeExportRecipe = Cosmos3ExportRecipe
