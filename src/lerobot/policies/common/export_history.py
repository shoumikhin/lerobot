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

"""Export recipes for the policies that read past frames.

These policies keep their past frames in queues that `select_action` fills on every control tick. A bundle
keeps them instead (`RunPlan.history`), so its programs take each key of the frame as its last frames, stacked
oldest first, as many as the recipe's `history()` names.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from lerobot.export import ActionChunkRecipe, FrameBatch, RunPlan, TestCase
from lerobot.processor import PolicyProcessorPipeline
from lerobot.utils.constants import ACTION, OBS_IMAGES

from ..utils import populate_queues


class HistoryChunkRecipe(ActionChunkRecipe):
    """The default recipe for a policy that reads its past frames.

    Its frames hold a few control ticks, stacked oldest first, which fill the policy's queues tick by tick as
    `select_action` fills them. Those of the test case are at least two, so that their order counts, and fewer than
    the policy keeps when it keeps more than two, so that the first stands in for the missing ones. A subclass gives
    `program_chunk`, the policy's chunk from a batch that holds what its queues hold, or the `parts`."""

    # On a GPU the parts and the policy sum in other orders, so they drift apart by float32 rounding.
    exact = False

    def execution_steps(self) -> int:
        return self.policy.config.n_action_steps

    def history(self) -> dict[str, int]:
        """How many frames of each key the bundle keeps: `n_obs_steps` of every key."""
        return dict.fromkeys(self.features, self.policy.config.n_obs_steps)

    def plan(self) -> RunPlan:
        """The default recipe's runs, which read every key of the frame with its past values."""
        return replace(super().plan(), history=self.history())

    def frame_batch(self, preprocessor: PolicyProcessorPipeline) -> HistoryBatch:
        queued = [key for key in self.policy._queues if key != ACTION]
        return HistoryBatch(
            super().frame_batch(preprocessor), list(self.policy.config.image_features), queued
        )

    def make_case(self, frame: dict[str, np.ndarray]) -> TestCase:
        return super().make_case(self._stack([frame, *self.random_ticks()[1:]]))

    def random_ticks(self) -> list[dict[str, np.ndarray]]:
        return [self.random_frame() for _ in range(max(self.policy.config.n_obs_steps - 1, 2))]

    def _other_frame(self) -> dict[str, np.ndarray]:
        # More ticks than the bundle keeps, so that each frame the programs take is another one, as on a robot.
        return self._stack([self.random_frame() for _ in range(max(self.history().values()) + 1)])

    def _stack(self, ticks: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
        return {name: np.stack([tick[name] for tick in ticks]) for name in self.features}

    def _check_select_action(
        self, frame: dict[str, np.ndarray], postprocess: Callable[[Tensor], Tensor], scale: np.ndarray
    ) -> None:
        super()._check_select_action(split_ticks(frame)[0], postprocess, scale)

    def _chunk_after(
        self, frames: list[dict[str, np.ndarray]], postprocess: Callable[[Tensor], Tensor]
    ) -> np.ndarray:
        return self._reference(self._stack(frames), None, postprocess)

    def _batch(self, frame: dict[str, np.ndarray]) -> dict[str, Any]:
        """The last tick's batch, after `select_action`'s work on each tick: preprocess, stack the cameras, queue."""
        for tick in split_ticks(frame):
            batch = _tick_batch(super()._batch(tick), list(self.policy.config.image_features))
            self.policy._queues = populate_queues(self.policy._queues, batch)
        return batch

    def _inputs(self, frame: dict[str, np.ndarray], noise: np.ndarray | None) -> tuple[Tensor, ...]:
        """Each key's last frames, as many as `history` keeps, the first standing in for any not seen yet."""
        kept = {}
        for name, size in self.history().items():
            value = frame[name]
            kept[name] = np.stack([value[0]] * max(size - len(value), 0) + list(value[-size:]))
        return super()._inputs(kept, noise)


def split_ticks(frame: dict[str, Any]) -> list[dict[str, Any]]:
    """The frames of `frame`'s control ticks, one by one."""
    return [dict(zip(frame, values, strict=True)) for values in zip(*frame.values(), strict=True)]


def _tick_batch(batch: dict[str, Any], image_features: list[str]) -> dict[str, Any]:
    """The preprocessor's batch as the policies queue it: no action, and the cameras under `observation.images`."""
    batch = {key: value for key, value in batch.items() if key != ACTION}
    if image_features:
        batch[OBS_IMAGES] = torch.stack([batch[key] for key in image_features], dim=-4)
    return batch


class HistoryBatch(nn.Module):
    """The robot's last frames in, each stacked `[ticks, *shape]`; the batch `predict_action_chunk` reads out.

    The queued keys are stacked on the second axis, as `predict_action_chunk` stacks its queues; the other keys are
    those of the last tick.

    Args:
        batch (`FrameBatch`):
            The batch of one tick.
        image_features (`list[str]`):
            The policy's cameras, in the order it stacks them.
        queued (`list[str]`):
            The keys the policy keeps the past values of.
    """

    def __init__(self, batch: FrameBatch, image_features: list[str], queued: list[str]):
        super().__init__()
        self.batch = batch
        self.frame_names = batch.frame_names
        self.image_features = image_features
        self.queued = queued

    def forward(self, *frames: Tensor) -> dict[str, Tensor]:
        # TensorRT holds uint8 tensors only at an engine's inputs, so a tick taken from a uint8 frame would
        # run outside the engine. The cast in `to_policy_input` then changes nothing.
        names, visual = self.frame_names, self.batch.visual
        frames = tuple(x.float() if n in visual else x for n, x in zip(names, frames, strict=True))
        ticks = [
            _tick_batch(self.batch(*(x[tick] for x in frames)), self.image_features)
            for tick in range(frames[0].shape[0])
        ]
        return {**ticks[-1], **{key: torch.stack([b[key] for b in ticks], dim=1) for key in self.queued}}
