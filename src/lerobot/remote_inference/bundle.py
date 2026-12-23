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

"""Serve a bundle written by `lerobot-export`."""

from __future__ import annotations

import time

import torch

from lerobot.bundle import BundleEngine
from lerobot.inference import (
    ActionChunk,
    ActionProvenance,
    ExecutionMode,
    FeatureSpec,
    ObservationSnapshot,
    PolicyCapabilities,
)
from lerobot.utils.constants import ACTION
from lerobot.utils.robot_utils import assert_state_matches_action_order


class BundleRunner:
    """The runner of a deployment whose model is a bundle: one run of its programs per chunk.

    A bundle runs as it was compiled, so it serves plain chunks of its own length and answers no text.

    Args:
        engine (`BundleEngine`):
            The loaded bundle, already checked against its test case.
        action_interval (`float`):
            Seconds between two actions of a chunk.
        features (`tuple[FeatureSpec, ...]`):
            The observation features the server takes, named as the bundle names them.
        action_feature (`FeatureSpec`):
            The action the server returns.
    """

    def __init__(
        self,
        engine: BundleEngine,
        *,
        action_interval: float,
        features: tuple[FeatureSpec, ...],
        action_feature: FeatureSpec,
    ) -> None:
        """Refuse features or actions that differ from what the bundle takes and returns."""
        if not action_feature.names:
            raise ValueError("A bundle needs the names of its action components in action_feature.")
        # Named components already make the feature one-dimensional.
        if action_feature.name != ACTION or action_feature.dtype != "float32":
            raise ValueError(f"A bundle returns float32 actions named {ACTION!r}.")
        served = {feature.name: tuple(feature.shape) for feature in features}
        if wrong := [
            f"{name} {shape} (features give {served.get(name)})"
            for name, shape in engine.frame_shapes.items()
            if served.get(name) != shape
        ]:
            raise ValueError(
                f"The bundle reads {'; '.join(wrong)}. Give the server's features the bundle's names and "
                "shapes."
            )
        names = list(action_feature.names)
        if engine.action_names is not None and names != engine.action_names:
            raise ValueError(
                f"The bundle returns the actions {engine.action_names}, not {names}. Set "
                "action_feature.names to them."
            )
        if len(names) != engine.action_dim:
            raise ValueError(
                f"The bundle returns {engine.action_dim} action components, not {len(names)}. Name that "
                "many in action_feature.names."
            )
        dtypes = engine.frame_dtypes
        if unread := sorted({feature.name for feature in features} - set(dtypes)):
            raise ValueError(f"The bundle does not read the features {unread}. Serve only the ones it takes.")
        if wrong := [
            f"{feature.name} as {dtypes[feature.name]} (not {feature.dtype})"
            for feature in features
            if feature.dtype != dtypes[feature.name]
        ]:
            raise ValueError(f"The bundle takes {'; '.join(wrong)}.")
        assert_state_matches_action_order(
            {feature.name: {"names": feature.names} for feature in features}, names
        )
        self.engine = engine
        self._default_task = engine.task
        self.capabilities = PolicyCapabilities(
            modes=(ExecutionMode.CHUNK,),
            prediction_steps=engine.chunk_length,
            execution_steps=engine.chunk_length,
            action_interval=action_interval,
            features=features,
            action_feature=action_feature,
        )

    def predict(self, observation: ObservationSnapshot, **_: object) -> ActionChunk:
        """Run the bundle on one observation and return its chunk.

        An empty task stands for the one the bundle was exported for. A plain chunk reads no continuation, so
        the server's other arguments are not used.
        """
        task = observation.task or self._default_task
        if task != self.engine.task:
            self.engine.set_task(task)
        started = time.perf_counter()
        actions = self.engine.predict_chunk(observation.features)
        return ActionChunk(
            model_actions=None,
            canonical_actions=torch.from_numpy(actions),
            provenance=ActionProvenance(
                capture_time=observation.capture_time,
                task=observation.task,
                task_version=observation.task_version,
                observation_id=observation.observation_id,
            ),
            execution_steps=len(actions),
            server_durations={"policy": time.perf_counter() - started},
        )

    def query(self, observation: ObservationSnapshot, *, kind: str, text: str) -> str:
        """A bundle holds no text model."""
        raise ValueError("This deployment serves a bundle, which answers no text queries.")

    def reset(self, *, full: bool = True) -> None:
        """Drop what the engine keeps between chunks, on a full reset only.

        The server's invalidate (`full=False`), such as for a pause, keeps the carried values. A new instruction
        drops them in `predict`. The server runs whole chunks, so no action is queued.
        """
        if full:
            self.engine.reset()
