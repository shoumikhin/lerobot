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

"""Export VQ-BeT as one program that reads its last `n_obs_steps` frames and samples its codes from the noise."""

from __future__ import annotations

from typing import Any

from torch import Tensor

from lerobot.policies import PreTrainedPolicy

from ..common.export_history import HistoryChunkRecipe


class VQBeTExportRecipe(HistoryChunkRecipe):
    """VQ-BeT's rollout as one program: the last `n_obs_steps` frames and the noise in, the action chunk out."""

    def execution_steps(self) -> int:
        return self.policy.config.action_chunk_size

    def program_chunk(self, policy: PreTrainedPolicy, batch: dict[str, Any], noise: Tensor | None) -> Tensor:
        """What `predict_action_chunk` computes from its queues, with the draws of its codes read from `noise`."""
        with self._replay(noise):
            return policy.vqbet(batch, rollout=True)
