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

"""A recipe that makes ACT start from a noise, as a flow-matching policy does: the noise is added to its actions.
Its plugin makes it ACT's recipe, as an `export_act.py` would, so importing this module changes nothing.
"""

from torch import Tensor

from lerobot.export.recipe import ActionChunkRecipe
from lerobot.policies import PreTrainedPolicy


class ACTNoiseRecipe(ActionChunkRecipe):
    def predict_chunk(self, policy: PreTrainedPolicy, batch: dict, noise: Tensor | None) -> Tensor:
        actions = super().predict_chunk(policy, batch, None)
        return actions if noise is None else actions + noise

    def _record_draws(self, *args) -> list[Tensor]:
        # ACT draws nothing: this is the noise that `predict_chunk` adds.
        self.draw_shapes = [(1, self.policy.config.chunk_size, 1)]
        return []


ACTExportRecipe = ACTNoiseRecipe
