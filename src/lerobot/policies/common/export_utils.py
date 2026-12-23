#!/usr/bin/env python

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

"""Export helpers shared by the policies' export recipes."""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch import nn

if TYPE_CHECKING:
    from lerobot.policies import PreTrainedPolicy


class PolicyPart(nn.Module):
    """A part that runs some of the policy's own code.

    `torch.export` keeps every weight of the module it exports, used or not. So the policy is held as a plain
    reference, not a submodule, and only the modules the part runs are registered: the program holds their
    weights, not the whole policy's. Each is named after its path in the policy, with `__` for each `.`, so
    `--quantize` matches the names it knows.
    """

    def __init__(self, policy: PreTrainedPolicy, modules: tuple[str, ...] = ()):
        super().__init__()
        object.__setattr__(self, "policy", policy)
        self.weights = nn.ModuleDict(
            {name.replace(".", "__"): policy.get_submodule(name) for name in modules}
        )
