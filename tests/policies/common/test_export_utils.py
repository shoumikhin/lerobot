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

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from lerobot.policies.common.export_utils import load_modules, parameters_on_meta, pillow_resize


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(5, 4)
        self.register_buffer("scales", torch.arange(3.0), persistent=False)
        self.blocks = nn.ModuleList(nn.Linear(4, 4).to(torch.bfloat16) for _ in range(2))
        self.head = nn.Linear(4, 5, bias=False)
        self.head.weight = self.embed.weight


def test_load_modules_loads_only_the_listed_modules():
    checkpoint = {name: weight.float() for name, weight in Policy().state_dict().items()}
    # A saved policy holds a weight that two modules share only once.
    embeddings = checkpoint.pop("embed.weight")
    with parameters_on_meta():
        policy = Policy()

    load_modules(policy, checkpoint, ["embed", "blocks.1"], "cpu")

    expected = {
        "embed.weight": embeddings,
        "blocks.1.weight": checkpoint["blocks.1.weight"].bfloat16(),
        "blocks.1.bias": checkpoint["blocks.1.bias"].bfloat16(),
    }
    torch.testing.assert_close(dict(policy.named_parameters()), expected, rtol=0, atol=0)
    assert policy.blocks[0] is None and policy.head is None
    assert torch.equal(policy.scales, torch.arange(3.0))


def test_load_modules_refuses_a_checkpoint_that_lacks_a_listed_weight():
    checkpoint = Policy().state_dict()
    del checkpoint["blocks.1.bias"]
    with parameters_on_meta():
        policy = Policy()

    with pytest.raises(RuntimeError, match="lacks blocks.1.bias"):
        load_modules(policy, checkpoint, ["blocks.1"], "cpu")


@pytest.mark.parametrize(("size", "resized"), [((480, 640), (336, 448)), ((96, 96), (224, 224))])
def test_pillow_resize_gives_the_levels_of_pillows_bicubic_resize(size, resized):
    # Noise, since on a smooth image a sum that rounds otherwise hardly ever moves a level.
    image = torch.randint(256, (*size, 3), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))
    height, width = resized

    levels = pillow_resize(image.permute(2, 0, 1).float(), height, width).permute(1, 2, 0)

    expected = Image.fromarray(image.numpy()).resize((width, height), Image.Resampling.BICUBIC)
    np.testing.assert_array_equal(levels, np.asarray(expected))
