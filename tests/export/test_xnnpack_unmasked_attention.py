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

import pytest
import torch
from torch import nn

from lerobot.export.backends._unmasked_attention import decompose_unmasked_attention
from tests.export.backends import needs_executorch


class VisionAttention(nn.Module):
    def __init__(self, mask, mode):
        super().__init__()
        self.mask = mask
        self.mode = mode

    def forward(self, q, k, v, input_mask=None):
        q, k, v = (x.transpose(1, 2) for x in (q, k, v))
        mask = self.mask if input_mask is None else input_mask
        result = nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            mask,
            dropout_p=0.2 if self.mode == "dropout" else 0.0,
            is_causal=self.mode == "causal",
            scale=None if self.mode == "unmasked" else 0.25,
            enable_gqa=self.mode == "gqa",
        )
        return result.transpose(1, 2).reshape(2, 9, -1)


@needs_executorch
@pytest.mark.parametrize(
    "mode", ["visible", "zero_bias", "unmasked", "masked", "dynamic", "causal", "dropout", "gqa", "fp32"]
)
def test_lower_only_static_unmasked_bf16_attention(mode):
    from executorch.exir.passes.constant_prop_pass import constant_prop_pass

    inputs = tuple(
        torch.randn(2, 9, 3, 8).to(torch.float32 if mode == "fp32" else torch.bfloat16) for _ in range(3)
    )
    visible = torch.ones(1, 1, 9, 9, dtype=torch.bool)
    mask = None
    if mode in ("visible", "masked"):
        mask = visible.clone()
        if mode == "masked":
            mask[..., -1] = False
    if mode == "zero_bias":
        mask = torch.zeros_like(visible, dtype=torch.float32)
    if mode == "dynamic":
        inputs = (*inputs, visible)
    model = VisionAttention(mask, mode)
    program = constant_prop_pass(torch.export.export(model, inputs).run_decompositions({}))
    program = decompose_unmasked_attention(program)
    rewritten = mode in ("visible", "zero_bias", "unmasked")
    assert bool(program.graph.find_nodes(op="call_function", target=torch.ops.aten.bmm.default)) == rewritten
    assert (
        bool(
            program.graph.find_nodes(
                op="call_function", target=torch.ops.aten.scaled_dot_product_attention.default
            )
        )
        != rewritten
    )
    torch.manual_seed(31)
    expected = model(*inputs)
    torch.manual_seed(31)
    torch.testing.assert_close(program.module()(*inputs), expected, rtol=0.016, atol=0.016)
