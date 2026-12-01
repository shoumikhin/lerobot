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
from lerobot.export.backends.executorch_xnnpack import ExecuTorchXNNPACKConfig
from tests.export.backends import needs_executorch


class VisionAttention(nn.Module):
    def __init__(self, mask, mode):
        super().__init__()
        self.mask = mask
        self.mode = mode

    def forward(self, q, k, v, input_mask=None):
        if self.mode == "gqa":
            k, v = k[:, :, :1], v[:, :, :1]
        if self.mode != "bhsd":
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
    "mode",
    ["visible", "zero_bias", "unmasked", "masked", "dynamic", "causal", "dropout", "gqa", "bhsd"],
)
def test_decompose_only_static_unmasked_attention(mode):
    from executorch.exir.passes.constant_prop_pass import constant_prop_pass

    # With one head, dropout attention has the layout the rewrite takes, so only the dropout check refuses it.
    heads = 1 if mode == "dropout" else 3
    inputs = tuple(torch.randn(2, 9, heads, 8, dtype=torch.bfloat16) for _ in range(3))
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


class Attention(nn.Module):
    def forward(self, q, k, v):
        return nn.functional.scaled_dot_product_attention(q, k, v)


@needs_executorch
def test_three_dimensional_attention_keeps_sdpa():
    from executorch.exir.passes.constant_prop_pass import constant_prop_pass

    # A single query has the layout the rewrite returns, but no head axis to flatten.
    inputs = tuple(torch.randn(2, 1, 8, dtype=torch.bfloat16) for _ in range(3))
    program = constant_prop_pass(torch.export.export(Attention(), inputs).run_decompositions({}))
    program = decompose_unmasked_attention(program)
    sdpa = torch.ops.aten.scaled_dot_product_attention.default
    assert program.graph.find_nodes(op="call_function", target=sdpa)


class Branches(nn.Module):
    def forward(self, q, k, v):
        sdpa = nn.functional.scaled_dot_product_attention
        q, k, v = (x.transpose(1, 2) for x in (q, k, v))
        branch = torch.cond(
            q.sum() > 0,
            lambda q, k, v: sdpa(q, k, v),
            lambda q, k, v: sdpa(q, k, v, is_causal=True),
            (q, k, v),
        )
        return sdpa(q, k, v) + branch


@needs_executorch
def test_attention_beside_a_branch_keeps_sdpa():
    from executorch.exir.passes.constant_prop_pass import constant_prop_pass

    # A negative query takes the causal branch, which the rewrite must not reach.
    inputs = tuple(-torch.rand(2, 9, 3, 8, dtype=torch.bfloat16) for _ in range(3))
    program = constant_prop_pass(torch.export.export(Branches(), inputs).run_decompositions({}))
    program = decompose_unmasked_attention(program)
    assert not program.graph.find_nodes(op="call_function", target=torch.ops.aten.bmm.default)
    torch.testing.assert_close(program.module()(*inputs), Branches()(*inputs), rtol=0.016, atol=0.016)


class BufferMaskedAttention(VisionAttention):
    def __init__(self):
        super().__init__(None, "visible")
        self.register_buffer("valid", torch.ones(9, dtype=torch.bool), persistent=False)

    def forward(self, q, k, v):
        # Like SmolVLA's vision mask, this one is a constant only once `lower` folds it.
        return super().forward(q, k, v, self.valid[:, None] & self.valid[None, :])


@needs_executorch
def test_the_xnnpack_backend_runs_the_decomposed_attention(tmp_path):
    from executorch.exir._serialize._program import deserialize_pte_binary

    inputs = tuple(torch.randn(2, 9, 3, 8, dtype=torch.bfloat16) for _ in range(3))
    path = tmp_path / "attention.pte"
    ExecuTorchXNNPACKConfig().compile(torch.export.export(BufferMaskedAttention(), inputs), path)
    plan = deserialize_pte_binary(path.read_bytes()).program.execution_plan[0]
    # Only the dtype conversions stay outside XNNPACK.
    assert not [op.name for op in plan.operators if op.name.startswith("aten::")]
