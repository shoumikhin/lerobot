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

from lerobot.export.backends._attention import decompose_attention
from lerobot.export.backends.executorch_xnnpack import ExecuTorchXNNPACKConfig
from tests.export.backends import needs_executorch, needs_executorch_openvino

pytestmark = needs_executorch


class VisionAttention(nn.Module):
    def __init__(self, mask, mode):
        super().__init__()
        self.register_buffer("mask", mask)
        self.mode = mode

    def forward(self, q, k, v, input_mask=None):
        if self.mode in ("gqa", "one_key_head"):
            k = k[:, :, :1]
        if self.mode in ("gqa", "one_value_head"):
            v = v[:, :, :1]
        if self.mode == "fewer_keys":
            k, v = k[:, :5], v[:, :5]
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
        if self.mode != "bhsd":
            result = result.transpose(1, 2)
        return result.reshape(2, 9, -1)


@pytest.mark.parametrize(
    "mode",
    [
        "zero_bias",
        "unmasked",
        "bias_masked",
        "row_hidden",
        "bias_row_hidden",
        "fewer_keys",
        "causal",
        "dropout",
        "gqa",
        "one_key_head",
        "one_value_head",
        "float64",
        "bhsd",
    ],
)
def test_decompose_only_attention_that_shows_every_query_a_key(mode):
    from executorch.exir.passes.constant_prop_pass import constant_prop_pass

    dtype = torch.float64 if mode == "float64" else torch.bfloat16
    inputs = tuple(torch.randn(2, 9, 3, 8, dtype=dtype) for _ in range(3))
    mask = None
    if mode in ("zero_bias", "bias_masked", "bias_row_hidden"):
        mask = torch.zeros(1, 1, 9, 9)
        if mode == "bias_row_hidden":
            mask[..., 2, :] = -torch.inf
        if mode == "bias_masked":
            # A transformers-style padding mask, which hides a key with a finite value.
            mask[..., -1] = torch.finfo(torch.float32).min
    if mode == "row_hidden":
        mask = torch.ones(1, 1, 9, 9, dtype=torch.bool)
        mask[..., 2, :] = False
    model = VisionAttention(mask, mode)
    program = constant_prop_pass(torch.export.export(model, inputs).run_decompositions({}))
    program = decompose_attention(program)
    rewritten = mode in ("zero_bias", "unmasked", "bias_masked", "fewer_keys", "float64", "bhsd")
    assert bool(program.graph.find_nodes(op="call_function", target=torch.ops.aten.bmm.default)) == rewritten
    assert (
        bool(
            program.graph.find_nodes(
                op="call_function", target=torch.ops.aten.scaled_dot_product_attention.default
            )
        )
        != rewritten
    )
    # A mask that hides nothing is not added.
    added = program.graph.find_nodes(op="call_function", target=torch.ops.aten.add.Tensor)
    assert bool(added) == (mode == "bias_masked")
    torch.manual_seed(31)
    expected = model(*inputs)
    torch.manual_seed(31)
    # float32 would be too coarse for float64 attention.
    tolerance = 1e-9 if mode == "float64" else 0.016
    torch.testing.assert_close(program.module()(*inputs), expected, rtol=tolerance, atol=tolerance)


class Attention(nn.Module):
    def forward(self, q, k, v):
        return nn.functional.scaled_dot_product_attention(q, k, v)


# A single query has the layout the rewrite returns, but no head axis to flatten, like a key that all heads share.
@pytest.mark.parametrize("shapes", [[(2, 1, 8)] * 3, [(1, 1, 3, 8), (1, 1, 8), (1, 1, 8)]])
def test_attention_without_a_head_axis_keeps_sdpa(shapes):
    from executorch.exir.passes.constant_prop_pass import constant_prop_pass

    inputs = tuple(torch.randn(shape, dtype=torch.bfloat16) for shape in shapes)
    program = constant_prop_pass(torch.export.export(Attention(), inputs).run_decompositions({}))
    assert decompose_attention(program) is program


def test_multihead_attention_over_two_images_keeps_sdpa():
    from executorch.exir.passes.constant_prop_pass import constant_prop_pass

    # PyTorch views its result in the memory order (tokens, images, heads, channels), which the rewrite lacks.
    model = nn.MultiheadAttention(24, 3, batch_first=True).eval()
    program = torch.export.export(model, (torch.randn(2, 9, 24),) * 3, {"need_weights": False})
    program = constant_prop_pass(program.run_decompositions({}))
    assert decompose_attention(program) is program


class TwoAttentions(nn.Module):
    def __init__(self):
        super().__init__()
        self.unmasked, self.masked = VisionAttention(None, "unmasked"), VisionAttention(None, "masked")

    def forward(self, q, k, v, input_mask):
        return self.unmasked(q, k, v) + self.masked(q, k, v, input_mask)


def test_only_attention_with_an_input_mask_keeps_sdpa():
    from executorch.exir.passes.constant_prop_pass import constant_prop_pass

    inputs = [torch.randn(2, 9, 3, 8, dtype=torch.bfloat16) for _ in range(3)]
    inputs = (*inputs, torch.ones(9, 9, dtype=torch.bool))
    model = TwoAttentions()
    program = constant_prop_pass(torch.export.export(model, inputs).run_decompositions({}))
    program = decompose_attention(program)
    sdpa = torch.ops.aten.scaled_dot_product_attention.default
    assert len(program.graph.find_nodes(op="call_function", target=sdpa)) == 1
    torch.testing.assert_close(program.module()(*inputs), model(*inputs), rtol=0.016, atol=0.016)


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


def test_only_attention_in_a_branch_keeps_sdpa():
    from executorch.exir.passes.constant_prop_pass import constant_prop_pass

    # A negative query takes the causal branch.
    inputs = tuple(-torch.rand(2, 9, 3, 8, dtype=torch.bfloat16) for _ in range(3))
    program = constant_prop_pass(torch.export.export(Branches(), inputs).run_decompositions({}))
    program = decompose_attention(program)
    sdpa = torch.ops.aten.scaled_dot_product_attention.default
    assert not program.graph.find_nodes(op="call_function", target=sdpa)
    for branch in program.graph_module.children():
        assert branch.graph.find_nodes(op="call_function", target=sdpa)
    torch.testing.assert_close(program.module()(*inputs), Branches()(*inputs), rtol=0.016, atol=0.016)


class BufferMaskedAttention(VisionAttention):
    def __init__(self):
        super().__init__(None, "visible")
        self.register_buffer("valid", torch.ones(9, dtype=torch.bool), persistent=False)

    def forward(self, q, k, v):
        # Like SmolVLA's vision mask, this one is a constant only once `lower` folds it.
        return super().forward(q, k, v, self.valid[:, None] & self.valid[None, :])


def test_the_xnnpack_backend_runs_the_decomposed_attention(tmp_path):
    from executorch.exir._serialize._program import deserialize_pte_binary

    inputs = tuple(torch.randn(2, 9, 3, 8, dtype=torch.bfloat16) for _ in range(3))
    path = tmp_path / "attention.pte"
    ExecuTorchXNNPACKConfig().compile(torch.export.export(BufferMaskedAttention(), inputs), path)
    plan = deserialize_pte_binary(path.read_bytes()).program.execution_plan[0]
    # Only the dtype conversions stay outside XNNPACK.
    assert not [op.name for op in plan.operators if op.name.startswith("aten::")]
    # The folded mask, which the rewrite no longer reads, is not in the program.
    assert not [value for value in plan.values if list(getattr(value.val, "sizes", [])) == [9, 9]]


class SharedMaskAttention(VisionAttention):
    def forward(self, q, k, v):
        return super().forward(q, k, v) + super().forward(k, q, v)


def test_the_xnnpack_backend_converts_a_shared_bool_mask_once(tmp_path):
    from executorch.exir._serialize._program import deserialize_pte_binary
    from executorch.runtime import Runtime

    model = SharedMaskAttention(torch.ones(1, 1, 9, 9, dtype=torch.bool).tril(), "masked")
    inputs = tuple(torch.randn(2, 9, 3, 8) for _ in range(3))
    path = tmp_path / "attention.pte"
    ExecuTorchXNNPACKConfig().compile(torch.export.export(model, inputs), path)
    plan = deserialize_pte_binary(path.read_bytes()).program.execution_plan[0]
    calls = [i.instr_args for chain in plan.chains for i in chain.instructions]
    kernels = [plan.operators[call.op_index].name for call in calls if hasattr(call, "op_index")]
    # Folded, the mask would be in the program as float32, 4 times as large.
    assert kernels.count("aten::where") == 1
    (actual,) = Runtime.get().load_program(path).load_method("forward").execute(list(inputs))
    torch.testing.assert_close(torch.as_tensor(actual), model(*inputs))


class FixedTextAttention(nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.register_buffer("text", torch.randn(1, 4, 256, 16, dtype=dtype))

    def forward(self, q):
        sdpa = nn.functional.scaled_dot_product_attention
        return sdpa(q, self.text, self.text) + sdpa(self.text, self.text, self.text)


@pytest.mark.parametrize(("dtype", "most"), [(torch.bfloat16, 3), (torch.float32, 4)])
def test_the_xnnpack_backend_stores_a_fixed_text_in_its_dtype(tmp_path, dtype, most):
    model, path = FixedTextAttention(dtype), tmp_path / "attention.pte"
    ExecuTorchXNNPACKConfig().compile(torch.export.export(model, (torch.randn_like(model.text),)), path)
    # The program has the text and the folded result of the call that reads nothing else. XNNPACK stores a
    # float32 text twice, for the keys and the values, so bfloat16 folded into float32 takes 5 times its size.
    assert 2 * model.text.nbytes < path.stat().st_size < most * model.text.nbytes


@needs_executorch_openvino
def test_openvino_compiles_attention_with_a_mask_over_two_images(tmp_path):
    from lerobot.export.backends.executorch_openvino import ExecuTorchOpenVINOConfig

    model = VisionAttention(torch.ones(1, 1, 9, 9, dtype=torch.bool).tril(), "masked")
    inputs = tuple(torch.randn(2, 9, 3, 8) for _ in range(3))
    ExecuTorchOpenVINOConfig().compile(torch.export.export(model, inputs), tmp_path / "attention.pte")
