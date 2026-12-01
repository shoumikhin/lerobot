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

"""Decompose SDPA into matrix products and a softmax, without PyTorch's guard for rows that hide every key."""

import inspect

import torch
from torch import Tensor
from torch.export import ExportedProgram

_SDPA = torch.ops.aten.scaled_dot_product_attention.default


def _attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    attn_mask: Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    *,
    scale: float | None = None,
    enable_gqa: bool = False,
) -> Tensor:
    scale = query.shape[-1] ** -0.5 if scale is None else scale
    dtype = torch.promote_types(query.dtype, torch.float32)
    # Scaled before the reshape: after it, OpenVINO 2026.5 fails to compile some of these programs.
    scaled = query.to(dtype) * scale
    # `type_as` also reads the query. While that depends on an input, `lower` cannot fold the bfloat16 keys
    # and values of a fixed text into float32, twice the size.
    key, value = (x if x.dtype == dtype else x.type_as(scaled) for x in (key, value))
    q, k, v = (x.flatten(0, 1) for x in (scaled, key, value))
    scores = torch.bmm(q, k.transpose(1, 2))
    if attn_mask is not None:
        scores = (scores.unflatten(0, query.shape[:2]) + attn_mask).flatten(0, 1)
    return torch.bmm(scores.softmax(-1), v).unflatten(0, query.shape[:2]).to(query.dtype)


def _transposed_attention(**arguments) -> Tensor:
    # SDPA's own layout for inputs transposed from (batch, seq, heads, dim), which callers view that way.
    return _attention(**arguments).transpose(1, 2).contiguous().transpose(1, 2)


def decompose_attention(program: ExportedProgram) -> ExportedProgram:
    """Decompose each SDPA call that has no mask, or a constant one that shows every query a key.

    Calls with `is_causal`, grouped heads or dropout stay SDPA.
    """
    from executorch.exir.passes.constant_prop_pass import get_constant_placeholder_dict

    constants = get_constant_placeholder_dict(program)
    calls = program.graph.find_nodes(op="call_function", target=_SDPA)
    biases = {}
    for call in calls:
        bound = inspect.signature(_attention).bind(*call.args, **call.kwargs)
        bound.apply_defaults()
        arguments = bound.arguments
        q, k, v = (arguments[name].meta["val"] for name in ("query", "key", "value"))
        if arguments["is_causal"] or arguments["dropout_p"]:
            continue
        if not (q.ndim == k.ndim == v.ndim == 4 and q.shape[:2] == k.shape[:2] == v.shape[:2]):
            continue
        # Callers may view the result in its memory order, and nn.MultiheadAttention has a third one.
        result = call.meta["val"]
        if not (result.is_contiguous() or result.transpose(1, 2).is_contiguous()):
            continue
        if (mask := arguments["attn_mask"]) is not None:
            if mask not in constants:
                continue
            value = constants[mask]
            is_bool = value.dtype == torch.bool
            if not (value if is_bool else value != -torch.inf).any(-1).all():
                continue
            if (value if is_bool else value == 0).all():
                arguments["attn_mask"] = None
            elif is_bool:
                # `lower` keeps this `where` in the program, so all calls with the mask share one.
                if mask not in biases:
                    with program.graph.inserting_before(call):
                        biases[mask] = program.graph.call_function(torch.where, (mask, 0.0, -torch.inf))
                arguments["attn_mask"] = biases[mask]
        call.args, call.kwargs = (), dict(arguments)
        call.target = _attention if result.is_contiguous() else _transposed_attention
    if all(call.target is _SDPA for call in calls):
        return program
    # Tracing the program again puts the operators of `_attention` in place of its calls.
    return program.run_decompositions({})
