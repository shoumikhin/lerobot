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

"""The routing of Praxis-1's mixture-of-experts layers as one TensorRT plugin, for its export.

Each layer multiplies its bfloat16 rows by the router's bfloat16 weights in float32, takes the sigmoid, adds a bias
and picks each token's best experts (`praxis_core.layers.MoEFeedForward`). TensorRT writes a float32 copy of the rows
for that multiply and runs it without tensor cores. The product of two bfloat16 values is exact in float32, so tensor
cores that multiply in bfloat16 and add in float32 compute the same multiply from the rows as they are. The plugin is
one Triton kernel that does so and picks the experts of its tokens at the end. It gives the experts of
`torch.topk`, in the same order, except where scores tie or differ only by rounding.

Importing this module registers the operator `lerobot_praxis::route` if CUDA is available and the installed
Torch-TensorRT makes TensorRT plugins of Triton kernels and builds this one, which uses tensor memory on sm_100 and
sm_110. `KERNELS` then holds a `route` (`praxis_core.layers.ExportKernels`) that calls it, and is empty otherwise. A
part that traces it names this module in its `operator_modules`.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from .export_triton import ALIGNMENT, MAX_EXPERTS, _triton_op

logger = logging.getLogger(__name__)

# The tokens and the values of their rows that one program multiplies at a time, and its pipeline stages: the fastest
# measured on Jetson Thor that fit the 48 KiB of shared memory TensorRT gives a plugin kernel on every GPU.
BLOCK_M, BLOCK_K, NUM_STAGES = 64, 32, 3


# A plugin takes only tensors: `slots` has one element for each expert a token takes.
def _route_meta(x: Tensor, weight: Tensor, bias: Tensor, slots: Tensor) -> tuple[Tensor, Tensor]:
    shape = (x.shape[0], slots.shape[0])
    return x.new_empty(shape, dtype=torch.int64), x.new_empty(shape, dtype=torch.float32)


def _route_eager(x: Tensor, weight: Tensor, bias: Tensor, slots: Tensor) -> tuple[Tensor, Tensor]:
    scores = F.linear(x.float(), weight.float()).sigmoid()
    experts = (scores + bias).topk(slots.shape[0], dim=-1).indices
    return experts, scores.gather(-1, experts)


def _register() -> dict[str, Callable]:
    triton_op = _triton_op()
    if triton_op is None or not torch.cuda.is_available():
        return {}
    import triton
    import triton.language as tl

    @triton.jit
    def route_kernel(
        x,
        weight,
        bias,
        slots,
        tokens,
        num_experts,
        k,
        top_k,
        experts,
        picked,
        MAX_EXPERTS: tl.constexpr,  # noqa: N803
        BLOCK_M: tl.constexpr,  # noqa: N803
        BLOCK_K: tl.constexpr,  # noqa: N803
    ):
        # k is a multiple of 16 (`route` checks). Written so, the compiler knows it and widens the loads.
        k = (k // 16) * 16
        token = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
        expert, ks = tl.arange(0, MAX_EXPERTS), tl.arange(0, BLOCK_K)
        token_mask, expert_mask = token < tokens, expert < num_experts
        a = x + token[:, None] * k + ks[None, :]
        b = weight + expert[None, :] * k + ks[:, None]
        logits = tl.zeros((BLOCK_M, MAX_EXPERTS), dtype=tl.float32)
        for step in range(0, tl.cdiv(k, BLOCK_K)):
            k_mask = ks < k - step * BLOCK_K
            a_tile = tl.load(a, mask=token_mask[:, None] & k_mask[None, :], other=0.0)
            b_tile = tl.load(b, mask=k_mask[:, None] & expert_mask[None, :], other=0.0)
            logits = tl.dot(a_tile, b_tile, logits)
            a += BLOCK_K
            b += BLOCK_K
        scores = 1.0 / (1.0 + tl.exp(-logits))
        ranked = scores + tl.load(bias + expert, mask=expert_mask, other=float("-inf"))[None, :]
        for slot in range(0, top_k):
            _, best = tl.max(ranked, axis=1, return_indices=True)
            is_best = expert[None, :] == best[:, None]
            tl.store(experts + token * top_k + slot, best, mask=token_mask)
            tl.store(
                picked + token * top_k + slot, tl.sum(tl.where(is_best, scores, 0.0), axis=1), mask=token_mask
            )
            ranked = tl.where(is_best, float("-inf"), ranked)

    def route(x: Tensor, weight: Tensor, bias: Tensor, top_k: int) -> tuple[Tensor, Tensor]:
        num_experts, k = weight.shape
        fits = num_experts <= MAX_EXPERTS and k % ALIGNMENT == 0
        run = torch.ops.lerobot_praxis.route if fits else _route_eager
        return run(x, weight, bias, bias.new_zeros(top_k))

    try:
        triton_op(
            "lerobot_praxis::route",
            route_kernel,
            {
                "x": "*bf16",
                "weight": "*bf16",
                "bias": "*fp32",
                "slots": "*fp32",
                "tokens": "i32",
                "num_experts": "i32",
                "k": "i32",
                "top_k": "i32",
                "experts": "*i64",
                "picked": "*fp32",
            },
            {"MAX_EXPERTS": MAX_EXPERTS, "BLOCK_M": BLOCK_M, "BLOCK_K": BLOCK_K},
            grid=lambda inputs, outputs: ((inputs[0].shape_expr[0] + BLOCK_M - 1) // BLOCK_M,),
            meta_fn=_route_meta,
            extra_args_fn=lambda inputs, outputs: [
                inputs[0].shape_expr[0],
                inputs[1].shape_expr[0],
                inputs[1].shape_expr[1],
                inputs[3].shape_expr[0],
            ],
            eager_fn=_route_eager,
            num_warps=4,
            num_stages=NUM_STAGES,
        )
    except (ValueError, RuntimeError) as error:
        # Such as tensor memory, which Torch-TensorRT 2.15.0 refuses in a Triton kernel.
        logger.warning(
            "The routing plugin does not build for this GPU, so TensorRT runs the routing without tensor cores: %s",
            error,
        )
        return {}
    return {"route": route}


KERNELS = _register()
