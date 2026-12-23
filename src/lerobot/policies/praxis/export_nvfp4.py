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

"""The NVFP4 experts of Praxis-1 as TensorRT plugins, for its export.

With `--quantize=nvfp4` the routed experts multiply NVFP4 rows by NVFP4 weights (`praxis_core.layers._nvfp4_experts`).
TensorRT has no grouped GEMM layer for that (its mixture-of-experts layer takes no NVFP4 activations and runs on no
sm_12x GPU), so Triton kernels become plugins:

- `nvfp4_token_rows` and `nvfp4_rows`: the NVFP4 codes, block scales and global scale of each row (the first rounds
  a token once and writes it to all its rows);
- `nvfp4_gate_up` and `nvfp4_down`: each row times its own expert's weights on block-scaled FP4 tensor cores
  (`tl.dot_scaled`: `tcgen05` on sm_100 and sm_110, `mma.sync` on sm_120 and sm_121), float32 sums, bfloat16
  results multiplied by the global scales. The first also applies SwiGLU, so TensorRT never writes or reads back the
  gate and up products.

The rows have the bits of their PyTorch side (`_nvfp4_rows`); the grouped GEMMs differ from `_nvfp4_gate_up` and
`_nvfp4_down`, as the export runs them (with `set_custom_kernels(False)`, so with `F.silu`), only in the order of the
float32 sums. Run eagerly, the operators launch the same kernels.

Importing this module registers the operators if the GPU has float8 units and the installed Torch-TensorRT makes TensorRT
plugins of Triton kernels and builds the grouped GEMMs for the GPU. `KERNELS` then holds the kernels that call them, by
their fields of `praxis_core.layers.ExportKernels`, and is empty otherwise. A part that traces them names this module
in its `operator_modules`.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor

from .export_triton import MAX_EXPERTS, _compiled_kernel_plugin, _row_tile, _triton_op
from .praxis_core import layers as praxis_layers

logger = logging.getLogger(__name__)

# One program of the row kernels rounds one row: the powers of two that hold the columns of a token and of a hidden row.
TOKEN_WIDTH = 4096
HIDDEN_WIDTH = 2048
# (BLOCK_M, BLOCK_N, BLOCK_K) of the grouped GEMMs, their pipeline depths, deepest first, and whether the row tiles of
# an expert vary fastest (`_row_tile`): within 5% of the fastest on DGX Spark. Without Torch-TensorRT's CompiledKernel
# plugin a kernel gets at most 48 KiB of shared memory, so each takes the first depth that fits. A gate|up program
# computes BLOCK_N / 2 gate and as many up columns.
CONFIG = ((128, 64, 256), (2, 1), False)
# The fastest measured on Jetson Thor, which needs that plugin.
THOR_CONFIG = ((128, 128, 256), (3,), True)
# bfloat16(1e-12), the smallest largest magnitude `_nvfp4_global` allows.
_TINY = torch.tensor(1e-12, dtype=torch.bfloat16).item()


# The grouped GEMM operators take the bank as (experts, parts, columns, K / 8) words, gate and up being the parts of the
# first, and the row operators the rows as (rows, blocks, 16) and return the codes as (rows, blocks, 2) words:
# Torch-TensorRT derives a plugin's output sizes from its inputs' with sums and products only.
def _grouped_mm_meta(
    codes: Tensor,
    scales: Tensor,
    bank: Tensor,
    bank_scales: Tensor,
    bank_global: Tensor,
    offsets: Tensor,
    row_global: Tensor,
) -> Tensor:
    return codes.new_empty(codes.shape[0], bank.shape[2], dtype=torch.bfloat16)


def _new_rows(blocks: Tensor, rows: int) -> tuple[Tensor, Tensor, Tensor]:
    return (
        blocks.new_empty(rows, blocks.shape[1], 2, dtype=torch.int32),
        blocks.new_empty(rows, blocks.shape[1], dtype=torch.float8_e4m3fn),
        blocks.new_empty(rows, dtype=torch.float32),
    )


def _rows_meta(blocks: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    return _new_rows(blocks, blocks.shape[0])


def _token_rows_meta(blocks: Tensor, rows_of_token: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    return _new_rows(blocks, rows_of_token.shape[0] * rows_of_token.shape[1])


def _register() -> dict[str, Callable]:
    triton_op = _triton_op()
    # Below sm_89, Triton refuses the kernels' float8 type.
    if triton_op is None or not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
        return {}
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    row_tile = _row_tile()

    @triton.jit
    def e2m1_pairs(even, odd, NATIVE: tl.constexpr):
        # The codes of two values in one byte, the even column in the low nibble.
        if NATIVE:
            # sm_100 and later convert in one instruction, to `e2m1`'s code for every float32 but NaN (checked
            # exhaustively on Jetson Thor and DGX Spark), which `e2m1` turns into a signed zero first.
            even_zero = (even.to(tl.uint32, bitcast=True) & 0x80000000).to(tl.float32, bitcast=True)
            odd_zero = (odd.to(tl.uint32, bitcast=True) & 0x80000000).to(tl.float32, bitcast=True)
            even = tl.where(even != even, even_zero, even)
            odd = tl.where(odd != odd, odd_zero, odd)
            return tl.inline_asm_elementwise(
                "{ .reg .b8 byte; cvt.rn.satfinite.e2m1x2.f32 byte, $2, $1; cvt.u32.u8 $0, byte; }",
                constraints="=r,f,f",
                args=(even, odd),
                dtype=tl.uint32,
                is_pure=True,
                pack=1,
            ).to(tl.uint8)
        else:
            return e2m1(even) | (e2m1(odd) << 4)

    @triton.jit
    def e2m1(v):
        # Nearest FP4 e2m1 value, ties to the even code, as `_e2m1_codes`.
        m = tl.abs(v)
        code = (
            (m > 0.25).to(tl.uint8)
            + (m >= 0.75).to(tl.uint8)
            + (m > 1.25).to(tl.uint8)
            + (m >= 1.75).to(tl.uint8)
            + (m > 2.5).to(tl.uint8)
            + (m >= 3.5).to(tl.uint8)
            + (m > 5.0).to(tl.uint8)
        )
        return code | ((v.to(tl.uint32, bitcast=True) >> 28).to(tl.uint8) & 8)

    @triton.jit
    def round_row(x, width, WIDTH: tl.constexpr, TINY: tl.constexpr, NATIVE: tl.constexpr):
        # The codes, block scales and global scale of the program's row.
        columns = tl.arange(0, WIDTH)
        values = tl.load(x + tl.program_id(0).to(tl.int64) * width + columns, mask=columns < width, other=0.0)
        blocks = values.to(tl.float32).reshape(WIDTH // 16, 16)
        largest = tl.max(tl.abs(blocks), axis=1)
        # `_nvfp4_global`: the largest magnitude is a bfloat16 already.
        g = tl.maximum(tl.max(largest, axis=0), TINY) * (1.0 / 2688.0)
        # Correctly rounded divisions, as PyTorch's, so that every block scale and code is `_nvfp4_quantize`'s.
        scale = tl.math.div_rn(largest * (1.0 / 6.0), g)
        scale = tl.minimum(tl.maximum(scale, 0.015625), 448.0).to(tl.float8e4nv)
        reciprocal = tl.math.div_rn(tl.math.div_rn(1.0, g), scale.to(tl.float32))
        norm = tl.minimum(tl.maximum(blocks * reciprocal[:, None], -6.0), 6.0)
        even, odd = tl.split(norm.reshape(WIDTH // 2, 2))
        return e2m1_pairs(even, odd, NATIVE), scale, g

    @triton.jit
    def store_row(row, pairs, scale, g, width, codes, scales, row_global, WIDTH: tl.constexpr):
        # The int32 words of the codes, written two codes per byte (`Nvfp4Bank`).
        codes = codes.to(tl.pointer_type(tl.uint8))
        c = tl.arange(0, WIDTH // 2)
        tl.store(codes + row * (width // 2) + c, pairs, mask=c < width // 2)
        b = tl.arange(0, WIDTH // 16)
        tl.store(scales + row * (width // 16) + b, scale, mask=b < width // 16)
        tl.store(row_global + row, g)

    @triton.jit
    def token_rows_kernel(
        x,
        rows_of_token,
        top_k,
        width,
        codes,
        scales,
        row_global,
        WIDTH: tl.constexpr,
        TINY: tl.constexpr,
        NATIVE: tl.constexpr,
    ):
        pairs, scale, g = round_row(x, width, WIDTH, TINY, NATIVE)
        first = tl.program_id(0) * top_k
        for i in range(first, first + top_k):
            row = tl.load(rows_of_token + i)
            store_row(row, pairs, scale, g, width, codes, scales, row_global, WIDTH)

    @triton.jit
    def rows_kernel(
        x,
        width,
        codes,
        scales,
        row_global,
        WIDTH: tl.constexpr,
        TINY: tl.constexpr,
        NATIVE: tl.constexpr,
    ):
        pairs, scale, g = round_row(x, width, WIDTH, TINY, NATIVE)
        row = tl.program_id(0).to(tl.int64)
        store_row(row, pairs, scale, g, width, codes, scales, row_global, WIDTH)

    @triton.jit
    def expert_dot(
        codes,
        scales,
        bank,
        bank_scales,
        expert,
        r,
        row_mask,
        cols,
        col_mask,
        N,
        K,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        # The float32 sums of rows `r` times columns `cols` of the expert's (N, K) weights.
        pairs = tl.arange(0, BLOCK_K // 2)
        blocks = tl.arange(0, BLOCK_K // 16)
        # The int32 words of the codes, read two codes per byte (`Nvfp4Bank`).
        codes = codes.to(tl.pointer_type(tl.uint8))
        bank = bank.to(tl.pointer_type(tl.uint8))
        a = codes + r.to(tl.int64)[:, None] * (K // 2) + pairs[None, :]
        a_scale = scales + r.to(tl.int64)[:, None] * (K // 16) + blocks[None, :]
        b = bank + expert.to(tl.int64) * N * (K // 2) + cols.to(tl.int64)[None, :] * (K // 2) + pairs[:, None]
        b_scale = bank_scales + expert.to(tl.int64) * N * (K // 16) + cols.to(tl.int64)[:, None] * (K // 16)
        b_scale += blocks[None, :]
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for _ in range(0, K // BLOCK_K):
            acc = tl.dot_scaled(
                tl.load(a, mask=row_mask[:, None], other=0),
                tl.load(a_scale, mask=row_mask[:, None], other=0.0),
                "e2m1",
                tl.load(b, mask=col_mask[None, :], other=0),
                tl.load(b_scale, mask=col_mask[:, None], other=0.0),
                "e2m1",
                acc,
            )
            a += BLOCK_K // 2
            a_scale += BLOCK_K // 16
            b += BLOCK_K // 2
            b_scale += BLOCK_K // 16
        return acc

    @triton.jit
    def rescale(acc, row_global, bank_global, expert, r, row_mask):
        # `_nvfp4_rescale`: the bfloat16 result times the bfloat16 product of the row's and the expert's scales.
        multiplier = tl.load(row_global + r, mask=row_mask, other=0.0) * tl.load(bank_global + expert)
        return (acc.to(tl.bfloat16).to(tl.float32) * multiplier.to(tl.bfloat16).to(tl.float32)[:, None]).to(
            tl.bfloat16
        )

    @triton.jit
    def gate_up_kernel(
        codes,
        scales,
        bank,
        bank_scales,
        bank_global,
        offsets,
        row_global,
        M,
        N,
        K,
        EXPERTS,
        out,
        MAX_EXPERTS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        ROWS_FASTEST: tl.constexpr,
    ):
        # K is a multiple of BLOCK_K and N of BLOCK_N / 2 (`grouped_mm` checks). Written so, the compiler knows it.
        COLUMNS: tl.constexpr = BLOCK_N // 2
        N = (N // COLUMNS) * COLUMNS
        K = (K // BLOCK_K) * BLOCK_K
        expert, r, row_mask, tile_n = row_tile(
            tl.program_id(0), N // COLUMNS, offsets, M, EXPERTS, MAX_EXPERTS, BLOCK_M, ROWS_FASTEST
        )
        columns = tile_n * COLUMNS + tl.arange(0, COLUMNS)
        out = out + r.to(tl.int64)[:, None] * N + columns[None, :]
        if expert < 0:
            tl.store(out, tl.zeros((BLOCK_M, COLUMNS), dtype=tl.bfloat16), mask=row_mask[:, None])
            return
        # Accumulator column 2j is gate column j and 2j + 1 the same up column, so one tile holds both.
        c = tl.arange(0, BLOCK_N)
        cols = tile_n * COLUMNS + c // 2 + (c % 2) * N
        acc = expert_dot(
            codes,
            scales,
            bank,
            bank_scales,
            expert,
            r,
            row_mask,
            cols,
            cols < 2 * N,
            2 * N,
            K,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
        )
        gate, up = tl.split(
            rescale(acc, row_global, bank_global, expert, r, row_mask)
            .to(tl.float32)
            .reshape(BLOCK_M, COLUMNS, 2)
        )
        # `F.silu` of the bfloat16 gate, rounded to bfloat16, times up: the same float32 operations as PyTorch's.
        silu = tl.math.div_rn(gate, 1.0 + libdevice.exp(-gate)).to(tl.bfloat16).to(tl.float32)
        tl.store(out, (silu * up).to(tl.bfloat16), mask=row_mask[:, None])

    @triton.jit
    def down_kernel(
        codes,
        scales,
        bank,
        bank_scales,
        bank_global,
        offsets,
        row_global,
        M,
        N,
        K,
        EXPERTS,
        out,
        MAX_EXPERTS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        ROWS_FASTEST: tl.constexpr,
    ):
        # K is a multiple of BLOCK_K and N of 16 (`grouped_mm` checks). Written so, the compiler knows it.
        N = (N // 16) * 16
        K = (K // BLOCK_K) * BLOCK_K
        expert, r, row_mask, tile_n = row_tile(
            tl.program_id(0), tl.cdiv(N, BLOCK_N), offsets, M, EXPERTS, MAX_EXPERTS, BLOCK_M, ROWS_FASTEST
        )
        cols = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
        col_mask = cols < N
        out = out + r.to(tl.int64)[:, None] * N + cols[None, :]
        mask = row_mask[:, None] & col_mask[None, :]
        if expert < 0:
            tl.store(out, tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.bfloat16), mask=mask)
            return
        acc = expert_dot(
            codes,
            scales,
            bank,
            bank_scales,
            expert,
            r,
            row_mask,
            cols,
            col_mask,
            N,
            K,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
        )
        tl.store(out, rescale(acc, row_global, bank_global, expert, r, row_mask), mask=mask)

    capability = torch.cuda.get_device_capability()
    on_thor = capability == (11, 0) and _compiled_kernel_plugin()
    (block_m, block_n, block_k), depths, rows_fastest = THOR_CONFIG if on_thor else CONFIG
    constexprs = {
        "MAX_EXPERTS": MAX_EXPERTS,
        "BLOCK_M": block_m,
        "BLOCK_N": block_n,
        "BLOCK_K": block_k,
        "ROWS_FASTEST": rows_fastest,
    }

    def register_grouped_mm(name: str, kernel: Any, parts: int) -> Exception | None:
        def programs(rows, experts, n):
            # Each expert and the rows past the last offset can end in a partial row tile.
            return ((rows + block_m - 1) // block_m + experts) * ((n * parts + block_n - 1) // block_n)

        # Run eagerly, the operators launch the same kernels, since the PyTorch sides dequantize every expert's
        # weights on each call. The export checks its programs against those sides.
        def eager(
            codes: Tensor,
            scales: Tensor,
            bank: Tensor,
            bank_scales: Tensor,
            bank_global: Tensor,
            offsets: Tensor,
            row_global: Tensor,
        ) -> Tensor:
            rows, (experts, _, n, words) = codes.shape[0], bank.shape
            out = codes.new_empty(rows, n, dtype=torch.bfloat16)
            kernel[(programs(rows, experts, n),)](
                codes,
                scales,
                bank,
                bank_scales,
                bank_global,
                offsets,
                row_global,
                rows,
                n,
                8 * words,
                experts,
                out,
                **constexprs,
                num_warps=4,
                num_stages=depths[0],
            )
            return out

        failure: Exception | None = None
        for num_stages in depths:
            try:
                triton_op(
                    f"lerobot_praxis::nvfp4_{name}",
                    kernel,
                    {
                        "codes": "*i32",
                        "scales": "*fp8e4nv",
                        "bank": "*i32",
                        "bank_scales": "*fp8e4nv",
                        "bank_global": "*fp32",
                        "offsets": "*i32",
                        "row_global": "*fp32",
                        "M": "i32",
                        "N": "i32",
                        "K": "i32",
                        "EXPERTS": "i32",
                        "out": "*bf16",
                    },
                    constexprs,
                    grid=lambda inputs, outputs: (
                        programs(inputs[0].shape_expr[0], inputs[2].shape_expr[0], inputs[2].shape_expr[2]),
                    ),
                    meta_fn=_grouped_mm_meta,
                    extra_args_fn=lambda inputs, outputs: [
                        inputs[0].shape_expr[0],
                        inputs[2].shape_expr[2],
                        inputs[2].shape_expr[3] * 8,
                        inputs[2].shape_expr[0],
                    ],
                    eager_fn=eager,
                    num_warps=4,
                    num_stages=num_stages,
                )
            except ValueError as error:
                # More shared memory than TensorRT launches a plugin kernel with. Torch-TensorRT checks it before it
                # registers anything, so a shallower pipeline can still register the operator.
                failure = error
            except RuntimeError as error:
                # Such as a launch feature the TensorRT plugin path cannot reproduce on this GPU.
                return error
            else:
                return None
        return failure

    for name, kernel, parts in (("gate_up", gate_up_kernel, 2), ("down", down_kernel, 1)):
        failure = register_grouped_mm(name, kernel, parts)
        if failure is not None:
            logger.warning("The NVFP4 %s grouped GEMM plugin does not build for this GPU: %s", name, failure)
            return {}

    row_constexprs = {"TINY": _TINY, "NATIVE": capability[0] >= 10}
    row_outputs = {"codes": "*i32", "scales": "*fp8e4nv", "row_global": "*fp32"}

    def token_rows_eager(blocks: Tensor, rows_of_token: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        out = _token_rows_meta(blocks, rows_of_token)
        token_rows_kernel[(blocks.shape[0],)](
            blocks,
            rows_of_token,
            rows_of_token.shape[1],
            blocks.shape[1] * 16,
            *out,
            TOKEN_WIDTH,
            **row_constexprs,
            num_warps=4,
            num_stages=1,
        )
        return out

    def rows_eager(blocks: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        out = _rows_meta(blocks)
        rows_kernel[(blocks.shape[0],)](
            blocks, blocks.shape[1] * 16, *out, HIDDEN_WIDTH, **row_constexprs, num_warps=4, num_stages=1
        )
        return out

    triton_op(
        "lerobot_praxis::nvfp4_token_rows",
        token_rows_kernel,
        {"x": "*bf16", "rows_of_token": "*i64", "top_k": "i32", "width": "i32", **row_outputs},
        {"WIDTH": TOKEN_WIDTH, **row_constexprs},
        grid=lambda inputs, outputs: (inputs[0].shape_expr[0],),
        meta_fn=_token_rows_meta,
        extra_args_fn=lambda inputs, outputs: [inputs[1].shape_expr[1], inputs[0].shape_expr[1] * 16],
        eager_fn=token_rows_eager,
        num_warps=4,
        num_stages=1,
    )
    triton_op(
        "lerobot_praxis::nvfp4_rows",
        rows_kernel,
        {"x": "*bf16", "width": "i32", **row_outputs},
        {"WIDTH": HIDDEN_WIDTH, **row_constexprs},
        grid=lambda inputs, outputs: (inputs[0].shape_expr[0],),
        meta_fn=_rows_meta,
        extra_args_fn=lambda inputs, outputs: [inputs[0].shape_expr[1] * 16],
        eager_fn=rows_eager,
        num_warps=4,
        num_stages=1,
    )

    def rows(x: Tensor, rows_of_token: Tensor | None) -> tuple[Tensor, Tensor, Tensor]:
        widest = HIDDEN_WIDTH if rows_of_token is None else TOKEN_WIDTH
        if x.shape[1] > widest:
            raise ValueError(
                f"The NVFP4 row plugins take rows of at most {widest} columns, not {x.shape[1]}."
            )
        blocks = x.view(x.shape[0], -1, praxis_layers.NVFP4_BLOCK)
        if rows_of_token is None:
            codes, scales, row_global = torch.ops.lerobot_praxis.nvfp4_rows(blocks)
        else:
            codes, scales, row_global = torch.ops.lerobot_praxis.nvfp4_token_rows(blocks, rows_of_token)
        return codes.view(codes.shape[0], -1), scales, row_global

    def grouped_mm(op: Callable, parts: int, n_multiple: int) -> Callable:
        def run(
            codes: Tensor,
            scales: Tensor,
            bank: praxis_layers.Nvfp4Bank,
            offsets: Tensor,
            row_global: Tensor,
        ) -> Tensor:
            experts, n, words = bank.codes.shape
            if n % n_multiple or (8 * words) % block_k or experts > MAX_EXPERTS:
                raise ValueError(
                    f"The NVFP4 grouped GEMM plugins take at most {MAX_EXPERTS} experts with N a multiple of "
                    f"{n_multiple} and K of {block_k}, not {experts} experts of {8 * words} x {n}."
                )
            weights = bank.codes.view(experts, parts, n // parts, words)
            return op(codes, scales, weights, bank.scales, bank.global_scale, offsets, row_global)

        return run

    ops = torch.ops.lerobot_praxis
    return {
        "nvfp4_rows": rows,
        "nvfp4_gate_up": grouped_mm(ops.nvfp4_gate_up, 2, block_n),
        "nvfp4_down": grouped_mm(ops.nvfp4_down, 1, 16),
    }


KERNELS = _register()
