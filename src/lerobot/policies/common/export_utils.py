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

from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from typing import TYPE_CHECKING

import numpy as np
import torch
from PIL import Image
from torch import Tensor, nn
from torch.nn.modules.module import register_module_parameter_registration_hook

if TYPE_CHECKING:
    from lerobot.policies import PreTrainedPolicy


def pillow_resize(image: Tensor, height: int, width: int) -> Tensor:
    """8-bit levels `[..., H, W]` as Pillow's bicubic `Image.resize` makes them `height` x `width`, bit for bit.

    Pillow resizes the width, then the height, in whole numbers: its weights times 2**22, each sum rounded to a level.
    """
    for size in (width, height):
        image = image.mT
        length = image.shape[-2]
        if length == size:
            continue
        # Pillow's own weights: its resize of the identity times 2**22, in its 32-bit integer mode.
        identity = Image.fromarray(np.eye(length, dtype=np.int32) << 22)
        weights = np.asarray(identity.resize((size, length), Image.Resampling.BICUBIC)).T / 2**22
        # Split after 10 bits, so that float32 holds every sum exactly in any order, and TF32 every factor.
        high = np.round(weights * 1024) / 1024
        coarse, fine = (
            torch.from_numpy(part.astype(np.float32)).to(image.device) @ image
            for part in (high, weights - high)
        )
        image = (coarse + (fine * 1024).floor() / 1024 + 0.5).floor().clamp(0, 255)
    return image


@contextmanager
def parameters_on_meta() -> Iterator[None]:
    """Give the modules built inside no memory for their weights. Their buffers, like rotary tables, stay real."""

    def to_meta(module: nn.Module, name: str, weight: nn.Parameter) -> nn.Parameter | None:
        # None keeps the weight as it is, so one that two modules share stays shared.
        return None if weight.is_meta else nn.Parameter(weight.to("meta"), requires_grad=weight.requires_grad)

    hook = register_module_parameter_registration_hook(to_meta)
    try:
        yield
    finally:
        hook.remove()


def load_modules(
    policy: nn.Module, checkpoint: Mapping[str, Tensor], modules: Iterable[str], device: str
) -> None:
    """Load only `modules` of a `policy` built under `parameters_on_meta`, and replace its other modules by None.

    So one part of a policy too large for the machine's memory can be exported, with only its own weights. The
    tensors of `checkpoint` may still point into the file: only those of `modules` are read.
    """
    prefixes = tuple(f"{name}." for name in modules)
    own = policy.state_dict(keep_vars=True)
    wanted = {name: tensor for name, tensor in own.items() if name.startswith(prefixes)}
    # By tensor, since a saved checkpoint holds a weight that two modules share under one of its names only.
    saved = {id(own[name]): tensor for name, tensor in checkpoint.items() if name in own}
    lacking = [name for name, tensor in wanted.items() if id(tensor) not in saved]
    if lacking:
        raise RuntimeError(f"The checkpoint lacks {', '.join(lacking)}.")
    # Copied before the move: a copy from the file straight to a Jetson's GPU keeps the pages it read in memory.
    # The largest first, while there is still room for both of its copies.
    loaded: dict[int, Tensor] = {}
    for tensor in sorted(wanted.values(), key=lambda tensor: tensor.nbytes, reverse=True):
        if id(tensor) not in loaded:
            loaded[id(tensor)] = saved[id(tensor)].to(tensor.dtype, copy=True).to(device)
    weights = {name: loaded[id(tensor)] for name, tensor in wanted.items()}
    policy.load_state_dict(weights, strict=False, assign=True)
    _drop_unloaded(policy)
    policy.to(device).eval()


def _drop_unloaded(module: nn.Module) -> None:
    for name, weight in list(module.named_parameters(recurse=False)):
        if weight.is_meta:
            setattr(module, name, None)
    for name, child in list(module.named_children()):
        weights = list(child.parameters())
        if weights and all(weight.is_meta for weight in weights):
            setattr(module, name, None)
        else:
            _drop_unloaded(child)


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


def hold_linear_weights_in_bfloat16(module: nn.Module) -> None:
    """Store the linear layers of `module`, which runs them only under bfloat16 autocast, in bfloat16.

    Autocast casts a float32 linear layer's weight to bfloat16 on every call, so this is the same arithmetic
    without a float32 copy of the weights in the program.
    """
    for layer in module.modules():
        if isinstance(layer, nn.Linear):
            layer.to(torch.bfloat16)
