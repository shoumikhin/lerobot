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

"""The steps of a transformers Qwen3-VL model as functions, so that a chain of exported programs can run them."""

from typing import TYPE_CHECKING

import torch
from torch import Tensor

from lerobot.utils.import_utils import _transformers_available

from .qwen_vision import FixedImageGrid

if TYPE_CHECKING or _transformers_available:
    from transformers.masking_utils import create_causal_mask
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel, Qwen3VLTextModel
else:
    create_causal_mask = None
    Qwen3VLModel = None
    Qwen3VLTextModel = None


def qwen3_vl_image_embeds(
    model: "Qwen3VLModel",
    inputs_embeds: Tensor,
    pixel_values: Tensor,
    grid: FixedImageGrid,
    image_mask: Tensor,
) -> tuple[Tensor, list[Tensor]]:
    """`inputs_embeds` with the image features at the image tokens, and the DeepStack features, as
    `Qwen3VLModel.forward` hands them to the text model. `image_mask` is True at the image placeholder tokens."""
    features = model.visual(pixel_values, grid_thw=None, **grid.tower_inputs)
    inputs_embeds = inputs_embeds.masked_scatter(
        image_mask[..., None].expand_as(inputs_embeds), features.pooler_output.to(inputs_embeds.dtype)
    )
    return inputs_embeds, features.deepstack_features


def qwen3_text_layers(
    model: "Qwen3VLTextModel",
    hidden_states: Tensor,
    attention_mask: Tensor | None,
    image_mask: Tensor,
    deepstack_features: list[Tensor],
    layers: range,
    position_ids: Tensor | None = None,
) -> Tensor:
    """The hidden states after `layers` of `model.forward`, the text model of a Qwen3-VL model, without its final
    norm, so that a chain of programs can run the text model a few layers at a time.

    `hidden_states` are the inputs of the first layer in `layers`. `deepstack_features` are the DeepStack features
    of `qwen3_vl_image_embeds`, of which each layer adds its own; a range past them can pass none. `position_ids`
    are the 3 rows of rope positions, None for 0, 1, 2, ...
    """
    if position_ids is None:
        position_ids = torch.arange(hidden_states.shape[1], device=hidden_states.device)
        position_ids = position_ids.view(1, 1, -1).expand(4, hidden_states.shape[0], -1)
    text_position_ids = None
    if position_ids.ndim == 3 and position_ids.shape[0] == 4:
        text_position_ids, position_ids = position_ids[0], position_ids[1:]
    mask = create_causal_mask(
        config=model.config,
        inputs_embeds=hidden_states,
        attention_mask=attention_mask,
        past_key_values=None,
        position_ids=text_position_ids,
    )
    position_embeddings = model.rotary_emb(hidden_states, position_ids)
    for index in layers:
        hidden_states = model.layers[index](
            hidden_states,
            attention_mask=mask,
            position_ids=text_position_ids,
            past_key_values=None,
            position_embeddings=position_embeddings,
        )
        if index < len(deepstack_features):
            hidden_states = add_image_features(hidden_states, image_mask, deepstack_features[index])
    return hidden_states


def add_image_features(hidden_states: Tensor, image_mask: Tensor, features: Tensor) -> Tensor:
    """`Qwen3VLTextModel._deepstack_process`, which adds `features` at the image tokens in order, in static shapes.

    The stock method goes through a boolean mask, which an exported program keeps as value-dependent nodes on the
    CPU. Here each token gathers a row, a zero row for a text token. The rows depend on `image_mask` alone, so a
    program folds them into a constant when its prompt is fixed. `features` has one row per image token, in the
    mask's order.
    """
    mask = image_mask.flatten()
    rows = torch.where(mask, mask.cumsum(0) - 1, features.shape[0])
    features = features.to(hidden_states.dtype)
    features = torch.cat([features, features.new_zeros(1, features.shape[1])])
    return hidden_states + features[rows].view_as(hidden_states)
