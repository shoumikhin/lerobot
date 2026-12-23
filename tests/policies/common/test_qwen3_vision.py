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

"""The fixed-grid Qwen3-VL helpers must give exactly what the stock transformers model gives."""

import pytest
import torch

pytest.importorskip("transformers")

from transformers import Qwen3VLModel  # noqa: E402

from lerobot.policies.common.qwen3_vision import qwen3_text_layers, qwen3_vl_image_embeds  # noqa: E402
from lerobot.policies.common.qwen_vision import FixedImageGrid, qwen_image_rope_positions  # noqa: E402
from tests.policies.common.fixed_grid_checks import data_dependent_nodes  # noqa: E402
from tests.policies.common.qwen3_vl_helpers import (  # noqa: E402
    IMAGE_TOKEN_ID,
    image_prompts,
    tiny_qwen3_vl_config,
)


# A fresh model per test: the stock forward keeps `rope_deltas` on the model, which would leak between tests.
@pytest.fixture
def model():
    torch.manual_seed(0)
    return Qwen3VLModel(tiny_qwen3_vl_config()).eval()


def _inputs(model):
    prompts = image_prompts(model.config)
    return tuple(prompts[k] for k in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw"))


def test_image_embeds_export_on_their_grid(model):
    input_ids, _, pixel_values, grid_thw = _inputs(model)
    inputs_embeds = model.get_input_embeddings()(input_ids)
    grid = FixedImageGrid.build(model.visual, grid_thw)
    image_mask = input_ids == IMAGE_TOKEN_ID

    class ImageEmbeds(torch.nn.Module):
        def forward(self, inputs_embeds, pixel_values, image_mask):
            hidden, deepstack = qwen3_vl_image_embeds(model, inputs_embeds, pixel_values, grid, image_mask)
            return hidden, *deepstack

    args = (inputs_embeds, pixel_values, image_mask)
    # Other pixels on the same grid: the program must read them, not replay its example output.
    other = (inputs_embeds, pixel_values.flip(0).contiguous(), image_mask)
    with torch.no_grad():
        expected, expected_other = ImageEmbeds()(*args), ImageEmbeds()(*other)
        assert not torch.equal(expected_other[0], expected[0])
        program = torch.export.export(ImageEmbeds(), args, strict=False)
        torch.testing.assert_close(program.module()(*args), expected)
        torch.testing.assert_close(program.module()(*other), expected_other)
    assert data_dependent_nodes(program) == []


@pytest.mark.parametrize("rope_positions", [False, True])
def test_text_layers_in_ranges_match_the_stock_model(model, rope_positions):
    # A chain of programs runs the text model a few layers at a time; the DeepStack layer sits in the first range.
    input_ids, attention_mask, pixel_values, grid_thw = _inputs(model)
    inputs_embeds = model.get_input_embeddings()(input_ids)
    grid = FixedImageGrid.build(model.visual, grid_thw)
    image_mask = input_ids == IMAGE_TOKEN_ID
    position_ids = None
    if rope_positions:
        position_ids = qwen_image_rope_positions(input_ids, attention_mask, grid.grid_thw, model.config)
    text = model.language_model
    with torch.no_grad():
        expected = model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            pixel_values=pixel_values,
            image_grid_thw=grid_thw,
        ).last_hidden_state
        hidden, deepstack = qwen3_vl_image_embeds(model, inputs_embeds, pixel_values, grid, image_mask)
        for layers, features in ((range(0, 1), deepstack), (range(1, len(text.layers)), [])):
            hidden = qwen3_text_layers(
                text, hidden, attention_mask, image_mask, features, layers, position_ids
            )
        actual = text.norm(hidden)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_text_layers_add_deepstack_features_in_static_shapes(model):
    input_ids, attention_mask, pixel_values, grid_thw = _inputs(model)
    grid = FixedImageGrid.build(model.visual, grid_thw)
    image_mask = input_ids == IMAGE_TOKEN_ID
    text = model.language_model

    class Layers(torch.nn.Module):
        def forward(self, hidden, attention_mask, image_mask, *deepstack):
            return qwen3_text_layers(text, hidden, attention_mask, image_mask, list(deepstack), range(0, 1))

    with torch.no_grad():
        inputs_embeds = model.get_input_embeddings()(input_ids)
        hidden, deepstack = qwen3_vl_image_embeds(model, inputs_embeds, pixel_values, grid, image_mask)
        args = (hidden, attention_mask, image_mask, *deepstack)
        program = torch.export.export(Layers(), args, strict=False)
        torch.testing.assert_close(program.module()(*args), Layers()(*args), rtol=0, atol=0)
    assert data_dependent_nodes(program) == []
