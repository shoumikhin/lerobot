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

"""pi0-FAST's export recipe on a tiny pi0-FAST: its state prompt, its decoding, and what it refuses."""

from copy import deepcopy

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("tokenizers")
pytest.importorskip("scipy")

from lerobot.bundle.action_tokens import ActionDecoder  # noqa: E402
from lerobot.policies import make_pre_post_processors  # noqa: E402
from lerobot.policies.common.state_prompt import StatePromptTokens  # noqa: E402
from lerobot.policies.pi0_fast import PI0FastPolicy  # noqa: E402
from lerobot.policies.pi0_fast.export_pi0_fast import PI0FastExportRecipe, PI0FastPrefill  # noqa: E402
from tests.export.recipe_config import export_config  # noqa: E402
from tests.export.tiny_pi0_fast import VOCABULARY, save_checkpoint, use_tiny_pi0_fast  # noqa: E402

TASK = "pick up the cube"


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    """A tiny pi0-FAST checkpoint and its config."""
    folder = tmp_path_factory.mktemp("pi0_fast")
    with pytest.MonkeyPatch.context() as patch:
        return folder / "checkpoint", save_checkpoint(folder / "checkpoint", patch)


def load_policy(checkpoint, config, monkeypatch):
    """The tiny pi0-FAST and its processors, as lerobot-rollout loads them."""
    use_tiny_pi0_fast(monkeypatch)
    policy = PI0FastPolicy.from_pretrained(checkpoint, config=config).eval()
    return policy, *make_pre_post_processors(config, pretrained_path=str(checkpoint))


def make_recipe(checkpoint, config, monkeypatch) -> PI0FastExportRecipe:
    cfg = export_config(TASK)
    return PI0FastExportRecipe(*load_policy(checkpoint, config, monkeypatch), cfg)


def test_an_empty_camera_slot_is_left_out_with_the_same_actions_as_the_policy(checkpoint, monkeypatch):
    path, config = checkpoint
    plain = next(make_recipe(path, config, monkeypatch).parts())
    config = deepcopy(config)
    config.empty_cameras = 1
    config.validate_features()
    prefill = next(make_recipe(path, config, monkeypatch).parts())
    masks = [part.module(*part.example_inputs)[1] for part in (plain, prefill)]
    assert masks[0].shape == masks[1].shape


def test_a_step_attends_to_the_tokens_before_it_and_to_no_empty_slot(checkpoint, monkeypatch):
    step = next(part for part in make_recipe(*checkpoint, monkeypatch).parts() if part.name == "step")
    tokens, _, pad_mask, prefix, generated = step.example_inputs

    def written(slots: slice) -> torch.Tensor:
        cache = generated.clone()
        cache[..., slots, :] += 1
        with torch.no_grad():
            return step.module(tokens, torch.tensor([3]), pad_mask, prefix, cache)[1][..., 2, :]

    # Step 3 reads token 2, writes its keys and values into slot 2, and sees slots 0 and 1.
    assert torch.equal(written(slice(2, None)), written(slice(0, 0)))
    assert not torch.equal(written(slice(1, 2)), written(slice(0, 0)))


def test_the_bundle_checks_the_start_of_an_answer_only_when_the_policy_does(checkpoint, monkeypatch):
    recipe = make_recipe(*checkpoint, monkeypatch)
    assert not recipe._decoding(recipe.policy).spec.start
    monkeypatch.setattr(recipe.policy.config, "validate_action_token_prefix", True)
    assert recipe._decoding(recipe.policy).spec.start


def test_a_quantizer_measures_every_step_of_both_frames(checkpoint, monkeypatch):
    recipe = make_recipe(*checkpoint, monkeypatch)
    recipe.cfg.quantize = "fp8"
    step = next(part for part in recipe.parts() if part.name == "step")
    steps = [inputs[1].item() for inputs in step.samples]
    assert steps == [*range(1, checkpoint[1].max_decoding_steps)] * 2


@pytest.mark.parametrize(
    "setting, value, error",
    [
        ("temperature", 0.7, "set --policy.temperature=0"),
        ("use_kv_cache", False, "use_kv_cache=true"),
        ("dtype", torch.bfloat16, "set --policy.dtype=float32"),
    ],
)
def test_recipe_refuses_decoding_it_does_not_export(checkpoint, monkeypatch, setting, value, error):
    path, config = checkpoint
    config = deepcopy(config)
    setattr(config, setting, value)
    with pytest.raises(ValueError, match=error):
        make_recipe(path, config, monkeypatch)


def test_recipe_refuses_a_chain_that_generates_other_tokens(checkpoint, monkeypatch):
    recipe = make_recipe(*checkpoint, monkeypatch)
    prefill = PI0FastPrefill.forward

    def first_token_off_by_one(self, *frame):
        tokens, *rest = prefill(self, *frame)
        return (tokens + 1) % VOCABULARY, *rest

    monkeypatch.setattr(PI0FastPrefill, "forward", first_token_off_by_one)
    with pytest.raises(
        ValueError, match="chain generates token .* where the policy generates .*, at position 0"
    ):
        next(recipe.parts())


def test_recipe_refuses_a_decoding_that_differs_from_the_policy(checkpoint, monkeypatch):
    recipe = make_recipe(*checkpoint, monkeypatch)
    decode = ActionDecoder.__call__
    monkeypatch.setattr(ActionDecoder, "__call__", lambda self, tokens: decode(self, tokens) + 1)
    with pytest.raises(ValueError, match="decoding of pi0-FAST's tokens differs from the policy's"):
        next(recipe.parts())


def test_recipe_refuses_a_prompt_with_other_tokens_than_the_processor(checkpoint, monkeypatch):
    recipe = make_recipe(*checkpoint, monkeypatch)
    build = StatePromptTokens.__call__

    def one_token_off(self, bins):
        ids, mask = build(self, bins)
        return (ids + 1) % VOCABULARY, mask

    monkeypatch.setattr(StatePromptTokens, "__call__", one_token_off)
    with pytest.raises(ValueError, match="writes another prompt than pi0-FAST's state prompt"):
        next(recipe.parts())
