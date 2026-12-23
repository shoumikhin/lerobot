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

"""LingBot-VA's export recipe: what it refuses to export, and the inputs its parts are checked on."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("diffusers")
pytest.importorskip("transformers")

from lerobot.export import FLOAT32_TOLERANCE  # noqa: E402
from lerobot.policies.lingbot_va import export_lingbot_va  # noqa: E402
from lerobot.policies.lingbot_va.configuration_lingbot_va import LingBotVAConfig  # noqa: E402
from lerobot.policies.lingbot_va.export_lingbot_va import VALID, LingBotVAExportRecipe  # noqa: E402
from tests.export import tiny_lingbot_va  # noqa: E402
from tests.export.recipe_config import export_config  # noqa: E402


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"camera_layout": "robotwin_tshape"}, "two streaming VAEs"),
        ({"frame_chunk_size": 1}, "frame_chunk_size is 1"),
        ({"action_per_frame": 6}, "multiple of 4"),
        ({"video_exec_step": 0}, "video_exec_step=0"),
    ],
)
def test_export_refuses_what_it_does_not_run(change, message):
    config = LingBotVAConfig(**change)
    with pytest.raises(ValueError, match=message):
        LingBotVAExportRecipe(SimpleNamespace(config=config), None, None, None)


def make_recipe(path, tolerance=None, **changes) -> LingBotVAExportRecipe:
    """The recipe for the tiny checkpoint saved into `path`, with its config, and `tolerance` for its own checks."""
    from lerobot.configs import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.lingbot_va.modeling_lingbot_va import LingBotVAPolicy

    tiny_lingbot_va.save_checkpoint(path)
    config = PreTrainedConfig.from_pretrained(path)
    for name, value in changes.items():
        setattr(config, name, value)
    policy = LingBotVAPolicy.from_pretrained(path, config=config).eval()
    preprocessor, postprocessor = make_pre_post_processors(config, pretrained_path=str(path))
    recipe = LingBotVAExportRecipe(policy, preprocessor, postprocessor, export_config(tiny_lingbot_va.TASK))
    recipe.tolerance = tolerance or recipe.tolerance
    return recipe


def test_parts_play_like_the_policy_with_a_single_video_pass(tmp_path):
    # The tiny checkpoint does not amplify rounding as the 5B one does. With one pass no run steps the video.
    recipe = make_recipe(tmp_path / "checkpoint", FLOAT32_TOLERANCE, video_exec_step=1, action_per_frame=8)
    assert "video_out" not in [part.name for part in recipe.parts()]


def test_a_quantizer_measures_every_pass_of_the_last_chunk(tmp_path):
    recipe = make_recipe(tmp_path / "checkpoint")
    recipe.cfg.quantize = "fp8"
    blocks = next(part for part in recipe.parts() if part.name == "action_blocks")
    assert len(blocks.samples) == [run.program for run in recipe.plan().runs].count("action_blocks") > 1


# In normalized action units: how far another thread count alone moved the 5B checkpoint's actions, and ten
# percent more than the recipe's float32 tolerance.
@pytest.mark.parametrize(("drift", "passes"), [(2.0e-2, True), (0.11, False)])
def test_float32_parts_are_held_to_the_recipes_tolerance(tmp_path, monkeypatch, drift, passes):
    recipe = make_recipe(tmp_path / "checkpoint")
    offset = drift * torch.from_numpy(recipe.test_case().action_scale)
    forward = export_lingbot_va._Actions.forward

    def drifted(self, executed):
        actions, executed = forward(self, executed)
        return actions + offset, executed

    monkeypatch.setattr(export_lingbot_va._Actions, "forward", drifted)
    if passes:
        assert list(recipe.parts())
    else:
        with pytest.raises(ValueError, match="more than the tolerance"):
            list(recipe.parts())


def test_a_later_chunk_that_leaves_a_stale_cache_is_refused(tmp_path, monkeypatch):
    # The first two chunks have runs of their own, so only the fourth reads what a later one left.
    chunk_runs = LingBotVAExportRecipe._chunk_runs

    def stale(self):
        first, second, (encode, *later) = chunk_runs(self)
        return first, second, [replace(encode, outputs=[encode.outputs[0], "unread"]), *later]

    monkeypatch.setattr(LingBotVAExportRecipe, "_chunk_runs", stale)
    with pytest.raises(ValueError, match="more than the tolerance"):
        list(make_recipe(tmp_path / "checkpoint", FLOAT32_TOLERANCE).parts())


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_each_part_is_checked_on_a_kv_cache_past_its_first_eviction(tmp_path, dtype):
    """The tiny KV cache holds two chunks, so the test case's third chunk frees some of it. In half precision every
    part is checked on its own, on the inputs of its last call: the cache then holds keys, and it was full when the
    third chunk took its slots."""
    parts = {part.name: part for part in make_recipe(tmp_path / "checkpoint", dtype=dtype).parts()}

    assert all(part.check is not None for part in parts.values())
    for name in ("video_blocks", "action_blocks"):
        blocks = parts[name]
        assert blocks.example_inputs[blocks.inputs.index(VALID)].any(), name
    for name in ("slots_video", "slots_action"):
        slots = parts[name]
        frame_start, _ = slots.example_inputs
        assert frame_start // slots.module.frames >= slots.module.chunks, name
    # Rounding alone can move one token of a pass far, so one value that is off passes, but another block's keys do not.
    for name in ("video_blocks", "action_blocks"):
        check = parts[name].check
        outputs = [x.clone() for x in check.outputs]
        for x in outputs[:2]:
            x.view(-1)[0] += 0.1 * x.abs().max()
        assert not check.failures(name, outputs), name
        outputs[1] = outputs[2]
        assert check.failures(name, outputs), name
