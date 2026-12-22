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

"""The default export recipe, on a tiny ACT built in memory."""

import logging
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import Tensor

import lerobot.export.recipe as recipe_module
import lerobot.policies.factory as factory
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.export.recipe import (
    BFLOAT16_STEPS_TOLERANCE,
    BFLOAT16_TOLERANCE,
    FLOAT32_TOLERANCE,
    TF32_TOLERANCE_DIVISOR,
    ActionChunkRecipe,
    ExportRecipe,
    ProgramCheck,
    ReplayDraws,
    _ActionChunk,
    export_task,
    frame_shapes,
    measure_action_scale,
    robot_features,
)
from lerobot.policies import make_pre_post_processors
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.g05.configuration_g05 import G05Config
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.processor import (
    NormalizerProcessorStep,
    PolicyProcessorPipeline,
    ProcessorStep,
    RenameObservationsProcessorStep,
    TransitionKey,
)
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE
from tests.export.recipe_config import export_config
from tests.export.tiny_act import IMAGE, act_config, act_stats

STATS = act_stats(action_std=(30.0, 3.0, 0.3))


def make(
    policy_class=ACTPolicy,
    task: str = "",
    extra_step: ProcessorStep | None = None,
    recipe_class: type[ActionChunkRecipe] = ActionChunkRecipe,
    action_step: ProcessorStep | None = None,
    tf32: bool = False,
    stats: dict[str, dict[str, Tensor]] = STATS,
) -> ActionChunkRecipe:
    """The recipe of a tiny ACT, with `extra_step` first in its preprocessor and `action_step` after its unnormalizer."""
    torch.manual_seed(0)
    config = act_config()
    preprocessor, postprocessor = make_pre_post_processors(config, dataset_stats=stats)
    if extra_step is not None:
        preprocessor.steps.insert(0, extra_step)
    if action_step is not None:
        postprocessor.steps.insert(1, action_step)
    cfg = export_config(task)
    cfg.backend.tf32 = tf32
    return recipe_class(policy_class(config).eval(), preprocessor, postprocessor, cfg)


class TaskCodes(ProcessorStep):
    """Reads the task like a tokenizer that keeps only its first `limit` characters."""

    limit = 4

    def __call__(self, transition):
        task = transition[TransitionKey.COMPLEMENTARY_DATA]["task"]
        codes = [ord(c) for c in task[: self.limit].ljust(self.limit)]
        observation = {**transition[TransitionKey.OBSERVATION], "observation.task_codes": torch.tensor(codes)}
        return {**transition, TransitionKey.OBSERVATION: observation}

    def transform_features(self, features):
        return features


class NoisyACT(ACTPolicy):
    """ACT that draws a starting noise of its own shape, (chunk_size, 5), and adds its first column."""

    def predict_action_chunk(self, batch: dict[str, Tensor]) -> Tensor:
        return super().predict_action_chunk(batch) + torch.randn(1, self.config.chunk_size, 5)[..., :1]


class LimitedACT(NoisyACT):
    """Limits its actions in `select_action`, which `lerobot-rollout` calls, and not in its chunk."""

    def select_action(self, batch: dict[str, Tensor]) -> Tensor:
        return super().select_action(batch).clamp(-0.1, 0.1)


class BlendingACT(ACTPolicy):
    """Plays the average of the first action of a chunk and the last one it played, so the first chunk is unchanged."""

    def reset(self) -> None:
        super().reset()
        self.last: Tensor | None = None

    def select_action(self, batch: dict[str, Tensor]) -> Tensor:
        starts_a_chunk = not self._action_queue
        action = super().select_action(batch)
        if starts_a_chunk and self.last is not None:
            action = (action + self.last) / 2
        self.last = action
        return action


class TracksTheStateACT(ACTPolicy):
    """Adds to each action how far the state moved since its chunk was computed."""

    def select_action(self, batch: dict[str, Tensor]) -> Tensor:
        if not self._action_queue:
            self.start = batch[OBS_STATE]
        moved = batch[OBS_STATE] - self.start
        return super().select_action(batch) + moved[..., : self.config.action_feature.shape[0]]


class FollowsTheStateACT(ACTPolicy):
    """Adds to each chunk how far the state moved since the control tick before."""

    def reset(self) -> None:
        super().reset()
        self.last: Tensor | None = None

    def select_action(self, batch: dict[str, Tensor]) -> Tensor:
        state = batch[OBS_STATE]
        if not self._action_queue:
            self.moved = torch.zeros_like(state) if self.last is None else state - self.last
        self.last = state
        return super().select_action(batch) + self.moved[..., : self.config.action_feature.shape[0]]


def test_a_part_run_once_per_step_passes_its_value_on_and_reads_each_steps_constants():
    from lerobot.bundle.manifest import ProgramRun
    from lerobot.export.recipe import repeated_runs

    steps = [{"timestep": np.array([1.0], np.float32)}, {"timestep": np.array([0.5], np.float32)}]
    runs, constants = repeated_runs("step", ["cache", "x", "timestep"], ["x"], steps, start={"x": "noise"})
    assert runs == [
        ProgramRun("step", ["cache", "noise", "timestep_0"], ["x"]),
        ProgramRun("step", ["cache", "x", "timestep_1"], ["x"]),
    ]
    assert list(constants) == ["timestep_0", "timestep_1"]
    np.testing.assert_array_equal(constants["timestep_1"], [0.5])


class FirstTwoActions(ProcessorStep):
    """Keeps the first two actions, as a postprocessor that crops a padded model width once unnormalized."""

    def __call__(self, transition):
        return {**transition, TransitionKey.ACTION: transition[TransitionKey.ACTION][..., :2]}

    def transform_features(self, features):
        return features


def test_recipe_measures_the_action_scale_at_the_width_the_postprocessor_takes():
    torch.manual_seed(0)
    config = act_config()
    preprocessor, postprocessor = make_pre_post_processors(config, dataset_stats=STATS)
    # Right after the unnormalizer, which needs all three actions.
    postprocessor.steps.insert(1, FirstTwoActions())
    recipe = ActionChunkRecipe(ACTPolicy(config).eval(), preprocessor, postprocessor, export_config())
    np.testing.assert_allclose(recipe.test_case().action_scale, [30.0, 3.0], rtol=1e-6)


def test_the_test_case_is_made_before_a_part_is_quantized():
    recipe = make(NoisyACT)
    [part] = recipe.parts()
    # --quantize changes the weights of a part in place once it is traced.
    for weight in part.module.parameters():
        weight.data.zero_()
    np.testing.assert_array_equal(recipe.test_case().actions, make(NoisyACT).test_case().actions)


def test_recipe_takes_the_tolerance_and_the_seed_it_is_given():
    states = []
    for seed in (0, 7):
        torch.manual_seed(0)
        config = act_config()
        cfg = export_config()
        cfg.seed, cfg.tolerance = seed, 0.01
        recipe = ActionChunkRecipe(
            ACTPolicy(config).eval(), *make_pre_post_processors(config, dataset_stats=STATS), cfg
        )
        assert (recipe.tolerance, recipe.bundle_tolerance) == (2e-5, 0.01)
        states.append(recipe.test_case().frame[OBS_STATE])
    assert not np.array_equal(*states)


def test_recipe_keeps_a_task_given_even_when_a_tokenizer_cuts_it_short():
    recipe = make(task="pick cube pick cube", extra_step=TaskCodes())
    assert recipe.task == "pick cube pick cube"
    with pytest.raises(ValueError, match="reads the task"):
        make(extra_step=TaskCodes())
    assert make().task is None


@pytest.mark.dataset
def test_the_dataset_metadata_is_loaded_with_every_dataset_option(monkeypatch):
    pytest.importorskip("datasets")
    import lerobot.datasets
    from lerobot.export.recipe import dataset_metadata

    loaded = []
    load = lambda *args, **kwargs: loaded.append((args, kwargs))  # noqa: E731
    monkeypatch.setattr(lerobot.datasets, "load_dataset_metadata", load)
    root = "hf://buckets/user/data"
    options = {"anon": True}
    dataset = SimpleNamespace(
        repo_id="user/data",
        root=root,
        revision="v1",
        repo_type="bucket",
        streaming=False,
        storage_options=options,
        subfolder="part",
    )
    dataset_metadata(SimpleNamespace(dataset=dataset))
    # Streamed, a bucket given as the root is read in bucket mode.
    streamed = SimpleNamespace(**{**vars(dataset), "repo_type": "dataset", "streaming": True})
    dataset_metadata(SimpleNamespace(dataset=streamed))
    common = {"revision": "v1", "repo_type": "bucket", "storage_options": options, "subfolder": "part"}
    assert loaded == [(("user/data",), {"root": root, **common}), (("user/data",), {"root": None, **common})]


def test_recipe_asks_for_the_task_of_a_dataset_without_tasks():
    with pytest.raises(ValueError, match="its dataset has none: give the one to export with --task"):
        export_task(export_config(), SimpleNamespace(tasks=None), "act")


def test_a_joint_that_never_moved_gets_a_small_action_scale_and_not_zero():
    # Still at 5 and at -5, and one that moves.
    scale = measure_action_scale(
        lambda value: torch.tensor([5.0, -5.0, 5.0]) + torch.tensor([0.0, 0.0, 30.0]) * value
    )
    np.testing.assert_allclose(scale, [2e-2 * 5.0 + 1e-6, 2e-2 * 5.0 + 1e-6, 30.0], rtol=1e-6)


def test_a_part_traces_its_inputs_contiguous():
    from lerobot.export.recipe import Part

    part = Part("p", torch.nn.Identity(), (torch.arange(6.0).view(2, 3).T,), ["a"], ["y"])
    assert part.example_inputs[0].is_contiguous()
    torch.testing.assert_close(part.example_inputs[0], torch.arange(6.0).view(2, 3).T)


def test_a_part_refuses_one_tensor_for_two_inputs():
    from lerobot.export.recipe import Part

    x = torch.zeros(2)
    with pytest.raises(ValueError, match="gives one tensor for its inputs a and b"):
        Part("p", torch.nn.Identity(), (x, torch.ones(2), x), ["a", "c", "b"], ["y"])
    # Views of one tensor are separate inputs.
    Part("p", torch.nn.Identity(), tuple(torch.zeros(2, 2).unbind(0)), ["a", "b"], ["y"])


def test_a_part_refuses_inputs_without_one_name_each():
    from lerobot.export.recipe import Part

    with pytest.raises(ValueError, match=r"different number of input names \(1\) and example inputs \(2\)"):
        Part("p", torch.nn.Identity(), (torch.zeros(2), torch.ones(2)), ["a"], ["y"])


def test_a_part_refuses_compile_options_that_json_cannot_hold():
    """The trace step hands them to the compile step as JSON, after every part is traced."""
    from lerobot.export.recipe import Part

    with pytest.raises(ValueError, match="compile options of the part p must be values JSON can hold"):
        Part(
            "p",
            torch.nn.Identity(),
            (torch.zeros(2),),
            ["a"],
            ["y"],
            compile_options={"precisions": {torch.half}},
        )


def test_a_part_cannot_take_the_name_of_the_noise_draw():
    from lerobot.export.recipe import Part

    with pytest.raises(ValueError, match="A part cannot be named noise"):
        Part("noise", torch.nn.Identity(), (torch.zeros(2),), ["a"], ["y"])


@pytest.mark.parametrize("policy", [LimitedACT, BlendingACT, TracksTheStateACT, FollowsTheStateACT])
def test_recipe_refuses_a_policy_whose_select_action_plays_other_actions_than_its_chunks(policy):
    with pytest.raises(ValueError, match="select_action, which lerobot-rollout calls"):
        make(policy)


class TextACT(ACTPolicy):
    """Reads the task's text itself, so no tensor of the preprocessed batch shows it."""

    def predict_action_chunk(self, batch):
        return super().predict_action_chunk(batch) + len(batch["task"][0])


def test_recipe_asks_for_the_task_of_a_policy_that_reads_the_text_itself():
    with pytest.raises(ValueError, match="reads the task"):
        make(TextACT)


class DrawingACT(ACTPolicy):
    """ACT that adds what `draw` draws at random to its actions, and does not use the argument `noise`."""

    def predict_action_chunk(self, batch: dict[str, Tensor], noise: Tensor | None = None) -> Tensor:
        return super().predict_action_chunk(batch) + self.draw()


def seeded() -> torch.Generator:
    return torch.Generator().manual_seed(0)


def seeded_draws() -> Tensor:
    generator = seeded()
    return torch.randn(1, 4, 1, generator=generator) + torch.randn(4, 1, generator=generator)


@pytest.mark.parametrize(
    ("draw", "noise_shape"),
    [
        pytest.param(lambda: torch.randn(1, 4, 5)[..., :1], (4, 5), id="its own shape"),
        pytest.param(lambda: torch.normal(5.0, 0.5, (1, 4, 1)), (4, 1), id="around 5"),
        pytest.param(lambda: torch.empty(1, 4, 1).normal_(5.0, 0.5), (4, 1), id="around 5, in place"),
        pytest.param(lambda: torch.randn(1, 4, 1).mul_(0.5).add_(5), (4, 1), id="changed in place"),
        pytest.param(lambda: torch.rand(1, 4, 1) * 2 - 1, (4, 1), id="uniform"),
        pytest.param(lambda: torch.randn(1, 4, 1) + torch.rand(4, 1), (8,), id="two"),
        pytest.param(lambda: torch.randn(()), (1,), id="one number"),
        pytest.param(lambda: torch.randint(0, 99, (1, 4, 1)), (792,), id="integers"),
        pytest.param(lambda: torch.zeros(1), None, id="none"),
        # The program holds them.
        pytest.param(seeded_draws, None, id="the same two for every chunk"),
    ],
)
def test_the_program_reads_all_that_the_policy_draws_from_its_noise(monkeypatch, draw, noise_shape):
    monkeypatch.setattr(DrawingACT, "draw", staticmethod(draw), raising=False)
    recipe = make(DrawingACT)
    # Checks the program against the policy, on two frames and noises.
    [part] = recipe.parts()
    noise = recipe.test_case().noise
    assert (None if noise is None else noise.shape) == noise_shape
    assert ("noise" in part.inputs) == (noise is not None)
    if noise is not None:
        *frame, noise = part.example_inputs
        assert not torch.equal(part.module(*frame, noise), part.module(*frame, torch.zeros_like(noise)))


@pytest.mark.parametrize(
    ("draw", "reason"),
    [
        (lambda: torch.rand(1, 4, 1, generator=seeded()), "seeds a draw other than torch.randn"),
        (lambda: torch.randn(1, 4, 1, generator=seeded()) + torch.randn(4, 1), "seed all of its draws"),
    ],
)
def test_recipe_refuses_a_policy_that_seeds_draws_its_program_cannot_hold(monkeypatch, draw, reason):
    monkeypatch.setattr(DrawingACT, "draw", staticmethod(draw), raising=False)
    with pytest.raises(ValueError, match=reason):
        list(make(DrawingACT).parts())


class TransformerNoiseACT(ACTPolicy):
    """ACT that passes its starting noise through a PyTorch transformer layer, which has a fused kernel."""

    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        self.layer = torch.nn.TransformerEncoderLayer(64, 8, batch_first=True)

    def predict_action_chunk(self, batch: dict[str, Tensor]) -> Tensor:
        noise = torch.randn(1, self.config.chunk_size, 64)
        return super().predict_action_chunk(batch) + self.layer(noise)[..., :1]


def test_recipe_takes_a_policy_whose_noise_goes_through_a_fused_kernel():
    list(make(TransformerNoiseACT).parts())


# The export replays neither what NumPy draws nor a draw into `out`.
@pytest.mark.parametrize(
    "draw", [np.random.rand, lambda: torch.randint(1000, (1,), out=torch.empty(1, dtype=torch.int64))]
)
def test_recipe_refuses_a_policy_that_computes_another_chunk_each_time(monkeypatch, draw):
    np.random.seed(0)
    torch.manual_seed(0)
    monkeypatch.setattr(DrawingACT, "draw", staticmethod(draw), raising=False)
    with pytest.raises(ValueError, match="computes another chunk from the same frame and noise"):
        make(DrawingACT)


class RerunRoundingACT(ACTPolicy):
    """ACT whose every other chunk rounds about 8 float32 steps the other way, as a kernel may between runs."""

    def predict_action_chunk(self, batch: dict[str, Tensor]) -> Tensor:
        self.calls = getattr(self, "calls", 0) + 1
        actions = super().predict_action_chunk(batch)
        return actions * (1 + 1e-6) if self.calls % 2 else actions


def test_recipe_takes_a_policy_whose_rerun_differs_by_rounding():
    list(make(RerunRoundingACT).parts())


class LastActionSign(ProcessorStep):
    """Turns the last action into -1 or 1 at `threshold`, as a LIBERO gripper step does."""

    def __init__(self, threshold: float):
        self.threshold = threshold

    def __call__(self, transition):
        action = transition[TransitionKey.ACTION].clone()
        action[..., -1] = torch.where(action[..., -1] > self.threshold, 1.0, -1.0)
        return {**transition, TransitionKey.ACTION: action}

    def without_threshold(self):
        return None

    def transform_features(self, features):
        return features


def test_a_policy_without_a_threshold_step_has_no_mask():
    recipe = make()
    case = recipe.test_case()
    assert case.actions_mask is None


@pytest.mark.parametrize("policy", [ACTPolicy, RerunRoundingACT])
def test_the_test_case_holds_where_the_played_actions_are_compared(policy):
    """They are compared only away from the threshold: the first action's gripper sits on it."""
    plain = make(policy).test_case()
    recipe = make(policy, action_step=LastActionSign(float(plain.actions[0, -1])))
    case = recipe.test_case()
    np.testing.assert_array_equal(
        case.actions[1:, -1], np.where(plain.actions[1:, -1] > plain.actions[0, -1], 1, -1)
    )
    assert (
        case.actions_mask[:, :-1].all() and not case.actions_mask[0, -1] and case.actions_mask[1:, -1].all()
    )
    np.testing.assert_array_equal(case.action_scale, plain.action_scale)


def test_a_threshold_is_compared_only_beyond_the_tolerance_of_the_bundles_check():
    """TF32 programs get a larger tolerance in the bundle's check than the recipe's checks, so a gripper that close
    to its threshold is left out, or TF32's rounding would flip it and the bundle would be refused."""
    plain = make().test_case()
    # 1e-3 normalized units from the second action's gripper: past 2e-05, within the TF32 tolerance.
    step = LastActionSign(float(plain.actions[1, -1] - 1e-3 * plain.action_scale[-1]))
    assert make(action_step=step).test_case().actions_mask[1, -1]
    recipe = make(action_step=step, tf32=True)
    assert recipe.bundle_tolerance == BFLOAT16_TOLERANCE / TF32_TOLERANCE_DIVISOR
    assert not recipe.test_case().actions_mask[1, -1]


@pytest.mark.parametrize(
    ("row", "refused"), [(0, False), (1, True)], ids=["on the threshold", "away from it"]
)
def test_a_program_held_to_the_tolerance_may_flip_only_an_action_on_the_threshold(monkeypatch, row, refused):
    plain = make().test_case()
    recipe = make(action_step=LastActionSign(float(plain.actions[0, -1])), recipe_class=InexactStepsRecipe)
    recipe.edit = lambda steps: steps
    forward, held = _ActionChunk.forward, recipe.test_case().frame

    def flipped(self, *inputs):
        actions = forward(self, *inputs).clone()
        if all(np.array_equal(x.numpy(), value) for x, value in zip(inputs, held.values(), strict=False)):
            actions[row, -1] *= -1
        return actions

    monkeypatch.setattr(_ActionChunk, "forward", flipped)
    if refused:
        with pytest.raises(ValueError, match="more than the tolerance"):
            list(recipe.parts())
    else:
        list(recipe.parts())


class NoChunkSpecACT(ACTPolicy):
    def chunk_inference_spec(self):
        raise ValueError("n_action_steps is larger than chunk_size")


def test_recipe_refuses_a_checkpoint_whose_chunk_spec_fails():
    with pytest.raises(ValueError, match="checkpoint cannot be exported: n_action_steps is larger"):
        make(NoChunkSpecACT)


class NonFiniteACT(NoisyACT):
    """ACT that draws a starting noise and adds `value`, NaN or infinity, to its actions."""

    value = float("nan")

    def predict_action_chunk(self, batch: dict[str, Tensor]) -> Tensor:
        return super().predict_action_chunk(batch) + self.value


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_recipe_refuses_a_policy_whose_actions_are_not_finite(monkeypatch, value):
    monkeypatch.setattr(NonFiniteACT, "value", value)
    with pytest.raises(ValueError, match="computes actions that are not finite"):
        make(NonFiniteACT)


def tie_on_the_first_state(monkeypatch, frames: int = 1, jump: float = 10.0) -> list[np.ndarray]:
    """Make the actions jump by `jump` when the state comes within 1 percent of one of the first `frames` states
    the policy computed, without being equal: like two gripper commands that nearly tie there. Returns those
    states."""
    reference = ActionChunkRecipe._reference
    states: list[np.ndarray] = []

    def tied(self, frame, noise, postprocess=None):
        actions = reference(self, frame, noise, postprocess)
        state = frame[OBS_STATE]
        near = any(not np.array_equal(state, s) and np.allclose(state, s, rtol=0.01) for s in states)
        if not near and len(states) < frames and not any(np.array_equal(state, s) for s in states):
            states.append(state.copy())
        return actions + jump if near else actions

    monkeypatch.setattr(ActionChunkRecipe, "_reference", tied)
    return states


@pytest.mark.parametrize("jump", [10.0, float("nan")])
def test_the_test_case_skips_a_frame_where_rounding_moves_the_actions(monkeypatch, jump):
    states = tie_on_the_first_state(monkeypatch, jump=jump)
    case = make(NoisyACT, tf32=True).test_case()
    assert not np.array_equal(case.frame[OBS_STATE], states[0])


def test_the_search_moves_a_state_by_a_rounding_step_of_its_normalized_value(caplog):
    """A joint that stays within one unit of 2048: one TF32 step of its raw value is twice its spread."""
    make(tf32=True, stats={**STATS, OBS_STATE: {"mean": torch.full((3,), 2048.0), "std": torch.ones(3)}})
    assert "rounding step" not in caplog.text


def test_a_policy_that_ties_on_every_frame_keeps_the_first_one_with_a_warning(monkeypatch, caplog):
    states = tie_on_the_first_state(monkeypatch, frames=recipe_module.TEST_FRAME_DRAWS)
    case = make(NoisyACT, tf32=True).test_case()
    assert np.array_equal(case.frame[OBS_STATE], states[0])
    assert "give a larger --tolerance" in caplog.text


@pytest.mark.parametrize("ties", [0, 1, recipe_module.TEST_FRAME_DRAWS])
def test_a_program_may_differ_on_the_other_frame_only_where_rounding_moves_the_policy(monkeypatch, ties):
    recipe = make(NoisyACT, tf32=True)
    # The next frame the policy plays is the other one of the program's check.
    tie_on_the_first_state(monkeypatch, frames=ties)
    forward, noises = _ActionChunk.forward, []

    def differs_on_the_second_noise(self, *inputs):
        noises.append(inputs[-1])
        there = len(noises) > 1 and torch.equal(noises[-1], noises[1])
        return forward(self, *inputs) + (10.0 if there else 0.0)

    monkeypatch.setattr(_ActionChunk, "forward", differs_on_the_second_noise)
    if ties == 1:
        list(recipe.parts())
    else:
        with pytest.raises(ValueError, match="program computes actions"):
            list(recipe.parts())


def test_replayed_draws_read_the_noise_in_order():
    noise = torch.arange(6.0).reshape(3, 1, 2)
    with ReplayDraws(noise) as draws:
        drawn = [torch.randn(1, 2), torch.randn_like(torch.ones(1, 2)), torch.ones(1, 2).normal_()]
    assert torch.equal(torch.stack(drawn), noise) and draws.shapes == [(1, 2)] * 3
    with pytest.raises(ValueError, match=r"Draw 0 reads noise shaped \[1, 3\]"), ReplayDraws(noise):
        torch.randn(1, 3)
    with pytest.raises(ValueError, match="Draw 3"), ReplayDraws(noise):
        for _ in range(4):
            torch.randn(1, 2)


def test_replayed_draws_of_different_shapes_read_one_tensor_each():
    noise = [torch.randn(1, 2), torch.randn(3)]
    with ReplayDraws(noise) as draws:
        drawn = [torch.randn(1, 2), torch.randn_like(torch.ones(3))]
    assert all(map(torch.equal, drawn, noise)) and draws.shapes == [(1, 2), (3,)]
    with (
        pytest.raises(ValueError, match=r"Draw 1 reads noise shaped \[1, 2\], but the noise holds \[3\]"),
        ReplayDraws(noise),
    ):
        torch.randn(1, 2)
        torch.randn(1, 2)


def test_replayed_integers_are_equally_likely():
    noise = torch.randn(1, 2, 40000, 4, generator=torch.Generator().manual_seed(0))
    with ReplayDraws(noise) as draws:
        drawn = torch.randint(3, 7, size=(40000,))
    assert draws.shapes == [(2, 40000, 4)] and drawn.dtype == torch.int64
    counts = torch.bincount(drawn - 3, minlength=4) / 40000
    torch.testing.assert_close(counts, torch.full((4,), 0.25), atol=0.01, rtol=0)


def test_replayed_uniform_draws_are_equally_likely():
    noise = torch.randn(1, 40000, generator=torch.Generator().manual_seed(0))
    with ReplayDraws(noise):
        drawn = torch.rand(40000)
    torch.testing.assert_close(drawn.sort().values, torch.linspace(0, 1, 40000), atol=0.01, rtol=0)


def test_without_a_noise_a_draw_records_the_one_it_reads():
    def draw() -> list[Tensor]:
        return [
            torch.randint(5, (2, 3)),
            torch.randint(0, 5, size=(2,)),
            torch.randint(low=1, high=4, size=(6,)),
        ]

    with ReplayDraws() as recorded:
        drawn = draw()
    assert recorded.shapes == [(2, 2, 3, 5), (2, 2, 5), (2, 6, 3)]
    with ReplayDraws(recorded.drawn):
        assert all(map(torch.equal, drawn, draw()))


def test_a_draw_of_a_large_integer_is_refused():
    # Its noise would hold two numbers for each value: a seed, `torch.randint(0, 2**31 - 1, (1,))`, would take 17 GB.
    with pytest.raises(ValueError, match="up to 65536 values"), ReplayDraws():
        torch.randint(0, 2**31 - 1, (1,))


def test_replayed_categories_follow_the_probabilities():
    probs = torch.tensor([[0.1, 0.2, 0.7]]).expand(20000, 3)
    noise = torch.randn(1, 2, 20000, 3, generator=torch.Generator().manual_seed(0))
    with ReplayDraws(noise):
        sampled = torch.multinomial(probs, num_samples=1)
    counts = torch.bincount(sampled[:, 0], minlength=3) / 20000
    torch.testing.assert_close(counts, probs[0], atol=0.01, rtol=0)


def test_replayed_normal_draws_keep_their_mean_and_std():
    noise = torch.tensor([0.5, -1.0, 2.0]).expand(4, 3)
    filled = torch.zeros(3)
    with ReplayDraws(noise):
        drawn = [
            torch.normal(torch.full((3,), 5.0), torch.full((3,), 2.0)),
            torch.normal(5.0, 2.0, size=(3,)),
            torch.distributions.Normal(torch.tensor(5.0), torch.tensor(2.0)).sample((3,)),
            filled.normal_(5.0, std=2.0),
        ]
    for value in drawn:
        assert torch.equal(value, torch.tensor([6.0, 3.0, 9.0])), value
    assert drawn[-1] is filled


class Draws(torch.nn.Module):
    """`draw` of its input, with the random draws reading its noise input."""

    def __init__(self, draw):
        super().__init__()
        self.draw = draw

    def forward(self, x: Tensor, noise: Tensor) -> Tensor:
        with ReplayDraws(noise):
            return self.draw(x)


@pytest.mark.parametrize(
    ("draw", "shape", "noise_shape", "op"),
    [
        (
            lambda x: torch.multinomial(input=x.softmax(-1), num_samples=1),
            (4, 8),
            (1, 2, 4, 8),
            "multinomial",
        ),
        (lambda x: x + torch.empty_like(x).normal_(5.0, 2.0), (2, 3), (1, 2, 3), "normal"),
        (lambda x: x + torch.randn_like(x) + torch.rand_like(x), (2, 3), (2, 2, 3), "rand"),
        (lambda values: values[torch.randint(0, 5, size=(2,))], (5, 3), (1, 2, 2, 5), "randint"),
    ],
)
def test_a_program_draws_from_its_noise_input(draw, shape, noise_shape, op):
    x, noise = torch.randn(shape), torch.randn(noise_shape)
    # As the trace step saves it.
    program = torch.export.export(Draws(draw), (x, noise), strict=False).run_decompositions({})
    # ExecuTorch cannot lower these random operations left in a program.
    assert op not in str(program.graph)
    assert torch.equal(program.module()(x, noise), Draws(draw)(x, noise))


def test_recipe_does_not_ask_the_dataset_for_empty_camera_slots():
    empty = f"{OBS_IMAGES}.empty_camera_0"
    config = SmolVLAConfig(
        empty_cameras=1,
        input_features={
            IMAGE: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 32, 32)),
            empty: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 32, 32)),
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(3,)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(3,))},
    )
    metadata = SimpleNamespace(
        features={
            IMAGE: {"dtype": "video", "shape": (32, 32, 3), "names": ["height", "width", "channels"]},
            OBS_STATE: {"dtype": "float32", "shape": (3,), "names": None},
        },
    )
    for given in (metadata, None):
        features = robot_features(config, PolicyProcessorPipeline(steps=[]), given)
        assert frame_shapes(features) == {IMAGE: (32, 32, 3), OBS_STATE: (3,)}, given
    # A program traced without a camera the policy reads would play other actions without a word.
    del metadata.features[IMAGE]
    with pytest.raises(ValueError, match=rf"gives nothing the policy reads as \['{IMAGE}'\]"):
        robot_features(config, PolicyProcessorPipeline(steps=[]), metadata)


def test_recipe_does_not_ask_for_cameras_that_g05_can_do_without():
    wrist = f"{OBS_IMAGES}.wrist"
    config = G05Config(camera_order=(IMAGE, None, wrist), optional_camera_keys=(wrist,))
    config.input_features = {
        name: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 32, 32)) for name in config.camera_order
    }
    camera = {"dtype": "video", "shape": (32, 32, 3), "names": ["height", "width", "channels"]}
    metadata = SimpleNamespace(features={IMAGE: camera})
    assert list(robot_features(config, PolicyProcessorPipeline(steps=[]), metadata)) == [IMAGE]
    # Without a dataset, only the empty slot is known to be missing.
    assert list(robot_features(config, PolicyProcessorPipeline(steps=[]))) == [IMAGE, wrist]


@pytest.mark.parametrize("saved", ["camera2", "wrist camera"])
def test_recipe_leaves_out_the_cameras_that_training_lacked(caplog, saved):
    wrist, spare, recorded, side = (
        f"{OBS_IMAGES}.{name}" for name in ("camera2", "camera3", "wrist camera", "side")
    )
    config = act_config()
    config.input_features = {
        **{name: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 32, 32)) for name in (IMAGE, wrist, spare)},
        OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(3,)),
    }
    # Older releases saved the statistics under the dataset's names.
    trained = (IMAGE, f"{OBS_IMAGES}.{saved}", side, OBS_STATE)
    stats = {name: {"mean": np.zeros(3), "std": np.ones(3)} for name in trained}
    preprocessor = PolicyProcessorPipeline(
        steps=[
            RenameObservationsProcessorStep(rename_map={recorded: wrist}),
            NormalizerProcessorStep(features=config.input_features, norm_map={}, stats=stats),
        ]
    )
    camera = {"dtype": "video", "shape": (32, 32, 3), "names": ["height", "width", "channels"]}
    state = {"dtype": "float32", "shape": (3,), "names": None}
    dataset = {IMAGE: camera, recorded: camera, side: camera, OBS_STATE: state}
    features = robot_features(config, preprocessor, SimpleNamespace(features=dataset))
    assert list(features) == [IMAGE, recorded, OBS_STATE]
    assert f"The policy trained without ['{spare}']" in caplog.text
    # Every other input is needed.
    for name, read in ((recorded, wrist), (OBS_STATE, OBS_STATE)):
        less = {key: value for key, value in dataset.items() if key != name}
        with pytest.raises(ValueError, match=rf"gives nothing the policy reads as \['{read}'\]"):
            robot_features(config, preprocessor, SimpleNamespace(features=less))


def test_recipe_follows_renames_in_the_order_the_preprocessor_makes_them():
    from lerobot.export.recipe import preprocessor_renames

    first, middle = f"{OBS_IMAGES}.cam", f"{OBS_IMAGES}.camera"
    steps = [
        RenameObservationsProcessorStep(rename_map={first: middle, "observation.joints": OBS_STATE}),
        RenameObservationsProcessorStep(rename_map={middle: IMAGE}),
    ]
    renames = preprocessor_renames(PolicyProcessorPipeline(steps=steps))
    assert renames == {first: IMAGE, "observation.joints": OBS_STATE, middle: IMAGE}
    metadata = SimpleNamespace(
        features={
            first: {"dtype": "video", "shape": (32, 32, 3), "names": ["height", "width", "channels"]},
            "observation.joints": {"dtype": "float32", "shape": (3,), "names": None},
        }
    )
    features = robot_features(act_config(), PolicyProcessorPipeline(steps=steps), metadata)
    assert sorted(features) == [first, "observation.joints"]


def test_recipe_refuses_a_depth_map_the_dataset_marks():
    depth = f"{OBS_IMAGES}.front_depth"
    config = act_config()
    config.input_features = {
        **config.input_features,
        depth: PolicyFeature(type=FeatureType.VISUAL, shape=(1, 32, 32)),
    }
    features = {
        name: {"dtype": "float32", "shape": tuple(f.shape), "names": None}
        for name, f in config.input_features.items()
    }
    features[IMAGE] = {"dtype": "video", "shape": (32, 32, 3), "names": ["height", "width", "channels"]}
    features[depth] = {
        "dtype": "video",
        "shape": (32, 32, 1),
        "names": ["height", "width", "channels"],
        "info": {"is_depth_map": True},
    }
    with pytest.raises(ValueError, match=r"reads the depth maps \['observation.images.front_depth'\]"):
        robot_features(config, PolicyProcessorPipeline(steps=[]), SimpleNamespace(features=features))


def test_a_strict_load_refuses_a_peft_adapter_that_lacks_a_weight(tmp_path, monkeypatch):
    peft = pytest.importorskip("peft")
    from safetensors.torch import load_file, save_file

    config = act_config()
    ACTPolicy(config).save_pretrained(tmp_path / "base")
    lora = peft.LoraConfig(target_modules=["out_proj"])
    adapter = peft.get_peft_model(ACTPolicy.from_pretrained(tmp_path / "base"), lora)
    adapter.peft_config["default"].base_model_name_or_path = str(tmp_path / "base")
    adapter.save_pretrained(tmp_path / "adapter")
    config.use_peft, config.pretrained_path = True, tmp_path / "adapter"
    factory.load_pretrained_policy(config, strict=True)
    # PEFT renames the weights of an older adapter with the policy's mapping.
    monkeypatch.setattr(ACTPolicy, "_checkpoint_conversion_mapping", {"old_proj": "out_proj"}, raising=False)
    weights_file = tmp_path / "adapter" / "adapter_model.safetensors"
    weights = {
        name.replace("out_proj", "old_proj"): weight for name, weight in load_file(weights_file).items()
    }
    save_file(weights, weights_file)
    factory.load_pretrained_policy(config, strict=True)
    save_file(dict(sorted(weights.items())[1:]), weights_file)
    with pytest.raises(ValueError, match="lacks 1 of its weights"):
        factory.load_pretrained_policy(config, strict=True)


def test_the_whole_policy_loads_with_torch_compile_off(tmp_path, monkeypatch):
    config = act_config()
    ACTPolicy(config).save_pretrained(tmp_path / "policy")
    config.pretrained_path = tmp_path / "policy"
    # ACT has no such field; a checkpoint of a policy that has one, such as Diffusion, can save it on.
    config.compile_model = True
    monkeypatch.setattr(recipe_module, "load_processors", lambda config: (None, None))
    load, compiled = factory.load_pretrained_policy, []

    def load_and_record(config, **kwargs):
        compiled.append(config.compile_model)
        return load(config, **kwargs)

    monkeypatch.setattr("lerobot.policies.load_pretrained_policy", load_and_record)
    recipe_module.load_policy(SimpleNamespace(policy=config, backend=SimpleNamespace(device="cpu")))
    assert compiled == [False]


def test_the_whole_policy_is_built_on_the_export_device(monkeypatch):
    monkeypatch.setattr(recipe_module, "load_processors", lambda config: (None, None))
    built_on = []

    def build(config, **kwargs):
        built_on.append(torch.get_default_device())
        return torch.nn.Linear(1, 1)

    monkeypatch.setattr("lerobot.policies.load_pretrained_policy", build)
    recipe_module.load_policy(SimpleNamespace(policy=act_config(), backend=SimpleNamespace(device="meta")))
    assert built_on == [torch.device("meta")]


def test_the_whole_policy_loads_with_its_peft_adapter_folded_in(tmp_path, monkeypatch):
    peft = pytest.importorskip("peft")
    config = act_config()
    ACTPolicy(config).save_pretrained(tmp_path / "base")
    lora = peft.LoraConfig(target_modules=["out_proj"])
    adapter = peft.get_peft_model(ACTPolicy.from_pretrained(tmp_path / "base"), lora)
    # A new LoRA adapter changes nothing; a trained one changes the weights it adapts.
    with torch.no_grad():
        for name, parameter in adapter.named_parameters():
            if "lora_B" in name:
                parameter.fill_(0.1)
    adapter.peft_config["default"].base_model_name_or_path = str(tmp_path / "base")
    adapter.save_pretrained(tmp_path / "adapter")
    merged = {name: value.clone() for name, value in adapter.merge_and_unload().state_dict().items()}
    config.use_peft, config.pretrained_path = True, tmp_path / "adapter"
    monkeypatch.setattr(recipe_module, "load_processors", lambda config: (None, None))
    cfg = SimpleNamespace(policy=config, backend=SimpleNamespace(device="cpu"))
    policy, _, _ = recipe_module.load_policy(cfg)
    assert type(policy) is ACTPolicy
    state = policy.state_dict()
    assert state.keys() == merged.keys()
    assert all(torch.equal(state[name], merged[name]) for name in merged)


def test_an_image_recorded_channels_last_keeps_its_shape():
    features = {
        IMAGE: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 24, 32)),
        f"{IMAGE}_hwc": PolicyFeature(type=FeatureType.VISUAL, shape=(24, 32, 3)),
    }
    assert frame_shapes(features) == {IMAGE: (24, 32, 3), f"{IMAGE}_hwc": (24, 32, 3)}


def set_available_memory(monkeypatch, tmp_path, available: int, cgroup: str | None = None):
    """A machine with `available` bytes of memory to spare, in the cgroup `cgroup` below `tmp_path` if given."""
    memory = SimpleNamespace(available=available)
    monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(virtual_memory=lambda: memory))
    if cgroup is not None:
        (tmp_path / "cgroup").write_text(f"0::{cgroup}\n")
    monkeypatch.setattr(recipe_module, "_CGROUP", tmp_path / "cgroup")
    monkeypatch.setattr(recipe_module, "_CGROUPS", tmp_path / "cgroups")


def test_a_policy_too_big_to_compare_is_skipped_with_a_log_line(tmp_path, monkeypatch, caplog):
    """A 6 GB checkpoint on a machine with less than three times that much memory to spare."""
    # Only the checkpoint's size is read, so no file that big is made.
    model_file = SimpleNamespace(stat=lambda: SimpleNamespace(st_size=6_000_000_000))
    set_available_memory(monkeypatch, tmp_path, 6_100_000_000)
    with caplog.at_level(logging.WARNING, logger=recipe_module.__name__):
        assert not recipe_module.whole_policy_fits(model_file, torch.device("cpu"), "pi0.5")
    assert (
        "Skipped the comparison with the whole pi0.5 policy: it needs about 18.0 GB, 6.1 GB available on the "
        "host. The bundle's own check against its test case still runs." in caplog.text
    )


@pytest.mark.parametrize(("parent_limit", "available"), [("max", "1.5 GB"), ("1500000000", "0.8 GB")])
def test_a_policy_too_big_for_its_container_is_skipped(
    tmp_path, monkeypatch, caplog, parent_limit, available
):
    """A 2 GB container on a machine with 1.8 TB available: its or its parent's tighter limit decides."""
    set_available_memory(monkeypatch, tmp_path, 1_800_000_000_000, "/user.slice/job.scope")
    job = tmp_path / "cgroups" / "user.slice" / "job.scope"
    job.mkdir(parents=True)
    (job.parent / "memory.max").write_text(f"{parent_limit}\n")
    (job.parent / "memory.current").write_text("700000000\n")
    (job.parent / "memory.stat").write_text("anon 700000000\ninactive_file 0\n")
    (job / "memory.max").write_text("2000000000\n")
    (job / "memory.current").write_text("600000000\n")
    # Page cache the kernel can drop counts as room.
    (job / "memory.stat").write_text("anon 500000000\ninactive_file 100000000\n")
    model_file = SimpleNamespace(stat=lambda: SimpleNamespace(st_size=1_000_000_000))
    with caplog.at_level(logging.WARNING, logger=recipe_module.__name__):
        assert not recipe_module.whole_policy_fits(model_file, torch.device("cpu"), "pi0.5")
    assert f"it needs about 3.0 GB, {available} available" in caplog.text


def test_a_policy_too_big_for_host_memory_is_skipped_on_a_gpu(tmp_path, monkeypatch, caplog):
    """A 3 GB container on a GPU with 60 GB free: the whole policy passes through host memory too."""
    set_available_memory(monkeypatch, tmp_path, 1_800_000_000_000, "/job.scope")
    job = tmp_path / "cgroups" / "job.scope"
    job.mkdir(parents=True)
    (job / "memory.max").write_text("3000000000\n")
    (job / "memory.current").write_text("500000000\n")
    (job / "memory.stat").write_text("anon 500000000\ninactive_file 0\n")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (60_000_000_000, 80_000_000_000))
    model_file = SimpleNamespace(stat=lambda: SimpleNamespace(st_size=1_000_000_000))
    with caplog.at_level(logging.WARNING, logger=recipe_module.__name__):
        assert not recipe_module.whole_policy_fits(model_file, torch.device("cuda"), "pi0.5")
    assert "it needs about 3.0 GB, 2.5 GB available on the host" in caplog.text


def test_the_whole_policy_needs_three_times_its_checkpoint(tmp_path, monkeypatch):
    """15 GB available: enough for a 4 GB checkpoint, not for a 6 GB one. In float32, a bfloat16 checkpoint
    counts its weights at twice their size."""
    set_available_memory(monkeypatch, tmp_path, 15_000_000_000)
    for size, fits in ((4_000_000_000, True), (6_000_000_000, False)):
        model_file = SimpleNamespace(stat=lambda size=size: SimpleNamespace(st_size=size))
        assert recipe_module.whole_policy_fits(model_file, torch.device("cpu"), "pi0.5") is fits
    from safetensors.torch import save_file

    # Three times its 2.1 kB fits in 10 kB; three times its 4.1 kB in float32 does not.
    model_file = tmp_path / "model.safetensors"
    save_file({"weight": torch.zeros(1000, dtype=torch.bfloat16)}, model_file)
    set_available_memory(monkeypatch, tmp_path, 10_000)
    assert recipe_module.whole_policy_fits(model_file, torch.device("cpu"), "pi0.5")
    assert not recipe_module.whole_policy_fits(model_file, torch.device("cpu"), "pi0.5", float32=True)


def test_memory_that_pytorch_caches_counts_as_free_on_a_gpu(tmp_path, monkeypatch):
    """A GPU with 2 GB free, and 8 GB more that PyTorch keeps cached for the parts already run."""
    set_available_memory(monkeypatch, tmp_path, 60_000_000_000)
    free = [2_000_000_000]
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: free.append(10_000_000_000))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free[-1], 80_000_000_000))
    model_file = SimpleNamespace(stat=lambda: SimpleNamespace(st_size=1_000_000_000))
    assert recipe_module.whole_policy_fits(model_file, torch.device("cuda"), "pi0.5")


def test_a_policy_export_module_must_name_its_recipe(monkeypatch):
    # A policy without one gets the one-program recipe.
    assert factory.get_export_recipe_class(act_config()) is ActionChunkRecipe
    monkeypatch.setattr(
        factory, "_import_sibling_policy_module", lambda *args: SimpleNamespace(__name__="export_act")
    )
    with pytest.raises(ValueError, match="export_act must define the export recipe ACTExportRecipe"):
        factory.get_export_recipe_class(act_config())


def test_a_plugin_in_one_file_takes_the_default_recipe_unless_it_has_its_own(monkeypatch):
    class OneFileConfig(ACTConfig):
        """The configuration of a plugin whose one file is this module."""

    class OneFileExportRecipe(ActionChunkRecipe):
        """The recipe of that plugin."""

    assert factory.get_export_recipe_class(OneFileConfig()) is ActionChunkRecipe
    monkeypatch.setattr(sys.modules[__name__], "OneFileExportRecipe", OneFileExportRecipe, raising=False)
    assert factory.get_export_recipe_class(OneFileConfig()) is OneFileExportRecipe


# In a process of its own, so that neither the CUDA tensors nor the freed host memory of earlier tests count.
LOAD_ON_THE_GPU = """
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import torch

from lerobot.export.recipe import load_policy
from lerobot.policies.act.configuration_act import ACTConfig


def anonymous_mib():
    # The memory of this process that no file backs, so not the pages of a memory-mapped checkpoint. Not
    # RssAnon, which on a Jetson also counts the GPU's allocations.
    with open("/proc/self/smaps_rollup") as smaps:
        return next(int(line.split()[1]) // 1024 for line in smaps if line.startswith("Anonymous:"))


path, weights = Path(sys.argv[1]), int(sys.argv[2])
config = ACTConfig.from_pretrained(path)
torch.zeros(1, device="cuda")
torch.cuda.reset_peak_memory_stats()
start = anonymous_mib()
peak = [start]
done = threading.Event()


def sample():
    while not done.wait(0.001):
        peak[0] = max(peak[0], anonymous_mib())


sampler = threading.Thread(target=sample)
sampler.start()
try:
    policy, _, _ = load_policy(SimpleNamespace(policy=config, backend=SimpleNamespace(device="cuda")))
finally:
    done.set()
    sampler.join()
assert all(parameter.is_cuda for parameter in policy.parameters())
assert peak[0] - start < weights / 2, f"{peak[0] - start} MiB more host memory, {weights} MiB of weights"
cuda = torch.cuda.max_memory_allocated() >> 20
assert cuda < 1.5 * weights, f"{cuda} MiB of GPU memory at most, {weights} MiB of weights"
"""


@pytest.mark.skipif(
    not torch.cuda.is_available() or not Path("/proc/self/smaps_rollup").exists(),
    reason="needs a CUDA GPU and Linux's memory counters",
)
def test_an_export_loads_the_policy_straight_onto_its_device(tmp_path):
    # ACT's default size, about 200 MiB of weights.
    config = ACTConfig(
        input_features=act_config().input_features,
        output_features=act_config().output_features,
        pretrained_backbone_weights=None,
        device="cpu",
    )
    policy = ACTPolicy(config)
    weights = sum(p.numel() * p.element_size() for p in policy.parameters()) >> 20
    policy.save_pretrained(tmp_path)
    for processor in make_pre_post_processors(config, dataset_stats=STATS):
        processor.save_pretrained(tmp_path)
    subprocess.run(
        [sys.executable, "-c", LOAD_ON_THE_GPU, str(tmp_path), str(weights)], check=True, timeout=600
    )


class EditedStepsRecipe(ActionChunkRecipe):
    """A recipe whose program runs the saved preprocessor with its steps changed by `edit`."""

    def program_preprocessor(self):
        return replace(self.preprocessor, steps=self.edit(self.preprocessor.steps))


class InexactStepsRecipe(EditedStepsRecipe):
    """Held to the export's tolerance rather than to rollout's actions bit for bit."""

    exact = False


class ScaleState(ProcessorStep):
    """Scales the state, as a program that computes the same thing in another order rounds it."""

    def __init__(self, scale: float):
        self.scale = scale

    def __call__(self, transition):
        observation = transition[TransitionKey.OBSERVATION]
        state = observation[OBS_STATE] * self.scale
        return {**transition, TransitionKey.OBSERVATION: {**observation, OBS_STATE: state}}

    def transform_features(self, features):
        return features


class FrozenState(ProcessorStep):
    """Keeps the first state it sees, as a program that held the test case's state as a constant would."""

    def __init__(self):
        self.state = None

    def __call__(self, transition):
        observation = transition[TransitionKey.OBSERVATION]
        if self.state is None:
            self.state = observation[OBS_STATE]
        return {**transition, TransitionKey.OBSERVATION: {**observation, OBS_STATE: self.state}}

    def transform_features(self, features):
        return features


@pytest.mark.parametrize(
    ("recipe_class", "edit", "error"),
    [
        # ACT ignores the task codes the first step makes, so the program computes the same without it.
        (EditedStepsRecipe, lambda steps: steps[1:], None),
        (
            EditedStepsRecipe,
            lambda steps: [step for step in steps if not isinstance(step, NormalizerProcessorStep)],
            "more than a rerun may round",
        ),
        # Float32 rounding: the actions are not rollout's bit for bit, but within the tolerance.
        (InexactStepsRecipe, lambda steps: [ScaleState(1 + 1e-6), *steps], None),
        (InexactStepsRecipe, lambda steps: [ScaleState(2.0), *steps], "more than the tolerance"),
        # A NaN difference is more than any tolerance too.
        (InexactStepsRecipe, lambda steps: [ScaleState(float("nan")), *steps], "more than the tolerance"),
        # Right for the test case's frame, which it sees first, and wrong for any other.
        (EditedStepsRecipe, lambda steps: [FrozenState(), *steps], "more than a rerun may round"),
    ],
)
def test_a_recipe_gives_the_program_a_preprocessor_that_computes_the_same(recipe_class, edit, error):
    recipe = make(task="pick", extra_step=TaskCodes(), recipe_class=recipe_class)
    recipe.edit = edit
    if error:
        with pytest.raises(ValueError, match=error):
            list(recipe.parts())
    else:
        [part] = recipe.parts()
        steps = [type(step) for step in part.module.batch.preprocessor.steps]
        assert steps == [type(step) for step in edit(recipe.preprocessor.steps)]


def test_a_larger_tolerance_does_not_loosen_the_check_of_an_exact_recipe():
    recipe = make(recipe_class=EditedStepsRecipe)
    recipe.tolerance = BFLOAT16_TOLERANCE
    recipe.edit = lambda steps: [ScaleState(1.01), *steps]
    with pytest.raises(ValueError, match="more than a rerun may round"):
        list(recipe.parts())


def test_a_program_that_ignores_the_state_is_refused_whatever_the_unit_of_the_state():
    """In motor steps all states between 0 and 1 are one pose, so the test frames span the training data."""
    stats = {**STATS, OBS_STATE: {"mean": torch.full((3,), 2048.0), "std": torch.full((3,), 500.0)}}
    rename = RenameObservationsProcessorStep({"observation.joints": OBS_STATE})
    recipe = make(extra_step=rename, recipe_class=InexactStepsRecipe, stats=stats)
    recipe.tolerance = BFLOAT16_TOLERANCE
    recipe.edit = lambda steps: [rename, FrozenState(), *steps[1:]]
    with pytest.raises(ValueError, match="more than the tolerance"):
        list(recipe.parts())


class BareRecipe(ExportRecipe):
    """A recipe without parts, to read the tolerance it picks."""

    def parts(self):
        yield from ()

    def test_case(self):
        raise NotImplementedError


class DenoisingRecipe(BareRecipe):
    bfloat16_tolerance = BFLOAT16_STEPS_TOLERANCE


@pytest.mark.parametrize(
    ("dtype", "default", "raised"),
    [
        (torch.float32, FLOAT32_TOLERANCE, FLOAT32_TOLERANCE),
        (torch.bfloat16, BFLOAT16_TOLERANCE, BFLOAT16_STEPS_TOLERANCE),
        (torch.float16, BFLOAT16_TOLERANCE, BFLOAT16_STEPS_TOLERANCE),
    ],
)
def test_a_recipe_can_raise_the_bfloat16_tolerance(dtype, default, raised):
    policy = ACTPolicy(act_config()).to(dtype)

    assert BareRecipe(policy, None, None, export_config()).tolerance == default
    assert DenoisingRecipe(policy, None, None, export_config()).tolerance == raised


class RoundingRecipe(BareRecipe):
    float32_tolerance = 1e-3


def test_a_recipe_can_raise_the_float32_tolerance():
    assert RoundingRecipe(ACTPolicy(act_config()), None, None, export_config()).tolerance == 1e-3


class _Scores(torch.nn.Module):
    """A bfloat16 layer, and the index of its largest output, which no rounding may change."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(64, 64).to(torch.bfloat16)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        scores = self.linear(x)
        return scores, scores.float().argmax(-1)


class _Unnormalize(torch.nn.Module):
    """Float32 arithmetic on a bfloat16 input, which no rerun rounds differently but a compiler may fuse."""

    def forward(self, x: Tensor) -> Tensor:
        return x.float() * 3.0 + 1.0


def test_a_program_check_lets_arithmetic_that_no_rerun_moves_round_by_a_step():
    torch.manual_seed(0)
    check = ProgramCheck.measure(_Unnormalize(), (torch.randn(8, 64, dtype=torch.bfloat16),))
    step = torch.finfo(torch.float32).eps
    assert check.floor == [(step, step)]
    (actions,) = check.outputs
    assert check.failures("actions", (actions * (1 + step),)) == []
    (failure,) = check.failures("actions", (actions * (1 + 4 * step),))
    assert failure.startswith("actions output 0")


class _Masked(torch.nn.Module):
    """A bfloat16 layer whose outputs an additive mask sets to minus infinity in places, as in attention."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(64, 64).to(torch.bfloat16)

    def forward(self, x: Tensor) -> Tensor:
        return self.linear(x).masked_fill(torch.arange(64) % 4 == 0, float("-inf"))


def test_a_program_check_holds_an_output_with_infinities_to_its_rounding():
    torch.manual_seed(0)
    check = ProgramCheck.measure(_Masked(), (torch.randn(8, 64, dtype=torch.bfloat16),))
    assert np.isfinite(check.floor).all()
    (scores,) = check.outputs
    assert check.failures("scores", (scores.clone(),)) == []
    # The masked values stay minus infinity, and the others are far off.
    (failure,) = check.failures("scores", (scores + 100,))
    assert failure.startswith("scores output 0")
    (failure,) = check.failures("scores", (scores.nan_to_num(neginf=0.0),))
    assert failure.startswith("scores output 0")


def test_a_program_check_refuses_a_part_whose_output_holds_nan():
    with pytest.raises(ValueError, match="Output 0 of the part holds NaN in PyTorch"):
        ProgramCheck.measure(torch.nn.Identity(), (torch.tensor([1.0, float("nan")], dtype=torch.bfloat16),))


def test_a_program_check_refuses_an_output_of_another_shape_or_count():
    check = ProgramCheck((), (torch.ones(2, 3),), [(1e-3, 1e-3)])
    (failure,) = check.failures("x", (torch.ones(3, 2),))
    assert "largest relative difference inf" in failure
    assert check.failures("x", (torch.ones(2, 3), torch.ones(1))) == ["x returns 2 outputs, not 1"]


def test_a_program_check_saves_inputs_and_outputs_that_share_memory(tmp_path):
    y = torch.randn(4, dtype=torch.bfloat16)
    check = ProgramCheck((y, y[1:]), (y, y[1:]), [(0.0, 0.0), (0.0, 0.0)])
    check.save(tmp_path / "check.safetensors")
    loaded = ProgramCheck.load(tmp_path / "check.safetensors", "cpu")
    assert all(torch.equal(a, b) for a, b in zip(loaded.inputs, check.inputs, strict=True))
    assert all(torch.equal(a, b) for a, b in zip(loaded.outputs, check.outputs, strict=True))


def test_a_program_check_gives_the_part_back_in_its_own_dtype():
    # Seeded: for a few weights and inputs in a hundred, the float32 rerun picks another largest output.
    torch.manual_seed(0)
    part = _Scores()
    ProgramCheck.measure(part, (torch.randn(8, 64, dtype=torch.bfloat16),))
    assert {parameter.dtype for parameter in part.parameters()} == {torch.bfloat16}


class _HalfOnly(torch.nn.Module):
    """A bfloat16 layer that cannot take float32 inputs, as a part whose float32 copy does not fit."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(64, 64).to(torch.bfloat16)

    def forward(self, x: Tensor) -> Tensor:
        assert x.dtype == torch.bfloat16
        return self.linear(x)


def test_a_program_check_can_leave_the_float32_run_out():
    torch.manual_seed(0)
    check = ProgramCheck.measure(_HalfOnly(), (torch.randn(8, 64, dtype=torch.bfloat16),), with_float32=False)
    assert check.failures("part", check.outputs) == []
    assert check.failures("part", [check.outputs[0] + check.outputs[0].abs().max()])


class _WritesItsInput(torch.nn.Module):
    """A bfloat16 layer that first writes into its input, as a part that updates a cache does."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(64, 64).to(torch.bfloat16)

    def forward(self, x: Tensor) -> Tensor:
        x.add_(1)
        return self.linear(x)


def test_a_program_check_keeps_the_inputs_a_part_writes_into():
    torch.manual_seed(0)
    x = torch.randn(8, 64, dtype=torch.bfloat16)
    check = ProgramCheck.measure(_WritesItsInput(), (x.clone(),))
    assert torch.equal(check.inputs[0], x)
    assert check.floor[0][1] < torch.finfo(torch.bfloat16).eps


class _VariesBetweenRuns(torch.nn.Module):
    """A layer whose result moves by up to `spread` of its size per run.

    `dtype` is in one place, `held_in`: its weights, a buffer that scales their result, its input (which the
    test makes) or its output. The rest is float32.
    """

    def __init__(self, spread: float, dtype: torch.dtype, held_in: str):
        super().__init__()
        self.linear = torch.nn.Linear(64, 64, dtype=dtype if held_in == "weights" else torch.float32)
        self.register_buffer("scale", torch.ones(64, dtype=dtype if held_in == "buffer" else torch.float32))
        self.output_dtype = dtype if held_in == "output" else torch.float32
        self.spread = spread

    def forward(self, x: Tensor) -> Tensor:
        y = self.linear(x.to(self.linear.weight.dtype))
        y = (y.to(self.scale.dtype) * self.scale).float()
        return (y + self.spread * y.abs().max() * torch.rand_like(y)).to(self.output_dtype)


# GPU atomic adds move a float32 output by 1e-6 and a bfloat16 one by about half a step, 4e-3; a part that
# draws random numbers moves it by more.
@pytest.mark.parametrize(
    ("spread", "dtype", "held_in", "refused"),
    [
        (1e-6, torch.float32, "weights", False),
        (1e-2, torch.float32, "weights", True),
        (4e-3, torch.bfloat16, "weights", False),
        (4e-3, torch.bfloat16, "buffer", False),
        (4e-3, torch.bfloat16, "input", False),
        (4e-3, torch.bfloat16, "output", False),
        (0.1, torch.bfloat16, "weights", True),
    ],
)
def test_a_program_check_takes_kernels_that_vary_between_runs_but_not_random_numbers(
    spread, dtype, held_in, refused
):
    torch.manual_seed(0)
    part = _VariesBetweenRuns(spread, dtype, held_in)
    x = torch.randn(8, 64, dtype=dtype if held_in == "input" else torch.float32)
    if refused:
        with pytest.raises(ValueError, match="changes by more than rounding does when it runs again"):
            ProgramCheck.measure(part, (x,))
    else:
        ProgramCheck.measure(part, (x,))


class _HoldsFloat8(torch.nn.Module):
    """A float32 part with float8 weights, such as quantized ones, that draws random numbers."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("weight", torch.randn(64, 64).to(torch.float8_e4m3fn))

    def forward(self, x: Tensor) -> Tensor:
        y = x @ self.weight.float()
        return y + 1e-2 * y.abs().max() * torch.rand_like(y)


def test_float8_weights_set_no_rounding_step_for_the_rerun():
    """Float8 weights are storage the part computes with in float32, so its rerun is held to float32's steps."""
    torch.manual_seed(0)
    with pytest.raises(ValueError, match="changes by more than rounding does when it runs again"):
        ProgramCheck.measure(_HoldsFloat8(), (torch.randn(8, 64),))


class _ReturnsItsBuffer(torch.nn.Module):
    """A bfloat16 layer that writes its result into a float32 buffer of its own and returns that buffer."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(64, 64).to(torch.bfloat16)
        self.register_buffer("result", torch.zeros(8, 64))

    def forward(self, x: Tensor) -> Tensor:
        return self.result.copy_(self.linear(x))


def test_a_program_check_keeps_what_a_part_returned_before_its_reruns():
    torch.manual_seed(0)
    part, x = _ReturnsItsBuffer(), torch.randn(8, 64, dtype=torch.bfloat16)
    with torch.no_grad():
        expected = part(x).clone()
    # The float32 rerun writes other values into the buffer.
    check = ProgramCheck.measure(part, (x,))
    assert torch.equal(check.outputs[0], expected)


@pytest.mark.parametrize(
    ("floor", "spread"),
    [((0.01, 1.0), False), ((1.0, 0.01), True)],
    ids=["largest-off", "all-slightly-off"],
)
def test_a_program_check_holds_each_difference_to_three_times_its_rounding(floor, spread):
    """The largest and the mean difference each fail a program alone: one far value, or all a little off.

    Each case gives the check it does not test a floor 100 times larger, so only the tested check can fail.
    """
    reference = torch.tensor([1.0, -0.5, 0.25, 0.5], dtype=torch.float64)
    check = ProgramCheck((), (reference,), [floor])
    for times, passes in ((2.9, True), (3.1, False)):
        if spread:
            outputs = reference + times * 0.01 * reference.abs().mean()
        else:
            outputs = reference.clone()
            outputs[0] += times * 0.01
        assert (check.failures("x", (outputs,)) == []) == passes, times


def test_a_program_check_holds_a_program_to_its_rounding(tmp_path):
    torch.manual_seed(0)
    check = ProgramCheck.measure(_Scores(), (torch.randn(8, 64, dtype=torch.bfloat16),))
    largest, mean = check.floor[0]
    # Measured: a floor of one rounding step for both would mean that no rerun moved the layer.
    assert torch.finfo(torch.bfloat16).eps <= largest < 0.05 and 0 < mean < torch.finfo(torch.bfloat16).eps
    assert check.floor[1] == (0.0, 0.0)
    scores, best = check.outputs
    assert check.failures("scores", (scores, best)) == []
    assert check.failures("scores", (scores * (1 + 2 * min(largest, mean)), best)) == []
    (failure,) = check.failures("scores", (scores * (1 + 4 * max(largest, mean)), best))
    assert failure.startswith("scores output 0")
    (failure,) = check.failures("scores", (scores, best.roll(1)))
    assert failure.startswith("scores output 1")
    check.save(tmp_path / "check.safetensors")
    loaded = ProgramCheck.load(tmp_path / "check.safetensors", "cpu")
    assert loaded.floor == check.floor
    assert all(
        torch.equal(a, b)
        for a, b in zip((*loaded.inputs, *loaded.outputs), (*check.inputs, *check.outputs), strict=True)
    )
