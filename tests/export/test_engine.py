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

"""The engine that runs a bundle, on bundles of small modules run by the test runtime."""

import importlib
import json
import sys
import tomllib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.numpy import load_file, save_file
from torch import Tensor, nn

from lerobot.bundle import engine as engine_module
from lerobot.bundle.engine import BundleEngine
from lerobot.bundle.manifest import (
    MANIFEST,
    NOISE,
    TEST_CASE,
    Bundle,
    BundleManifest,
    ProgramFiles,
    ProgramRun,
)
from lerobot.bundle.runtime import RUNTIMES
from lerobot.utils.constants import ACTION, OBS_STATE
from tests.export.torch_backend import TorchProgram, make_bundle, record_places

FRAME = {OBS_STATE: np.array([1.0, 2.0, 3.0], np.float32)}
MODEL_RUN = {"program": "model", "inputs": [OBS_STATE], "outputs": [ACTION]}


class Chunk(nn.Module):
    """Three actions from a state: the state scaled by 1, 2 and 3."""

    def __init__(self):
        super().__init__()
        self.register_buffer("scale", torch.tensor([[1.0], [2.0], [3.0]]))

    def forward(self, state: Tensor) -> Tensor:
        return state[None] * self.scale


class NoisyChunk(Chunk):
    """The chunk of `Chunk`, plus the starting noise."""

    def forward(self, state: Tensor, noise: Tensor) -> Tensor:
        return super().forward(state) + noise


def _edit(bundle: Bundle, **changes) -> None:
    manifest = json.loads((bundle.path / MANIFEST).read_text())
    (bundle.path / MANIFEST).write_text(json.dumps({**manifest, **changes}))


def _edit_test_case(bundle: Bundle, **changes) -> None:
    case = load_file(bundle.path / TEST_CASE)
    save_file({**case, **changes}, bundle.path / TEST_CASE)


def _chunk_bundle(folder: Path) -> Bundle:
    return make_bundle(folder, Chunk(), FRAME)


def _noisy_bundle(folder: Path) -> Bundle:
    return make_bundle(folder, NoisyChunk(), FRAME, noise_shape=(3, 3))


def test_engine_plays_a_chunk_then_runs_again(tmp_path):
    engine = BundleEngine(_chunk_bundle(tmp_path / "bundle"))
    assert engine.chunk_length == 3
    actions = [engine.get_action({OBS_STATE: np.ones(3, np.float32)}) for _ in range(4)]
    np.testing.assert_array_equal(np.stack(actions), [[1, 1, 1], [2, 2, 2], [3, 3, 3], [1, 1, 1]])


def test_engine_measures_the_difference_in_normalized_action_units(tmp_path):
    bundle = make_bundle(tmp_path / "bundle", Chunk(), FRAME, expected_offset=1.0)
    _edit(bundle, action_scale=[100.0, 100.0, 100.0], tolerance=0.05)
    BundleEngine(Bundle.read(bundle.path))
    _edit(bundle, action_scale=[100.0, 100.0, 10.0])
    with pytest.raises(RuntimeError, match=r"does not reproduce its test case \(1.00e-01 > 0.05\)"):
        BundleEngine(Bundle.read(bundle.path))


class Gripper(nn.Module):
    """The actions of `Chunk`, the others scaled by `arm` and the last turned into -1 or 1 at 0 like a LIBERO
    gripper."""

    def __init__(self, arm: float = 1.0):
        super().__init__()
        self.chunk = Chunk()
        self.arm = arm

    def forward(self, state: Tensor) -> Tensor:
        actions = self.chunk(state)
        return torch.cat((actions[:, :-1] * self.arm, torch.sign(actions[:, -1:])), dim=-1)


# The gripper's continuous actions are 2e-5, 4e-5 and 6e-5: all within the bundle's tolerance of its threshold.
NEAR_THRESHOLD = {OBS_STATE: np.array([1.0, 2.0, 2e-5], np.float32)}


@pytest.mark.parametrize("compared", [False, True])
def test_engine_compares_a_thresholded_action_by_its_played_value_where_the_mask_says(tmp_path, compared):
    """Rounding alone can put an action near its threshold on either side, so the test case's mask leaves it out;
    where the mask compares it, a flip fails."""
    bundle = make_bundle(
        tmp_path / "bundle", Gripper(), NEAR_THRESHOLD, actions_mask=np.array([[True, True, compared]] * 3)
    )
    flipped = load_file(bundle.path / TEST_CASE)[ACTION]
    flipped[0, -1] *= -1
    _edit_test_case(bundle, **{ACTION: flipped})
    if compared:
        with pytest.raises(RuntimeError, match="does not reproduce its test case"):
            BundleEngine(Bundle.read(bundle.path))
    else:
        BundleEngine(Bundle.read(bundle.path))


def test_engine_refuses_a_moved_arm_beside_a_masked_gripper(tmp_path):
    mask = np.array([[True, True, False]] * 3)
    bundle = make_bundle(tmp_path / "bundle", Gripper(), FRAME, actions_mask=mask)
    torch.export.save(
        torch.export.export(Gripper(arm=1.3), (torch.from_numpy(FRAME[OBS_STATE]),)),
        bundle.path / "model.pt2",
    )
    with pytest.raises(RuntimeError, match="does not reproduce its test case"):
        BundleEngine(Bundle.read(bundle.path))


@pytest.mark.parametrize(
    ("expected", "error"),
    [
        # Every action is 0, so one expected action broadcast against the three would match them.
        (np.zeros((1, 3), np.float32), r"shaped \(3, 3\), but its test case expects \(1, 3\)"),
        (np.full((3, 3), np.nan, np.float32), r"does not reproduce its test case \(nan"),
    ],
)
def test_engine_refuses_a_test_case_that_no_program_can_pass(tmp_path, expected, error):
    bundle = _chunk_bundle(tmp_path / "bundle")
    _edit_test_case(bundle, **{OBS_STATE: np.zeros(3, np.float32), ACTION: expected})
    with pytest.raises(RuntimeError, match=error):
        BundleEngine(Bundle.read(bundle.path))


def test_the_bundle_check_names_a_folder_that_is_no_bundle(tmp_path, monkeypatch, capsys):
    from lerobot.scripts import lerobot_check_bundle

    monkeypatch.setattr(sys, "argv", ["lerobot-check-bundle", str(tmp_path)])
    with pytest.raises(SystemExit):
        lerobot_check_bundle.main()
    assert "is not a bundle: it has no export.json" in capsys.readouterr().err


def test_engine_feeds_the_test_case_noise_and_samples_its_own_after(tmp_path):
    bundle = _noisy_bundle(tmp_path / "bundle")
    engine = BundleEngine(bundle)
    first = np.stack([engine.get_action(FRAME) for _ in range(3)])
    second = np.stack([engine.get_action(FRAME) for _ in range(3)])
    assert not np.array_equal(first, second)
    _edit_test_case(bundle, **{NOISE: np.zeros((3, 3), np.float32)})
    with pytest.raises(RuntimeError, match="does not reproduce its test case"):
        BundleEngine(bundle)


class DrawNoise(nn.Module):
    def forward(self) -> Tensor:
        return torch.randn(3, 3)


def _draw_noise_in_a_run(bundle: Bundle, draw: nn.Module, inputs: tuple[str, ...] = ()) -> None:
    """Make the bundle draw its noise with `draw` in a run of its own, as a bundle on a CUDA device does."""
    torch.export.save(torch.export.export(draw, ()), bundle.path / "noise.pt2")
    manifest = json.loads((bundle.path / MANIFEST).read_text())
    _edit(
        bundle,
        programs={**manifest["programs"], NOISE: {"file": "noise.pt2", "data": None}},
        runs=[
            {"program": NOISE, "inputs": list(inputs), "outputs": [NOISE]},
            *manifest["runs"],
        ],
    )


def test_engine_runs_the_noise_draw_and_checks_with_the_recorded_noise(tmp_path, monkeypatch):
    """A bundle on a CUDA device draws its noise in a run: a chunk then copies only the frame."""
    bundle = _noisy_bundle(tmp_path / "bundle")
    _draw_noise_in_a_run(bundle, DrawNoise())
    placed = record_places(monkeypatch)
    # The check passes only with the test case's noise, so the draw did not run for it.
    engine = BundleEngine(Bundle.read(bundle.path))
    loaded = len(placed)
    first = np.stack([engine.get_action(FRAME) for _ in range(3)])
    second = np.stack([engine.get_action(FRAME) for _ in range(3)])
    assert not np.array_equal(first, second)
    assert placed[loaded:] == [(3,)] * 2


class ShiftedNoise(nn.Module):
    def forward(self) -> Tensor:
        return torch.randn(3, 3) + 4


class SpikedNoise(nn.Module):
    """Sums to 0, with one value 9 above it and one 9 below."""

    def forward(self) -> Tensor:
        return torch.tensor([[9.0, -9.0, 0.5], [0.1, -0.2, 0.3], [-0.4, 0.6, -0.9]])


class NaNNoise(nn.Module):
    def forward(self) -> Tensor:
        return torch.cat([torch.randn(8), torch.full((1,), float("nan"))]).reshape(3, 3)


class WideNoise(nn.Module):
    def forward(self) -> Tensor:
        return torch.randn(3, 4)


class DoubleNoise(nn.Module):
    def forward(self) -> Tensor:
        return torch.randn(3, 3, dtype=torch.float64)


class FoldedNoise(nn.Module):
    """Values a standard normal can give, the same each time, as a compiler that folds the draw leaves it."""

    def forward(self) -> Tensor:
        return torch.tensor([[0.5, -1.2, 0.3], [1.1, -0.4, 0.8], [-0.7, 0.2, -1.5]])


def test_engine_refuses_a_noise_draw_that_gives_the_same_noise_each_time(tmp_path):
    bundle = _noisy_bundle(tmp_path / "bundle")
    _draw_noise_in_a_run(bundle, FoldedNoise())
    with pytest.raises(RuntimeError, match="gives the same noise each time"):
        BundleEngine(Bundle.read(bundle.path))


@pytest.mark.parametrize("draw", [ShiftedNoise, SpikedNoise, NaNNoise, WideNoise, DoubleNoise])
def test_engine_refuses_a_noise_draw_that_is_not_standard_normal_noise(tmp_path, draw):
    """The test case's noise stands in for the draw when the chunks replay, so the check runs it alone."""
    bundle = _noisy_bundle(tmp_path / "bundle")
    _draw_noise_in_a_run(bundle, draw())
    with pytest.raises(RuntimeError, match=r"not standard normal noise shaped \[3, 3\]"):
        BundleEngine(Bundle.read(bundle.path))


def test_engine_applies_the_runtime_options_of_its_bundle(tmp_path, monkeypatch):
    applied = []
    monkeypatch.setitem(RUNTIMES, "torch_test", replace(RUNTIMES["torch_test"], configure=applied.append))
    bundle = _chunk_bundle(tmp_path / "bundle")
    options = {"TestBackend": {"shared": True, "level": "3"}}
    _edit(bundle, runtime_options=options)
    BundleEngine(Bundle.read(bundle.path))
    assert applied == [options]


def test_engine_loads_the_data_file_a_program_names(tmp_path):
    bundle = make_bundle(tmp_path / "bundle", Chunk(), FRAME, data="model.data")
    BundleEngine(bundle)
    (bundle.path / "model.data").unlink()
    with pytest.raises(FileNotFoundError, match="model.data"):
        BundleEngine(bundle)


def test_engine_runs_only_the_task_it_was_exported_for(tmp_path):
    bundle = make_bundle(tmp_path / "bundle", Chunk(), FRAME, task="pick")
    with pytest.raises(ValueError, match="runs only the task"):
        BundleEngine(bundle, task="place")
    assert BundleEngine(bundle).task == "pick"


@pytest.mark.parametrize(
    ("action_names", "rename_map", "shapes", "names", "error"),
    [
        (None, {}, {OBS_STATE: (4,)}, ["a", "b", "c"], r"\(3,\) \(the robot gives \(4,\)\)\.$"),
        (
            None,
            {},
            {"observation.joints": (3,)},
            ["a", "b", "c"],
            r"gives None\)\. The robot gives \['observation.joints'\]\. Use --rename_map",
        ),
        (None, {}, {OBS_STATE: (3,)}, ["a", "b"], "3 action components"),
        (["a", "b", "c"], {}, {OBS_STATE: (3,)}, ["c", "b", "a"], r"the actions \['a', 'b', 'c'\]"),
        (None, {"a": OBS_STATE}, {"a": (3,), OBS_STATE: (3,)}, ["a", "b", "c"], "several of the robot's"),
    ],
)
def test_engine_refuses_a_robot_that_does_not_match(tmp_path, action_names, rename_map, shapes, names, error):
    bundle = make_bundle(tmp_path / "bundle", Chunk(), FRAME, action_names=action_names)
    engine = BundleEngine(bundle, rename_map=rename_map)
    with pytest.raises(ValueError, match=error):
        engine.check_robot(shapes, names)


def test_engine_renames_the_robot_frame_for_the_check_and_the_run(tmp_path):
    bundle = make_bundle(tmp_path / "bundle", Chunk(), FRAME, action_names=["a.pos", "b.pos", "c.pos"])
    engine = BundleEngine(bundle, rename_map={"observation.joints": OBS_STATE})
    engine.check_robot({"observation.joints": (3,)}, ["a.pos", "b.pos", "c.pos"])
    engine.check_frame({"observation.joints": np.ones(3, np.float32)})
    np.testing.assert_array_equal(
        engine.get_action({"observation.joints": np.ones(3, np.float32)}), [1, 1, 1]
    )


class Scale(nn.Module):
    def forward(self, x: Tensor, factor: Tensor) -> Tensor:
        return x * factor


def _repeat_bundle(folder: Path, chunk_inputs=("scaled", "factor_1")) -> Bundle:
    """`Chunk`, then one `Scale` program run twice with factors from the constants."""
    bundle = _chunk_bundle(folder)
    torch.export.save(
        torch.export.export(Scale(), (torch.ones(3, 3), torch.ones(1))), bundle.path / "scale.pt2"
    )
    save_file(
        {"factor_0": np.array([2.0], np.float32), "factor_1": np.array([0.5], np.float32)},
        bundle.path / "constants.safetensors",
    )
    runs = [
        {"program": "model", "inputs": [OBS_STATE], "outputs": ["chunk"]},
        {"program": "scale", "inputs": ["chunk", "factor_0"], "outputs": ["scaled"]},
        {"program": "scale", "inputs": list(chunk_inputs), "outputs": [ACTION]},
    ]
    programs = {"model": {"file": "model.pt2", "data": None}, "scale": {"file": "scale.pt2", "data": None}}
    _edit(bundle, programs=programs, runs=runs)
    return Bundle.read(bundle.path)


def test_engine_runs_a_program_several_times_with_constants(tmp_path, monkeypatch):
    loads = []
    init = TorchProgram.__init__
    monkeypatch.setattr(
        TorchProgram,
        "__init__",
        lambda self, path, data=None: loads.append(path.name) or init(self, path, data),
    )
    engine = BundleEngine(_repeat_bundle(tmp_path / "bundle"))
    assert loads == ["model.pt2", "scale.pt2"]
    np.testing.assert_array_equal(engine.get_action({OBS_STATE: np.ones(3, np.float32)}), [1, 1, 1])


def test_engine_copies_a_constant_two_runs_read_once(tmp_path, monkeypatch):
    """The second run gets what was placed for the first, so a weight several runs read is in memory once."""
    bundle = _repeat_bundle(tmp_path / "bundle", chunk_inputs=("scaled", "factor_0"))
    save_file({"factor_0": np.array([1.0], np.float32)}, bundle.path / "constants.safetensors")
    given = []
    place = TorchProgram.place
    monkeypatch.setattr(
        TorchProgram,
        "place",
        lambda self, index, value: given.append((index, type(value))) or place(self, index, value),
    )
    BundleEngine(Bundle.read(bundle.path))
    # Index 1 of the scale program is the factor; index 0 of the model program is the state of each chunk.
    assert [kind for index, kind in given if index == 1] == [np.ndarray, Tensor]


def test_engine_reads_each_constant_from_its_file_only_to_place_it(tmp_path, monkeypatch):
    """A constant no run reads is never read, and one that two runs read is read once."""
    bundle = _repeat_bundle(tmp_path / "bundle", chunk_inputs=("scaled", "factor_0"))
    save_file(
        {"factor_0": np.array([1.0], np.float32), "unread": np.zeros(4, np.float32)},
        bundle.path / "constants.safetensors",
    )
    reads = []
    get = engine_module._Constants.__getitem__
    monkeypatch.setattr(
        engine_module._Constants, "__getitem__", lambda self, name: reads.append(name) or get(self, name)
    )
    BundleEngine(Bundle.read(bundle.path))
    assert reads == ["factor_0"]


def test_engine_places_the_constants_at_load_and_a_frame_value_once_per_chunk(tmp_path, monkeypatch):
    """Two runs read the state; the engine copies it once per chunk."""
    bundle = _repeat_bundle(tmp_path / "bundle")
    torch.export.save(
        torch.export.export(Scale(), (torch.ones(3, 3), torch.ones(3))), bundle.path / "scale_state.pt2"
    )
    runs = [
        {"program": "model", "inputs": [OBS_STATE], "outputs": ["chunk"]},
        {"program": "scale", "inputs": ["chunk", "factor_0"], "outputs": ["scaled"]},
        {"program": "by_state", "inputs": ["scaled", OBS_STATE], "outputs": [ACTION]},
    ]
    programs = {
        "model": {"file": "model.pt2", "data": None},
        "scale": {"file": "scale.pt2", "data": None},
        "by_state": {"file": "scale_state.pt2", "data": None},
    }
    _edit(bundle, programs=programs, runs=runs)
    state = FRAME[OBS_STATE]
    _edit_test_case(bundle, **{ACTION: 2 * np.outer([1.0, 2.0, 3.0], state) * state})
    placed = record_places(monkeypatch)
    engine = BundleEngine(Bundle.read(bundle.path))
    for _ in range(2):
        engine.reset()
        engine.get_action(dict(FRAME))
    # The one constant a run reads, at load; then the state once for the load check and once per chunk.
    assert placed == [(1,), (3,), (3,), (3,)]


def test_engine_refuses_a_live_chunk_of_the_wrong_width(tmp_path, monkeypatch):
    engine = BundleEngine(_chunk_bundle(tmp_path / "bundle"))
    program = engine._chunk_runs[-1][-1][1]
    monkeypatch.setattr(program, "to_numpy", lambda value: np.ones((3, 2), np.float32))
    with pytest.raises(RuntimeError, match=r"shaped \(3, 2\), not \[execution_steps, 3\]"):
        engine.get_action(FRAME)


class History(nn.Module):
    """The chunk is the program's history of the state: one action per state it remembers, oldest first."""

    def forward(self, states: Tensor) -> Tensor:
        return states * 1


# Two ticks, fewer than the three states the program remembers, so the check replays the first-frame fill too.
TICKS = {OBS_STATE: np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]], np.float32)}


def _states(*values: float) -> list[np.ndarray]:
    return [np.full(3, value, np.float32) for value in values]


def _history_bundle(folder: Path, size: int = 3) -> Bundle:
    return make_bundle(folder, History(), TICKS, history={OBS_STATE: size})


def test_engine_gives_the_programs_the_frames_of_past_ticks_until_a_reset(tmp_path):
    engine = BundleEngine(_history_bundle(tmp_path / "bundle"))
    engine.check_robot({OBS_STATE: (3,)}, ["a", "b", "c"])
    actions = [engine.get_action({OBS_STATE: state}) for state in _states(10, 11, 12, 13, 14, 15, 16)]
    # A chunk at tick 0, from the first state repeated, and at tick 3, from the states of ticks 1 to 3.
    np.testing.assert_array_equal(np.stack(actions), _states(10, 10, 10, 11, 12, 13, 14))
    engine.reset()
    actions = [engine.get_action({OBS_STATE: state}) for state in _states(20, 21, 22)]
    np.testing.assert_array_equal(np.stack(actions), _states(20, 20, 20))


def test_engine_keeps_a_copy_of_each_past_frame(tmp_path):
    engine = BundleEngine(_history_bundle(tmp_path / "bundle", size=2))
    state = np.full(3, 10.0, np.float32)
    for value in (10.0, 11.0, 12.0):
        state[:] = value
        action = engine.get_action({OBS_STATE: state})
    np.testing.assert_array_equal(action, [11.0, 11.0, 11.0])


class Begin(nn.Module):
    """The first chunk after a reset: one action, the state plus its noise, which starts the total."""

    def forward(self, state: Tensor, noise: Tensor) -> tuple[Tensor, Tensor]:
        total = state + noise
        return total[None], total


class Continue(nn.Module):
    """A later chunk: two actions, the total with the state and its noise added, then that plus one."""

    def forward(self, state: Tensor, noise: Tensor, total: Tensor) -> tuple[Tensor, Tensor]:
        total = total + state + noise
        return torch.stack([total, total + 1]), total


# Three chunks from a reset: one action at tick 0, then two at ticks 1 and 2, and two at ticks 3 and 4.
TICK_STATES = np.arange(15, dtype=np.float32).reshape(5, 3)
CHUNK_NOISE = np.random.default_rng(0).standard_normal((3, 3)).astype(np.float32)
BEGIN = ProgramRun("begin", [OBS_STATE, NOISE], [ACTION, "total"])
CONTINUE = ProgramRun("continue", [OBS_STATE, NOISE, "total"], [ACTION, "total"])


def _played(states: list[np.ndarray], noises: list[np.ndarray]) -> np.ndarray:
    """The actions `Begin` then `Continue` play at each of `states`, each chunk reading the next of `noises`."""
    actions: list[np.ndarray] = []
    total = None
    noises = iter(noises)
    for tick, state in enumerate(states):
        if tick == len(actions):
            noise = next(noises)
            total = state + noise if total is None else total + state + noise
            actions += [total] if tick == 0 else [total, total + 1]
    return np.stack(actions[: len(states)])


def _first_runs_bundle(folder, expected: np.ndarray | None = None, noise: np.ndarray = CHUNK_NOISE) -> Bundle:
    """A bundle whose first chunk after a reset runs `Begin`, which writes the total `Continue` carries on."""
    folder.mkdir(parents=True)
    torch.export.save(torch.export.export(Begin(), (torch.ones(3), torch.ones(3))), folder / "begin.pt2")
    inputs = (torch.ones(3), torch.ones(3), torch.ones(3))
    torch.export.save(torch.export.export(Continue(), inputs), folder / "continue.pt2")
    actions = _played(list(TICK_STATES), list(CHUNK_NOISE)) if expected is None else expected
    save_file({OBS_STATE: TICK_STATES, NOISE: noise, ACTION: actions}, folder / TEST_CASE)
    # `Continue` reads the total that the chunk before wrote, not the constant of that name.
    save_file({"total": np.full(3, 100, np.float32)}, folder / "constants.safetensors")
    manifest = BundleManifest(
        backend="torch_test",
        runtime="torch_test",
        runtime_imports=["tests.export.torch_backend"],
        programs={"begin": ProgramFiles("begin.pt2"), "continue": ProgramFiles("continue.pt2")},
        runs=[CONTINUE],
        first_runs=[[BEGIN]],
        carry=["total"],
        noise_shape=[3],
        action_scale=[1.0] * 3,
        tolerance=1e-4,
    )
    Bundle(folder, manifest).write()
    return Bundle.read(folder)


def test_engine_runs_the_first_chunks_after_a_reset_with_their_own_runs(tmp_path):
    engine = BundleEngine(_first_runs_bundle(tmp_path / "bundle"))
    # The chunks after the first one, not the 5 ticks of the test case.
    assert engine.chunk_length == 2
    states = _states(10, 20, 30, 40, 50, 60)
    np.random.seed(0)
    actions = [engine.get_action({OBS_STATE: state}) for state in states[:4]]
    engine.reset()
    actions += [engine.get_action({OBS_STATE: state}) for state in states[4:]]
    draws = np.random.RandomState(0)
    noises = [draws.standard_normal(3).astype(np.float32) for _ in range(5)]
    # Three chunks, then from the reset `Begin` again, which reads no total left from before.
    expected = [*_played(states[:4], noises[:3]), *_played(states[4:], noises[3:])]
    np.testing.assert_allclose(np.stack(actions), expected, rtol=1e-6)


def test_engine_checks_the_action_of_every_tick_of_its_test_case(tmp_path):
    expected = _played(list(TICK_STATES), list(CHUNK_NOISE))
    # Only the first chunk's action is wrong.
    expected[0] += 1.0
    with pytest.raises(RuntimeError, match="does not reproduce its test case"):
        BundleEngine(_first_runs_bundle(tmp_path / "bundle", expected=expected))


def test_engine_refuses_a_test_case_that_plays_only_the_first_chunks(tmp_path):
    bundle = _first_runs_bundle(tmp_path / "bundle")
    # One tick plays only the first chunk, so the check would never run `Continue`.
    actions = _played([TICK_STATES[0]], [CHUNK_NOISE[0]])
    _edit_test_case(bundle, **{OBS_STATE: TICK_STATES[:1], NOISE: CHUNK_NOISE[:1], ACTION: actions})
    with pytest.raises(RuntimeError, match="plays 1 chunks, all of them first runs"):
        BundleEngine(bundle)


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"format_version": 2}, "format version 2.*Upgrade LeRobot"),
        ({"format_version": 0}, "format version 0.*Export the policy again"),
        # A key it does not know, or a value it cannot read, is named with its place.
        ({"steps": ["model"]}, r"upgrade LeRobot.* `steps`"),
        ({"runs": [{**MODEL_RUN, "inputs": OBS_STATE}]}, r"upgrade LeRobot.* `runs\.0\.inputs`"),
        # Any program would pass its check with one of these.
        ({"tolerance": float("nan")}, "tolerance must be a finite number"),
        ({"tolerance": float("inf")}, "tolerance must be a finite number"),
        ({"action_scale": [float("inf"), 1.0, 1.0]}, "action scale must hold finite numbers above 0"),
        ({"action_scale": [-1.0, 1.0, 1.0]}, "action scale must hold finite numbers above 0"),
    ],
)
def test_bundle_refuses_a_manifest_it_cannot_run(tmp_path, change, error):
    bundle = _chunk_bundle(tmp_path / "bundle")
    _edit(bundle, **change)
    with pytest.raises(ValueError, match=error):
        Bundle.read(bundle.path)


def test_a_manifest_leaves_out_the_fields_at_their_default(tmp_path):
    # So a field a later version adds, which this one refuses, stops it only for a bundle that sets the field.
    bundle = _chunk_bundle(tmp_path / "bundle")
    data = json.loads((bundle.path / MANIFEST).read_text())
    assert {"runtime_options", "first_runs", "target", "history", "carry"}.isdisjoint(data)
    assert "data" not in data["programs"]["model"]
    assert data["format_version"] == 1
    assert BundleManifest.from_dict(data) == bundle.manifest


def test_lerobot_check_bundle_is_the_installed_command():
    from lerobot.scripts import lerobot_check_bundle

    scripts = tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text())["project"]["scripts"]
    module, _, name = scripts["lerobot-check-bundle"].partition(":")
    assert getattr(importlib.import_module(module), name) is lerobot_check_bundle.main
