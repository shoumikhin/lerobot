# SPDX-License-Identifier: LicenseRef-G0.5-Community-1.0
# Copyright (c) 2026 Galaxea
# Modified for LeRobot in 2026.

"""The G0.5 export recipe on a tiny random G0.5 with its own word-level tokenizer, with the test backend."""

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("tokenizers")

from lerobot.bundle.manifest import NOISE  # noqa: E402
from lerobot.configs import PreTrainedConfig  # noqa: E402
from lerobot.export.recipe import (  # noqa: E402
    ChunkActions,
    action_pipelines,
    load_policy,
    run_chain,
)
from lerobot.policies.g05.export_g05 import G05ExportRecipe  # noqa: E402
from lerobot.utils.constants import ACTION  # noqa: E402
from tests.export.recipe_config import export_config  # noqa: E402
from tests.export.tiny_g05 import save_checkpoint  # noqa: E402
from tests.export.torch_backend import export_in_this_process  # noqa: E402

TASK = "pick up the cube"
STEPS = 3


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    folder = tmp_path_factory.mktemp("g05") / "checkpoint"
    save_checkpoint(folder, steps=STEPS)
    return folder


def recipe_config(checkpoint):
    """What `lerobot-export` hands the recipe, for a recipe built in this process."""
    policy = PreTrainedConfig.from_pretrained(checkpoint)
    return export_config(TASK, policy=policy)


def test_exports_a_prefix_a_step_per_timestep_and_the_actions(checkpoint, tmp_path):
    bundle = export_in_this_process(checkpoint, tmp_path / "bundle", f"--task={TASK}")
    manifest = bundle.manifest
    assert list(manifest.programs) == ["prefix", "step", "actions"]
    assert [run.program for run in manifest.runs] == ["prefix", *["step"] * STEPS, "actions"]
    assert manifest.runs[1].inputs[-2:] == [NOISE, "timestep_0"]
    assert manifest.task == TASK
    # The tiny checkpoint names no actions, as the released ones do.
    assert manifest.action_names is None


def test_each_program_holds_only_the_weights_it_runs(checkpoint):
    recipe = G05ExportRecipe.load(recipe_config(checkpoint))
    model = recipe.policy.backend.model
    weights = {p.data_ptr() for p in recipe.policy.parameters()}
    vision = {p.data_ptr() for p in model.vision_tower.parameters()}
    action_expert = {p.data_ptr() for p in model.action_expert.parameters()}
    for part in recipe.parts():
        program = torch.export.export(part.module, part.example_inputs, strict=False)
        tensors = [*program.state_dict.values(), *program.constants.values()]
        held = {t.data_ptr() for t in tensors if isinstance(t, torch.Tensor)} & weights
        assert held == {p.data_ptr() for p in part.module.parameters()}, part.name
        assert not (held & vision and held & action_expert), part.name


def test_tensorrt_may_split_the_prefix_and_step_builds(checkpoint):
    recipe = G05ExportRecipe.load(recipe_config(checkpoint))
    options = {part.name: part.compile_options for part in recipe.parts()}
    expected = {"executorch_tensorrt": {"enable_resource_partitioning": True}}
    assert options["prefix"] == options["step"] == expected


def test_the_checks_hold_every_played_step_before_the_gripper_snaps(checkpoint):
    recipe = G05ExportRecipe.load(recipe_config(checkpoint))
    for _ in recipe.parts():
        pass
    case = recipe.test_case()
    # The tiny checkpoint snaps its gripper to -1 or 1 for LIBERO, which the checks leave out.
    postprocess = action_pipelines(recipe.postprocessor)[-1]
    assert case.actions_mask is not None
    # Each step unnormalizes with statistics of its own, while the checks divide every step by one scale.
    chunk = torch.zeros(1, recipe.policy.config.chunk_size, 20)
    spread = (postprocess(chunk + 1) - postprocess(chunk))[0, : len(case.actions)]
    np.testing.assert_allclose(case.action_scale, spread.abs().min(0).values.numpy(), rtol=1e-6)


def test_actions_unnormalize_each_step_with_its_own_statistics(checkpoint):
    recipe = G05ExportRecipe.load(recipe_config(checkpoint))
    chunk = torch.randn(recipe.policy.config.chunk_size, 20, generator=torch.Generator().manual_seed(0))
    played = ChunkActions(recipe.postprocessor, recipe.policy.config.n_action_steps, 20)(chunk)
    # The same steps one at a time: the postprocessor counts them and gives each its own statistics.
    recipe.postprocessor.reset()
    expected = torch.cat([recipe.postprocessor(action[None]) for action in chunk[: len(played)]])
    torch.testing.assert_close(played, expected)


def test_relative_actions_start_from_the_state_of_the_frame(tmp_path):
    """The state they start from is the robot's, in the joint frame the checkpoint was trained in."""
    joints = {"joint_signs": (-1.0,) * 7, "joint_offsets": (0.5,) * 7}
    save_checkpoint(tmp_path / "checkpoint", steps=STEPS, use_relative_actions=True, **joints)
    recipe = G05ExportRecipe.load(recipe_config(tmp_path / "checkpoint"))
    programs = {
        part.name: torch.export.export(part.module, part.example_inputs, strict=False).module()
        for part in recipe.parts()
    }
    # Another frame than the one traced.
    frame, noise, plan = recipe.random_frame(), recipe.test_case().noise, recipe.plan()
    arrays = {**frame, NOISE: noise, **plan.constants}
    values = {name: torch.from_numpy(x) for name, x in arrays.items()}
    with torch.no_grad():
        run_chain(programs, plan.runs, values)
    np.testing.assert_allclose(values[ACTION], recipe._reference(frame, noise), rtol=0, atol=1e-5)


@pytest.mark.parametrize(
    "field, value",
    [
        ("action_head", "actioncodec"),
        ("runtime_system", "system2"),
    ],
)
def test_refuses_what_the_chain_does_not_run(checkpoint, field, value):
    cfg = recipe_config(checkpoint)
    policy, preprocessor, postprocessor = load_policy(cfg)
    setattr(policy.config, field, value)
    with pytest.raises(ValueError, match="G0.5 exports"):
        G05ExportRecipe(policy, preprocessor, postprocessor, cfg)
