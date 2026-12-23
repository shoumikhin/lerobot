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

"""The Cosmos3 export recipe on a tiny random Cosmos3 Edge with its own word-level tokenizer, with the test backend."""

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("diffusers")
pytest.importorskip("tokenizers")

from diffusers import UniPCMultistepScheduler  # noqa: E402

from lerobot.bundle.manifest import NOISE  # noqa: E402
from lerobot.configs import PreTrainedConfig  # noqa: E402
from lerobot.export.recipe import load_policy  # noqa: E402
from lerobot.policies import get_export_recipe_class  # noqa: E402
from lerobot.policies.cosmos3.configuration_cosmos3 import Cosmos3EdgeConfig, Cosmos3NanoConfig  # noqa: E402
from lerobot.policies.cosmos3.export_cosmos3 import Cosmos3ExportRecipe, solver_coefficients  # noqa: E402
from tests.export.recipe_config import export_config  # noqa: E402
from tests.export.tiny_cosmos3 import IMAGES, save_checkpoint  # noqa: E402
from tests.export.torch_backend import export_in_this_process  # noqa: E402

TASK = "pick up the cube"


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    folder = tmp_path_factory.mktemp("cosmos3") / "checkpoint"
    save_checkpoint(folder)
    return folder


def recipe_config(checkpoint):
    """What `lerobot-export` hands the recipe, for a recipe built in this process."""
    policy = PreTrainedConfig.from_pretrained(checkpoint)
    return export_config(TASK, policy=policy)


def unipc() -> UniPCMultistepScheduler:
    """A flow UniPC scheduler of 6 steps, set up the way Cosmos3 sets up its own."""
    scheduler = UniPCMultistepScheduler(
        prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=1.0
    )
    sigmas = np.linspace(0.999, 0.0, 7)[:-1]
    scheduler.set_timesteps(sigmas=5 * sigmas / (1 + 4 * sigmas))
    return scheduler


@pytest.mark.parametrize("config_class", [Cosmos3EdgeConfig, Cosmos3NanoConfig])
def test_both_policy_types_have_the_recipe(config_class):
    assert get_export_recipe_class(config_class()) is Cosmos3ExportRecipe


@pytest.mark.parametrize("steps", [1, 3])
def test_exports_an_encoder_a_step_per_timestep_and_the_actions(steps, tmp_path):
    save_checkpoint(tmp_path / "checkpoint", steps=steps)
    bundle = export_in_this_process(tmp_path / "checkpoint", tmp_path / "bundle", f"--task={TASK}")
    manifest = bundle.manifest
    assert list(manifest.programs) == ["encode", "step", "actions"]
    assert [run.program for run in manifest.runs] == ["encode", *["step"] * steps, "actions"]
    assert manifest.runs[0].inputs[-1] == NOISE
    # Each step reads the solver's history that the one before wrote.
    assert all(run.inputs[1:-2] == run.outputs[1:] for run in manifest.runs[1:-1])


def test_the_test_case_skips_a_frame_where_other_image_levels_move_the_actions(checkpoint, monkeypatch):
    reference, images = Cosmos3ExportRecipe._reference, []

    def unsteady_on_the_first_frame(self, frame, *args):
        images.append(np.stack([frame[name] for name in IMAGES]).astype(int))
        levels = np.abs(images[-1] - images[0]).max(axis=(1, 2, 3))
        return reference(self, frame, *args) + (levels == 1).all()

    monkeypatch.setattr(Cosmos3ExportRecipe, "_reference", unsteady_on_the_first_frame)
    case = Cosmos3ExportRecipe.load(recipe_config(checkpoint)).test_case()
    assert not np.array_equal(case.frame[IMAGES[0]], images[0][0])


def test_each_program_holds_only_the_weights_it_runs(checkpoint):
    recipe = Cosmos3ExportRecipe.load(recipe_config(checkpoint))
    weights = {p.data_ptr() for p in recipe.policy.parameters()}
    decoder = {p.data_ptr() for p in recipe.policy.model.network.vae.decoder.parameters()}
    for part in recipe.parts():
        program = torch.export.export(part.module, part.example_inputs, strict=False)
        tensors = [*program.state_dict.values(), *program.constants.values()]
        held = {t.data_ptr() for t in tensors if isinstance(t, torch.Tensor)} & weights
        assert held == {p.data_ptr() for p in part.module.parameters()}, part.name
        # The video is never decoded.
        assert not held & decoder, part.name


@pytest.mark.parametrize("tolerance", [None, 0.1])
def test_refuses_parts_that_compute_other_actions_than_the_policy(checkpoint, monkeypatch, tolerance):
    cfg = recipe_config(checkpoint)
    cfg.tolerance = tolerance
    recipe = Cosmos3ExportRecipe.load(cfg)
    policy_class = type(recipe.policy)
    predict = policy_class.predict_action_chunk
    monkeypatch.setattr(
        policy_class, "predict_action_chunk", lambda *args, **kwargs: predict(*args, **kwargs) + 1e-4
    )
    # Only the compiled bundle allows for the canvas's rounding and for --tolerance: 1e-4 is under both.
    with pytest.raises(ValueError, match="program computes actions"):
        list(recipe.parts())


def test_the_measured_matrices_replay_the_scheduler_with_its_history():
    timesteps, matrices = solver_coefficients(unipc())
    scheduler = unipc()
    assert [float(t) for t in timesteps] == [float(t) for t in scheduler.timesteps]
    generator = torch.Generator().manual_seed(2)
    state = expected = torch.randn(1, 8, generator=generator, dtype=torch.float64)
    history = [torch.zeros_like(state)] * (scheduler.config.solver_order + 1)
    for timestep, matrix in zip(scheduler.timesteps, matrices, strict=True):
        velocity = torch.randn(state.shape, generator=generator, dtype=torch.float64)
        expected = scheduler.step(velocity, timestep, expected).prev_sample
        state, *history = matrix @ torch.cat([state, velocity, *history])
        state, history = state[None], [h[None] for h in history]
        torch.testing.assert_close(state, expected, rtol=1e-12, atol=1e-12)


def test_refuses_classifier_free_guidance(checkpoint):
    cfg = recipe_config(checkpoint)
    policy, preprocessor, postprocessor = load_policy(cfg)
    policy.config.guidance_scale = 2.0
    with pytest.raises(ValueError, match="Cosmos3 exports"):
        Cosmos3ExportRecipe(policy, preprocessor, postprocessor, cfg)
