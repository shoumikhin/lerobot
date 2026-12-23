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

"""The GR00T N1.7 export recipe on a tiny random GR00T with its own tiny Qwen3-VL processor."""

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("diffusers")
pytest.importorskip("cv2", exc_type=ImportError)
# The policy check runs GR00T's own input step, which needs dm-tree from the groot extra.
pytest.importorskip("tree")

from lerobot.configs.types import FeatureType, PolicyFeature  # noqa: E402
from lerobot.export.configs import ExportConfig  # noqa: E402
from lerobot.policies import make_pre_post_processors  # noqa: E402
from lerobot.policies.groot.configuration_groot import GrootConfig  # noqa: E402
from lerobot.policies.groot.export_groot import GrootExportRecipe, image_stages  # noqa: E402
from lerobot.policies.groot.processor_groot import (  # noqa: E402
    GrootN17VLMEncodeStep,
    _transform_n1_7_image_for_vlm_albumentations,
    _transform_n1_7_image_for_vlm_torch,
)
from lerobot.utils.constants import ACTION, OBS_STATE  # noqa: E402
from tests.export.backends import needs_executorch  # noqa: E402
from tests.export.tiny_groot import MODES, TASK, save_checkpoint  # noqa: E402
from tests.export.torch_backend import TorchTestBackend  # noqa: E402


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_a_bfloat16_policy_under_bfloat16_autocast_on_a_gpu_exports(tmp_path):
    """On a GPU, autocast runs the policy's layer norm in float32, so its vision-language features stay float32
    and so do the noisy actions it holds in their dtype: the chain must not round each update to bfloat16."""

    class CudaTestBackend(TorchTestBackend):
        device = "cuda"

    checkpoint = save_checkpoint(
        tmp_path, "torchvision", dtype=torch.bfloat16, use_bf16=True, num_inference_timesteps=16
    )
    config = GrootConfig.from_pretrained(checkpoint)
    config.device = "cuda"
    # Measured on a GPU: 0 with float32 noisy actions, 2.9e-2 with every update rounded to bfloat16.
    recipe = GrootExportRecipe(
        ExportConfig(
            backend=CudaTestBackend(),
            policy=config,
            output_dir=tmp_path / "bundle",
            task=TASK,
            tolerance=1e-3,
        )
    )
    list(recipe.parts())
    recipe.test_case()


@pytest.mark.parametrize(
    ("mode", "tolerance", "checkpoint_args"),
    [
        # GR00T reads its last language layer before Qwen3-VL adds that layer's deepstack features.
        ("torchvision", None, {"select_layer": 2}),
        # The backbone keeps all 7 of its layers when select_layer is above that.
        ("torchvision", None, {"select_layer": 9}),
        # A DiT that cross-attends to the image and text tokens together.
        ("torchvision", None, {"alternate_vl_dit": False}),
        # Without autocast, the parts feed the policy's bfloat16 layers bfloat16 values, as its own forward does. Its
        # noisy actions are bfloat16 too, rounded at every one of 16 denoising steps, as the chain rounds them.
        ("albumentations", 1e-2, {"dtype": torch.bfloat16, "num_inference_timesteps": 16}),
        # The default, bfloat16 autocast over float32 weights, as the policy's own forward runs them.
        ("albumentations", 1e-4, {"use_bf16": True}),
    ],
)
def test_the_parts_compute_the_actions_of_the_policy(tmp_path, caplog, mode, tolerance, checkpoint_args):
    checkpoint = save_checkpoint(tmp_path, mode, **checkpoint_args)
    config = GrootConfig.from_pretrained(checkpoint)
    recipe = GrootExportRecipe(_export_config(config, tmp_path, tolerance=tolerance))
    list(recipe.parts())
    with caplog.at_level("INFO"):
        recipe.test_case()
    assert "The parts against the whole policy" in caplog.text


def test_the_tiny_checkpoint_does_not_depend_on_the_random_state(tmp_path):
    """So a test's result does not depend on the tests that ran before it."""
    from safetensors.torch import load_file

    weights = []
    for seed in (101, 202):
        torch.manual_seed(seed)
        weights.append(load_file(save_checkpoint(tmp_path / str(seed), "torchvision") / "model.safetensors"))
    assert weights[0].keys() == weights[1].keys()
    assert all(torch.equal(weights[0][name], weights[1][name]) for name in weights[0])


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    return save_checkpoint(tmp_path_factory.mktemp("groot"), "torchvision")


def test_the_parts_read_the_commit_the_export_started_from(checkpoint, tmp_path, monkeypatch):
    """Each part reads the checkpoint again, so a branch that moves during the export must not mix two
    versions."""
    import shutil

    from huggingface_hub import constants
    from safetensors.torch import load_file, save_file

    from lerobot.policies.groot.export_groot import ACTION_HEAD

    repo = tmp_path / "hub" / "models--user--tiny-groot"
    first, second = "1" * 40, "2" * 40
    for commit in (first, second):
        shutil.copytree(checkpoint, repo / "snapshots" / commit)
    weights = load_file(checkpoint / "model.safetensors")
    save_file({name: w + 1 for name, w in weights.items()}, repo / "snapshots" / second / "model.safetensors")
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(first)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    config = GrootConfig.from_pretrained(checkpoint)
    config.pretrained_path = "user/tiny-groot"
    recipe = GrootExportRecipe(_export_config(config, tmp_path))
    (repo / "refs" / "main").write_text(second)
    decoder = recipe._load_modules(f"{ACTION_HEAD}.action_decoder")._groot_model.action_head.action_decoder
    for name, value in decoder.named_parameters():
        assert torch.equal(value, weights[f"{ACTION_HEAD}.action_decoder.{name}"].to(value))


def test_the_task_padding_stays_out_of_the_action_heads_self_attention(checkpoint, tmp_path):
    """The action head's self-attention attends both ways, so only the prompt mask keeps the task's padding
    out of the features of the real tokens."""
    recipe = GrootExportRecipe(_export_config(GrootConfig.from_pretrained(checkpoint), tmp_path))
    part = next(p for p in recipe.parts() if p.name.startswith("language_model") and p.module.last)
    hidden, *inputs, task_length = part.example_inputs
    real = recipe._prompt["head"] + int(task_length)
    assert real < hidden.shape[1]
    padded = hidden.clone()
    padded[:, real:] = 10 * torch.randn_like(padded[:, real:])
    with torch.no_grad():
        features, _ = part.module(hidden, *inputs, task_length)
        with_other_padding, _ = part.module(padded, *inputs, task_length)
    torch.testing.assert_close(with_other_padding[:, :real], features[:, :real], rtol=0, atol=1e-6)


@pytest.mark.parametrize(
    "policy, processor, export_args, error",
    [
        ({"num_inference_timesteps": 0}, {}, {}, "at least one step"),
        (
            {"input_features": {OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(9,))}},
            {},
            {},
            "State dimension 9 exceeds max_state_dim 8",
        ),
        ({}, {"groot_n1_7_pack_inputs_v1": {"video_horizon": 2}}, {}, "not a video history"),
        (
            {},
            {"groot_n1_7_vlm_encode_v1": {"image_target_size": [20, 20]}},
            {},
            "only the first resize.*each side a multiple of 8",
        ),
        ({}, {}, {"max_task_tokens": 3}, "more than the 3 tokens of --max_task_tokens"),
    ],
)
def test_export_refuses_what_it_does_not_reproduce(
    checkpoint, tmp_path, policy, processor, export_args, error
):
    config = _with_saved_processor(checkpoint, tmp_path, processor, policy)
    with pytest.raises(ValueError, match=error):
        GrootExportRecipe(_export_config(config, tmp_path, **export_args))


def test_the_image_check_on_the_cpu_passes_where_the_8_bit_kernel_differs(checkpoint, tmp_path):
    """torchvision's 8-bit CPU kernel moves this letterbox's test frame 4 levels from the program, which
    reproduces its float32 resize, as on a GPU."""
    letterbox = {"image_target_size": [24, 24], "shortest_image_edge": 28, "letter_box_transform": True}
    letterbox |= {"image_crop_size": None, "crop_fraction": None}
    camera = PolicyFeature(type=FeatureType.VISUAL, shape=(3, 30, 20))
    cameras = dict.fromkeys(MODES["torchvision"][1], camera)
    config = _with_saved_processor(
        checkpoint, tmp_path, {"groot_n1_7_vlm_encode_v1": letterbox}, {"input_features": cameras}
    )
    GrootExportRecipe(_export_config(config, tmp_path))


def _with_saved_processor(checkpoint, tmp_path, processor, policy=None):
    """A copy of `checkpoint` whose saved preprocessor steps take `processor`'s settings: its config, with
    `policy`'s settings."""
    import json
    import shutil

    copied = shutil.copytree(checkpoint, tmp_path / "checkpoint")
    preprocessor_file = copied / "policy_preprocessor.json"
    saved = json.loads(preprocessor_file.read_text())
    for step in saved["steps"]:
        step["config"].update(processor.get(step["registry_name"], {}))
    preprocessor_file.write_text(json.dumps(saved))
    config = GrootConfig.from_pretrained(copied)
    for name, value in (policy or {}).items():
        value = {**config.input_features, **value} if name == "input_features" else value
        setattr(config, name, value)
    return config


def _export_config(config, tmp_path, **export_args):
    return ExportConfig(
        backend=TorchTestBackend(), policy=config, output_dir=tmp_path / "bundle", task=TASK, **export_args
    )


def test_export_refuses_parts_that_compute_other_actions_than_the_policy(checkpoint, tmp_path, monkeypatch):
    from lerobot.policies.groot.modeling_groot import GrootPolicy

    predict = GrootPolicy.predict_action_chunk
    monkeypatch.setattr(
        GrootPolicy, "predict_action_chunk", lambda *args, **kwargs: predict(*args, **kwargs) + 1.0
    )
    recipe = GrootExportRecipe(_export_config(GrootConfig.from_pretrained(checkpoint), tmp_path))
    list(recipe.parts())
    with pytest.raises(ValueError, match="compute other actions than GR00T's predict_action_chunk"):
        recipe.test_case()


# A rounding step of float32 is too small to find a tie. TF32 is TensorRT's default for a float32 policy.
@pytest.mark.parametrize("bfloat16", [True, False], ids=["bfloat16", "tf32"])
def test_the_test_case_skips_a_frame_where_rounding_moves_the_actions(
    checkpoint, tmp_path, monkeypatch, bfloat16
):
    """The parts' actions change where the state is within 0.02 of the first one drawn, without being equal: like a
    LIBERO gripper that closes right there."""
    from lerobot.policies.groot import export_groot

    draw, vision = GrootExportRecipe._draw, export_groot.GrootVision.forward
    drawn: list[torch.Tensor] = []

    def recorded(self):
        frame, noise = draw(self)
        drawn.append(torch.from_numpy(frame[OBS_STATE]))
        return frame, noise

    def tied(self, *frame):
        *embeddings, state = vision(self, *frame)
        near = any(x.shape == drawn[0].shape and torch.allclose(x, drawn[0], atol=0.02) for x in frame)
        moved = near and not any(torch.equal(x, drawn[0]) for x in frame)
        return (*embeddings, -state if moved else state)

    monkeypatch.setattr(GrootExportRecipe, "_draw", recorded)
    monkeypatch.setattr(export_groot.GrootVision, "forward", tied)
    config = GrootConfig.from_pretrained(checkpoint)
    config.use_bf16 = bfloat16
    export_config = _export_config(config, tmp_path)
    export_config.backend.tf32 = not bfloat16
    recipe = GrootExportRecipe.load(export_config)
    states = [torch.from_numpy(frame[OBS_STATE]) for frame, _ in recipe._draws]
    assert len(states) == 2 and not any(torch.equal(state, drawn[0]) for state in states)


def test_the_test_states_span_the_range_the_policy_normalizes(checkpoint, tmp_path):
    recipe = GrootExportRecipe(_export_config(GrootConfig.from_pretrained(checkpoint), tmp_path))
    states = np.concatenate([frame[OBS_STATE] for frame, _ in recipe._draws])
    # The checkpoint's statistics go from -1 to 2. The 10 random states need not reach both ends.
    assert states.min() < 0 or states.max() > 1


def test_the_check_against_the_policy_reads_the_programs_pixels(checkpoint, tmp_path, monkeypatch):
    """The image check holds the program's resize to the processor's within a few levels. The check against the
    policy compares the parts with the policy on the program's pixels, so pixels that differ by resize rounding
    do not count against correct parts."""
    from lerobot.policies.groot import export_groot

    load = export_groot.load_policy

    def load_with_other_pixels(cfg):
        policy, preprocessor, postprocessor = load(cfg)

        def preprocess(observation):
            batch = preprocessor(observation)
            return {**batch, "pixel_values": batch["pixel_values"] + 0.1}

        return policy, preprocess, postprocessor

    monkeypatch.setattr(export_groot, "load_policy", load_with_other_pixels)
    recipe = GrootExportRecipe(_export_config(GrootConfig.from_pretrained(checkpoint), tmp_path))
    list(recipe.parts())
    recipe.test_case()


@pytest.mark.parametrize("formalize", [True, False])
def test_the_bundles_prompt_ops_give_the_processors_tokens(checkpoint, tmp_path, formalize):
    """The export checks its prompt ops against the processor on the known tasks and a few edge cases."""
    config = _with_saved_processor(
        checkpoint, tmp_path, {"groot_n1_7_pack_inputs_v1": {"formalize_language": formalize}}
    )
    recipe = GrootExportRecipe(_export_config(config, tmp_path))
    assert (["lower"] in recipe._prompt_ops) == formalize


def test_export_refuses_prompt_ops_that_give_other_tokens(checkpoint, tmp_path, monkeypatch):
    from lerobot.policies.groot import export_groot

    # The processor of this checkpoint lowers the task's case first.
    monkeypatch.setattr(
        export_groot, "_prompt_ops", lambda formalize: [["template", export_groot.TASK_TEMPLATE]]
    )
    with pytest.raises(ValueError, match=f"turns the task '{TASK}' into other tokens than the bundle's"):
        GrootExportRecipe(_export_config(GrootConfig.from_pretrained(checkpoint), tmp_path))


@pytest.mark.parametrize(
    "pixel_shift, state_shift, error",
    [
        (0.0, 1e-3, "state differs from the saved processor's by 0.001"),
        (0.0, float("nan"), "state differs from the saved processor's by nan"),
        (float("nan"), 0.0, "resized images differ from the saved processor's by nan levels"),
        # Dozens of levels, which a tolerance far above two would let through.
        (1.0, 0.0, r"resized images differ from the saved processor's by [\d.]+ levels, more than 2\.0"),
    ],
)
def test_export_refuses_images_or_a_state_the_saved_processor_does_not_make(
    checkpoint, tmp_path, monkeypatch, pixel_shift, state_shift, error
):
    from lerobot.policies.groot.export_groot import _ImagesAndState

    images_and_state = _ImagesAndState.forward

    def shifted(self, *frame):
        pixels, state = images_and_state(self, *frame)
        return pixels + pixel_shift, state + state_shift

    monkeypatch.setattr(_ImagesAndState, "forward", shifted)
    with pytest.raises(ValueError, match=error):
        GrootExportRecipe(_export_config(GrootConfig.from_pretrained(checkpoint), tmp_path))


def test_the_program_cuts_a_camera_to_its_levels_where_a_division_by_255_rounds_down(
    checkpoint, tmp_path, monkeypatch
):
    from lerobot.policies.groot import export_groot

    recipe = GrootExportRecipe(_export_config(GrootConfig.from_pretrained(checkpoint), tmp_path))
    frame = [torch.from_numpy(recipe._frame[name]) for name in recipe._images.frame_names]
    pixels, _ = recipe._images(*frame)
    to_input = export_groot.to_policy_input
    # A rounding step below each level, and most of the way to the next one.
    for change in (lambda x: torch.nextafter(x, torch.zeros(())), lambda x: x + 0.9 / 255):
        monkeypatch.setattr(
            export_groot,
            "to_policy_input",
            lambda x, visual, change=change: change(to_input(x, visual)) if visual else to_input(x, visual),
        )
        assert torch.equal(recipe._images(*frame)[0], pixels)


def test_a_subclass_sets_the_bfloat16_tolerance(checkpoint, tmp_path):
    class LooserRecipe(GrootExportRecipe):
        bfloat16_tolerance = 0.2

    config = GrootConfig.from_pretrained(checkpoint)
    config.use_bf16 = True
    assert LooserRecipe(_export_config(config, tmp_path)).tolerance == 0.2


JOINTS = "observation.joints"


def _dataset_that_names_the_state_joints(root):
    return _tiny_dataset(root, JOINTS)


def _tiny_dataset(root, state, depth=()):
    """The metadata of a dataset of the torchvision cameras, the state under the name `state`, and `tasks`.

    The cameras `depth` are marked as depth maps.
    """
    from lerobot.datasets import LeRobotDatasetMetadata
    from lerobot.datasets.io_utils import write_info

    image = {"dtype": "image", "names": ["height", "width", "channels"]}
    features = {
        **{
            name: {
                **image,
                "shape": (h, w, 1 if name in depth else c),
                "info": {"is_depth_map": name in depth},
            }
            for name, (c, h, w) in MODES["torchvision"][1].items()
        },
        state: {"dtype": "float32", "shape": (5,), "names": None},
        ACTION: {"dtype": "float32", "shape": (5,), "names": [f"joint_{i}" for i in range(5)]},
    }
    metadata = LeRobotDatasetMetadata.create(
        "user/tiny", fps=10, features=features, root=root, use_videos=False
    )
    metadata.save_episode_tasks([TASK])
    metadata.info.total_tasks = 1
    write_info(metadata.info, root)
    return metadata


def test_the_bundle_also_runs_the_known_tasks(checkpoint, tmp_path):
    cfg = _export_config(GrootConfig.from_pretrained(checkpoint), tmp_path, known_tasks=["open the drawer"])
    assert list(GrootExportRecipe(cfg)._prompt["known_tasks"]) == [TASK, "open the drawer"]


@pytest.mark.dataset
def test_export_refuses_a_camera_the_dataset_marks_as_a_depth_map(checkpoint, tmp_path):
    from lerobot.configs.default import DatasetConfig

    root = tmp_path / "dataset"
    camera = next(iter(MODES["torchvision"][1]))
    _tiny_dataset(root, OBS_STATE, depth=[camera])
    cfg = _export_config(GrootConfig.from_pretrained(checkpoint), tmp_path)
    cfg.dataset = DatasetConfig(repo_id="user/tiny", root=str(root))
    with pytest.raises(ValueError, match=rf"reads the depth maps \['{camera}'\]"):
        GrootExportRecipe(cfg)


@pytest.mark.dataset
def test_export_takes_a_depth_camera_the_checkpoint_does_not_read(checkpoint, tmp_path):
    from lerobot.configs.default import DatasetConfig

    root = tmp_path / "dataset"
    _tiny_dataset(root, OBS_STATE, depth=["observation.images.wrist"])
    pack = {"groot_n1_7_pack_inputs_v1": {"video_modality_keys": ["front"]}}
    cfg = _export_config(_with_saved_processor(checkpoint, tmp_path, pack), tmp_path)
    cfg.dataset = DatasetConfig(repo_id="user/tiny", root=str(root))
    assert "observation.images.wrist" not in GrootExportRecipe(cfg)._frame


@pytest.mark.dataset
def test_export_refuses_a_dataset_without_the_state(checkpoint, tmp_path):
    """The checkpoint's preprocessor saved no rename from the dataset's `observation.joints`."""
    from lerobot.configs.default import DatasetConfig

    root = tmp_path / "dataset"
    _dataset_that_names_the_state_joints(root)
    cfg = _export_config(GrootConfig.from_pretrained(checkpoint), tmp_path)
    cfg.dataset = DatasetConfig(repo_id="user/tiny", root=str(root))
    with pytest.raises(
        ValueError, match=r"The dataset gives nothing the policy reads as \['observation.state'\]"
    ):
        GrootExportRecipe(cfg)


@pytest.mark.dataset
def test_export_takes_the_state_under_the_name_the_saved_preprocessor_renames(tmp_path, caplog):
    """The dataset names the state `observation.joints`, which the checkpoint's preprocessor renames."""
    from lerobot.configs.default import DatasetConfig
    from lerobot.processor import RenameObservationsProcessorStep

    root = tmp_path / "dataset"
    metadata = _dataset_that_names_the_state_joints(root)
    # With relative actions, the actions part reads the state too.
    checkpoint = save_checkpoint(tmp_path, "torchvision", dataset_meta=metadata, use_relative_actions=True)
    config = GrootConfig.from_pretrained(checkpoint)
    preprocessor, _ = make_pre_post_processors(config, checkpoint)
    preprocessor.steps.insert(0, RenameObservationsProcessorStep(rename_map={JOINTS: OBS_STATE}))
    preprocessor.save_pretrained(checkpoint)
    cfg = _export_config(config, tmp_path, tolerance=1e-4)
    cfg.dataset = DatasetConfig(repo_id="user/tiny", root=str(root))
    recipe = GrootExportRecipe(cfg)
    parts = list(recipe.parts())
    with caplog.at_level("INFO"):
        recipe.test_case()
    assert "The parts against the whole policy" in caplog.text
    assert [part.name for part in parts if JOINTS in part.inputs] == ["vision", "actions"]
    assert not any(OBS_STATE in part.inputs for part in parts)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "mode,height,width,geometry",
    [
        (
            "albumentations",
            32,
            32,
            {"image_target_size": [16, 16], "shortest_image_edge": 16, "crop_fraction": 0.75},
        ),
        (
            "albumentations",
            24,
            40,
            {"image_target_size": [20, 20], "crop_fraction": 0.9, "letter_box_transform": True},
        ),
        ("torchvision", 24, 40, {"image_target_size": [16, 16], "image_crop_size": [12, 12]}),
        (
            "torchvision",
            30,
            20,
            {"image_target_size": [24, 24], "shortest_image_edge": 28, "letter_box_transform": True},
        ),
    ],
)
def test_image_stages_reproduce_the_processor_pixels(mode, height, width, geometry):
    """The matrices, rounded per stage, give the processor's own 8-bit pixels within one level. torchvision's
    8-bit CPU kernel, which rounds and clamps between its passes, is within two, or 12 next to a letterbox."""
    encode = GrootN17VLMEncodeStep(use_albumentations=mode == "albumentations", **geometry)
    stages = image_stages(encode, height, width)
    rng = np.random.default_rng(0)
    for _ in range(3):
        image = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
        args = {
            key: getattr(encode, key)
            for key in (
                "image_crop_size",
                "image_target_size",
                "shortest_image_edge",
                "crop_fraction",
                "letter_box_transform",
            )
        }
        if mode == "albumentations":
            expected = _transform_n1_7_image_for_vlm_albumentations(image, **args).astype(np.float64)
        else:
            chw = torch.from_numpy(image).permute(2, 0, 1).contiguous()
            expected = (
                _transform_n1_7_image_for_vlm_torch(chw, **args).permute(1, 2, 0).numpy().astype(np.float64)
            )
        actual = torch.from_numpy(image).permute(2, 0, 1).float()
        for rows, columns in stages:
            actual = (rows @ actual @ columns.T).clamp(0, 255).round()
        actual = actual.permute(1, 2, 0).numpy()
        assert actual.shape == expected.shape
        if mode == "albumentations":
            assert np.abs(actual - expected).max() <= 1
        else:
            # torchvision's 8-bit CPU kernel also rounds between its two passes, and clamps there, which next to
            # a letterbox's black bars moves pixels by more, 10 levels on these images; a wrong matrix moves
            # them by hundreds. Its GPU path rounds once, as the program does.
            assert np.abs(actual - expected).max() <= (12 if encode.letter_box_transform else 2)
        if mode == "torchvision" and torch.cuda.is_available():
            chw = torch.from_numpy(image).permute(2, 0, 1).contiguous().cuda()
            on_gpu = _transform_n1_7_image_for_vlm_torch(chw, **args).permute(1, 2, 0).cpu().numpy()
            assert np.abs(actual - on_gpu).max() <= 1


def test_resize_matrices_are_read_off_a_few_lines_at_a_time():
    """All the lines of a full-size camera at once would take gigabytes."""
    from lerobot.policies.groot.export_groot import LINE_BATCH_PIXELS, _separable_map

    rng = np.random.default_rng(0)
    height, width = 320, 320
    rows, columns = rng.random((16, height)), rng.random((12, width))
    sizes = []

    def transform(lines):
        sizes.append(lines.size)
        return (rows @ lines @ columns.T).astype(np.float32)

    read_rows, read_columns = _separable_map(transform, (height, width))
    assert max(sizes) <= LINE_BATCH_PIXELS < height * height * width
    # An exporter warns about the strides of a matrix that is not contiguous.
    assert read_rows.is_contiguous() and read_columns.is_contiguous()
    image = rng.random((height, width))
    actual = read_rows.double() @ torch.from_numpy(image) @ read_columns.double().T
    np.testing.assert_allclose(actual.numpy(), rows @ image @ columns.T, rtol=1e-4)


@pytest.mark.parametrize("widening", [False, True])
def test_action_scale_of_a_relative_pose_comes_from_its_statistics(widening):
    """The state's rotation turns the xyz, so they share their largest scale, and a rotation is made of unit
    vectors, so its scale is 1. With statistics per chunk step, the widest step sets the scale."""
    from lerobot.policies.groot.processor_groot import GrootN17ActionDecodeStep, GrootN17PackInputsStep
    from lerobot.processor import PolicyProcessorPipeline

    # x, y and z span 2, 4 and 6, so their scales are 1, 2 and 3.
    spans = [1.0, 2.0, 3.0] + [1.0] * 6
    stats = {"min": [-a for a in spans], "max": spans, "mean": [0.0] * 9}
    # Step k spans 1 + k times as much.
    per_step = {
        "min": [[-a * (1 + k) for a in spans] for k in range(4)],
        "max": [[a * (1 + k) for a in spans] for k in range(4)],
    }
    raw_stats = {
        "action": {"eef": stats},
        "relative_action": {"eef": per_step if widening else stats},
        "state": {"eef": stats},
    }
    modality_config = {
        "action": {
            "modality_keys": ["eef"],
            "delta_indices": list(range(4)),
            "action_configs": [{"rep": "relative", "type": "eef", "format": "xyz+rot6d"}],
        },
        "state": {"modality_keys": ["eef"]},
    }
    pack = GrootN17PackInputsStep(raw_stats=raw_stats, modality_config=modality_config)
    decode = GrootN17ActionDecodeStep(
        env_action_dim=9,
        raw_stats=raw_stats,
        modality_config=modality_config,
        use_percentiles=False,
        use_relative_action=True,
        pack_step=pack,
    )
    recipe = object.__new__(GrootExportRecipe)
    recipe.postprocessor = PolicyProcessorPipeline(steps=[decode])
    xyz = 3.0 * (4 if widening else 1)
    np.testing.assert_allclose(recipe._action_scale(), [xyz] * 3 + [1.0] * 6, rtol=1e-6)


def test_action_scale_is_that_of_the_widest_chunk_step():
    """Actions normalized with statistics per chunk step can spread more at later steps."""
    from types import SimpleNamespace

    from lerobot.processor import PolicyProcessorPipeline

    recipe = object.__new__(GrootExportRecipe)
    recipe._model_config = SimpleNamespace(max_action_dim=3)
    recipe._frame = {OBS_STATE: np.zeros(3, np.float32)}
    recipe._images = SimpleNamespace(state_name=OBS_STATE)
    recipe.postprocessor = PolicyProcessorPipeline(steps=[])
    recipe.device = torch.device("cpu")
    recipe._steps = 4
    recipe._chunk_actions = [lambda actions, state: actions * torch.arange(1.0, 5.0)[:, None]]
    np.testing.assert_allclose(recipe._action_scale(), [4.0] * 3)


def test_chunk_actions_also_give_the_libero_gripper_before_its_threshold():
    """The saved LIBERO postprocessor binarizes the gripper; the checks compare it before, where rounding cannot
    pick either side of the threshold."""
    from lerobot.export.recipe import ChunkActions, action_pipelines
    from lerobot.policies.groot.processor_groot import GrootActionUnpackUnnormalizeStep
    from lerobot.processor import (
        DeviceProcessorStep,
        PolicyProcessorPipeline,
        policy_action_to_transition,
        transition_to_policy_action,
    )

    stats = {ACTION: {"min": torch.zeros(7), "max": torch.ones(7)}}
    unpack = GrootActionUnpackUnnormalizeStep(
        env_action_dim=7, stats=stats, clip_normalized_action=True, libero_gripper_action=True
    )
    postprocessor = PolicyProcessorPipeline(
        steps=[unpack, DeviceProcessorStep(device="cpu")],
        to_transition=policy_action_to_transition,
        to_output=transition_to_policy_action,
    )
    chunk = torch.zeros(4, 9)
    chunk[:2, 6] = torch.tensor([-0.01, 0.01])
    actions, continuous = (
        ChunkActions(p, execution_steps=2, action_dim=7)(chunk) for p in action_pipelines(postprocessor)
    )
    # g = (x + 1) / 2 in [0, 1], played as -sign(2g - 1) and checked as -(2g - 1).
    assert actions[:, 6].tolist() == [1.0, -1.0]
    torch.testing.assert_close(continuous[:, 6], torch.tensor([0.01, -0.01]))
    torch.testing.assert_close(continuous[:, :6], actions[:, :6])


def test_an_n17_libero_postprocessor_also_gives_the_gripper_before_its_threshold():
    from lerobot.export.recipe import action_pipelines
    from lerobot.policies.groot.export_groot import _N17ChunkActions
    from lerobot.policies.groot.processor_groot import GrootN17ActionDecodeStep, GrootN17PackInputsStep
    from lerobot.processor import (
        PolicyProcessorPipeline,
        policy_action_to_transition,
        transition_to_policy_action,
    )

    arm = {"min": [-1.0] * 2, "max": [1.0] * 2, "q01": [-1.0] * 2, "q99": [1.0] * 2, "mean": [0.0] * 2}
    gripper = {"min": [0.0], "max": [1.0], "q01": [0.0], "q99": [1.0], "mean": [0.0]}
    raw_stats = {"action": {"arm": arm, "gripper": gripper}, "state": {"arm": arm}}
    absolute = {"rep": "absolute", "type": "non_eef"}
    modality_config = {
        "action": {
            "modality_keys": ["arm", "gripper"],
            "delta_indices": [0, 1],
            "action_configs": [absolute] * 2,
        },
        "state": {"modality_keys": ["arm"]},
    }
    pack = GrootN17PackInputsStep(raw_stats=raw_stats, modality_config=modality_config)
    decode = GrootN17ActionDecodeStep(
        env_action_dim=3,
        raw_stats=raw_stats,
        modality_config=modality_config,
        action_decode_transform="libero",
        pack_step=pack,
    )
    postprocessor = PolicyProcessorPipeline(
        steps=[decode], to_transition=policy_action_to_transition, to_output=transition_to_policy_action
    )
    modules = [_N17ChunkActions(p, 2, 3) for p in action_pipelines(postprocessor)]
    chunk = torch.zeros(4, 8)
    # The gripper decodes to 0.49 and 0.51, on either side of the threshold.
    chunk[:2, 2] = torch.tensor([-0.02, 0.02])
    actions, continuous = (module(chunk) for module in modules)
    assert actions[:, 2].tolist() == [1.0, -1.0]
    torch.testing.assert_close(continuous[:, 2], torch.tensor([0.49, 0.51]))


def _vision_tower(deepstack):
    from transformers import Qwen3VLConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

    vision = {"depth": 2, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2, "out_hidden_size": 32}
    vision |= {
        "patch_size": 4,
        "temporal_patch_size": 2,
        "spatial_merge_size": 2,
        "num_position_embeddings": 16,
    }
    torch.manual_seed(0)
    return Qwen3VLVisionModel(
        Qwen3VLConfig(vision_config={**vision, "deepstack_visual_indexes": deepstack}).vision_config
    )


@pytest.mark.parametrize(
    ("deepstack", "bfloat16"),
    [([], False), ([0, 1], False), ([0, 1], True)],
    ids=["plain", "deepstack", "bfloat16"],
)
def test_vision_tower_computes_what_the_towers_own_forward_does(deepstack, bfloat16):
    """One output per deepstack layer, equal to the tower's own forward. Under bfloat16 autocast the tower adds its
    positional embeddings in the patch embedding's bfloat16; added in float32, the image features would differ."""
    from lerobot.policies.groot.export_groot import GrootVision

    tower = _vision_tower(deepstack).eval()
    grid = torch.tensor([[1, 4, 4]])
    pixels = torch.randn(16, 3 * 2 * 4 * 4)
    with torch.no_grad(), torch.autocast("cpu", torch.bfloat16, enabled=bfloat16):
        expected = tower(pixels, grid_thw=grid)
        *features, _ = GrootVision(tower, lambda *frame: frame, grid, bfloat16)(pixels, torch.zeros(2))
    torch.testing.assert_close(
        features, [expected.pooler_output, *expected.deepstack_features], rtol=0, atol=0
    )


@needs_executorch
def test_the_vision_part_of_a_float32_policy_under_bfloat16_autocast_lowers_to_executorch():
    """ExecuTorch refuses the bfloat16 input that autocast on the CPU gives a float32 layer norm."""
    from executorch import exir

    from lerobot.policies.groot.export_groot import GrootVision

    grid = torch.tensor([[1, 4, 4]])
    vision = GrootVision(_vision_tower([0, 1]).eval(), lambda *frame: frame, grid, use_bf16=True)
    program = torch.export.export(vision, (torch.randn(16, 3 * 2 * 4 * 4), torch.zeros(2)), strict=False)
    exir.to_edge(program.run_decompositions({}))
