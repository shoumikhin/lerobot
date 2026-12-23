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

"""The GR00T N1.7 export recipe: one action chunk as a chain of small programs.

GR00T holds about 3 billion weights, so one program of the whole policy does not build on an 8 GB board.
The chain is the vision encoder, the language model in groups of up to six layers, the keys and values
every cross-attention block reads, the diffusion model in groups of up to eight blocks run once per denoising
step, and the actions. Each part is traced with only its own weights in memory.

The programs take the robot's frame as it comes: each camera is resized and cropped inside the vision
program, by the saved processor's own resize and crop written as constant matrices. The task comes in as
the embedding rows of its tokens (`task_embeddings`, `task_length`), so a bundle runs any task up to its
token budget. The bundle pads the task's rows to that budget, and the programs keep the padding out of every
attention, so the actions are those of the unpadded prompt.

Qwen3-VL computes its rope positions and image grid with Python loops no exporter can follow. For one
camera size they never change up to the task's text, which follows the images, so they are computed here
and held as constants.
"""

from __future__ import annotations

import gc
import logging
import os
from collections.abc import Iterator, Sequence
from copy import copy
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from huggingface_hub.constants import SAFETENSORS_SINGLE_FILE
from safetensors.torch import load_file
from torch import Tensor, nn

from lerobot.bundle import NOISE, TASK_EMBEDDINGS, TASK_LENGTH, ProgramRun, clean, tokenize
from lerobot.configs import FeatureType
from lerobot.export import (
    ChainRecipe,
    ChunkActions,
    Part,
    RunPlan,
    TaskTokenData,
    TestCase,
    action_pipelines,
    actions_mask,
    dataset_metadata,
    export_task,
    known_task_tokens,
    load_policy,
    load_processors,
    measure_action_scale,
    preprocessor_renames,
    random_frame,
    refuse_peft_adapter,
    robot_features,
    to_policy_input,
    whole_policy_fits,
)
from lerobot.processor import PolicyProcessorPipeline, TransitionKey, create_transition
from lerobot.utils.constants import ACTION, OBS_STATE
from lerobot.utils.feature_utils import dataset_to_policy_features
from lerobot.utils.hub import split_hub_reference

from ..common.export_utils import hold_linear_weights_in_bfloat16, load_modules, parameters_on_meta
from ..common.qwen3_vision import add_image_features, qwen3_text_layers
from ..common.qwen_vision import FixedImageGrid
from .configuration_groot import GrootConfig
from .groot_n1_7 import CategorySpecificLinear
from .modeling_groot import GrootPolicy
from .processor_groot import (
    GrootN17ActionDecodeStep,
    GrootN17PackInputsStep,
    GrootN17VLMEncodeStep,
    _n1_7_decode_stats_for_action,
    _transform_n1_7_image_for_vlm_albumentations,
    _transform_n1_7_image_for_vlm_torch,
    _unnormalize_min_max,
)
from .utils import config_value

if TYPE_CHECKING:
    from lerobot.configs import PolicyFeature
    from lerobot.export import ExportConfig

logger = logging.getLogger(__name__)

VISION = "_groot_model.backbone.model.model.visual"
LANGUAGE_MODEL = "_groot_model.backbone.model.model.language_model"
ACTION_HEAD = "_groot_model.action_head"
# The largest groups that build on an 8 GB board.
LANGUAGE_LAYERS_PER_PART = 6
DIT_BLOCKS_PER_PART = 8
# The text after the images in GR00T's chat prompt, and what its processor reads for an empty task.
TASK_TEMPLATE = "{task}<|im_end|>\n"
DEFAULT_TASK = "Perform the task."
# Room above the longest known task, so a new task a little longer still fits. Each token adds to every chunk.
TASK_TOKEN_MARGIN = 8
# Tasks that probe each text op against the real processor.
EDGE_CASE_TASKS = ("", "!!!", "Pick UP the Red cube, then STOP.", "put_the  bowl\tdown", "Ünïcode 42")
# In 8-bit levels. The program rounds once per stage from exact weights. OpenCV's fixed-point weights, and the
# float32 rounding of torchvision's resize as its GPU kernel computes it, move a pixel by up to one level.
PIXEL_TOLERANCE = 2.0
# The normalized state is computed as the packing step does, so it differs by float32 rounding at most.
STATE_TOLERANCE = 1e-6
# The most pixels of line images handed to the processor's transform at once. All the column lines of a
# 1080x1920 camera at once would take about 15 GiB.
LINE_BATCH_PIXELS = 2**24


class GrootExportRecipe(ChainRecipe):
    """Exports one action chunk of a GR00T N1.7 checkpoint as a chain of programs, a part at a time.

    The parts are `vision`; `language_model_0..`, up to six Qwen3 layers each, the last also running the
    action head's encoders; `keys_values`, every cross-attention block's keys and values, once per chunk;
    `step_0..`, up to eight diffusion blocks each, run once per denoising step, the last with the Euler
    update; and `actions`, which turns the denoised chunk into robot actions. Only one part's model weights
    are in memory at a time, so an 8 GB board can export it.

    When the whole policy fits in memory, the test case is also checked against the policy's own
    `predict_action_chunk` under the same noise.
    """

    policy_name = "GR00T"
    _cases: list[TestCase]
    # `export_task` always gives one.
    task: str

    def __init__(self, cfg: ExportConfig) -> None:
        self.cfg = cfg
        config = cast(GrootConfig, copy(cfg.policy))
        refuse_peft_adapter(config, "GR00T")
        # torch.export cannot trace flash attention.
        config.use_flash_attention = cast(GrootConfig, cfg.policy).use_flash_attention = False
        config.device = cfg.backend.device
        self._policy_config = config
        self.device = torch.device(cfg.backend.device)
        self._checkpoint = str(config.pretrained_path)
        if not os.path.isdir(self._checkpoint):
            # Each part reads the checkpoint again, so all read its current commit: a branch that moves during
            # the export cannot mix two versions of the policy in one bundle.
            config.pretrained_revision = self._model_file().parent.name
            cast(GrootConfig, cfg.policy).pretrained_revision = config.pretrained_revision
        self.preprocessor, self.postprocessor = load_processors(config)
        self._encode = _step(self.preprocessor, GrootN17VLMEncodeStep)
        pack = _step(self.preprocessor, GrootN17PackInputsStep)
        self._metadata = dataset_metadata(cfg)
        self._generator = torch.Generator().manual_seed(cfg.seed)
        bfloat16 = config.use_bf16 or config.dtype == torch.bfloat16
        self._rounding_step = torch.finfo(torch.bfloat16 if bfloat16 else torch.float32).eps
        self._set_tolerances(cfg, self.bfloat16_tolerance if bfloat16 else self.float32_tolerance)
        self.task = export_task(cfg, self._metadata, "GR00T")
        if self._metadata is not None:
            # The packing step picks its cameras by the checkpoint's own names, not by the policy's input
            # features, which may name placeholders.
            renames = preprocessor_renames(self.preprocessor)
            cameras = {
                renames.get(name, name): f
                for name, f in dataset_to_policy_features(self._metadata.features).items()
                if f.type is FeatureType.VISUAL
            }
            features = config.input_features or {}
            others = {n: f for n, f in features.items() if f.type is not FeatureType.VISUAL}
            config.input_features = others | {n: cameras[n] for n in pack._ordered_image_keys(cameras)}
        features = robot_features(config, self.preprocessor, self._metadata)
        visual = {name for name, f in features.items() if f.type is FeatureType.VISUAL}
        frame = random_frame(features, self._generator)
        self._batch = self._preprocess(frame, self.task)
        self._images = _ImagesAndState(self.preprocessor, frame, visual, self._batch).to(self.device)
        # The robot sends only the cameras the policy reads, and its state.
        self._frame = {name: frame[name] for name in self._images.frame_names}
        self.config = copy(config)
        self.config.input_features = self.features = {name: features[name] for name in self._frame}
        self._state_scales = {}
        stats = (pack.stats or {}).get(OBS_STATE)
        if pack.normalize_min_max and stats:
            # The packing step normalizes the state itself, its minimum to -1 and its maximum to 1.
            dim = frame[self._images.state_name].size
            low, high = (
                torch.as_tensor(stats[end]).float().flatten()[:dim].cpu().numpy() for end in ("min", "max")
            )
            self._state_scales[self._images.state_name] = (low + high) / 2, (high - low) / 2
        self._check_pixels()
        # A small submodule every checkpoint has, for the model's config.
        meta = self._load_modules(f"{VISION}.patch_embed")
        model = meta._groot_model
        self._model_config = model.config
        # The backbone keeps at most select_layer of its layers.
        text_layers = model.backbone.model.config.text_config.num_hidden_layers
        self._language_depth = min(self._model_config.select_layer, text_layers)
        self._steps = meta.chunk_inference_spec().execution_steps
        self._action_dim = cast("dict[str, PolicyFeature]", config.output_features)[ACTION].shape[0]
        # Built before the large parts load, so a checkpoint whose actions do not export is refused early.
        self._chunk_actions = [module.to(self.device) for module in self._end_modules()]
        self._prompt_ops = _prompt_ops(pack.formalize_language)
        self._prompt = self._prompt_constants(model.backbone.model)
        steps = self._model_config.num_inference_timesteps
        if steps < 1:
            raise ValueError(f"GR00T denoises in at least one step, not num_inference_timesteps={steps}.")
        buckets = self._model_config.num_timestep_buckets
        self._timesteps = [int(i / steps * buckets) for i in range(steps)]
        self._noise_shape = (self._model_config.action_horizon, self._model_config.max_action_dim)
        self._draws = [self._draw(), self._draw()]

    def parts(self) -> Iterator[Part]:
        """The chain's parts, one in memory at a time.

        The test case's actions are these parts chained, the step parts once per denoising step.
        """
        use_bf16 = self._policy_config.use_bf16
        table = self._embedding_table()
        head_embeds = table[self._prompt["head_ids"]].to(self.device, self._policy_config.dtype)[None]
        self._start(self._task_inputs(table, self.task))
        del table
        policy = self._load_modules(VISION)
        module = GrootVision(
            policy._groot_model.backbone.visual, self._images, self._batch["image_grid_thw"], use_bf16
        ).eval()
        del policy
        deepstack = [f"deepstack_{i}" for i in range(len(module.vision.deepstack_visual_indexes))]
        yield self._part("vision", module, list(self._frame), ["image_embeds", *deepstack, "state"])
        del module

        depth, hidden = self._language_depth, "image_embeds"
        for group, first in enumerate(range(0, depth, LANGUAGE_LAYERS_PER_PART)):
            stop = min(first + LANGUAGE_LAYERS_PER_PART, depth)
            modules = [f"{LANGUAGE_MODEL}.layers.{i}" for i in range(first, stop)]
            if stop == depth:
                modules += [f"{ACTION_HEAD}.{n}" for n in ("vlln", "vl_self_attention", "state_encoder")]
            _free_memory()
            policy = self._load_modules(*modules)
            module = GrootLanguageModel(
                policy._groot_model.backbone.language_model,
                policy._groot_model.action_head,
                self._prompt,
                head_embeds,
                range(first, stop),
                use_bf16,
                len(deepstack),
            ).eval()
            del policy
            inputs = [hidden, *deepstack[: module.num_deepstack]]
            if first == 0:
                inputs.append(TASK_EMBEDDINGS)
            if module.last:
                inputs += ["state", TASK_LENGTH]
            outputs = ["vl_embeds", "state_features"] if module.last else [f"language_hidden_{group}"]
            yield self._part(f"language_model_{group}", module, inputs, outputs)
            hidden = outputs[0]
            del module
        _free_memory()

        crossing = self._cross_blocks()
        modules = [
            f"{ACTION_HEAD}.model.transformer_blocks.{i}.attn1.{p}"
            for i in crossing
            for p in ("to_k", "to_v")
        ]
        module = GrootKeysValues(
            self._load_modules(*modules)._groot_model.action_head, crossing, use_bf16
        ).eval()
        yield self._part(
            "keys_values",
            module,
            ["vl_embeds"],
            [f"{kind}_{i}" for i in crossing for kind in ("key", "value")],
        )
        del module

        depth = self._model_config.diffusion_model_cfg["num_layers"]
        steps = len(self._timesteps)
        noisy = [NOISE, *(f"x_{i + 1}" for i in range(steps))]
        for iteration in range(steps):
            for group, first in enumerate(range(0, depth, DIT_BLOCKS_PER_PART)):
                stop = min(first + DIT_BLOCKS_PER_PART, depth)
                _free_memory()
                module = GrootStep(
                    self._load_modules(*self._step_modules(first, stop, depth))._groot_model.action_head,
                    self._prompt,
                    first,
                    stop,
                    crossing,
                    use_bf16,
                    1.0 / steps,
                    self._policy_config.dtype,
                    self._values[0]["vl_embeds"].dtype,
                ).eval()
                inputs = [f"{kind}_{i}" for i in module.cross for kind in ("key", "value")]
                if first == 0:
                    inputs += ["state_features", "x_t"]
                else:
                    inputs += [f"step_hidden_{group - 1}", *(["x_t"] if module.last else [])]
                inputs += ["timestep", TASK_LENGTH]
                outputs = ["x_next"] if module.last else [f"step_hidden_{group}"]
                step_values = {
                    "x_t": noisy[iteration],
                    "x_next": noisy[iteration + 1],
                    "timestep": f"timestep_{iteration}",
                }
                run = ProgramRun(
                    f"step_{group}",
                    [step_values.get(name, name) for name in inputs],
                    [step_values.get(name, name) for name in outputs],
                )
                timestep = {f"timestep_{iteration}": np.array([self._timesteps[iteration]], np.float32)}
                self._run(module, [run], timestep if first == 0 else None)
                # Every denoising step runs the same programs: the last one yields them, with the inputs of all.
                if iteration == steps - 1:
                    yield self._part(f"step_{group}", module, inputs, outputs, runs=[])
                del module
        _free_memory()

        module, *continuous = self._chunk_actions
        # A program takes only the inputs it reads.
        inputs = [noisy[-1], *([self._images.state_name] if module.reads_state else [])]
        part = self._part("actions", module, inputs, [ACTION])
        self._cases = []
        for (frame, noise), values in zip(self._draws, self._values, strict=True):
            case = TestCase(frame, noise, values[ACTION].cpu().numpy(), self._action_scale())
            if continuous:
                case.actions_mask = self._actions_mask(
                    module, continuous[0], [values[name] for name in inputs], case.actions
                )
            self._cases.append(case)
        yield part

    def plan(self) -> RunPlan:
        """The runs, with the step parts once per denoising step, and the task's tokens."""
        task_tokens = TaskTokenData(
            prompt_ops=self._prompt_ops,
            tokenizer=self._prompt["tokenizer"],
            embeddings=self._embedding_table(),
            known_tasks=self._prompt["known_tasks"],
            max_tokens=self._prompt["max_tokens"],
        )
        return replace(super().plan(), task_tokens=task_tokens)

    def test_case(self) -> TestCase:
        """The frame, the noise and the chained parts' actions, checked against the policy when it fits."""
        self._check_against_policy(self._cases)
        return self._cases[0]

    def _end_modules(self) -> list[ChunkActions]:
        """The end of the chain, then, for a postprocessor with a threshold, the same without it."""
        kind = (
            ChunkActions
            if self.postprocessor.get_step(GrootN17ActionDecodeStep) is None
            else _N17ChunkActions
        )
        return [kind(p, self._steps, self._action_dim) for p in action_pipelines(self.postprocessor)]

    def _load_modules(self, *modules: str) -> GrootPolicy:
        """The policy with only `modules`' weights read, and its linear layers in bfloat16 under `use_bf16`."""
        config = copy(self._policy_config)
        with parameters_on_meta():
            policy = GrootPolicy(config, _load_base_weights=False)
        load_modules(policy, load_file(self._model_file()), modules, str(self.device))
        if config.use_bf16:
            hold_linear_weights_in_bfloat16(policy)
        return policy

    def _embedding_table(self) -> Tensor:
        """The token embedding table, in bfloat16 when that holds it exactly, on the CPU."""
        policy = self._load_modules(f"{LANGUAGE_MODEL}.embed_tokens")
        table = policy._groot_model.backbone.language_model.get_input_embeddings().weight.detach().cpu()
        del policy
        if table.dtype == torch.float32 and torch.equal(table, table.to(torch.bfloat16).float()):
            table = table.to(torch.bfloat16)
        return table

    def _task_inputs(self, table: Tensor, task: str) -> dict[str, Tensor]:
        """What the bundle gives the programs for `task`: its rows padded to the budget, and their count."""
        ids = self._prompt["known_tasks"][task]
        rows = torch.zeros(self._prompt["max_tokens"], table.shape[1])
        rows[: len(ids)] = table[ids].float()
        return {
            TASK_EMBEDDINGS: rows.to(self.device),
            TASK_LENGTH: torch.tensor([len(ids)], device=self.device),
        }

    def _cross_blocks(self) -> list[int]:
        """The diffusion blocks that attend to the vision-language features; with interleaving, every other one."""
        dit = self._model_config.diffusion_model_cfg
        interleave = dit.get("interleave_self_attention", False)
        return [i for i in range(dit["num_layers"]) if not (interleave and i % 2 == 1)]

    def _step_modules(self, first: int, stop: int, depth: int) -> list[str]:
        modules = [f"{ACTION_HEAD}.model.transformer_blocks.{i}" for i in range(first, stop)]
        modules.append(f"{ACTION_HEAD}.model.timestep_encoder")
        if first == 0:
            modules.append(f"{ACTION_HEAD}.action_encoder")
            if self._model_config.add_pos_embed:
                modules.append(f"{ACTION_HEAD}.position_embedding")
        if stop == depth:
            modules += [f"{ACTION_HEAD}.model.{n}" for n in ("norm_out", "proj_out_1", "proj_out_2")]
            modules.append(f"{ACTION_HEAD}.action_decoder")
        return modules

    def _preprocess(self, frame: dict[str, np.ndarray], task: str) -> dict[str, Any]:
        """The saved preprocessor's batch for `frame` and `task`, as `lerobot-rollout` makes it."""
        observation = self.observation(frame, task)
        with torch.no_grad():
            return self.preprocessor(observation)

    def _check_pixels(self) -> None:
        """Refuse an export whose program images or state differ from the saved processor's on the test frame."""
        inputs = tuple(
            torch.from_numpy(self._frame[name]).to(self.device) for name in self._images.frame_names
        )
        with torch.no_grad():
            pixels, state = self._images(*inputs)
        expected = self._processor_pixels().to(pixels)
        # Rounded, as float32 normalization leaves a whole level a hair above itself.
        levels = round(float(self._images.levels(pixels - expected).abs().max()), 3)
        logger.info(
            "Image check: the program's pixels are within %.3g levels of the saved processor's", levels
        )
        if not levels <= PIXEL_TOLERANCE:
            raise ValueError(
                f"The program's resized images differ from the saved processor's by {levels:.3g} levels, more "
                f"than {PIXEL_TOLERANCE}. The processor's resize is not one this recipe reproduces."
            )
        state_error = float((state - self._batch["state"].to(state)).abs().max())
        if not state_error <= STATE_TOLERANCE:
            raise ValueError(f"The program's state differs from the saved processor's by {state_error:.3g}.")

    def _processor_pixels(self) -> Tensor:
        """The saved processor's image patches for the test frame, with its resizes computed as on a GPU.

        torchvision's GPU kernel computes each resize in float32 and rounds it once to 8 bits, as the program
        does each stage. Its 8-bit CPU kernel also rounds and clamps between the two passes of a resize, by up
        to a dozen levels next to sharp edges, so on the CPU the processor's torchvision transform runs here
        stage by stage in float32 instead.
        """
        if self._encode.use_albumentations or self.device.type != "cpu":
            return self._batch["pixel_values"]
        pack = self.preprocessor.index(GrootN17PackInputsStep)
        observation = self.observation(self._frame, self.task)
        transition = self.preprocessor.to_transition(observation)
        with torch.no_grad():
            for step in self.preprocessor.steps[: pack + 1]:
                transition = step(transition)
        # The 8-bit cameras the encoding step reads: batch, time, camera, height, width, channel.
        video = torch.as_tensor(cast(dict, transition[TransitionKey.OBSERVATION])["video"])
        frames = []
        for camera in video[0].flatten(0, 1):
            image = camera.permute(2, 0, 1).float()
            for geometry in _stage_geometries(self._encode):
                image = _transform_n1_7_image_for_vlm_torch(image, **geometry).clamp(0, 255).round()
            frames.append(image.to(torch.uint8))
        return self._encode.proc.image_processor(images=frames, return_tensors="pt")["pixel_values"]

    def _prompt_constants(self, qwen: nn.Module) -> dict[str, Any]:
        """The prompt's fixed head, its rope positions, and the token ids of every task known at export.

        The prompt is a head that ends with the last image, then the task's text. The prompt ops must give
        the processor's own ids for every known task and a few edge cases; this refuses otherwise.
        """
        from transformers.utils import cached_file

        ids = self._batch["input_ids"]
        vision_end = self._encode.proc.tokenizer.convert_tokens_to_ids("<|vision_end|>")
        head = int(torch.nonzero(ids[0] == vision_end).max()) + 1
        repo_id, revision = split_hub_reference(self._encode.model_name)
        tokenizer_file = cached_file(repo_id, "tokenizer.json", revision=revision)
        known_tasks, max_tokens = known_task_tokens(
            self.cfg,
            self._metadata,
            self.task,
            self._prompt_ops,
            Path(tokenizer_file),
            TASK_TOKEN_MARGIN,
        )
        edge_ids = tokenize(tokenizer_file, [clean(self._prompt_ops, task) for task in EDGE_CASE_TASKS])
        for task, task_ids in (known_tasks | dict(zip(EDGE_CASE_TASKS, edge_ids, strict=True))).items():
            batch = self._batch if task == self.task else self._preprocess(self._frame, task)
            prompt = batch["input_ids"][0].tolist()
            if prompt[:head] != ids[0, :head].tolist() or prompt[head:] != task_ids:
                raise ValueError(
                    f"GR00T's processor turns the task {task!r} into other tokens than the bundle's prompt ops "
                    f"{self._prompt_ops} and tokenizer do."
                )
        image_mask = ids == qwen.config.image_token_id
        positions, _ = qwen.model.get_rope_index(
            input_ids=ids,
            mm_token_type_ids=self._batch.get("mm_token_type_ids", image_mask.int()),
            image_grid_thw=self._batch["image_grid_thw"],
            attention_mask=self._batch["attention_mask"],
        )
        # Qwen3-VL numbers the text after the images on from the largest image position, in all three axes.
        task_positions = torch.arange(max_tokens, device=ids.device)
        text_positions = positions[:, :, :head].max() + 1 + task_positions
        if not torch.equal(positions[:, :, head:], text_positions[: ids.shape[1] - head].expand(3, 1, -1)):
            raise ValueError("Qwen3-VL's rope positions of the task's text are not consecutive.")
        return {
            "head": head,
            "head_ids": ids[0, :head].tolist(),
            "position_ids": torch.cat((positions[:, :, :head], text_positions.expand(3, 1, -1)), dim=2),
            "image_mask": F.pad(image_mask[:, :head], (0, max_tokens)),
            "task_positions": task_positions,
            "embodiment_id": self._batch["embodiment_id"],
            "tokenizer": Path(tokenizer_file),
            "known_tasks": known_tasks,
            "max_tokens": max_tokens,
        }

    def _action_scale(self) -> np.ndarray:
        """Robot units per normalized unit for each action, at the chunk step where it is largest.

        N1.7's decoding gives it from its statistics, since a relative end-effector pose turns with the test
        state. Otherwise it is measured on the actions part. Both without the postprocessor's thresholds.
        """
        decode = self.postprocessor.get_step(GrootN17ActionDecodeStep)
        if decode is not None:
            return _n17_action_scale(decode)
        module = self._chunk_actions[-1]
        width = self._model_config.max_action_dim
        state = torch.from_numpy(self._frame[self._images.state_name]).to(self.device)

        return measure_action_scale(
            lambda value: module(torch.full((self._steps, width), value, device=self.device), state)
        ).max(0)

    def _actions_mask(
        self, module: nn.Module, continuous: nn.Module, inputs: list[Tensor], actions: np.ndarray
    ) -> np.ndarray:
        """The `actions` the checks compare, which `module` played with thresholds and `continuous` plays without."""
        chunk, *state = inputs
        with torch.no_grad():
            return actions_mask(
                lambda shift: module(chunk + shift, *state).cpu().numpy(),
                actions,
                continuous(*inputs).cpu().numpy(),
                self.bundle_tolerance,
            )

    def policy_actions(self, cases: Sequence[TestCase]) -> list[np.ndarray] | None:
        """The whole policy's actions for each case on the program's pixels, when the policy fits in memory.

        The program's resize sums in another order than the processor's, which rounds a few values to the next
        level; `_check_pixels` holds it to `PIXEL_TOLERANCE`. On the program's pixels the policy and the parts
        compute the same, so the comparison measures the parts alone.
        """
        if not whole_policy_fits(self._model_file(), self.device, self.policy_name):
            return None
        policy, preprocessor, postprocessor = load_policy(self.cfg)
        played = []
        for case in cases:
            observation = self.observation(case.frame, self.task)
            inputs = [torch.from_numpy(case.frame[name]).to(self.device) for name in self._images.frame_names]
            noise = torch.from_numpy(cast(np.ndarray, case.noise)).to(self.device)[None]
            with torch.no_grad():
                batch = preprocessor(observation)
                pixels, _ = self._images(*inputs)
                batch["pixel_values"] = pixels.to(batch["pixel_values"].dtype)
                chunk = cast(Tensor, policy.predict_action_chunk(batch, noise=noise))
                played.append(postprocessor(chunk[:, : self._steps])[0].float().cpu().numpy())
        return played

    def _model_file(self) -> Path:
        from transformers.utils import cached_file

        revision = self._policy_config.pretrained_revision
        return Path(cast(str, cached_file(self._checkpoint, SAFETENSORS_SINGLE_FILE, revision=revision)))


class _ImagesAndState(nn.Module):
    """The saved preprocessor's image and state steps: the robot's frame in, image patches and state out.

    Each camera goes through the saved processor's resize and crop as constant matrices, one pair per
    stage, rounded to whole levels where the processor rounds to 8 bits. The matrices are read off the
    processor's own transform by running it on images of lines, so both its OpenCV mode and its torchvision
    mode, and a letterbox pad, are reproduced. torchvision's mode is reproduced as its GPU kernel computes it,
    in float32; its 8-bit CPU kernel differs by up to a dozen levels next to sharp edges. Then the images are
    normalized and cut into patches.
    """

    def __init__(
        self,
        preprocessor: PolicyProcessorPipeline,
        frame: dict[str, np.ndarray],
        visual: set[str],
        batch: dict[str, Any],
    ):
        super().__init__()
        pack_index = preprocessor.index(GrootN17PackInputsStep)
        pack = cast(GrootN17PackInputsStep, preprocessor.steps[pack_index])
        encode = _step(preprocessor, GrootN17VLMEncodeStep)
        if pack.video_horizon not in (None, 1):
            raise ValueError("GR00T export takes one observation frame per camera, not a video history.")
        ip = encode.proc.image_processor
        self.preprocessor = PolicyProcessorPipeline(steps=preprocessor.steps[:pack_index])
        self.visual = visual
        observation = {n: to_policy_input(torch.from_numpy(x), n in visual) for n, x in frame.items()}
        sample = self.preprocessor(observation)
        # The cameras the policy feeds, in its order, as its own packing step picks them.
        self.cameras = pack._ordered_image_keys(sample)
        renames = preprocessor_renames(self.preprocessor)
        robot_names = {renames.get(name, name): name for name in frame}
        self.state_name = robot_names[OBS_STATE]
        self.frame_names = [n for n in frame if renames.get(n, n) in self.cameras or n == self.state_name]
        grids = batch["image_grid_thw"].tolist()
        if len(grids) != len(self.cameras) or any(g != grids[0] for g in grids) or grids[0][0] != 1:
            raise ValueError("GR00T export needs one image grid, the same for every camera.")
        _, self.grid_h, self.grid_w = grids[0]
        self.patch_size, self.temporal_patch_size, self.merge_size = (
            ip.patch_size,
            ip.temporal_patch_size,
            ip.merge_size,
        )
        size = (self.grid_h * ip.patch_size, self.grid_w * ip.patch_size)
        self.num_stages: list[int] = []
        for index, camera in enumerate(self.cameras):
            height, width = frame[robot_names[camera]].shape[:2]
            stages = image_stages(encode, height, width)
            out = (stages[-1][0].shape[0], stages[-1][1].shape[0]) if stages else (height, width)
            if out != size:
                raise ValueError(
                    f"The processor resizes {camera} to {out}, then Qwen3-VL's image processor to {size}; "
                    "export reproduces only the first resize. Set the checkpoint's image_target_size to a "
                    f"size Qwen3-VL keeps: each side a multiple of {ip.patch_size * ip.merge_size}, the patch "
                    "size times the merge size, and the area within its image processor's pixel limits."
                )
            for stage, (rows, columns) in enumerate(stages):
                self.register_buffer(f"rows_{index}_{stage}", rows)
                self.register_buffer(f"columns_{index}_{stage}", columns)
            self.num_stages.append(len(stages))
        scale = 1 / ip.rescale_factor
        self.register_buffer("image_mean", (torch.tensor(ip.image_mean) * scale)[None, :, None, None])
        self.register_buffer("image_std", (torch.tensor(ip.image_std) * scale)[None, :, None, None])
        # Without the statistics for which it keeps the state, so a trace leaves no traced state in the policy's step.
        self.pack = replace(pack, raw_stats=None, modality_config=None)

    def levels(self, patches: Tensor) -> Tensor:
        """Differences of patches in 8-bit levels per channel."""
        return patches.reshape(patches.shape[0], 3, -1) * self.image_std.reshape(1, 3, 1)

    def forward(self, *frame: Tensor) -> tuple[Tensor, Tensor]:
        obs = self.preprocessor(
            {n: to_policy_input(x, n in self.visual) for n, x in zip(self.frame_names, frame, strict=True)}
        )
        images = []
        for index, camera in enumerate(self.cameras):
            # As the packing step converts each camera to 8 bits. The slack keeps a level whose division by 255
            # came out a rounding step low, as Vulkan allows.
            image = (obs[camera].clamp(0, 1) * 255 + 1e-3).trunc()
            for stage in range(self.num_stages[index]):
                rows, columns = (
                    getattr(self, f"rows_{index}_{stage}"),
                    getattr(self, f"columns_{index}_{stage}"),
                )
                image = (rows @ image @ columns.T).clamp(0, 255).round()
            images.append(image)
        images = (torch.cat(images) - self.image_mean) / self.image_std
        p, t, m = self.patch_size, self.temporal_patch_size, self.merge_size
        # Channel and repeated time are joined to stay within TensorRT's eight dimensions.
        patches = images[:, :, None].repeat(1, 1, t, 1, 1)
        patches = patches.reshape(len(self.cameras), 3 * t, self.grid_h // m, m, p, self.grid_w // m, m, p)
        pixels = patches.permute(0, 2, 5, 3, 6, 1, 4, 7).reshape(-1, 3 * t * p * p)
        packed = self.pack(create_transition(observation={OBS_STATE: obs[OBS_STATE]}))
        return pixels, cast(dict, packed[TransitionKey.OBSERVATION])["state"]


def image_stages(encode: GrootN17VLMEncodeStep, height: int, width: int) -> list[tuple[Tensor, Tensor]]:
    """The saved processor's resize and crop of a `height` x `width` camera, as (rows, columns) matrix pairs.

    A stage maps an image `x` to `rows @ x @ columns.T`, then the processor rounds it to 8 bits. The first
    stage is the first resize, after the letterbox pad when there is one; the second the crop and the last
    resize. Each matrix is read off the processor's own transform, run in float32 on images of single lines,
    and the stages together are checked against one call of the whole transform. A stage that changes nothing
    is left out.
    """
    geometry = _geometry(encode)
    if encode.image_target_size is None:
        return []
    stages = []
    shape = (height, width)
    for stage_geometry in _stage_geometries(encode):
        rows, columns = _separable_map(lambda lines, g=stage_geometry: _transform(encode, g, lines), shape)
        shape = (rows.shape[0], columns.shape[0])
        identity = torch.equal(rows, torch.eye(rows.shape[0])) and torch.equal(
            columns, torch.eye(columns.shape[0])
        )
        if not identity:
            stages.append((rows, columns))
    probe = (
        torch.rand(1, height, width, generator=torch.Generator().manual_seed(0), dtype=torch.float64) * 255
    )
    expected = torch.from_numpy(_transform(encode, geometry, probe.float().numpy())).double()
    actual = probe
    for rows, columns in stages:
        actual = rows.double() @ actual @ columns.double().T
    if actual.shape != expected.shape or not torch.allclose(actual, expected, rtol=0, atol=1e-2):
        raise ValueError(
            "GR00T's image transform is not a resize, crop and resize this recipe can write as matrices."
        )
    return stages


def _geometry(encode: GrootN17VLMEncodeStep) -> dict[str, Any]:
    """The arguments the processor's image transforms take from its encoding step."""
    return {
        "image_crop_size": encode.image_crop_size,
        "image_target_size": encode.image_target_size,
        "shortest_image_edge": encode.shortest_image_edge,
        "crop_fraction": encode.crop_fraction,
        "letter_box_transform": encode.letter_box_transform,
    }


def _stage_geometries(encode: GrootN17VLMEncodeStep) -> list[dict[str, Any]]:
    """The transform's arguments for each stage `image_stages` writes: the pad and first resize, then the
    rest."""
    geometry = _geometry(encode)
    if encode.image_target_size is None:
        return []
    edge = encode.shortest_image_edge or encode.image_target_size[0]
    first = {**geometry, "image_crop_size": None, "crop_fraction": 1.0, "shortest_image_edge": edge}
    if not encode.use_albumentations:
        # The torchvision mode resizes to the target after the crop; without a crop that is a second resize.
        first["image_target_size"] = [edge, edge]
    return [first, geometry]


def _transform(encode: GrootN17VLMEncodeStep, geometry: dict[str, Any], lines: np.ndarray) -> np.ndarray:
    """The processor's eval transform of each float32 image in `lines` (count, height, width)."""
    if encode.use_albumentations:
        # Three channels, as the camera images it takes.
        return np.stack(
            [
                _transform_n1_7_image_for_vlm_albumentations(
                    np.repeat(line[:, :, None], 3, axis=2), **geometry
                )[:, :, 0]
                for line in lines
            ]
        )
    return _transform_n1_7_image_for_vlm_torch(
        torch.from_numpy(np.ascontiguousarray(lines)), **geometry
    ).numpy()


def _separable_map(transform, shape: tuple[int, int]) -> tuple[Tensor, Tensor]:
    """Matrices `rows` and `columns` with `transform(x) == rows @ x @ columns.T` for a separable linear map.

    The response to a full row of ones is a column of `rows` times the summed columns map, and likewise for
    a column of ones, so both are read off up to one scale, fixed by the response to an image of ones.
    """
    height, width = shape
    ones = transform(np.ones((1, height, width), np.float32))[0].astype(np.float64)
    i0, j0 = np.unravel_index(np.argmax(np.abs(ones)), ones.shape)
    batch = max(1, LINE_BATCH_PIXELS // (height * width))
    row_responses: list[np.ndarray] = []
    column_responses: list[np.ndarray] = []
    for first in range(0, height, batch):
        index = np.arange(first, min(first + batch, height))
        lines: np.ndarray = np.zeros((len(index), height, width), np.float32)
        lines[np.arange(len(index)), index, :] = 1
        row_responses.append(transform(lines)[:, :, j0])
    for first in range(0, width, batch):
        index = np.arange(first, min(first + batch, width))
        lines = np.zeros((len(index), height, width), np.float32)
        lines[np.arange(len(index)), :, index] = 1
        column_responses.append(transform(lines)[:, i0, :])
    rows = np.concatenate(row_responses).astype(np.float64).T
    columns = np.concatenate(column_responses).astype(np.float64).T / ones[i0, j0]
    # Contiguous, so an exporter does not warn about the strides of a transposed array.
    return torch.from_numpy(rows).float().contiguous(), torch.from_numpy(columns).float().contiguous()


class GrootVision(nn.Module):
    """The vision part: the robot's frame in; the image features, deepstack features and normalized state out."""

    def __init__(self, vision: nn.Module, images: _ImagesAndState, grid_thw: Tensor, use_bf16: bool):
        super().__init__()
        self.images = images
        self.vision = vision
        self.grid = FixedImageGrid.build(vision, grid_thw)
        self.use_bf16 = use_bf16
        for module in vision.modules():
            if isinstance(module, nn.LayerNorm):
                # Autocast on the CPU gives a float32 norm the bfloat16 input it gets here, which ExecuTorch refuses.
                module.register_forward_pre_hook(lambda norm, args: (args[0].to(norm.weight.dtype),))

    def forward(self, *frame: Tensor) -> tuple[Tensor, ...]:
        pixels, state = self.images(*frame)
        with torch.autocast(pixels.device.type, torch.bfloat16, enabled=self.use_bf16):
            features = self.vision(pixels, None, **self.grid.tower_inputs)
        return features.pooler_output, *features.deepstack_features, state


def _select_embodiment(module: nn.Module, embodiment_id: Tensor) -> None:
    """Keep only this robot's weights: the action head holds one set per embodiment it can be trained on."""
    for layer in module.modules():
        if isinstance(layer, CategorySpecificLinear):
            layer.W = nn.Parameter(layer.W[embodiment_id].detach(), requires_grad=False)
            layer.b = nn.Parameter(layer.b[embodiment_id].detach(), requires_grad=False)


def _prompt_mask(head: int, task_positions: Tensor, task_length: Tensor) -> Tensor:
    """Which tokens of the padded prompt are real: the `head` tokens before the task, then the task's own."""
    head_mask = torch.ones(head, dtype=torch.bool, device=task_positions.device)
    return torch.cat((head_mask, task_positions < task_length))[None]


class GrootLanguageModel(nn.Module):
    """Some language model layers; the first group inserts the image features, the last runs the action head's encoders.

    The program takes only what its layers read: the hidden states, the deepstack features added in its layer
    range, in the first group the task's embeddings, and in the last the state and the task's length.

    The task's padding follows every real token, so the causal mask already keeps it out of the real tokens'
    attention; the action head's self-attention, which attends both ways, leaves it out with the prompt mask.
    """

    def __init__(
        self,
        text_model: nn.Module,
        action_head: nn.Module,
        prompt: dict[str, Any],
        head_embeds: Tensor,
        layers: range,
        use_bf16: bool,
        num_deepstack: int,
    ):
        super().__init__()
        self.text_model, self.layers = text_model, layers
        self.last = layers.stop == len(text_model.layers)
        # GR00T reads the last layer's output before Qwen3-VL adds its deepstack features.
        self.num_deepstack = min(num_deepstack, len(text_model.layers) - 1) if layers.start == 0 else 0
        self.use_bf16 = use_bf16
        self.head = prompt["head"]
        image_mask = prompt["image_mask"]
        device = head_embeds.device
        for name in ("image_mask", "position_ids", "task_positions"):
            self.register_buffer(name, prompt[name].to(device))
        if layers.start == 0:
            # The image tokens' rows are zero, for the image features to be added there.
            self.register_buffer("head_embeds", head_embeds * ~image_mask[:, : self.head, None].to(device))
        if self.last:
            self.vlln = action_head.vlln
            self.vl_self_attention = action_head.vl_self_attention
            self.state_encoder = action_head.state_encoder
            # The weights keep only this robot's embodiment, which is then the first.
            self.register_buffer("embodiment_id", torch.zeros_like(prompt["embodiment_id"]).to(device))
            _select_embodiment(self.state_encoder, prompt["embodiment_id"])

    def forward(self, hidden: Tensor, *inputs: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        """`hidden` is the image features in the first group, else the previous group's hidden states.

        `inputs` is the deepstack features this layer range adds, in layer order; then the task's embeddings
        in the first group; then the state and the task's length in the last.
        """
        deepstack, inputs = list(inputs[: self.num_deepstack]), inputs[self.num_deepstack :]
        with torch.autocast(hidden.device.type, torch.bfloat16, enabled=self.use_bf16):
            if self.layers.start == 0:
                task_embeddings, *rest = inputs
                inputs = tuple(rest)
                # The prompt's rows in the dtype of the policy's token embeddings, as its own lookup gives them.
                text = torch.cat((self.head_embeds, task_embeddings[None].to(self.head_embeds.dtype)), dim=1)
                hidden = add_image_features(text, self.image_mask, hidden)
            hidden = qwen3_text_layers(
                self.text_model, hidden, None, self.image_mask, deepstack, self.layers, self.position_ids
            )
            if not self.last:
                return hidden
            state, task_length = inputs
            # GR00T reads the decoder output before Qwen's final norm.
            features = self.vlln(hidden).contiguous()
            prompt = _prompt_mask(self.head, self.task_positions, task_length)
            if not isinstance(self.vl_self_attention, nn.Identity):
                features = self.vl_self_attention(features, attention_mask=prompt)
            # As GR00T's own input step does, since autocast is off when use_bf16 is false.
            state = state.reshape(state.shape[0], 1, -1).to(self.state_encoder.layer1.W.dtype)
            return features, self.state_encoder(state, self.embodiment_id)


class _GivenKeysValues:
    """diffusers' default attention processor, `AttnProcessor2_0`, given the keys and values it would compute.

    `encoder_hidden_states` is the pair of what `to_k` and `to_v` make of the encoder's states, which
    `GrootKeysValues` computes once per chunk. The boolean mask becomes an additive float mask with the same
    meaning, which compilers fuse into their attention kernels more often.
    """

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None):
        key, value = encoder_hidden_states
        batch_size, _, inner_dim = key.shape
        query = attn.to_q(hidden_states)
        head_dim = inner_dim // attn.heads
        query, key, value = (
            x.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2) for x in (query, key, value)
        )
        bias = None
        if attention_mask is not None:
            bias = torch.zeros(attention_mask.shape, dtype=query.dtype, device=query.device)
            bias = bias.masked_fill(~attention_mask, torch.finfo(query.dtype).min)[:, None, None, :]
        hidden_states = F.scaled_dot_product_attention(
            query, key, value, attn_mask=bias, dropout_p=0.0, is_causal=False
        )
        hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        hidden_states = attn.to_out[1](attn.to_out[0](hidden_states.to(query.dtype)))
        return hidden_states


class GrootKeysValues(nn.Module):
    """The keys and values the diffusion model's cross-attention blocks `cross` make of the vision-language features.

    They are the same in every denoising step, so the chain computes them once per chunk, here.
    """

    def __init__(self, action_head: nn.Module, cross: list[int], use_bf16: bool):
        super().__init__()
        blocks = action_head.model.transformer_blocks
        self.keys = nn.ModuleList(blocks[i].attn1.to_k for i in cross)
        self.values = nn.ModuleList(blocks[i].attn1.to_v for i in cross)
        self.use_bf16 = use_bf16

    def forward(self, vl_embeds: Tensor) -> tuple[Tensor, ...]:
        with torch.autocast(vl_embeds.device.type, torch.bfloat16, enabled=self.use_bf16):
            vl_embeds = vl_embeds.contiguous()
            return tuple(
                x for k, v in zip(self.keys, self.values, strict=True) for x in (k(vl_embeds), v(vl_embeds))
            )


class GrootStep(nn.Module):
    """Some diffusion blocks of one denoising step.

    The first group encodes the noisy actions. The last returns the next actions, with the Euler update
    inside, so the rollout does no arithmetic between programs. The cross-attention blocks take the keys and
    values `GrootKeysValues` computed for them.
    """

    def __init__(
        self,
        action_head: nn.Module,
        prompt: dict[str, Any],
        start: int,
        stop: int,
        cross: list[int],
        use_bf16: bool,
        dt: float,
        dtype: torch.dtype,
        actions_dtype: torch.dtype,
    ):
        super().__init__()
        model = action_head.model
        self.start, self.stop, self.last = start, stop, stop == len(model.transformer_blocks)
        self.dt = dt
        # Only this group's blocks are loaded; the others are None.
        self.model = model
        self.cross = [i for i in cross if start <= i < stop]
        for i in self.cross:
            attn = model.transformer_blocks[i].attn1
            attn.set_processor(_GivenKeysValues())
            # GrootKeysValues holds these projections; the step only reads what they compute.
            del attn.to_k, attn.to_v
        self.use_bf16 = use_bf16
        self.dtype, self.actions_dtype = dtype, actions_dtype
        self.horizon = action_head.action_horizon
        self.head = prompt["head"]
        device = prompt["embodiment_id"].device
        self.register_buffer("image_mask", prompt["image_mask"].to(device))
        self.register_buffer("task_positions", prompt["task_positions"].to(device))
        # The weights keep only this robot's embodiment, which is then the first.
        self.register_buffer("embodiment_id", torch.zeros_like(prompt["embodiment_id"]))
        if start == 0:
            self.action_encoder = action_head.action_encoder
            self.position_embedding = (
                action_head.position_embedding if action_head.config.add_pos_embed else None
            )
            _select_embodiment(self.action_encoder, prompt["embodiment_id"])
        if self.last:
            self.action_decoder = action_head.action_decoder
            _select_embodiment(self.action_decoder, prompt["embodiment_id"])

    def forward(self, *inputs: Tensor) -> Tensor:
        """`inputs` is the key and value of each cross-attention block, then by group, then the timestep and the
        task's length.

        - The first group, also when it is the only one: the state features and the noisy actions.
        - A later group: the previous group's hidden states, and the noisy actions in the last.
        """
        keys_values, inputs = inputs[: 2 * len(self.cross)], inputs[2 * len(self.cross) :]
        given = {block: keys_values[2 * n : 2 * n + 2] for n, block in enumerate(self.cross)}
        *rest, timestep, task_length = inputs
        # The policy attends to every token of its unpadded prompt; the padding stays out of every cross-attention.
        prompt = _prompt_mask(self.head, self.task_positions, task_length)
        with torch.autocast(task_length.device.type, torch.bfloat16, enabled=self.use_bf16):
            if self.start == 0:
                state_features, x_t = rest
                hidden = self.action_encoder(x_t[None].to(self.actions_dtype), timestep, self.embodiment_id)
                if self.position_embedding is not None:
                    positions = torch.arange(hidden.shape[1], device=hidden.device)
                    hidden = hidden + self.position_embedding(positions)[None]
                hidden = torch.cat((state_features, hidden), dim=1)
            elif self.last:
                hidden, x_t = rest
            else:
                (hidden,) = rest
            hidden, temb = hidden.contiguous(), self.model.timestep_encoder(timestep).to(self.dtype)
            masks = self.model.encoder_masks(self.image_mask, prompt)
            for index in range(self.start, self.stop):
                hidden = self.model.run_block(index, hidden, given.get(index), temb, masks[index])
            if not self.last:
                return hidden
            prediction = self.action_decoder(self.model.output(hidden, temb), self.embodiment_id)
            # As the policy, hold the noisy actions in the dtype of its vision-language features.
            update = self.dt * prediction[0, -self.horizon :]
            return (x_t.to(self.actions_dtype) + update.to(self.actions_dtype)).float()


def _n17_action_scale(decode: GrootN17ActionDecodeStep) -> np.ndarray:
    """Robot units per normalized unit of each decoded action, at the chunk step where it is largest.

    A relative end-effector pose turns its xyz by the state's rotation, which mixes the axes, so they share
    the largest of their scales; its rotation is made of unit vectors, so its scale is 1.
    """

    def scale_between(low: np.ndarray, high: np.ndarray) -> np.ndarray:
        bounds = torch.from_numpy(low), torch.from_numpy(high)
        return measure_action_scale(lambda value: _unnormalize_min_max(torch.tensor(value), *bounds))

    action = cast(dict, decode.modality_config)["action"]
    scales = []
    for key, config in zip(action["modality_keys"], action["action_configs"], strict=True):
        low, high = _n1_7_decode_stats_for_action(
            cast(dict, decode.raw_stats),
            key,
            config,
            use_relative_action=decode.use_relative_action,
            use_percentiles=decode.use_percentiles,
        )
        scale = scale_between(low, high)
        scale = scale.reshape(-1, scale.shape[-1]).max(0)
        relative = decode.use_relative_action and config_value(config.get("rep")) == "relative"
        if relative and config_value(config.get("type")) == "eef":
            scale[:3], scale[3:] = scale[:3].max(), 1
        scales.append(scale)
    return np.concatenate(scales)[: decode.env_action_dim or None]


class _N17ChunkActions(ChunkActions):
    """The end of the chain for a checkpoint that decodes with `GrootN17ActionDecodeStep`, which reads the state
    its packing step kept."""

    def __init__(self, postprocessor: PolicyProcessorPipeline, execution_steps: int, action_dim: int):
        super().__init__(postprocessor, execution_steps, action_dim)
        decode = _step(postprocessor, GrootN17ActionDecodeStep)
        self.relative_step = decode.pack_step if decode.use_relative_action else None


def _prompt_ops(formalize: bool) -> list[list[str]]:
    """GR00T's processor text as prompt ops: `prepare_n1_7_language_batch`, then the chat template's tail."""
    ops = [["default", DEFAULT_TASK]]
    if formalize:
        # The encoding step fills a task the cleaning emptied with the default again, as it is.
        ops += [["lower"], ["keep", "alnum", "space", "_"], ["default", DEFAULT_TASK]]
    return [*ops, ["template", TASK_TEMPLATE]]


def _step(pipeline: PolicyProcessorPipeline, step_type: type) -> Any:
    found = pipeline.get_step(step_type)
    if found is None:
        raise ValueError(f"The saved processor has no {step_type.__name__}, so it is not a GR00T N1.7 one.")
    return found


def _free_memory() -> None:
    """Return freed GPU memory to the next part."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
