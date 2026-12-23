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

"""The recipes that export a policy as a chain of programs, end to end on tiny checkpoints with the test
backend: for a new frame and each task, the bundle plays the chunk that the PyTorch policy predicts from the
same noise."""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")

from lerobot.bundle.manifest import Bundle  # noqa: E402
from lerobot.configs import PreTrainedConfig  # noqa: E402
from lerobot.policies import make_pre_post_processors  # noqa: E402
from lerobot.policies.factory import get_policy_class  # noqa: E402
from tests.export import (  # noqa: E402
    tiny_smolvla,
)
from tests.export.torch_backend import export_in_this_process, play_beside_policy  # noqa: E402

TASK = "pick up the cube"


@dataclass
class Chain:
    """A tiny checkpoint that `save` writes into a folder, and how its export runs and plays.

    `tiny` patches the policy's class for the tiny checkpoint. The bundle is exported with the first of `tasks` and
    `args`, and plays each of them. `programs` are its program names, `lora` the modules of a PEFT adapter for it,
    and `check` checks what else it holds.
    """

    save: Callable[[Path, pytest.MonkeyPatch], Path]
    tasks: tuple[str, ...]
    programs: list[str]
    args: tuple[str, ...] = ()
    tiny: Callable[[pytest.MonkeyPatch], None] | None = None
    lora: list[str] | None = None
    check: Callable[[torch.nn.Module, Bundle], None] | None = None
    marks: tuple[pytest.MarkDecorator, ...] = ()


def save_smolvla(folder: Path, patch: pytest.MonkeyPatch) -> Path:
    tiny_smolvla.save_checkpoint(folder / "checkpoint", patch)
    return folder / "checkpoint"


def programs_hold_only_their_weights(
    owners: dict[str, tuple[str, ...]], transformed: tuple[str, ...] = ()
) -> Callable[[torch.nn.Module, Bundle], None]:
    """A check that each program holds the parameters of the modules `owners` names for it and no other
    parameter of the policy, found by value among its weights and constants. A part boundary that moves, or
    a weight copied into a second program, fails it. `transformed` names parameters a program holds computed
    into another form, which no value matches."""

    def key(tensor: torch.Tensor) -> tuple:
        tensor = tensor.detach().contiguous()
        return tuple(tensor.shape), tensor.dtype, tensor.reshape(-1).view(torch.uint8).numpy().tobytes()

    def check(policy: torch.nn.Module, bundle: Bundle) -> None:
        parameters = {key(p) for p in policy.parameters()}
        for name, files in bundle.manifest.programs.items():
            program = torch.export.load(bundle.path / files.file)
            constants = [t for t in program.constants.values() if isinstance(t, torch.Tensor)]
            held = Counter(k for k in map(key, [*program.state_dict.values(), *constants]) if k in parameters)
            own = Counter(
                key(p)
                for module in owners.get(name, ())
                for parameter, p in policy.get_submodule(module).named_parameters()
                if not any(part in parameter for part in transformed)
            )
            assert held == own, name

    return check


ACTION_PROJECTIONS = ("model.action_in_proj", "model.action_out_proj")
VLM = "model.vlm_with_expert.vlm.model"
smolvla_programs_hold_only_their_weights = programs_hold_only_their_weights(
    {
        "embed": (
            f"{VLM}.vision_model",
            f"{VLM}.connector",
            f"{VLM}.text_model.embed_tokens",
            "model.state_proj",
        ),
        "language_model": (f"{VLM}.text_model.layers", f"{VLM}.text_model.norm"),
        "step": (
            "model.vlm_with_expert.lm_expert",
            *ACTION_PROJECTIONS,
            "model.action_time_mlp_in",
            "model.action_time_mlp_out",
        ),
    }
)
CHAINS = {
    "smolvla": Chain(
        save_smolvla,
        tasks=(TASK,),
        programs=["actions", "embed", "language_model", "step"],
        tiny=tiny_smolvla.use_tiny_smolvla,
        check=smolvla_programs_hold_only_their_weights,
    ),
}


@pytest.fixture(
    scope="module", params=[pytest.param(name, marks=chain.marks) for name, chain in CHAINS.items()]
)
def exported(request, tmp_path_factory):
    chain, folder = CHAINS[request.param], tmp_path_factory.mktemp(request.param)
    with pytest.MonkeyPatch.context() as patch:
        checkpoint = chain.save(folder, patch)
        bundle = export_in_this_process(
            checkpoint, folder / "bundle", f"--task={chain.tasks[0]}", *chain.args
        )
    return chain, checkpoint, bundle


def test_the_bundle_plays_the_chunk_the_policy_predicts(exported, monkeypatch):
    """Another frame than the export's test case, and each task."""
    chain, checkpoint, bundle = exported
    if chain.tiny is not None:
        chain.tiny(monkeypatch)
    policy = get_policy_class(PreTrainedConfig.from_pretrained(checkpoint).type).from_pretrained(checkpoint)
    processors = make_pre_post_processors(policy.config, pretrained_path=str(checkpoint))
    chunks = [play_beside_policy(bundle, policy, *processors, task) for task in chain.tasks]
    for played, expected in chunks:
        np.testing.assert_allclose(played, expected, rtol=0, atol=bundle.manifest.tolerance)
    if len(chunks) > 1:
        # The task changes the actions by more than the tolerance, so the comparison would catch a program that
        # ignored it.
        assert np.abs(chunks[1][1] - chunks[0][1]).max() > bundle.manifest.tolerance
    assert sorted(bundle.manifest.programs) == chain.programs
    if chain.check is not None:
        chain.check(policy, bundle)
