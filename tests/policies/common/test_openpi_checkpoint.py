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

"""pi0, pi0.5 and pi0-FAST load a complete checkpoint without a random start of its weights."""

from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from safetensors import SafetensorError
from safetensors.torch import save_file
from torch.multiprocessing.reductions import StorageWeakRef

pytest.importorskip("transformers")
pytest.importorskip("scipy")

import transformers  # noqa: E402

from lerobot.configs import policies  # noqa: E402
from lerobot.policies import pretrained  # noqa: E402
from lerobot.policies.common.openpi_checkpoint import convert_openpi_state_dict  # noqa: E402
from lerobot.policies.pi0 import PI0Policy, modeling_pi0  # noqa: E402
from lerobot.policies.pi0_fast import PI0FastPolicy, modeling_pi0_fast  # noqa: E402
from lerobot.policies.pi05 import PI05Policy, modeling_pi05  # noqa: E402

MODULES = {PI0Policy: modeling_pi0, PI05Policy: modeling_pi05, PI0FastPolicy: modeling_pi0_fast}
EMBED_TOKENS = "model.paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
LM_HEAD = "model.paligemma_with_expert.paligemma.lm_head.weight"
PROJECTOR = "model.paligemma_with_expert.paligemma.model.multi_modal_projector.linear.weight"


class Tokenizer:
    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()


@pytest.fixture(params=MODULES, ids=lambda policy_cls: policy_cls.name)
def policy_cls(request):
    return request.param


@pytest.fixture
def config(policy_cls, monkeypatch):
    """The config of a policy with a few million weights instead of billions."""
    module = MODULES[policy_cls]
    gemma = module.GemmaConfig(width=16, depth=1, mlp_dim=32, num_heads=1, num_kv_heads=1, head_dim=16)
    monkeypatch.setattr(module, "get_gemma_config", lambda variant: gemma)
    vision = {
        "model_type": "siglip_vision_model",
        "hidden_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "vision_use_head": False,
    }
    configs = {
        "paligemma": lambda: transformers.PaliGemmaConfig(vision_config=vision),
        "gemma": module.CONFIG_MAPPING["gemma"],
    }
    monkeypatch.setattr(module, "CONFIG_MAPPING", configs)
    if policy_cls is PI0FastPolicy:
        monkeypatch.setattr(module, "AutoProcessor", Tokenizer)
        monkeypatch.setattr(module, "AutoTokenizer", Tokenizer)
    return policy_cls.config_class(image_resolution=(28, 28), device="cpu", dtype=torch.bfloat16)


def save_openpi(policy, path, **changes):
    """Save the weights with other names that the loaders accept, and return what a policy gets from them.

    The names have no "model." in front, SigLIP's are from before transformers 5.6, pi0's time layers have the
    names of pi0.5's and the other way round, and the token embeddings are only there as `lm_head`. `changes`
    replaces weights, or leaves out those that are None.
    """
    weights = policy.state_dict()
    weights[EMBED_TOKENS] = weights[LM_HEAD]
    saved = {name: weight.float() for name, weight in weights.items() if name != EMBED_TOKENS} | changes
    time_layers = ("action_time_mlp", "time_mlp")
    if isinstance(policy, PI05Policy):
        time_layers = time_layers[::-1]
    saved = {
        name.removeprefix("model.")
        .replace("vision_tower.", "vision_tower.vision_model.")
        .replace(*time_layers): weight
        for name, weight in saved.items()
        if weight is not None
    }
    save_file(saved, path / "model.safetensors")
    return weights


def save_lerobot(policy, path):
    """Save the weights as LeRobot does, here in several files."""
    policy._max_shard_size = 100_000
    policy.save_pretrained(path)
    assert len(list(path.glob("*.safetensors"))) > 1
    return policy.state_dict()


@pytest.mark.parametrize("save", [save_openpi, save_lerobot])
def test_complete_checkpoint_loads_without_a_random_start(policy_cls, config, save, tmp_path):
    policy = policy_cls(config)
    weights = save(policy, tmp_path)
    random_state = torch.get_rng_state()

    loaded = policy_cls.from_pretrained(tmp_path, config=config)

    torch.testing.assert_close(loaded.state_dict(), weights, rtol=0, atol=0)
    torch.testing.assert_close(dict(loaded.named_buffers()), dict(policy.named_buffers()), rtol=0, atol=0)
    assert torch.equal(torch.get_rng_state(), random_state)


def test_lm_head_fills_in_for_token_embeddings_that_are_not_saved(policy_cls, config):
    policy, lm_head = policy_cls(config), torch.ones(1)

    # Not a copy, which would take 2 GiB for the real table.
    assert convert_openpi_state_dict(policy, {LM_HEAD: lm_head})[EMBED_TOKENS] is lm_head


@pytest.mark.parametrize(
    ("saved", "warning"),
    [
        (None, f"Missing key(s) when loading model: ['{PROJECTOR}']"),
        (
            torch.ones(2, 3),
            "Key(s) with another shape (checkpoint, policy) when loading model: "
            f"{{'{PROJECTOR}': ((2, 3), (2048, 16))}}",
        ),
    ],
    ids=["missing", "another_shape"],
)
def test_weight_the_checkpoint_does_not_fill_keeps_its_random_start(
    policy_cls, config, saved, warning, tmp_path, caplog, monkeypatch
):
    weights = save_openpi(policy_cls(config), tmp_path, **{PROJECTOR: saved, "old_statistics": torch.ones(1)})
    torch.manual_seed(0)
    fresh = policy_cls(config).state_dict()
    torch.manual_seed(0)
    earlier, init = [], policy_cls.__init__

    def init_alone(self, *args, **kwargs):
        assert all(weight.expired() for weight in earlier), "two policies in memory"
        init(self, *args, **kwargs)
        earlier.extend(StorageWeakRef(weight.untyped_storage()) for weight in self.parameters())
        model = self.model
        model.itself = lambda: model  # as a compiled model does

    monkeypatch.setattr(policy_cls, "__init__", init_alone)

    loaded = policy_cls.from_pretrained(tmp_path, config=config)

    torch.testing.assert_close(loaded.state_dict(), weights | {PROJECTOR: fresh[PROJECTOR]}, rtol=0, atol=0)
    assert [record.getMessage() for record in caplog.records if "when loading model" in record.message] == [
        warning,
        "Unexpected key(s) when loading model: ['model.old_statistics']",
    ]


def random_buffer():
    torch.manual_seed(0)
    return torch.nn.init.normal_(torch.zeros(4))


def layer_of_another_thread():
    torch.manual_seed(0)
    with ThreadPoolExecutor(1) as thread:
        return thread.submit(torch.nn.Linear, 4, 4).result().weight


@pytest.mark.parametrize("build", [random_buffer, layer_of_another_thread])
@pytest.mark.parametrize("policy_cls", [PI0Policy])
def test_only_the_weights_of_the_policy_skip_their_random_start(
    policy_cls, config, build, tmp_path, monkeypatch
):
    policy_cls(config).save_pretrained(tmp_path)
    init, built = policy_cls.__init__, []

    def init_and_build(self, *args, **kwargs):
        init(self, *args, **kwargs)
        built.append(build())

    monkeypatch.setattr(policy_cls, "__init__", init_and_build)

    policy_cls.from_pretrained(tmp_path, config=config)

    assert torch.equal(built[0], build())


def test_checkpoint_without_the_weights_raises(policy_cls, config, tmp_path):
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        policy_cls.from_pretrained(tmp_path, config=config)
    (tmp_path / "model.safetensors").write_bytes(b"not a safetensors file")
    with pytest.raises(SafetensorError):
        policy_cls.from_pretrained(tmp_path, config=config)
    save_file({"another_model": torch.ones(1)}, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="has no weights"):
        policy_cls.from_pretrained(tmp_path, config=config)


def test_download_options_reach_the_config_and_the_weights(policy_cls, config, tmp_path, monkeypatch):
    policy_cls(config).save_pretrained(tmp_path)
    options = {
        "force_download": True,
        "token": "secret",
        "cache_dir": "/cache",
        "local_files_only": True,
        "revision": "v1",
    }
    given = {}

    def hf_hub_download(repo_id, filename, **kwargs):
        given[filename] = {name: kwargs[name] for name in options}
        return str(tmp_path / filename)

    monkeypatch.setattr(policies, "hf_hub_download", hf_hub_download)
    monkeypatch.setattr(pretrained, "hf_hub_download", hf_hub_download)

    policy_cls.from_pretrained("someone/policy", **options)

    assert given == {"config.json": options, "model.safetensors": options}
