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

"""pi0, pi0.5 and pi0-FAST load an OpenPI checkpoint without a random start of the weights it holds."""

import weakref

import pytest
import torch
from safetensors import SafetensorError
from safetensors.torch import save_file

pytest.importorskip("transformers")
pytest.importorskip("scipy")

import transformers.utils  # noqa: E402

from lerobot.configs.types import FeatureType, PolicyFeature  # noqa: E402
from lerobot.policies.pi0 import PI0Config, PI0Policy, modeling_pi0  # noqa: E402
from lerobot.policies.pi0_fast import PI0FastConfig, PI0FastPolicy, modeling_pi0_fast  # noqa: E402
from lerobot.policies.pi05 import PI05Config, PI05Policy, modeling_pi05  # noqa: E402

POLICIES = {
    PI0Policy: (PI0Config, modeling_pi0),
    PI05Policy: (PI05Config, modeling_pi05),
    PI0FastPolicy: (PI0FastConfig, modeling_pi0_fast),
}
EMBED_TOKENS = "model.paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
LM_HEAD = "model.paligemma_with_expert.paligemma.lm_head.weight"
PROJECTOR = "model.paligemma_with_expert.paligemma.model.multi_modal_projector.linear"


class Tokenizer:
    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()


@pytest.fixture(params=POLICIES, ids=lambda policy_cls: policy_cls.name)
def policy_cls(request):
    return request.param


@pytest.fixture
def config(policy_cls, monkeypatch):
    """The config of a policy with a few million weights instead of billions."""
    config_cls, module = POLICIES[policy_cls]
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
    config = config_cls(image_resolution=(28, 28), device="cpu", dtype=torch.bfloat16)
    config.input_features = {
        "observation.images.base_0_rgb": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 28, 28)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(8,)),
    }
    config.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(8,))}
    return config


def save(policy, path, **changes):
    """Save the weights as the published checkpoints name them, and return what loading them gives.

    Those have no "model." in front, SigLIP's names from before transformers 5.6, and the token embeddings only
    as `lm_head`. A weight that `changes` sets to None is left out.
    """
    weights = policy.state_dict()
    weights[EMBED_TOKENS] = weights[LM_HEAD]
    saved = {name: weight.float() for name, weight in weights.items() if name != EMBED_TOKENS} | changes
    saved = {
        name.removeprefix("model.").replace("vision_tower.", "vision_tower.vision_model."): weight
        for name, weight in saved.items()
        if weight is not None
    }
    save_file(saved, path / "model.safetensors")
    return weights


def test_complete_checkpoint_loads_without_a_random_start(policy_cls, config, tmp_path):
    policy = policy_cls(config)
    weights = save(policy, tmp_path)
    random_state = torch.get_rng_state()

    loaded = policy_cls.from_pretrained(tmp_path, config=config)

    torch.testing.assert_close(loaded.state_dict(), weights, rtol=0, atol=0)
    torch.testing.assert_close(dict(loaded.named_buffers()), dict(policy.named_buffers()), rtol=0, atol=0)
    assert torch.equal(torch.get_rng_state(), random_state)


def test_weights_the_checkpoint_does_not_fill_keep_their_random_start(
    policy_cls, config, tmp_path, caplog, monkeypatch
):
    changes = {f"{PROJECTOR}.bias": None, f"{PROJECTOR}.weight": torch.ones(2, 2)}
    weights = save(policy_cls(config), tmp_path, **changes)
    torch.manual_seed(0)
    fresh = policy_cls(config).state_dict()
    torch.manual_seed(0)
    built, init = [], policy_cls.__init__

    def init_alone(self, *args, **kwargs):
        assert not any(policy() for policy in built), "two policies in memory"
        built.append(weakref.ref(self))
        init(self, *args, **kwargs)
        self.itself = lambda: self  # a compiled policy holds itself too

    monkeypatch.setattr(policy_cls, "__init__", init_alone)

    loaded = policy_cls.from_pretrained(tmp_path, config=config)

    expected = weights | {name: fresh[name] for name in changes}
    torch.testing.assert_close(loaded.state_dict(), expected, rtol=0, atol=0)
    assert all(name in caplog.text for name in changes)


@pytest.mark.parametrize("policy_cls", [PI05Policy])
def test_pi05_starts_its_memory_projection_at_random(policy_cls, config, tmp_path):
    save(policy_cls(config), tmp_path)
    config.use_proprioceptive_memory = True
    torch.manual_seed(0)
    fresh = policy_cls(config).model.proprio_history_proj
    torch.manual_seed(0)

    loaded = policy_cls.from_pretrained(tmp_path, config=config).model.proprio_history_proj

    assert torch.equal(loaded.weight, fresh.weight) and torch.equal(loaded.bias, fresh.bias)


def test_missing_or_broken_checkpoint_raises(policy_cls, config, tmp_path):
    with pytest.raises(OSError, match="model.safetensors"):
        policy_cls.from_pretrained(tmp_path, config=config)
    (tmp_path / "model.safetensors").write_bytes(b"not a safetensors file")
    with pytest.raises(SafetensorError):
        policy_cls.from_pretrained(tmp_path, config=config)


def test_download_options_reach_the_weights(policy_cls, config, tmp_path, monkeypatch):
    save(policy_cls(config), tmp_path)
    given = []

    def cached_file(*args, **kwargs):
        given.append(kwargs)
        return tmp_path / "model.safetensors"

    monkeypatch.setattr(transformers.utils, "cached_file", cached_file)
    options = {
        "force_download": True,
        "token": "secret",
        "cache_dir": "/cache",
        "local_files_only": True,
        "revision": "v1",
    }

    policy_cls.from_pretrained("someone/policy", config=config, **options)

    assert given == [options]
