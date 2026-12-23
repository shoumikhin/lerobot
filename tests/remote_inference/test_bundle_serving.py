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

"""`lerobot-policy-server` serving a bundle from `lerobot-export`, run by the NumPy test runtime."""

import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from lerobot.bundle.manifest import MANIFEST, TEST_CASE
from lerobot.inference import FeatureSpec, ObservationSnapshot
from lerobot.policies import RTCConfig
from lerobot.remote_inference import deployment
from lerobot.remote_inference.configs import ExecutionConfig, LanguageConfig, ModelConfig, ServerConfig
from lerobot.remote_inference.deployment import load_deployment
from lerobot.transport.zenoh import ZenohConfig
from lerobot.utils.constants import ACTION, OBS_STATE
from tests.export.numpy_bundle import make_numpy_bundle
from tests.export.test_engine import _first_runs_bundle

SEMANTICS = "test-units-v1"
MOTORS = ("motor_1.pos", "motor_2.pos", "motor_3.pos")
STATE = np.array([1.0, 2.0, 3.0], np.float32)


@pytest.fixture
def bundle(tmp_path):
    """A bundle whose chunk is the state, then twice the state."""
    return make_numpy_bundle(tmp_path / "bundle")


@pytest.fixture
def carrying_bundle(bundle):
    """That bundle, whose chunk is of a carried total: twice the state at the first chunk, doubled at each later one."""
    np.save(bundle / "double.npy", np.float32(2))
    double = {"program": "double", "inputs": [OBS_STATE], "outputs": ["total"]}
    manifest = json.loads((bundle / MANIFEST).read_text())
    model = {**manifest["runs"][0], "inputs": ["total"]}
    manifest["programs"]["double"] = {"file": "double.npy"}
    manifest |= {"first_runs": [[double, model]], "runs": [{**double, "inputs": ["total"]}, model]}
    (bundle / MANIFEST).write_text(json.dumps({**manifest, "carry": ["total"]}))
    # Two chunks of two ticks each.
    actions = np.outer(np.array([2, 4, 4, 8], np.float32), STATE)
    save_file({OBS_STATE: np.stack([STATE] * 4), ACTION: actions}, bundle / TEST_CASE)
    return bundle


def server_config(bundle: Path, **changes) -> ServerConfig:
    settings = {
        "deployment": "bundle",
        "model": ModelConfig(str(bundle)),
        "semantics": SEMANTICS,
        "features": [FeatureSpec(OBS_STATE, (3,), "float32", names=MOTORS, semantics=SEMANTICS)],
        "action_feature": FeatureSpec(ACTION, (3,), "float32", names=MOTORS, semantics=SEMANTICS),
        "zenoh": ZenohConfig(listen_endpoints=["tcp/127.0.0.1:7447"]),
    }
    return ServerConfig(**(settings | changes))


def test_a_bundle_serves_its_chunk(bundle):
    runner, identity = load_deployment(server_config(bundle))
    assert runner.capabilities.prediction_steps == runner.capabilities.execution_steps == 2
    assert runner.capabilities.action_interval == 1 / 30
    assert identity.startswith("sha256:")
    (bundle / MANIFEST).write_text((bundle / MANIFEST).read_text() + "\n")
    assert load_deployment(server_config(bundle))[1] != identity
    chunk = runner.predict(ObservationSnapshot({OBS_STATE: STATE}, 0.0, ""))
    np.testing.assert_array_equal(chunk.canonical_actions, [STATE, 2 * STATE])
    assert chunk.execution_steps == 2


def test_an_invalidate_keeps_what_a_served_bundle_carries(carrying_bundle):
    """The server's invalidate (`full=False`) keeps the carried values, as a policy keeps its planner."""
    runner, _ = load_deployment(server_config(carrying_bundle))
    observation = ObservationSnapshot({OBS_STATE: STATE}, 0.0, "")
    np.testing.assert_array_equal(runner.predict(observation).canonical_actions, [2 * STATE, 4 * STATE])
    runner.reset(full=False)
    np.testing.assert_array_equal(runner.predict(observation).canonical_actions, [4 * STATE, 8 * STATE])
    runner.reset(full=True)
    np.testing.assert_array_equal(runner.predict(observation).canonical_actions, [2 * STATE, 4 * STATE])


def test_a_served_bundle_answers_no_text(bundle):
    runner, _ = load_deployment(server_config(bundle))
    with pytest.raises(ValueError, match="answers no text queries"):
        runner.query(ObservationSnapshot({OBS_STATE: STATE}, 0.0, ""), kind="subtask", text="What next?")


def test_a_bundle_refuses_action_names_other_than_its_own(tmp_path):
    bundle = make_numpy_bundle(tmp_path / "bundle", action_names=list(MOTORS[::-1]))
    with pytest.raises(
        ValueError, match=r"returns the actions \['motor_3.pos', 'motor_2.pos', 'motor_1.pos'\]"
    ):
        load_deployment(server_config(bundle))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        (
            {
                "execution": ExecutionConfig(
                    supported_modes=["chunk", "rtc_guided"], rtc=RTCConfig(enabled=True, mode="guided")
                )
            },
            "plain chunks only",
        ),
        ({"execution": ExecutionConfig(n_action_steps=1)}, "execution.n_action_steps"),
        ({"language": LanguageConfig(enabled=True)}, "no text model"),
    ],
)
def test_a_bundle_refuses_settings_that_change_the_policy(bundle, changes, message):
    with pytest.raises(ValueError, match=message):
        load_deployment(server_config(bundle, **changes))


def test_a_bundle_from_the_hub_is_refused(bundle, monkeypatch):
    # A Hub repo that gains an export.json would otherwise start running its programs at the next restart.
    monkeypatch.setattr(deployment, "resolve_artifact", lambda repo_or_path, revision: bundle)
    with pytest.raises(ValueError, match="only from a local folder"):
        load_deployment(server_config(bundle, model=ModelConfig("user/bundle")))


def test_a_bundle_that_keeps_past_frames_is_refused(bundle):
    manifest = json.loads((bundle / MANIFEST).read_text())
    (bundle / MANIFEST).write_text(json.dumps({**manifest, "history": {OBS_STATE: 2}}))
    with pytest.raises(ValueError, match="past control ticks"):
        load_deployment(server_config(bundle))


def test_a_bundle_that_keeps_only_the_current_frame_is_served(bundle):
    # A policy exported with n_obs_steps=1 lists its keys with one frame each.
    manifest = json.loads((bundle / MANIFEST).read_text())
    (bundle / MANIFEST).write_text(json.dumps({**manifest, "history": {OBS_STATE: 1}}))
    case = load_file(bundle / TEST_CASE)
    save_file({**case, OBS_STATE: case[OBS_STATE][None]}, bundle / TEST_CASE)
    runner, _ = load_deployment(server_config(bundle))
    chunk = runner.predict(ObservationSnapshot({OBS_STATE: STATE}, 0.0, ""))
    np.testing.assert_array_equal(chunk.canonical_actions, [STATE, 2 * STATE])


def test_a_bundle_whose_first_chunk_may_have_another_length_is_refused(tmp_path):
    with pytest.raises(ValueError, match="first chunks after a reset from a program of their own"):
        load_deployment(server_config(_first_runs_bundle(tmp_path / "bundle").path))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        (
            {"features": [FeatureSpec(OBS_STATE, (4,), "float32", semantics=SEMANTICS)]},
            r"reads observation.state \(3,\) \(features give \(4,\)\).*the bundle's names and shapes",
        ),
        (
            {"features": [FeatureSpec(OBS_STATE, (3,), "float32", names=MOTORS[::-1], semantics=SEMANTICS)]},
            "is a permutation of the action dispatch order",
        ),
        (
            {"action_feature": FeatureSpec(ACTION, (3,), "float64", names=MOTORS, semantics=SEMANTICS)},
            "float32 actions",
        ),
        (
            {
                "action_feature": FeatureSpec(
                    "action.joints", (3,), "float32", names=MOTORS, semantics=SEMANTICS
                )
            },
            "float32 actions named 'action'",
        ),
        (
            {"action_feature": FeatureSpec(ACTION, (3,), "float32", semantics=SEMANTICS)},
            "names of its action",
        ),
        (
            {"action_feature": FeatureSpec(ACTION, (2,), "float32", names=MOTORS[:2], semantics=SEMANTICS)},
            "returns 3 action components, not 2",
        ),
        (
            {
                "features": [
                    FeatureSpec(OBS_STATE, (3,), "float32", names=MOTORS, semantics=SEMANTICS),
                    FeatureSpec(
                        "observation.images.top", (8, 8, 3), "uint8", kind="rgb", semantics=SEMANTICS
                    ),
                ]
            },
            r"does not read the features \['observation.images.top'\]",
        ),
        (
            {"features": [FeatureSpec(OBS_STATE, (3,), "float64", names=MOTORS, semantics=SEMANTICS)]},
            r"takes observation.state as float32 \(not float64\)",
        ),
    ],
)
def test_a_bundle_refuses_a_contract_it_cannot_serve(bundle, changes, message):
    with pytest.raises(ValueError, match=message):
        load_deployment(server_config(bundle, **changes))
