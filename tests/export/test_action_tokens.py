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

"""A bundle's action tokens: the actions the bundle decodes from the tokens its programs generate."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

pytest.importorskip("transformers")
pytest.importorskip("tokenizers")
pytest.importorskip("scipy")

from lerobot.bundle.action_tokens import ActionDecoder  # noqa: E402
from lerobot.bundle.engine import BundleEngine  # noqa: E402
from lerobot.bundle.manifest import (  # noqa: E402
    ACTION_TOKENIZER,
    GENERATED_TOKENS,
    MANIFEST,
    TEST_CASE,
    ActionTokens,
    Bundle,
    ProgramFiles,
    ProgramRun,
)
from lerobot.policies.pi0_fast import PI0FastPolicy  # noqa: E402
from lerobot.utils.constants import ACTION  # noqa: E402
from tests.export.numpy_bundle import ScaleProgram, make_token_bundle  # noqa: E402
from tests.export.tiny_pi0_fast import (  # noqa: E402
    ACTION_DIM,
    HORIZON,
    TinyFastProcessor,
    save_fast_tokenizer,
)
from tests.torch_free import CHECK_BUNDLE, assert_runs_without_torch  # noqa: E402

REPO = Path(__file__).parents[2]
PREFIX, END = [2, 3], 1


@pytest.fixture
def token_bundle(tmp_path):
    """A bundle that generates `Action: `, FAST tokens, the end marker and a token after it, whose test case
    holds the actions pi0-FAST decodes from them."""
    save_fast_tokenizer(tmp_path / "fast")
    processor = TinyFastProcessor.from_pretrained(tmp_path / "fast")
    fast_ids = np.random.default_rng(0).integers(len(processor.bpe_tokenizer), size=3)
    spec = ActionTokens(
        id_offset=len(processor.bpe_tokenizer) + 9,
        end=END,
        start=PREFIX,
        min_token=processor.min_token,
        scale=processor.scale,
        horizon=HORIZON,
        action_dim=ACTION_DIM,
    )
    tokens = np.array([*PREFIX, *(spec.id_offset - fast_ids), END, 50])
    # The policy's own decoding, which reads only its FAST processor.
    actions = PI0FastPolicy.decode_actions_with_fast(
        SimpleNamespace(action_tokenizer=processor), [fast_ids.tolist()], HORIZON, ACTION_DIM
    )[0]
    tokenizer = processor.bpe_tokenizer.backend_tokenizer.to_str()
    return make_token_bundle(tmp_path / "bundle", tokenizer, spec, tokens, actions.astype(np.float32))


def _edit(path: Path, **changes) -> None:
    data = json.loads((path / MANIFEST).read_text())
    for key, value in changes.items():
        data[key] = {**data[key], **value} if isinstance(value, dict) else value
    (path / MANIFEST).write_text(json.dumps(data))


def test_the_bundle_check_decodes_the_tokens_without_torch(token_bundle, monkeypatch):
    path = token_bundle
    # The check does not look in the current folder, so the test runtime's module comes from PYTHONPATH.
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, [str(REPO), os.environ.get("PYTHONPATH")])))
    assert "Bundle test case: largest difference" in assert_runs_without_torch(CHECK_BUNDLE, str(path))


# A locale whose encoding is ASCII, which Python neither turns into UTF-8 nor overrides with its UTF-8 mode.
ASCII_LOCALE = {"LC_ALL": "C", "PYTHONCOERCECLOCALE": "0", "PYTHONUTF8": "0"}

WRITE_TOKENIZER = """
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from lerobot.export.bundle import write_bundle

folder = Path(sys.argv[1])
manifest = SimpleNamespace()
case = SimpleNamespace(
    frame={}, actions=np.zeros((1, 1), np.float32), noise=None, actions_mask=None
)
tokens = SimpleNamespace(tokenizer='{"\\u0120a": 1}')
write_bundle(SimpleNamespace(path=folder, manifest=manifest), case, action_tokens=tokens)
"""


@pytest.mark.skipif(sys.platform == "win32", reason="sets an ASCII locale through the environment")
def test_the_fast_tokenizer_is_written_and_read_as_utf8_in_an_ascii_locale(token_bundle, tmp_path):
    """Byte-level BPE vocabularies, such as FAST's, hold characters like U+0120 that ASCII cannot encode."""
    env = {**os.environ, **ASCII_LOCALE}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO), os.environ.get("PYTHONPATH")]))
    folder = tmp_path / "written"
    folder.mkdir()
    subprocess.run([sys.executable, "-c", WRITE_TOKENIZER, str(folder)], env=env, check=True)
    assert (folder / ACTION_TOKENIZER).read_bytes() == '{"\u0120a": 1}'.encode()
    path = token_bundle
    assert not (path / ACTION_TOKENIZER).read_bytes().isascii()
    subprocess.run(
        [sys.executable, "-m", "lerobot.scripts.lerobot_check_bundle", str(path)], env=env, check=True
    )


@pytest.mark.parametrize("end_index", [0, 3])
def test_decode_steps_stop_at_the_first_written_end(token_bundle, monkeypatch, end_index):
    path = token_bundle
    bundle = Bundle.read(path)
    spec = bundle.manifest.action_tokens
    spec.start = []
    tokens = np.load(path / "tokens.npy")
    tokens[tokens == END] = tokens[2]
    written = tokens.copy()
    written[end_index] = END
    np.save(path / "tokens.npy", written if end_index == 0 else tokens)
    np.save(path / "step.npy", np.int64(1))
    bundle.manifest.programs["step"] = ProgramFiles("step.npy")
    bundle.manifest.runs[1:1] = [ProgramRun("step", [GENERATED_TOKENS], [GENERATED_TOKENS])] * 5
    bundle.write()
    case = load_file(path / TEST_CASE)
    expected = ActionDecoder.read(path, spec)(written)
    save_file({**case, ACTION: expected}, path / TEST_CASE)

    steps = []
    execute = ScaleProgram.__call__

    def count_step(program, *inputs):
        if inputs and inputs[0].dtype == tokens.dtype:
            steps.append(1)
            if len(steps) == end_index:
                return (written,)
        return execute(program, *inputs)

    monkeypatch.setattr(ScaleProgram, "__call__", count_step)
    engine = BundleEngine(Bundle.read(path))
    assert len(steps) == end_index
    steps.clear()
    np.testing.assert_array_equal(
        engine.predict_chunk({k: v for k, v in case.items() if k != ACTION}), expected
    )
    assert len(steps) == end_index


def test_engine_refuses_tokens_that_do_not_start_as_the_policy_checks(token_bundle):
    path = token_bundle
    _edit(path, action_tokens={"start": PREFIX[::-1]})
    with pytest.raises(RuntimeError, match='do not start with "Action:"'):
        BundleEngine(Bundle.read(path))


@pytest.mark.parametrize(
    "change",
    [{"model": {"type": "WordPiece"}}, {"decoder": {"type": "Metaspace"}}, {"added_tokens": [{"id": 0}]}],
)
def test_decoder_refuses_what_it_cannot_decode_as_the_policy_does(token_bundle, change):
    path = token_bundle
    spec = Bundle.read(path).manifest.action_tokens
    tokenizer = json.loads((path / ACTION_TOKENIZER).read_text(encoding="utf-8")) | change
    with pytest.raises(ValueError, match="must be a byte-level BPE without added tokens"):
        ActionDecoder(tokenizer, spec)


def test_the_bundle_decodes_every_token_as_the_policy_does():
    """Also a space before punctuation: Transformers 5 ignores `clean_up_tokenization_spaces` for a BPE tokenizer."""
    from tokenizers import ByteLevelBPETokenizer
    from tokenizers.trainers import BpeTrainer
    from transformers import PreTrainedTokenizerFast

    # As wide as FAST's: the text can hold a space before a period, and one token alone may be no UTF-8.
    alphabet = [chr(i) for i in range(400)]
    bpe = ByteLevelBPETokenizer()
    trainer = BpeTrainer(vocab_size=500, initial_alphabet=alphabet, show_progress=False)
    bpe._tokenizer.train_from_iterator(["".join(alphabet)], trainer=trainer)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=bpe, clean_up_tokenization_spaces=True)
    text = tokenizer.encode("a . b , c ! d", add_special_tokens=False)
    processor = TinyFastProcessor(tokenizer, min_token=-20, scale=10.0)
    spec = ActionTokens(
        id_offset=len(tokenizer) + 9,
        end=END,
        start=PREFIX,
        min_token=processor.min_token,
        scale=processor.scale,
        horizon=HORIZON,
        action_dim=ACTION_DIM,
    )
    decoder = ActionDecoder(json.loads(tokenizer.backend_tokenizer.to_str()), spec)
    # Also an id below FAST's own, and each token alone.
    for fast_ids in [text, [5, -7, 6], *([i] for i in range(len(tokenizer)))]:
        actions = PI0FastPolicy.decode_actions_with_fast(
            SimpleNamespace(action_tokenizer=processor), [fast_ids], HORIZON, ACTION_DIM
        )[0]
        tokens = np.array([*PREFIX, *(spec.id_offset - np.array(fast_ids)), END])
        np.testing.assert_allclose(decoder(tokens), actions, rtol=1e-6, atol=1e-6)
