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

"""What the export tests that compile with a real backend need, as one skip mark per backend.

Each mark's reason names what its tests need and the installed versions. It always names ExecuTorch, and
a CUDA GPU for a CUDA backend, so the test is marked `executorch` and `gpu` whether it skips or not (see
`tests/conftest.py`).
"""

from importlib.metadata import PackageNotFoundError, version

import pytest
import torch
from packaging.version import Version

from lerobot.utils.import_utils import is_package_available


def _installed(package: str) -> str:
    try:
        return version(package)
    except PackageNotFoundError:
        return "none"


# ExecuTorch 1.6 reads programs traced by PyTorch 2.15 or newer.
EXECUTORCH = is_package_available("executorch") and Version(torch.__version__).release >= (2, 15)
INSTALLED = f"installed: PyTorch {torch.__version__}, ExecuTorch {_installed('executorch')}"

needs_executorch = pytest.mark.skipif(
    not EXECUTORCH, reason=f"needs ExecuTorch 1.6 and PyTorch 2.15 ({INSTALLED})"
)
