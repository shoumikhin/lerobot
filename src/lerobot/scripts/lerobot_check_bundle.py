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

"""Check a bundle on this machine: `lerobot-check-bundle <bundle folder>`.

It loads the programs and replays the test case as `lerobot-rollout` does before the robot moves, and exits
with an error if the actions differ by more than the bundle's tolerance. Like every installed command, it does
not look for modules in the current folder, so a .py file shipped with a bundle does not load even when the
command starts inside the bundle's folder, unless PYTHONPATH names that folder, as an empty entry does.
"""

import argparse
import logging
import sys

from lerobot.bundle import Bundle, BundleEngine, is_bundle
from lerobot.utils.utils import init_logging


def main() -> None:
    """Entry point of `lerobot-check-bundle`."""
    parser = argparse.ArgumentParser(description="Check a bundle on this machine.")
    parser.add_argument("bundle", help="the folder that lerobot-export wrote")
    folder = parser.parse_args().bundle
    if not is_bundle(folder):
        parser.error(f"{folder} is not a bundle: it has no export.json.")
    init_logging()
    BundleEngine(Bundle.read(folder))
    if "torch" in sys.modules:
        logging.warning(
            "Running this bundle loads PyTorch, whose memory the robot's process then lacks for the policy."
        )


if __name__ == "__main__":
    main()
