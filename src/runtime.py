"""Process-level helpers for long runs."""

import os
import subprocess
import sys


def keep_awake():
    """Stop macOS from sleeping until this process exits.

    `caffeinate -w <pid>` exits on its own when we do, so nothing needs cleaning up.
    -i blocks idle sleep; -s blocks system sleep while on AC power. Closing the lid
    still sleeps a laptop with no external display.
    """
    if sys.platform != "darwin":
        return
    subprocess.Popen(
        ["caffeinate", "-i", "-s", "-w", str(os.getpid())],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
