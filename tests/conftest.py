"""Shared helpers: repo path on sys.path, and a runner for the pipeline scripts."""
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))   # lets tests import array_factor, beam_corrections, ...


def run_script(script, *args, expect_fail=False):
    """Run a repo script with the current interpreter from the repo root.

    Fails the test (showing the script's output) if the exit status isn't what was expected:
    0 normally, non-zero with expect_fail=True.
    """
    proc = subprocess.run(
        [sys.executable, str(REPO / script), *map(str, args)],
        cwd=REPO, capture_output=True, text=True, env={**os.environ, "MPLBACKEND": "Agg"},
    )
    failed = proc.returncode != 0
    assert failed == expect_fail, (f"{script} exited {proc.returncode} (expect_fail={expect_fail})\n"
                                   f"{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}")
    return proc
