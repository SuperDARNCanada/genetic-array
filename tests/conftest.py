"""Shared helpers: repo path on sys.path, and a runner for the pipeline scripts."""
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))   # lets tests import array_factor, beam_corrections_updated, ...


def run_script(script, *args):
    """Run a repo script with the current interpreter from the repo root; fail with its output on error."""
    proc = subprocess.run(
        [sys.executable, str(REPO / script), *map(str, args)],
        cwd=REPO, capture_output=True, text=True, env={**os.environ, "MPLBACKEND": "Agg"},
    )
    assert proc.returncode == 0, f"{script} exited {proc.returncode}\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}"
    return proc
