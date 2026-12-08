# Tests

## Run
```bash
uv pip install --python .venv_genetic_array/bin/python -r requirements-dev.txt   # once
.venv_genetic_array/bin/python -m pytest tests -v
```
Takes about 15 s. Run it from the repo root (the scripts import each other by relative module name).

## `test_smoke.py`: end-to-end pipeline
Builds a synthetic xnec2c CSV (two frequencies, 10.5 and 12.0 MHz), then runs each stage once
as a subprocess, exactly as on the command line:

| Stage | Command | Checked |
|---|---|---|
| 1 | `reading_xnec2c_updated.py --split` and `--combined` | npz keys and shapes; boresight at az = 90 |
| 2 | `batch_genetic_solver_updated.py`, 1 frequency, 2 combinations | HDF5 layout `/<kHz>/<combo>/`; every dataset has one row per trial |
| 3 | `batch_genetic_solver_updated.py`, 2 frequencies (combined npz) | each frequency group holds its own results |
| 4 | `beam_corrections_updated.load_weights` on the stage 3 output | returns one (16,) phase-only weight set; `--combo`/`--weights-index` selection |
| 5 | `beam_corrections_updated.py` CLI | **xfail** until `main()` loops over frequencies |

The GA criteria are deliberately trivial (ripple 200 dB, sidelobe ceiling ≥ 0 dB), so every solve
finishes on its first iteration. This test covers the **plumbing and file formats** between scripts,
not solution quality.

Regressions it guards against: crash when saving several combinations, every frequency group holding
the last frequency's data, output written to `/` when the outdir has no trailing slash, and
`load_weights` not understanding the nested HDF5 layout.

### When the xfail starts passing
Stage 5 is marked `xfail(strict=True)`, so once `beam_corrections_updated.main()` handles a list of
frequencies the test reports **XPASS(strict) → FAILED**. That's the signal to delete the marker.

## Adding tests
Put shared helpers in `conftest.py` (`run_script` runs a repo script and fails with its output).
Use pytest's `tmp_path` for outputs; never write into the repo.
