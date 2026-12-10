# Tests

## Run
From the repo root (the scripts import each other by module name), with the project venv active
so that `python3` is the venv's interpreter:
```bash
source .venv_genetic_array/bin/activate              # every new shell; check: which python3
python3 -m pytest tests -v                           # everything, ~45 s
python3 -m pytest tests/test_reading_xnec2c.py -v    # converter only, ~20 s
python3 -m pytest tests -v -k "split"                # cases whose id contains "split"
```
The tests run the scripts with the same interpreter as pytest, so all of them use the venv.

### Setting up the venv
`requirements.txt` includes `pytest`, so one install covers the scripts and the tests.
```bash
python3 -m venv .venv_genetic_array                  # new venv (comes with pip)
source .venv_genetic_array/bin/activate
python3 -m pip install -r requirements.txt
```
The current `.venv_genetic_array` was created with `uv` and has no pip. Either install with
`uv pip install -r requirements.txt` (with the venv active), or add pip once with
`python3 -m ensurepip` and then use the `pip` command above.

All inputs are synthetic and generated during the run, and all outputs go to pytest's temporary
directory. Nothing is read from or written to the repo. To look at the files a test produced, add
`--basetemp=/tmp/xnec2c_tests` and open that directory afterwards.

| File | Covers |
|---|---|
| `test_reading_xnec2c.py` | `reading_xnec2c.py`: which frequencies are converted and how output files are named |
| `test_smoke.py` | the whole pipeline: CSV → npz → `batch_genetic_solver.py` → `beam_corrections.py` |
| `conftest.py` | `run_script(script, *args, expect_fail=False)`: runs a repo script as on the command line and fails the test, showing the script's output, if the exit status is unexpected |

## `test_reading_xnec2c.py`: frequency selection and output names

### Input CSVs
xnec2c-style CSVs (`mhz,phi,theta,gain_total,...`, full 181 × 360 grid per frequency). At
frequency *f* MHz the gain peaks at *f* dB at boresight (10.5 MHz → 10.5 dB). The test uses
this to confirm each stored pattern belongs to the frequency it is filed under.

| CSV | Frequencies inside (MHz) | Filename hint |
|---|---|---|
| `sweep_10-12MHz.csv` | 10.0, 10.5, 11.0, 11.5, 12.0 | none (`10-12` is a range, so no hint) |
| `ttfd_10500kHz.csv` | 10.5 | 10.5 MHz |
| `ttfd_11.5MHz.csv` | 11.5 | 11.5 MHz |
| `hint_11000kHz.csv` | all five (copy of the sweep) | 11.0 MHz, so only 11.0 is read |

### Checked for every case
- OUT contains **exactly** the expected files, so wrong names and extra files both fail.
- Combined npz keys are `az, el, freqs, data_<kHz>kHz...`. Split npz keys are `data, az, el, freqs`.
- `freqs` (MHz) lists the expected frequencies.
- Each pattern is (181, 360), peaks at its own frequency's value, and has boresight at az = 90.

### Cases: OUT is a directory, `--prefix ttfd_`, input `sweep_10-12MHz.csv` unless stated
Combined is the default mode.

| Test id | Arguments | Expected output file(s) | Frequencies (MHz) |
|---|---|---|---|
| `test_combined[all-default-mode]` | *(none)* | `ttfd_10000-12000kHz_step500kHz.npz` | all 5 |
| `test_combined[all]` | `--combined` | `ttfd_10000-12000kHz_step500kHz.npz` | all 5 |
| `test_combined[single]` | `--mhz 10.5` | `ttfd_10500kHz.npz` | 10.5 |
| `test_combined[list-two]` | `--mhz 10.5,12` | `ttfd_10500-12000kHz_step1500kHz.npz` | 10.5, 12 |
| `test_combined[list-unsorted]` | `--mhz 12,10,11` | `ttfd_10000-12000kHz_step1000kHz.npz` | 10, 11, 12 |
| `test_combined[list-uneven]` | `--mhz 10,10.5,12` | `ttfd_10000-12000kHz_3freqs.npz` | 10, 10.5, 12 |
| `test_combined[range]` | `--mhz 10:12:1` | `ttfd_10000-12000kHz_step1000kHz.npz` | 10, 11, 12 |
| `test_combined[range-def-step]` | `--mhz 10:11` (step defaults to 0.5) | `ttfd_10000-11000kHz_step500kHz.npz` | 10, 10.5, 11 |
| `test_combined[range-partial]` | `--mhz 11:13:0.5` (12.5, 13 not in CSV) | `ttfd_11000-12000kHz_step500kHz.npz` | 11, 11.5, 12 |
| `test_combined[list-partial]` | `--mhz 10.5,13` (13 not in CSV) | `ttfd_10500kHz.npz` | 10.5 |
| `test_split[all]` | `--split` | `ttfd_10000kHz.npz` … `ttfd_12000kHz.npz` (5 files) | one each |
| `test_split[single]` | `--split --mhz 10.5` | `ttfd_10500kHz.npz` | 10.5 |
| `test_split[list-two]` | `--split --mhz 10.5,12` | `ttfd_10500kHz.npz`, `ttfd_12000kHz.npz` | one each |
| `test_split[list-uneven]` | `--split --mhz 10,10.5,12` | `ttfd_10000kHz.npz`, `ttfd_10500kHz.npz`, `ttfd_12000kHz.npz` | one each |
| `test_split[range]` | `--split --mhz 10:12:1` | `ttfd_10000kHz.npz`, `ttfd_11000kHz.npz`, `ttfd_12000kHz.npz` | one each |
| `test_split[range-def-step]` | `--split --mhz 10:11` | `ttfd_10000kHz.npz`, `ttfd_10500kHz.npz`, `ttfd_11000kHz.npz` | one each |
| `test_split[range-partial]` | `--split --mhz 11.5:13:0.5` | `ttfd_11500kHz.npz`, `ttfd_12000kHz.npz` | one each |

Combined filename rule: `<prefix><first>-<last>kHz_step<step>kHz.npz` for evenly spaced
frequencies, `<prefix><first>-<last>kHz_<N>freqs.npz` for uneven spacing, and `<prefix><kHz>kHz.npz`
for a single frequency. The name describes the frequencies actually written, so frequencies
requested but missing from the CSV are left out of it (a warning is printed;
`test_missing_freq_warns` checks this).

### Cases: single-frequency CSVs and the filename hint
| Test id | Input CSV(s) | Arguments | Expected output file(s) | Frequencies (MHz) |
|---|---|---|---|---|
| `test_single_freq_csv[khz-name]` | `ttfd_10500kHz.csv` | *(none)* | `ttfd_10500kHz.npz` | 10.5 |
| `test_single_freq_csv[khz-name-split]` | `ttfd_10500kHz.csv` | `--split` | `ttfd_10500kHz.npz` | 10.5 |
| `test_single_freq_csv[mhz-name]` | `ttfd_11.5MHz.csv` | *(none)* | `ttfd_11500kHz.npz` | 11.5 |
| `test_single_freq_csv[mhz-name-split]` | `ttfd_11.5MHz.csv` | `--split` | `ttfd_11500kHz.npz` | 11.5 |
| `test_single_freq_csv[two-files]` | both of the above | *(none)* | `ttfd_10500-11500kHz_step1000kHz.npz` | 10.5, 11.5 |
| `test_single_freq_csv[two-files-split]` | both of the above | `--split` | `ttfd_10500kHz.npz`, `ttfd_11500kHz.npz` | one each |
| `test_single_freq_csv[hint-filters]` | `hint_11000kHz.csv` | *(none)* | `ttfd_11000kHz.npz` | 11.0 |
| `test_single_freq_csv[hint-off]` | `hint_11000kHz.csv` | `--no-name-hint` | `ttfd_10000-12000kHz_step500kHz.npz` | all 5 |
| `test_single_freq_csv[mhz-overrides-hint]` | `hint_11000kHz.csv` | `--mhz 10:12:1` | `ttfd_10000-12000kHz_step1000kHz.npz` | 10, 11, 12 |

### Cases: OUT is a file path (`--prefix` not used), input `sweep_10-12MHz.csv`
| Test id | Arguments | OUT | Expected output file(s) |
|---|---|---|---|
| `test_out_is_file[combined-stem]` | *(none)* | `out/run` | `run_10000-12000kHz_step500kHz.npz` |
| `test_out_is_file[combined-npz]` | *(none)* | `out/run.npz` | `run.npz` (name used as given) |
| `test_out_is_file[split-stem-many]` | `--split --mhz 10,12` | `out/run` | `run_10000kHz.npz`, `run_12000kHz.npz` |
| `test_out_is_file[split-stem-single]` | `--split --mhz 10.5` | `out/run` | `run.npz` |
| `test_out_is_file[split-npz-single]` | `--split --mhz 10.5` | `out/run.npz` | `run.npz` |

### Cases: inputs that must stop the script (non-zero exit, nothing written)
| Test id | Input / arguments | Expected message |
|---|---|---|
| `test_rejected_inputs[freq-not-in-csv]` | `--mhz 9` | `No frequency data` |
| `test_rejected_inputs[zero-step]` | `--mhz 10:12:0` | `step must be positive` |
| `test_rejected_inputs[bad-range]` | `--mhz 10:11:12:1` | `must be 'start:stop'` |
| `test_rejected_inputs[not-a-number]` | `--mhz abc` | `not a valid number` |
| `test_rejected_inputs[duplicate-freq]` | `sweep_10-12MHz.csv ttfd_10500kHz.csv` (10.5 in both) | `appears in both` |

`test_duplicate_freq_force_merge` repeats the duplicate case with `--force-merge`. It must succeed
and write `ttfd_10000-12000kHz_step500kHz.npz` with all 5 frequencies.

## `test_smoke.py`: end-to-end pipeline
Input: a synthetic CSV with 10.5 and 12.0 MHz. Each stage runs as a subprocess, as on the
command line.

| Stage | Command | Checked |
|---|---|---|
| 1 | `reading_xnec2c.py --split` and `--combined` | split `ttfd_10500kHz.npz`, `ttfd_12000kHz.npz`; combined `ttfd10500-12000kHz_step1500kHz.npz`; keys, `freqs`, boresight at az = 90 |
| 2 | `batch_genetic_solver.py`, 1 frequency, 2 combinations | `results_10500kHz.hdf5`, layout `/<kHz>/<combo>/`, one row per trial in every dataset |
| 3 | `batch_genetic_solver.py`, 2 frequencies (combined npz) | `results_10500_12000kHz.hdf5`; each frequency group holds its own results |
| 4 | `batch_genetic_solver.py` with **no FREQS** | frequencies taken from the npz filename; a file whose name disagrees with its contents is rejected (`do not match`) |
| 5 | `beam_corrections.load_weights` on stage 3 output | one (16,) phase-only weight set; `--combo` / `--weights-index` selection |
| 6 | `beam_corrections.py`, 1 frequency | stdout contains `XCFs:` and `ACFs:` |
| 7 | `beam_corrections.py`, 2 frequencies | per frequency: `<kHz> kHz XCFs:`/`ACFs:` lines, `Adjusted_Beam_Directions_<kHz>kHz_chebyshev30.png`, `El_Directivities_<kHz>kHz_-2.92deg_chebyshev30.png` |

The GA criteria are deliberately trivial (ripple 200 dB, sidelobe ceiling ≥ 0 dB), so every solve
finishes on its first iteration. This test checks that the scripts pass files between each other
correctly. It does not check solution quality.

## Adding tests
- New converter case: add a row to the matching `*_CASES` list in `test_reading_xnec2c.py`
  (id, input CSVs, arguments, `{expected file: [MHz]}`) and the matching row to the table above.
- Use `run_script(..., expect_fail=True)` for inputs that must be rejected.
- Write outputs only under pytest's `tmp_path`.
