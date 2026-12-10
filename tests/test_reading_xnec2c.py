"""reading_xnec2c.py: which frequencies get converted, and what the output files are named.

Every case runs the script as a subprocess on a synthetic CSV and checks:
  * the exact set of files written (so the filename is right and nothing extra appears)
  * the keys in each npz, and its 'freqs' array (MHz)
  * that each pattern really is that frequency's data: the synthetic gain at frequency f peaks at
    f dB (10.5 MHz -> 10.5 dB), so a pattern filed under the wrong frequency is caught.

Input CSVs (built once per run, see `csvs` below):
  sweep_10-12MHz.csv   10.0, 10.5, 11.0, 11.5, 12.0 MHz. The '10-12' range in the name turns off
                       the filename frequency hint, so every frequency in it is read.
  ttfd_10500kHz.csv    only 10.5 MHz (single-frequency file, kHz name)
  ttfd_11.5MHz.csv     only 11.5 MHz (single-frequency file, MHz name)
  hint_11000kHz.csv    copy of the sweep (all 5 frequencies) whose name says 11000 kHz
"""
import shutil

import numpy as np
import pytest

from conftest import run_script

ALL = [10.0, 10.5, 11.0, 11.5, 12.0]   # MHz in the sweep CSV


def write_csv(path, freqs_mhz):
    """xnec2c-style CSV: directive element (peak at theta 90, phi 90); gain at frequency f peaks at f dB."""
    theta, phi = np.meshgrid(np.arange(181), np.arange(360), indexing="ij")
    lin = np.sin(np.deg2rad(theta)) * np.cos(np.deg2rad(phi - 90))
    base = 10 * np.log10(np.clip(lin, 1e-4, None))        # 0 dB peak, -40 dB floor
    rows = [np.column_stack([np.full(base.size, f), phi.ravel(), theta.ravel(), *[(base + f).ravel()] * 5])
            for f in freqs_mhz]
    np.savetxt(path, np.vstack(rows), delimiter=",", fmt="%.6g", comments="",
               header="mhz,phi,theta,gain_total,gain_horiz,gain_vert,gain_rhcp,gain_lhcp")


@pytest.fixture(scope="module")
def csvs(tmp_path_factory):
    d = tmp_path_factory.mktemp("csv")
    write_csv(d / "sweep_10-12MHz.csv", ALL)
    write_csv(d / "ttfd_10500kHz.csv", [10.5])
    write_csv(d / "ttfd_11.5MHz.csv", [11.5])
    shutil.copy(d / "sweep_10-12MHz.csv", d / "hint_11000kHz.csv")
    return d


def check_outputs(out_dir, expected, split):
    """out_dir holds exactly the files in `expected` {filename: [MHz, ...]}, each with the right content."""
    assert sorted(p.name for p in out_dir.iterdir()) == sorted(expected)
    for name, freqs in expected.items():
        with np.load(out_dir / name) as npz:
            np.testing.assert_allclose(npz["freqs"], freqs)
            if split:
                assert set(npz.files) == {"data", "az", "el", "freqs"}
                keys = {"data": freqs[0]}
            else:
                keys = {f"data_{round(f * 1000):05d}kHz": f for f in freqs}
                assert set(npz.files) == {"az", "el", "freqs", *keys}
            for key, f in keys.items():
                data = npz[key]
                assert data.shape == (181, 360), key
                assert data.max() == pytest.approx(f, abs=1e-3), f"{name}:{key} is not the {f} MHz pattern"
                assert int(np.argmax(data[90])) == 90, "boresight not at az = 90"


def convert(csvs, tmp_path, csv_names, args):
    """Run reading_xnec2c.py on csv_names into tmp_path/out/ with --prefix ttfd_; return (out_dir, proc)."""
    out = tmp_path / "out"
    out.mkdir()
    proc = run_script("reading_xnec2c.py", *[csvs / n for n in csv_names], out, "--prefix", "ttfd_", *args)
    return out, proc


# ---------------------------------------------------------------------------
# Frequency selection x output mode. OUT is a directory, --prefix ttfd_.
# (id, input CSVs, arguments, {expected file: [MHz in it]})
# ---------------------------------------------------------------------------
SWEEP = ["sweep_10-12MHz.csv"]

COMBINED_CASES = [
    # no --mhz: every frequency in the CSV
    ("all-default-mode", SWEEP, [],                        {"ttfd_10000-12000kHz_step500kHz.npz": ALL}),
    ("all",              SWEEP, ["--combined"],            {"ttfd_10000-12000kHz_step500kHz.npz": ALL}),
    # --mhz single value / comma list / range
    ("single",           SWEEP, ["--mhz", "10.5"],         {"ttfd_10500kHz.npz": [10.5]}),
    ("list-two",         SWEEP, ["--mhz", "10.5,12"],      {"ttfd_10500-12000kHz_step1500kHz.npz": [10.5, 12.0]}),
    ("list-unsorted",    SWEEP, ["--mhz", "12,10,11"],     {"ttfd_10000-12000kHz_step1000kHz.npz": [10.0, 11.0, 12.0]}),
    ("list-uneven",      SWEEP, ["--mhz", "10,10.5,12"],   {"ttfd_10000-12000kHz_3freqs.npz": [10.0, 10.5, 12.0]}),
    ("range",            SWEEP, ["--mhz", "10:12:1"],      {"ttfd_10000-12000kHz_step1000kHz.npz": [10.0, 11.0, 12.0]}),
    ("range-def-step",   SWEEP, ["--mhz", "10:11"],        {"ttfd_10000-11000kHz_step500kHz.npz": [10.0, 10.5, 11.0]}),
    # requested frequencies missing from the CSV are skipped (with a warning); the name reflects what was written
    ("range-partial",    SWEEP, ["--mhz", "11:13:0.5"],    {"ttfd_11000-12000kHz_step500kHz.npz": [11.0, 11.5, 12.0]}),
    ("list-partial",     SWEEP, ["--mhz", "10.5,13"],      {"ttfd_10500kHz.npz": [10.5]}),
]

SPLIT_CASES = [
    ("all",            SWEEP, ["--split"],                    {f"ttfd_{round(f * 1000):05d}kHz.npz": [f] for f in ALL}),
    ("single",         SWEEP, ["--split", "--mhz", "10.5"],   {"ttfd_10500kHz.npz": [10.5]}),
    ("list-two",       SWEEP, ["--split", "--mhz", "10.5,12"], {"ttfd_10500kHz.npz": [10.5], "ttfd_12000kHz.npz": [12.0]}),
    ("list-uneven",    SWEEP, ["--split", "--mhz", "10,10.5,12"],
                       {"ttfd_10000kHz.npz": [10.0], "ttfd_10500kHz.npz": [10.5], "ttfd_12000kHz.npz": [12.0]}),
    ("range",          SWEEP, ["--split", "--mhz", "10:12:1"],
                       {"ttfd_10000kHz.npz": [10.0], "ttfd_11000kHz.npz": [11.0], "ttfd_12000kHz.npz": [12.0]}),
    ("range-def-step", SWEEP, ["--split", "--mhz", "10:11"],
                       {"ttfd_10000kHz.npz": [10.0], "ttfd_10500kHz.npz": [10.5], "ttfd_11000kHz.npz": [11.0]}),
    ("range-partial",  SWEEP, ["--split", "--mhz", "11.5:13:0.5"], {"ttfd_11500kHz.npz": [11.5], "ttfd_12000kHz.npz": [12.0]}),
]

# Single-frequency CSVs and the filename hint (a frequency in the CSV name limits that file to it)
SINGLE_FREQ_CASES = [
    ("khz-name",              ["ttfd_10500kHz.csv"], [],             {"ttfd_10500kHz.npz": [10.5]}),
    ("khz-name-split",        ["ttfd_10500kHz.csv"], ["--split"],    {"ttfd_10500kHz.npz": [10.5]}),
    ("mhz-name",              ["ttfd_11.5MHz.csv"],  [],             {"ttfd_11500kHz.npz": [11.5]}),
    ("mhz-name-split",        ["ttfd_11.5MHz.csv"],  ["--split"],    {"ttfd_11500kHz.npz": [11.5]}),
    ("two-files",             ["ttfd_10500kHz.csv", "ttfd_11.5MHz.csv"], [],
                              {"ttfd_10500-11500kHz_step1000kHz.npz": [10.5, 11.5]}),
    ("two-files-split",       ["ttfd_10500kHz.csv", "ttfd_11.5MHz.csv"], ["--split"],
                              {"ttfd_10500kHz.npz": [10.5], "ttfd_11500kHz.npz": [11.5]}),
    # 5-frequency CSV named ..._11000kHz: the name hint keeps only 11.0 MHz ...
    ("hint-filters",          ["hint_11000kHz.csv"], [],             {"ttfd_11000kHz.npz": [11.0]}),
    # ... unless --no-name-hint, or --mhz (which overrides the hint)
    ("hint-off",              ["hint_11000kHz.csv"], ["--no-name-hint"], {"ttfd_10000-12000kHz_step500kHz.npz": ALL}),
    ("mhz-overrides-hint",    ["hint_11000kHz.csv"], ["--mhz", "10:12:1"],
                              {"ttfd_10000-12000kHz_step1000kHz.npz": [10.0, 11.0, 12.0]}),
]


def _params(cases):
    return [pytest.param(c, a, e, id=i) for i, c, a, e in cases]


@pytest.mark.parametrize("csv_names,args,expected", _params(COMBINED_CASES))
def test_combined(csvs, tmp_path, csv_names, args, expected):
    out, _ = convert(csvs, tmp_path, csv_names, args)
    check_outputs(out, expected, split=False)


@pytest.mark.parametrize("csv_names,args,expected", _params(SPLIT_CASES))
def test_split(csvs, tmp_path, csv_names, args, expected):
    out, _ = convert(csvs, tmp_path, csv_names, args)
    check_outputs(out, expected, split=True)


@pytest.mark.parametrize("csv_names,args,expected", _params(SINGLE_FREQ_CASES))
def test_single_freq_csv(csvs, tmp_path, csv_names, args, expected):
    out, _ = convert(csvs, tmp_path, csv_names, args)
    check_outputs(out, expected, split="--split" in args)


def test_missing_freq_warns(csvs, tmp_path):
    """A --mhz frequency that isn't in the CSV is reported, not silently dropped."""
    _, proc = convert(csvs, tmp_path, SWEEP, ["--mhz", "10.5,13"])
    assert "13.000 MHz but it was not found" in proc.stdout


# ---------------------------------------------------------------------------
# OUT given as a file path instead of a directory (--prefix is not used)
# (id, arguments, OUT name, {expected file: [MHz]})
# ---------------------------------------------------------------------------
FILE_OUT_CASES = [
    ("combined-stem",      [],                           "run",     {"run_10000-12000kHz_step500kHz.npz": ALL}),
    ("combined-npz",       [],                           "run.npz", {"run.npz": ALL}),
    ("split-stem-many",    ["--split", "--mhz", "10,12"], "run",    {"run_10000kHz.npz": [10.0], "run_12000kHz.npz": [12.0]}),
    ("split-stem-single",  ["--split", "--mhz", "10.5"], "run",     {"run.npz": [10.5]}),
    ("split-npz-single",   ["--split", "--mhz", "10.5"], "run.npz", {"run.npz": [10.5]}),
]


@pytest.mark.parametrize("args,out_name,expected", [pytest.param(a, o, e, id=i) for i, a, o, e in FILE_OUT_CASES])
def test_out_is_file(csvs, tmp_path, args, out_name, expected):
    out = tmp_path / "out"
    out.mkdir()
    run_script("reading_xnec2c.py", csvs / SWEEP[0], out / out_name, *args)
    check_outputs(out, expected, split="--split" in args)


# ---------------------------------------------------------------------------
# Inputs that must stop the script
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("csv_names,args,message", [
    pytest.param(SWEEP, ["--mhz", "9"],       "No frequency data",       id="freq-not-in-csv"),
    pytest.param(SWEEP, ["--mhz", "10:12:0"], "step must be positive",   id="zero-step"),
    pytest.param(SWEEP, ["--mhz", "10:11:12:1"], "must be 'start:stop'", id="bad-range"),
    pytest.param(SWEEP, ["--mhz", "abc"],     "not a valid number",      id="not-a-number"),
    # 10.5 MHz is in both files
    pytest.param(["sweep_10-12MHz.csv", "ttfd_10500kHz.csv"], [], "appears in both", id="duplicate-freq"),
])
def test_rejected_inputs(csvs, tmp_path, csv_names, args, message):
    out = tmp_path / "out"
    out.mkdir()
    proc = run_script("reading_xnec2c.py", *[csvs / n for n in csv_names], out, *args, expect_fail=True)
    assert message in proc.stdout + proc.stderr
    assert not any(out.iterdir()), "nothing should be written on error"


def test_duplicate_freq_force_merge(csvs, tmp_path):
    """--force-merge averages a frequency found in two files instead of stopping."""
    out, _ = convert(csvs, tmp_path, ["sweep_10-12MHz.csv", "ttfd_10500kHz.csv"], ["--force-merge"])
    check_outputs(out, {"ttfd_10000-12000kHz_step500kHz.npz": ALL}, split=False)
