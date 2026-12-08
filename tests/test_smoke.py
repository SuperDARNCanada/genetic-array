"""End-to-end smoke test: xnec2c CSV -> npz -> GA solver HDF5 -> beam_corrections weight loading.

Checks that the pipeline runs and that files keep the format the next stage expects. It does not
check GA quality: the criteria are deliberately loose (ripple 200 dB, sidelobe ceiling >= 0 dB) so
every solve reaches penalty 0 on its first iteration.
"""
import h5py
import numpy as np
import pytest

from conftest import run_script

FREQS_MHZ = (10.5, 12.0)
FREQS_KHZ = ("10500", "12000")
COMBOS = {"rip200.00_sl0.0_tw10.0", "rip200.00_sl1.0_tw10.0"}
SOLVER_ARGS = ("--ripple", "200", "--side-lobes=0,1", "--transition-width", "10",
               "--num-trials", "2", "--pop-size", "20", "--resolution", "1.0")


def write_synthetic_csv(path):
    """xnec2c-style CSV: one directive element (peak at theta 90, phi 90) per frequency."""
    theta, phi = np.meshgrid(np.arange(181), np.arange(360), indexing="ij")
    lin = np.sin(np.deg2rad(theta)) * np.cos(np.deg2rad(phi - 90))
    gain = 10 * np.log10(np.clip(lin, 1e-4, None))
    rows = [np.column_stack([np.full(gain.size, f), phi.ravel(), theta.ravel(), *[gain.ravel()] * 5])
            for f in FREQS_MHZ]
    np.savetxt(path, np.vstack(rows), delimiter=",", fmt="%.6g", comments="",
               header="mhz,phi,theta,gain_total,gain_horiz,gain_vert,gain_rhcp,gain_lhcp")


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    """Run every stage once; return the paths each test inspects."""
    tmp = tmp_path_factory.mktemp("pipeline")
    csv = tmp / "ttfd_sweep_10-12.csv"          # the range in the name disables the filename hint
    write_synthetic_csv(csv)

    split_dir, comb_dir = tmp / "split", tmp / "combined"
    split_dir.mkdir()
    comb_dir.mkdir()
    run_script("reading_xnec2c_updated.py", csv, split_dir, "--split", "--prefix", "ttfd_")
    run_script("reading_xnec2c_updated.py", csv, comb_dir, "--combined", "--prefix", "ttfd")

    # No trailing slash on the output dirs: regression test for the old dirname() bug.
    single_out, multi_out = tmp / "solve_single", tmp / "solve_multi"
    run_script("batch_genetic_solver_updated.py", split_dir / "ttfd_10500kHz.npz", single_out, "10500", *SOLVER_ARGS)
    run_script("batch_genetic_solver_updated.py", comb_dir / "ttfd_allfreqs_kHz.npz", multi_out, "10500,12000",
               *SOLVER_ARGS)
    return {
        "split_dir": split_dir,
        "combined": comb_dir / "ttfd_allfreqs_kHz.npz",
        "single_h5": single_out / "results_10500kHz.hdf5",
        "multi_h5": multi_out / "results_10500_12000kHz.hdf5",
        "split_10500": split_dir / "ttfd_10500kHz.npz",
    }


def test_converter_outputs(pipeline):
    """Split files carry 'data'; the combined file carries data_<kHz>kHz; boresight lands at az = 90."""
    for khz in FREQS_KHZ:
        with np.load(pipeline["split_dir"] / f"ttfd_{khz}kHz.npz") as npz:
            assert npz["data"].shape == (181, 360)
            assert int(np.argmax(npz["data"][70, :181])) == 90
    with np.load(pipeline["combined"]) as npz:
        assert {f"data_{k}kHz" for k in FREQS_KHZ} | {"az", "el", "freqs"} == set(npz.files)
        np.testing.assert_allclose(npz["freqs"], FREQS_MHZ)


def check_combo_group(g):
    """Every dataset in a combination group has one row per trial and the documented attributes."""
    n = g["penalties"].shape[0]
    assert n >= 1
    for name in ("complex_phases", "phases_deg", "antenna_mags"):
        assert g[name].shape == (n, 16), name
    assert g["array_factor"].shape == (n, g["grid"].shape[0])
    assert {"ripple", "sidelobe", "transition_width", "fov_width", "best_trial"} <= set(g.attrs)
    assert g.attrs["best_trial"] == np.argmin(g["penalties"][:])


def test_solver_single_freq_layout(pipeline):
    """Several combinations at one frequency (the case that used to crash on save)."""
    with h5py.File(pipeline["single_h5"]) as f:
        assert set(f) == {"10500"}
        assert set(f["10500"]) == COMBOS
        for combo in COMBOS:
            check_combo_group(f["10500"][combo])


def test_solver_multi_freq_keeps_each_frequency(pipeline):
    """Each frequency group holds its own results, not copies of the last frequency's."""
    with h5py.File(pipeline["multi_h5"]) as f:
        assert set(f) == set(FREQS_KHZ)
        for khz in FREQS_KHZ:
            assert f[khz].attrs["freq_hz"] == int(khz) * 1000
            for combo in COMBOS:
                check_combo_group(f[khz][combo])
        combo = sorted(COMBOS)[0]
        assert not np.array_equal(f["10500"][combo]["complex_phases"][:], f["12000"][combo]["complex_phases"][:])


def test_load_weights_reads_solver_output(pipeline):
    """beam_corrections_updated.load_weights picks one 16-antenna phase-only weight set per frequency."""
    from beam_corrections_updated import load_weights
    for khz in FREQS_KHZ:
        w = load_weights(str(pipeline["multi_h5"]), int(khz))
        assert w.shape == (16,) and np.iscomplexobj(w)
        np.testing.assert_allclose(np.abs(w), 1.0, rtol=1e-6)   # no antennas down
    combo = sorted(COMBOS)[1]
    w = load_weights(str(pipeline["multi_h5"]), 12000, index=0, combo=combo)
    with h5py.File(pipeline["multi_h5"]) as f:
        np.testing.assert_array_equal(w, f["12000"][combo]["complex_phases"][0])


@pytest.mark.xfail(strict=True, reason="beam_corrections_updated.main() has no per-frequency loop yet "
                                       "(docs/suggested_fixes.md). Remove this marker once it does.")
def test_beam_corrections_cli(pipeline, tmp_path):
    """Full beam_corrections run on solver output (coarse grid for speed)."""
    proc = run_script("beam_corrections_updated.py", pipeline["split_10500"], tmp_path, "--weights", pipeline["single_h5"],
                      "--resolution", "0.1", "--dir-step", "1.0")
    assert "XCFs:" in proc.stdout and "ACFs:" in proc.stdout
