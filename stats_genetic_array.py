"""Grade batch_genetic_solver.py results against target ripple / sidelobe / transition-width constraints.

Usage:
    python3 stats_genetic_array.py RESULTS.hdf5 [RESULTS2.hdf5 ...]
        [--target-ripple dB] [--target-sidelobe dB] [--target-width deg]
        [--ripple-bins 1,2,3] [--sidelobe-bins 0,2,5] [--width-bins 0,2,5]
        [--left-bound deg] [--right-bound deg] [--bridge 1] [--outdir DIR] [--name STEM] [--no-plot]

For every frequency, all trials of all (ripple, sidelobe, width) combinations are pooled across the
input files (a re-run _v1 file adds to the original). One solution per frequency is graded: the
flattest trial that meets its own combination's sidelobe ceiling, or, if none does, the trial with
the lowest GA penalty (selection uses the GA's own mask with each combination's own sidelobe and
width). Grading peak-normalizes the pattern and splits each side into three zones that don't
overlap: passband (ripple), a transition zone of width B past the FOV edge (transition width), and
everything beyond it (peak sidelobe). B is BUFFER_LOBES sidelobe widths at the FOV edge (never less
than the target width), so it narrows as frequency rises. The width is measured to the last point
above the target ceiling inside the zone, so a deep null near the edge doesn't end it early.

Targets default to the tightest values present in the input files. FOV bounds, antennas down,
pattern file, solver settings and seed come from the file's root attributes (written by
batch_genetic_solver.py). Older files without them fall back to +-fov_width/2 and solver defaults;
--left-bound / --right-bound override the bounds either way.

Each re-run hint carries its own --seed, derived from the original run's seed and the band, so the
suggested run is reproducible and printing the report twice gives the same command. A fresh seed
(rather than the original) keeps the re-run from replaying trials the original run already did.

Tuning re-runs for a flatter passband, by impact: (1) loosen --side-lobes above ~13.7 MHz, where a
repeated copy of the beam enters from endfire and sets a sidelobe floor that phase-only weights
can't remove; (2) match --transition-width to about one beamwidth (~8 deg below 12 MHz, 4-5 deg
above); (3) use a fine --ripple list, tightest first; (4) raise --pop-size / --num-trials only where
few trials reach penalty 0. The printed hints are simple rules that ignore that floor. See the README,
"Grading results and tuning re-runs".

Output (OUTDIR, default: directory of the first input file; STEM: first file's name or --name)
    terminal        summary of how far off each constraint is, problem bands and re-run hints
    <STEM>_stats.csv  one row per frequency
    <STEM>_stats.png  ripple, sidelobe excess and width excess against frequency
"""
import argparse
import csv
import os

import h5py
import numpy as np

# Colors for pretty printing output
RED = "\033[91m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
BLUE = "\033[94m"
RESET = "\033[0m"

SOLVER_NUM_TRIALS = 10      # batch_genetic_solver.py --num-trials default
SOLVER_POP_SIZE = 100       # batch_genetic_solver.py --pop-size default
SOLVER_RESOLUTION = 0.5     # batch_genetic_solver.py --resolution default, deg
SOLVER_SPACING = 15.24      # batch_genetic_solver.py --spacing default, m
# Root attributes that must agree before runs can be pooled (same array, same FOV)
MUST_MATCH = ("left_bound", "right_bound", "antennas_down", "num_antennas", "spacing", "elevation")
SL_TOL = 1e-6               # dB slack when checking a sidelobe ceiling
NUM_ANTENNAS = 16           # elements, for the grading buffer's sidelobe width
SPACING_M = 15.24           # element spacing, m, for the grading buffer's sidelobe width
BUFFER_LOBES = 2            # transition zone = this many sidelobe widths past the FOV edge
C_M_PER_S = 299792458.0
SEL_OK = "flattest sidelobe-compliant"
SEL_NONE = "no sidelobe-compliant trial"

# (kind, label, CSV column, unit); ripple first because a flat passband is the re-run priority
CONSTRAINTS = [
    ("ripple", "Ripple", "ripple_db", "dB"),
    ("sidelobe", "Sidelobe over", "sl_excess_db", "dB"),
    ("width", "Width over", "tw_excess_deg", "deg"),
]
CSV_COLUMNS = ["freq_khz", "sel_ripple", "sel_sidelobe", "sel_tw", "trial", "penalty", "trials_run",
               "trials_zero", "ripple_db", "peak_sl_db", "sl_excess_db", "tw_deg", "tw_excess_deg",
               "selection", "min_penalty", "n_combos", "buffer_deg", "tw_capped"]
BIN_COLOURS = ["#0aac23", "#fbb315", "#f18a59", "#dc3c3d"]   # good -> bad


def load_results(paths):
    """Pool every trial of every combination per frequency across HDF5 files.

    Parameters
    ----------
    paths : list of str
        batch_genetic_solver.py results files, layout /<kHz>/<rip_sl_tw>/<datasets>.

    Returns
    -------
    trials : dict
        kHz (int) -> list of dicts with keys combo (ripple, sidelobe, width), trial, penalty,
        af (n_az,) dB and grid (n_az,) deg. Combinations or trials that were never run are absent.
    sources : dict
        kHz -> list of file names holding that frequency.
    fov_width : float
        FOV width in degrees, identical for every combination.
    runs : dict
        path -> run settings from the file's root attributes (empty for files from older solvers),
        plus 'group_seed' from the frequency groups when the root has no 'seed'.

    Raises
    ------
    ValueError
        A file has no frequency group, a combination has no fov_width, fov_width differs, or the
        files describe different arrays or FOVs (MUST_MATCH).
    """
    trials, sources, fov_widths, runs = {}, {}, {}, {}
    for path in paths:
        name = os.path.basename(path)
        n_freqs = 0
        with h5py.File(path, "r") as f:
            run = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in f.attrs.items()}
            runs[path] = run
            for key, fgrp in f.items():
                if not isinstance(fgrp, h5py.Group):
                    continue
                if "freq_hz" in fgrp.attrs:
                    khz = int(round(float(fgrp.attrs["freq_hz"]) / 1000))
                elif key.isdigit():
                    khz = int(key)
                else:
                    continue
                n_freqs += 1
                sources.setdefault(khz, []).append(name)
                if "seed" not in run and "seed" in fgrp.attrs:
                    run.setdefault("group_seed", int(fgrp.attrs["seed"]))
                for cname, g in fgrp.items():
                    if not isinstance(g, h5py.Group) or "array_factor" not in g:
                        continue
                    if "fov_width" not in g.attrs:
                        raise ValueError(f"{name}:/{key}/{cname} has no fov_width attribute")
                    fov_widths.setdefault(round(float(g.attrs["fov_width"]), 6), f"{name}:/{key}/{cname}")
                    combo = (float(g.attrs["ripple"]), float(g.attrs["sidelobe"]),
                             float(g.attrs["transition_width"]))
                    af = np.atleast_2d(g["array_factor"][()])
                    penalties = np.atleast_1d(g["penalties"][()])
                    grid = np.asarray(g["grid"][()], dtype=float)
                    for t in range(min(len(af), len(penalties))):
                        trials.setdefault(khz, []).append(
                            {"combo": combo, "trial": t, "penalty": float(penalties[t]),
                             "af": np.asarray(af[t], dtype=float), "grid": grid, "file": path})
        if n_freqs == 0:
            raise ValueError(f"{path}: no frequency groups found")
    if len(fov_widths) > 1:
        seen = ", ".join(f"{w:g} deg ({where})" for w, where in fov_widths.items())
        raise ValueError(f"fov_width differs between combinations/files: {seen}. Grade them separately.")
    if not fov_widths:
        raise ValueError("no combination groups (with array_factor) found in the input files")
    for key in MUST_MATCH:
        seen = {}
        for path, run in runs.items():
            if key in run:
                seen.setdefault(str(np.atleast_1d(run[key]).tolist()), os.path.basename(path))
        if len(seen) > 1:
            raise ValueError(f"'{key}' differs between files ({'; '.join(f'{v}: {k}' for k, v in seen.items())}). "
                             f"Grade them separately.")
    return trials, sources, next(iter(fov_widths)), runs


def run_seed(run):
    """Base seed of a run: the root 'seed' attribute, else the frequency groups' seed, else None."""
    for key in ("seed", "group_seed"):
        if key in run:
            return int(run[key])
    return None


def fov_bounds(runs, fov_width, left_arg, right_arg):
    """FOV bounds (left, right) in deg and where they came from.

    Stored root attributes win over the symmetric +-fov_width/2 fallback; command-line values win
    over both. load_results has already checked that stored bounds agree between files.
    """
    stored = [(float(r["left_bound"]), float(r["right_bound"])) for r in runs.values() if "left_bound" in r]
    if stored:
        (left, right), source = stored[0], "stored in file"
        if len(stored) < len(runs):
            source = "stored in newer file(s); older files assumed the same"
            if not np.isclose(right - left, fov_width):
                raise ValueError(f"stored bounds {left:g}..{right:g} disagree with fov_width {fov_width:g}")
    else:
        left, right, source = -fov_width / 2, fov_width / 2, "assumed symmetric from fov_width (not stored)"
    if left_arg is not None or right_arg is not None:
        left = left if left_arg is None else left_arg
        right = right if right_arg is None else right_arg
        source = "command line"
    return left, right, source


def buffer_deg(freq_khz, edge, target_tw):
    """Transition-zone width B (deg) past a FOV edge: BUFFER_LOBES sidelobe widths, at least target_tw.

    Sidelobe width in sine space is du = lambda / (NUM_ANTENNAS * SPACING_M), so
    B = arcsin(min(1, sin|edge| + BUFFER_LOBES * du)) - |edge|. About 17 deg at 10 MHz and 8 deg at
    20 MHz for a 25.92 deg edge.
    """
    du = C_M_PER_S / (freq_khz * 1e3) / (NUM_ANTENNAS * SPACING_M)
    edge = abs(edge)
    b = np.rad2deg(np.arcsin(min(1.0, np.sin(np.deg2rad(edge)) + BUFFER_LOBES * du))) - edge
    return float(max(b, target_tw))


def own_mask_levels(af_row, grid, left, right, tw):
    """Ripple and peak sidelobe under the GA's own mask (genetic_solver.py), used for selection.

    Passband (grid > left) & (grid <= right); sidelobe region (grid <= left - tw) | (grid > right + tw).
    Returns (ripple_db, peak_sl_db), both relative to the pattern peak; peak_sl_db is -inf if the
    region is empty.
    """
    af_n = af_row - af_row.max()
    passband = (grid > left) & (grid <= right)
    ripple_db = float(-af_n[passband].min()) if passband.any() else np.nan
    stop = (grid <= left - tw) | (grid > right + tw)
    peak_sl_db = float(af_n[stop].max()) if stop.any() else -np.inf
    return ripple_db, peak_sl_db


def measure(af_row, grid, left, right, sl, b_left, b_right):
    """Grade one peak-normalized pattern with three non-overlapping zones per side.

    Parameters
    ----------
    af_row : ndarray (n_az,)
        Pattern in dB (any reference; it is peak-normalized here).
    grid : ndarray (n_az,)
        Azimuth, deg CW from boresight (0..90 for symmetric runs, -90..90 otherwise).
    left, right : float
        FOV bounds, deg.
    sl : float
        Target sidelobe ceiling, dB below the peak (negative).
    b_left, b_right : float
        Transition-zone width past each edge, deg (buffer_deg).

    Returns
    -------
    ripple_db : float
        Depth of the deepest dip below the peak in the passband (grid > left) & (grid <= right).
    peak_sl_db : float
        Highest level in the sidelobe zone (grid < left - b_left) | (grid > right + b_right), dB
        relative to the peak. NaN if that zone is empty on the grid.
    tw_deg : float
        Transition width: distance from the edge to the last point above `sl` in the transition zone
        (right < az <= right + b_right; left - b_left <= az <= left, only if the grid extends past
        `left`), 0 if there is none; the larger of the two edges. A capped side counts as its buffer.
    tw_capped : bool
        The pattern is still above `sl` at the outer end of a transition zone.
    """
    af_n = af_row - af_row.max()
    passband = (grid > left) & (grid <= right)
    ripple_db = float(-af_n[passband].min()) if passband.any() else np.nan
    stop = (grid < left - b_left) | (grid > right + b_right)
    peak_sl_db = float(af_n[stop].max()) if stop.any() else np.nan

    widths, capped = [], False
    sides = [((grid > right) & (grid <= right + b_right), b_right, lambda az: az.max() - right, np.argmax)]
    if grid.min() < left:
        sides.append(((grid >= left - b_left) & (grid <= left), b_left, lambda az: left - az.min(), np.argmin))
    for zone, b, dist, outer in sides:
        above = zone & (af_n > sl)
        if not zone.any() or not above.any():
            widths.append(0.0)
            continue
        zone_az = grid[zone]
        if af_n[zone][outer(zone_az)] > sl:     # still above the ceiling at the zone's outer end
            capped = True
            widths.append(b)
        else:
            widths.append(float(dist(grid[above])))
    return ripple_db, peak_sl_db, float(max(widths)), capped


def select_best(trials, left, right, targets, freq_khz):
    """Pick and grade the one solution for a frequency.

    Parameters
    ----------
    trials : list of dict
        Pooled trial records for one frequency (from load_results).
    left, right : float
        FOV bounds, deg.
    targets : tuple of float
        (ripple dB, sidelobe dB, transition width deg) that define conformity.
    freq_khz : int
        Frequency, for the transition-zone width.

    Returns
    -------
    dict
        One CSV row (keys CSV_COLUMNS, without freq_khz).
    """
    _, t_sl, t_tw = targets
    for rec in trials:
        _, sl_own, tw_own = rec["combo"]
        rec["ripple_db"], own_peak = own_mask_levels(rec["af"], rec["grid"], left, right, tw_own)
        rec["compliant"] = own_peak <= sl_own + SL_TOL

    candidates = [r for r in trials if r["compliant"]]
    if candidates:
        best = min(candidates, key=lambda r: (r["ripple_db"], r["penalty"]))
        selection = SEL_OK
    else:
        best = min(trials, key=lambda r: r["penalty"])
        selection = SEL_NONE

    b_left, b_right = buffer_deg(freq_khz, left, t_tw), buffer_deg(freq_khz, right, t_tw)
    ripple_db, peak_sl_db, tw_deg, tw_capped = measure(best["af"], best["grid"], left, right, t_sl,
                                                       b_left, b_right)
    return {"sel_ripple": best["combo"][0], "sel_sidelobe": best["combo"][1], "sel_tw": best["combo"][2],
            "trial": best["trial"], "penalty": best["penalty"], "trials_run": len(trials),
            "trials_zero": sum(r["penalty"] == 0.0 for r in trials),
            "ripple_db": ripple_db, "peak_sl_db": peak_sl_db, "sl_excess_db": peak_sl_db - t_sl,
            "tw_deg": tw_deg, "tw_excess_deg": tw_deg - t_tw, "selection": selection,
            "min_penalty": min(r["penalty"] for r in trials),
            "n_combos": len({r["combo"] for r in trials}),
            "buffer_deg": max(b_left, b_right) if best["grid"].min() < left else b_right,
            "tw_capped": tw_capped,
            # not in the CSV: used for band details and hints
            "combos_tried": {c: sum(r["combo"] == c for r in trials) for c in {r["combo"] for r in trials}},
            "files": sorted({r["file"] for r in trials})}


def bin_index(values, edges):
    """Bin index per value: 0 for v <= edges[0], i for edges[i-1] < v <= edges[i], len(edges) above.
    NaN (no sidelobe zone on the grid) gets -1: not binned."""
    values = np.asarray(values, dtype=float)
    idx = np.searchsorted(np.asarray(edges, dtype=float), values, side="left")
    idx[np.isnan(values)] = -1
    return idx


def bin_labels(edges, met_at_zero):
    """Text labels for the len(edges) + 1 bins, e.g. ['<=1', '1-2', '2-3', '>3']."""
    labels = [f"≤{edges[0]:g}"]
    labels += [f"{a:g}–{b:g}" for a, b in zip(edges[:-1], edges[1:])]
    labels.append(f">{edges[-1]:g}")
    if met_at_zero and edges[0] == 0:
        labels[0] = "met (≤0)"
    return labels


def find_bands(nonconforming, bridge):
    """Group non-conforming positions into contiguous bands.

    Parameters
    ----------
    nonconforming : array of bool
        One flag per frequency, in ascending frequency order.
    bridge : int
        Up to this many conforming frequencies may sit inside a band without splitting it.

    Returns
    -------
    list of (int, int)
        First and last index of each band (both non-conforming).
    """
    bands = []
    for i in np.flatnonzero(nonconforming):
        if bands and i - bands[-1][1] - 1 <= bridge:
            bands[-1][1] = i
        else:
            bands.append([i, i])
    return [tuple(b) for b in bands]


def freq_spec(khz):
    """Frequencies (kHz) as batch_genetic_solver.py FREQS: start:stop:step if evenly spaced, else a list."""
    khz = [int(k) for k in khz]
    steps = np.diff(khz)
    if len(khz) > 2 and np.all(steps == steps[0]):
        return f"{khz[0]}:{khz[-1]}:{steps[0]}"
    return ",".join(str(k) for k in khz)


def hint_seed(base_seed, kind, khz):
    """Deterministic seed for a band's re-run, from the original seed, the constraint and the band."""
    kind_index = [c[0] for c in CONSTRAINTS].index(kind)
    entropy = [int(base_seed or 0) % 2 ** 63, kind_index, int(khz[0]), int(khz[-1]), len(khz)]
    return int(np.random.SeedSequence(entropy).generate_state(1, np.uint64)[0] % 2 ** 63)


def rerun_hint(kind, band, targets, left, right, run):
    """Suggested batch_genetic_solver.py command for a problem band (a hint, not a guarantee).

    Ripple bands give up some sidelobe and width for flatness; --ripple is ascending so the tightest
    combination is tried first. Bands where few trials reached penalty 0 get twice the original
    trials and population. Every setting is written out, including --seed, so the command reruns
    identically.

    Parameters
    ----------
    kind : str
        'ripple', 'sidelobe' or 'width'.
    band : dict
        Keys freqs (kHz in the band), median (median value of the non-conforming frequencies),
        zero_frac (fraction of the band's trials that reached penalty 0) and seed (for --seed).
    targets : tuple of float
        (ripple dB, sidelobe dB, transition width deg).
    left, right : float
        FOV bounds, deg, passed through so the re-run uses the same FOV.
    run : dict
        Settings of the run that produced the band (root attributes; may be empty for old files):
        antenna_pattern, outdir, pop_size, num_trials, resolution, spacing, antennas_down.
    """
    t_rip, t_sl, t_tw = targets
    if kind == "ripple":
        ripples = sorted({v for v in (1.0, t_rip) if v < band["median"]} | {t_rip})
        sidelobes, widths = [t_sl, t_sl + 3], [t_tw, t_tw + 2]
    elif kind == "sidelobe":
        ripples, sidelobes, widths = [t_rip, t_rip + 1], [t_sl], [t_tw, t_tw + 2]
    else:
        ripples, sidelobes, widths = [t_rip], [t_sl, t_sl + 3], [t_tw, t_tw + 2]

    trials = int(run.get("num_trials", SOLVER_NUM_TRIALS))
    pop = int(run.get("pop_size", SOLVER_POP_SIZE))
    if band["zero_frac"] < 0.3:
        trials, pop = 2 * trials, 2 * pop

    def join(values):
        return ",".join(f"{v:g}" for v in values)

    # '=' form: argparse would read a bare '-15,-12' as an option name
    cmd = (f"python3 batch_genetic_solver.py {run.get('antenna_pattern', 'PATTERN.npz')} "
           f"{run.get('outdir', 'OUTDIR')} {freq_spec(band['freqs'])} "
           f"--ripple {join(ripples)} --side-lobes={join(sidelobes)} --transition-width {join(widths)} "
           f"--left-bound={left:g} --right-bound={right:g} "
           f"--resolution {float(run.get('resolution', SOLVER_RESOLUTION)):g} "
           f"--spacing {float(run.get('spacing', SOLVER_SPACING)):g} "
           f"--num-trials {trials} --pop-size {pop} --seed {band['seed']}")
    down = np.atleast_1d(run.get("antennas_down", []))
    if down.size:
        cmd += f" --antennas-down {','.join(str(int(a)) for a in down)}"
    return cmd


def nonconforming(rows, column, threshold):
    """True where rows[column] is above threshold (NaN, i.e. not graded, is never flagged).
    For the width, a capped measurement is also non-conforming."""
    v = np.array([r[column] for r in rows], dtype=float)
    flags = ~np.isnan(v) & (v > threshold)
    if column == "tw_excess_deg":
        flags |= np.array([r["tw_capped"] for r in rows], dtype=bool)
    return flags


def band_run(span, runs):
    """Settings for a band's hint: the first input file holding the band, with its directory as OUTDIR."""
    path = span[0]["files"][0]
    run = dict(runs[path])
    run["outdir"] = os.path.dirname(path) or "."
    return run


def describe_bands(kind, column, rows, all_flags, bridge, targets, left, right, runs):
    """Statistics, details and re-run hint for each problem band of one constraint (list of dicts)."""
    flags = all_flags[kind]
    out = []
    for lo, hi in find_bands(flags, bridge):
        span = rows[lo:hi + 1]
        bad_idx = [i for i in range(lo, hi + 1) if flags[i]]
        bad = [rows[i] for i in bad_idx]
        vals = np.array([r[column] for r in bad], dtype=float)
        order = np.argsort(vals)[::-1][:3]   # worst first
        tried = {}
        for r in bad:
            for combo, n in r["combos_tried"].items():
                tried[combo] = tried.get(combo, 0) + n
        run = band_run(span, runs)
        band = {
            "lo": lo, "hi": hi, "freqs": [r["freq_khz"] for r in span],
            "n_bad": len(bad), "n_span": len(span),
            "n_capped": sum(r["tw_capped"] for r in bad),
            "median": float(np.median(vals)),
            "worst": float(vals.max()),
            "worst_at": [(bad[i]["freq_khz"], vals[i]) for i in order],
            "combos": sorted({(r["sel_ripple"], r["sel_sidelobe"], r["sel_tw"]) for r in bad}),
            "tried": sorted(tried.items()),
            "min_penalty": min(r["min_penalty"] for r in bad),
            "n_no_sl": sum(r["selection"] == SEL_NONE for r in bad),
            "also": {k: int(sum(all_flags[k][i] for i in bad_idx)) for k in all_flags if k != kind},
            "zero_frac": sum(r["trials_zero"] for r in span) / max(1, sum(r["trials_run"] for r in span)),
            "seed": hint_seed(run_seed(run), kind, [r["freq_khz"] for r in span]),
        }
        band["hint"] = rerun_hint(kind, band, targets, left, right, run)
        out.append(band)
    return out


def compress_khz(rows, flags):
    """Flagged frequencies as '8000–8300, 9100' (kHz), grouped by position in rows."""
    return ", ".join(f"{rows[lo]['freq_khz']}" if lo == hi else f"{rows[lo]['freq_khz']}–{rows[hi]['freq_khz']}"
                     for lo, hi in find_bands(flags, 0))


def run_line(path, run):
    """One-line description of the run that wrote a file."""
    name = os.path.basename(path)
    if "num_trials" not in run:
        seed = run_seed(run)
        return f"{name}: no run settings stored (older solver)" + (f", seed {seed}" if seed is not None else "")
    down = np.atleast_1d(run.get("antennas_down", []))

    def lst(key):
        return ",".join(f"{v:g}" for v in np.atleast_1d(run[key]))
    return (f"{name}: {os.path.basename(str(run['antenna_pattern']))}, {len(np.atleast_1d(run['freqs_khz']))} freqs, "
            f"rip {lst('ripples')} | sl {lst('sidelobes')} | tw {lst('transition_widths')}, "
            f"pop {int(run['pop_size'])} x {int(run['num_trials'])} trials, seed {int(run['seed'])}, "
            f"antennas down: {','.join(str(int(a)) for a in down) if down.size else 'none'}")


def print_report(paths, runs, rows, targets, left, right, fov_source, bins, bands, dup_notes):
    """Print the header, the per-bin summary table and the problem bands with re-run hints."""
    t_rip, t_sl, t_tw = targets
    khz = [r["freq_khz"] for r in rows]
    no_sl = np.array([r["selection"] == SEL_NONE for r in rows])

    print(f"\n{RED}======== Genetic Array Constraint Stats ========{RESET}")
    print(f"{GREEN}Files:{RESET}")
    for path in paths:
        print(f"  {run_line(path, runs[path])}")
    for note in dup_notes:
        print(f"{YELLOW}Note:{RESET} {note}")
    print(f"{GREEN}Frequencies:{RESET} {len(rows)}, {khz[0] / 1000:.3f}–{khz[-1] / 1000:.3f} MHz")
    print(f"{GREEN}Targets:{RESET} ripple ≤ {t_rip:g} dB, sidelobe ≤ {t_sl:g} dB, "
          f"transition width ≤ {t_tw:g} deg")
    print(f"{GREEN}FOV bounds [deg]:{RESET} {left:g} to {right:g} ({fov_source})")
    buffers = [r["buffer_deg"] for r in rows]
    print(f"{GREEN}Transition zone B [deg]:{RESET} {min(buffers):.1f}–{max(buffers):.1f} past the FOV edge "
          f"({BUFFER_LOBES} sidelobe widths, at least the target width); sidelobes graded beyond it")
    colour = RED if no_sl.any() else GREEN
    print(f"{colour}No sidelobe-compliant trial:{RESET} {int(no_sl.sum())} of {len(rows)}"
          + (f" ({compress_khz(rows, no_sl)} kHz)" if no_sl.any() else ""))

    print(f"\n{BLUE}Summary (share of frequencies per bin){RESET}")
    width = 13
    for kind, label, column, unit in CONSTRAINTS:
        edges, labels = bins[kind]
        idx = bin_index([r[column] for r in rows], edges)
        n_ok = len(rows) - int(np.sum(bands[kind]["flags"]))
        head = f"  {label + ' [' + unit + ']':<20}" + "".join(f"{lab:<{width}}" for lab in labels)
        cells = [f"{100 * np.mean(idx == i):.0f}% ({int(np.sum(idx == i))})" for i in range(len(labels))]
        print(head + "conforming")
        print(f"  {'':<20}" + "".join(f"{c:<{width}}" for c in cells) + f"{100 * n_ok / len(rows):.0f}%")
        n_unbinned = int(np.sum(idx < 0))
        if n_unbinned:
            print(f"  {'':<20}({n_unbinned} with no sidelobe zone on the grid; not graded)")
        if kind == "width":
            n_capped = sum(r["tw_capped"] for r in rows)
            if n_capped:
                print(f"  {'':<20}({n_capped} still above the {t_sl:g} dB ceiling at the end of the "
                      f"transition zone; width capped at B, non-conforming)")

    for kind, label, column, unit in CONSTRAINTS:
        band_list = bands[kind]["bands"]
        print(f"\n{BLUE}Problem bands: {label.lower()}{RESET} ({len(band_list)})")
        for b in band_list:
            worst = f"{b['worst']:.2f} {unit}"
            median = f"{b['median']:.2f} {unit}"
            combos = " ".join(f"{r:g}/{s:g}/{t:g}" for r, s, t in b["combos"])
            tried = " ".join(f"{r:g}/{s:g}/{t:g} x{n}" for (r, s, t), n in b["tried"])
            capped_note = f", {b['n_capped']} capped at B" if b["n_capped"] and kind == "width" else ""
            worst_at = ", ".join(f"{k / 1000:.3f} ({v:.2f})" for k, v in b["worst_at"])
            also = ", ".join(f"{k} {n}" for k, n in b["also"].items())
            no_sl = f" | {RED}no SL-compliant trial: {b['n_no_sl']}{RESET}" if b["n_no_sl"] else ""
            span = f"{b['freqs'][0] / 1000:.3f}" + (f"–{b['freqs'][-1] / 1000:.3f}" if len(b["freqs"]) > 1 else "")
            print(f"  {YELLOW}{span} MHz{RESET} | "
                  f"{b['n_bad']}/{b['n_span']} bad | median {median}, worst {worst}{capped_note} | "
                  f"{100 * b['zero_frac']:.0f}% trials at penalty 0, lowest penalty {b['min_penalty']:.3g}")
            print(f"    worst at [MHz]: {worst_at} | also failing: {also}{no_sl}")
            print(f"    tried (trials): {tried} | selected: {combos}")
            print(f"    hint: {b['hint']}")
    print(f"\n{BLUE}Combos are ripple/sidelobe/width. 'also failing' counts the band's bad frequencies that "
          f"miss the other constraints too. Hints are rules of thumb"
          + (", replace PATTERN.npz and OUTDIR" if any("num_trials" not in r for r in runs.values()) else "")
          + f".{RESET}")


def write_csv(path, rows):
    """Write one row per frequency (columns CSV_COLUMNS)."""
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (f"{r[k]:.4f}" if isinstance(r[k], float) else int(r[k])
                                 if isinstance(r[k], (bool, np.bool_)) else r[k]) for k in CSV_COLUMNS})


def plot_summary(path, rows, targets, bins, bands):
    """Three stacked panels (ripple, sidelobe excess, width excess) against frequency, coloured by bin."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    mhz = np.array([r["freq_khz"] for r in rows]) / 1000
    half = 0.5 * (np.median(np.diff(mhz)) if len(mhz) > 1 else 0.1)
    thresholds = {"ripple": targets[0], "sidelobe": 0.0, "width": 0.0}
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(11, 9), constrained_layout=True)

    for ax, (kind, label, column, unit) in zip(axes, CONSTRAINTS):
        edges, labels = bins[kind]
        cmap = LinearSegmentedColormap.from_list("bins", BIN_COLOURS)
        colours = [cmap(x) for x in np.linspace(0, 1, len(labels))]
        v = np.array([r[column] for r in rows], dtype=float)
        idx = bin_index(v, edges)

        for lo, hi in bands[kind]["bands"]:
            ax.axvspan(mhz[lo] - half, mhz[hi] + half, color="#dc3c3d", alpha=0.10, lw=0, zorder=0)
        ax.axhline(thresholds[kind], ls="--", lw=1, color="#555555", zorder=1)
        capped = np.array([kind == "width" and r["tw_capped"] for r in rows], dtype=bool)
        for i, (lab, col) in enumerate(zip(labels, colours)):
            m = (idx == i) & np.isfinite(v) & ~capped
            if m.any():
                ax.scatter(mhz[m], v[m], s=28, color=col, edgecolor="#333333", lw=0.4, label=lab, zorder=3)
            m = (idx == i) & capped
            if m.any():
                ax.scatter(mhz[m], v[m], marker="^", s=40, color=col, edgecolor="#333333", lw=0.4,
                           label=f"{lab}, capped at B", zorder=3)

        n_ok = len(rows) - int(np.sum(bands[kind]["flags"]))
        ax.set_title(f"{label} [{unit}]: {100 * n_ok / len(rows):.0f}% conforming ({n_ok}/{len(rows)})",
                     loc="left", fontsize=10)
        ax.set_ylabel(unit)
        ax.grid(True, color="#e7e7e7", lw=0.6, zorder=0)
        ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
    axes[-1].set_xlabel("Frequency [MHz]")
    fig.suptitle(f"Selected solution per frequency vs targets: ripple ≤ {targets[0]:g} dB, "
                 f"sidelobe ≤ {targets[1]:g} dB, width ≤ {targets[2]:g} deg (shaded: problem bands)",
                 fontsize=10)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def parser():
    """Parse CLI arguments."""
    def existing_file(arg):
        if not os.path.isfile(arg):
            raise argparse.ArgumentTypeError(f"{RED}'{arg}' is not a file{RESET}")
        return arg

    def bin_edges(arg):
        try:
            edges = [float(x) for x in arg.split(",")]
        except ValueError:
            raise argparse.ArgumentTypeError(f"{RED}'{arg}' must be comma-separated numbers{RESET}")
        if np.any(np.diff(edges) <= 0):
            raise argparse.ArgumentTypeError(f"{RED}bin edges '{arg}' must be strictly ascending{RESET}")
        return edges

    p = argparse.ArgumentParser(description="Grade batch_genetic_solver.py results against constraints.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("results", nargs="+", type=existing_file, help="results_*.hdf5 file(s); frequencies are pooled")
    p.add_argument("--target-ripple", type=float, help="max passband ripple, dB (default: tightest in files)")
    p.add_argument("--target-sidelobe", type=float, help="sidelobe ceiling, dB (default: tightest in files)")
    p.add_argument("--target-width", type=float, help="transition width, deg (default: tightest in files)")
    p.add_argument("--ripple-bins", type=bin_edges, default="1,2,3", help="ripple bin edges, dB")
    p.add_argument("--sidelobe-bins", type=bin_edges, default="0,2,5", help="sidelobe excess bin edges, dB")
    p.add_argument("--width-bins", type=bin_edges, default="0,2,5", help="transition width excess bin edges, deg")
    p.add_argument("--left-bound", type=float, help="FOV left bound, deg (default: stored, else -fov_width/2)")
    p.add_argument("--right-bound", type=float, help="FOV right bound, deg (default: stored, else +fov_width/2)")
    p.add_argument("--bridge", type=int, default=1, help="conforming frequencies allowed inside a band")
    p.add_argument("--outdir", help="output directory (default: directory of the first input file)")
    p.add_argument("--name", help="output file stem (default: first input file name)")
    p.add_argument("--no-plot", action="store_true", help="skip the PNG")
    return p


def main():
    """Load, select one solution per frequency, grade it, and report / write outputs."""
    p = parser()
    args = p.parse_args()
    if args.bridge < 0:
        p.error("--bridge must be >= 0")

    try:
        trials, sources, fov_width, runs = load_results(args.results)
        left, right, fov_source = fov_bounds(runs, fov_width, args.left_bound, args.right_bound)
    except (OSError, ValueError) as e:
        p.error(f"{RED}{e}{RESET}")
    if left >= right:
        p.error(f"{RED}left bound {left:g} must be below right bound {right:g}{RESET}")

    combos = [rec["combo"] for recs in trials.values() for rec in recs]
    targets = (
        min(c[0] for c in combos) if args.target_ripple is None else args.target_ripple,
        min(c[1] for c in combos) if args.target_sidelobe is None else args.target_sidelobe,
        min(c[2] for c in combos) if args.target_width is None else args.target_width,
    )

    dup_notes = [f"{khz} kHz is in {len(files)} files ({', '.join(files)}); trials pooled"
                 for khz, files in sorted(sources.items()) if len(files) > 1]
    dup_notes += [f"{khz} kHz has no trials; skipped" for khz in sorted(sources) if khz not in trials]

    rows = []
    for khz in sorted(trials):
        row = select_best(trials[khz], left, right, targets, khz)
        rows.append({"freq_khz": khz, **row})

    bins = {"ripple": (args.ripple_bins, bin_labels(args.ripple_bins, False)),
            "sidelobe": (args.sidelobe_bins, bin_labels(args.sidelobe_bins, True)),
            "width": (args.width_bins, bin_labels(args.width_bins, True))}
    thresholds = {"ripple": targets[0], "sidelobe": 0.0, "width": 0.0}
    all_flags = {kind: nonconforming(rows, column, thresholds[kind]) for kind, _, column, _ in CONSTRAINTS}
    bands = {kind: {"flags": all_flags[kind],
                    "bands": describe_bands(kind, column, rows, all_flags, args.bridge, targets, left, right, runs)}
             for kind, _, column, _ in CONSTRAINTS}

    print_report(args.results, runs, rows, targets, left, right, fov_source, bins, bands, dup_notes)

    outdir = args.outdir or os.path.dirname(os.path.abspath(args.results[0]))
    os.makedirs(outdir, exist_ok=True)
    stem = args.name or os.path.splitext(os.path.basename(args.results[0]))[0]
    csv_path = os.path.join(outdir, f"{stem}_stats.csv")
    write_csv(csv_path, rows)
    print(f"\n{GREEN}Saved:{RESET} {csv_path}")
    if not args.no_plot:
        png_path = os.path.join(outdir, f"{stem}_stats.png")
        plot_bands = {k: {"flags": v["flags"], "bands": [(b["lo"], b["hi"]) for b in v["bands"]]}
                      for k, v in bands.items()}
        plot_summary(png_path, rows, targets, bins, plot_bands)
        print(f"{GREEN}Saved:{RESET} {png_path}")


if __name__ == "__main__":
    main()
