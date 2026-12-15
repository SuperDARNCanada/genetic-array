#!/usr/bin/env python3
"""Convert xnec2c radiation-pattern CSVs (--write-rdpat) into .npz element patterns.

Usage:
    python3 reading_xnec2c.py CSV [CSV ...] OUT [--mhz SPEC] [--split | --combined] [options]
    SPEC (MHz): 10.5 | 10.5,12.0 | 8:10:0.1  (start:stop[:step], inclusive, step defaults to 0.5)

Input CSV columns: mhz, phi, theta, gain_total, gain_horiz, gain_vert, gain_rhcp, gain_lhcp.
Without --mhz, a single frequency is inferred from names like ttfd_10500kHz.csv or ttfd_10.5MHz.csv
(disable with --no-name-hint); otherwise all frequencies are read. A frequency found in two CSVs is
an error unless --force-merge.

Output arrays: data (181, 360) dB, rows = theta 0..180 (from zenith), cols = az 0..359, missing
cells = -99.99; az (360,); el (181,). The grid is rotated so boresight is at az = 90
(--boresight-phi, --mirror).
    --split one file per frequency, keys data, az, el, freqs (1,) MHz
        OUT is a directory : OUT/<prefix><kHz>kHz.npz
        OUT is a file      : OUT (one frequency) or <OUT stem>_<kHz>kHz.npz
    --combined (default) one file, keys data_<kHz>kHz (e.g. data_10500kHz), az, el, freqs (MHz)
        OUT is a directory : OUT/<prefix><start>-<stop>kHz_step<step>kHz.npz
        OUT is a file      : OUT if it ends in .npz, else OUT_<start>-<stop>kHz_step<step>kHz.npz
Split files feed beam_corrections.py and single-frequency solver runs; combined files feed
multi-frequency batch_genetic_solver.py runs.
--plot also draws every written npz with plot_xnec2c.py's defaults (cuts, side view, az-el map, metrics).
"""
import argparse
import os
import re
import sys
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Terminal colour codes (disabled when stdout is not a TTY)
# ---------------------------------------------------------------------------
if sys.stdout.isatty():
    RED    = "\033[91m"
    GREEN  = "\033[92m"
    YELLOW = "\033[93m"
    BLUE   = "\033[94m"
    RESET  = "\033[0m"
else:
    RED = GREEN = YELLOW = BLUE = RESET = ""

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
FLOOR      = -99.99          # floor value for missing / no-data cells
COLAT_ROW  = 70              # theta index batch_genetic_solver.py uses (20° elevation)
NTHETA     = 181             # theta  0..180°
NPHI       = 360             # phi    0..359°
CHUNK_ROWS = 2_000_000       # CSV rows per streaming chunk


# ---------------------------------------------------------------------------
# Frequency filter parsing
# ---------------------------------------------------------------------------

def parse_mhz_arg(raw):
    """Parse --mhz ('10.5', '10.5,12', or inclusive 'start:stop[:step]', step default 0.5) to sorted MHz floats."""
    raw = raw.strip()

    # Range form:  start:stop  or  start:stop:step
    if ':' in raw:
        parts = raw.split(':')
        if len(parts) not in (2, 3):
            raise argparse.ArgumentTypeError(
                f"--mhz range must be 'start:stop' or 'start:stop:step', got '{raw}'")
        start = float(parts[0])
        stop  = float(parts[1])
        step  = float(parts[2]) if len(parts) == 3 else 0.5
        if step <= 0:
            raise argparse.ArgumentTypeError("--mhz step must be positive")
        # np.arange is exclusive of stop; add step/2 to include the endpoint.
        vals = np.arange(start, stop + step / 2, step)
        return sorted(round(float(v), 6) for v in vals)

    # Comma list or single value
    try:
        return sorted(round(float(x.strip()), 6) for x in raw.split(','))
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"--mhz value '{raw}' is not a valid number, comma list, or start:stop:step range")


def freq_from_filename(path):
    """Return the single frequency (MHz, 1-30) named in a CSV filename, or None.

    Matches '<4-6 digits>kHz' or '<decimal>MHz'. Names containing a range such as '8-10'
    (sweep files, e.g. ttfd_8-10_100khz_step.csv) return None.
    """
    name = os.path.basename(path)

    # Reject if the name looks like a range: digits, hyphen, digits before the
    # unit token.  e.g. "8-10_100khz" or "8-20MHz".
    if re.search(r'\d+\-\d+', name):
        return None

    # Match a kHz integer (4–6 digits → 1 MHz to 999.999 MHz after /1000).
    # Require at least 4 digits so that small step values (e.g. "100" kHz) are
    # not mistaken for centre frequencies; 4 digits = at least 1000 kHz = 1 MHz.
    m = re.search(r'(?<![0-9])(\d{4,6})[kK][hH][zZ]', name)
    if m:
        val_mhz = round(int(m.group(1)) / 1000.0, 6)
        # Sanity-check: plausible SuperDARN HF range 1–30 MHz.
        if 1.0 <= val_mhz <= 30.0:
            return val_mhz

    # Match a decimal MHz value (e.g. 10.5MHz).
    m = re.search(r'(?<![0-9])([\d]+\.[\d]+)[mM][hH][zZ]', name)
    if m:
        val_mhz = round(float(m.group(1)), 6)
        if 1.0 <= val_mhz <= 30.0:
            return val_mhz

    return None


# ---------------------------------------------------------------------------
# Core CSV → grid conversion (streaming, memory-efficient)
# ---------------------------------------------------------------------------

def stream_convert(csv_path, gain_col, mhz_filter_set=None, chunk_rows=CHUNK_ROWS):
    """Stream an xnec2c CSV in chunks into one (181, 360) dB grid per frequency (constant memory).

    Parameters
    ----------
    csv_path : str
    gain_col : str
        e.g. 'gain_total'.
    mhz_filter_set : set of float, optional
        Keep only rows within 1e-3 MHz of a member; result keys snap to these values.
    chunk_rows : int

    Returns
    -------
    data_by_freq : dict {MHz: np.ndarray (181, 360)}
        Duplicate cells averaged; missing cells and values below -99.99 set to -99.99.
    total_rows : int
        Rows read, before filtering.
    """
    # --- Peek at the header to find column names, tolerating stray spaces ---
    header = pd.read_csv(csv_path, nrows=0, skipinitialspace=True)
    stripped_by_orig = {c: c.strip() for c in header.columns}
    needed = {"mhz", "phi", "theta", gain_col}
    usecols = [orig for orig, stripped in stripped_by_orig.items() if stripped in needed]
    found   = {stripped_by_orig[c] for c in usecols}
    missing = needed - found
    if missing:
        raise SystemExit(
            f"{RED}CSV '{csv_path}' is missing required column(s): "
            f"{', '.join(sorted(missing))}{RESET}")

    # Use float32 for angles/gains (saves ~half the memory vs float64).
    # Keep mhz as float64 so the round(x, 6) frequency key is not degraded.
    dtype_map = {
        orig: (np.float64 if stripped_by_orig[orig] == "mhz" else np.float32)
        for orig in usecols
    }

    # Accumulators: sum and count per (theta_i, phi_i) cell, per frequency.
    sums   = {}   # {float_mhz: np.ndarray (181,360) float64}
    counts = {}   # {float_mhz: np.ndarray (181,360) int64}
    total_rows = 0
    oob_theta  = 0

    reader = pd.read_csv(csv_path, usecols=usecols, dtype=dtype_map,
                         skipinitialspace=True, chunksize=chunk_rows)
    for chunk in reader:
        # Rename columns to their stripped names so the rest of the code is tidy.
        chunk.columns = [stripped_by_orig[c] for c in chunk.columns]
        total_rows += len(chunk)

        # --- Frequency filter: drop rows whose frequency is not in the filter set ---
        if mhz_filter_set is not None:
            # Build a boolean mask: True if this row's mhz is within 1e-3 of any target.
            # np.isclose is not vectorised over a set, so we build a column of booleans
            # by OR-ing one mask per target frequency.
            keep = np.zeros(len(chunk), dtype=bool)
            for target in mhz_filter_set:
                keep |= np.isclose(chunk["mhz"].to_numpy(), target, atol=1e-3)
            chunk = chunk[keep]
            if chunk.empty:
                continue

        # Round frequency to 6 decimal places for use as a dictionary key.
        freq_keys = chunk["mhz"].round(6).to_numpy()

        # xnec2c prints angles like 0.99999999994945232 — round to nearest integer.
        theta_i = np.rint(chunk["theta"].to_numpy()).astype(np.int64)
        phi_i   = np.rint(chunk["phi"].to_numpy()).astype(np.int64) % NPHI  # fold phi=360 → 0
        gains   = chunk[gain_col].to_numpy(dtype=np.float64)

        # Drop rows with theta outside the valid 0..180 range.
        in_range = (theta_i >= 0) & (theta_i < NTHETA)
        n_bad = int((~in_range).sum())
        if n_bad:
            oob_theta += n_bad
            theta_i, phi_i, gains, freq_keys = (
                arr[in_range] for arr in (theta_i, phi_i, gains, freq_keys))

        # Accumulate into per-frequency grids.
        # np.add.at handles duplicate (theta, phi) pairs correctly (adds each
        # occurrence individually, unlike direct indexing which would only add once).
        for f in np.unique(freq_keys):
            mask = freq_keys == f
            if f not in sums:
                sums[f]   = np.zeros((NTHETA, NPHI), dtype=np.float64)
                counts[f] = np.zeros((NTHETA, NPHI), dtype=np.int64)
            np.add.at(sums[f],   (theta_i[mask], phi_i[mask]), gains[mask])
            np.add.at(counts[f], (theta_i[mask], phi_i[mask]), 1)

    if oob_theta:
        print(f"  {YELLOW}warning:{RESET} {oob_theta} row(s) had theta outside [0, 180] "
              f"and were dropped from '{os.path.basename(csv_path)}'")

    # --- Finalise grids: average multi-hit cells, fill missing cells with FLOOR ---
    # Also snap each accumulated frequency key to the nearest filter target so
    # that minor floating-point drift in the CSV's mhz column (e.g. 10.0 stored
    # as 9.9999997) is corrected to the canonical filter value.  Any key that
    # slipped through the row-level filter but does not actually lie within
    # SNAP_TOL of any target is dropped with a warning.
    SNAP_TOL = 5e-3   # 5 kHz — tighter than the 1 kHz step, wider than float noise

    data_by_freq = {}
    for f_raw, count_grid in counts.items():
        # Snap to nearest filter target when a filter is active.
        if mhz_filter_set is not None:
            targets = np.array(sorted(mhz_filter_set))
            nearest = targets[np.argmin(np.abs(targets - f_raw))]
            if abs(nearest - f_raw) > SNAP_TOL:
                print(f"  {YELLOW}warning:{RESET} accumulated frequency {f_raw:.6f} MHz "
                      f"does not match any --mhz target within {SNAP_TOL*1000:.0f} kHz "
                      f"— dropped (likely a CSV artefact)")
                continue
            f = _round_mhz(nearest)   # use the canonical target value as the key
        else:
            f = _round_mhz(f_raw)

        with np.errstate(invalid="ignore", divide="ignore"):
            data = sums[f_raw] / count_grid  # NaN where count == 0
        missing_mask = count_grid == 0
        n_missing = int(missing_mask.sum())
        if n_missing:
            print(f"  {YELLOW}warning:{RESET} {n_missing} grid cell(s) missing "
                  f"for {f:.3f} MHz in '{os.path.basename(csv_path)}', set to {FLOOR}")
        # Fill missing cells and clamp -999.99 xnec2c no-data sentinel to FLOOR.
        data = np.where(missing_mask, FLOOR, data)
        data = np.where(data < FLOOR, FLOOR, data)
        data_by_freq[f] = data

    return data_by_freq, total_rows


# ---------------------------------------------------------------------------
# Azimuth reorientation
# ---------------------------------------------------------------------------

def reorient(data, boresight_phi=90.0, mirror=False):
    """Roll a (181, 360) grid so NEC phi = boresight_phi (deg, rounded) lands at az = 90; optionally mirror about 90.

    Downstream scripts read az - 90 as degrees from boresight. Default 90 (+y) matches the
    borealis NEC generator, so no roll is applied.
    """
    # Roll the array by -shift columns so boresight_phi lands at column index 90.
    shift = int(round(boresight_phi - 90.0))
    data = np.roll(data, -shift, axis=1)   # new[:,j] = old[:,j+shift]
    if mirror:
        # Reflect: map column j → column (180-j) % 360.
        # This reverses the phi axis about the boresight column (az=90).
        data = data[:, (180 - np.arange(NPHI)) % NPHI]
    return data


# ---------------------------------------------------------------------------
# Symmetry diagnostic
# ---------------------------------------------------------------------------

def report_symmetry(data, half_width=60):
    """Print the peak azimuth and left/right asymmetry (dB) of row COLAT_ROW within ±half_width deg of az = 90.

    A peak far from 90 or large asymmetry suggests a wrong --boresight-phi / --mirror.
    """
    row  = data[COLAT_ROW]
    k    = np.arange(0, half_width + 1)
    left  = row[(90 - k) % NPHI]   # samples to the left of boresight
    right = row[(90 + k) % NPHI]   # samples to the right of boresight
    diff  = np.abs(left - right)
    peak  = int(np.argmax(row[:181]))   # restrict search to front hemisphere
    print(f"    row {COLAT_ROW} (20° el): peak at az={peak} (boresight should be 90)  "
          f"L/R asymmetry ±{half_width}°: mean {diff.mean():.2f} dB, max {diff.max():.2f} dB")


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------

def write_split(data_by_freq, out_stem, boresight_phi, mirror, prefix='reading_xnec2c_outfile_'):
    """Write one npz (keys data, az, el, freqs (1,) MHz) per frequency, after reorient().

    out_stem is a directory (exists or ends with '/'): <out_stem>/<prefix><kHz>kHz.npz
    otherwise: out_stem (one frequency, .npz added if missing) or <stem>_<kHz>kHz.npz.
    """
    az    = np.arange(NPHI,   dtype=np.int64)
    el    = np.arange(NTHETA, dtype=np.int64)
    freqs = sorted(data_by_freq)

    # Determine whether out_stem should be treated as a directory.
    is_dir = os.path.isdir(out_stem) or out_stem.endswith(os.sep)

    paths = []
    for f in freqs:
        data = reorient(data_by_freq[f], boresight_phi, mirror)

        if is_dir:
            # Directory mode: always use prefix + frequency as the filename.
            path = os.path.join(out_stem, f'{prefix}{int(round(f * 1000)):05d}kHz.npz')
        else:
            # File-stem mode: original behaviour, prefix not applied.
            stem = out_stem[:-4] if out_stem.lower().endswith('.npz') else out_stem
            if len(freqs) == 1:
                path = out_stem if out_stem.lower().endswith('.npz') else f'{stem}.npz'
            else:
                path = f'{stem}_{int(round(f * 1000)):05d}kHz.npz'

        _ensure_dir(path)
        # freqs (1,) MHz lets batch_genetic_solver.py verify the kHz in the filename.
        np.savez(path, data=data, az=az, el=el, freqs=np.array([f], dtype=np.float64))
        _print_summary(path, f, data, az, el)
        report_symmetry(data)
        paths.append(path)
    return paths


def write_combined(data_by_freq, out_stem, boresight_phi, mirror, prefix='reading_xnec2c_outfile_allfreqs_'):
    """Write every frequency to one npz, after reorient().

    Keys: data_<kHz>kHz (181, 360) e.g. data_10500kHz; az (360,); el (181,); freqs (N,) MHz.
    Path: <out_stem>/<prefix><range_tag>.npz if out_stem is a directory, else out_stem
    (if it ends in .npz) or <out_stem>_<range_tag>.npz, where range_tag comes from
    _freq_range_tag() (e.g. 08000-10000kHz_step100kHz). Read by batch_genetic_solver.py
    when more than one frequency is requested.
    """
    az    = np.arange(NPHI,   dtype=np.int64)
    el    = np.arange(NTHETA, dtype=np.int64)
    freqs = sorted(data_by_freq)

    # Determine whether out_stem should be treated as a directory.
    is_dir = os.path.isdir(out_stem) or out_stem.endswith(os.sep)

    range_tag = _freq_range_tag(freqs)   # e.g. '08000-10000kHz_step100kHz'

    if is_dir:
        # Directory mode: prefix + start/stop/step as the filename.
        path = os.path.join(out_stem, f'{prefix}{range_tag}.npz')
    else:
        # File-stem mode: explicit .npz used as-is, otherwise append the range tag.
        path  = out_stem if out_stem.lower().endswith('.npz') else f'{out_stem}_{range_tag}.npz'

    arrays = {'az': az, 'el': el, 'freqs': np.array(freqs, dtype=np.float64)}
    for f in freqs:
        data = reorient(data_by_freq[f], boresight_phi, mirror)
        tag  = f'{int(round(f * 1000)):05d}kHz'   # e.g. 10.5 MHz → '10500kHz'
        arrays[f'data_{tag}'] = data

    _ensure_dir(path)
    np.savez(path, **arrays)

    print(f"\n{GREEN}combined output:{RESET} {path}")
    print(f"  frequencies ({len(freqs)}): "
          + ", ".join(f"{int(round(f*1000)):05d} kHz" for f in freqs))
    print(f"  keys: az, el, freqs, "
          + ", ".join(f"data_{int(round(f*1000)):05d}kHz" for f in freqs))
    print(f"  az={az.shape} el={el.shape}")

    # Print per-frequency summary and symmetry report.
    for f in freqs:
        tag  = f'{int(round(f * 1000)):05d}kHz'
        data = arrays[f'data_{tag}']
        print(f"\n  {GREEN}{int(round(f*1000)):05d} kHz{RESET}  "
              f"min={data.min():.2f} dB  max={data.max():.2f} dB")
        report_symmetry(data)
    return path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ensure_dir(path):
    """Create parent directory of path if it does not exist."""
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)


def _print_summary(path, f_mhz, data, az, el):
    """One-line summary of a written .npz file."""
    print(f"{GREEN}{path}:{RESET}  {int(round(f_mhz * 1000)):05d} kHz  "
          f"data={data.shape} {data.dtype}  min={data.min():.2f}  max={data.max():.2f}  "
          f"az={az.shape}[{az.min()}..{az.max()}]  el={el.shape}")


def _freq_range_tag(freqs):
    """Filename tag from sorted MHz freqs: '<start>-<stop>kHz_step<step>kHz' in kHz.

    Single frequency -> '10500kHz'. Uneven spacing -> '<start>-<stop>kHz_<N>freqs'.
    """
    khz = [int(round(f * 1000)) for f in freqs]
    if len(khz) == 1:
        return f'{khz[0]:05d}kHz'
    steps = set(np.diff(khz).tolist())
    if len(steps) == 1:
        return f'{khz[0]:05d}-{khz[-1]:05d}kHz_step{steps.pop()}kHz'
    return f'{khz[0]:05d}-{khz[-1]:05d}kHz_{len(khz)}freqs'


def _round_mhz(v):
    """Round a MHz float to 6 decimal places (used as a dictionary key)."""
    return round(float(v), 6)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    """Parse CLI arguments; adds args.mhz_list (sorted MHz floats, or None)."""
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    # --- Input ---
    p.add_argument(
        'csv', nargs='+',
        help='One or more xnec2c CSV files.  Glob patterns are accepted by the shell '
             '(e.g. ttfd_*.csv).  Each file is streamed independently; a frequency '
             'found in more than one file is an error unless --force-merge is set.'
    )

    # --- Output ---
    p.add_argument(
        'out',
        help='Output path stem.  For --split (default) this is used as the base name: '
             'one frequency → <out> (kept as-is if it ends in .npz); multiple '
             'frequencies → <stem>_<mhz>MHz.npz.  For --combined this is the single '
             'output file (a .npz suffix is added if missing).'
    )

    # Output mode (mutually exclusive; default = split)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        '--split', dest='mode', action='store_const', const='split',
        help='Write one .npz per frequency (default).  Each file is directly usable '
             'as the antenna_pattern argument to batch_genetic_solver.py.'
    )
    mode.add_argument(
        '--combined', dest='mode', action='store_const', const='combined',
        help='Write all frequencies into a single .npz with keys data_<kHz>, az, el, '
             'freqs.  Useful for archiving; not directly read by batch_genetic_solver.py.'
    )
    p.set_defaults(mode='combined')

    # --- Frequency filter ---
    p.add_argument(
        '--mhz',
        help='Frequency filter in MHz.  Accepts:\n'
             '  single value : --mhz 10.5\n'
             '  comma list   : --mhz 10.5,12.0,14.0\n'
             '  range        : --mhz 10.5:14.5:0.5  (start:stop:step, all inclusive)\n'
             'If omitted, all frequencies found in the CSV(s) are converted.\n'
             'Frequencies in the filter that are absent from all CSVs produce a warning.'
    )
    p.add_argument(
        '--no-name-hint', action='store_true',
        help='Do not attempt to infer the frequency from the CSV filename.  '
             'Normally a filename like ttfd_10500kHz.csv or ttfd_10.5MHz.csv is used '
             'to pre-filter that file\'s chunks to that frequency, which is faster '
             'when the file contains many frequencies.  Disable this if the filename '
             'frequency does not match the data.'
    )

    # --- Duplicate handling ---
    p.add_argument(
        '--force-merge', action='store_true',
        help='If the same frequency appears in multiple input CSV files, average the '
             'grids instead of raising an error.  By default a duplicate is an error '
             'because it usually indicates a filename or frequency mismatch.'
    )

    # --- Pattern reorientation ---
    p.add_argument(
        '--boresight-phi', type=float, default=90.0,
        help='NEC phi angle (degrees) of the antenna boresight in the CSV.  '
             'The grid is rotated so this direction lands at az=90 in the output, '
             'which is the convention batch_genetic_solver.py expects.  '
             'Default: %(default)s° (+y axis, nec_sd_generator.py convention).'
    )
    p.add_argument(
        '--mirror', action='store_true',
        help='Reflect the azimuth axis about boresight after rotation.  Use this if '
             'the solver\'s left/right convention is opposite to the CSV.'
    )

    # --- Output prefix (split mode, directory output) ---
    p.add_argument(
        '--prefix', default='reading_xnec2c_outfile_',
        help='Filename prefix used when writing split files into a directory.\n'
             'Output filenames become <outdir>/<prefix><mhz>MHz.npz.\n'
             'Example: --prefix ttfd_  →  npz_files/ttfd_8.000MHz.npz\n'
             'Ignored when out is a file path rather than a directory.\n'
             'Default: %(default)s'
    )

    # --- Gain column ---
    p.add_argument(
        '--gain-col', default='gain_total',
        help='Which gain column to convert (default: %(default)s).  Other options: '
             'gain_horiz, gain_vert, gain_rhcp, gain_lhcp.'
    )

    # --- Plots ---
    p.add_argument(
        '--plot', action='store_true',
        help='After writing, plot every .npz with plot_xnec2c.py defaults (figures next to each file).'
    )

    # --- Performance ---
    p.add_argument(
        '--chunk-rows', type=int, default=CHUNK_ROWS,
        help='CSV rows to read per streaming chunk (default: %(default)s).  '
             'Lower this value if memory is tight on large files.'
    )

    args = p.parse_args()

    # Parse --mhz into a sorted list of floats (None if not given).
    if args.mhz is not None:
        try:
            args.mhz_list = parse_mhz_arg(args.mhz)
        except argparse.ArgumentTypeError as e:
            p.error(str(e))
    else:
        args.mhz_list = None

    return args


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    """Stream each CSV, merge per-frequency grids (checking duplicates), then write split or combined npz."""
    args = parse_args()

    # Build the frequency filter set for fast O(1) membership tests.
    # None means "accept everything".
    filter_set = set(args.mhz_list) if args.mhz_list is not None else None

    # ------------------------------------------------------------------
    # Pass 1: stream each CSV and collect per-frequency grids.
    # ------------------------------------------------------------------
    # all_data maps  float_mhz → (grid, source_csv_path).
    # Tracking the source lets us give a clear duplicate-origin error.
    all_data   = {}   # {float_mhz: np.ndarray (181,360)}
    all_source = {}   # {float_mhz: str}  — which CSV contributed this grid

    for csv_path in args.csv:
        if not os.path.isfile(csv_path):
            sys.exit(f"{RED}File not found: {csv_path}{RESET}")

        # --- Optionally infer a per-file frequency hint from the filename ---
        file_hint = None
        if not args.no_name_hint:
            file_hint = freq_from_filename(csv_path)
            if file_hint is not None:
                print(f"{BLUE}'{os.path.basename(csv_path)}':{RESET} "
                      f"inferred frequency {file_hint:.3f} MHz from filename")

        # Build the effective filter for this file:
        #   - if the user gave --mhz, honour it
        #   - else if a filename hint was found, use that as a single-frequency filter
        #     (avoids reading rows for irrelevant frequencies in multi-freq CSVs)
        #   - else no filter → read everything
        if filter_set is not None:
            effective_filter = filter_set
        elif file_hint is not None:
            effective_filter = {file_hint}
        else:
            effective_filter = None

        print(f"\n{BLUE}Reading:{RESET} {csv_path}")
        data_by_freq, total_rows = stream_convert(
            csv_path,
            gain_col=args.gain_col,
            mhz_filter_set=effective_filter,
            chunk_rows=args.chunk_rows,
        )
        print(f"  read {total_rows:,} row(s), found {len(data_by_freq)} frequency/ies")

        # --- Merge into the global accumulator, checking for duplicates ---
        for f, grid in data_by_freq.items():
            f_key = _round_mhz(f)
            if f_key in all_data:
                if args.force_merge:
                    # Average the two grids cell-by-cell.
                    print(f"  {YELLOW}warning:{RESET} {f_key:.3f} MHz also in "
                          f"'{all_source[f_key]}' — averaging grids (--force-merge)")
                    all_data[f_key] = (all_data[f_key] + grid) / 2.0
                else:
                    sys.exit(
                        f"{RED}Error: {f_key:.3f} MHz appears in both "
                        f"'{all_source[f_key]}' and '{csv_path}'.\n"
                        f"Use --force-merge to average them instead of erroring.{RESET}"
                    )
            else:
                all_data[f_key]   = grid
                all_source[f_key] = csv_path

    # ------------------------------------------------------------------
    # Validate: warn about filter frequencies not found in any file.
    # ------------------------------------------------------------------
    if filter_set is not None:
        for target in sorted(filter_set):
            matches = [f for f in all_data if abs(f - target) < 1e-3]
            if not matches:
                print(f"  {YELLOW}warning:{RESET} --mhz requested {target:.3f} MHz "
                      f"but it was not found in any input file")

    if not all_data:
        sys.exit(f"{RED}No frequency data was produced.  "
                 f"Check that the input files are not empty and that --mhz matches "
                 f"frequencies present in the data.{RESET}")

    print(f"\n{GREEN}Total frequencies to write:{RESET} {len(all_data)} "
          + "(" + ", ".join(f"{f:.3f}" for f in sorted(all_data)) + " MHz)")

    # ------------------------------------------------------------------
    # Reorient and write output.
    # ------------------------------------------------------------------
    if args.mode == 'split':
        written = write_split(all_data, args.out, args.boresight_phi, args.mirror,
                            prefix=args.prefix)
    else:
        # Default: --combined
        written = [write_combined(all_data, args.out, args.boresight_phi, args.mirror, prefix=args.prefix)]

    if args.plot:
        import plot_xnec2c  # imported here so plain conversions never load matplotlib or LaTeX
        for path in written:
            plot_xnec2c.plot_npz(path)


if __name__ == "__main__":
    main()