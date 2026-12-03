#!/usr/bin/env python3
"""Convert one or more xnec2c radiation-pattern CSV files into .npz pattern files.

CSV columns (xnec2c export):
    mhz, phi, theta, gain_total, gain_horiz, gain_vert, gain_rhcp, gain_lhcp

Output arrays per frequency (matches the genetic-array pattern format):
    data : (181, 360) float64  gain in dB; rows = theta 0..180°, cols = phi 0..359°
                                missing/below-floor values set to -99.99
    az   : (360,)   int64      0..359  (NEC phi; boresight at az=90 after reorientation)
    el   : (181,)   int64      0..180  (NEC theta, degrees from zenith)

Azimuth convention
------------------
batch_genetic_solver.py evaluates np.interp(az_solver, az - 90, data[70]), so the
antenna BORESIGHT must sit at az=90 in the output file.  nec_sd_generator.py places
boresight on +y (NEC phi=90), so --boresight-phi defaults to 90 and no rotation is
needed for standard SuperDARN models.  Use --boresight-phi if your model points
elsewhere, and --mirror if left/right is swapped relative to the solver convention.

Multi-file / multi-frequency workflow
--------------------------------------
Any number of CSV files may be passed at once.  Each is streamed independently.
Frequencies are collected across all files; a frequency that appears in more than
one file is an error (--force-merge overrides and averages the grids).

Frequency filtering (--mhz)
----------------------------
Accepts a single value, a comma-separated list, or a start:stop:step range (MHz):
    --mhz 10.5              keep only 10.5 MHz
    --mhz 10.5,12.0,14.0   keep those three frequencies
    --mhz 10.5:14.5:0.5    10.5, 11.0, 11.5, …, 14.5

Frequencies can also be inferred from filenames (see --no-name-hint).

Output modes (--split / --combined)
------------------------------------
--split (default)
    One .npz per frequency:  <out>_<mhz>MHz.npz
    If only one frequency is produced and <out> already ends in '.npz', that name
    is used as-is (no suffix appended).
    These files are directly usable as the 'antenna_pattern' argument to
    batch_genetic_solver.py.

--combined
    One .npz containing all frequencies with keys:
        freqs         : (N,) float64  — frequency values in MHz, sorted ascending
        data_<tag>    : (181,360)     — gain grid for that frequency
        az            : (360,) int64  — shared azimuth axis
        el            : (181,) int64  — shared elevation axis
    <tag> is the MHz value formatted as an integer kHz (e.g. 10500 for 10.5 MHz),
    matching the group-name convention used in results.hdf5.
    batch_genetic_solver.py does not natively read this format; pass the file through
    --split-combined (see below) or load it in a custom script.

Usage examples
--------------
    # Single CSV, all frequencies → one file per frequency
    xnec2c_csv_to_npz.py pattern.csv out.npz

    # Single CSV, one frequency → out.npz (no suffix when only one frequency)
    xnec2c_csv_to_npz.py pattern.csv out.npz --mhz 10.5

    # Multiple CSVs, each named like ttfd_10500kHz.csv → frequency inferred from name
    xnec2c_csv_to_npz.py ttfd_*.csv out.npz

    # Multiple CSVs with explicit frequency list, combined output
    xnec2c_csv_to_npz.py f1.csv f2.csv f3.csv out.npz --mhz 10.5,12.0,14.0 --combined

    # Range filter, split output (default)
    xnec2c_csv_to_npz.py sweep.csv out.npz --mhz 10.5:14.5:0.5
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
    """Parse --mhz into a sorted list of float MHz values.

    Accepted forms
    --------------
    Single value  : "10.5"           → [10.5]
    Comma list    : "10.5,12.0,14.0" → [10.5, 12.0, 14.0]
    Range         : "10.5:14.5:0.5"  → [10.5, 11.0, 11.5, …, 14.5]
                    Format is  start:stop:step  (all inclusive, MHz).
                    step is optional and defaults to 0.5 MHz.
    """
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
    """Try to extract a *single* operating frequency in MHz from a CSV filename.

    Recognised patterns (case-insensitive):
        ttfd_10500kHz.csv   → 10.5 MHz   (kHz integer, 4-6 digits)
        ttfd_10.5MHz.csv    → 10.5 MHz   (decimal MHz)

    A filename that describes a *sweep* rather than a single frequency is NOT
    matched:
        ttfd_8-10_100khz_step.csv  → None  (range 8-10, step 100 kHz — no hint)

    The heuristic for "this looks like a step size, not a centre frequency":
      - A kHz value below 1000 (i.e. < 1 MHz) is almost certainly a step size
        or resolution, not an operating frequency.  SuperDARN HF is 8–20 MHz.
      - A filename containing digits separated by a hyphen before the kHz/MHz
        token (e.g. "8-10") signals a range; the token after is likely a step.

    Returns float MHz or None if no confident single-frequency match is found.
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
    """Read a CSV in chunks and accumulate (sum, count) gain grids per frequency.

    A full xnec2c export can contain tens of millions of rows.  Loading the whole
    file and calling pivot_table builds large intermediate structures that can
    exhaust memory.  Streaming in fixed-size chunks and accumulating into small
    (181, 360) arrays keeps peak memory roughly constant regardless of file size.

    Parameters
    ----------
    csv_path : str
        Path to the xnec2c CSV export.
    gain_col : str
        Name of the gain column to read (e.g. 'gain_total').
    mhz_filter_set : set of float, optional
        If provided, only frequencies whose rounded value is within 1e-3 MHz of
        any member of this set are accumulated.  Other rows are dropped as each
        chunk is read, so they never accumulate in memory.
    chunk_rows : int
        Number of CSV rows to read per chunk.

    Returns
    -------
    data_by_freq : dict {float: np.ndarray (181, 360)}
        Averaged gain grid for each frequency found (or filtered).
    total_rows : int
        Total number of data rows read (for diagnostics).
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
    """Rotate (and optionally mirror) the azimuth axis so boresight lands at az=90.

    batch_genetic_solver.py evaluates np.interp(az_solver, az - 90, data[row]),
    so az=90 must be the boresight direction in the output file.

    Parameters
    ----------
    data : np.ndarray (181, 360)
        Gain grid in NEC phi order (az 0..359).
    boresight_phi : float
        NEC phi angle (degrees) at which the antenna boresight points in the CSV.
        Default 90 = +y, which is the nec_sd_generator.py convention; no roll needed.
    mirror : bool
        If True, reflect the azimuth axis about az=90 (swaps left and right).
        Use this when the solver's azimuth convention is opposite to NEC's phi.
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
    """Report the peak azimuth and left/right symmetry at the solver's elevation cut.

    A perfectly symmetric element pattern has 0 dB asymmetry everywhere.
    Large asymmetry at boresight suggests the boresight-phi or mirror flag is wrong.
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
    """Write one .npz file per frequency.

    File naming
    -----------
    If out_stem is a directory (exists as one, or ends with os.sep):
        <out_stem>/<prefix><mhz>MHz.npz   e.g. npz_files/ttfd_8.000MHz.npz

    If out_stem looks like a file path:
        Single frequency  → used as-is if it ends in .npz, else <stem>.npz
        Multiple          → <stem>_<mhz>MHz.npz  (prefix is not applied in this
                            case because the stem already names the file)
    """
    az    = np.arange(NPHI,   dtype=np.int64)
    el    = np.arange(NTHETA, dtype=np.int64)
    freqs = sorted(data_by_freq)

    # Determine whether out_stem should be treated as a directory.
    is_dir = os.path.isdir(out_stem) or out_stem.endswith(os.sep)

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
        np.savez(path, data=data, az=az, el=el)
        _print_summary(path, f, data, az, el)
        report_symmetry(data)


def write_combined(data_by_freq, out_stem, boresight_phi, mirror, prefix='reading_xnec2c_outfile_allfreqs_'):
    """Write all frequencies into a single .npz file.

    Key layout
    ----------
    freqs         : (N,) float64  — sorted MHz values
    az            : (360,) int64  — shared phi axis (0..359)
    el            : (181,) int64  — shared theta axis (0..180)
    data_<tag>    : (181,360) float64  — gain grid for that frequency
                    <tag> = kHz as a zero-padded 5-digit integer,
                    e.g. 10.5 MHz → data_10500

    This matches the group-name convention used in results.hdf5 so a custom
    loader can use the same key derivation:
        tag = f'{int(freq_mhz * 1000):05d}'
        data = npz[f'data_{tag}']

    batch_genetic_solver.py expects a file with keys {data, az, el} only —
    it does not read this combined format directly.  Pass individual frequency
    files using --split (the default) for use with the solver.
    """
    az    = np.arange(NPHI,   dtype=np.int64)
    el    = np.arange(NTHETA, dtype=np.int64)
    freqs = sorted(data_by_freq)

    # Determine whether out_stem should be treated as a directory.
    is_dir = os.path.isdir(out_stem) or out_stem.endswith(os.sep)

    if is_dir:
        # Directory mode: always use prefix + frequency as the filename.
        path = os.path.join(out_stem, f'{prefix}_allfreqs_kHz.npz')
    else:
        # File-stem mode: original behaviour, prefix not applied.
        path  = out_stem if out_stem.lower().endswith('.npz') else f'{out_stem}_allfreqs.npz'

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


def _round_mhz(v):
    """Round a MHz float to 6 decimal places (used as a dictionary key)."""
    return round(float(v), 6)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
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
    p.set_defaults(mode='split')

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
        '--prefix', default='reading_xnec2c_outfile',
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
    # Pass 2: reorient and write output.
    # ------------------------------------------------------------------
    if args.mode == 'combined':
        write_combined(all_data, args.out, args.boresight_phi, args.mirror, prefix=args.prefix)
    else:
        # Default: --split
        write_split(all_data, args.out, args.boresight_phi, args.mirror,
                    prefix=args.prefix)


if __name__ == "__main__":
    main()