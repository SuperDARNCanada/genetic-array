"""Sweep GA criteria to find wide-beam transmit phases for a 16-antenna SuperDARN main array.

Usage:
    python3 batch_genetic_solver.py PATTERN.npz OUTDIR [FREQS] [options]
    FREQS in kHz: 10500 | 10500,12000 | 8000:10000:100
    Without FREQS, frequencies come from the PATTERN filename (..._10500kHz.npz,
    ..._08000-10000kHz_step100kHz.npz, ..._10500-14500kHz_3freqs.npz) and must match the
    frequencies stored in the file ('freqs' array and data_<kHz>kHz keys), else the run stops.

Input  (from reading_xnec2c.py; cut used: colatitude row 70 = 20 deg elevation)
    one frequency  : split npz, key 'data' (181, 360)
    several        : combined npz, keys 'data_<kHz>kHz' (e.g. data_10500kHz)
Output (OUTDIR)
    results_<kHz>kHz[_vN].hdf5 (or results_<first>_<last>kHz...), layout /<kHz>/<rip_sl_tw>/:
        complex_phases, phases_deg, antenna_mags (n_trials, 16); penalties (n_trials,);
        array_factor (n_trials, n_az) dB; grid (n_az,) deg; trial_seeds (n_trials,); attrs ripple,
        sidelobe, transition_width, fov_width, best_trial; frequency group attr seed (--seed).
        Root attrs hold the run's settings (FOV bounds, antennas down, sweep lists, seed, ...;
        see save_results_to_hdf5), so stats_genetic_array.py can grade and re-run without guessing.
        Saved after each frequency.
    Genetic_Solutions_*.png per combination and a per-frequency summary.

Grids: the GA penalty is sampled evenly in u = sin(az) (Boeringer et al. 2005, eq. 6), spacing
--resolution at boresight; saved and plotted patterns use an even --resolution degree grid.
Penalties are therefore not comparable with runs made before the GA grid moved to u; 0 still
means the mask is met on the GA grid.
"""
import os
import re

import numpy as np
import argparse
import h5py

from genetic_solver import GeneticSolver
from plotting import plot_trials, plot_allfreqs_polar
import array_factor

# Colors for pretty printing output
RED = "\033[91m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
BLUE = "\033[94m"
RESET = "\033[0m"

PATTERN_COLATITUDE = 70     # deg; antenna-pattern row used (20 deg elevation)


def freq_to_khz(freq_hz: float) -> int:
    """Hz -> integer kHz. Rounds (not truncates) so float noise can't turn 10500 into 10499."""
    return int(round(freq_hz / 1000))


_RANGE_STEP_RE = re.compile(r'(\d{4,})-(\d{4,})kHz_step(\d+)kHz\.npz$', re.IGNORECASE)
_RANGE_COUNT_RE = re.compile(r'(\d{4,})-(\d{4,})kHz_(\d+)freqs\.npz$', re.IGNORECASE)
_SINGLE_RE = re.compile(r'(\d{4,})kHz\.npz$', re.IGNORECASE)


def npz_freqs_khz(npz) -> list:
    """Frequencies (int kHz, sorted) stored in an npz from reading_xnec2c.py.

    Uses the 'freqs' array (MHz). For combined files it must agree with the data_<kHz>kHz keys.
    Returns [] if the file stores no frequency (split files written before 'freqs' was added).
    """
    key_khz = sorted(int(k[5:-3]) for k in npz.files if re.fullmatch(r'data_\d+kHz', k))
    if 'freqs' not in npz.files:
        if key_khz:
            raise ValueError(f"combined npz has data_<kHz>kHz keys but no 'freqs' array")
        return []
    stored = sorted(int(round(f * 1000)) for f in np.atleast_1d(npz['freqs']))
    if key_khz and key_khz != stored:
        raise ValueError(f"npz 'freqs' {stored} kHz disagree with data keys {key_khz} kHz")
    if not key_khz and 'data' not in npz.files:
        raise ValueError("npz has neither 'data' nor data_<kHz>kHz keys")
    return stored


def freqs_from_npz_name(path: str) -> list:
    """Frequencies (kHz) from an npz filename, verified against the file contents.

    Filename forms written by reading_xnec2c.py:
        ..._08000-10000kHz_step100kHz.npz  range (inclusive)
        ..._10500-14500kHz_3freqs.npz      uneven list: endpoints and count only
        ..._10500kHz.npz                   single frequency
    Exits with an error if the name has no frequency or does not match the stored frequencies.
    """
    name = os.path.basename(path)
    with np.load(path) as npz:
        try:
            stored = npz_freqs_khz(npz)
        except ValueError as e:
            raise SystemExit(f"{RED}{path}: {e}{RESET}")

    if m := _RANGE_STEP_RE.search(name):
        start, stop, step = map(int, m.groups())
        if step <= 0 or stop < start:
            raise SystemExit(f"{RED}{name}: bad range in filename{RESET}")
        from_name = list(range(start, stop + 1, step))
        if from_name[-1] != stop:
            raise SystemExit(f"{RED}{name}: step {step} kHz does not land on stop {stop} kHz{RESET}")
    elif m := _RANGE_COUNT_RE.search(name):
        start, stop, count = map(int, m.groups())
        # Name only gives endpoints and count; the list itself comes from the file.
        if stored and (stored[0], stored[-1], len(stored)) != (start, stop, count):
            raise SystemExit(f"{RED}{name}: filename says {start}-{stop} kHz x{count}, file holds "
                             f"{stored[0]}-{stored[-1]} kHz x{len(stored)}{RESET}")
        from_name = stored
    elif m := _SINGLE_RE.search(name):
        from_name = [int(m.group(1))]
    else:
        raise SystemExit(f"{RED}No FREQS given and no frequency in filename '{name}'. "
                         f"Pass FREQS (kHz) explicitly.{RESET}")

    if not stored:
        raise SystemExit(f"{RED}{name}: file stores no frequency, so the filename ({from_name} kHz) "
                         f"cannot be verified. Regenerate it with reading_xnec2c.py or pass "
                         f"FREQS (kHz) explicitly.{RESET}")
    if from_name != stored:
        raise SystemExit(f"{RED}{name}: filename frequencies {from_name} kHz do not match the file "
                         f"contents {stored} kHz{RESET}")
    print(f"{GREEN}Freqs from filename (verified against npz contents) [kHz]:{RESET} {from_name}")
    return [float(k) for k in from_name]


def combo_group_name(ripple: float, sidelobe: float, width: float) -> str:
    """HDF5 sub-group name for one parameter combination, e.g. 'rip5.00_sl-20.0_tw5.0'."""
    return f"rip{ripple:.2f}_sl{sidelobe:.1f}_tw{width:.1f}"


def _write_dataset(group, name, data, description, units):
    """Create dataset `name` in `group` with 'description' and 'units' attributes."""
    ds = group.create_dataset(name, data=data)
    ds.attrs["description"] = description
    ds.attrs["units"] = units


def save_results_to_hdf5(outfile: str, records: list, fov_width: float, seed: int,
                         run_info: dict = None) -> None:
    """Append solver results to an HDF5 file (layout: /<freq kHz>/<combo>/<datasets>).

    Parameters
    ----------
    outfile : str
        HDF5 path, opened in append mode.
    records : list of dict
        One dict per parameter combination with keys: freq (Hz), ripple (dB), sidelobe (dB),
        width (deg), weights (n_trials, n_antennas) complex, penalties (n_trials,),
        gains (n_trials, n_az) dB, grid (n_az,) deg, trial_seeds (n_trials,) GeneticSolver seeds.
    fov_width : float
        FOV width in degrees, stored as an attribute on each combination group.
    seed : int
        Base seed of the run (--seed), stored as an attribute on each frequency group.
    run_info : dict, optional
        Run-level settings, written as root attributes (see run_settings). Rewritten on every call
        with the same values, so a file cut short by a crash still has them.
    """
    with h5py.File(outfile, "a") as f:
        if run_info:
            f.attrs.update(run_info)
        for rec in records:
            freq_grp = f.require_group(f"{freq_to_khz(rec['freq']):05d}")
            freq_grp.attrs["freq_hz"] = rec["freq"]
            freq_grp.attrs["seed"] = seed

            g = freq_grp.create_group(combo_group_name(rec["ripple"], rec["sidelobe"], rec["width"]))
            g.attrs["ripple"] = rec["ripple"]
            g.attrs["sidelobe"] = rec["sidelobe"]
            g.attrs["transition_width"] = rec["width"]
            g.attrs["fov_width"] = fov_width

            weights = np.asarray(rec["weights"], dtype=np.complex128)
            penalties = np.asarray(rec["penalties"], dtype=np.float64)
            g.attrs["best_trial"] = int(np.argmin(penalties))

            _write_dataset(g, "complex_phases", weights,
                           "Complex weights per trial (rows) and antenna index (columns).",
                           "Complex (magnitude and phase)")
            _write_dataset(g, "phases_deg", np.rad2deg(np.unwrap(np.angle(weights), axis=-1)),
                           "Unwrapped phase per trial and antenna.", "Degrees")
            _write_dataset(g, "antenna_mags", np.abs(weights),
                           "Relative magnitude per trial and antenna (0 = not transmitting).", "Linear")
            _write_dataset(g, "penalties", penalties,
                           "GA penalty per trial (0 = all criteria met; lower is better).", "Dimensionless")
            _write_dataset(g, "array_factor", np.asarray(rec["gains"], dtype=np.float64),
                           "Far-field gain per trial: array factor x element factor.", "dB")
            _write_dataset(g, "grid", np.asarray(rec["grid"], dtype=np.float64),
                           "Azimuth grid for array_factor, CW from boresight.", "Degrees")
            _write_dataset(g, "trial_seeds", np.asarray(rec["trial_seeds"], dtype=np.uint64),
                           "GeneticSolver seed per trial; pass as seed= to reproduce that trial.",
                           "Dimensionless")


def run_settings(args, freqs, ripples, sidelobe_levels, transition_widths, left_bound, right_bound,
                 bad_antennas, num_antennas, elevation, symmetric, population_size, num_trials) -> dict:
    """Root attributes describing a run: everything needed to grade it or rerun it exactly.

    Trial seeds come from SeedSequence([seed, frequency index, combination index, trial]), so an exact
    rerun needs the same seed, frequency list (freqs_khz) and sweep lists (ripples, sidelobes,
    transition_widths), in the same order, plus the same pattern file and solver settings.

    Returns
    -------
    dict
        antenna_pattern (str, as given), freqs_khz (int array, run order), ripples / sidelobes (dB) and
        transition_widths (deg) (float arrays, sweep order), left_bound / right_bound (deg),
        antennas_down (int array, may be empty), num_antennas, resolution (deg), spacing (m),
        elevation (deg, array-factor elevation), pattern_colatitude (deg, pattern cut used),
        symmetric (bool, 0..90 grid and doubled penalties), pop_size, num_trials, seed.
    """
    return {
        "antenna_pattern": str(args.antenna_pattern),
        "freqs_khz": np.array([freq_to_khz(f) for f in freqs], dtype=np.int64),
        "ripples": np.array(ripples, dtype=np.float64),
        "sidelobes": np.array(sidelobe_levels, dtype=np.float64),
        "transition_widths": np.array(transition_widths, dtype=np.float64),
        "left_bound": float(left_bound),
        "right_bound": float(right_bound),
        "antennas_down": np.array(bad_antennas, dtype=np.int64),
        "num_antennas": int(num_antennas),
        "resolution": float(args.resolution),
        "spacing": float(args.spacing),
        "elevation": float(elevation),
        "pattern_colatitude": PATTERN_COLATITUDE,
        "symmetric": bool(symmetric),
        "pop_size": int(population_size),
        "num_trials": int(num_trials),
        "seed": int(args.seed),
    }


def inspect_h5(filepath):
    """Print every group, dataset, attribute and dataset value in an HDF5 file."""
    def print_node(name, obj):
        # Calculate indentation based on folder depth
        indent = "    " * name.count("/")

        if isinstance(obj, h5py.Group):
            print(f"{indent}{RED}Group:{RESET} /{name}")
            # Print group description if present
            if "description" in obj.attrs:
                print(f"{indent}   {BLUE}Description:{RESET} {obj.attrs['description']}")

        elif isinstance(obj, h5py.Dataset):
            # Format units inline if available (e.g., "[dB]")
            units = obj.attrs.get("units", "")
            unit_str = f" [{units}]" if units else ""

            print(
                f"{indent}{RED}Dataset:{RESET} {GREEN}/{name}{RESET}{unit_str} | Shape: {obj.shape} | Dtype: {obj.dtype}"
            )

            # Print description prominently right below the dataset header
            if "description" in obj.attrs:
                print(f"{indent}   {BLUE}Description:{RESET} {obj.attrs['description']}")

        # Print any remaining attributes (skipping description & units so they don't print twice)
        for key, val in obj.attrs.items():
            if key not in ("description", "units"):
                print(f"{indent}   @ {GREEN}{key}{RESET}: {val}")

        # Print the actual array values if it's a dataset
        if isinstance(obj, h5py.Dataset):
            data = obj[()]  # [()] safely reads both scalar and array datasets
            print(f"{indent}   {BLUE}Data:{RESET}\n{data}\n")

    with h5py.File(filepath, "r") as f:
        print(f"\n{RED}======== Output File Contents of {filepath} ========{RESET}\n")

        # 1. Print root-level attributes first (visititems skips root)
        for key, val in f.attrs.items():
            print(f"@ {GREEN}{key}{RESET}: {val}")
        print()

        # 2. Walk through every group and dataset in the file
        f.visititems(print_node)


def parser():
    """Parse CLI arguments. freqs (kHz) accepts single, comma-list and start:stop:step forms."""
    # Helper function to parse comma-separated lists of floats from arguments
    def comma_list(arg):
        try:
            return [float(x) for x in arg.split(',')]
        except ValueError:
            raise argparse.ArgumentTypeError(f"{RED}'{arg}' must be comma-separated numbers{RESET}")

    class ParseFreqsAction(argparse.Action):
        def __call__(self, parser, namespace, values, option_string=None):
            freqs = []
            for item in values:
                # Support comma-separated inputs like "100,200,300" as well
                for token in item.split(","):
                    token = token.strip()
                    if not token:
                        continue
                    if ":" in token:
                        parts = token.split(":")
                        if len(parts) != 3:
                            raise argparse.ArgumentTypeError(
                                f"Range '{token}' must be in 'start:stop:step' format"
                            )
                        try:
                            start, stop, step = map(float, parts)
                        except ValueError:
                            raise argparse.ArgumentTypeError(
                                f"Range '{token}' must contain numeric values"
                            )
                        if step == 0:
                            raise argparse.ArgumentTypeError("Step cannot be zero")
                        eps = step * 1e-9
                        freqs.extend(np.arange(start, stop + eps, step).tolist())
                    else:
                        try:
                            freqs.append(float(token))
                        except ValueError:
                            raise argparse.ArgumentTypeError(
                                f"Invalid frequency value: '{token}'"
                            )
            setattr(namespace, self.dest, freqs)


    # Set up argument parser
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # Add optional arguments for configuration
    # Note that SuperDARN Canada has radar FOV of 3.24 beam width times 16 beams = 51.84 deg
    # that FOV means --left/right-bound defaults to -+25.92
    # Beam info is found in SuperDARN/hdw/hdw.dat.<SITE_ID> files on github
    parser.add_argument('--resolution', type=float, help='angular resolution in degrees', default=0.5)
    parser.add_argument('--spacing', type=float, help='antenna spacing in meters', default=15.24)
    parser.add_argument('--left-bound', type=float, help='left bound of FOV in degrees CW from boresight', default=-25.92)
    parser.add_argument('--right-bound', type=float, help='right bound of FOV in degrees CW from boresight', default=25.92)
    parser.add_argument('--antennas-down', type=str, help='antennas not transmitting, format as 0,1,2,14', default='')
    parser.add_argument('--ripple', type=comma_list, help='ripple values in dB, format as 2,3,4', default='2,3,4')
    parser.add_argument('--side-lobes', type=comma_list, help='side lobe values dB, format as =-20,-17,-14', default='-20,-17,-14')
    parser.add_argument('--transition-width', type=comma_list, help='transition width values in Degrees, format as 3,4,5', default='5.0')
    parser.add_argument('--pop-size', type=int, help='population size for genetic algorithm', default=100)
    parser.add_argument('--num-trials', type=int, help='number of trials for genetic algorithm', default=10)
    parser.add_argument('--seed', type=int, help='base seed for reproducible runs (default: random, printed)', default=None)

    # Add optional arguments for plotting
    parser.add_argument('-psr', '--plot-show-regions', action="store_true",
                        help='shade the ripple, side lobe and transition width regions in gain plots')
    parser.add_argument('-psw', '--plot-show-phase-wrapping', action="store_true", help='show phase wrapping in phase plots')
    parser.add_argument('-psp', '--plot-show-polar', action="store_true", help='show a polar plot of gain and angle')
    parser.add_argument('-pk', '--plot-kinsey', action="store_true", help='overlay Kinsey (1997) analytic beam-spoiling weights for comparison')

    # Add optional argument for printing output file to terminal (hdf5/h5py file)
    parser.add_argument('-i', '--inspect-h5', action="store_true", help='print the entire contents of the output hdf5 file to terminal')

    # Add optional argument for overwriting existing output files
    parser.add_argument('-o', '--overwrite', action="store_true", help='overwrite existing output files instead of creating a new version')

    # Add mandatory arguments
    parser.add_argument('antenna_pattern', type=str, help='.npz file with antenna pattern data')
    parser.add_argument('outdir', type=str, help='directory to put results and plots in')
    parser.add_argument('freqs', nargs='*', action=ParseFreqsAction, help='frequencies in kHz to optimize for single (freq), multiple (freq1,freq2,...), or range (start:stop:step). '
                        'If omitted, taken from the npz filename (e.g. ..._08000-10000kHz_step100kHz.npz) and verified against the file contents')

    args = parser.parse_args()

    return args


def main():
    """For each frequency: run num_trials GA solves per (ripple, sidelobe, width), plot, and save to HDF5."""
    args = parser()

    assert 0.1 < args.resolution < 2.0, "--resolution invalid"
    assert 2.0 < args.spacing < 20.0, "--spacing invalid"

    # Check if any antennas are down, if so add to reference list
    num_antennas = 16   # main array
    bad_antennas = []
    if args.antennas_down != '':
        for entry in args.antennas_down.split(','):
            val = int(entry)
            assert (0 <= val < num_antennas), f"--antennas-down invalid input {args.antennas_down}"
            bad_antennas.append(val)

    # Create FOV bounds
    angular_res = args.resolution  # degrees
    left_bound = args.left_bound  # FOV boundary, in degrees right of boresight
    assert -90 < left_bound < 0, "--left-bound invalid"
    right_bound = args.right_bound  # FOV boundary, in degrees right of boresight
    assert 0 < right_bound < 90, "--right-bound invalid"
    elevation = 0       # degrees up from horizon
    antenna_spacing = args.spacing     # meters
    labels = []

    # Check if FOV is symetric (reduces calculation time if so)
    if np.isclose(-left_bound, right_bound) and len(bad_antennas) == 0:
        symmetric = True
    else:
        symmetric = False

    # Position of each antenna along y-axis
    antenna_positions = array_factor.default_antenna_positions(num_antennas, antenna_spacing)

    # Arrays of spherical coordinate points; azimuths is the output (saved/plotted) grid
    els = np.array([elevation])
    du = np.deg2rad(angular_res)
    if symmetric:
        azimuths = np.arange(0, 90, angular_res)
        u = np.linspace(0, 1, int(round(1 / du)) + 1)
        vlines = (right_bound,)
    else:
        azimuths = np.arange(-90, 90, angular_res)
        u = np.linspace(-1, 1, int(round(2 / du)) + 1)
        vlines = (left_bound, right_bound)
    ga_azimuths = np.rad2deg(np.arcsin(u))   # GA penalty grid, even in u = sin(az) as in Boeringer eq. 6
    passband = (left_bound, right_bound)

    def add_configuration(w, label):
        """Append weights w and its label to the current combination's lists."""
        weights.append(w)
        labels.append(label)

    # Common mode frequencies and other args converted from argparse to variables used in main()
    if not args.freqs:
        args.freqs = freqs_from_npz_name(args.antenna_pattern)
    freqs = [x * 1000 for x in args.freqs]  # Hz

    if args.ripple is None:
        ripples = [2.0, 3.0, 4.0, 5.0]  # dB
    else:
        ripples = args.ripple
    if args.side_lobes is None:
        sidelobe_levels = [-20, -17, -14]  # dB
    else:
        sidelobe_levels = args.side_lobes
    if args.transition_width is None:
        transition_widths = [5.0]  # degrees
    else:
        transition_widths = args.transition_width
    if args.pop_size is None:
        population_size = 100
    else:
        population_size = args.pop_size
    if args.num_trials is None:
        num_trials = 10
    else:
        num_trials = args.num_trials

    # Make sure output directory exists else create it (works with or without a trailing slash)
    out_dir = args.outdir
    os.makedirs(out_dir, exist_ok=True)

    # Pick the HDF5 output file up front so results can be saved after each frequency
    if len(freqs) == 1:
        base = os.path.join(out_dir, f'results_{freq_to_khz(freqs[0]):05d}kHz')
    else:
        base = os.path.join(out_dir, f'results_{freq_to_khz(freqs[0]):05d}_{freq_to_khz(freqs[-1]):05d}kHz')
    outfile = f'{base}.hdf5'
    if args.overwrite:
        if os.path.exists(outfile):
            os.remove(outfile)
    else:
        for version in range(1, 10000):  # if you have more than 10,000 versions of the same frequency, you have bigger problems
            if not os.path.exists(outfile):
                break
            outfile = f'{base}_v{version}.hdf5'

    print("{}Ripples [dB]: {}{}".format(GREEN,RESET,ripples))
    print("{}Sidelobe Levels [dB]: {}{}".format(GREEN,RESET,sidelobe_levels))
    print("{}Transition Widths [deg]: {}{}".format(GREEN,RESET,transition_widths))
    print("{}Freqs [Hz]: {}{}".format(GREEN,RESET,freqs))
    print("{}Population Size: {}{}".format(GREEN,RESET,population_size))
    print("{}Number of Trials: {}{}".format(GREEN,RESET,num_trials))
    if args.seed is None:
        args.seed = np.random.SeedSequence().entropy % 2 ** 63   # fits an HDF5 int64 attribute
    print("{}Seed: {}{}".format(GREEN,RESET,args.seed))
    run_info = run_settings(args, freqs, ripples, sidelobe_levels, transition_widths, left_bound, right_bound,
                            bad_antennas, num_antennas, elevation, symmetric, population_size, num_trials)

    # Best-trial gain of each (ripple, sidelobe, width) combination at every frequency, for the all-frequency plots
    allfreq_best = {}   # (ripple, sidelobe, width) -> ([freq, ...], [gain, ...])

    for fi, freq in enumerate(freqs):
        print("{}{}======== Current Frequency:{} {:.3f} MHz {}========{}".format("\n",RED, RESET,freq * 1e-6,RED,RESET))
        el_factor = np.load(args.antenna_pattern)
        # Combined files hold data_<kHz>kHz keys (also when only one frequency is requested); split files hold 'data'
        key = f"data_{freq_to_khz(freq):05d}kHz"
        if key not in el_factor.files:
            key = "data"
        cut = el_factor[key][PATTERN_COLATITUDE]
        # Both grids share the full cut's max as reference; the GA and stats re-normalize each pattern anyway
        interp_data = np.power(10, (np.interp(azimuths, el_factor['az'] - 90, cut) - cut.max()) / 20)
        ga_interp_data = np.power(10, (np.interp(ga_azimuths, el_factor['az'] - 90, cut) - cut.max()) / 20)

        # kinsey method overlay, only calculate once per frequency
        kinsey_w = kinsey_gain = None
        if args.plot_kinsey:
            taper = np.ones(num_antennas)
            taper[bad_antennas] = 0.0          # dead antennas carry no power
            # conj(): kinsey_weights uses the opposite phase sign to array_factor(), so the raw
            # weights put the beam on the mirror-image FOV. conj() also matches the GA's
            # "phase increases with antenna index" orientation.
            kinsey_w = np.conj(array_factor.kinsey_weights(taper, freq, passband, antenna_spacing))
            # Use the first working antenna as the 0-phase reference, as the GA does
            kinsey_w *= np.exp(-1j * np.angle(kinsey_w[np.flatnonzero(taper)[0]]))
            kinsey_gain = array_factor.array_factor(kinsey_w[np.newaxis, :], antenna_positions, freq,
                                                    els, azimuths, el_factor=interp_data)[0, 0, :]

        best_weights = []
        best_penalties = []
        records = []    # one entry per (ripple, sidelobe, width) combination, saved to HDF5
        perfect = False
        for ri, ripple in enumerate(ripples):
            print("{}Current Ripple:{} {:.3f} dB out of {}".format(BLUE, RESET, ripple, ripples))
            if perfect:
                print("Reached perfection! Penalty = 0, but by god we persevere in persute of improvement")
                #break
            for si, sidelobe in enumerate(sidelobe_levels):
                print("{}Current Side Lobe:{} {:.3f} dB out of {}".format(BLUE, RESET, sidelobe, sidelobe_levels))
                for wi, width in enumerate(transition_widths):
                    print("{}Current Transition Width:{} {:.3f} deg out of {}".format(BLUE, RESET, width, transition_widths))
                    weights = []
                    penalties = []
                    trial_seeds = []
                    # Per-trial seed from (seed, freq, combo, trial): results don't depend on which combos ran
                    ci = (ri * len(sidelobe_levels) + si) * len(transition_widths) + wi
                    for trial in range(num_trials):
                        trial_ss = np.random.SeedSequence([args.seed, fi, ci, trial])
                        trial_seeds.append(int(trial_ss.generate_state(1, np.uint64)[0]))
                        gs = GeneticSolver(
                            num_antennas,
                            antenna_spacing,
                            freq,
                            ripple,
                            sidelobe,
                            passband,
                            width,
                            ga_azimuths,
                            population_size,
                            element_factor=ga_interp_data,
                            bad_antennas=bad_antennas,
                            seed=trial_seeds[-1]
                        )
                        add_configuration(gs.weights, 'Trial {}'.format(trial))
                        penalties.append(gs.best_penalty)
                        if gs.best_penalty == 0.0:
                            break

                    weights = np.array(weights)

                    # Make phases start increasing with antenna index so mirrored solutions look alike.
                    # Conjugating mirrors the pattern (u -> -u), so only do it when the mask is symmetric.
                    if symmetric:
                        for i in range(weights.shape[0]):
                            mags = np.abs(weights[i])
                            non_zero_weights = weights[i, mags > 0.0]
                            if np.angle(non_zero_weights[1]) < 0.0:
                                weights[i] = weights[i].conj()
                    penalties = np.array(penalties)

                    best_penalty_idx = np.argmin(penalties)
                    best_penalties.append(penalties[best_penalty_idx])
                    best_weights.append(weights[best_penalty_idx, :])

                    perfect = (penalties[best_penalty_idx] == 0.0)

                    # Compute the array factor for each set of weights.
                    af = array_factor.array_factor(weights, antenna_positions, freq, els, azimuths, el_factor=interp_data)

                    gains = [af[i, 0, :] for i in range(af.shape[0])]

                    combo_freqs, combo_gains = allfreq_best.setdefault((ripple, sidelobe, width), ([], []))
                    combo_freqs.append(freq)
                    combo_gains.append(gains[best_penalty_idx])

                    records.append({
                        "freq": freq,
                        "ripple": ripple,
                        "sidelobe": sidelobe,
                        "width": width,
                        "weights": weights,
                        "penalties": penalties,
                        "gains": np.array(gains),
                        "grid": azimuths,
                        "trial_seeds": trial_seeds,
                    })

                    # Plot the results for this configuration
                    title = '{:.3f} MHz, {:.1f}dB Ripple, {:.1f}dB Peak Sidelobe, {:.1f} degree Transition Width, {} Antennas' \
                            ''.format(freq * 1e-6, ripple, sidelobe, width, num_antennas)
                    filename = os.path.join(out_dir, f'Genetic_Solutions_{freq_to_khz(freq):05d}kHz_{ripple:.1f}ripple_{sidelobe:.1f}sidelobe_{width:.1f}width_{num_antennas}antennas.png')

                    plot_trials(weights, gains, azimuths, title, filename,
                                ripple, sidelobe, width,
                                show_ripple=args.plot_show_regions,
                                show_side_lobes=args.plot_show_regions,
                                show_transition_width=args.plot_show_regions,
                                show_phase_wrapping=args.plot_show_phase_wrapping,
                                show_polar=args.plot_show_polar,
                                vlines=vlines,
                                reference_weights=kinsey_w,
                                reference_gain=kinsey_gain,
                                )

        best_weights = np.array(best_weights)
        best_penalties = np.array(best_penalties)

        for s, w in zip(best_penalties, best_weights):
            variable_phases = np.rad2deg(np.unwrap(np.angle(w)))
            print(f"\n{RED}======== Completed Calculations Successfully ========{RESET}\n"
                  f"{GREEN}Best Penalty:{RESET} {s:.3f}\n"
                  f"{GREEN}Corresponding Phases (deg):{RESET} {variable_phases}")

        # Compute the array factor for each set of weights.
        af = array_factor.array_factor(best_weights, antenna_positions, freq, els, azimuths, el_factor=interp_data)

        gains = [af[i, 0, :] for i in range(af.shape[0])]

        # ------------------------------------------------------------
        # Plot the results for this configuration and individual freq
        # ------------------------------------------------------------
        title = '{:.3f} MHz'.format(freq * 1e-6)
        filename = os.path.join(out_dir, f'Genetic_Solutions_{freq_to_khz(freq):05d}kHz_{num_antennas}antennas.png')
        plot_trials(best_weights, gains, azimuths, title, filename,
                                        ripple, sidelobe, width,
                                        show_ripple=args.plot_show_regions,
                                        show_side_lobes=args.plot_show_regions,
                                        show_transition_width=args.plot_show_regions,
                                        show_phase_wrapping=args.plot_show_phase_wrapping,
                                        show_polar=args.plot_show_polar,
                                        vlines=vlines,
                                        reference_weights=kinsey_w,
                                        reference_gain=kinsey_gain,
                                        legend_labels=[f"{r['ripple']:.1f}, {r['sidelobe']:.1f}, {r['width']:.1f}"
                                                       for r in records])

        # ------------------------------------------------------------
        # Save this frequency's results (per-frequency saves keep finished work if a long run dies)
        # ------------------------------------------------------------
        save_results_to_hdf5(outfile, records, right_bound - left_bound, args.seed, run_info)
        print(f"{GREEN}Saved {len(records)} combination(s) for {freq_to_khz(freq):05d} kHz to:{RESET} {outfile}")

    # ------------------------------------------------------------
    # All frequencies on one polar plot, one figure per combination's best iteration
    # ------------------------------------------------------------
    if len(freqs) > 1:
        for (ripple, sidelobe, width), (combo_freqs, combo_gains) in allfreq_best.items():
            title = '{:.3f}-{:.3f} MHz, {:.1f}dB Ripple, {:.1f}dB Peak Sidelobe, {:.1f} degree Transition Width, ' \
                    '{} Antennas'.format(min(combo_freqs) * 1e-6, max(combo_freqs) * 1e-6, ripple, sidelobe, width,
                                         num_antennas)
            filename = os.path.join(out_dir, f'Genetic_Solutions_allfreqs_{ripple:.1f}ripple_{sidelobe:.1f}sidelobe_'
                                             f'{width:.1f}width_{num_antennas}antennas_polar_plot.png')
            plot_allfreqs_polar(combo_freqs, combo_gains, azimuths, title, filename,
                                ripple, sidelobe, width,
                                show_regions=args.plot_show_regions,
                                vlines=vlines)
            print(f"{GREEN}Saved all-frequency polar plot:{RESET} {filename}")

    # If the user requested to inspect the HDF5 file, print its contents
    if args.inspect_h5:
        inspect_h5(outfile)

if __name__ == '__main__':
    main()
