#!/usr/bin/env python3
"""Receive-beam steering corrections for wide-beam transmit operation.

With a wide transmit beam, the peak of each combined beam drifts from its nominal receive
direction. This script sweeps the nominal direction, finds the median (50 % power) azimuth of
each combined beam's main lobe, then inverts that curve to give the steering angles that put
each beam where intended. Combined beams use the transmit pattern as an amplitude envelope:
    ACF : |main_rx * tx|^2     main = 16 antennas, receive window * linear phase
    XCF : (main_rx * tx) * conj(intf * tx)     intf = 4 antennas, linear phase
All patterns include the NEC element pattern at --colat.

Usage:
    python3 beam_corrections.py PATTERN.npz OUTDIR FREQ_KHZ [options]
    python3 beam_corrections.py PATTERN.npz OUTDIR --weights RESULTS.hdf5 [-cjson] [options]

Inputs
    PATTERN.npz  from reading_xnec2c.py: combined (data_<kHz>kHz keys) for several
                 frequencies, or split (data (181, 360) dB) for its one frequency; plus az, el
    FREQ_KHZ     kHz (10500 | 10500,12000 | start:stop:step); weights from cached_weights()
    --weights    batch_genetic_solver HDF5. FREQ_KHZ selects its frequency groups (default: all).
                 Per frequency the default combination is the strictest one that met its spec (penalty 0):
                 lowest ripple, then lowest sidelobe, then narrowest transition width; if none did, the
                 lowest-penalty one. --combo NAME uses NAME at every frequency. --weights-index picks the
                 row (default: lowest penalty within the combination)
Outputs (OUTDIR), per frequency:
    El_Directivities_<kHz>kHz_<direction>deg_<window>.png   Tx, windowed Rx and the three products at the
                 sweep direction nearest the centre of beam --plot-direction
    El_Directivities_<kHz>kHz_<direction>deg_<window>_TX_RX_only.png   same direction: genetic and Kinsey wide beams,
                 alone and each times the receive beam
    El_Directivities_<kHz>kHz_<window>_RX_allbeams.png   D_t x D_r for every beam, steered to its nominal centre
    Adjusted_Beam_Directions_<kHz>kHz_<window>.png              nominal vs median direction
    stdout   corrected XCF and ACF steering angles per beam
Outputs (OUTDIR) with -cjson (needs --weights), overwritten each run with this run's frequencies:
    widebeam_cached_tx_phases.json   {"16": {"<kHz>": [phase deg per antenna]}}, readable by cached_weights()
    widebeam_cached_adjusted_rx_beam_directions.json   {"16": {"<kHz>": {"acf": [...], "xcf": [...]}}}, per beam
                 acf and xcf are each one steering angle shared by main and interferometer arrays: acf centres the
                 main two-way beam |Rx*Tx|^2 (primary; power, velocity), xcf the main x intf beam (elevation)
Receive window (--window): chebyshev<SLL> (Dolph-Chebyshev, SLL dB, e.g. chebyshev30), hamming40, none
"""
# TODO: update above header with SDC default values

import argparse
import os
import re
import warnings

import h5py
import json
import matplotlib.pyplot as plt
import numpy as np
import scipy.signal

import array_factor as af

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
 
# Total number of antennas in the main array.  The window arrays below must be
# exactly this length.
NUM_ANTENNAS = 16
 
# --- Receive amplitude tapers (windows) applied to the main array ---
# These are applied element-wise to the complex weights before beamforming.
# The window reduces sidelobes at the cost of a wider main lobe.
#
# Hamming window tuned to give ~40 dB first-sidelobe suppression.
# Values are symmetric and peak at 1.0 on the two centre elements.
HAMMING_40 = np.array([0.08081232549588463, 0.12098514265395757, 0.23455777475180511, 0.4018918165398586,
                       0.594054435182454, 0.7778186328978896, 0.9214100134552521, 1.0,
                       1.0, 0.9214100134552521, 0.7778186328978896, 0.594054435182454,
                       0.4018918165398586, 0.23455777475180511, 0.12098514265395757, 0.08081232549588463])
 
# Dolph-Chebyshev windows (chebyshev<SLL>) are built on demand by receive_window().
 
# Colour cycle for the three plotted beam products:
#   index 0 → Main (auto-correlation, ACF)
#   index 1 → Interferometer (auto-correlation)
#   index 2 → Main-Intf (cross-correlation, XCF)
PLOT_COLORS = ['tab:blue', 'tab:orange', 'tab:green']


def window_name(name):
    """argparse type for --window: 'chebyshev<SLL>' (SLL dB > 0), 'hamming40' or 'none'; returns name unchanged."""
    if name in ('hamming40', 'none'):
        return name
    if name.startswith('chebyshev'):
        try:
            sll = float(name[len('chebyshev'):])
        except ValueError:
            sll = None
        if sll is not None and np.isfinite(sll) and sll > 0:
            return name
    raise argparse.ArgumentTypeError(
        f"invalid window '{name}': use chebyshev<SLL> with SLL > 0 dB (e.g. chebyshev30), hamming40 or none")


def receive_window(name):
    """Amplitude taper (NUM_ANTENNAS,) for a --window name accepted by window_name()."""
    if name == 'hamming40':
        return HAMMING_40
    if name == 'none':
        return np.ones(NUM_ANTENNAS)  # rectangular (uniform) aperture
    with warnings.catch_warnings():
        # chebwin warns for at < 45 dB about spectral-analysis noise bandwidth; irrelevant to array tapers.
        warnings.filterwarnings('ignore', message='This window is not suitable', category=UserWarning)
        return scipy.signal.windows.chebwin(NUM_ANTENNAS, at=float(name[len('chebyshev'):]))


# ---------------------------------------------------------------------------
# Weight loading
# ---------------------------------------------------------------------------
 
def cached_weights(num_antennas, freq_khz: int):
    """Hard-coded fallback weights (16 antennas) for freq_khz; also in data/cached_weights_complex.json.

    Stored lists may be complex (returned as is) or real phases in degrees (returned as
    exp(-1j*phase)); half-length lists are mirrored. Prefer --weights for new runs.

    Raises KeyError if freq_khz isn't cached, ValueError if num_antennas != 16.
    """
    cached_values_16_antennas = {
        12000: [
            1. - 0.j, -0.59954983 + 0.80033743j, -0.9575112 - 0.2883961j, 0.3799921 - 0.92498976j,
            0. - 0.j, -0.77975094 + 0.6260899j, -0.02049998 - 0.99978983j, -0.33486956 - 0.9422645j,
            -0.8806308 - 0.47380316j, 0.35340735 - 0.9354695j, 0.5615241 - 0.82746035j, -0.9999143 - 0.01309336j,
            -0.00693482 + 0.999976j, 0.86015075 + 0.5100398j, 0. - 0.j, -0.37670207 - 0.92633444j
        ],
        10500: [
            1. - 0.j, -0.48133704 + 0.8765356j, 0.6082936 - 0.7937121j, 0.11753573 - 0.99306864j,
            -0.9724519 - 0.23310351j, -0.35397393 + 0.9352553j, -0.5135601 + 0.8580536j, 0.88627064 - 0.46316776j,
            0.88627064 - 0.46316776j, -0.5135601 + 0.8580536j, -0.35397393 + 0.9352553j, -0.9724519 - 0.23310351j,
            0.11753573 - 0.99306864j, 0.6082936 - 0.7937121j, -0.48133704 + 0.8765356j, 1. - 0.j
        ],
    }
    if num_antennas != 16:
        raise ValueError('Number of antennas not supported')
    if freq_khz not in cached_values_16_antennas:
        raise KeyError(f'No cached weights for {freq_khz} kHz; pass --weights results.hdf5')
 
    angles = cached_values_16_antennas[freq_khz]
 
    # Handle half-symmetric storage: mirror the half-array to get all 16 weights.
    if len(angles) == num_antennas // 2:
        phases = np.concatenate((angles, np.flip(angles)))
    elif len(angles) == num_antennas:
        phases = np.array(angles)
    else:
        raise ValueError(f"Cached values has incongruous shape: expected {num_antennas} or "
                         f"{num_antennas // 2}, found {len(angles)}")
 
    # If stored as real numbers, treat them as phase angles in degrees and
    # convert to unit complex phasors: w = exp(-j * phi_deg * pi/180).
    if np.isrealobj(phases):
        return np.exp(-1j * np.deg2rad(phases))
 
    # Already complex — return directly.
    return phases


def weights_to_phase_deg(w, freq_khz):
    """Phases (deg, list of float) of w: +angle, unwrapped, antenna 0 at 0, negatives raised by 360s per antenna.

    Same sign as the HDF5 phases_deg dataset; for mirror-symmetric w this is conj(w), which gives the same beam.
    """
    off = np.flatnonzero(np.abs(w) < 1e-6).tolist()
    if off:
        warnings.warn(f'antennas {off} have zero magnitude at {freq_khz} kHz; their phase (0 deg) is written '
                      f'but they were off in the GA')
    phi = np.rad2deg(np.unwrap(np.angle(w)))  # +angle: same sign as the HDF5 phases_deg dataset
    phi -= phi[0]  # antenna 0 = 0 (a common offset doesn't change the beam)
    phi[np.abs(phi) < 1e-6] = 0.0  # snap float residue (e.g. -1e-13) to 0 before the negative check
    neg = phi < 0
    phi[neg] += 360 * np.ceil(-phi[neg] / 360)  # fix negatives one antenna at a time: same weight, edges untouched
    if abs(phi[-1]) > 1e-6:
        warnings.warn(f'antenna 15 phase is {phi[-1]:.4f} deg, not 0, at {freq_khz} kHz: weights are not symmetric')
    return [float(x) for x in np.round(phi, 4) + 0.0]  # + 0.0 turns -0.0 into 0.0


def combo_spec(grp, name):
    """(ripple, sidelobe, transition_width) of a combination group from its attributes or its name, else None."""
    try:
        return tuple(float(grp.attrs[k]) for k in ('ripple', 'sidelobe', 'transition_width'))
    except KeyError:
        num = r'(-?\d+(?:\.\d*)?)'
        m = re.fullmatch(f'rip{num}_sl{num}_tw{num}', name)  # older files: rip<r>_sl<s>_tw<w>
        return tuple(float(g) for g in m.groups()) if m else None


def default_combo(freq_grp, combos, freq_khz):
    """Strictest combination (ripple, sidelobe, transition width) that met its spec; else the lowest penalty."""
    best = {k: float(np.min(freq_grp[k]['penalties'][:])) for k in combos}
    met = []
    for k in combos:
        spec = combo_spec(freq_grp[k], k)
        if spec is None:
            warnings.warn(f'combination {k} at {freq_khz} kHz has no ripple/sidelobe/transition_width '
                          f'attributes or parseable name; skipped')
        elif best[k] <= 0:
            met.append((spec, k))
    if met:
        return min(met)[1]
    combo = min(combos, key=best.get)
    warnings.warn(f'no combination reached penalty 0 at {freq_khz} kHz; using lowest-penalty combination '
                  f'{combo} (penalty {best[combo]:.3f})')
    return combo


def load_weights(path, freq_khz, index=None, combo=None):
    """Load one set of complex transmit weights from a batch_genetic_solver HDF5 file.

    Supported layouts (all still exist on disk):
        current : /<kHz>/<combo>/complex_phases (n_trials, n_ant), penalties (n_trials,)
        older   : /<kHz>/<combo>/complex_phases (n_ant,),          penalties (1,)
        legacy  : /<kHz>/complex_phases (n_rows, n_ant),           penalties (n_rows,)

    Parameters
    ----------
    path : str
        HDF5 results file.
    freq_khz : int, float or str
        Frequency to read, e.g. 10500, 10500.0 or '10500'. Matched to the group by integer
        value, so zero-padded group names ('08000') and unpadded ones ('8000') both work.
        A one-element list is accepted; a longer list raises TypeError.
    index : int, optional
        Row (trial) within the chosen combination. Default: lowest penalty.
    combo : str, optional
        Combination sub-group, e.g. 'rip5.00_sl-20.0_tw5.0'. Default: default_combo(), the
        strictest combination that met its spec. Not valid for the legacy layout.

    Returns
    -------
    np.ndarray, shape (n_ant,), complex
    """
    # Accept a scalar, or a one-element list (args.freq_khz is a list after parse_args()).
    if isinstance(freq_khz, (list, tuple, np.ndarray)):
        if len(freq_khz) != 1:
            raise TypeError(f"load_weights takes one frequency, got {list(freq_khz)} kHz; "
                            f"call it once per frequency")
        freq_khz = freq_khz[0]
    target = int(round(float(freq_khz)))

    with h5py.File(path, 'r') as f:
        # Frequency groups are named by kHz, zero-padded to 5 digits by batch_genetic_solver.py.
        groups = {int(k): k for k in f.keys() if k.isdigit()}
        if target not in groups:
            raise KeyError(f"No group for {target} kHz in {path}; available kHz: {sorted(groups)}")
        group = groups[target]
        freq_grp = f[group]

        if 'complex_phases' in freq_grp:  # legacy flat layout
            if combo is not None:
                raise ValueError(f"{path} uses the legacy flat layout; --combo is not applicable")
            source, label = freq_grp, group
        else:
            combos = sorted(k for k in freq_grp if isinstance(freq_grp[k], h5py.Group))
            if not combos:
                raise KeyError(f"No combination groups under '{group}' in {path}")
            if combo is None:
                combo = default_combo(freq_grp, combos, target)
            elif combo not in freq_grp:
                raise KeyError(f"Combination '{combo}' not in '{group}'; available: {combos}")
            source, label = freq_grp[combo], f'{group}/{combo}'

        weights = np.atleast_2d(source['complex_phases'][:])
        penalties = np.atleast_1d(source['penalties'][:])

    if index is None:
        index = int(np.argmin(penalties))  # pick the trial with the lowest penalty
    elif not 0 <= index < len(weights):
        raise IndexError(f"--weights-index {index} out of range for '{label}' ({len(weights)} rows)")

    print(f'Using weights row {index} of {len(weights)} (penalty {penalties[index]:.3f}) '
          f'from {path}:/{label}')
    return weights[index]  # shape: (num_antennas,)


# ---------------------------------------------------------------------------
# Directivity calculation
# ---------------------------------------------------------------------------
 
def calculate_directivities(weights, freq, antenna_spacing, angular_res, normalize=False):
    """Horizon-cut array factor (dB) for each weight set; positions 0, d, 2d, ... (no element pattern).

    Parameters
    ----------
    weights : sequence of np.ndarray, (n_antennas,) complex
        All sets must have the same length.
    freq : float
        Hz.
    antenna_spacing : float
        Metres.
    angular_res : float
        Azimuth step, degrees.
    normalize : bool
        Subtract max(|dB|) from each pattern (shifts the level only; callers renormalize later).

    Returns
    -------
    directivities : list of np.ndarray, (n_az,) dB
    azimuths : np.ndarray, (n_az,) degrees, -90 to 90 (exclusive)
    els : np.ndarray, [0]
    """
    # Uniform linear array: positions at 0, d, 2d, …, (N-1)*d metres.
    antenna_positions = np.arange(len(weights[0])) * antenna_spacing
 
    # Evaluate only the horizon cut (el = 0°) over the full ±90° azimuth range.
    els = np.array([0])  # degrees up from horizon
    azimuths = np.arange(-90, 90, angular_res)
 
    # af.array_factor returns shape (num_weight_sets, num_els, num_az) in dB.
    results = af.array_factor(weights, antenna_positions, freq, els, azimuths)
 
    if normalize:
        # Subtract each pattern's own peak so comparisons are on a common scale.
        directivities = [results[i, 0, :] - np.max(np.abs(results[i, 0, :])) for i in range(results.shape[0])]
    else:
        directivities = [results[i, 0, :] for i in range(results.shape[0])]
 
    return directivities, azimuths, els


def plot_wide_beam_comparison(args, freq, freq_khz, direction, az_grid, tx_dir, kinsey_dir, rx_dir):
    """Save El_Directivities_*_TX_RX_only.png: genetic and Kinsey wide beams, alone and times the receive beam."""
    # Angle-domain product = array factor of np.convolve(rx_weights, tx_weights), i.e. "convolution with the window".
    tx_product = np.abs(rx_dir * np.abs(tx_dir)) ** 2
    kinsey_product = np.abs(rx_dir * np.abs(kinsey_dir)) ** 2

    fig, ax = plt.subplots(1, 1, figsize=(6, 4))
    ax.yaxis.grid(visible=True)
    fig.tight_layout()
    ax.plot(az_grid, 20 * np.log10(np.abs(tx_dir)), c='tab:purple', label='$D_t$ (genetic)')
    ax.plot(az_grid, 10 * np.log10(tx_product), '--', c='tab:purple', label=r'$D_t \times D_r$')
    ax.plot(az_grid, 20 * np.log10(np.abs(kinsey_dir)), c='tab:green', label='$D_k$ (Kinsey)')
    ax.plot(az_grid, 10 * np.log10(kinsey_product), '--', c='tab:green', label=r'$D_k \times D_r$')
    ax.axvline(direction, c='black')
    ax.axvline(args.dir_min, c='black', linestyle='--')  # FOV bounds
    ax.axvline(args.dir_max, c='black', linestyle='--')
    ax.set_xlim(-90, 90)
    ax.set_ylim(-40)
    ax.set_xlabel('Azimuth [degrees]')
    ax.set_title(f'{freq * 1e-6:.3f} MHz, steered to {direction:.2f} deg')
    ax.set_ylabel('Relative Power [dB]')
    ax.legend(loc='upper right')
    filename = os.path.join(args.outdir, f'El_Directivities_{freq_khz:05d}kHz_'
                                         f'{direction:.2f}deg_{args.window}_TX_RX_only.png')
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f'Saved {filename}')
    plt.close()


def plot_all_beams(args, freq, freq_khz, az_grid, tx_dir, beam_dirs, beam_products):
    """Save El_Directivities_*_RX_allbeams.png: D_t and D_t x D_r for every beam (one colour per beam index)."""
    fig, ax = plt.subplots(1, 1, figsize=(6, 4))
    ax.yaxis.grid(visible=True)
    fig.tight_layout()
    ax.plot(az_grid, 20 * np.log10(np.abs(tx_dir)), c='tab:purple', label='$D_t$') # uncomment to plot transmit also
    colors = plt.cm.viridis(np.linspace(0, 1, len(beam_products)))
    for i, (direction, product) in enumerate(zip(beam_dirs, beam_products)):
        ax.plot(az_grid, 10 * np.log10(np.abs(product)), '--', c=colors[i],
                label=r'$D_t \times D_r$ (beams 0-' + f'{len(beam_products) - 1})' if i == 0 else None)
        ax.axvline(direction, c=colors[i], linewidth=0.5)
    ax.axvline(args.dir_min, c='black', linestyle='--')  # FOV bounds
    ax.axvline(args.dir_max, c='black', linestyle='--')
    ax.set_xlim(-50, 50)
    ax.set_ylim(-40, 5)
    ax.set_xlabel('Azimuth [degrees]')
    ax.set_title(f'{freq * 1e-6:.3f} MHz, all {len(beam_products)} beams')
    ax.set_ylabel('Relative Power [dB]')
    ax.legend(loc='upper right')
    filename = os.path.join(args.outdir, f'El_Directivities_{freq_khz:05d}kHz_{args.window}_RX_allbeams.png')
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f'Saved {filename}')
    plt.close()


# ---------------------------------------------------------------------------
# CLI argument parsing
# ---------------------------------------------------------------------------
 
def parse_args():
    """Parse CLI arguments; args.freq_khz is returned as a sorted list of int kHz."""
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

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
 
    # --- Positional (required) arguments ---
    p.add_argument('pattern',
                   help='.npz element pattern (keys: data, az, el) from reading_xnec2c.py')
    p.add_argument('outdir',
                   help='directory for output plots (created if missing)')
    # p.add_argument('freq_khz', type=int,
    #                help='operating frequency in kHz (e.g. 12000 for 12 MHz)')
    p.add_argument('freq_khz', nargs='*', action=ParseFreqsAction, help='frequencies in kHz to optimize for single (freq), multiple (freq1,freq2,...), or range (start:stop:step)')


    # --- Weight source ---
    p.add_argument('--weights',
                   help='results.hdf5 from batch_genetic_solver.py (default: use cached_weights())')
    p.add_argument('--weights-index', type=int,
                   help='row index in the HDF5 group to use (default: row with lowest penalty)')
    p.add_argument('--combo',
                   help='HDF5 combination sub-group to use at every frequency, e.g. rip5.00_sl-20.0_tw5.0 '
                        '(default: per frequency, the strictest combination that met its spec - lowest '
                        'ripple, then sidelobe, then transition width - else the lowest-penalty one)')
    p.add_argument('-cjson', '--create-json', dest='cjson', action='store_true',
                   help='write widebeam_cached_tx_phases.json and '
                        'widebeam_cached_adjusted_rx_beam_directions.json to OUTDIR (needs --weights)')
 
    # --- Array geometry ---
    p.add_argument('--spacing', type=float, default=15.24,
                   help='antenna centre-to-centre spacing in metres (default: %(default)s m)')
    p.add_argument('--resolution', type=float, default=0.01,
                   help='azimuth grid step in degrees for all pattern evaluations (default: %(default)s°)')
 
    # --- Element pattern ---
    p.add_argument('--colat', type=float, default=70.0,
                   help='colatitude (degrees from zenith) of the element-pattern cut to use '
                        '(default: %(default)s° = 20° elevation).  The nearest row in the npz '
                        '\'el\' array is selected.')
 
    # --- Receive window ---
    p.add_argument('--window', type=window_name, default='chebyshev30',
                   help='amplitude taper for the main receive array: chebyshev<SLL> = Dolph-Chebyshev '
                        'with SLL dB sidelobes (SLL > 0, e.g. chebyshev25, chebyshev40), '
                        'hamming40 = 40 dB SLL, none = uniform (default: %(default)s)')
 
    # --- Beam steering sweep ---
    p.add_argument('--dir-min', type=float, default=-25.92,
                   help='start of the nominal beam-direction sweep, degrees (default: %(default)s°)')
    p.add_argument('--dir-max', type=float, default=25.92,
                   help='end of the nominal beam-direction sweep, degrees (default: %(default)s°)')
    p.add_argument('--dir-step', type=float, default=0.1,
                   help='step size of the sweep, degrees (default: %(default)s°)')
 
    # --- Output beam table ---
    p.add_argument('--num-beams', type=int, default=16,
                   help='number of operational beam indices to compute corrections for '
                        '(default: %(default)s); they split the --dir-min..--dir-max FOV evenly, '
                        'so beam separation = (dir-max - dir-min) / num-beams')
 
    # --- Diagnostic plot ---
    p.add_argument('--plot-direction', type=int, default=7,
                   help='beam index (0 = leftmost, num-beams - 1 = rightmost) whose centre gets the '
                        'detailed pattern plot showing all beam products (default: %(default)s)')
 
    args = p.parse_args()
 
    # Sanity-check ranges to catch obvious mis-entries early.
    assert 0.001 <= args.resolution < 2.0, '--resolution must be in [0.001, 2.0)'
    assert 2.0 < args.spacing < 20.0,      '--spacing must be in (2, 20) metres'
    assert args.dir_min < args.dir_max and args.dir_step > 0, '--dir-* values are inconsistent'
    assert args.num_beams > 0, '--num-beams must be positive'
    if not 0 <= args.plot_direction < args.num_beams:
        p.error(f'--plot-direction must be a beam index in [0, {args.num_beams - 1}]')
    if args.cjson and not args.weights:
        p.error('-cjson needs --weights RESULTS.hdf5')
 
    # With --weights, freq_khz (if given) selects groups from the file, else every group is used.
    # Without --weights, freq_khz is required (cached_weights() is keyed by integer kHz).
    if args.weights:
        if not os.path.isfile(args.weights):
            p.error(f"--weights file not found: {args.weights}")
        with h5py.File(args.weights, 'r') as f:
            file_freqs = sorted(int(k) for k in f.keys() if k.isdigit())
        if not file_freqs:
            p.error(f"no frequency groups found in {args.weights}")
        if args.freq_khz:
            # freq_khz selects frequencies from the file; each must have a group.
            wanted = sorted({int(round(k)) for k in args.freq_khz})
            missing = [k for k in wanted if k not in file_freqs]
            if missing:
                p.error(f"freq_khz {missing} not in {args.weights}; available kHz: {file_freqs}")
            args.freq_khz = wanted
        else:
            args.freq_khz = file_freqs
    elif not args.freq_khz:
        p.error("the following arguments are required: freq_khz (unless --weights is specified)")
    else:
        args.freq_khz = sorted({int(round(k)) for k in args.freq_khz})


    return args


# ---------------------------------------------------------------------------
# Main routine
# ---------------------------------------------------------------------------
 
def main():
    """For each frequency: sweep steering directions, find median beam directions, save plots, print corrections."""
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)  # create outdir if it doesn't exist

    # Check up front that the pattern file covers every requested frequency, so a long
    # multi-frequency run doesn't stop part-way through.
    with np.load(args.pattern) as nec_data:
        for freq_khz in args.freq_khz:
            pattern_key(nec_data, freq_khz, args.pattern, len(args.freq_khz))
    if not args.weights:
        for freq_khz in args.freq_khz:
            try:
                cached_weights(NUM_ANTENNAS, freq_khz)
            except KeyError as e:
                raise SystemExit(e.args[0])
    elif args.combo:
        with h5py.File(args.weights, 'r') as f:  # legacy flat groups are left to load_weights()
            groups = {int(k): f[k] for k in f.keys() if k.isdigit()}
            lacking = [k for k in args.freq_khz
                       if 'complex_phases' not in groups[k] and args.combo not in groups[k]]
        if lacking:
            raise SystemExit(f"--combo {args.combo} not in {args.weights} for kHz: {lacking}")
    if args.cjson and args.num_beams != 16:
        warnings.warn(f'--num-beams is {args.num_beams}, not 16: the ACF/XCF lists in the JSON will have '
                      f'{args.num_beams} entries')

    print(f'Frequencies [kHz]: {args.freq_khz}')
    tx_phases, rx_dirs = {}, {}
    for freq_khz in args.freq_khz:
        print(f'\n======== {freq_khz / 1000:.3f} MHz ========')
        phases, acf, xcf = process_frequency(args, freq_khz)
        if args.cjson:
            tx_phases[str(freq_khz)] = phases
            rx_dirs[str(freq_khz)] = {}
            for name, values in (('acf', acf), ('xcf', xcf)):
                if np.isnan(values).any():
                    warnings.warn(f'{name.upper()} corrections at {freq_khz} kHz contain NaN; written as null')
                rx_dirs[str(freq_khz)][name] = [None if np.isnan(v) else float(v) for v in values]

    if args.cjson:
        for filename, data in (('widebeam_cached_tx_phases.json', tx_phases),
                               ('widebeam_cached_adjusted_rx_beam_directions.json', rx_dirs)):
            path = os.path.join(args.outdir, filename)
            with open(path, 'w') as fp:
                json.dump({str(NUM_ANTENNAS): data}, fp, indent=4, allow_nan=False)
            print(f'Saved {path}')


def pattern_key(nec_data, freq_khz, path, n_freqs):
    """Key in the element-pattern npz to use for freq_khz.

    Combined files (reading_xnec2c.py --combined) hold data_<kHz>kHz keys. Split files
    hold one 'data' array and (since 'freqs' was added) the frequency it belongs to.
    Raises SystemExit if the file has no pattern for freq_khz.
    """
    key = f'data_{freq_khz:05d}kHz'
    if key in nec_data.files:
        return key
    if 'data' not in nec_data.files:
        stored = sorted(k[5:-3] for k in nec_data.files if k.startswith('data_'))
        raise SystemExit(f'{path} has no pattern for {freq_khz} kHz; available kHz: {stored}')
    if 'freqs' in nec_data.files:
        stored = int(round(float(np.atleast_1d(nec_data['freqs'])[0]) * 1000))
        if stored != freq_khz:
            raise SystemExit(f'{path} is the {stored} kHz pattern, not {freq_khz} kHz. Use a combined '
                             f'npz (reading_xnec2c.py --combined) for several frequencies.')
    elif n_freqs > 1:
        raise SystemExit(f'{path} is a split npz with no stored frequency, so it cannot be used for '
                         f'several frequencies. Use a combined npz (reading_xnec2c.py --combined).')
    return 'data'


def process_frequency(args, freq_khz):
    """Run the steering sweep for one frequency (int kHz): save its plots and print its corrections.

    Returns (tx phases in degrees as a list, or None without -cjson; ACF corrections; XCF corrections).
    """
    freq = freq_khz * 1000.0      # convert kHz → Hz for array_factor calculations
    spacing = args.spacing
    angular_res = args.resolution
    window = receive_window(args.window)  # amplitude taper array, shape (NUM_ANTENNAS,)
 
    # Sweep of nominal steering directions to evaluate.  The small +dir_step/2
    # offset prevents arange from dropping dir_max due to floating-point rounding.
    directions = np.arange(args.dir_min, args.dir_max + args.dir_step / 2, args.dir_step)
    # Nominal beam centres: the FOV [dir_min, dir_max] split into num_beams equal slices, one beam per slice.
    # e.g. defaults (±25.92°, 16 beams) → 3.24° sep, centres at -24.30, -21.06, …, +24.30°
    beam_sep = (args.dir_max - args.dir_min) / args.num_beams
    nominal_directions = args.dir_min + (np.arange(args.num_beams) + 0.5) * beam_sep
 
    # Sweep direction closest to the centre of beam --plot-direction (gets the detailed pattern plot).
    plot_idx = int(np.argmin(np.abs(directions - nominal_directions[args.plot_direction])))
    # Sweep directions closest to every beam centre (for the _RX_allbeams plot).
    beam_dirs = directions[[int(np.argmin(np.abs(directions - d))) for d in nominal_directions]]
    beam_products = []
 
    # Common azimuth grid for all pattern evaluations and plots.
    az_grid = np.arange(-90, 90, angular_res)  # shape: (num_az,)

    # -----------------------------------------------------------------
    # Load transmit weights for the main array
    # -----------------------------------------------------------------
    if args.weights:
        # Load the selected weights from the genetic-solver HDF5 output.
        main_weights = load_weights(args.weights, freq_khz, args.weights_index, args.combo)
    else:
        # Fall back to hard-coded weights if no file is provided.
        main_weights = cached_weights(NUM_ANTENNAS, freq_khz)
 
    # -----------------------------------------------------------------
    # Load and interpolate the NEC element pattern
    # -----------------------------------------------------------------
    # The .npz file contains the full 3-D (theta × phi) gain surface of a
    # single driven element in the array environment (ground screen, mutual
    # coupling included).  We extract the constant-elevation cut at --colat.
 
    # keys: 'data' or data_<kHz>kHz (181,360), 'az' (360,), 'el' (181,)
    with np.load(args.pattern) as nec_data:
        key = pattern_key(nec_data, freq_khz, args.pattern, len(args.freq_khz))
        el_deg, az_deg, pattern_db = nec_data['el'], nec_data['az'], nec_data[key]

    # Find the row index in 'el' closest to the requested colatitude.
    # e.g. colat=70° → el index 70 → 20° elevation.
    colat_idx = int(np.argmin(np.abs(el_deg - args.colat)))
 
    # Interpolate the dB gain row onto az_grid.
    # nec_data['az'] runs 0–359 with boresight at az=90 (after xnec2c_csv_to_npz.py reorientation).
    # Subtracting 90 maps the boresight to 0°, so np.interp aligns it with the
    # az_grid that also runs relative to boresight at 0°.
    interp_data = np.interp(az_grid, az_deg - 90, pattern_db[colat_idx, :])
 
    # Normalise so the element pattern peaks at 0 dB.
    # This makes the combined beam relative rather than absolute, which is
    # what matters for finding the median pointing direction.
    interp_data -= interp_data.max()
 
    # Kinsey wide beam for comparison: uniform taper (phase-only like the genetic weights), passband = sweep range.
    kinsey_weights = af.kinsey_weights(np.ones(NUM_ANTENNAS), freq, (args.dir_min, args.dir_max), args.spacing)
    kinsey_dir = np.power(10, calculate_directivities([kinsey_weights], freq, spacing, angular_res,
                                                      normalize=True)[0][0] / 20) * np.power(10, interp_data / 20)
    kinsey_dir /= np.max(np.abs(kinsey_dir))
 
    # -----------------------------------------------------------------
    # Sweep over steering directions and find the true median direction
    # -----------------------------------------------------------------
    # pointing_diffs collects [acf_median, intf_median, xcf_median] for every
    # steering direction, building a correction lookup table.
    pointing_diffs = []

    for direction in directions:
 
        # --- Main array: transmit weights + receive window + linear steering phase ---
        # The transmit weights shape the broad beam; the window tapers sidelobes;
        # linear_phase applies the per-element phase shift that steers the beam
        # towards `direction` degrees from boresight.
        # Both weight sets are passed together so array_factor evaluates them in one call.
        dirs, _, _ = calculate_directivities(
            [
                main_weights,  # row 0: widebeam transmit weights (phase-only, no taper)
                window * af.linear_phase(                     # row 1: windowed receive beam
                    af.default_antenna_positions(NUM_ANTENNAS, antenna_spacing=spacing),
                    freq, direction)
            ],
            freq, spacing, angular_res, normalize=True,
        )
 
        # --- Interferometer array: 4-element, linear phase only, no transmit weight ---
        intf_dirs, _, _ = calculate_directivities(
            [af.linear_phase(af.default_antenna_positions(4, antenna_spacing=spacing), freq, direction)],
            freq, spacing, angular_res, normalize=True)
 
        # Append the interferometer pattern to the main-array list so all three
        # beams live in one list: [main_tx, main_rx, intf].
        dirs.append(intf_dirs[0])
 
        # Convert all patterns from dB to linear voltage amplitude for multiplication.
        dirs = [np.power(10, d / 20) for d in dirs]
 
        # Modulate each pattern by the linear element factor.
        # This folds the real antenna gain shape (from NEC) into the ideal array factor,
        # giving a physically realistic combined beam.
        dirs = [d * np.power(10, interp_data / 20) for d in dirs]
 
        # Renormalise each beam to its own peak so the median finding below is
        # scale-independent (we care about shape/centre, not absolute gain).
        dirs = [d / np.max(np.abs(d)) for d in dirs]
 
        # --- Form the three beam products ---
        # `multiplied` = each receive beam weighted by the transmit beam magnitude.
        # dirs[0] is the transmit (widebeam) pattern; dirs[1] = main receive; dirs[2] = intf.
        # The transmit beam acts as an amplitude envelope on the receive patterns.
        multiplied = [dirs[i] * np.abs(dirs[0]) for i in range(1, len(dirs))]
 
        # Pointwise products of the two-way patterns (power, not amplitude):
        #   products[0] = |Main_rx × Main_tx|²        → ACF power pattern
        #   products[1] = |Intf    × Main_tx|²        → Intf auto-power
        #   products[2] = (Main_rx × Main_tx) × conj(Intf × Main_tx)  → XCF cross-power
        # The XCF is complex; its magnitude gives the cross-beam power shape.
        products = [multiplied[0] * np.conj(multiplied[0]),
                     multiplied[1] * np.conj(multiplied[1]),
                     multiplied[0] * np.conj(multiplied[1])]
 
        # --- Find the median azimuth of the main lobe for each beam product ---
        medians = []
        for c in products:
            # scipy.signal.find_peaks works on the dB power pattern to locate lobes.
            # height=-50 dB ignores very weak sidelobes.
            # prominence threshold of 5 dB ensures we find distinct lobes, not ripple.
            peak, props = scipy.signal.find_peaks(
                10 * np.log10(np.abs(c)),
                height=-50,
                prominence=(5, None)
            )
 
            # We need at least two peaks to define a main lobe and at least one sidelobe;
            # a single-peak result is skipped (can happen near the scan limits).
            if len(peak) > 1:
                # Identify which peak is the main (tallest) lobe.
                main_idx = np.argmax(props['peak_heights'])
 
                # To measure the main-lobe width accurately we need to stop the width
                # measurement at the nulls adjacent to the main lobe, not at the
                # outer edges of the whole pattern.  We tighten the base indices by
                # looking at the nearest neighbouring peaks on each side and using
                # the smaller prominence as the width threshold — this constrains
                # peak_widths to the first null on each side of the main lobe.
                prominences  = props['prominences']
                left_bases   = props['left_bases']
                right_bases  = props['right_bases']
 
                prominence = prominences[main_idx]  # start with main-lobe prominence
 
                # Left boundary: use the adjacent sidelobe's base if it exists and is
                # less prominent (shallower null between them → tighter constraint).
                if main_idx != 0:
                    left_base = left_bases[main_idx - 1]
                    if prominences[main_idx - 1] < prominence:
                        prominence = prominences[main_idx - 1]
                else:
                    left_base = left_bases[main_idx]
 
                # Right boundary: same logic on the other side.
                if main_idx != len(peak) - 1:
                    right_base = right_bases[main_idx + 1]
                    if prominences[main_idx + 1] < prominence:
                        prominence = prominences[main_idx + 1]
                else:
                    right_base = right_bases[main_idx]
 
                # Isolate just the main-lobe peak index for peak_widths.
                peak = np.ones((1,), dtype=np.int64) * peak[main_idx]
 
                # peak_widths measures the width at a relative height determined by
                # `prominence` and `rel_height=1.0` (full prominence → first null).
                # The constrained left_base / right_base stop it crossing into sidelobes.
                width = scipy.signal.peak_widths(
                    10 * np.log10(np.abs(c)),
                    peak,
                    prominence_data=(
                        np.ones((1,)) * prominence,
                        np.ones((1,), dtype=int) * left_base,
                        np.ones((1,), dtype=int) * right_base
                    ),
                    rel_height=1.0  # measure from peak to first null on each side
                )
 
                # width[2] = left interpolated sample index; width[3] = right.
                # Round conservatively inward (ceil left, floor right) to stay inside the lobe.
                lower_bound = int(np.ceil(width[2])[0])
                upper_bound = int(np.floor(width[3])[0])
            else:
                medians.append(np.nan)  # keep the row as [acf, intf, xcf]
                continue  # not enough peaks to define a main lobe; skip this beam product
 
            # --- Median azimuth via empirical CDF ---
            # The median of the power distribution within the main lobe is a robust
            # estimator of the beam centre: it is insensitive to asymmetric sidelobes
            # and splits the total power in the lobe exactly in half.
            cumsum = np.cumsum(np.abs(c[lower_bound:upper_bound]))  # cumulative power
            cdf = cumsum / cumsum[-1]                                # normalise to [0, 1]
            # Find the first sample where the CDF crosses 50% and read off its azimuth.
            medians.append(az_grid[lower_bound:upper_bound][np.argwhere(cdf >= 0.5)[0]][0])
 
        # Store [acf_median, intf_median, xcf_median] for this steering direction.
        pointing_diffs.append(medians)
 
        if np.any(direction == beam_dirs):
            beam_products.append(products[0])  # |D_r x |D_t||^2 at this beam centre
 
        # -----------------------------------------------------------------
        # Diagnostic pattern plot at the requested steering direction
        # -----------------------------------------------------------------
        # Save a detailed plot only for the sweep direction nearest beam --plot-direction's centre.
        if direction == directions[plot_idx]:
            fig, ax = plt.subplots(1, 1, figsize=(6, 4))
            ax.yaxis.grid(visible=True)
            fig.tight_layout()
 
            labels = ['Main×Tx (ACF)', 'Intf×Tx', 'Main-Intf×Tx (XCF)']
 
            # Plot the transmit (widebeam) pattern separately for reference.
            # 20*log10 of the linear voltage pattern → dB.
            af.plot_horizontal_gain(fig, ax,
                                    20 * np.log10(np.abs([dirs[0]])),
                                    az_grid, ['$D_t$'], ['tab:purple'],
                                    bounds=False)
 
            # Windowed receive beam on its own (dashed), to show the slice it takes of D_t.
            rx_label = (f'$D_r$ (Chebyshev {float(args.window[len("chebyshev"):]):g} dB)'
                        if args.window.startswith('chebyshev') else '$D_r$')
            ax.plot(az_grid, 20 * np.log10(np.abs(dirs[1])), '--', c='tab:red', label=rx_label)
 
            # Plot the three receive/combined power patterns.
            # 10*log10 of the power patterns (already |·|²) → dB power.
            af.plot_horizontal_gain(fig, ax,
                                    10 * np.log10(np.abs(products)),
                                    az_grid, labels, PLOT_COLORS,
                                    bounds=False)
 
            # Vertical line at the nominal (commanded) steering direction.
            ax.axvline(direction, c='black')
            ax.axvline(args.dir_min, c='black', linestyle='--')  # FOV bounds
            ax.axvline(args.dir_max, c='black', linestyle='--')
            ax.set_ylim(-40)   # clip the y-axis at -40 dB to hide deep nulls
            ax.set_title(f'{freq * 1e-6:.3f} MHz, steered to {direction:.2f} deg')
            ax.set_ylabel('Relative Power [dB]')
            ax.legend(loc='upper right')
            filename = os.path.join(args.outdir, f'El_Directivities_{freq_khz:05d}kHz_'
                                                 f'{direction:.2f}deg_{args.window}.png')
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f'Saved {filename}')
            plt.close()
            plot_wide_beam_comparison(args, freq, freq_khz, direction, az_grid, dirs[0], kinsey_dir, dirs[1])
 
    plot_all_beams(args, freq, freq_khz, az_grid, dirs[0], beam_dirs, beam_products)
 
    # -----------------------------------------------------------------
    # Correction lookup plot: nominal vs. true median direction
    # -----------------------------------------------------------------
    fig, ax = plt.subplots(1, 1, subplot_kw={'aspect': 'equal'})
 
    # Ideal diagonal: if no correction were needed every beam would lie on y = x.
    ax.plot(directions, directions, c='k')
 
    # Plot Main (index 0) and XCF (index 2) correction curves.
    # Index 1 (intf auto) is omitted here as it is not operationally steered.
    for d in [0, 2]:
        ax.plot(directions, np.array([diffs[d] for diffs in pointing_diffs]), c=PLOT_COLORS[d])
 
    ax.grid(True)
    ax.legend([r'$\phi_d$', 'Main', 'Main-Intf'])
    ax.set_xlabel(r'Nominal Receiver Beam Direction, $\phi_d$ [degrees]')
    ax.set_ylabel('Median Combined Beam Direction [degrees]')
    ax.set_title(f'{freq * 1e-6:.3f} MHz')
    filename = os.path.join(args.outdir, f'Adjusted_Beam_Directions_{freq_khz:05d}kHz_{args.window}.png')
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f'Saved {filename}')
    plt.close()
 
    # -----------------------------------------------------------------
    # Print corrected steering angles for the operational beam table
    # -----------------------------------------------------------------
    pointing_diffs = np.array(pointing_diffs)  # shape: (num_directions, 3)
 
    # XCF correction: use the XCF column (index -1 = last) to find the steering
    # angle that makes the cross-beam centre land on each nominal direction.
    # np.interp inverts the correction curve: input = desired output, output = required input.
    xcf_directions = invert_medians(pointing_diffs[:, -1], directions, nominal_directions, freq_khz, 'XCF')
    print(f'{freq_khz:05d} kHz XCFs: {xcf_directions}')
 
    # ACF correction: same procedure using the main-array ACF column (index 0).
    acf_directions = invert_medians(pointing_diffs[:, 0], directions, nominal_directions, freq_khz, 'ACF')
    print(f'{freq_khz:05d} kHz ACFs: {acf_directions}')

    phases = weights_to_phase_deg(main_weights, freq_khz) if args.cjson else None
    return phases, acf_directions, xcf_directions


def invert_medians(medians, directions, nominal_directions, freq_khz, name):
    """Steering angles (0.1 deg) putting a product's median on each nominal direction; NaN medians are dropped."""
    ok = ~np.isnan(medians)
    dropped = int(np.count_nonzero(~ok))
    if dropped > 0.1 * len(medians):
        warnings.warn(f'{name}: no median for {dropped} of {len(medians)} sweep directions at {freq_khz} kHz')
    if np.count_nonzero(ok) < 2:
        warnings.warn(f'{name}: fewer than 2 medians at {freq_khz} kHz; its corrections are all NaN')
        return np.full(len(nominal_directions), np.nan)
    if np.any(np.diff(medians[ok]) <= 0):
        warnings.warn(f'{name} medians at {freq_khz} kHz are not strictly increasing; '
                      f'its corrections may be wrong')
    return np.round(np.interp(nominal_directions, medians[ok], directions[ok]), decimals=1)

if __name__ == '__main__':
    main()