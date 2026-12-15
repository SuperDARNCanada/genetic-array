#!/usr/bin/env python3
"""Plot xnec2c wide-beam patterns from the .npz files written by reading_xnec2c.py.

Usage:
    python3 plot_xnec2c.py NPZ [NPZ ...] [--outdir DIR] [--khz 10500,12000] [--elev 20] [--fov 25.92]
                           [--range 40] [--ext png]

Reads split (data, freqs) or combined (data_<kHz>kHz, freqs) files; never the CSVs. Elevation = 90 - row
(rows 0..90 only), azimuth is degrees from boresight (az - 90, wrapped to -180..179). Cells at -99.99 are
treated as no data. Per frequency it writes <npz stem>_<kind>.<ext> to --outdir (default: the folder of
each NPZ); a file holding several frequencies gets <npz stem>_<kHz>kHz_<kind>.<ext> instead:
    azcut   polar constant-elevation cuts at --elev and --elev +/- 10 (boresight up), FOV lines, and the
            metrics below in a text box
    elcut   polar side view (front and back) of the vertical planes at az 0 and +/- --fov, peak elevations
            marked, --elev line
    azel    upper-hemisphere heatmap (az from boresight vs elevation) with --elev and FOV lines; off by
            default, uncomment its call in plot_npz()
and with more than one frequency <npz stem>_allfreqs_azcut.<ext> (the --elev cut of every frequency).
Metrics (printed as a table): peak gain and its direction; max, min and ripple inside +/- --fov at --elev;
worst level beyond +/- (--fov + 5) in the front hemisphere relative to the FOV max; front-to-back at --elev
(az 0 minus az 180); peak elevation at boresight (elevation of max gain at az 0).
"""
import argparse
import os
import re

import numpy as np

import plotting  # noqa: F401  (repo-wide rcParams: Agg, font sizes, LaTeX if present)
import matplotlib.pyplot as plt

FLOOR = -99.99  # no-data value written by reading_xnec2c.py


def load_grids(path, khz=None):
    """{kHz: (elevation (91,), az_rel (360,), grid (91, 360) dBi with NaN for no data)} from one npz.

    Rows are sorted by increasing elevation and columns by increasing azimuth from boresight.
    """
    with np.load(path) as d:
        keys = {int(m.group(1)): k for k in d.files if (m := re.fullmatch(r'data_(\d+)kHz', k))}
        if 'data' in d.files:
            if 'freqs' in d.files:
                keys[int(round(float(np.atleast_1d(d['freqs'])[0]) * 1000))] = 'data'
            elif m := re.search(r'(\d{4,6})khz', os.path.basename(path), re.IGNORECASE):
                keys[int(m.group(1))] = 'data'  # older split files without 'freqs': kHz from the name
            else:
                print(f'{path}: split file with no freqs key or kHz in its name; skipped')
        az, el = d['az'], d['el']
        rows = np.flatnonzero(el <= 90)  # theta 0..90 = upper hemisphere
        elevation = 90 - el[rows]
        r_order = np.argsort(elevation)
        az_rel = ((az - 90 + 180) % 360) - 180
        c_order = np.argsort(az_rel)
        grids = {}
        for k in sorted(keys):
            if khz is not None and k not in khz:
                continue
            g = d[keys[k]][rows][r_order][:, c_order].astype(float)
            g[g <= FLOOR + 1e-6] = np.nan  # mask no-data cells
            grids[k] = (elevation[r_order], az_rel[c_order], g)
    return grids


def col(az_rel, a):
    """Index of the column nearest azimuth a (deg from boresight), wrapping at +/-180."""
    return int(np.argmin(np.abs((az_rel - a + 180) % 360 - 180)))


def row(elevation, e):
    """Index of the row nearest elevation e (deg)."""
    return int(np.argmin(np.abs(elevation - e)))


def metrics(elevation, az_rel, g, elev, fov):
    """Dict of the wide-beam metrics listed in the module docstring (dB / dBi / deg)."""
    ip = np.nanargmax(g)
    cut = g[row(elevation, elev)]
    inside = np.abs(az_rel) <= fov
    outside = (np.abs(az_rel) > fov + 5) & (np.abs(az_rel) <= 90)
    fov_max, fov_min = np.nanmax(cut[inside]), np.nanmin(cut[inside])
    return dict(peak=g.flat[ip], peak_az=az_rel[ip % g.shape[1]], peak_el=elevation[ip // g.shape[1]],
                fov_max=fov_max, fov_min=fov_min, ripple=fov_max - fov_min,
                sidelobe=np.nanmax(cut[outside]) - fov_max,
                f2b=cut[col(az_rel, 0)] - cut[col(az_rel, 180)],
                peak_el_bore=elevation[np.nanargmax(g[:, col(az_rel, 0)])])


def metrics_text(m, elev, fov):
    """Metrics box for azcut, most important first, grouped and aligned (no characters LaTeX would mangle)."""
    return (f"1. Inside FOV (+/-{fov:g} deg) at el {elev:g} deg\n"
            f"   Ripple (max - min)     {m['ripple']:6.2f} dB\n"
            f"   Max / min gain         {m['fov_max']:6.2f} / {m['fov_min']:.2f} dBi\n"
            f"2. Outside FOV (beyond +/-{fov + 5:g} deg, front) at el {elev:g} deg\n"
            f"   Worst level            {m['sidelobe']:+6.2f} dB relative to FOV max\n"
            f"3. Whole pattern\n"
            f"   Peak gain              {m['peak']:6.2f} dBi at az {m['peak_az']:+.0f}, el {m['peak_el']:.0f} deg\n"
            f"   Peak el at boresight   {m['peak_el_bore']:6.0f} deg\n"
            f"   Front-to-back          {m['f2b']:6.2f} dB")


def radial_limits(peak, rng):
    """(bottom, top) dBi for polar radii and y axes: peak - rng to peak, rounded outward to 5 dB."""
    return np.floor((peak - rng) / 5) * 5, np.ceil(peak / 5) * 5


def save(fig, path):
    """Save at 300 dpi, print the path and close."""
    fig.savefig(path, dpi=300, bbox_inches='tight')
    print(f'Saved {path}')
    plt.close(fig)


def plot_azcut(path, khz, elevation, az_rel, g, m, args):
    """<stem>_<kHz>kHz_azcut: polar cuts (boresight up) at --elev and --elev +/- 10, metrics box below."""
    lo, hi = radial_limits(m['peak'], args.range)
    fig, axp = plt.subplots(figsize=(7, 7), subplot_kw={'projection': 'polar'})
    for e, lw in ((args.elev - 10, 0.7), (args.elev + 10, 0.7), (args.elev, 1.8)):
        if not 0 <= e <= 90:
            continue
        i = row(elevation, e)
        cut = np.clip(g[i], lo, None)  # keep deep nulls from drawing through the centre
        axp.plot(np.deg2rad(np.append(az_rel, az_rel[0])), np.append(cut, cut[0]), lw=lw,
                 label=f'el {elevation[i]:g} deg')
    for i, a in enumerate((-args.fov, args.fov)):
        axp.plot(np.deg2rad([a, a]), [lo, hi], c='k', ls='--', lw=0.8, label='FOV bounds' if i == 0 else None)
    axp.set_theta_zero_location('N')
    axp.set_theta_direction(-1)  # positive azimuth clockwise
    axp.set_ylim(lo, hi)
    axp.set_rlabel_position(22.5)
    axp.text(np.deg2rad(22.5), hi + 0.12 * (hi - lo), 'Gain (dBi)', ha='center', va='center')  # end of the radial labels
    axp.set_xlabel('Azimuth from boresight (deg)', labelpad=10)
    axp.legend(loc='upper left', bbox_to_anchor=(1.0, 1.05))  # outside, top right of the circle
    axp.text(0.5, -0.16, metrics_text(m, args.elev, args.fov), transform=axp.transAxes, fontsize=8,
             family='monospace', ha='center', multialignment='left', va='top',
             bbox=dict(boxstyle='round', fc='white'))  # centred under the polar plot
    fig.suptitle(f'{khz / 1000:.3f} MHz, constant-elevation cuts')
    save(fig, figure_path(path, args, f'{args.tag}azcut'))


def plot_elcut(path, khz, elevation, az_rel, g, m, args):
    """<stem>_<kHz>kHz_elcut: polar side views (front and back) of the vertical planes at az 0 and +/- --fov."""
    lo, hi = radial_limits(m['peak'], args.range)
    fig, axp = plt.subplots(figsize=(8, 5), subplot_kw={'projection': 'polar'})
    theta = np.concatenate((elevation, 180 - elevation[::-1]))  # front 0..90, then back 90..180
    for a, c in ((0, 'tab:blue'), (-args.fov, 'tab:orange'), (args.fov, 'tab:green')):
        curve = g[:, col(az_rel, a)]
        k = np.nanargmax(curve)
        back = g[:, col(az_rel, a + 180)]  # the same vertical plane continues behind the array at az + 180
        axp.plot(np.deg2rad(theta), np.clip(np.concatenate((curve, back[::-1])), lo, None), c=c,
                 label=f'az {a:+g} deg (peak at el {elevation[k]:g} deg)')
        axp.plot(np.deg2rad(elevation[k]), curve[k], 'o', c=c)
    axp.plot(np.deg2rad([args.elev, args.elev]), [lo, hi], c='k', ls='--', lw=0.8,  # front side only
             label=f'Elevation widebeam phases calculated at ({args.elev:g} deg)')
    axp.set_thetamin(0)
    axp.set_thetamax(180)
    axp.set_ylim(lo, hi)
    axp.set_yticks(np.arange(lo, hi + 1, 10))  # 10 dB rings: 5 dB labels collide along the ground line
    axp.set_thetagrids(np.arange(0, 181, 30), ['0', '30', '60', '90', '60', '30', '0'])
    axp.tick_params(axis='x', pad=8)
    axp.text(np.pi / 2, hi + 0.25 * (hi - lo), 'Elevation (deg)', ha='center', va='bottom')  # just above the arc
    # front/back and the radial label sit just below the ground line, outside the plotted half-plane
    axp.text(np.deg2rad(-10), hi, 'Front', ha='center', va='top')
    axp.text(np.deg2rad(190), hi, 'Back', ha='center', va='top')
    axp.text(np.deg2rad(-18), (lo + hi) / 2, 'Gain (dBi)', ha='center', va='top')
    axp.legend(loc='upper center', bbox_to_anchor=(0.5, 0.12))  # below the Front/Back/Gain labels (ground line is at axes y = 0.25)
    fig.suptitle(f'{khz / 1000:.3f} MHz, vertical planes at az 0 and +/-{args.fov:g} deg '
                 f'(back half: opposite azimuth)', y=0.86)
    save(fig, figure_path(path, args, f'{args.tag}elcut'))


def plot_azel(path, khz, elevation, az_rel, g, m, args):
    """<stem>_<kHz>kHz_azel: upper-hemisphere heatmap with FOV and --elev lines."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    gm = np.ma.masked_invalid(g)
    mesh = ax.pcolormesh(az_rel, elevation, np.clip(gm, m['peak'] - args.range, m['peak']), shading='nearest',
                         cmap='viridis', vmin=m['peak'] - args.range, vmax=m['peak'])
    fig.colorbar(mesh, ax=ax, label='Gain (dBi)')
    ax.axhline(args.elev, c='k', ls='--', lw=0.8,
               label=f'Elevation widebeam phases calculated at ({args.elev:g} deg)')
    ax.axvline(-args.fov, c='k', ls=(0, (2, 2)), lw=0.8, label=f'FOV bounds (+/-{args.fov:g} deg)')
    ax.axvline(args.fov, c='k', ls=(0, (2, 2)), lw=0.8)
    ax.set_xlim(-180, 180)
    ax.set_xticks(np.arange(-180, 181, 45))
    ax.set_ylim(0, 90)
    ax.set_xlabel('Azimuth from boresight (deg)')
    ax.set_ylabel('Elevation (deg)')
    ax.legend(loc='upper right', facecolor='lightgray')
    ax.set_title(f'{khz / 1000:.3f} MHz, upper hemisphere')
    save(fig, figure_path(path, args, f'{args.tag}azel'))


def plot_allfreqs(path, grids, args):
    """<stem>_allfreqs_azcut: the --elev cut of every frequency, coloured by frequency."""
    fig, ax = plt.subplots(figsize=(9, 5))
    norm = plt.Normalize(min(grids) / 1000, max(grids) / 1000)
    for khz, (elevation, az_rel, g) in grids.items():
        ax.plot(az_rel, g[row(elevation, args.elev)], c=plt.cm.viridis(norm(khz / 1000)), lw=1)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='viridis'), ax=ax, label='Frequency (MHz)')
    for a in (-args.fov, args.fov):
        ax.axvline(a, c='k', ls='--', lw=0.8)
    peak = max(np.nanmax(g[row(e, args.elev)]) for e, _, g in grids.values())
    ax.set_ylim(*radial_limits(peak, args.range))
    ax.set_xlim(-180, 180)
    ax.set_xticks(np.arange(-180, 181, 45))
    ax.set_xlabel('Azimuth from boresight (deg)')
    ax.set_ylabel('Gain (dBi)')
    ax.grid(True)
    ax.set_title(f'Cuts at elevation {args.elev:g} deg, all frequencies')
    save(fig, figure_path(path, args, 'allfreqs_azcut'))


def figure_path(path, args, kind):
    """<outdir>/<npz stem>_<kind>.<ext>, outdir defaulting to the npz's folder."""
    outdir = args.outdir or os.path.dirname(path) or '.'
    os.makedirs(outdir, exist_ok=True)
    return os.path.join(outdir, f'{os.path.splitext(os.path.basename(path))[0]}_{kind}.{args.ext}')


def plot_npz(path, outdir=None, khz=None, elev=20.0, fov=25.92, rng=40.0, ext='png'):
    """Write every figure for one npz and print its metrics table; khz is a set of int kHz or None (all)."""
    args = argparse.Namespace(outdir=outdir, elev=elev, fov=fov, range=rng, ext=ext)
    grids = load_grids(path, khz)
    if not grids:
        print(f'{path}: no requested frequencies')
        return
    with np.load(path) as d:  # a one-frequency file already names its kHz in the stem
        several = sum(k == 'data' or k.startswith('data_') for k in d.files) > 1
    rows = []
    for k, (elevation, az_rel, g) in grids.items():
        args.tag = f'{k:05d}kHz_' if several else ''
        m = metrics(elevation, az_rel, g, elev, fov)
        plot_azcut(path, k, elevation, az_rel, g, m, args)
        plot_elcut(path, k, elevation, az_rel, g, m, args)
        # plot_azel(path, k, elevation, az_rel, g, m, args)  # uncomment for the az-el heatmap
        rows.append(f"{k:>6d} {m['peak']:7.2f} {m['peak_az']:+5.0f} {m['peak_el']:4.0f} {m['fov_max']:7.2f} "
                    f"{m['fov_min']:7.2f} {m['ripple']:6.2f} {m['sidelobe']:+7.2f} {m['f2b']:6.2f} "
                    f"{m['peak_el_bore']:6.0f}")
    if len(grids) > 1:
        plot_allfreqs(path, grids, args)
    print(f'\n{path}  (cut at el {elev:g} deg, FOV +/-{fov:g} deg; gains dBi, differences dB, angles deg)')
    print('   kHz    peak    az   el  fovmax  fovmin ripple  sidelb    f2b bore_el')
    print('\n'.join(rows))


def main():
    """Parse the CLI and plot every NPZ."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('npz', nargs='+', help='.npz files from reading_xnec2c.py (split or combined)')
    p.add_argument('--outdir', help='folder for the figures (default: the folder of each NPZ)')
    p.add_argument('--khz', type=lambda s: {int(x) for x in s.split(',')},
                   help='comma list of kHz to plot (default: all in each file)')
    p.add_argument('--elev', type=float, default=20.0,
                   help='elevation of the main cut, deg (default: %(default)s, row 70 as used by the solver)')
    p.add_argument('--fov', type=float, default=25.92,
                   help='FOV half-width, deg, drawn as dashed lines (default: %(default)s = 16 x 3.24 / 2)')
    p.add_argument('--range', type=float, default=40.0,
                   help='dynamic range below the peak for colour scales and radial axes, dB (default: %(default)s)')
    p.add_argument('--ext', default='png', help='figure file type (default: %(default)s)')
    args = p.parse_args()
    for path in args.npz:
        plot_npz(path, args.outdir, args.khz, args.elev, args.fov, args.range, args.ext)


if __name__ == '__main__':
    main()
