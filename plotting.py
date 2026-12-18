"""Plotting for genetic-array results.

Importing this module sets global matplotlib state: Agg backend (no windows), font sizes, and LaTeX text
rendering if a `latex` executable is on PATH.
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import shutil
import os

# Global values that will be used by other scripts
matplotlib.rcParams['backend'] = 'Agg'
if shutil.which("latex"):
    matplotlib.rcParams['text.usetex'] = True
    matplotlib.rcParams['font.family'] = 'serif'
    matplotlib.rcParams['font.serif'] = 'cm'

SMALL_SIZE = 10
MEDIUM_SIZE = 12
BIGGER_SIZE = 14

param_dict = {'font.size': SMALL_SIZE,          # controls default text sizes
              'axes.titlesize': MEDIUM_SIZE,    # fontsize of the axes title
              'axes.labelsize': MEDIUM_SIZE,    # fontsize of the x and y labels
              'xtick.labelsize': SMALL_SIZE,    # fontsize of the tick labels
              'ytick.labelsize': SMALL_SIZE,    # fontsize of the tick labels
              'legend.fontsize': SMALL_SIZE,    # legend fontsize
              'figure.titlesize': BIGGER_SIZE,  # fontsize of the figure title
              # 'figure.dpi': 300.0
              }
matplotlib.rcParams.update(param_dict)


def multiple_formatter(denominator=2, number=np.pi, latex=r'\pi'):
    """Tick formatter labelling values as reduced fractions of `number` (default pi), e.g. pi/2.

    Source: https://stackoverflow.com/questions/40642061
    """
    def gcd(a, b):
        while b:
            a, b = b, a % b
        return a

    def _multiple_formatter(x, pos):
        den = denominator
        num = int(np.rint(den * x / number))
        com = gcd(num, den)
        (num, den) = (int(num / com), int(den / com))
        if den == 1:
            if num == 0:
                return r'$0$'
            if num == 1:
                return r'$%s$' % latex
            elif num == -1:
                return r'$-%s$' % latex
            else:
                return r'$%s%s$' % (num, latex)
        else:
            if num == 1:
                return r'$\frac{%s}{%s}$' % (latex, den)
            elif num == -1:
                return r'$\frac{-%s}{%s}$' % (latex, den)
            else:
                return r'$\frac{%s%s}{%s}$' % (num, latex, den)

    return _multiple_formatter


class Multiple:
    """Matching locator/formatter pair for ticks every number/denominator (default pi/2).

    Source: https://stackoverflow.com/questions/40642061
    """
    def __init__(self, denominator=2, number=np.pi, latex=r'\pi'):
        self.denominator = denominator
        self.number = number
        self.latex = latex

    def locator(self):
        return plt.MultipleLocator(self.number / self.denominator)

    def formatter(self):
        return plt.FuncFormatter(multiple_formatter(self.denominator, self.number, self.latex))


def plot_trials(weights,
                gains,
                angles,
                title,
                filename,
                ripple=None,
                sidelobe=None,
                transition_width=None,
                show_ripple=False,
                show_side_lobes=False,
                show_transition_width=False,
                show_phase_wrapping=False,
                show_polar=False,
                vlines=None,
                reference_weights=None,
                reference_gain=None,
                reference_label='Kinsey (1997)',
                legend_labels=None
    ):
    """Plot the gain pattern in the horizontal plane and phases of each antenna.

    Parameters
    ----------
    weights: list of np.array
        List of arrays containing complex weights for each antenna.
    gains: list
        List of arrays with gain values. Array dimensions should match 'angles'
    angles: np.array
        Array of angular directions corresponding to gain patterns.
    title: str
        Title of the plot.
    filename: str
        Name of file to save plot as.
    ripple: float
        The ripple in the gain pattern hardcoded, in dB.
    sidelobe: float
        The peak sidelobe level in the gain pattern hardcoded, in dB.
    transition_width: float
        The transition width in the gain pattern hardcoded, in degrees.
    show_ripple: bool
        If True, show the ripple in the gain pattern.
    show_side_lobes: bool
        If True, show the side lobes in the gain pattern.
    show_transition_width: bool
        If True, show the transition width in the gain pattern.
    show_phase_wrapping: bool
        If True, show the phase wrapped in the phase plot.
    legend_labels: list of str, optional
        One polar-legend label per gain pattern. If None, patterns are labelled "Batch Attempt N".
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    fig.suptitle(title)

    # Set the y-axis limits for the gain plot
    pad = 2  # Extra breathing room (in dB) before rounding
    # Round min down and max up to the nearest multiple of 5
    # y_floor = np.floor((np.min(gains) - pad) / 5) * 5
    # y_roof = np.ceil((np.max(gains) + pad) / 5) * 5
    y_floor = np.floor((np.min(gains) - pad) / 5) * 5
    peak = np.max(gains) if reference_gain is None else max(np.max(gains), np.max(reference_gain))
    y_roof = np.ceil((peak + pad) / 5) * 5

    # Initialize the gain plot
    for i in range(len(gains)):
        ax1.plot(angles, gains[i])
        ax1.set_ylim(y_floor, y_roof)

    if reference_gain is not None:
        ax1.plot(angles, reference_gain, color='k', linestyle=':', linewidth=1.5,
                label=reference_label)

    # Create vertical lines at the FOV boundaries
    if vlines is not None:
        for vline in vlines:
            ax1.axvline(x=vline, color='k', linestyle='--')

    # Create a shaded region for the ripple if requested
    if show_ripple and ripple is not None:
        gain_axis_edges = [np.max(gains), np.max(gains) - ripple]
        if np.min(angles) == 0:
            az_axis_edges = [0, vlines[0]]
        else:
            az_axis_edges = [vlines[0], vlines[1]]
        ax1.fill_between(az_axis_edges, gain_axis_edges[0], gain_axis_edges[1], color='green', alpha=0.3, label='Ripple')

    # Create a shaded region for the transition width if requested
    if show_transition_width and transition_width is not None:
        if np.min(angles) == 0:
            az_axis_edges = [vlines[0], vlines[0] + transition_width]
            ax1.axvspan(az_axis_edges[0], az_axis_edges[1], color='lightgray', alpha=0.3, zorder=0, label='Transition Width')
        else:
            az_axis_edges = [vlines[0], vlines[0] + transition_width]
            ax1.axvspan(-az_axis_edges[0], -az_axis_edges[1], color='lightgray', alpha=0.3, zorder=0)
            ax1.axvspan(az_axis_edges[0], az_axis_edges[1], color='lightgray', alpha=0.3, zorder=0, label='Transition Width')

    # Create a shaded region for the side lobe if requested
    # Note side lobe level is max of gain plus the sidelobe level (which is negative)
    if show_side_lobes and sidelobe is not None:
        gain_axis_edges = [y_roof, np.max(gains) + sidelobe]
        if np.min(angles) == 0:
            az_axis_edges = [vlines[0] + transition_width, np.max(angles)]
            ax1.fill_between(az_axis_edges, gain_axis_edges[0], gain_axis_edges[1], color='blue', alpha=0.3, label='Sidelobe')
        else:
            az_axis_edges = [vlines[0] + transition_width, np.max(angles)]
            ax1.fill_between(-az_axis_edges, gain_axis_edges[0], gain_axis_edges[1], color='blue', alpha=0.3)
            ax1.fill_between(az_axis_edges, gain_axis_edges[0], gain_axis_edges[1], color='blue', alpha=0.3, label='Sidelobe')


    # Create a legend for the shaded regions if any of them are shown
    # if (show_ripple or show_side_lobes or show_transition_width) and np.min(angles) == 0:
    #     ax1.legend(loc='lower left')
    # elif (show_ripple or show_side_lobes or show_transition_width):
    #     ax1.legend(loc='lower center')
    show_legend = show_ripple or show_side_lobes or show_transition_width or reference_gain is not None
    if show_legend and np.min(angles) == 0:
        ax1.legend(loc='lower left')
    elif show_legend:
        ax1.legend(loc='lower center')

    # Add grid lines and labels to the plots
    ax1.yaxis.grid()
    ax1.set_xlabel('Azimuth (degrees)')
    ax1.set_ylabel('Gain (dB)')

    # plot phase and wrap if specified
    for i in range(len(weights)):
        inactive = np.abs(weights[i]) < 0.01
        mask = np.argwhere(inactive)[:, 0]
        if show_phase_wrapping:
            phase = np.mod(np.angle(weights[i]), 2 * np.pi)  # wrapped into [0, 2*pi)
        else:
            phase = np.unwrap(np.angle(weights[i]))
        plot_arr = np.ma.masked_where(inactive, phase)
        line, = ax2.plot(plot_arr, marker='o', linestyle='-')
        ax2.scatter(mask, np.zeros(mask.shape), marker='o', fc='white', ec=line.get_color())
        ax2.set_xlim(-0.5, weights.shape[1]-0.5)

    if reference_weights is not None:
        if show_phase_wrapping:
            ref_phase = np.mod(np.angle(reference_weights), 2 * np.pi)
        else:
            ref_phase = np.unwrap(np.angle(reference_weights))
        ref_phase = np.ma.masked_where(np.abs(reference_weights) < 0.01, ref_phase)
        ax2.plot(ref_phase, color='k', linestyle=':', marker='x', label=reference_label)
        ax2.legend(loc='best')

    major = Multiple(denominator=1)
    minor = Multiple(denominator=4)
    ax2.yaxis.set_major_locator(major.locator())
    ax2.yaxis.set_minor_locator(minor.locator())
    ax2.yaxis.set_major_formatter(major.formatter())
    ax2.yaxis.grid()

    ax2.set_xlabel("Antenna Index")
    ax2.set_ylabel("Phase (radians)")
    plt.savefig(filename,
                bbox_inches='tight',
                dpi=300
        )
    plt.close(fig)

    # =========================================================
    # SEPARATE POLAR GAIN PLOT (NORTHERN 180 DEGREES)
    # =========================================================
    if show_polar:
        # Create a separate figure
        fig_polar, ax_polar = plt.subplots(
            figsize=(10, 8),
            subplot_kw={'projection': 'polar'}
        )

        # Convert angles to radians
        angles_rad = np.deg2rad(angles)

        # Determine radial limits
        # pad = 2
        # y_floor = np.floor((np.min(gains) - pad) / 5) * 5
        # y_roof = np.ceil((np.max(gains) + pad) / 5) * 5
        pad = 2
        y_floor = np.floor((np.min(gains) - pad) / 5) * 5
        peak = np.max(gains) if reference_gain is None else max(np.max(gains), np.max(reference_gain))
        y_roof = np.ceil((peak + pad) / 5) * 5

        radial_offset = 0 # Can Adjust if wanting different coords

        # Mirror the right-half data onto the left half
        mirrored_angles = -angles_rad

        gain_handles = [] # list for handling gain legend entrees

        # Plot each gain pattern
        for i in range(len(gains)):
            if legend_labels is None:
                leg_label = f"Batch Attempt {i + 1}"
            else:
                leg_label = f"Best Iteration: {legend_labels[i]}"
            # Original right-half pattern
            (gain_line,) = ax_polar.plot(
                angles_rad + np.pi/2,
                gains[i] + radial_offset,
                label=leg_label
            )
            gain_handles.append(gain_line)

            # Mirrored left-half pattern
            ax_polar.plot(
                mirrored_angles + np.pi/2,
                gains[i] + radial_offset,
                color=ax_polar.lines[-1].get_color()
            )

                # Kinsey (or other) reference pattern
        if reference_gain is not None:
            # Polar axes draw values below the inner radius through the centre,
            # so clip Kinsey's deep nulls to the floor
            ref_r = np.clip(reference_gain, y_floor, None) + radial_offset
            (ref_line,) = ax_polar.plot(
                angles_rad + np.pi/2,
                ref_r,
                color='k',
                linestyle=':',
                linewidth=1.5,
                label=reference_label
            )
            # Only a half-plane (0..90 deg) needs mirroring; a full -90..90 grid already covers both sides
            if np.min(angles) == 0:
                ax_polar.plot(
                    mirrored_angles + np.pi/2,
                    ref_r,
                    color='k',
                    linestyle=':',
                    linewidth=1.5
                )
            gain_handles.append(ref_line)

        _setup_polar_axes(ax_polar, y_floor, y_roof)
        region_handles = _draw_polar_fov_and_regions(
            ax_polar, angles, vlines, y_floor, y_roof, np.max(gains),
            ripple, sidelobe, transition_width,
            show_ripple, show_side_lobes, show_transition_width)

        # Formatting
        ax_polar.set_title(
            f'{title} Polar Plot',
            pad=25
        )

        ax_polar.grid(True)

        extra_artists = [] # make sure extra legends are saved in plot

        # First legend: Array Gain lines (top right)
        if gain_handles:
            num_cols = int(np.ceil(len(gain_handles) / 5))  # up to 5 rows
            if legend_labels is None:
                leg_title = "Gain Patterns"
            else:
                leg_title = "Gain Patterns [Ripple, Sidelobe, Transition Width]"
            gain_legend = ax_polar.legend(
                handles=gain_handles,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.2),
                ncol=num_cols,
                title=leg_title,
            )
            ax_polar.add_artist(gain_legend)
            extra_artists.append(gain_legend)

        # Second legend: Shaded Regions (stacked right below the first legend)
        if region_handles:
            region_legend = ax_polar.legend(
                handles=region_handles,
                loc="upper right",
                #bbox_to_anchor=(0.85, 1.0), # for manually setting location of this legend
                title="Regions",
            )
            extra_artists.append(region_legend)

        plt.tight_layout()

        # Generate output filename
        base, ext = os.path.splitext(filename)
        polar_filename = f'{base}_polar_plot{ext}'

        # Save separate polar plot
        plt.savefig(
            polar_filename,
            bbox_inches='tight',
            bbox_extra_artists=extra_artists,
            dpi=300
        )

        plt.close(fig_polar)


def _setup_polar_axes(ax, y_floor, y_roof):
    """Northern half-plane polar axes (boresight up), radial gain ticks every 20 dB down from y_roof."""
    ax.set_theta_zero_location('E')
    ax.set_theta_direction(1)
    # Display only the northern 180 degrees
    ax.set_thetamin(0)
    ax.set_thetamax(180)
    ax.set_ylim(y_floor, y_roof)
    radial_ticks = np.arange(y_roof, y_floor, -20)
    ax.set_yticks(radial_ticks)
    ax.set_yticklabels([f'{tick:.0f} dB' for tick in radial_ticks])
    ax.set_thetagrids(np.arange(0, 181, 30))


def _draw_polar_fov_and_regions(ax, angles, vlines, y_floor, y_roof, peak,
                                ripple, sidelobe, transition_width,
                                show_ripple, show_side_lobes, show_transition_width):
    """Draw dashed FOV boundaries and the requested ripple/transition/sidelobe regions on a polar axis.

    Angles are azimuths in degrees (plotted at az + 90 so boresight is up); peak is the gain the ripple
    and sidelobe levels are measured from. Returns the region patches for a legend.
    """
    # Add FOV boundaries (and their mirror images across boresight)
    if vlines is not None:
        for vline in vlines:
            for theta in (np.deg2rad(vline) + np.pi/2, -np.deg2rad(vline) + np.pi/2):
                ax.plot([theta, theta], [y_floor, y_roof], color='black', linestyle='--', linewidth=1)

    region_handles = []  # list for handling legend entrees

    # Create a shaded region for the ripple if requested
    if show_ripple and ripple is not None:
        gain_axis_edges = [peak, peak - ripple]
        if np.min(angles) == 0:
            az_axis_edges = [vlines[0] + 90, -vlines[0] + 90]
        else:
            az_axis_edges = [vlines[0] + 90, vlines[1] + 90]
        az_arc = np.linspace(az_axis_edges[0], az_axis_edges[1], 100)
        ripple_patch = ax.fill_between(np.deg2rad(az_arc), gain_axis_edges[0], gain_axis_edges[1],
                                       color='green', alpha=0.3, label='Ripple')
        region_handles.append(ripple_patch)

    # Create a shaded region for the transition width if requested
    if show_transition_width and transition_width is not None:
        az_start = vlines[0] + 90
        if np.min(angles) == 0:
            az_end = vlines[0] + transition_width + 90
            fov_width = 2 * vlines[0]
        else:
            az_end = vlines[1] + transition_width + 90
            fov_width = vlines[0] - vlines[1]

        # Left/first side
        tw_patch = ax.axvspan(np.deg2rad(az_start), np.deg2rad(az_end),
                              color='lightgray', alpha=0.3, zorder=0, label='Transition Width')
        region_handles.append(tw_patch)

        # Right/mirrored side across 90 deg (boresight)
        ax.axvspan(np.deg2rad(az_start - fov_width),
                   np.deg2rad(az_end - fov_width - 2 * transition_width),
                   color='lightgray', alpha=0.3, zorder=0)

    # Create a shaded region for the side lobe if requested
    # Note side lobe level is max of gain plus the sidelobe level (which is negative)
    if show_side_lobes and sidelobe is not None:
        gain_axis_edges = [y_roof, peak + sidelobe]

        # Positive/right-side sidelobe arc (from end of transition width to pattern edge)
        az_start = vlines[0] + transition_width + 90
        az_end = np.max(angles) + 90
        az_arc = np.linspace(az_start, az_end, 100)
        sidelobe_patch = ax.fill_between(np.deg2rad(az_arc), gain_axis_edges[0], gain_axis_edges[1],
                                         color='blue', alpha=0.3, label='Sidelobe')
        region_handles.append(sidelobe_patch)

        # Mirror across 90 deg boresight (180 - az_arc)
        ax.fill_between(np.deg2rad(180 - az_arc), gain_axis_edges[0], gain_axis_edges[1],
                        color='blue', alpha=0.3)

    return region_handles


def plot_allfreqs_polar(freqs, gains, angles, title, filename,
                        ripple=None,
                        sidelobe=None,
                        transition_width=None,
                        show_regions=False,
                        vlines=None):
    """Polar plot of one weight solution's gain at every frequency, coloured by frequency.

    Parameters
    ----------
    freqs: list of float
        Frequencies in Hz, one per gain pattern.
    gains: list of np.array
        Gain (dB) at each frequency; each array matches 'angles'.
    angles: np.array
        Azimuths in degrees from boresight. A 0..90 grid is mirrored onto the other half.
    title: str
        Title of the plot.
    filename: str
        Name of file to save plot as.
    ripple, sidelobe, transition_width: float
        Constraints the solution was optimized for (dB, dB, degrees); used for the shaded regions.
    show_regions: bool
        If True, shade the ripple, transition width and sidelobe regions (measured from the peak gain
        over all frequencies).
    vlines: tuple of float
        FOV boundaries in degrees, drawn as dashed lines.
    """
    fig, ax = plt.subplots(figsize=(10, 8), subplot_kw={'projection': 'polar'})

    pad = 2
    y_floor = np.floor((np.min(gains) - pad) / 5) * 5
    y_roof = np.ceil((np.max(gains) + pad) / 5) * 5

    angles_rad = np.deg2rad(angles)
    mirror = np.min(angles) == 0  # half-plane grid: mirror onto the other side of boresight
    freqs_mhz = np.asarray(freqs) * 1e-6
    norm = plt.Normalize(freqs_mhz.min(), freqs_mhz.max())
    cmap = plt.cm.viridis
    for f, g in zip(freqs_mhz, gains):
        c = cmap(norm(f))
        r = np.clip(g, y_floor, None)  # keep deep nulls from drawing through the centre
        ax.plot(angles_rad + np.pi/2, r, color=c, linewidth=1)
        if mirror:
            ax.plot(-angles_rad + np.pi/2, r, color=c, linewidth=1)

    _setup_polar_axes(ax, y_floor, y_roof)
    region_handles = _draw_polar_fov_and_regions(
        ax, angles, vlines, y_floor, y_roof, np.max(gains),
        ripple, sidelobe, transition_width,
        show_regions, show_regions, show_regions)

    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, label='Frequency (MHz)',
                 orientation='horizontal', shrink=0.6, pad=-0.2)  # half-plane leaves the axes' lower half empty
    ax.set_title(title, pad=25)
    ax.grid(True)

    extra_artists = []
    if region_handles:
        extra_artists.append(ax.legend(handles=region_handles, loc='upper right', title='Regions'))

    plt.savefig(filename, bbox_inches='tight', bbox_extra_artists=extra_artists, dpi=300)
    plt.close(fig)
