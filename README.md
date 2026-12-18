# genetic-array

This is a simple package for computing wide beam patterns for SuperDARN arrays.

## Contents

* `requirements.txt`: Use this to install the necessary deps with `pip install -r requirements.txt`
* `beam_corrections.py`: This script is used to find the necessary receiver beam directions to correct combined tx/rx beam azimuthal discrepancies when transmitting a wide beam.
* `batch_genetic_solver.py`: This is the main script to use for computing the necessary antenna phases for generating a wide beam pattern. Run with the `-h` flag to see the usage.
* `genetic_solver.py`: This contains the solver class which is used under the hood of `batch_genetic_solver.py`. 
* `array_factor.py`: This is a bit of a hodge-podge file containing some utility functions for computing far-field array factors, and numerous other things.
* `plotting.py`: Utility functions and parameters for plotting.
* `reading_nec.py`: A script to take Elevation/Theta output files from 4nec2 and turn them into numpy array files for inclusion in the other scripts.
* `reading_xnec2c.py`: A script to take Elevation/Theta output files from xnec2c and turn them into numpy array files for inclusion in the other scripts.

## Optimization

The goal of the optimization is to find the far-field radiation pattern of the array that fits the most stringent criteria.
The figure below outlines the criteria, namely **passband ripple**, **sidelobe level**, **field of view (FOV) width**, and **transition width**.
`batch_genetic_solver.py` will iterate through various sidelobe levels, passband ripples, and transition widths, generating the best possible far-field patterns for each combination. A `.png` plot is created for each combination, with the results from each trial run displayed.
Note that it may not be possible to perfectly satisfy the criteria. The results are stored in a file `results.hdf5` in the specified directory. 

The top-level groups for this file are the frequencies in kHz that have been optimized for (e.g., `12000`). Within each frequency group, nested sub-groups are organized by parameter combination (`rip{ripple}_sl{sidelobe}_tw{width}`), with the scalar input parameters (`fov_width`, `ripple`, `sidelobe`, and `transition_width`) stored as HDF5 attributes (`attrs`) on each sub-group. Inside each parameter combination sub-group, there are seven datasets (each tagged with `description` and `units` attributes):

* **penalties**: The score that each solution received, with a lower score being better. Score is related to the area of the far-field pattern within the *forbidden* regions. The shape of this array is `[num_trials]`.
* **phases_deg**: The relative phase of each antenna, in degrees. The shape of this array is `[num_trials, num_antennas]`.
* **antenna_mags**: The relative power of each antenna, with maximum 1.0. The shape of this array is `[num_trials, num_antennas]`.
* **complex_phases**: The relative weights (magnitude and phase) of each antenna, as complex numbers. The shape of this array is `[num_trials, num_antennas]`.
* **array_factor**: The far-field directivity of the array, in dB. The shape of this array is `[num_trials, num_points]`, where `num_points` is the number of azimuthal points set by the `--resolution` parameter when the script was invoked.
* **grid**: The azimuthal grid accompanying **array_factor**, in degrees, with shape `[num_points]`.
* **trial_seeds**: The `GeneticSolver` seed of each trial, with shape `[num_trials]`. Passing one as `seed=` (with the same inputs) reproduces that trial.

The file's root attributes record the run's settings: `antenna_pattern`, `freqs_khz` and the sweep lists `ripples`, `sidelobes`, `transition_widths` (in run order), `left_bound`, `right_bound`, `antennas_down`, `num_antennas`, `resolution`, `spacing`, `elevation`, `pattern_colatitude`, `symmetric`, `pop_size`, `num_trials` and `seed`. Together with the pattern file they are everything needed to grade the run (`stats_genetic_array.py`) or repeat it exactly.

Runs are reproducible: pass `--seed INT` to `batch_genetic_solver.py`. Without it a random seed is drawn and printed. Either way it is stored as the `seed` attribute of each frequency group, and rerunning with that seed and the same arguments gives identical results.


![scoring criteria](example_plots/genetic_criteria.png)


## Grading results and tuning re-runs

`stats_genetic_array.py` grades one solution per frequency (the flattest trial that meets its own sidelobe ceiling) against target ripple, sidelobe and transition width:
```bash
python3 stats_genetic_array.py RESULTS.hdf5 [RESULTS_v1.hdf5 ...]
```
Several files (e.g. a re-run `_v1`) are pooled per frequency. Targets default to the tightest values in the files. It prints a summary of how far off each constraint is, the contiguous bands of frequencies that don't conform, and a re-run hint for each band. It also writes `<stem>_stats.csv` (one row per frequency) and `<stem>_stats.png`. Run it with `-h` for the options.

### Why conformity changes with frequency

With the defaults (N = 16 antennas, spacing d = 15.24 m, FOV edge ±25.92°) and u = sin(az):

* **Sidelobe floor above about 13.7 MHz.** With uniform spacing the array factor repeats every λ/d in u. When λ/d < 1 + sin|edge|, a copy of the wide beam enters visible space from endfire, which happens above f_crit = c / (d · (1 + sin|edge|)) ≈ 13.7 MHz. As frequency rises the copy moves toward the FOV: it is visible from about 75° at 14 MHz, 52° at 16 MHz, 41° at 18 MHz and 33° at 20 MHz. Phase-only weights can't remove it; only the element pattern attenuates it. So above f_crit there is a sidelobe floor, and sidelobes appear to grow with frequency.
* **Ripple tends to improve with frequency.** The beamwidth λ/(N·d) shrinks, so more resolution cells fit across the FOV: about 7 at 10 MHz and 14 at 20 MHz.
* **The natural roll-off at the FOV edge is about one beamwidth**, λ / (N·d·cos(edge)) radians: about 7.8° at 10 MHz and 3.9° at 20 MHz.

### Settings ranked by impact (priority: a flatter passband)

| Rank | Setting | When to change it | Effect |
|---|---|---|---|
| 1 | `--side-lobes` | Loosen above ~13.7 MHz (f_crit) | Biggest effect: flatter ripple at high frequencies; sidelobes no worse than the physical floor |
| 2 | `--transition-width` | Match to frequency: ~8° below 12 MHz, 4–5° above | Tight at low frequencies hurts both sidelobes and ripple; loose at high frequencies wastes what the array can do |
| 3 | `--ripple` | Always: a fine list, tightest first (e.g. `1,1.5,2,3`) | Finds the flattest level that works |
| 4 | `--pop-size`, `--num-trials` | Only where few trials reach penalty 0 | Better search, not better physics |
| 5 | `--left-bound`, `--right-bound` | Only if coverage can be traded | Narrowing pushes the repeated beam out |
| 6 | `--resolution` | Rarely | Mostly run time and plot smoothness |
| 7 | (known limitation) | – | The GA's penalty grid is evenly spaced in degrees, which adds to rank 1 |

1. **`--side-lobes`.** The penalty adds up the squared excess over every grid point. If the ceiling can't be reached because of the repeated beam, that region dominates the penalty, and the GA gives up passband flatness to reduce it slightly. Set the ceiling near what the element pattern allows there (e.g. −10 to −12 dB), and run bands above and below f_crit as separate batches.
2. **`--transition-width`.** Use about one beamwidth (see above). Too tight at low frequencies and the GA can't meet the sidelobe ceiling without bending the passband. Too loose at high frequencies and the GA is asked for less than the array can achieve.
3. **`--ripple`.** Each extra value adds one more set of combinations to the run. The solver currently runs every combination (its early stop after a penalty-0 combo is commented out), and the stats script picks the flattest sidelobe-compliant trial whatever the order. Listing the tightest first keeps the flattest result first if that early stop is turned back on.
4. **`--pop-size` / `--num-trials`.** These improve the search, not the physical limits. Raise them (e.g. ×2) only where few trials reach penalty 0; the CSV's `trials_zero / trials_run` shows where.
5. **`--left-bound` / `--right-bound`.** Keeping the repeated beam fully out of visible space needs sin|edge| < λ/d − 1: about ±18° at 15 MHz, and not possible at all once d/λ ≥ 1 (about 19.7 MHz). This is a coverage trade-off, not a tuning knob.
6. **`--resolution`.** Little effect on conformity.
7. **Known limitation.** The GA's penalty grid (`--resolution`) is evenly spaced in degrees, so it packs extra points near endfire, where the repeated beam is. The source paper samples evenly in sin(az). This gives the repeated beam even more weight in the penalty, which adds to rank 1.

### Using it with the stats output

Example (made-up numbers):
* The report shows a ripple problem band at 15.0–17.0 MHz, median 3.5 dB, with sidelobes about 4 dB over a −15 dB target.
* That band is above f_crit, so first loosen `--side-lobes` for it alone, e.g. `--side-lobes=-12,-10`.
* Then use a fine ascending ripple list, `--ripple 1,1.5,2,3`, and match the width to frequency, `--transition-width 4,5`.
* Rerun only 15000:17000:100 into the same output directory, then grade the original and the `_v1` file together.

The printed hints are simple rules. They don't yet account for the sidelobe floor above f_crit, so for bands above about 13.7 MHz apply rank 1 by hand.


## Workflow for generating a wide-beam configuration

The workflow to generate a new wide-beam pattern will go something like this:
1. Get data for the antenna radiation pattern from NEC or xnec2c (I've included a file in the repo with this data for 12 MHz in the npz_files folder, called `antenna_factor_12000khz.npz`)
2. Run the script `batch_genetic_solver.py` with the arguments for your desired wide-beam configuration 
   (I've tried it out with `python3 batch_genetic_solver.py --spacing 12.8016 --left-bound=-40 --right-bound=40 npz_files/antenna_factor_12000khz.npz wallops/ 12000` 
   to generate a beam that covers an 80 degree FOV for the Wallops antenna spacing at 12000 kHz). This script will generate plots 
   of radiation patterns for different scoring criteria in a folder (wallops/ when I ran it), plus an HDF5 file with the results for the best configurations.
   The plots it generates will have all results for each configuration (sidelobe level, ripple, etc.), plotting the
   array factors in the top panel and antenna phases in the bottom panel. Any non-transmitting antennas will be shown
   as hollow circles of zero phase in the bottom panel. An example plot is included below. A plot is also generated that compares
   the "best" array pattern for each configuration, for easy comparison of how the constraints guide the solutions.
   There are options for creating a polar plot as well as showing the regions for user assigned ripple, transition width, and side lobe.
3. Choose your favourite array factors, and copy the relative phases for each antenna into `beam_corrections.py`'s 
   `cached_weights` function, for the frequency you optimized for. You can either provide angles in degrees, or complex phases (if you have dead antennas).
   You can also only supply phases for the left half of the array, if the phases are mirrored, to avoid tedious copying.
4. Run `beam_corrections.py`, which will make two plots:
   * The transmit beam, main array directivity, interferometer array directivity, and the product of the main and interferometer 
     array directivities, all for a single "nominal" receiver beam direction. Essentially, this is just giving you an idea 
     that the peak of each array directivity is not in the direction of the nominal beam.
   * The actual peak beam direction as a function of the nominal beam direction, to show you how far off of nominal the configuration is for different beam directions.
   * The script also spits out the receiver beam directions that should be used in order to produce an actual beam in the 
     desired direction for Wallops beams, assuming 24 beams each 3.24 degrees apart. There are two results, one for the 
     main array and another for the cross-correlations. These results will later need to be manually copied into 
     borealis_postprocessors in order to properly process the antennas_iq data into rawacf data. **NOTE: This does not take
     into account that the receiver beams may be skewed if not all antenna paths are functional, i.e. it assumes that all
     receiver beamforming is nominal.**

![Trial plots](example_plots/Genetic_Solutions_12.000MHz_5.0ripple_-20.0sidelobe_5.0width_16antennas.png)