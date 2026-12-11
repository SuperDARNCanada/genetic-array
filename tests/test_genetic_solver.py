"""Unit tests for GeneticSolver: seeding, Eq. 9 ranges, crossover rounding, supervisor, penalty."""
import numpy as np
import pytest

from genetic_solver import GeneticSolver

ANGLES = np.arange(0, 90, 1.0)
FLAT = np.ones(ANGLES.size)


def solver(seed=0, max_iterations=50, **kw):
    """Tiny symmetric 16-antenna run on a mask (ripple 5 dB, sidelobe -14 dB) it won't finish in 50 iterations."""
    args = dict(num_antennas=16, antenna_spacing=15.24, freq=10.5e6, pb_ripple=5, sb_gain=-14,
                passband=(-25.92, 25.92), transition_width=5, angles=ANGLES, pop_size=20,
                element_factor=FLAT, seed=seed, max_iterations=max_iterations)
    args.update(kw)
    return GeneticSolver(**args)


def test_same_seed_reproduces_and_different_seeds_differ():
    a, b, c = solver(1), solver(1), solver(2)
    assert np.array_equal(a.weights, b.weights)
    assert a.all_penalties == b.all_penalties
    assert not np.array_equal(a.weights, c.weights)


def test_mutation_ranges_match_eq9():
    r = solver(max_iterations=1)._mutation_ranges
    assert r.size == 15
    assert r[0] == pytest.approx(1.5 / 1.5 ** 15)
    assert r[0] == pytest.approx(0.0034, abs=5e-5)
    assert r[-1] == 1.0


def test_crossover_rounds_up_with_fractional_probability():
    g = solver(max_iterations=1, seed=3)
    draws = np.array([g.round_crossovers(2.25) for _ in range(20000)])
    assert set(draws) == {2, 3}
    assert np.mean(draws == 3) == pytest.approx(0.25, abs=0.015)
    assert g.round_crossovers(3.0) == 3


def block(column, improves_on):
    """Eight best penalties for a Table I column: halve on iterations where improves_on(choice), else flat."""
    p, out = 100.0, []
    for choice in column:
        p = p / 2 if improves_on(choice) else p
        out.append(p)
    return np.array(out)


@pytest.mark.parametrize("improves_on, expected", [
    (lambda c: c == 1, (4, -1)),    # choice 1 improved more -> step to it
    (lambda c: c == 0, (5, 1)),     # choice 0 improved more -> reverse
    (lambda c: False, (5, 1)),      # no improvement -> reverse
])
def test_update_params_steps_or_reverses(improves_on, expected):
    g = solver(max_iterations=1)
    g._cycle_idx = 0
    rate_column = g._parameter_orders[:, g._param_cycle[0][0]]
    g._mut_rate_idx, g._mut_rate_dir = 5, -1
    g.update_params(block(rate_column, improves_on), 100.0)
    assert (g._mut_rate_idx, g._mut_rate_dir) == expected


def test_penalty_matches_reference_loop():
    g = solver(max_iterations=1)
    ff = np.random.default_rng(0).uniform(-40, 10, (30, ANGLES.size))
    expected = []
    for row in ff:
        over = sum((v - u) ** 2 for v, u in zip(row, g._upper_bound) if v > u)
        under = sum((lo - v) ** 2 for v, lo in zip(row, g._lower_bound) if v < lo)
        expected.append(over + under)
    np.testing.assert_allclose(g.penalty(ff), expected, rtol=1e-12)


def test_none_defaults_for_asymmetric_fov():
    g = GeneticSolver(16, 15.24, 10.5e6, 5, -14, (-30, 20), 5, np.arange(-90, 90, 1.0), 20,
                      element_factor=None, bad_antennas=None, seed=0, max_iterations=5)
    assert g.weights.shape == (16,)
    assert np.isfinite(g.best_penalty)
