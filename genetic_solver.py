"""Adaptive genetic algorithm for phase-only wide-beam synthesis of a linear array.

Follows Boeringer, Werner & Machuga (2005): tournament selection, fractional crossover, uniform
mutation (Eq. 7, ranges per Eq. 9), and a supervisor that adapts mutation rate, mutation range and
crossover count every 8 iterations (§III-E, Table I). Runs are reproducible from a seed.
Deliberate deviations: the cost is in dB (not linear magnitude, Eq. 5) and the stop rule differs
(see GeneticSolver.find_weights). The cost is sampled on whatever `angles` grid the caller passes;
batch_genetic_solver.py passes one even in sin θ, as in Eq. 6.
Review notes and status: docs/genetic_solver_review.md.
"""
import copy
import numpy as np
from scipy.constants import speed_of_light as c


class GeneticSolver:
    """Optimize per-antenna phases so the far field meets a passband-ripple / sidelobe mask.

    Based on Boeringer, Werner & Machuga (2005), IEEE TAP 53(1), doi:10.1109/TAP.2004.838800.
    The solver runs in __init__; read results from .weights and .best_penalty. It stops when the
    penalty reaches 0, after max_iterations, or when the penalty stalls (see find_weights).

    Parameters
    ----------
    num_antennas : int
    antenna_spacing : float
        Metres.
    freq : float
        Hz.
    pb_ripple : float
        Allowed passband ripple, dB (positive); lower bound = -pb_ripple in the passband.
    sb_gain : float
        Sidelobe ceiling, dB (negative), outside passband + transition width.
    passband : tuple of float
        (left, right) FOV bounds, degrees CW from boresight.
    transition_width : float
        Unconstrained band outside each passband edge, degrees.
    angles : np.ndarray
        Azimuth grid, degrees. Use 0..90 for symmetric problems (the solver then mirrors phases).
    pop_size : int
        Population size; must be >= num_candidates.
    element_factor : np.ndarray, optional
        Linear element pattern on `angles`. None means isotropic (all ones).
    bad_antennas : list of int, optional
        Non-transmitting antenna indices; any entry makes the problem asymmetric.
    seed : int or np.random.SeedSequence, optional
        Seeds np.random.default_rng, the solver's only source of randomness. The same seed and
        inputs give identical results. None draws fresh entropy (not reproducible).
    max_iterations : int
        Hard cap on GA iterations.
    stall_iterations, stall_tol : int, float
        Stop if the best penalty improved by no more than stall_tol (relative) over the last
        stall_iterations iterations (checked every stall_iterations iterations).
    num_best, num_candidates : int
        Tournament selection (§III-B): each parent is the best of num_best members drawn from the
        best num_candidates.

    Symmetric mode (|left| == right and no bad antennas): both end antennas are fixed at 0 phase and
    half the phases are mirrored. Otherwise the first working antenna is the 0-phase reference.
    """
    def __init__(self, num_antennas, antenna_spacing, freq, pb_ripple, sb_gain, passband, transition_width, angles,
                 pop_size, element_factor=None, bad_antennas: list = None, seed=None,
                 max_iterations=10000, stall_iterations=1000, stall_tol=1e-4,
                 num_best=5, num_candidates=10):
        self._rng = np.random.default_rng(seed)   # the only source of randomness
        bad_antennas = list(bad_antennas or [])
        self._max_iterations = max_iterations
        self._stall_iterations = stall_iterations
        self._stall_tol = stall_tol
        self._num_best = num_best
        self._num_candidates = num_candidates
        self._population = pop_size
        self._num_antennas = num_antennas

        self._symmetric = np.isclose(-passband[0], passband[1]) and len(bad_antennas) == 0
        self._sine_space = np.sin(np.deg2rad(angles))
        if self._symmetric:
            # Fix the end antennas to 0 phase, only use half the antennas
            self._num_weights = int(np.ceil((num_antennas - 2) / 2))
            # self._sine_space = ((2 * np.arange(num_points) / (num_points - 1)) - 1)[num_points//2:]
            self._antenna_mask = np.ones(num_antennas, dtype=bool)
        else:
            # Fix the left-most antenna to 0 phase.
            self._num_weights = num_antennas - len(bad_antennas) - 1
            self._antenna_mask = np.array([not (x in bad_antennas) for x in range(num_antennas)], dtype=bool)
            # self._sine_space = (2 * np.arange(num_points) / (num_points - 1)) - 1

        self._ref_antenna = np.argwhere(self._antenna_mask)[0, 0]
        self._antenna_spacing = antenna_spacing
        self._freq = freq

        pb_lower_bound = -pb_ripple
        sb_upper_bound = sb_gain

        self._antenna_positions = antenna_spacing * (np.arange(self._num_antennas) - (self._num_antennas - 1) / 2)
        # (num_antennas, n_angles) exp(j·k·x·sin θ), built once for array_factor
        self._steering_matrix = np.exp(1j * np.einsum('i,j->ij', self._antenna_positions,
                                                      2 * np.pi * freq / c * self._sine_space))

        self.element_factor = np.ones(angles.size) if element_factor is None else element_factor
        upper_bounds = np.ones(angles.size) * sb_upper_bound
        upper_bounds[np.argwhere(angles > passband[0] - transition_width)] = np.inf
        # upper_bounds[np.argwhere(angles > passband[0])] = pb_upper_bound
        # upper_bounds[np.argwhere(angles > passband[1])] = np.inf
        upper_bounds[np.argwhere(angles > passband[1] + transition_width)] = sb_upper_bound
        self._upper_bound = upper_bounds

        lower_bounds = np.ones(angles.size) * -1 * np.inf
        lower_bounds[np.argwhere(angles > passband[0])] = pb_lower_bound
        lower_bounds[np.argwhere(angles > passband[1])] = -1 * np.inf
        self._lower_bound = lower_bounds

        # These parameters are for diversifying which parameters get alternated for each iteration
        self._parameter_orders = np.array([[0, 0, 0],
                                           [1, 0, 1],
                                           [0, 1, 0],
                                           [1, 1, 1],
                                           [1, 0, 0],
                                           [0, 0, 1],
                                           [1, 1, 0],
                                           [0, 1, 1]])
        self._param_cycle = [[0, 1, 2],
                             [1, 2, 0],
                             [2, 0, 1],
                             [2, 1, 0],
                             [1, 0, 2],
                             [0, 2, 1]]
        self._cycle_idx = 0

        # These parameters define the adaptiveness of the algorithm
        self._mutation_ranges = 1.5 ** np.arange(1, 16) / 1.5 ** 15   # Eq. 9
        self._mutation_rates = np.linspace(0.02, 0.2, 10)

        self._crossovers = np.linspace(0, min(4, self._num_weights - 1), 17)   # §III-C, at most one per cut point

        # Initial parameters, will get changed as the algorithm progresses
        self._mut_rate_idx = self._mutation_rates.size - 1
        self._mut_range_idx = self._mutation_ranges.size - 1
        self._cross_idx = 0

        # 1 for increasing, -1 for decreasing
        self._mut_rate_dir = -1
        self._mut_range_dir = -1
        self._cross_dir = 1

        self._penalties = []
        self._weights = self.find_weights()

    def find_weights(self):
        """Run the GA and return the best complex weights, shape (num_antennas,).

        Stops at the first of: best penalty reaches 0; max_iterations iterations; or, checked every
        stall_iterations iterations, the raw best penalty improved by no more than stall_tol
        (relative) since stall_iterations iterations ago.
        """
        members = self.initialize_population()
        member_ff = self.calculate_far_field(members)
        member_penalties = self.penalty(member_ff)
        order = np.argsort(member_penalties)   # sorted, so the top num_candidates are rows 0..num_candidates-1
        members, member_ff, member_penalties = members[order], member_ff[order], member_penalties[order]

        # Initialize some important variables
        found = False
        iteration = 0
        num_couples = 20
        new_population = np.zeros((self._population + 2 * num_couples, self._num_weights))
        new_ff = np.zeros((self._population + 2 * num_couples, self._sine_space.size))
        new_penalties = np.zeros((self._population + 2 * num_couples))
        min_penalties = np.zeros(8)
        block_start = np.min(member_penalties)
        while not found:
            new_population[:self._population, :] = members
            new_ff[:self._population, :] = member_ff
            new_penalties[:self._population] = member_penalties
            children = []

            mut_rate, mut_range, cross_rate = self.get_params(iteration)

            for k in range(num_couples):
                # §III-B: each parent is the best of num_best drawn from the top num_candidates (rows sorted)
                madre_idx = self._rng.choice(self._num_candidates, self._num_best, replace=False).min()
                padre_idx = self._rng.choice(self._num_candidates, self._num_best, replace=False).min()

                # Make 2 children from those parents
                child1, child2 = self.make_children(members[madre_idx, :], members[padre_idx, :],
                                                    cross_rate, mut_rate, mut_range)
                children += [child1, child2]

            # Evaluate the children
            children_ff = self.calculate_far_field(np.array(children))
            children_penalties = self.penalty(children_ff)
            new_population[self._population:, :] = children
            new_ff[self._population:, :] = children_ff
            new_penalties[self._population:] = children_penalties

            # Only keep the best
            sorted_indices = np.argsort(new_penalties)
            members = new_population[sorted_indices[:self._population], :]
            member_penalties = new_penalties[sorted_indices[:self._population]]
            member_ff = new_ff[sorted_indices[:self._population], :]

            self._penalties.append(member_penalties[0])
            min_penalties[iteration % 8] = member_penalties[0]

            if iteration % 8 == 7:
                self.update_params(min_penalties, block_start)
                block_start = min_penalties[7]
                self._cycle_idx += 1
                if self._cycle_idx >= len(self._param_cycle):
                    self._cycle_idx = 0
                min_penalties = np.zeros(8)

            # Found a solution! Exit early.
            if member_penalties[0] == 0:
                found = True

            if iteration + 1 >= self._max_iterations:
                found = True

            # Stall check on raw penalties (all_penalties is doubled in symmetric mode); old > 0 here.
            if iteration % self._stall_iterations == 0 and iteration != 0:
                old = self._penalties[iteration - self._stall_iterations]
                if old - member_penalties[0] <= self._stall_tol * old:
                    found = True

            iteration += 1
            if found:
                print("Iteration: {}\tPenalty: {}".format(iteration - 1, member_penalties[0]))
        return self.complexify_members(members[:1])[0]

    def update_params(self, penalties, start_penalty):
        """After each 8-iteration block, step or reverse each GA parameter (§III-E, Table I).

        penalties : (8,) best raw penalty after each iteration of the block.
        start_penalty : best raw penalty just before the block.
        A parameter steps to its tested neighbour if the iterations that used the neighbour (choice 1)
        improved the cost more, and by a positive amount; otherwise its direction reverses.
        """
        log_cost = np.log10(np.concatenate(([start_penalty], penalties)) + 1e-12)
        improvement = log_cost[:-1] - log_cost[1:]   # per iteration, in decades of cost
        rate_col, range_col, cross_col = self._param_cycle[self._cycle_idx]
        self._mut_rate_idx, self._mut_rate_dir = self._adapt(
            improvement, rate_col, self._mut_rate_idx, self._mut_rate_dir, self._mutation_rates.size)
        self._mut_range_idx, self._mut_range_dir = self._adapt(
            improvement, range_col, self._mut_range_idx, self._mut_range_dir, self._mutation_ranges.size)
        self._cross_idx, self._cross_dir = self._adapt(
            improvement, cross_col, self._cross_idx, self._cross_dir, self._crossovers.size)

    def _adapt(self, improvement, column, idx, direction, size):
        """Return the new (index, direction) of one parameter tested in Table I column `column`."""
        choice = self._parameter_orders[:, column]
        gain_1 = np.sum(improvement[choice == 1])
        if gain_1 > np.sum(improvement[choice == 0]) and gain_1 > 0:
            idx += direction
        else:
            direction *= -1
        if idx == size - 1:
            direction = -1
        elif idx == 0:
            direction = 1
        return idx, direction

    def get_params(self, iteration):
        """Return (mutation rate, mutation range, number of crossovers) under test this iteration."""
        # These will be either 0 or 1 - 0 for current parameter, 1 for comparison parameter
        rate_choice = self._parameter_orders[iteration % 8, self._param_cycle[self._cycle_idx][0]]
        range_choice = self._parameter_orders[iteration % 8, self._param_cycle[self._cycle_idx][1]]
        over_choice = self._parameter_orders[iteration % 8, self._param_cycle[self._cycle_idx][2]]

        mut_rate = self._mutation_rates[self._mut_rate_idx + rate_choice * self._mut_rate_dir]
        mut_range = self._mutation_ranges[self._mut_range_idx + range_choice * self._mut_range_dir]
        cross_rate = self._crossovers[self._cross_idx + over_choice * self._cross_dir]

        return mut_rate, mut_range, cross_rate

    def make_children(self, parent1, parent2, num_crossovers, mutation_rate, mutation_range):
        """Return two children from crossover of parent1/parent2 followed by uniform mutation.

        num_crossovers may be fractional (see round_crossovers); mutation_rate is the
        per-gene probability; mutation_range r (fraction of 2π) gives a uniform step on ±r·π.
        """
        num_crosses = self.round_crossovers(num_crossovers)

        # Cut points 1..num_weights-1: a cut at 0 just swaps the parents.
        locations = sorted(self._rng.choice(np.arange(1, self._num_weights), num_crosses, replace=False))

        # Make the children
        child1 = copy.deepcopy(parent1)
        child2 = copy.deepcopy(parent2)
        for i, loc in enumerate(locations):
            if i % 2 == 0:
                child1[loc:] = parent2[loc:]
                child2[loc:] = parent1[loc:]
            else:
                child1[loc:] = parent1[loc:]
                child2[loc:] = parent2[loc:]

        # Mutations
        for kid in [child1, child2]:
            rand_samps = self._rng.random(kid.shape)
            sites = np.argwhere(rand_samps < mutation_rate)
            kid[sites] = kid[sites] + self._rng.uniform(-mutation_range * np.pi, mutation_range * np.pi,
                                                        sites.shape)   # Eq. 7: ±r·(2π)/2

        return child1, child2

    def round_crossovers(self, num_crossovers):
        """Round a fractional crossover count up with probability equal to its fractional part (§III-C)."""
        low = np.floor(num_crossovers)
        return int(low) + int(self._rng.random() < num_crossovers - low)

    def initialize_population(self):
        """Return (pop_size, num_weights) random phases in [0, 2*pi)."""
        return self._rng.uniform(0, 2 * np.pi, (self._population, self._num_weights))

    def complexify_members(self, members):
        """Map (n, num_weights) phases (rad) to (n, num_antennas) complex weights.

        Symmetric: end antennas = 1, phases mirrored. Asymmetric: reference antenna = 1, bad antennas = 0.
        """
        if self._symmetric:
            complex_members = np.ones((members.shape[0], self._num_antennas), dtype=np.complex64)
            complex_members[:, 1:self._num_weights + 1] = np.exp(1j * members)
            complex_members[:, self._num_weights + 1:-1] = np.fliplr(np.exp(1j * members))
        else:
            complex_members = np.zeros((members.shape[0], self._num_antennas), dtype=np.complex64)
            tx_indices = np.argwhere(self._antenna_mask)[:, 0].tolist()
            tx_indices.remove(self._ref_antenna)
            tx_indices = np.array(tx_indices)
            complex_members[:, tx_indices] = np.exp(1j * members)
            complex_members[:, self._ref_antenna] = 1.0 + 0.0j  # reference antenna
        return complex_members

    def calculate_far_field(self, members):
        """Return (n, n_angles) far field in dB (array factor x element factor), each row peaking at 0 dB."""
        complex_members = self.complexify_members(members)
        ff = self.array_factor(complex_members) * self.element_factor
        scale = 1 / np.max(np.abs(ff), axis=1)    # Normalize so that max amplitude is 1 in each far field pattern
        ff = np.einsum('i,ij->ij', scale, ff)
        return 20 * np.log10(np.abs(ff))

    def array_factor(self, weights):
        """Return the complex (linear) array factor, shape (n, n_angles), for (n, num_antennas) weights."""
        return np.einsum('ij,jk->ik', weights, self._steering_matrix) / len(self._antenna_positions)

    def penalty(self, ff_pattern):
        """Return (n,) penalties: sum of squared dB excursions above the upper / below the lower mask.

        Deliberate deviation from Eq. 5: excursions are in dB (not linear magnitude). The sum runs
        over `angles`, as given by the caller.
        """
        penalties = np.zeros(ff_pattern.shape[0])
        for i in range(ff_pattern.shape[0]):

            over_upper = np.argwhere(ff_pattern[i, :] > self._upper_bound)
            under_lower = np.argwhere(ff_pattern[i, :] < self._lower_bound)

            over_penalty = np.sum(np.square(ff_pattern[i, over_upper] - self._upper_bound[over_upper]))
            under_penalty = np.sum(np.square(self._lower_bound[under_lower] - ff_pattern[i, under_lower]))
            penalties[i] = over_penalty + under_penalty
        return penalties

    @property
    def weights(self):
        """Best complex weights, shape (num_antennas,)."""
        return self._weights

    @property
    def best_penalty(self):
        """Final best penalty (0 = mask fully met)."""
        return self.all_penalties[-1]

    @property
    def all_penalties(self):
        """Best penalty per iteration; doubled in symmetric mode to approximate the full -90..90 grid."""
        penalties = self._penalties
        if self._symmetric:
            penalties = [2.0 * x for x in penalties]
        return penalties
