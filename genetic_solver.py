"""Adaptive genetic algorithm for phase-only wide-beam synthesis of a linear array.

Known deviations and bugs relative to the source paper are documented in docs/genetic_solver_review.md.
"""
import copy
import random
import numpy as np
from scipy.constants import speed_of_light as c
import matplotlib.pyplot as plt


class GeneticSolver:
    """Optimize per-antenna phases so the far field meets a passband-ripple / sidelobe mask.

    Based on Boeringer, Werner & Machuga (2005), IEEE TAP 53(1), doi:10.1109/TAP.2004.838800.
    The solver runs in __init__; read results from .weights and .best_penalty.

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
        Population size; must be >= 10 (the tournament sample size).
    element_factor : np.ndarray
        Linear element pattern on `angles`. Required in practice (None raises).
    bad_antennas : list of int, optional
        Non-transmitting antenna indices; any entry makes the problem asymmetric.

    Symmetric mode (|left| == right and no bad antennas): both end antennas are fixed at 0 phase and
    half the phases are mirrored. Otherwise the first working antenna is the 0-phase reference.
    """
    def __init__(self, num_antennas, antenna_spacing, freq, pb_ripple, sb_gain, passband, transition_width, angles,
                 pop_size, element_factor=None, bad_antennas: list = None):
        self._population = pop_size
        self._num_antennas = num_antennas

        self._symmetric = np.isclose(-passband[0], passband[1]) and (bad_antennas is None or len(bad_antennas) == 0)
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
        self._steering_matrix = np.exp(2j * np.pi * freq / c *
                                       np.einsum('i,j->ji', self._antenna_positions, self._sine_space))

        self.element_factor = element_factor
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
        self._mutation_ranges = np.square(np.ones(10) * 1.5) / (1.5 ** 15)
        self._mutation_rates = np.linspace(0.02, 0.2, 10)

        self._crossovers = np.linspace(0, min(4, self._num_weights), 17)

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

        Stops when the penalty reaches 0, or when it improves by less than 1e-4 (relative) over
        1000 iterations. There is no iteration cap.
        """
        members = self.initialize_population()
        member_ff = self.calculate_far_field(members)
        member_penalties = self.penalty(member_ff)

        # Initialize some important variables
        weights = np.ones(self._num_antennas)   # Start it off at uniform, just in case num_iterations = 0
        found = False
        iteration = 0
        num_couples = 20
        num_candidates = 10
        new_population = np.zeros((self._population + 2 * num_couples, self._num_weights))
        new_ff = np.zeros((self._population + 2 * num_couples, self._sine_space.size))
        new_penalties = np.zeros((self._population + 2 * num_couples))
        min_penalties = np.zeros(8)
        while not found:
            new_population[:self._population, :] = members
            new_ff[:self._population, :] = member_ff
            new_penalties[:self._population] = member_penalties
            children = []

            mut_rate, mut_range, cross_rate = self.get_params(iteration)

            for k in range(num_couples):
                # Get the parents (best 2) from a random sampling of the population
                candidates = random.sample(range(self._population), num_candidates)
                idx = np.argmin(member_penalties[candidates])
                madre_idx = candidates[idx]
                candidates.pop(idx)
                idx = np.argmin(member_penalties[candidates])
                padre_idx = candidates[idx]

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
                self.update_params(min_penalties)
                self._cycle_idx += 1
                if self._cycle_idx >= len(self._param_cycle):
                    self._cycle_idx = 0
                min_penalties = np.zeros(8)

            # Found a solution! Exit early.
            if member_penalties[0] == 0:
                found = True

            if iteration % 1000 == 0 and iteration != 0:
                if (self._penalties[iteration - 1000] - self.best_penalty) / self.best_penalty < 1e-4:
                    # Penalty has stagnated - found a local or global minima
                    found = True

            weights = self.complexify_members(members[:1])[0]
            iteration += 1
            if found:
                print("Iteration: {}\tPenalty: {}".format(iteration - 1, member_penalties[0]))
                # plt.plot(self._sine_space, self._upper_bound, label='Upper')
                # plt.plot(self._sine_space, self._lower_bound, label='Lower')
                # plt.plot(self._sine_space, member_ff[0, :], label='Example')
                # # plt.ylim([-6, 3])
                # over_upper = np.argwhere(member_ff[0, :] > self._upper_bound)
                # under_lower = np.argwhere(member_ff[0, :] < self._lower_bound)
                # plt.plot(self._sine_space[over_upper], member_ff[0, over_upper], marker='+',
                #          label='Over')
                # plt.plot(self._sine_space[under_lower], member_ff[0, under_lower], marker='+',
                #          label='Under')
                # plt.legend()
                # plt.show()
        return weights

    def update_params(self, penalties):
        """After each 8-iteration block, step or reverse each GA parameter (paper §III-E, Table I).

        penalties : (8,) best penalty from each iteration of the block.
        """
        # Figure out how to adapt the parameters
        rate_idx = self._param_cycle[self._cycle_idx][0]
        range_idx = self._param_cycle[self._cycle_idx][1]
        cross_idx = self._param_cycle[self._cycle_idx][2]

        rate_0_penalty = np.min(penalties[np.argwhere(self._parameter_orders[:, rate_idx] == 0)])
        rate_1_penalty = np.min(penalties[np.argwhere(self._parameter_orders[:, rate_idx] == 1)])
        range_0_penalty = np.min(penalties[np.argwhere(self._parameter_orders[:, range_idx] == 0)])
        range_1_penalty = np.min(penalties[np.argwhere(self._parameter_orders[:, range_idx] == 1)])
        cross_0_penalty = np.min(penalties[np.argwhere(self._parameter_orders[:, cross_idx] == 0)])
        cross_1_penalty = np.min(penalties[np.argwhere(self._parameter_orders[:, cross_idx] == 1)])

        if rate_0_penalty < rate_1_penalty:
            self._mut_rate_dir *= -1
        else:
            self._mut_rate_idx += self._mut_rate_dir
        if self._mut_rate_idx == self._mutation_rates.size - 1:
            self._mut_rate_dir = -1
        elif self._mut_rate_idx == 0:
            self._mut_rate_dir = 1

        if range_0_penalty < range_1_penalty:
            self._mut_range_dir *= -1
        else:
            self._mut_range_idx += self._mut_range_dir
        if self._mut_range_idx == self._mutation_ranges.size - 1:
            self._mut_range_dir = -1
        elif self._mut_range_idx == 0:
            self._mut_range_dir = 1

        if cross_0_penalty < cross_1_penalty:
            self._cross_dir *= -1
        else:
            self._cross_idx += self._cross_dir
        if self._cross_idx == self._crossovers.size - 1:
            self._cross_dir = -1
        elif self._cross_idx == 0:
            self._cross_dir = 1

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

        num_crossovers may be fractional (rounded up or down at random); mutation_rate is the
        per-gene probability; mutation_range is the full width (radians) of the uniform step.
        """
        # Determine the number of crossover events.
        min_crossovers = np.floor(num_crossovers)
        max_crossovers = np.ceil(num_crossovers)
        prob = num_crossovers - min_crossovers
        num = np.random.uniform(0, 1, 1)
        if num < prob:
            num_crosses = min_crossovers
        else:
            num_crosses = max_crossovers

        # Determine where the crossovers will occur
        locations = sorted(random.sample(range(self._num_weights), int(num_crosses)))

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
            rand_samps = np.random.uniform(0, 1, kid.shape)
            sites = np.argwhere(rand_samps < mutation_rate)
            kid[sites] = kid[sites] + np.random.uniform(-mutation_range/2, mutation_range/2, sites.shape)

        return child1, child2

    def initialize_population(self):
        """Return (pop_size, num_weights) random phases in [0, 2*pi)."""
        return np.random.uniform(0, 1, (self._population, self._num_weights)) * 2 * np.pi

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
        k = 2 * np.pi * self._freq / c

        spatial_grid = k * self._sine_space
        exponents = np.einsum('i,j->ij', self._antenna_positions, spatial_grid)
        v = np.exp(1j * exponents)

        af = np.einsum('ij,jk->ik', weights, v) / len(self._antenna_positions)

        return af

    def penalty(self, ff_pattern):
        """Return (n,) penalties: sum of squared dB excursions above the upper / below the lower mask.

        Side effect: if given a single pattern, it is plotted with plt.show() (debug leftover).
        """
        penalties = np.zeros(ff_pattern.shape[0])
        for i in range(ff_pattern.shape[0]):

            over_upper = np.argwhere(ff_pattern[i, :] > self._upper_bound)
            under_lower = np.argwhere(ff_pattern[i, :] < self._lower_bound)

            if ff_pattern.shape[0] == 1:
                plt.plot(self._sine_space, self._upper_bound, label='Upper')
                plt.plot(self._sine_space, self._lower_bound, label='Lower')
                plt.plot(self._sine_space, ff_pattern[i, :], label='Example')
                plt.plot(self._sine_space[over_upper], ff_pattern[i, over_upper], marker='+', label='Over')
                plt.plot(self._sine_space[under_lower], ff_pattern[i, under_lower], marker='+', label='Under')
                plt.legend()
                plt.show()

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
