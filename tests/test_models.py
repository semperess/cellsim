"""Tests for ``cellsim.models``: Life, elementary CA, SIR grid and Schelling."""

from math import comb

import numpy as np
import pytest

from cellsim import ElementaryCA, GameOfLife, Schelling, SIRGrid, Simulation


# ----------------------------------------------------------------------
# GameOfLife: known behaviour
# ----------------------------------------------------------------------
class TestGameOfLifePatterns:
    def test_is_a_simulation(self):
        assert isinstance(GameOfLife((5, 5), seed=0), Simulation)

    @pytest.mark.parametrize("boundary", ["wrap", "fixed"])
    def test_blinker_has_period_2(self, boundary):
        sim = GameOfLife.from_pattern("blinker", (7, 7), boundary=boundary)
        initial = sim.state
        sim.step()
        after_one = sim.state
        assert not np.array_equal(after_one, initial)
        # Horizontal bar becomes the vertical bar through the same centre.
        assert after_one.sum() == 3
        np.testing.assert_array_equal(after_one, initial.T)
        sim.step()
        np.testing.assert_array_equal(sim.state, initial)

    @pytest.mark.parametrize("boundary", ["wrap", "fixed"])
    def test_glider_moves_one_cell_diagonally_in_4_steps(self, boundary):
        sim = GameOfLife.from_pattern("glider", (12, 12), boundary=boundary)
        initial = sim.state
        sim.step(4)
        np.testing.assert_array_equal(sim.state, np.roll(initial, (1, 1), (0, 1)))
        sim.step(4)
        np.testing.assert_array_equal(sim.state, np.roll(initial, (2, 2), (0, 1)))

    def test_glider_keeps_five_live_cells(self):
        sim = GameOfLife.from_pattern("glider", (12, 12))
        for _ in sim.run(20):
            assert sim.metrics()["alive"] == 5.0

    def test_pulsar_has_period_3(self):
        sim = GameOfLife.from_pattern("pulsar", (21, 21))
        initial = sim.state
        sim.step()
        assert not np.array_equal(sim.state, initial)
        sim.step(2)
        np.testing.assert_array_equal(sim.state, initial)

    def test_block_is_a_still_life(self):
        sim = GameOfLife((6, 6), density=0.0)
        sim._state[2:4, 2:4] = 1
        before = sim.state
        sim.step(3)
        np.testing.assert_array_equal(sim.state, before)

    def test_wrap_and_fixed_boundaries_differ(self):
        # On a 3x3 torus every cell neighbours all the others.
        wrap = GameOfLife.from_pattern("blinker", (3, 3), boundary="wrap")
        fixed = GameOfLife.from_pattern("blinker", (3, 3), boundary="fixed")
        wrap.step()
        fixed.step()
        assert wrap.metrics()["alive"] == 9.0
        assert fixed.metrics()["alive"] == 3.0

    def test_glider_survives_on_torus_but_not_on_fixed_grid(self):
        wrap = GameOfLife.from_pattern("glider", (8, 8), boundary="wrap")
        fixed = GameOfLife.from_pattern("glider", (8, 8), boundary="fixed")
        wrap.step(80)
        fixed.step(80)
        assert wrap.metrics()["alive"] == 5.0
        assert fixed.metrics()["alive"] != 5.0


class TestGameOfLifeRules:
    def test_default_rule_is_conway(self):
        assert GameOfLife((5, 5)).rule == "B3/S23"

    def test_rule_is_normalised(self):
        assert GameOfLife((5, 5), rule="b32/s32").rule == "B23/S23"

    def test_rule_with_no_birth_and_no_survival_kills_everything(self):
        sim = GameOfLife((8, 8), density=0.7, rule="B/S", seed=1)
        sim.step()
        assert sim.metrics()["alive"] == 0.0

    def test_rule_that_keeps_and_creates_everything(self):
        sim = GameOfLife(
            (8, 8), density=0.3, rule="B012345678/S012345678", seed=1
        )
        sim.step()
        assert sim.metrics()["alive"] == 64.0

    def test_custom_rule_highlife_birth_on_six(self):
        # A dead centre cell with exactly six live neighbours is born only
        # under B36, not under Conway's B3.
        outcomes = {}
        for rule in ("B3/S23", "B36/S23"):
            sim = GameOfLife((5, 5), density=0.0, rule=rule, boundary="fixed")
            for row, col in [(1, 1), (1, 2), (1, 3), (2, 1), (2, 3), (3, 2)]:
                sim._state[row, col] = 1
            sim.step()
            outcomes[rule] = int(sim.state[2, 2])
        assert outcomes == {"B3/S23": 0, "B36/S23": 1}

    def test_density_extremes(self):
        assert GameOfLife((6, 6), density=0.0, seed=0).metrics()["alive"] == 0.0
        assert GameOfLife((6, 6), density=1.0, seed=0).metrics()["alive"] == 36.0

    def test_density_is_roughly_respected(self):
        sim = GameOfLife((100, 100), density=0.3, seed=0)
        assert 0.25 < sim.metrics()["density"] < 0.35


class TestGameOfLifeMetricsAndFactory:
    def test_metrics(self):
        sim = GameOfLife.from_pattern("glider", (10, 10))
        assert sim.metrics() == {"alive": 5.0, "density": 0.05}

    def test_history_records_metrics_each_step(self):
        sim = GameOfLife((10, 10), density=0.4, seed=3)
        sim.step(4)
        assert len(sim.history) == 4
        assert set(sim.history[0]) == {"alive", "density"}

    def test_pattern_is_centred(self):
        sim = GameOfLife.from_pattern("blinker", (5, 5))
        assert sim.state[2].tolist() == [0, 1, 1, 1, 0]

    def test_reset_returns_to_the_pattern(self):
        sim = GameOfLife.from_pattern("glider", (12, 12))
        initial = sim.state
        sim.step(7)
        sim.reset()
        np.testing.assert_array_equal(sim.state, initial)
        assert sim.step_count == 0

    def test_builtin_patterns_do_not_get_modified(self):
        sim = GameOfLife.from_pattern("glider", (10, 10))
        sim.step(3)
        again = GameOfLife.from_pattern("glider", (10, 10))
        assert again.metrics()["alive"] == 5.0

    def test_state_dtype_is_small_int(self):
        assert GameOfLife((4, 4), seed=0).state.dtype == np.uint8


# ----------------------------------------------------------------------
# GameOfLife: explicit initial_state
# ----------------------------------------------------------------------
HAND_DRAWN = [
    [0, 0, 0, 0, 0],
    [0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0],
    [0, 0, 0, 0, 0],
]


class TestGameOfLifeInitialState:
    @pytest.mark.parametrize("make", [list, np.array])
    def test_given_state_is_the_starting_state(self, make):
        sim = GameOfLife((5, 5), initial_state=make(HAND_DRAWN))
        assert np.array_equal(sim.state, np.array(HAND_DRAWN))
        assert sim.step_count == 0
        assert sim.metrics()["alive"] == 3.0

    def test_density_and_seed_are_ignored(self):
        a = GameOfLife((5, 5), density=1.0, initial_state=HAND_DRAWN, seed=1)
        b = GameOfLife((5, 5), density=0.0, initial_state=HAND_DRAWN, seed=2)
        assert np.array_equal(a.state, b.state)
        assert a.state.sum() == 3

    def test_state_evolves_from_given_grid(self):
        sim = GameOfLife((5, 5), initial_state=HAND_DRAWN)
        sim.step()  # a vertical blinker becomes horizontal
        assert sim.state[2].tolist() == [0, 1, 1, 1, 0]

    def test_bool_and_float_grids_are_accepted(self):
        grid = np.array(HAND_DRAWN)
        for variant in (grid.astype(bool), grid.astype(float)):
            sim = GameOfLife((5, 5), initial_state=variant)
            assert sim.state.dtype == np.uint8
            assert np.array_equal(sim.state, grid)

    def test_reset_restores_given_state(self):
        sim = GameOfLife((5, 5), initial_state=HAND_DRAWN)
        sim.step(3)
        sim.reset()
        assert np.array_equal(sim.state, np.array(HAND_DRAWN))
        assert sim.step_count == 0
        assert sim.history == []

    def test_reset_ignores_later_changes_to_the_argument(self):
        grid = np.array(HAND_DRAWN)
        sim = GameOfLife((5, 5), initial_state=grid)
        grid[:] = 0
        sim.step()
        sim.reset()
        assert sim.state.sum() == 3

    def test_wrong_shape_raises_value_error(self):
        for bad in (np.zeros((4, 5)), np.zeros((5, 5, 1)), np.zeros(25), [[0, 1]]):
            with pytest.raises(ValueError, match="initial_state.*shape"):
                GameOfLife((5, 5), initial_state=bad)

    def test_ragged_list_raises_value_error(self):
        with pytest.raises(ValueError, match="initial_state"):
            GameOfLife((2, 2), initial_state=[[0, 1], [1]])

    @pytest.mark.parametrize("bad", [2, -1, 0.5, np.nan])
    def test_values_other_than_0_and_1_raise_value_error(self, bad):
        grid = np.zeros((5, 5))
        grid[2, 2] = bad
        with pytest.raises(ValueError, match="initial_state.*0 and 1"):
            GameOfLife((5, 5), initial_state=grid)

    @pytest.mark.parametrize(
        "bad", ["01010", 5, 1.0, ((0, 1), (1, 0)), [["a", "b"], ["c", "d"]],
                [[None, 1], [0, 1]]]
    )
    def test_wrong_type_raises_type_error(self, bad):
        with pytest.raises(TypeError, match="initial_state"):
            GameOfLife((2, 2), initial_state=bad)

    def test_default_behaviour_unchanged(self):
        a = GameOfLife((8, 8), density=0.4, seed=5)
        b = GameOfLife((8, 8), density=0.4, seed=5, initial_state=None)
        assert np.array_equal(a.state, b.state)


# ----------------------------------------------------------------------
# GameOfLife: reproducibility
# ----------------------------------------------------------------------
class TestGameOfLifeReproducibility:
    def test_same_seed_gives_identical_history(self):
        a = GameOfLife((20, 20), density=0.35, seed=42)
        b = GameOfLife((20, 20), density=0.35, seed=42)
        a.step(15)
        b.step(15)
        assert a.history == b.history
        np.testing.assert_array_equal(a.state, b.state)

    def test_different_seeds_give_different_histories(self):
        a = GameOfLife((20, 20), density=0.35, seed=1)
        b = GameOfLife((20, 20), density=0.35, seed=2)
        a.step(10)
        b.step(10)
        assert a.history != b.history

    def test_reset_reproduces_the_history(self):
        sim = GameOfLife((20, 20), seed=7)
        sim.step(10)
        first = sim.history
        sim.reset()
        sim.step(10)
        assert sim.history == first


# ----------------------------------------------------------------------
# GameOfLife: validation
# ----------------------------------------------------------------------
class TestGameOfLifeValidation:
    @pytest.mark.parametrize("bad", [[5, 5], 5, "55", None])
    def test_shape_type_error(self, bad):
        with pytest.raises(TypeError, match="shape"):
            GameOfLife(bad)

    @pytest.mark.parametrize("bad", [(0, 5), (5, -1), (5,), (2, 3, 4), ()])
    def test_shape_value_error(self, bad):
        with pytest.raises(ValueError, match="shape"):
            GameOfLife(bad)

    @pytest.mark.parametrize("bad", ["0.5", None, True])
    def test_density_type_error(self, bad):
        with pytest.raises(TypeError, match="density"):
            GameOfLife((5, 5), density=bad)

    @pytest.mark.parametrize("bad", [-0.1, 1.1, float("nan")])
    def test_density_value_error(self, bad):
        with pytest.raises(ValueError, match="density"):
            GameOfLife((5, 5), density=bad)

    @pytest.mark.parametrize("bad", [323, None, 3.5, ["B3", "S23"]])
    def test_rule_type_error(self, bad):
        with pytest.raises(TypeError, match="rule"):
            GameOfLife((5, 5), rule=bad)

    @pytest.mark.parametrize(
        "bad", ["", "B3S23", "3/23", "B9/S2", "B3/S2x", "B3/S23/", "S23/B3", "B3/"]
    )
    def test_rule_value_error(self, bad):
        with pytest.raises(ValueError, match="rule"):
            GameOfLife((5, 5), rule=bad)

    def test_boundary_errors(self):
        with pytest.raises(ValueError, match="boundary"):
            GameOfLife((5, 5), boundary="torus")
        with pytest.raises(TypeError, match="boundary"):
            GameOfLife((5, 5), boundary=1)

    def test_seed_errors(self):
        with pytest.raises(TypeError, match="seed"):
            GameOfLife((5, 5), seed=1.5)
        with pytest.raises(ValueError, match="seed"):
            GameOfLife((5, 5), seed=-1)

    def test_from_pattern_unknown_name(self):
        with pytest.raises(ValueError, match="name"):
            GameOfLife.from_pattern("spaceship", (10, 10))

    def test_from_pattern_wrong_name_type(self):
        with pytest.raises(TypeError, match="name"):
            GameOfLife.from_pattern(3, (10, 10))

    def test_from_pattern_shape_errors(self):
        with pytest.raises(TypeError, match="shape"):
            GameOfLife.from_pattern("glider", [10, 10])
        with pytest.raises(ValueError, match="shape"):
            GameOfLife.from_pattern("glider", (10,))
        with pytest.raises(ValueError, match="too small"):
            GameOfLife.from_pattern("pulsar", (10, 10))

    def test_from_pattern_validates_rule_and_boundary(self):
        with pytest.raises(ValueError, match="rule"):
            GameOfLife.from_pattern("glider", (10, 10), rule="nonsense")
        with pytest.raises(ValueError, match="boundary"):
            GameOfLife.from_pattern("glider", (10, 10), boundary="torus")


# ----------------------------------------------------------------------
# ElementaryCA
# ----------------------------------------------------------------------
def pascal_mod2(steps, width):
    """Expected rule-90 evolution: Pascal's triangle modulo 2."""
    expected = np.zeros((steps + 1, width), dtype=np.uint8)
    centre = width // 2
    for t in range(steps + 1):
        for j in range(t + 1):
            expected[t, centre - t + 2 * j] = comb(t, j) % 2
    return expected


class TestElementaryCA:
    def test_is_a_simulation(self):
        assert isinstance(ElementaryCA(11), Simulation)

    def test_starts_from_a_single_centre_cell(self):
        ca = ElementaryCA(9)
        assert ca.state.tolist() == [0, 0, 0, 0, 1, 0, 0, 0, 0]

    def test_rule_90_gives_sierpinski_pattern(self):
        steps = 32
        width = 2 * steps + 1
        ca = ElementaryCA(width, rule=90, steps=steps)
        np.testing.assert_array_equal(ca.rows, pascal_mod2(steps, width))

    def test_rule_90_row_lengths_and_symmetry(self):
        ca = ElementaryCA(41, rule=90, steps=20)
        rows = ca.rows
        np.testing.assert_array_equal(rows, rows[:, ::-1])

    def test_rule_30_first_rows(self):
        ca = ElementaryCA(11, rule=30, steps=2)
        rows = ca.rows
        assert rows[1].tolist() == [0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0]
        assert rows[2].tolist() == [0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0]

    def test_rule_110_first_rows(self):
        ca = ElementaryCA(9, rule=110, steps=2)
        assert ca.rows[1].tolist() == [0, 0, 0, 1, 1, 0, 0, 0, 0]
        assert ca.rows[2].tolist() == [0, 0, 1, 1, 1, 0, 0, 0, 0]

    def test_rule_0_kills_everything(self):
        ca = ElementaryCA(9, rule=0)
        ca.step()
        assert ca.metrics()["alive"] == 0.0

    def test_rule_255_fills_everything(self):
        ca = ElementaryCA(9, rule=255)
        ca.step()
        assert ca.metrics()["alive"] == 9.0

    def test_rule_204_is_the_identity(self):
        ca = ElementaryCA(9, rule=204, steps=5)
        assert (ca.rows == ca.rows[0]).all()

    def test_all_rows_are_kept(self):
        ca = ElementaryCA(15, rule=30)
        ca.step(6)
        assert ca.rows.shape == (7, 15)
        np.testing.assert_array_equal(ca.rows[-1], ca.state)

    def test_steps_argument_precomputes_rows(self):
        ca = ElementaryCA(21, rule=30, steps=10)
        assert ca.rows.shape == (11, 21)
        assert ca.step_count == 10 and len(ca.history) == 10

    def test_steps_none_and_zero_compute_nothing(self):
        assert ElementaryCA(9).rows.shape == (1, 9)
        assert ElementaryCA(9, steps=0).rows.shape == (1, 9)

    def test_rows_returns_a_copy(self):
        ca = ElementaryCA(9, steps=3)
        ca.rows[:] = 9
        assert ca.rows.max() == 1

    def test_metrics_and_history(self):
        ca = ElementaryCA(9, rule=90, steps=3)
        assert ca.metrics() == {"alive": 4.0}
        assert [entry["alive"] for entry in ca.history] == [2.0, 2.0, 4.0]

    def test_reset_returns_to_first_row(self):
        ca = ElementaryCA(15, rule=30, steps=5)
        first = ca.rows[0].copy()
        ca.reset()
        assert ca.rows.shape == (1, 15) and ca.step_count == 0
        np.testing.assert_array_equal(ca.state, first)
        ca.step(5)
        assert ca.rows.shape == (6, 15)

    def test_same_seed_gives_identical_history(self):
        a = ElementaryCA(31, rule=30, steps=20, seed=5)
        b = ElementaryCA(31, rule=30, steps=20, seed=5)
        assert a.history == b.history
        np.testing.assert_array_equal(a.rows, b.rows)

    def test_width_one_does_not_crash(self):
        ca = ElementaryCA(1, rule=30)
        ca.step(3)
        assert ca.rows.shape == (4, 1)

    def test_run_generator_works(self):
        ca = ElementaryCA(9, rule=90)
        frames = list(ca.run(3))
        assert len(frames) == 3 and ca.rows.shape == (4, 9)


class TestElementaryCAValidation:
    @pytest.mark.parametrize("bad", [5.0, "5", None, True, (5,)])
    def test_width_type_error(self, bad):
        with pytest.raises(TypeError, match="width"):
            ElementaryCA(bad)

    @pytest.mark.parametrize("bad", [0, -4])
    def test_width_value_error(self, bad):
        with pytest.raises(ValueError, match="width"):
            ElementaryCA(bad)

    @pytest.mark.parametrize("bad", [30.0, "30", None, True])
    def test_rule_type_error(self, bad):
        with pytest.raises(TypeError, match="rule"):
            ElementaryCA(9, rule=bad)

    @pytest.mark.parametrize("bad", [-1, 256, 1000])
    def test_rule_value_error(self, bad):
        with pytest.raises(ValueError, match="rule"):
            ElementaryCA(9, rule=bad)

    @pytest.mark.parametrize("good", [0, 30, 90, 110, 255])
    def test_valid_rules(self, good):
        assert ElementaryCA(9, rule=good).rule == good

    @pytest.mark.parametrize("bad", [1.5, "3", True])
    def test_steps_type_error(self, bad):
        with pytest.raises(TypeError, match="steps"):
            ElementaryCA(9, steps=bad)

    def test_steps_value_error(self):
        with pytest.raises(ValueError, match="steps"):
            ElementaryCA(9, steps=-1)

    def test_seed_errors(self):
        with pytest.raises(TypeError, match="seed"):
            ElementaryCA(9, seed="x")
        with pytest.raises(ValueError, match="seed"):
            ElementaryCA(9, seed=-3)


# ----------------------------------------------------------------------
# SIRGrid
# ----------------------------------------------------------------------
class TestSIRGrid:
    def test_is_a_simulation(self):
        assert isinstance(SIRGrid((5, 5), beta=0.1, gamma=0.1, seed=0), Simulation)

    def test_initial_state(self):
        sim = SIRGrid((50, 50), beta=0.3, gamma=0.1, initial_infected=0.05, seed=1)
        metrics = sim.metrics()
        assert metrics["R"] == 0.0
        assert 0.02 < metrics["I"] / 2500 < 0.08
        assert set(np.unique(sim.state)) <= {0, 1}

    def test_at_least_one_infected_when_initial_fraction_is_positive(self):
        for seed in range(20):
            sim = SIRGrid(
                (5, 5), beta=0.1, gamma=0.1, initial_infected=0.001, seed=seed
            )
            assert sim.metrics()["I"] >= 1.0

    def test_no_infected_when_initial_fraction_is_zero(self):
        sim = SIRGrid((5, 5), beta=0.9, gamma=0.1, initial_infected=0.0)
        sim.step(5)
        assert sim.metrics() == {"S": 25.0, "I": 0.0, "R": 0.0}

    @pytest.mark.parametrize(
        "beta, gamma", [(0.3, 0.1), (0.9, 0.5), (1.0, 0.0), (0.0, 1.0), (0.5, 0.5)]
    )
    def test_s_plus_i_plus_r_equals_number_of_cells(self, beta, gamma):
        sim = SIRGrid((15, 12), beta=beta, gamma=gamma, initial_infected=0.1, seed=4)
        for _ in sim.run(30):
            metrics = sim.metrics()
            assert metrics["S"] + metrics["I"] + metrics["R"] == 15 * 12
        for entry in sim.history:
            assert entry["S"] + entry["I"] + entry["R"] == 15 * 12

    def test_beta_zero_never_infects_new_cells(self):
        sim = SIRGrid((30, 30), beta=0.0, gamma=0.2, initial_infected=0.1, seed=2)
        susceptible_at_start = sim.metrics()["S"]
        infected_at_start = sim.metrics()["I"]
        sim.step(40)
        for entry in sim.history:
            assert entry["S"] == susceptible_at_start
            assert entry["I"] <= infected_at_start
        assert sim.history[-1]["I"] == 0.0 or sim.history[-1]["R"] > 0

    def test_gamma_one_recovers_all_infected_in_one_step(self):
        sim = SIRGrid((20, 20), beta=0.5, gamma=1.0, initial_infected=0.1, seed=3)
        before = sim.state
        sim.step()
        assert (sim.state[before == 1] == 2).all()
        assert sim.metrics()["R"] == float((before == 1).sum())

    def test_gamma_one_and_beta_zero_leaves_no_infected(self):
        sim = SIRGrid((20, 20), beta=0.0, gamma=1.0, initial_infected=0.2, seed=3)
        sim.step()
        assert sim.metrics()["I"] == 0.0

    def test_gamma_zero_never_recovers(self):
        sim = SIRGrid((20, 20), beta=0.4, gamma=0.0, initial_infected=0.05, seed=3)
        sim.step(20)
        assert all(entry["R"] == 0.0 for entry in sim.history)

    def test_compartments_only_move_forward(self):
        sim = SIRGrid((20, 20), beta=0.4, gamma=0.2, initial_infected=0.05, seed=5)
        previous = sim.state
        for _ in range(25):
            sim.step()
            current = sim.state
            assert (current >= previous).all()
            assert set(np.unique(current)) <= {0, 1, 2}
            previous = current

    def test_beta_one_spreads_through_the_moore_neighbourhood(self):
        sim = SIRGrid((11, 11), beta=1.0, gamma=0.0, initial_infected=0.0)
        sim._state[5, 5] = 1
        sim.step()
        expected = np.zeros((11, 11), dtype=np.uint8)
        expected[4:7, 4:7] = 1
        np.testing.assert_array_equal(sim.state, expected)

    def test_beta_one_eventually_infects_the_whole_grid(self):
        sim = SIRGrid((10, 10), beta=1.0, gamma=0.0, initial_infected=0.01, seed=8)
        sim.step(15)
        assert sim.metrics()["I"] == 100.0

    def test_infection_probability_follows_the_formula(self):
        # Checkerboard: each interior susceptible cell has exactly 4 infected
        # neighbours, so it is infected with probability 1 - (1 - beta) ** 4.
        size, beta = 200, 0.2
        board = (np.add.outer(np.arange(size), np.arange(size)) % 2 == 0)
        sim = SIRGrid((size, size), beta=beta, gamma=0.0, initial_infected=0.0, seed=0)
        sim._state = board.astype(np.uint8)
        sim.step()
        interior = (slice(1, -1), slice(1, -1))
        susceptible = ~board
        newly = (sim.state == 1) & susceptible
        rate = newly[interior].sum() / susceptible[interior].sum()
        assert abs(rate - (1 - (1 - beta) ** 4)) < 0.02

    def test_same_seed_gives_identical_history(self):
        a = SIRGrid((25, 25), beta=0.3, gamma=0.1, seed=11)
        b = SIRGrid((25, 25), beta=0.3, gamma=0.1, seed=11)
        a.step(20)
        b.step(20)
        assert a.history == b.history
        np.testing.assert_array_equal(a.state, b.state)

    def test_different_seeds_differ(self):
        a = SIRGrid((25, 25), beta=0.3, gamma=0.1, initial_infected=0.05, seed=1)
        b = SIRGrid((25, 25), beta=0.3, gamma=0.1, initial_infected=0.05, seed=2)
        a.step(10)
        b.step(10)
        assert a.history != b.history

    def test_reset_reproduces_the_run(self):
        sim = SIRGrid((20, 20), beta=0.3, gamma=0.1, seed=6)
        sim.step(15)
        first = sim.history
        sim.reset()
        sim.step(15)
        assert sim.history == first

    def test_properties(self):
        sim = SIRGrid((5, 5), beta=0.25, gamma=0.5)
        assert sim.beta == 0.25 and sim.gamma == 0.5


class TestSIRGridValidation:
    @pytest.mark.parametrize("bad", [[5, 5], 5, "55", None])
    def test_shape_type_error(self, bad):
        with pytest.raises(TypeError, match="shape"):
            SIRGrid(bad, beta=0.1, gamma=0.1)

    @pytest.mark.parametrize("bad", [(0, 5), (5,), (2, 3, 4), ()])
    def test_shape_value_error(self, bad):
        with pytest.raises(ValueError, match="shape"):
            SIRGrid(bad, beta=0.1, gamma=0.1)

    @pytest.mark.parametrize("name", ["beta", "gamma", "initial_infected"])
    @pytest.mark.parametrize("bad", ["0.5", None, True])
    def test_probability_type_error(self, name, bad):
        kwargs = {"beta": 0.1, "gamma": 0.1, name: bad}
        with pytest.raises(TypeError, match=name):
            SIRGrid((5, 5), **kwargs)

    @pytest.mark.parametrize("name", ["beta", "gamma", "initial_infected"])
    @pytest.mark.parametrize("bad", [-0.1, 1.5, float("nan")])
    def test_probability_value_error(self, name, bad):
        kwargs = {"beta": 0.1, "gamma": 0.1, name: bad}
        with pytest.raises(ValueError, match=name):
            SIRGrid((5, 5), **kwargs)

    def test_beta_and_gamma_are_required(self):
        with pytest.raises(TypeError):
            SIRGrid((5, 5))

    def test_seed_errors(self):
        with pytest.raises(TypeError, match="seed"):
            SIRGrid((5, 5), beta=0.1, gamma=0.1, seed=1.5)
        with pytest.raises(ValueError, match="seed"):
            SIRGrid((5, 5), beta=0.1, gamma=0.1, seed=-1)


# ----------------------------------------------------------------------
# Schelling
# ----------------------------------------------------------------------
def set_state(sim, rows):
    """Replace the grid of a simulation (test helper)."""
    sim._state = np.array(rows, dtype=np.uint8)


class TestSchelling:
    def test_is_a_simulation(self):
        assert isinstance(Schelling((5, 5), seed=0), Simulation)

    def test_initial_composition_is_exact(self):
        sim = Schelling((20, 20), empty=0.1, ratio=0.5, seed=0)
        state = sim.state
        assert (state == 0).sum() == 40
        assert (state == 1).sum() == 180
        assert (state == 2).sum() == 180

    def test_ratio_controls_agent_types(self):
        sim = Schelling((10, 10), empty=0.2, ratio=0.25, seed=0)
        state = sim.state
        assert (state == 0).sum() == 20
        assert (state == 1).sum() == 20
        assert (state == 2).sum() == 60

    def test_number_of_agents_is_constant(self):
        sim = Schelling((25, 25), empty=0.1, similarity=0.5, seed=1)
        agents = int((sim.state != 0).sum())
        for frame in sim.run(40):
            assert int((frame != 0).sum()) == agents

    def test_number_of_agents_of_each_type_is_constant(self):
        sim = Schelling((25, 25), empty=0.1, similarity=0.6, ratio=0.4, seed=1)
        before = [int((sim.state == k).sum()) for k in (0, 1, 2)]
        sim.step(30)
        after = [int((sim.state == k).sum()) for k in (0, 1, 2)]
        assert before == after

    def test_similarity_zero_makes_everyone_happy_and_nobody_moves(self):
        sim = Schelling((15, 15), similarity=0.0, seed=2)
        before = sim.state
        sim.step(5)
        assert sim.metrics()["unhappy"] == 0.0
        np.testing.assert_array_equal(sim.state, before)

    def test_unhappy_agents_move_to_empty_cells(self):
        sim = Schelling((1, 5), empty=0.0, similarity=0.3, seed=0)
        set_state(sim, [[1, 2, 0, 0, 0]])
        assert sim.metrics()["unhappy"] == 2.0
        sim.step()
        state = sim.state
        assert sorted(state.ravel().tolist()) == [0, 0, 0, 1, 2]
        assert not np.array_equal(state, [[1, 2, 0, 0, 0]])

    def test_only_some_agents_move_when_empty_cells_are_scarce(self):
        sim = Schelling((1, 3), empty=0.0, similarity=0.5, seed=0)
        set_state(sim, [[1, 2, 0]])
        sim.step()
        assert sorted(sim.state.ravel().tolist()) == [0, 1, 2]

    def test_isolated_agents_are_happy(self):
        sim = Schelling((1, 5), similarity=1.0, seed=0)
        set_state(sim, [[1, 0, 0, 0, 2]])
        metrics = sim.metrics()
        assert metrics["unhappy"] == 0.0
        assert metrics["segregation_index"] == 0.0

    def test_no_empty_cells_means_nothing_moves(self):
        sim = Schelling((8, 8), empty=0.0, similarity=0.9, seed=3)
        before = sim.state
        sim.step(3)
        np.testing.assert_array_equal(sim.state, before)

    def test_metrics_on_a_hand_built_grid(self):
        sim = Schelling((1, 4), similarity=0.6, seed=0)
        set_state(sim, [[1, 1, 2, 2]])
        metrics = sim.metrics()
        # Shares are 1, 0.5, 0.5, 1: mean 0.75, two agents below 0.6.
        assert metrics["segregation_index"] == pytest.approx(0.75)
        assert metrics["unhappy"] == 2.0

    def test_metrics_of_an_alternating_row(self):
        sim = Schelling((1, 4), similarity=0.3, seed=0)
        set_state(sim, [[1, 2, 1, 2]])
        assert sim.metrics() == {"unhappy": 4.0, "segregation_index": 0.0}

    def test_single_type_grid_is_fully_segregated(self):
        sim = Schelling((6, 6), empty=0.0, ratio=1.0, similarity=0.5, seed=0)
        assert sim.metrics() == {"unhappy": 0.0, "segregation_index": 1.0}

    def test_segregation_increases_over_time(self):
        sim = Schelling((30, 30), empty=0.1, similarity=0.5, seed=1)
        start = sim.metrics()["segregation_index"]
        sim.step(50)
        assert sim.metrics()["segregation_index"] > start + 0.2
        assert sim.metrics()["unhappy"] < 20

    def test_history_has_expected_metrics(self):
        sim = Schelling((10, 10), seed=0)
        sim.step(3)
        assert len(sim.history) == 3
        assert set(sim.history[0]) == {"unhappy", "segregation_index"}

    def test_same_seed_gives_identical_history(self):
        a = Schelling((20, 20), similarity=0.5, seed=9)
        b = Schelling((20, 20), similarity=0.5, seed=9)
        a.step(20)
        b.step(20)
        assert a.history == b.history
        np.testing.assert_array_equal(a.state, b.state)

    def test_different_seeds_differ(self):
        a = Schelling((20, 20), similarity=0.5, seed=1)
        b = Schelling((20, 20), similarity=0.5, seed=2)
        assert not np.array_equal(a.state, b.state)

    def test_reset_reproduces_the_run(self):
        sim = Schelling((20, 20), similarity=0.5, seed=4)
        initial = sim.state
        sim.step(15)
        first = sim.history
        sim.reset()
        np.testing.assert_array_equal(sim.state, initial)
        sim.step(15)
        assert sim.history == first

    def test_similarity_property(self):
        assert Schelling((5, 5), similarity=0.45).similarity == 0.45


class TestSchellingValidation:
    @pytest.mark.parametrize("bad", [[5, 5], 5, "55", None])
    def test_shape_type_error(self, bad):
        with pytest.raises(TypeError, match="shape"):
            Schelling(bad)

    @pytest.mark.parametrize("bad", [(0, 5), (5,), (2, 3, 4), ()])
    def test_shape_value_error(self, bad):
        with pytest.raises(ValueError, match="shape"):
            Schelling(bad)

    @pytest.mark.parametrize("name", ["empty", "similarity", "ratio"])
    @pytest.mark.parametrize("bad", ["0.5", None, True])
    def test_fraction_type_error(self, name, bad):
        with pytest.raises(TypeError, match=name):
            Schelling((5, 5), **{name: bad})

    @pytest.mark.parametrize("name", ["empty", "similarity", "ratio"])
    @pytest.mark.parametrize("bad", [-0.1, 1.5, float("nan")])
    def test_fraction_value_error(self, name, bad):
        with pytest.raises(ValueError, match=name):
            Schelling((5, 5), **{name: bad})

    def test_seed_errors(self):
        with pytest.raises(TypeError, match="seed"):
            Schelling((5, 5), seed="x")
        with pytest.raises(ValueError, match="seed"):
            Schelling((5, 5), seed=-2)