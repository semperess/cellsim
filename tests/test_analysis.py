"""Tests for ``cellsim.analysis``: statistics and SIR calibration."""

import numpy as np
import pandas as pd
import pytest

from cellsim import (
    ElementaryCA,
    GameOfLife,
    SIRGrid,
    fit_sir,
    history_to_frame,
    run_ensemble,
    sir_ode,
    summarize,
)
from cellsim.analysis import BETA_BOUNDS, GAMMA_BOUNDS


# ----------------------------------------------------------------------
# history_to_frame
# ----------------------------------------------------------------------
class TestHistoryToFrame:
    def test_index_and_columns(self):
        sim = SIRGrid((10, 10), beta=0.3, gamma=0.1, seed=1)
        sim.step(6)
        frame = history_to_frame(sim)
        assert list(frame.columns) == ["S", "I", "R"]
        assert frame.index.name == "step"
        assert frame.index.tolist() == [1, 2, 3, 4, 5, 6]

    def test_values_match_history(self):
        sim = GameOfLife((10, 10), seed=2)
        sim.step(5)
        frame = history_to_frame(sim)
        for step, entry in enumerate(sim.history, start=1):
            assert frame.loc[step, "alive"] == entry["alive"]
            assert frame.loc[step, "density"] == entry["density"]

    def test_no_steps_gives_empty_frame(self):
        frame = history_to_frame(GameOfLife((5, 5), seed=0))
        assert frame.empty and len(frame) == 0

    def test_frame_is_independent_of_the_simulation(self):
        sim = GameOfLife((5, 5), seed=0)
        sim.step(3)
        frame = history_to_frame(sim)
        frame.iloc[:, :] = -1.0
        assert sim.history[0]["alive"] >= 0

    @pytest.mark.parametrize("bad", [None, [1, 2], "sim", {"alive": 1}])
    def test_wrong_type(self, bad):
        with pytest.raises(TypeError, match="sim"):
            history_to_frame(bad)


# ----------------------------------------------------------------------
# summarize
# ----------------------------------------------------------------------
def make_frame():
    index = pd.RangeIndex(1, 5, name="step")
    return pd.DataFrame(
        {"I": [1.0, 6.0, 4.0, 2.0], "S": [9.0, 4.0, 3.0, 3.0]}, index=index
    )


class TestSummarize:
    def test_values(self):
        result = summarize(make_frame())
        assert list(result.columns) == ["min", "max", "mean", "final", "peak_step"]
        assert list(result.index) == ["I", "S"]
        assert result.loc["I", "min"] == 1.0
        assert result.loc["I", "max"] == 6.0
        assert result.loc["I", "mean"] == 3.25
        assert result.loc["I", "final"] == 2.0
        assert result.loc["I", "peak_step"] == 2
        assert result.loc["S", "peak_step"] == 1

    def test_peak_step_uses_the_first_maximum(self):
        frame = pd.DataFrame({"x": [1.0, 5.0, 5.0]}, index=pd.RangeIndex(1, 4))
        assert summarize(frame).loc["x", "peak_step"] == 2

    def test_does_not_modify_the_input(self):
        frame = make_frame()
        before = frame.copy()
        summarize(frame)
        pd.testing.assert_frame_equal(frame, before)

    def test_works_on_a_real_history(self):
        sim = SIRGrid((20, 20), beta=0.4, gamma=0.1, initial_infected=0.02, seed=0)
        sim.step(30)
        result = summarize(history_to_frame(sim))
        assert result.loc["I", "max"] >= result.loc["I", "final"]
        assert 1 <= result.loc["I", "peak_step"] <= 30

    @pytest.mark.parametrize("bad", [None, [1, 2, 3], {"a": [1]}, np.zeros((3, 2))])
    def test_wrong_type(self, bad):
        with pytest.raises(TypeError, match="df"):
            summarize(bad)

    def test_non_numeric_columns(self):
        with pytest.raises(TypeError, match="numeric"):
            summarize(pd.DataFrame({"a": ["x", "y"]}))

    def test_empty_frame(self):
        with pytest.raises(ValueError, match="df"):
            summarize(pd.DataFrame())
        with pytest.raises(ValueError, match="df"):
            summarize(pd.DataFrame({"a": []}))


# ----------------------------------------------------------------------
# run_ensemble
# ----------------------------------------------------------------------
def sir_factory(seed):
    return SIRGrid((15, 15), beta=0.3, gamma=0.1, initial_infected=0.05, seed=seed)


class TestRunEnsemble:
    def test_shape_index_and_columns(self):
        table = run_ensemble(sir_factory, steps=8, n_runs=5, seed=0)
        assert table.shape == (8, 6)
        assert list(table.columns) == [
            "S_mean", "S_std", "I_mean", "I_std", "R_mean", "R_std"
        ]
        assert table.index.name == "step"
        assert table.index.tolist() == list(range(1, 9))

    def test_mean_of_conserved_total_is_constant_and_std_is_zero(self):
        table = run_ensemble(sir_factory, steps=10, n_runs=6, seed=1)
        total = table["S_mean"] + table["I_mean"] + table["R_mean"]
        np.testing.assert_allclose(total, 225.0)

    def test_deterministic_model_has_zero_std(self):
        table = run_ensemble(lambda s: ElementaryCA(21, rule=90, seed=s), 5, 4, 0)
        assert (table["alive_std"] == 0).all()
        assert table["alive_mean"].tolist() == [2.0, 2.0, 4.0, 2.0, 4.0]

    def test_stochastic_model_has_positive_std(self):
        table = run_ensemble(sir_factory, steps=10, n_runs=8, seed=3)
        assert (table["I_std"] > 0).any()

    def test_mean_lies_between_extremes_of_single_runs(self):
        seeds = []

        def recording_factory(seed):
            seeds.append(seed)
            return sir_factory(seed)

        table = run_ensemble(recording_factory, steps=6, n_runs=5, seed=4)
        singles = []
        for seed in seeds:
            sim = sir_factory(seed)
            sim.step(6)
            singles.append(history_to_frame(sim)["I"].to_numpy())
        singles = np.array(singles)
        assert (table["I_mean"].to_numpy() >= singles.min(axis=0) - 1e-9).all()
        assert (table["I_mean"].to_numpy() <= singles.max(axis=0) + 1e-9).all()
        np.testing.assert_allclose(table["I_mean"], singles.mean(axis=0))
        np.testing.assert_allclose(table["I_std"], singles.std(axis=0))

    def test_factory_receives_distinct_integer_seeds(self):
        seeds = []

        def factory(seed):
            seeds.append(seed)
            return sir_factory(seed)

        run_ensemble(factory, steps=2, n_runs=10, seed=5)
        assert len(seeds) == 10 and len(set(seeds)) == 10
        assert all(type(seed) is int and seed >= 0 for seed in seeds)

    def test_same_seed_gives_identical_result(self):
        a = run_ensemble(sir_factory, steps=8, n_runs=4, seed=9)
        b = run_ensemble(sir_factory, steps=8, n_runs=4, seed=9)
        pd.testing.assert_frame_equal(a, b)

    def test_different_seeds_differ(self):
        a = run_ensemble(sir_factory, steps=8, n_runs=4, seed=1)
        b = run_ensemble(sir_factory, steps=8, n_runs=4, seed=2)
        assert not a.equals(b)

    def test_single_run_has_zero_std(self):
        table = run_ensemble(sir_factory, steps=5, n_runs=1, seed=0)
        assert (table.filter(like="_std") == 0).all().all()

    def test_works_without_a_seed(self):
        table = run_ensemble(sir_factory, steps=3, n_runs=2)
        assert table.shape == (3, 6)

    @pytest.mark.parametrize("bad", [None, 5, "factory"])
    def test_factory_must_be_callable(self, bad):
        with pytest.raises(TypeError, match="factory"):
            run_ensemble(bad, steps=3, n_runs=2, seed=0)

    @pytest.mark.parametrize("name", ["steps", "n_runs"])
    @pytest.mark.parametrize("bad", [1.5, "3", None, True])
    def test_integer_argument_type_errors(self, name, bad):
        kwargs = {"steps": 3, "n_runs": 2, "seed": 0, name: bad}
        with pytest.raises(TypeError, match=name):
            run_ensemble(sir_factory, **kwargs)

    @pytest.mark.parametrize("name", ["steps", "n_runs"])
    @pytest.mark.parametrize("bad", [0, -2])
    def test_integer_argument_value_errors(self, name, bad):
        kwargs = {"steps": 3, "n_runs": 2, "seed": 0, name: bad}
        with pytest.raises(ValueError, match=name):
            run_ensemble(sir_factory, **kwargs)

    def test_seed_errors(self):
        with pytest.raises(TypeError, match="seed"):
            run_ensemble(sir_factory, steps=3, n_runs=2, seed=1.5)
        with pytest.raises(ValueError, match="seed"):
            run_ensemble(sir_factory, steps=3, n_runs=2, seed=-1)

    def test_factory_must_return_a_simulation(self):
        with pytest.raises(TypeError, match="Simulation"):
            run_ensemble(lambda seed: "not a simulation", 3, 2, 0)

    def test_factory_must_return_a_new_simulation(self):
        def used_factory(seed):
            sim = sir_factory(seed)
            sim.step()
            return sim

        with pytest.raises(ValueError, match="new simulation"):
            run_ensemble(used_factory, 3, 2, 0)

    def test_runs_with_different_metrics_are_rejected(self):
        def mixed_factory(seed):
            if seed % 2:
                return GameOfLife((5, 5), seed=seed)
            return sir_factory(seed)

        with pytest.raises(ValueError, match="same metrics"):
            run_ensemble(mixed_factory, 3, 6, 0)


# ----------------------------------------------------------------------
# sir_ode
# ----------------------------------------------------------------------
class TestSirOde:
    def test_shape_and_initial_row(self):
        out = sir_ode(0.4, 0.1, 990, 10, 0, 50)
        assert out.shape == (51, 3)
        np.testing.assert_allclose(out[0], [990, 10, 0])

    def test_total_population_is_conserved(self):
        out = sir_ode(0.5, 0.2, 9900, 100, 0, 80)
        np.testing.assert_allclose(out.sum(axis=1), 10000.0, rtol=1e-6)

    def test_compartments_are_monotone_and_non_negative(self):
        out = sir_ode(0.5, 0.2, 9900, 100, 0, 80)
        assert (out >= -1e-9).all()
        assert (np.diff(out[:, 0]) <= 1e-9).all()
        assert (np.diff(out[:, 2]) >= -1e-9).all()

    def test_epidemic_peaks_when_r0_above_one(self):
        infected = sir_ode(0.4, 0.1, 9990, 10, 0, 100)[:, 1]
        peak = infected.argmax()
        assert 0 < peak < 100
        assert infected[peak] > 10 * infected[0]

    def test_no_epidemic_when_r0_below_one(self):
        infected = sir_ode(0.05, 0.2, 9990, 10, 0, 50)[:, 1]
        assert (np.diff(infected) < 0).all()

    def test_beta_zero_gives_exponential_decay(self):
        out = sir_ode(0.0, 0.1, 900, 100, 0, 20)
        days = np.arange(21)
        np.testing.assert_allclose(out[:, 1], 100 * np.exp(-0.1 * days), rtol=1e-5)
        np.testing.assert_allclose(out[:, 0], 900.0)

    def test_gamma_zero_means_no_recoveries(self):
        out = sir_ode(0.4, 0.0, 990, 10, 0, 30)
        np.testing.assert_allclose(out[:, 2], 0.0, atol=1e-9)
        assert out[-1, 1] > out[0, 1]

    def test_works_with_fractions(self):
        out = sir_ode(0.4, 0.1, 0.99, 0.01, 0.0, 10)
        np.testing.assert_allclose(out.sum(axis=1), 1.0, rtol=1e-6)

    @pytest.mark.parametrize("name", ["beta", "gamma", "s0", "i0", "r0"])
    @pytest.mark.parametrize("bad", ["1", None, True, [1]])
    def test_type_errors(self, name, bad):
        args = {"beta": 0.4, "gamma": 0.1, "s0": 90, "i0": 10, "r0": 0, "days": 5}
        args[name] = bad
        with pytest.raises(TypeError, match=name):
            sir_ode(**args)

    @pytest.mark.parametrize("name", ["beta", "gamma", "s0", "i0", "r0"])
    @pytest.mark.parametrize("bad", [-1, float("nan"), float("inf")])
    def test_value_errors(self, name, bad):
        args = {"beta": 0.4, "gamma": 0.1, "s0": 90, "i0": 10, "r0": 0, "days": 5}
        args[name] = bad
        with pytest.raises(ValueError, match=name):
            sir_ode(**args)

    @pytest.mark.parametrize("bad", [1.5, "5", None, True])
    def test_days_type_error(self, bad):
        with pytest.raises(TypeError, match="days"):
            sir_ode(0.4, 0.1, 90, 10, 0, bad)

    @pytest.mark.parametrize("bad", [0, -3])
    def test_days_value_error(self, bad):
        with pytest.raises(ValueError, match="days"):
            sir_ode(0.4, 0.1, 90, 10, 0, bad)

    def test_all_zero_initial_values(self):
        with pytest.raises(ValueError, match="positive"):
            sir_ode(0.4, 0.1, 0, 0, 0, 5)


# ----------------------------------------------------------------------
# fit_sir
# ----------------------------------------------------------------------
class TestFitSir:
    @pytest.mark.parametrize(
        "beta, gamma, population, i0, days",
        [
            (0.4, 0.1, 10_000, 10, 60),
            (0.25, 0.08, 50_000, 50, 90),
            (1.2, 0.5, 1_000, 5, 40),
        ],
    )
    def test_recovers_known_parameters_from_synthetic_data(
        self, beta, gamma, population, i0, days
    ):
        observed = sir_ode(beta, gamma, population - i0, i0, 0, days)[:, 1]
        fit = fit_sir(observed, population)
        assert fit["beta"] == pytest.approx(beta, 1e-3)
        assert fit["gamma"] == pytest.approx(gamma, 1e-3)
        assert fit["rmse"] < 0.01 * observed.max()

    def test_accepts_lists_and_pandas_series(self):
        observed = sir_ode(0.4, 0.1, 9990, 10, 0, 60)[:, 1]
        from_list = fit_sir(observed.tolist(), 10_000)
        from_series = fit_sir(pd.Series(observed), 10_000)
        assert from_list["beta"] == pytest.approx(0.4, 1e-3)
        assert from_series["gamma"] == pytest.approx(0.1, 1e-3)

    def test_is_reasonably_robust_to_noise(self):
        rng = np.random.default_rng(0)
        clean = sir_ode(0.4, 0.1, 9990, 10, 0, 60)[:, 1]
        noisy = clean * (1 + 0.02 * rng.standard_normal(clean.size))
        fit = fit_sir(noisy, 10_000)
        assert fit["beta"] == pytest.approx(0.4, 0.1)
        assert fit["gamma"] == pytest.approx(0.1, 0.1)
        assert fit["rmse"] > 0

    def test_result_keys_and_types(self):
        observed = sir_ode(0.4, 0.1, 9990, 10, 0, 30)[:, 1]
        fit = fit_sir(observed, 10_000)
        assert set(fit) == {"beta", "gamma", "rmse"}
        assert all(type(value) is float for value in fit.values())

    def test_parameters_are_positive_and_within_bounds(self):
        # A flat series cannot be explained well; the fit must still stay
        # inside the allowed (positive) parameter ranges.
        fit = fit_sir([100.0] * 12, 10_000)
        assert BETA_BOUNDS[0] <= fit["beta"] <= BETA_BOUNDS[1]
        assert GAMMA_BOUNDS[0] <= fit["gamma"] <= GAMMA_BOUNDS[1]
        assert fit["beta"] > 0 and fit["gamma"] > 0

    def test_fitted_model_reproduces_the_data(self):
        observed = sir_ode(0.3, 0.12, 19_980, 20, 0, 70)[:, 1]
        fit = fit_sir(observed, 20_000)
        model = sir_ode(fit["beta"], fit["gamma"], 19_980, 20, 0, 70)[:, 1]
        np.testing.assert_allclose(model, observed, rtol=1e-3, atol=0.1)

    def test_does_not_modify_the_input(self):
        observed = sir_ode(0.4, 0.1, 9990, 10, 0, 30)[:, 1]
        copy = observed.copy()
        fit_sir(observed, 10_000)
        np.testing.assert_array_equal(observed, copy)

    @pytest.mark.parametrize("bad", [[], np.array([]), pd.Series([], dtype=float)])
    def test_empty_series(self, bad):
        with pytest.raises(ValueError, match="empty"):
            fit_sir(bad, 1000)

    @pytest.mark.parametrize("bad", [[1.0], [1.0, 2.0]])
    def test_too_short_series(self, bad):
        with pytest.raises(ValueError, match="at least 3"):
            fit_sir(bad, 1000)

    def test_negative_values(self):
        with pytest.raises(ValueError, match="negative"):
            fit_sir([5, 10, -1, 4], 1000)

    @pytest.mark.parametrize("bad_value", [float("nan"), float("inf")])
    def test_non_finite_values(self, bad_value):
        with pytest.raises(ValueError, match="finite"):
            fit_sir([5, 10, bad_value, 4], 1000)

    def test_two_dimensional_input(self):
        with pytest.raises(ValueError, match="one-dimensional"):
            fit_sir([[1, 2, 3], [4, 5, 6]], 1000)

    @pytest.mark.parametrize("bad", [5, None, "abc", 3.2])
    def test_not_a_sequence(self, bad):
        with pytest.raises(TypeError, match="observed_infected"):
            fit_sir(bad, 1000)

    def test_non_numeric_items(self):
        with pytest.raises(TypeError, match="observed_infected"):
            fit_sir(["a", "b", "c"], 1000)

    def test_series_must_start_with_a_positive_value(self):
        with pytest.raises(ValueError, match="first value"):
            fit_sir([0, 1, 2, 3], 1000)

    def test_values_must_not_exceed_population(self):
        with pytest.raises(ValueError, match="population"):
            fit_sir([10, 50, 2000, 40], 1000)

    @pytest.mark.parametrize("bad", ["1000", None, True, [1000]])
    def test_population_type_error(self, bad):
        with pytest.raises(TypeError, match="population"):
            fit_sir([1, 2, 3, 4], bad)

    @pytest.mark.parametrize("bad", [0, -5, float("nan"), float("inf")])
    def test_population_value_error(self, bad):
        with pytest.raises(ValueError, match="population"):
            fit_sir([1, 2, 3, 4], bad)
