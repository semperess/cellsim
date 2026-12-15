"""Tests for ``cellsim.core``: validators, decorators and ``Simulation``."""

from functools import partial
from types import GeneratorType

import numpy as np
import pytest

from cellsim.core import (
    Simulation,
    timed,
    validate_args,
    validate_choice,
    validate_int_in_range,
    validate_non_negative_int,
    validate_non_negative_number,
    validate_positive_int,
    validate_positive_number,
    validate_probability,
    validate_shape,
)


class RandomWalkSim(Simulation):
    """Tiny concrete simulation: a random integer grid that random-walks."""

    def _initial_state(self):
        return self._rng.integers(0, 10, size=self.shape)

    def _step(self):
        self._state = self._state + self._rng.integers(0, 3, size=self.shape)

    def metrics(self):
        return {"total": float(self._state.sum()), "max": float(self._state.max())}


# ----------------------------------------------------------------------
# Validators
# ----------------------------------------------------------------------
class TestValidateShape:
    def test_valid(self):
        assert validate_shape((3, 4)) == (3, 4)
        assert validate_shape((7,)) == (7,)

    def test_numpy_ints_become_builtin_ints(self):
        result = validate_shape((np.int64(3), np.int32(4)))
        assert result == (3, 4)
        assert all(type(item) is int for item in result)

    @pytest.mark.parametrize("bad", [[3, 4], 5, "ab", None, np.array([3, 4])])
    def test_not_a_tuple_raises_type_error(self, bad):
        with pytest.raises(TypeError, match="shape"):
            validate_shape(bad)

    @pytest.mark.parametrize("bad", [(3.0, 4), ("3", 4), (3, None), (True, 4)])
    def test_non_int_item_raises_type_error(self, bad):
        with pytest.raises(TypeError, match=r"shape\[\d\]"):
            validate_shape(bad)

    @pytest.mark.parametrize("bad", [(0, 3), (3, -1), ()])
    def test_bad_values_raise_value_error(self, bad):
        with pytest.raises(ValueError, match="shape"):
            validate_shape(bad)

    def test_ndim(self):
        assert validate_shape((2, 3), ndim=2) == (2, 3)
        with pytest.raises(ValueError, match="exactly 2 dimensions"):
            validate_shape((2, 3, 4), ndim=2)

    def test_custom_name_in_message(self):
        with pytest.raises(ValueError, match="grid"):
            validate_shape((0,), name="grid")


class TestValidateIntegers:
    @pytest.mark.parametrize(
        "validator, good", [
            (validate_positive_int, 1),
            (validate_positive_int, 10),
            (validate_non_negative_int, 0),
            (validate_non_negative_int, 5),
        ],
    )
    def test_accepts_valid(self, validator, good):
        assert validator(good, "x") == good

    @pytest.mark.parametrize(
        "validator", [validate_positive_int, validate_non_negative_int]
    )
    @pytest.mark.parametrize("bad", [True, False, 1.0, "1", None, [1]])
    def test_wrong_type_raises_type_error(self, validator, bad):
        with pytest.raises(TypeError, match="width"):
            validator(bad, "width")

    @pytest.mark.parametrize("bad", [0, -3])
    def test_positive_rejects_non_positive(self, bad):
        with pytest.raises(ValueError, match="width"):
            validate_positive_int(bad, "width")

    def test_non_negative_rejects_negative(self):
        with pytest.raises(ValueError, match="steps"):
            validate_non_negative_int(-1, "steps")

    def test_numpy_integer_is_accepted_and_converted(self):
        result = validate_positive_int(np.int64(4), "x")
        assert result == 4 and type(result) is int

    def test_numpy_bool_is_rejected(self):
        with pytest.raises(TypeError):
            validate_positive_int(np.bool_(True), "x")


class TestValidateProbability:
    @pytest.mark.parametrize("good", [0, 1, 0.0, 1.0, 0.5, np.float64(0.3)])
    def test_accepts_valid(self, good):
        result = validate_probability(good, "p")
        assert result == good and type(result) is float

    @pytest.mark.parametrize("bad", [-0.1, 1.1, 2, float("nan"), float("inf")])
    def test_bad_values_raise_value_error(self, bad):
        with pytest.raises(ValueError, match="beta"):
            validate_probability(bad, "beta")

    @pytest.mark.parametrize("bad", [True, "0.5", None, [0.5]])
    def test_wrong_type_raises_type_error(self, bad):
        with pytest.raises(TypeError, match="beta"):
            validate_probability(bad, "beta")


class TestValidateNumbers:
    @pytest.mark.parametrize("good", [1, 2.5, 1e-9, np.float64(3.0), np.int64(2)])
    def test_positive_accepts_valid(self, good):
        result = validate_positive_number(good, "x")
        assert result == good and type(result) is float

    @pytest.mark.parametrize("good", [0, 0.0, 1, 2.5, np.float32(1.5)])
    def test_non_negative_accepts_valid(self, good):
        result = validate_non_negative_number(good, "x")
        assert result == good and type(result) is float

    @pytest.mark.parametrize(
        "validator", [validate_positive_number, validate_non_negative_number]
    )
    @pytest.mark.parametrize("bad", [True, False, "1", None, [1], np.bool_(True)])
    def test_wrong_type_raises_type_error(self, validator, bad):
        with pytest.raises(TypeError, match="rate"):
            validator(bad, "rate")

    @pytest.mark.parametrize(
        "validator", [validate_positive_number, validate_non_negative_number]
    )
    @pytest.mark.parametrize("bad", [-1, -0.001, float("nan"), float("inf")])
    def test_bad_values_raise_value_error(self, validator, bad):
        with pytest.raises(ValueError, match="rate"):
            validator(bad, "rate")

    def test_positive_rejects_zero_but_non_negative_accepts_it(self):
        with pytest.raises(ValueError, match="rate"):
            validate_positive_number(0, "rate")
        assert validate_non_negative_number(0, "rate") == 0.0


class TestValidateChoice:
    ALLOWED = ("wrap", "fixed")

    def test_accepts_allowed(self):
        assert validate_choice("wrap", "boundary", self.ALLOWED) == "wrap"

    def test_unknown_value_raises_value_error(self):
        with pytest.raises(ValueError, match="boundary") as info:
            validate_choice("torus", "boundary", self.ALLOWED)
        assert "'wrap'" in str(info.value) and "'torus'" in str(info.value)

    def test_wrong_type_for_string_choices(self):
        with pytest.raises(TypeError, match="boundary"):
            validate_choice(1, "boundary", self.ALLOWED)

    def test_non_string_choices_use_value_error(self):
        assert validate_choice(2, "mode", (1, 2, 3)) == 2
        with pytest.raises(ValueError, match="mode"):
            validate_choice(9, "mode", (1, 2, 3))


class TestValidateIntInRange:
    def test_bounds_are_inclusive(self):
        assert validate_int_in_range(0, "rule", 0, 255) == 0
        assert validate_int_in_range(255, "rule", 0, 255) == 255

    @pytest.mark.parametrize("bad", [-1, 256])
    def test_out_of_range(self, bad):
        with pytest.raises(ValueError, match="rule"):
            validate_int_in_range(bad, "rule", 0, 255)

    @pytest.mark.parametrize("bad", [True, 30.0, "30", None])
    def test_wrong_type(self, bad):
        with pytest.raises(TypeError, match="rule"):
            validate_int_in_range(bad, "rule", 0, 255)


# ----------------------------------------------------------------------
# Decorators
# ----------------------------------------------------------------------
class TestTimed:
    def test_last_time_is_none_before_first_call(self):
        @timed
        def func():
            return 1

        assert func.last_time is None

    def test_returns_result_and_stores_time(self):
        @timed
        def add(a, b=0):
            return a + b

        assert add(1, b=2) == 3
        assert isinstance(add.last_time, float) and add.last_time >= 0

    def test_time_is_updated_on_each_call(self):
        @timed
        def work(n):
            return sum(range(n))

        work(10)
        first = work.last_time
        work(2_000_000)
        assert work.last_time > first

    def test_time_recorded_when_function_raises(self):
        @timed
        def boom():
            raise RuntimeError("boom")

        with pytest.raises(RuntimeError):
            boom()
        assert boom.last_time is not None

    def test_preserves_metadata(self):
        @timed
        def documented():
            """My docstring."""

        assert documented.__name__ == "documented"
        assert documented.__doc__ == "My docstring."


class TestValidateArgs:
    def test_passes_valid_arguments(self):
        @validate_args(p=validate_probability, n=validate_positive_int)
        def func(p, n):
            return p, n

        assert func(0.5, 3) == (0.5, 3)

    def test_positional_and_keyword_arguments_are_checked(self):
        @validate_args(p=validate_probability)
        def func(a, p):
            return p

        with pytest.raises(ValueError, match="p"):
            func(1, 2)
        with pytest.raises(ValueError, match="p"):
            func(1, p=2)
        with pytest.raises(ValueError, match="p"):
            func(a=1, p=2)

    def test_error_type_comes_from_validator(self):
        @validate_args(n=validate_positive_int)
        def func(n):
            return n

        with pytest.raises(TypeError, match="n"):
            func("3")
        with pytest.raises(ValueError, match="n"):
            func(0)

    def test_defaults_are_validated(self):
        @validate_args(p=validate_probability)
        def func(p=5):
            return p

        with pytest.raises(ValueError):
            func()
        assert func(0.2) == 0.2

    def test_works_with_partial_validators(self):
        @validate_args(rule=partial(validate_int_in_range, low=0, high=255))
        def func(rule):
            return rule

        assert func(30) == 30
        with pytest.raises(ValueError, match="rule"):
            func(300)

    def test_works_on_methods(self):
        class Thing:
            @validate_args(p=validate_probability)
            def method(self, p):
                return p

        assert Thing().method(0.1) == 0.1
        with pytest.raises(ValueError):
            Thing().method(-1)

    def test_function_is_not_called_when_validation_fails(self):
        calls = []

        @validate_args(n=validate_positive_int)
        def func(n):
            calls.append(n)

        with pytest.raises(ValueError):
            func(0)
        assert calls == []

    def test_unknown_parameter_name_fails_at_decoration_time(self):
        with pytest.raises(ValueError, match="missing"):

            @validate_args(missing=validate_positive_int)
            def func(n):
                return n

    def test_non_callable_validator_is_rejected(self):
        with pytest.raises(TypeError, match="callable"):
            validate_args(n=5)

    def test_preserves_metadata(self):
        @validate_args(n=validate_positive_int)
        def func(n):
            """Doc."""

        assert func.__name__ == "func" and func.__doc__ == "Doc."


# ----------------------------------------------------------------------
# Simulation
# ----------------------------------------------------------------------
class TestSimulationConstruction:
    def test_cannot_instantiate_abstract_class(self):
        with pytest.raises(TypeError):
            Simulation((3, 3))

    def test_incomplete_subclass_cannot_be_instantiated(self):
        class Incomplete(Simulation):
            def _initial_state(self):
                return np.zeros(self.shape)

        with pytest.raises(TypeError):
            Incomplete((3, 3))

    @pytest.mark.parametrize("bad", [[3, 3], 3, "33", None])
    def test_shape_type_error(self, bad):
        with pytest.raises(TypeError, match="shape"):
            RandomWalkSim(bad)

    @pytest.mark.parametrize("bad", [(0, 3), (3, -1), ()])
    def test_shape_value_error(self, bad):
        with pytest.raises(ValueError, match="shape"):
            RandomWalkSim(bad)

    @pytest.mark.parametrize("bad", [1.5, "1", True])
    def test_seed_type_error(self, bad):
        with pytest.raises(TypeError, match="seed"):
            RandomWalkSim((3, 3), seed=bad)

    def test_seed_value_error(self):
        with pytest.raises(ValueError, match="seed"):
            RandomWalkSim((3, 3), seed=-1)

    def test_initial_properties(self):
        sim = RandomWalkSim((4, 5), seed=3)
        assert sim.shape == (4, 5)
        assert sim.seed == 3
        assert sim.step_count == 0
        assert sim.history == []
        assert sim.state.shape == (4, 5)

    def test_initial_state_must_be_ndarray(self):
        class BadState(RandomWalkSim):
            def _initial_state(self):
                return [[0]]

        with pytest.raises(TypeError, match="_initial_state"):
            BadState((2, 2))

    def test_repr_mentions_class_and_shape(self):
        text = repr(RandomWalkSim((2, 2), seed=1))
        assert "RandomWalkSim" in text and "(2, 2)" in text


class TestSimulationStateAndHistory:
    def test_state_returns_a_copy(self):
        sim = RandomWalkSim((4, 4), seed=0)
        original = sim.state
        snapshot = sim.state
        snapshot[:] = -999
        np.testing.assert_array_equal(sim.state, original)

    def test_state_is_read_only_property(self):
        sim = RandomWalkSim((3, 3), seed=0)
        with pytest.raises(AttributeError):
            sim.state = np.zeros((3, 3))

    def test_step_count_and_history_track_steps(self):
        sim = RandomWalkSim((3, 3), seed=0)
        sim.step()
        assert sim.step_count == 1 and len(sim.history) == 1
        sim.step(4)
        assert sim.step_count == 5 and len(sim.history) == 5

    def test_history_entries_are_metrics_after_each_step(self):
        sim = RandomWalkSim((3, 3), seed=0)
        expected = []
        for _ in range(3):
            sim.step()
            expected.append(sim.metrics())
        assert sim.history == expected

    def test_step_zero_is_a_no_op(self):
        sim = RandomWalkSim((3, 3), seed=0)
        before = sim.state
        sim.step(0)
        assert sim.step_count == 0 and sim.history == []
        np.testing.assert_array_equal(sim.state, before)

    @pytest.mark.parametrize("bad", [1.0, "1", None, True])
    def test_step_type_error(self, bad):
        with pytest.raises(TypeError, match="n"):
            RandomWalkSim((3, 3)).step(bad)

    def test_step_value_error(self):
        with pytest.raises(ValueError, match="n"):
            RandomWalkSim((3, 3)).step(-1)

    def test_history_is_a_copy(self):
        sim = RandomWalkSim((3, 3), seed=0)
        sim.step(2)
        history = sim.history
        history.clear()
        history_again = sim.history
        history_again[0]["total"] = -1.0
        assert len(sim.history) == 2
        assert sim.history[0]["total"] != -1.0


class TestSimulationRun:
    def test_run_returns_a_generator(self):
        assert isinstance(RandomWalkSim((3, 3), seed=0).run(2), GeneratorType)

    def test_run_is_lazy(self):
        sim = RandomWalkSim((3, 3), seed=0)
        frames = sim.run(3)
        assert sim.step_count == 0
        next(frames)
        assert sim.step_count == 1
        next(frames)
        assert sim.step_count == 2

    def test_run_yields_one_state_per_step(self):
        sim = RandomWalkSim((3, 3), seed=0)
        frames = list(sim.run(5))
        assert len(frames) == 5
        assert sim.step_count == 5 and len(sim.history) == 5

    def test_run_yields_state_after_each_step(self):
        reference = RandomWalkSim((3, 3), seed=4)
        sim = RandomWalkSim((3, 3), seed=4)
        for frame in sim.run(3):
            reference.step()
            np.testing.assert_array_equal(frame, reference.state)

    def test_run_yields_independent_copies(self):
        sim = RandomWalkSim((3, 3), seed=0)
        frames = list(sim.run(3))
        assert not np.shares_memory(frames[0], frames[1])
        frames[0][:] = -1
        assert sim.state.min() >= 0

    def test_run_zero_steps_yields_nothing(self):
        sim = RandomWalkSim((3, 3), seed=0)
        assert list(sim.run(0)) == []
        assert sim.step_count == 0

    def test_run_continues_from_current_state(self):
        sim = RandomWalkSim((3, 3), seed=0)
        sim.step(2)
        list(sim.run(3))
        assert sim.step_count == 5

    def test_run_validates_eagerly(self):
        sim = RandomWalkSim((3, 3), seed=0)
        with pytest.raises(ValueError, match="steps"):
            sim.run(-1)
        with pytest.raises(TypeError, match="steps"):
            sim.run(2.5)

    def test_run_can_be_stopped_early(self):
        sim = RandomWalkSim((3, 3), seed=0)
        for count, _ in enumerate(sim.run(100), start=1):
            if count == 4:
                break
        assert sim.step_count == 4


class TestReproducibilityAndReset:
    def test_same_seed_gives_identical_history(self):
        a = RandomWalkSim((6, 6), seed=123)
        b = RandomWalkSim((6, 6), seed=123)
        a.step(10)
        b.step(10)
        assert a.history == b.history
        np.testing.assert_array_equal(a.state, b.state)

    def test_different_seeds_differ(self):
        a = RandomWalkSim((10, 10), seed=1)
        b = RandomWalkSim((10, 10), seed=2)
        a.step(5)
        b.step(5)
        assert a.history != b.history

    def test_reset_restores_initial_state(self):
        sim = RandomWalkSim((5, 5), seed=9)
        initial = sim.state
        sim.step(7)
        assert not np.array_equal(sim.state, initial)
        sim.reset()
        np.testing.assert_array_equal(sim.state, initial)

    def test_reset_clears_counter_and_history(self):
        sim = RandomWalkSim((3, 3), seed=0)
        sim.step(3)
        sim.reset()
        assert sim.step_count == 0 and sim.history == []

    def test_reset_restores_random_generator(self):
        sim = RandomWalkSim((5, 5), seed=9)
        sim.step(6)
        first_history = sim.history
        first_state = sim.state
        sim.reset()
        sim.step(6)
        assert sim.history == first_history
        np.testing.assert_array_equal(sim.state, first_state)

    def test_reset_is_reproducible_even_without_a_seed(self):
        sim = RandomWalkSim((5, 5))
        initial = sim.state
        sim.step(5)
        first_history = sim.history
        sim.reset()
        np.testing.assert_array_equal(sim.state, initial)
        sim.step(5)
        assert sim.history == first_history

    def test_unseeded_simulations_differ(self):
        a = RandomWalkSim((10, 10))
        b = RandomWalkSim((10, 10))
        assert not np.array_equal(a.state, b.state)

    def test_run_after_reset_repeats_the_frames(self):
        sim = RandomWalkSim((4, 4), seed=5)
        first = list(sim.run(4))
        sim.reset()
        second = list(sim.run(4))
        for left, right in zip(first, second):
            np.testing.assert_array_equal(left, right)
