"""Smoke tests for ``cellsim.viz`` (run on the headless Agg backend)."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from matplotlib.animation import FuncAnimation  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.colors import to_hex  # noqa: E402
from PIL import Image  # noqa: E402

from cellsim import (  # noqa: E402
    ElementaryCA,
    GameOfLife,
    Schelling,
    SIRGrid,
    Simulation,
    animate,
    history_to_frame,
    plot_elementary,
    plot_history,
    plot_state,
    save_gif,
)
from cellsim.viz import SIR_COLORS  # noqa: E402


def legend_labels(ax):
    return [text.get_text() for text in ax.get_legend().get_texts()]


class DemoSim(Simulation):
    """Model without a dedicated style, to test the generic fallback."""

    def _initial_state(self):
        return self._rng.random(self.shape)

    def _step(self):
        self._state = self._state * 0.9

    def metrics(self):
        return {"total": float(self._state.sum())}


# ----------------------------------------------------------------------
# plot_state
# ----------------------------------------------------------------------
class TestPlotState:
    def test_game_of_life(self):
        sim = GameOfLife.from_pattern("glider", (10, 10))
        ax = plot_state(sim)
        assert isinstance(ax, Axes)
        assert ax.get_title() == "GameOfLife, step 0"
        assert ax.get_legend() is None
        np.testing.assert_array_equal(ax.images[0].get_array(), sim.state)

    def test_sir_has_legend_with_three_states(self):
        ax = plot_state(SIRGrid((15, 15), beta=0.3, gamma=0.1, seed=1))
        assert legend_labels(ax) == [
            "Susceptible (S)",
            "Infected (I)",
            "Recovered (R)",
        ]

    def test_sir_colours_follow_the_palette(self):
        sim = SIRGrid((15, 15), beta=0.3, gamma=0.1, seed=1)
        ax = plot_state(sim)
        cmap = ax.images[0].get_cmap()
        assert [to_hex(c).upper() for c in cmap.colors] == [
            SIR_COLORS["S"].upper(),
            SIR_COLORS["I"].upper(),
            SIR_COLORS["R"].upper(),
        ]

    def test_schelling_has_legend_with_two_types_and_empty(self):
        ax = plot_state(Schelling((15, 15), seed=1))
        assert legend_labels(ax) == ["Empty", "Type A", "Type B"]

    def test_elementary_state_is_a_strip(self):
        ax = plot_state(ElementaryCA(21, rule=30, steps=5))
        assert ax.images[0].get_array().shape == (1, 21)

    def test_unknown_model_gets_colorbar(self):
        ax = plot_state(DemoSim((6, 6), seed=0))
        assert len(ax.figure.axes) == 2  # the image axes and the colour bar

    def test_title_shows_step_count(self):
        sim = GameOfLife((8, 8), seed=0)
        sim.step(3)
        assert plot_state(sim).get_title() == "GameOfLife, step 3"

    def test_does_not_modify_the_simulation(self):
        sim = SIRGrid((10, 10), beta=0.3, gamma=0.1, seed=2)
        before = sim.state
        plot_state(sim)
        np.testing.assert_array_equal(sim.state, before)
        assert sim.step_count == 0

    def test_uses_the_given_axes(self):
        fig, (left, right) = plt.subplots(1, 2)
        result = plot_state(GameOfLife((8, 8), seed=0), ax=right)
        assert result is right
        assert len(right.images) == 1 and len(left.images) == 0
        assert plt.get_fignums() == [fig.number]

    def test_creates_one_figure_without_ax(self):
        plt.close("all")
        plot_state(GameOfLife((8, 8), seed=0))
        assert len(plt.get_fignums()) == 1

    @pytest.mark.parametrize("bad", [None, [[0, 1]], "sim", np.zeros((3, 3))])
    def test_sim_type_error(self, bad):
        with pytest.raises(TypeError, match="sim"):
            plot_state(bad)

    @pytest.mark.parametrize("bad", ["ax", 5, plt.figure])
    def test_ax_type_error(self, bad):
        with pytest.raises(TypeError, match="ax"):
            plot_state(GameOfLife((5, 5), seed=0), ax=bad)

    def test_three_dimensional_state_is_rejected(self):
        with pytest.raises(ValueError, match="1D or 2D"):
            plot_state(DemoSim((3, 3, 3), seed=0))


# ----------------------------------------------------------------------
# plot_history
# ----------------------------------------------------------------------
def sir_frame():
    sim = SIRGrid((20, 20), beta=0.3, gamma=0.1, initial_infected=0.05, seed=1)
    sim.step(12)
    return history_to_frame(sim)


class TestPlotHistory:
    def test_all_columns_by_default(self):
        ax = plot_history(sir_frame())
        assert isinstance(ax, Axes)
        assert len(ax.lines) == 3
        assert legend_labels(ax) == ["S", "I", "R"]
        assert ax.get_xlabel() == "step"

    def test_selected_columns(self):
        ax = plot_history(sir_frame(), columns=["I"])
        assert len(ax.lines) == 1
        assert ax.get_ylabel() == "I"
        assert ax.get_legend() is None

    def test_single_column_given_as_string(self):
        assert len(plot_history(sir_frame(), columns="S").lines) == 1

    def test_line_data_matches_frame(self):
        frame = sir_frame()
        ax = plot_history(frame, columns=["I"])
        np.testing.assert_array_equal(ax.lines[0].get_ydata(), frame["I"].to_numpy())
        np.testing.assert_array_equal(ax.lines[0].get_xdata(), frame.index.to_numpy())

    def test_sir_columns_share_colours_with_the_grid_plot(self):
        ax = plot_history(sir_frame(), columns=["S", "I", "R"])
        colours = [to_hex(line.get_color()).upper() for line in ax.lines]
        assert colours == [SIR_COLORS[k].upper() for k in "SIR"]

    def test_other_columns_use_default_colours(self):
        frame = pd.DataFrame({"alive": [1.0, 2.0, 3.0]})
        assert len(plot_history(frame).lines) == 1

    def test_uses_the_given_axes(self):
        fig, ax = plt.subplots()
        assert plot_history(sir_frame(), ax=ax) is ax
        assert plt.get_fignums() == [fig.number]

    def test_plotting_twice_on_the_same_axes_adds_lines(self):
        _, ax = plt.subplots()
        plot_history(sir_frame(), columns=["I"], ax=ax)
        plot_history(sir_frame(), columns=["S"], ax=ax)
        assert len(ax.lines) == 2

    @pytest.mark.parametrize("bad", [None, [1, 2], {"a": [1]}, np.zeros((3, 2))])
    def test_df_type_error(self, bad):
        with pytest.raises(TypeError, match="df"):
            plot_history(bad)

    def test_empty_frame(self):
        with pytest.raises(ValueError, match="df"):
            plot_history(pd.DataFrame())

    def test_unknown_column(self):
        with pytest.raises(ValueError, match="not found"):
            plot_history(sir_frame(), columns=["X"])

    def test_empty_columns(self):
        with pytest.raises(ValueError, match="columns"):
            plot_history(sir_frame(), columns=[])

    @pytest.mark.parametrize("bad", [5, {"I": 1}, 2.5])
    def test_columns_type_error(self, bad):
        with pytest.raises(TypeError, match="columns"):
            plot_history(sir_frame(), columns=bad)

    def test_non_numeric_column(self):
        frame = pd.DataFrame({"a": ["x", "y", "z"]})
        with pytest.raises(TypeError, match="numeric"):
            plot_history(frame)

    def test_ax_type_error(self):
        with pytest.raises(TypeError, match="ax"):
            plot_history(sir_frame(), ax="ax")


# ----------------------------------------------------------------------
# plot_elementary
# ----------------------------------------------------------------------
class TestPlotElementary:
    def test_returns_axes_with_space_time_image(self):
        ca = ElementaryCA(41, rule=90, steps=20)
        ax = plot_elementary(ca)
        assert isinstance(ax, Axes)
        np.testing.assert_array_equal(ax.images[0].get_array(), ca.rows)
        assert ax.get_title() == "ElementaryCA, rule 90"

    def test_works_before_any_step(self):
        ax = plot_elementary(ElementaryCA(11))
        assert ax.images[0].get_array().shape == (1, 11)

    def test_uses_the_given_axes(self):
        _, ax = plt.subplots()
        assert plot_elementary(ElementaryCA(11, steps=3), ax=ax) is ax

    @pytest.mark.parametrize("bad", [None, "rule 30", np.zeros((3, 3))])
    def test_type_error(self, bad):
        with pytest.raises(TypeError, match="ca"):
            plot_elementary(bad)

    def test_other_models_are_rejected(self):
        with pytest.raises(TypeError, match="ca"):
            plot_elementary(GameOfLife((5, 5), seed=0))

    def test_ax_type_error(self):
        with pytest.raises(TypeError, match="ax"):
            plot_elementary(ElementaryCA(11), ax=3)


# ----------------------------------------------------------------------
# animate and save_gif
# ----------------------------------------------------------------------
class TestAnimate:
    def test_returns_func_animation_and_advances_the_simulation(self):
        sim = GameOfLife.from_pattern("glider", (12, 12))
        anim = animate(sim, steps=6, interval=50)
        assert isinstance(anim, FuncAnimation)
        assert sim.step_count == 6

    def test_zero_steps_gives_a_single_frame(self, tmp_path):
        anim = animate(GameOfLife((6, 6), seed=0), steps=0)
        path = save_gif(anim, tmp_path / "one.gif")
        with Image.open(path) as gif:
            assert gif.n_frames == 1

    def test_gif_has_one_frame_per_step_plus_the_start(self, tmp_path):
        anim = animate(GameOfLife((10, 10), seed=1), steps=4)
        path = save_gif(anim, tmp_path / "life.gif")
        with Image.open(path) as gif:
            assert gif.n_frames == 5

    @pytest.mark.parametrize(
        "make",
        [
            lambda: GameOfLife((8, 8), seed=0),
            lambda: SIRGrid((8, 8), beta=0.4, gamma=0.1, seed=0),
            lambda: Schelling((8, 8), similarity=0.5, seed=0),
            lambda: ElementaryCA(15, rule=30),
        ],
    )
    def test_works_for_every_model(self, make, tmp_path):
        anim = animate(make(), steps=3)
        path = save_gif(anim, tmp_path / "model.gif")
        assert path.stat().st_size > 0

    def test_first_and_last_frames_show_the_right_states(self):
        sim = GameOfLife.from_pattern("blinker", (5, 5))
        first = sim.state
        _, ax = plt.subplots()
        anim = animate(sim, steps=1, ax=ax)
        np.testing.assert_array_equal(ax.images[0].get_array(), first)
        anim._func(1)
        np.testing.assert_array_equal(ax.images[0].get_array(), sim.state)
        assert ax.get_title() == "GameOfLife, step 1"

    def test_uses_the_given_axes(self):
        fig, ax = plt.subplots()
        animate(GameOfLife((6, 6), seed=0), steps=2, ax=ax)
        assert plt.get_fignums() == [fig.number]

    def test_interval_is_stored(self):
        anim = animate(GameOfLife((6, 6), seed=0), steps=2, interval=250)
        assert anim._interval == 250

    @pytest.mark.parametrize("bad", [None, "sim", np.zeros((3, 3))])
    def test_sim_type_error(self, bad):
        with pytest.raises(TypeError, match="sim"):
            animate(bad, steps=2)

    @pytest.mark.parametrize("bad", [1.5, "3", None, True])
    def test_steps_type_error(self, bad):
        with pytest.raises(TypeError, match="steps"):
            animate(GameOfLife((5, 5), seed=0), steps=bad)

    def test_steps_value_error(self):
        with pytest.raises(ValueError, match="steps"):
            animate(GameOfLife((5, 5), seed=0), steps=-1)

    @pytest.mark.parametrize("bad", ["100", None, True])
    def test_interval_type_error(self, bad):
        with pytest.raises(TypeError, match="interval"):
            animate(GameOfLife((5, 5), seed=0), steps=2, interval=bad)

    @pytest.mark.parametrize("bad", [0, -10, float("nan")])
    def test_interval_value_error(self, bad):
        with pytest.raises(ValueError, match="interval"):
            animate(GameOfLife((5, 5), seed=0), steps=2, interval=bad)

    def test_invalid_arguments_do_not_advance_the_simulation(self):
        sim = GameOfLife((5, 5), seed=0)
        with pytest.raises(ValueError):
            animate(sim, steps=3, interval=-1)
        assert sim.step_count == 0

    def test_ax_type_error(self):
        with pytest.raises(TypeError, match="ax"):
            animate(GameOfLife((5, 5), seed=0), steps=2, ax="ax")


class TestSaveGif:
    def make_animation(self):
        return animate(GameOfLife((6, 6), seed=0), steps=2)

    def test_writes_a_gif_and_returns_the_path(self, tmp_path):
        target = tmp_path / "out.gif"
        result = save_gif(self.make_animation(), target)
        assert result == target and target.exists()
        assert target.read_bytes()[:3] == b"GIF"

    def test_accepts_string_paths_and_uppercase_extension(self, tmp_path):
        result = save_gif(self.make_animation(), str(tmp_path / "OUT.GIF"))
        assert result.exists()

    def test_animation_can_be_saved_twice(self, tmp_path):
        anim = self.make_animation()
        first = save_gif(anim, tmp_path / "a.gif")
        second = save_gif(anim, tmp_path / "b.gif")
        assert first.read_bytes() == second.read_bytes()

    @pytest.mark.parametrize("bad", [None, "anim", 5])
    def test_anim_type_error(self, bad, tmp_path):
        with pytest.raises(TypeError, match="anim"):
            save_gif(bad, tmp_path / "x.gif")

    @pytest.mark.parametrize("bad", [None, 5, ["x.gif"]])
    def test_path_type_error(self, bad):
        with pytest.raises(TypeError, match="path"):
            save_gif(self.make_animation(), bad)

    @pytest.mark.parametrize("name", ["x.png", "x", "x.gif.txt"])
    def test_path_must_end_with_gif(self, name, tmp_path):
        with pytest.raises(ValueError, match="gif"):
            save_gif(self.make_animation(), tmp_path / name)

    def test_missing_directory(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            save_gif(self.make_animation(), tmp_path / "missing" / "x.gif")


# ----------------------------------------------------------------------
# plt.show() is never called
# ----------------------------------------------------------------------
def test_viz_functions_never_call_plt_show(tmp_path):
    original = plt.show

    def forbidden(*args, **kwargs):
        raise AssertionError("plt.show() must not be called")

    plt.show = forbidden
    try:
        sim = SIRGrid((10, 10), beta=0.3, gamma=0.1, seed=0)
        plot_state(sim)
        sim.step(3)
        plot_history(history_to_frame(sim))
        plot_elementary(ElementaryCA(11, steps=3))
        save_gif(animate(GameOfLife((6, 6), seed=0), steps=2), tmp_path / "x.gif")
    finally:
        plt.show = original
