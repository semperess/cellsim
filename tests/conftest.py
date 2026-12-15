"""Pytest configuration: headless matplotlib and tidy figures."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _close_figures():
    """Close all matplotlib figures after every test."""
    yield
    plt.close("all")
