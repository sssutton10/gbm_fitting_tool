"""Smoke tests: verify plots produce valid figures and PNG exports."""

import os

import matplotlib
import numpy as np
import polars as pl
import pytest

matplotlib.use("Agg")  # non-interactive backend for tests

from ins_gbm.evaluation.plots import (
    plot_ave,
    plot_calibration,
    plot_double_lift,
    plot_feature_importance,
    plot_lift,
    plot_loss_ratio,
)


@pytest.fixture
def sample_data(rng):
    """Sample data.

    Args:
        rng (object): Random number generator for shadow feature permutations.
    """
    n = 200
    actual = pl.Series(rng.poisson(1.0, n).astype(float))
    predicted = pl.Series(np.maximum(actual.to_numpy() + rng.normal(0, 0.3, n), 0.01))
    exposure = pl.Series(rng.uniform(0.5, 2.0, n))
    return actual, predicted, exposure


def test_plot_lift_returns_figure(sample_data):
    """Verify plot lift returns figure.

    Args:
        sample_data (object): The sample data.
    """
    actual, predicted, exposure = sample_data
    fig = plot_lift(actual, predicted, weights=exposure)
    assert fig is not None
    import matplotlib.pyplot as plt

    assert isinstance(fig, plt.Figure)


def test_plot_lift_exports_png(tmp_path, sample_data):
    """Verify plot lift exports png.

    Args:
        tmp_path (object): The tmp path.
        sample_data (object): The sample data.
    """
    actual, predicted, exposure = sample_data
    out = str(tmp_path / "lift.png")
    plot_lift(actual, predicted, weights=exposure, output_path=out)
    assert os.path.exists(out)
    assert os.path.getsize(out) > 0


@pytest.mark.parametrize(
    ("ratio_scale", "closest_deciles"), [(1.0, [5, 6]), (1.25, [3, 4])]
)
def test_plot_double_lift_orders_deciles_by_prediction_ratio(
    ratio_scale, closest_deciles, tmp_path
):
    model_a = np.array([12, 19, 16, 11, 15, 10, 18, 13, 17, 14], dtype=float)
    ratios = ratio_scale * np.array([0.5, 0.65, 0.8, 0.9, 0.99, 1.01, 1.1, 1.2, 1.35, 1.5])
    model_b = model_a * ratios
    actual = (model_a + 3 * model_b) / 4
    shuffled = [6, 9, 2, 0, 4, 8, 1, 7, 3, 5]

    fig = plot_double_lift(
        pl.Series(actual[shuffled]),
        pl.Series(model_a[shuffled]),
        pl.Series(model_b[shuffled]),
        output_path=str(tmp_path / "double_lift.png"),
    )

    deciles = np.arange(1, 11)
    lines = fig.axes[0].lines
    for line, expected in zip(lines, (actual, model_a, model_b), strict=True):
        np.testing.assert_array_equal(line.get_xdata(), deciles)
        np.testing.assert_allclose(line.get_ydata(), expected)
    _, model_a_line, model_b_line = lines
    gaps = np.abs(model_b_line.get_ydata() - model_a_line.get_ydata())
    np.testing.assert_array_equal(np.sort(deciles[np.argsort(gaps)[:2]]), closest_deciles)


def test_plot_double_lift_relativities_use_each_series_weighted_mean(tmp_path):
    values = np.array(
        [
            [200, 160, 40],
            [300, 200, 100],
            [100, 400, 300],
            [900, 300, 600],
            [500, 200, 500],
        ]
    )
    weights = np.array([1, 3, 3, 5, 1])
    shuffled = [3, 0, 4, 2, 1]
    actual, model_a, model_b = (pl.Series(column) for column in values[shuffled].T)

    fig = plot_double_lift(
        actual,
        model_a,
        model_b,
        weights=pl.Series(weights[shuffled]),
        n_bins=2,
        relative=True,
        output_path=str(tmp_path / "double_lift_relative.png"),
    )

    bucket_means = np.array(
        [
            np.average(values[:3], axis=0, weights=weights[:3]),
            np.average(values[3:], axis=0, weights=weights[3:]),
        ]
    )
    expected = bucket_means / np.average(values, axis=0, weights=weights)
    ax = fig.axes[0]
    for line, column in zip(ax.lines[:3], expected.T, strict=True):
        np.testing.assert_array_equal(line.get_xdata(), [1, 2])
        np.testing.assert_allclose(line.get_ydata(), column)
    np.testing.assert_array_equal(ax.lines[3].get_ydata(), [1.0, 1.0])
    assert ax.get_ylabel() == "Relativity (overall mean = 1.0)"


def test_plot_double_lift_relativities_require_nonzero_overall_means():
    with pytest.raises(ValueError, match="nonzero overall weighted mean"):
        plot_double_lift(
            pl.Series([0.0, 0.0]),
            pl.Series([1.0, 2.0]),
            pl.Series([2.0, 1.0]),
            n_bins=2,
            relative=True,
        )


def test_plot_ave_returns_figure(sample_data):
    """Verify plot ave returns figure.

    Args:
        sample_data (object): The sample data.
    """
    actual, predicted, exposure = sample_data
    fig = plot_ave(actual, predicted, weights=exposure)
    assert fig is not None


def test_plot_calibration_returns_figure(sample_data):
    """Verify plot calibration returns figure.

    Args:
        sample_data (object): The sample data.
    """
    actual, predicted, exposure = sample_data
    fig = plot_calibration(actual, predicted, weights=exposure)
    assert fig is not None


def test_plot_feature_importance_returns_figure():
    """Verify plot feature importance returns figure."""
    imp = pl.DataFrame(
        {
            "feature": ["x1", "x2", "x3"],
            "importance": [0.5, 0.3, 0.2],
        }
    )
    fig = plot_feature_importance(imp)
    assert fig is not None


def test_plot_loss_ratio_returns_figure(sample_data):
    """Verify plot loss ratio returns figure.

    Args:
        sample_data (object): The sample data.
    """
    actual, predicted, exposure = sample_data
    # loss = actual * some amount, premium = exposure * some rate
    loss = pl.Series(actual.to_numpy() * 1000.0)
    premium = pl.Series(exposure.to_numpy() * 500.0)
    fig = plot_loss_ratio(actual, predicted, loss=loss, premium=premium)
    assert fig is not None


def test_all_plots_export_cleanly(tmp_path, sample_data):
    """Verify all plots export cleanly.

    Args:
        tmp_path (object): The tmp path.
        sample_data (object): The sample data.
    """
    actual, predicted, exposure = sample_data
    plots = {
        "lift": lambda p: plot_lift(actual, predicted, weights=exposure, output_path=p),
        "ave": lambda p: plot_ave(actual, predicted, weights=exposure, output_path=p),
        "calibration": lambda p: plot_calibration(actual, predicted, output_path=p),
    }
    for name, fn in plots.items():
        path = str(tmp_path / f"{name}.png")
        fn(path)
        assert os.path.exists(path), f"{name}.png was not created"
        assert os.path.getsize(path) > 0, f"{name}.png is empty"
