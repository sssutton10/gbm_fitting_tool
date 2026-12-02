"""Actuarial evaluation plots for insurance GBM models."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import polars as pl

if TYPE_CHECKING:
    import matplotlib.figure


def _to_numpy(s: pl.Series) -> np.ndarray:
    """Convert a Polars series to a NumPy array.

    Args:
        s (pl.Series): Input numeric series.
    """
    return s.to_numpy().astype(np.float64)


def _decile_summary(
    actual: np.ndarray,
    predicted: np.ndarray,
    weights: np.ndarray | None,
    n_bins: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sort by predicted, bin into deciles, return (bin_label, mean_actual, mean_predicted).

    Args:
        actual (np.ndarray): Observed outcomes aligned with predictions.
        predicted (np.ndarray): Predicted outcomes aligned with actual outcomes.
        weights (Optional[np.ndarray]): Nonnegative blending or observation weights.
        n_bins (int): Number of bins used to summarize predictions. Defaults to 10.
    """
    order = np.argsort(predicted)
    actual_s = actual[order]
    predicted_s = predicted[order]
    w = weights[order] if weights is not None else np.ones(len(actual))

    bins = np.array_split(np.arange(len(actual_s)), n_bins)
    mean_actual = np.array([np.average(actual_s[b], weights=w[b]) for b in bins])
    mean_pred = np.array([np.average(predicted_s[b], weights=w[b]) for b in bins])
    labels = np.arange(1, n_bins + 1)
    return labels, mean_actual, mean_pred


def plot_lift(
    actual: pl.Series,
    predicted: pl.Series,
    weights: pl.Series | None = None,
    n_bins: int = 10,
    output_path: str | None = None,
    title: str = "Ordered Lift Chart",
) -> matplotlib.figure.Figure:
    """Plot observed and predicted outcomes by ordered prediction bin.

    Args:
        actual (pl.Series): Observed outcomes aligned with predictions.
        predicted (pl.Series): Predicted outcomes aligned with actual outcomes.
        weights (Optional[pl.Series]): Nonnegative blending or observation weights. Optional.
        n_bins (int): Number of bins used to summarize predictions. Defaults to 10.
        output_path (Optional[str]): Optional file path for the generated figure.
        title (str): Title displayed above the figure. Defaults to 'Ordered Lift Chart'.
    """
    import matplotlib.pyplot as plt

    y = _to_numpy(actual)
    p = _to_numpy(predicted)
    w = _to_numpy(weights) if weights is not None else None

    labels, mean_actual, mean_pred = _decile_summary(y, p, w, n_bins)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(labels, mean_actual, "o-", label="Actual", color="steelblue")
    ax.plot(labels, mean_pred, "s--", label="Predicted", color="darkorange")
    ax.set_xlabel("Decile (sorted by predicted)")
    ax.set_ylabel("Mean value")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=100)
        plt.close(fig)
    return fig


def plot_double_lift(
    actual: pl.Series,
    predicted_a: pl.Series,
    predicted_b: pl.Series,
    weights: pl.Series | None = None,
    n_bins: int = 10,
    labels: tuple[str, str] = ("Model A", "Model B"),
    output_path: str | None = None,
    *,
    relative: bool = False,
) -> matplotlib.figure.Figure:
    """Plot bucket means in ascending order of the B/A prediction ratio.

    The middle buckets are near the weighted median of the row ratios.
    With ``relative=True``, divide each bucket mean by its series' overall
    weighted mean. Each overall mean must be finite and nonzero.

    Args:
        actual (pl.Series): Observed outcomes aligned with predictions.
        predicted_a (pl.Series): Predictions from the reference model.
        predicted_b (pl.Series): Predictions from the candidate model.
        weights (Optional[pl.Series]): Nonnegative blending or observation weights. Optional.
        n_bins (int): Number of bins used to summarize predictions. Defaults to 10.
        labels (tuple[str, str]): Labels for the two plotted models.
        output_path (Optional[str]): Optional file path for the generated figure.
        relative (bool): Plot ratios to each series' overall mean. Defaults to False.
    """
    import matplotlib.pyplot as plt

    from ins_gbm.evaluation.metrics import double_lift_table

    summary = double_lift_table(
        actual,
        predicted_a,
        predicted_b,
        weights=weights,
        n_bins=n_bins,
    )
    bin_labels = summary["bucket"].to_numpy()
    means = summary.select("actual", "model1", "model2").to_numpy()
    y_label = "Mean value"
    if relative:
        overall_means = np.average(means, axis=0, weights=summary["weight"].to_numpy())
        if not np.all(np.isfinite(overall_means) & (overall_means != 0)):
            raise ValueError(
                "Double-lift relativities require a finite, nonzero overall "
                "weighted mean for actuals and each model"
            )
        means = means / overall_means
        y_label = "Relativity (overall mean = 1.0)"
    avg_actual, avg_a, avg_b = means.T

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(bin_labels, avg_actual, "o-", label="Actual", color="black")
    ax.plot(bin_labels, avg_a, "s--", label=labels[0], color="steelblue")
    ax.plot(bin_labels, avg_b, "^--", label=labels[1], color="darkorange")
    if relative:
        ax.axhline(1.0, color="gray", linestyle=":", linewidth=1)
    ax.set_xlabel("Bucket (sorted by B/A ratio)")
    ax.set_ylabel(y_label)
    ax.set_title("Double Lift Chart")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=100)
        import matplotlib.pyplot as _plt

        _plt.close(fig)
    return fig


def plot_ave(
    actual: pl.Series,
    predicted: pl.Series,
    weights: pl.Series | None = None,
    n_bins: int = 10,
    output_path: str | None = None,
) -> matplotlib.figure.Figure:
    """Actual vs Expected plot by predicted decile.

    Args:
        actual (pl.Series): Observed outcomes aligned with predictions.
        predicted (pl.Series): Predicted outcomes aligned with actual outcomes.
        weights (Optional[pl.Series]): Nonnegative blending or observation weights. Optional.
        n_bins (int): Number of bins used to summarize predictions. Defaults to 10.
        output_path (Optional[str]): Optional file path for the generated figure.
    """
    import matplotlib.pyplot as plt

    y = _to_numpy(actual)
    p = _to_numpy(predicted)
    w = _to_numpy(weights) if weights is not None else None

    labels, mean_actual, mean_pred = _decile_summary(y, p, w, n_bins)
    ave_ratio = mean_actual / np.maximum(mean_pred, 1e-15)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(labels, ave_ratio, color="steelblue", alpha=0.7)
    ax.axhline(1.0, color="red", linestyle="--", label="A/E = 1.0")
    ax.set_xlabel("Decile (sorted by predicted)")
    ax.set_ylabel("Actual / Expected")
    ax.set_title("Actual vs Expected (A/E) by Decile")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=100)
        plt.close(fig)
    return fig


def plot_calibration(
    actual: pl.Series,
    predicted: pl.Series,
    weights: pl.Series | None = None,
    n_bins: int = 10,
    output_path: str | None = None,
) -> matplotlib.figure.Figure:
    """Calibration curve: mean predicted vs mean actual per bin.

    Args:
        actual (pl.Series): Observed outcomes aligned with predictions.
        predicted (pl.Series): Predicted outcomes aligned with actual outcomes.
        weights (Optional[pl.Series]): Nonnegative blending or observation weights. Optional.
        n_bins (int): Number of bins used to summarize predictions. Defaults to 10.
        output_path (Optional[str]): Optional file path for the generated figure.
    """
    import matplotlib.pyplot as plt

    y = _to_numpy(actual)
    p = _to_numpy(predicted)
    w = _to_numpy(weights) if weights is not None else None

    _, mean_actual, mean_pred = _decile_summary(y, p, w, n_bins)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(mean_pred, mean_actual, color="steelblue", zorder=3)
    lim = [
        min(mean_pred.min(), mean_actual.min()) * 0.9,
        max(mean_pred.max(), mean_actual.max()) * 1.1,
    ]
    ax.plot(lim, lim, "r--", label="Perfect calibration")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Mean Predicted")
    ax.set_ylabel("Mean Actual")
    ax.set_title("Calibration Curve")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=100)
        plt.close(fig)
    return fig


def plot_feature_importance(
    importance_df: pl.DataFrame,
    top_n: int = 20,
    output_path: str | None = None,
) -> matplotlib.figure.Figure:
    """Horizontal bar chart of feature importance (top_n features).

    Args:
        importance_df (pl.DataFrame): Feature importance table to plot.
        top_n (int): Maximum number of highest-ranked features to keep or display. Defaults to
            20.
        output_path (Optional[str]): Optional file path for the generated figure.
    """
    import matplotlib.pyplot as plt

    df = importance_df.sort("importance", descending=True).head(top_n)
    features = df["feature"].to_list()
    scores = df["importance"].to_numpy()

    fig, ax = plt.subplots(figsize=(8, max(4, len(features) * 0.4)))
    ax.barh(features[::-1], scores[::-1], color="steelblue")
    ax.set_xlabel("Importance")
    ax.set_title(f"Feature Importance (top {top_n})")
    ax.grid(True, alpha=0.3, axis="x")
    fig.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=100)
        plt.close(fig)
    return fig


def plot_loss_ratio(
    actual: pl.Series,
    predicted: pl.Series,
    loss: pl.Series,
    premium: pl.Series,
    n_bins: int = 10,
    output_path: str | None = None,
) -> matplotlib.figure.Figure:
    """Loss ratio by predicted frequency/severity decile.

    Args:
        actual (pl.Series): Observed outcomes aligned with predictions.
        predicted (pl.Series): Predicted outcomes aligned with actual outcomes.
        loss (pl.Series): Observed claim loss used in the ratio.
        premium (pl.Series): Earned premium used as the ratio denominator.
        n_bins (int): Number of bins used to summarize predictions. Defaults to 10.
        output_path (Optional[str]): Optional file path for the generated figure.
    """
    import matplotlib.pyplot as plt

    p = _to_numpy(predicted)
    loss_np = _to_numpy(loss)
    prem_np = _to_numpy(premium)

    order = np.argsort(p)
    loss_s = loss_np[order]
    prem_s = prem_np[order]

    bins = np.array_split(np.arange(len(p)), n_bins)
    bin_labels = np.arange(1, n_bins + 1)
    loss_ratio = np.array([loss_s[b].sum() / max(prem_s[b].sum(), 1e-15) for b in bins])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(bin_labels, loss_ratio, color="steelblue", alpha=0.7)
    overall_lr = loss_np.sum() / max(prem_np.sum(), 1e-15)
    ax.axhline(
        overall_lr, color="red", linestyle="--", label=f"Overall LR = {overall_lr:.2%}"
    )
    ax.set_xlabel("Decile (sorted by predicted)")
    ax.set_ylabel("Loss Ratio")
    ax.set_title("Loss Ratio by Predicted Decile")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=100)
        plt.close(fig)
    return fig
