"""Reusable explanation tables and presentation figures."""

from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np
import polars as pl


def _save(fig, output_path):
    fig.tight_layout()
    if output_path is not None:
        fig.savefig(output_path, dpi=160, bbox_inches="tight")
    return fig


def _label(value):
    if value is None:
        return "missing"
    return f"{value:.5g}" if isinstance(value, (int, float, np.number)) else str(value)


def _metadata(directory, settings):
    Path(directory).mkdir(parents=True, exist_ok=True)
    (Path(directory) / "settings.json").write_text(
        json.dumps(settings, indent=2, default=lambda x: x.item() if isinstance(x, np.generic) else str(x))
    )


def _validate_axis_limits(limits, argument):
    """Normalize optional numeric plot bounds for storage and Matplotlib."""
    if limits is None:
        return None
    try:
        if isinstance(limits, (str, bytes)):
            raise ValueError
        bounds = list(limits)
        if len(bounds) != 2:
            raise ValueError
        bounds = [None if v is None else float(v) for v in bounds]
        if any(v is not None and not np.isfinite(v) for v in bounds):
            raise ValueError
        if all(v is not None for v in bounds) and bounds[0] >= bounds[1]:
            raise ValueError
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{argument} must be (lower, upper) with finite increasing bounds or None") from exc
    return bounds


def _set_plot_limits(ax, limits, *, vertical=False):
    """Apply display bounds with autoscale padding based on the capped span."""
    if limits is None or limits == [None, None]:
        return
    lower, upper = limits
    if vertical:
        get_limits, set_limits = ax.get_ylim, ax.set_ylim
        data_limits, margin = ax.dataLim.intervaly, ax.margins()[1]
    else:
        get_limits, set_limits = ax.get_xlim, ax.set_xlim
        data_limits, margin = ax.dataLim.intervalx, ax.margins()[0]
    if lower is None or upper is None:
        auto_lower, auto_upper = get_limits()
        auto_span = auto_upper - auto_lower
        if lower is None:
            data_lower = data_limits[0]
            lower = (max(auto_lower, data_lower - margin * (upper - data_lower))
                     if np.isfinite(data_lower) and data_lower < upper else upper - auto_span)
        else:
            data_upper = data_limits[1]
            upper = (min(auto_upper, data_upper + margin * (data_upper - lower))
                     if np.isfinite(data_upper) and data_upper > lower else lower + auto_span)
    set_limits(lower, upper)


def _outlier_limits(values, *, include_zero=False):
    """Return padded display bounds when a tail lies beyond the outer IQR fences."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 4:
        return None
    q1, q3 = np.quantile(values, [.25, .75], method="nearest")
    if q1 == q3:
        # A spike at zero is common in SHAP plots. Use the spread of the
        # remaining values so sparse effects do not all count as outliers.
        off_center = values[values != q1]
        if off_center.size > 1:
            tail_q1, tail_q3 = np.quantile(off_center, [.25, .75], method="nearest")
            q1, q3 = min(q1, tail_q1), max(q3, tail_q3)
    with np.errstate(over="ignore"):
        distance = 3 * (q3 - q1)
        inliers = values[(values >= q1 - distance) & (values <= q3 + distance)]
        if len(inliers) == len(values):
            return None
        lower, upper = float(inliers.min()), float(inliers.max())
        if include_zero:
            lower, upper = min(lower, 0.), max(upper, 0.)
        span = upper - lower
        padding = .05 * (span or abs(lower) or 1.)
        limits = [lower - padding, upper + padding]
    if np.isfinite(limits).all() and limits[0] < limits[1]:
        if values.min() < limits[0] or values.max() > limits[1]:
            return limits
    return None


def _label_clipped_outliers(ax):
    ax.set_title("Outliers clipped", loc="right", fontsize="small")


def _dependence_groups(x, contributions, numeric):
    rows = np.flatnonzero(np.isfinite(x) & np.isfinite(contributions))
    rows = rows[np.argsort(x[rows], kind="stable")]
    ordered = x[rows]
    boundaries = np.flatnonzero(ordered[1:] != ordered[:-1]) + 1
    if numeric:
        group_size = max(8, min(50, len(rows) // 10))
        # Only start a group at a new value so tied values stay together.
        buckets = boundaries // group_size
        boundaries = boundaries[np.diff(buckets, prepend=0) > 0]
    return np.split(rows, boundaries)


def _interaction_score(candidate, contributions, groups, categorical):
    score = 0.
    for rows in groups:
        rows = rows[np.isfinite(candidate[rows])]
        n = len(rows)
        if n < 4:
            continue
        x = candidate[rows]
        y = contributions[rows]
        if np.all(x == x[0]) or np.all(y == y[0]):
            continue
        y = y / np.max(np.abs(y))
        y -= y.mean()
        total = np.dot(y, y)
        if categorical:
            _, codes, counts = np.unique(x, return_inverse=True, return_counts=True)
            predictors = len(counts) - 1
            if n <= predictors + 1:
                continue
            sums = np.bincount(codes, weights=y)
            r_squared = np.dot(sums, sums / counts) / total
        else:
            predictors = 1
            x = x / np.max(np.abs(x))
            x -= x.mean()
            r_squared = np.dot(x, y)**2 / (np.dot(x, x) * total)
        # Weight by observed pairs. Missing values and unusable groups add no evidence.
        adjusted = 1 - (1 - min(r_squared, 1.)) * (n - 1) / (n - predictors - 1)
        score += n * max(adjusted, 0.)
    return score


@dataclass
class EffectResult:
    """PDP/ICE predictions or centered ALE effects, plus empirical support.

    Parameters
    ----------
    table : polars.DataFrame
        Grid coordinates and predictions/effects; ICE also includes sample-row
        and original-population row indices.
    support : polars.DataFrame
        Observed grid/bin row counts, weights, and unsupported-cell indicators.
    settings : dict
        Calculation method, feature metadata, prediction units, sampling,
        averaging weights, and plotting options produced by the report.
    """

    table: pl.DataFrame
    support: pl.DataFrame
    settings: dict

    def plot(self, output_path=None, *, xlim=None, ylim=None, cap_outliers=True):
        """Plot stored effects with observed support, without recalculating them.

        Parameters
        ----------
        output_path : str or pathlib.Path, optional
            File to save the figure to; its suffix selects the image format.
            None returns the figure without saving. Parent directory must exist.
        xlim : pair of float or None, optional
            Displayed variable-axis bounds for a one-feature numeric plot, e.g.
            (0, 2) or (None, 2) to cap only the upper end. None uses the bounds
            stored by ``ale(xlim=...)``, or automatic limits if absent. Overrides
            affect this figure only; calculations, binning, centering, support,
            and stored tables stay unchanged. Use (None, None) for full-range
            limits even when the result has stored bounds. Not supported for
            categorical plots or two-feature heatmaps.
        ylim : pair of float or None, optional
            Displayed prediction or effect bounds for a one-feature plot.
            Use None for either bound to keep that end automatic.
        cap_outliers : bool, default=True
            Clip extreme values on numeric plot axes without explicit limits.
            For two-feature heatmaps, cap the effect color scale.

        Returns
        -------
        matplotlib.figure.Figure
            Curve, ICE profiles, or two-feature heatmap with support counts.
            ICE displays at most settings['display_rows'] seeded sample curves;
            this does not remove calculated rows from ``table``.
        """
        import matplotlib.pyplot as plt

        features = self.settings["features"]
        kind = self.settings["method"]
        x_limits = _validate_axis_limits(self.settings.get("xlim") if xlim is None else xlim, "xlim")
        y_limits = _validate_axis_limits(ylim, "ylim")
        if x_limits is not None and (len(features) != 1 or
                                    self.settings["feature_metadata"][features[0]]["kind"] != "numeric"):
            raise ValueError("xlim requires a one-feature numeric plot")
        if y_limits is not None and len(features) != 1:
            raise ValueError("ylim requires a one-feature effect plot")
        value_column = "effect" if kind == "ale" else "prediction"
        fig, (ax, density) = plt.subplots(2, 1, figsize=(8, 6), height_ratios=[4, 1])
        x_cap, y_cap = None, None
        if len(features) == 2:
            xs = self.table["value"].unique(maintain_order=True).to_list()
            ys = self.table["value_2"].unique(maintain_order=True).to_list()
            z = np.full((len(ys), len(xs)), np.nan)
            for row in self.table.iter_rows(named=True):
                z[ys.index(row["value_2"]), xs.index(row["value"])] = row[value_column]
            color_limits = _outlier_limits(z, include_zero=kind == "ale") if cap_outliers else None
            color_options = {}
            extend = "neither"
            if color_limits is not None:
                lower, upper = color_limits
                color_options = dict(vmin=lower, vmax=upper)
                below, above = np.nanmin(z) < lower, np.nanmax(z) > upper
                extend = "both" if below and above else "min" if below else "max"
            im = ax.imshow(z, origin="lower", aspect="auto", **color_options)
            ax.set_xticks(range(len(xs)), [_label(v) for v in xs], rotation=45, ha="right")
            ax.set_yticks(range(len(ys)), [_label(v) for v in ys])
            ax.set_ylabel(features[1])
            fig.colorbar(im, ax=ax, extend=extend,
                         label=self.settings["units"] + (" (centered effect)" if kind == "ale" else ""))
            for cell in self.support.filter(pl.col("unsupported")).iter_rows(named=True):
                ax.scatter(xs.index(cell["value"]), ys.index(cell["value_2"]), color="white", edgecolors="black", marker="X", s=55)
        else:
            values = self.table["value"].unique(maintain_order=True).to_list()
            numeric = self.settings["feature_metadata"][features[0]]["kind"] == "numeric"
            x = np.asarray(values, dtype=float) if numeric else np.arange(len(values))
            if cap_outliers and numeric and x_limits is None:
                x_cap = _outlier_limits(x)
            if kind == "ice":
                ids = self.table["row"].unique(maintain_order=True).to_list()
                cap = self.settings.get("display_rows", 100)
                ids = np.random.default_rng(self.settings["seed"]).choice(ids, min(cap, len(ids)), replace=False)
                displayed = []
                for row_id in ids:
                    y = self.table.filter(pl.col("row") == int(row_id))[value_column]
                    displayed.append(y.to_numpy())
                    if numeric:
                        ax.plot(x, y, alpha=.25)
                    else:
                        ax.scatter(x, y, alpha=.25, s=12)
                y_values = np.concatenate(displayed) if displayed else []
            else:
                y_values = self.table[value_column].to_numpy()
                if numeric:
                    ax.plot(x, self.table[value_column], marker="o")
                else:
                    ax.scatter(x, self.table[value_column])
            if cap_outliers and y_limits is None:
                y_cap = _outlier_limits(y_values, include_zero=kind == "ale" or self.settings.get("centered"))
            if not numeric:
                ax.set_xticks(x, [_label(v) for v in values], rotation=45, ha="right")
            ax.set_ylabel(self.settings["units"] + (" (centered difference)" if kind == "ale" or self.settings.get("centered") else ""))
        if x_limits is not None:
            ax.set_xlim(*x_limits)
        else:
            _set_plot_limits(ax, x_cap)
        _set_plot_limits(ax, y_cap if y_limits is None else y_limits, vertical=True)
        if x_cap is not None or y_cap is not None:
            _label_clipped_outliers(ax)
        ax.set_xlabel(features[0])
        ax.set_title(f"{kind.upper()} — {self.settings['prediction_type']}")
        if "count" in self.support.columns:
            colors = ["tomato" if unsupported else "gray" for unsupported in self.support["unsupported"]]
            density.bar(np.arange(self.support.height), self.support["count"], color=colors)
            absent = np.flatnonzero(self.support["unsupported"].to_numpy())
            if len(absent):
                density.scatter(absent, np.zeros(len(absent)), color="tomato", marker="x", label="No observed support")
                density.legend(fontsize="small")
            density.set_ylabel("Rows")
            density.set_xlabel("Grid/bin support (table order)")
        else:
            density.set_axis_off()
        return _save(fig, output_path)

    def export(self, directory):
        """Write effect tables, settings, and figures from this stored result.

        Parameters
        ----------
        directory : str or pathlib.Path
            Destination directory, created with parents if needed. Writes
            effects.csv, support.csv, settings.json, effect.png, and effect.svg.
            Existing files with these names are overwritten.
            Plot errors are printed to stderr. Tables and settings are written
            before the figures are attempted.

        Returns
        -------
        None
        """
        from .export import _save_plot

        _metadata(directory, self.settings)
        self.table.write_csv(Path(directory) / "effects.csv")
        self.support.write_csv(Path(directory) / "support.csv")
        title = f"{self.settings['method'].upper()}: {', '.join(self.settings['features'])}"
        _save_plot(self.plot, Path(directory) / "effect", title)


@dataclass
class ShapResult:
    """Long-form signed contributions and independently checked predictions.

    Parameters
    ----------
    contributions : polars.DataFrame
        Signed contribution for each repeat, sample-row index, and feature.
    predictions : polars.DataFrame
        Per-repeat/per-row baseline, prediction, reconstruction residual, and
        source_row index in the original explanation population.
    samples : polars.DataFrame
        Explained feature values in sampled-row order, without repeat duplication.
    settings : dict
        Prediction scale/units, feature metadata, engine, and sampling settings.
    weights : numpy.ndarray
        Nonnegative averaging weights aligned to samples, used for summaries.

    Notes
    -----
    Summary, plotting, and export methods reuse these tables without recalculating
    SHAP. Keep a cached result unchanged when sharing it through a report.
    """

    contributions: pl.DataFrame
    predictions: pl.DataFrame
    samples: pl.DataFrame
    settings: dict
    weights: np.ndarray = field(repr=False)

    def _label_plot(self, ax):
        if self.settings.get("display_label"):
            ax.set_title(self.settings["display_label"])

    def _grouped(self, groups=None):
        frame = self.contributions
        if not groups:
            return frame
        mapping = {}
        features = set(frame["feature"].unique())
        for group, members in groups.items():
            for name in members:
                if name not in features or name in mapping:
                    raise ValueError(f"Unknown or overlapping display-group feature: {name}")
                mapping[name] = group
        remaining = features - mapping.keys()
        if set(groups) & remaining:
            raise ValueError("Display-group names collide with ungrouped features")
        return frame.with_columns(pl.col("feature").replace(mapping)).group_by(
            "repeat", "row", "feature", maintain_order=True
        ).agg(pl.col("contribution").sum())

    def summary(self, groups=None):
        """Summarize weighted feature importance across rows and repeats.

        Parameters
        ----------
        groups : mapping of str to sequence of str, optional
            Display-group name to feature names. Contributions are summed with
            their signs within each row/repeat before taking absolute values.
            Features must exist and belong to at most one group; group names must
            not collide with ungrouped features. Other features remain separate.
            None summarizes individual features. Does not recalculate SHAP.

        Returns
        -------
        polars.DataFrame
            Sorted by descending mean_abs_contribution. Includes weighted signed
            mean_contribution and repeat_std, the population standard deviation
            of each repeat's weighted mean absolute contribution.
        """
        frame = self._grouped(groups)
        records = []
        for name in frame["feature"].unique(maintain_order=True):
            selected = frame.filter(pl.col("feature") == name)
            row_values = selected.group_by("row").agg(pl.col("contribution").mean()).sort("row")
            run_scores = []
            for repeat in selected["repeat"].unique():
                values = selected.filter(pl.col("repeat") == repeat).sort("row")["contribution"].to_numpy()
                run_scores.append(np.average(np.abs(values), weights=self.weights))
            records.append({"feature": name, "mean_abs_contribution": float(np.mean(run_scores)),
                            "mean_contribution": float(np.average(row_values["contribution"], weights=self.weights)),
                            "repeat_std": float(np.std(run_scores))})
        return pl.DataFrame(records).sort("mean_abs_contribution", descending=True)

    def segment_summary(self, segments):
        """Summarize stored SHAP contributions within population segments.

        Parameters
        ----------
        segments : sequence
            One label per explained sample, in ``samples`` order, rather than
            one per original input row or per repeat. Labels are cast to strings
            and reused across repeats. Use predictions['source_row'] from a
            single repeat, ordered by row, to map original-population labels
            to the selected samples.

        Returns
        -------
        polars.DataFrame
            Per-segment/per-feature weighted mean absolute contribution, weighted
            signed mean contribution, and unique sample count. Averages include
            all repeats; means are null for segments with zero total weight.
        """
        if len(segments) != self.samples.height:
            raise ValueError("Segments must align with explained samples")
        labels = pl.Series("segment", segments).cast(pl.String).to_list()
        frame = self.contributions.with_columns(
            pl.Series("segment", [labels[r] for r in self.contributions["row"]]),
            pl.Series("weight", [self.weights[r] for r in self.contributions["row"]]),
        )
        return frame.group_by("segment", "feature").agg(
            pl.when(pl.col("weight").sum() > 0).then(
                (pl.col("contribution").abs() * pl.col("weight")).sum() / pl.col("weight").sum()
            ).otherwise(None).alias("mean_abs_contribution"),
            pl.when(pl.col("weight").sum() > 0).then(
                (pl.col("contribution") * pl.col("weight")).sum() / pl.col("weight").sum()
            ).otherwise(None).alias("mean_contribution"),
            pl.col("row").n_unique().alias("n_rows"),
        )

    def plot_importance(self, top_n=20, groups=None, output_path=None, *, xlim=None, cap_outliers=True):
        """Plot a horizontal bar chart of weighted mean absolute SHAP values.

        Parameters
        ----------
        top_n : int, default=20
            Number of highest-importance features or display groups to show.
        groups : mapping of str to sequence of str, optional
            Display-group name to nonoverlapping existing feature names. Signed
            contributions are summed per row/repeat before computing importance;
            ungrouped features remain separate. See ``summary()``.
        output_path : str or pathlib.Path, optional
            Image file to save; suffix selects format. Parent must exist.
            None returns the figure without saving.
        xlim : pair of float or None, optional
            Displayed bounds for mean absolute contributions. Use None for
            either bound to keep that end automatic.
        cap_outliers : bool, default=True
            Clip extreme bar lengths when xlim is omitted.

        Returns
        -------
        matplotlib.figure.Figure
            Importance chart built from stored contributions and summary weights.
        """
        import matplotlib.pyplot as plt

        limits = _validate_axis_limits(xlim, "xlim")
        table = self.summary(groups).head(top_n).reverse()
        fig, ax = plt.subplots(figsize=(8, max(4, table.height * .3)))
        ax.barh(table["feature"], table["mean_abs_contribution"])
        if cap_outliers and limits is None:
            limits = _outlier_limits(table["mean_abs_contribution"], include_zero=True)
            if limits is not None:
                limits[0] = 0.
                _label_clipped_outliers(ax)
        _set_plot_limits(ax, limits)
        ax.set_xlabel(f"Mean absolute SHAP contribution ({self.settings['units']})")
        self._label_plot(ax)
        return _save(fig, output_path)

    def plot_beeswarm(self, top_n=20, output_path=None, *, xlim=None, cap_outliers=True):
        """Plot per-row SHAP contributions colored by feature values.

        Parameters
        ----------
        top_n : int, default=20
            Number of features to show, ranked by weighted mean absolute SHAP.
            Each dot uses a row's contribution averaged across repeats; points
            are not sampled or sized by averaging weights.
        output_path : str or pathlib.Path, optional
            Image file to save; suffix selects format. Parent must exist.
            None returns the figure without saving.
        xlim : pair of float or None, optional
            Displayed bounds for signed contributions. Use None for either
            bound to keep that end automatic. Point packing uses visible values.
        cap_outliers : bool, default=True
            Clip extreme contributions when xlim is omitted.

        Returns
        -------
        matplotlib.figure.Figure
            Beeswarm of stored contributions with a relative color scale for
            each feature. Categories use ordered display codes for coloring.
        """
        import matplotlib.pyplot as plt
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import Normalize

        limits = _validate_axis_limits(xlim, "xlim")
        names = self.summary().head(top_n)["feature"].to_list()[::-1]
        values_by_feature = [
            self.contributions.filter(pl.col("feature") == name).group_by("row").agg(
                pl.col("contribution").mean()).sort("row")["contribution"].to_numpy()
            for name in names
        ]
        fig, ax = plt.subplots(figsize=(8, max(4, len(names) * .35)))
        if cap_outliers and limits is None and values_by_feature:
            limits = _outlier_limits(np.concatenate(values_by_feature), include_zero=True)
            if limits is not None:
                _label_clipped_outliers(ax)
        cmap = "coolwarm"
        alpha = .65
        for index, (name, values) in enumerate(zip(names, values_by_feature)):
            color = self.samples[name]
            if color.dtype.is_numeric() and self.settings["feature_metadata"][name]["kind"] == "numeric":
                colors = color.cast(pl.Float64).to_numpy().copy()
                colors[~np.isfinite(colors)] = np.nan
            else:
                colors = color.cast(pl.String).fill_null("missing").rank("dense").to_numpy()
            # Keep off-screen outliers out of the bins used to pack visible points.
            visible = np.arange(len(values))
            if limits is not None:
                lower, upper = limits
                visible = np.flatnonzero((values >= (-np.inf if lower is None else lower)) &
                                         (values <= (np.inf if upper is None else upper)))
            offsets = np.zeros(len(values))
            if visible.size:
                shown = values[visible]
                width = np.ptp(shown)
                bins = np.floor((shown - shown.min()) / (width if width else 1) * 40).astype(int)
                for cell in np.unique(bins):
                    positions = visible[bins == cell]
                    steps = np.arange(len(positions))
                    offsets[positions] = np.where(steps % 2, -(steps + 1) // 2, steps // 2)
            offsets *= .3 / max(1, np.abs(offsets).max())
            ax.scatter(values, index + offsets, c=colors, cmap=cmap, s=12, alpha=alpha, plotnonfinite=True)
        if names:
            color_scale = ScalarMappable(norm=Normalize(0, 1), cmap=cmap)
            colorbar = fig.colorbar(color_scale, ax=ax, alpha=alpha,
                                    label="Feature value or level (per feature)")
            colorbar.set_ticks([0, 1], labels=["Low", "High"])
        ax.set_yticks(range(len(names)), names)
        ax.axvline(0, color="gray", linewidth=.7)
        _set_plot_limits(ax, limits)
        ax.set_xlabel(f"SHAP contribution ({self.settings['units']})")
        self._label_plot(ax)
        return _save(fig, output_path)

    def plot_waterfall(self, row=0, repeat=0, top_n=20, output_path=None, *, xlim=None):
        """Show how signed contributions connect one baseline to its prediction.

        Parameters
        ----------
        row : int, default=0
            Zero-based index within ``samples``, not the original input row
            number. The corresponding prediction records its ``source_row``.
        repeat : int, default=0
            Zero-based SHAP repeat to display. Unknown row/repeat pairs raise
            ValueError; contributions are not averaged across repeats here.
        top_n : int or None, default=20
            Number of largest absolute contributions shown individually. Any
            remaining features form an additional signed-sum 'Other' bar.
            None shows all features; a truncation limit must be positive.
        output_path : str or pathlib.Path, optional
            Image file to save; suffix selects format. Parent must exist.
            None returns the figure without saving.
        xlim : pair of float or None, optional
            Displayed bounds on the stored prediction scale, including the
            baseline and signed steps. Use None to keep either end automatic.

        Returns
        -------
        matplotlib.figure.Figure
            Waterfall with baseline and final prediction on the stored scale.
        """
        import matplotlib.pyplot as plt

        limits = _validate_axis_limits(xlim, "xlim")
        table = self.contributions.filter((pl.col("row") == row) & (pl.col("repeat") == repeat))
        pred = self.predictions.filter((pl.col("row") == row) & (pl.col("repeat") == repeat))
        if pred.height != 1:
            raise ValueError("Unknown row/repeat")
        base = pred["base_value"][0]
        table = table.sort(pl.col("contribution").abs(), descending=True)
        values = table["contribution"].to_numpy()
        labels = table["feature"].to_list()
        if top_n is not None and len(values) > top_n:
            if top_n < 1:
                raise ValueError("top_n must be positive")
            labels = labels[:top_n] + [f"Other {len(values) - top_n} features"]
            values = np.r_[values[:top_n], values[top_n:].sum()]
        starts = base + np.r_[0, np.cumsum(values)[:-1]]
        fig, ax = plt.subplots(figsize=(9, max(4, len(labels) * .3)))
        ax.barh(labels, values, left=starts, color=np.where(values >= 0, "tomato", "steelblue"))
        ax.axvline(base, color="gray", linestyle="--", label=f"Reference {base:.5g}")
        final = pred["prediction"][0]
        ax.axvline(final, color="black", label=f"{self.settings.get('score_label', 'Prediction')} {final:.5g}")
        _set_plot_limits(ax, limits)
        ax.set_xlabel(self.settings["units"])
        self._label_plot(ax)
        ax.legend()
        return _save(fig, output_path)

    def _dependence_color(self, feature, x_values, contributions, numeric):
        groups = _dependence_groups(np.asarray(x_values), contributions, numeric)
        metadata = self.settings["feature_metadata"]
        best_score = 0.
        color_by, color = None, None
        for name in self.samples.columns:
            if name == feature:
                continue
            series = self.samples[name]
            categorical = (metadata.get(name, {}).get("kind") == "categorical"
                           or not series.dtype.is_numeric())
            if categorical:
                if series.dtype.is_float():
                    series = series.set(~series.is_finite(), None)
                series = series.cast(pl.String).rank("dense")
            candidate = series.cast(pl.Float64).to_numpy()
            score = _interaction_score(candidate, contributions, groups, categorical)
            if score > best_score:
                best_score = score
                color_by, color = name, candidate
        return color_by, color

    def plot_dependence(self, feature, color_by=None, output_path=None, *, auto_color=False,
                        xlim=None, ylim=None, cap_outliers=True):
        """Plot a feature's observed values against its stored SHAP contributions.

        Parameters
        ----------
        feature : str
            Explained feature name present in ``samples`` and ``contributions``.
            Each sample's contribution is averaged across repeats. This plots
            SHAP values; it does not calculate a partial dependence curve.
        color_by : str, optional
            Feature in ``samples`` used to color points. Numeric values are used
            directly and categorical values use display codes. An explicit
            feature takes precedence over automatic selection.
        output_path : str or pathlib.Path, optional
            Image file to save; suffix selects format. Parent must exist.
            None returns the figure without saving.
        auto_color : bool, default=False
            With ``color_by=None``, select the other feature most associated
            with SHAP contributions within groups of similar plotted values.
            This exploratory ranking uses the plotted sample. If no candidate
            scores above zero, use a single color.
        xlim : pair of float or None, optional
            Displayed feature bounds for a numeric feature.
        ylim : pair of float or None, optional
            Displayed bounds for signed contributions. Use None for either
            bound to keep that end automatic.
        cap_outliers : bool, default=True
            Clip extreme feature values and contributions on axes whose limits
            are omitted.

        Returns
        -------
        matplotlib.figure.Figure
            Scatter plot on the stored prediction scale, with categorical axis
            labels and a color bar where applicable.
        """
        import matplotlib.pyplot as plt

        x_limits = _validate_axis_limits(xlim, "xlim")
        y_limits = _validate_axis_limits(ylim, "ylim")
        values = self.contributions.filter(pl.col("feature") == feature).group_by("row").agg(
            pl.col("contribution").mean()).sort("row")
        if not values.height:
            raise ValueError(f"Unknown feature {feature}")
        contributions = values["contribution"].to_numpy()
        x = self.samples[feature]
        numeric = self.settings["feature_metadata"][feature]["kind"] == "numeric"
        if numeric:
            x_values = x.to_numpy()
            labels = None
        else:
            if x_limits is not None:
                raise ValueError("xlim requires a numeric feature")
            levels = x.cast(pl.String).fill_null("missing")
            labels = levels.unique(maintain_order=True).to_list()
            codes = {label: index for index, label in enumerate(labels)}
            x_values = [codes[level] for level in levels]
        color = None
        selected_automatically = auto_color and color_by is None
        cmap = None
        if color_by:
            series = self.samples[color_by]
            color = series.to_numpy() if series.dtype.is_numeric() else series.cast(pl.String).fill_null("missing").rank("dense").to_numpy()
            cmap = "viridis"
        elif selected_automatically:
            color_by, color = self._dependence_color(feature, x_values, contributions, numeric)
            if color is not None:
                cmap = plt.get_cmap("viridis").with_extremes(bad="gray")
        fig, ax = plt.subplots(figsize=(8, 5))
        dots = ax.scatter(x_values, contributions, c=color, cmap=cmap, plotnonfinite=selected_automatically)
        if color is not None:
            fig.colorbar(dots, ax=ax, label=color_by + " (category codes where applicable)")
        if labels is not None:
            ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
        x_cap = _outlier_limits(x_values) if cap_outliers and numeric and x_limits is None else None
        y_cap = _outlier_limits(contributions, include_zero=True) if cap_outliers and y_limits is None else None
        _set_plot_limits(ax, x_cap if x_limits is None else x_limits)
        _set_plot_limits(ax, y_cap if y_limits is None else y_limits, vertical=True)
        if x_cap is not None or y_cap is not None:
            _label_clipped_outliers(ax)
        ax.set_xlabel(feature)
        ax.set_ylabel(f"SHAP contribution ({self.settings['units']})")
        self._label_plot(ax)
        return _save(fig, output_path)

    def export(self, directory, *, include_dependence=False, auto_color=False):
        """Write stored SHAP tables, settings, and figures to disk.

        Parameters
        ----------
        directory : str or pathlib.Path
            Destination directory, created with parents if needed. Writes
            contributions.csv, predictions.csv, samples.csv, importance.csv,
            settings.json, and importance/beeswarm figures in PNG and SVG.
            Existing files with these names are overwritten. Does not recalculate
            SHAP; figures and importance use the stored contributions.
            Use a path ending in ``.xlsx`` to write one workbook with summaries,
            samples, settings and embedded figures. The row-level contributions
            and predictions are available in the folder export. Excel requires
            the ``excel`` extra.
            Individual plot failures are printed to stderr and export continues.
        include_dependence : bool, default=False
            Include an individual SHAP dependence plot for every feature.
        auto_color : bool, default=False
            Automatically choose a coloring feature for each dependence plot.

        Returns
        -------
        None
        """
        from .export import export_explanations

        export_explanations(self, directory, include_dependence=include_dependence, auto_color=auto_color)
