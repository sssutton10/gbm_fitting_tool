"""Reusable explanation tables and presentation figures."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import partial
import json
from numbers import Real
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


def _validate_missing_value(missing_value):
    """Accept a finite numeric sentinel or a mapping of feature names to sentinels."""
    sentinels = missing_value.values() if isinstance(missing_value, Mapping) else [missing_value]
    for sentinel in sentinels:
        if sentinel is not None and (not isinstance(sentinel, Real) or isinstance(sentinel, bool)
                                     or not np.isfinite(float(sentinel))):
            raise ValueError("missing_value must be a finite number or a mapping of features to finite numbers")
    return dict(missing_value) if isinstance(missing_value, Mapping) else missing_value


def _feature_missing_value(missing_value, name):
    return missing_value.get(name) if isinstance(missing_value, Mapping) else missing_value


def _sentinel_at_precision(sentinel, dtype):
    if sentinel is not None and dtype == np.float32:
        with np.errstate(over="ignore"):
            rounded = float(np.float32(sentinel))
        if np.isfinite(rounded):
            return rounded
    return sentinel


def _sentinel_mask(values, sentinel):
    # Match the precision of model inputs encoded as Float32.
    if sentinel is None:
        return np.zeros(len(values), dtype=bool)
    if values.dtype.kind == "O":
        values = values.astype(float)
    sentinel = _sentinel_at_precision(sentinel, values.dtype)
    return np.isfinite(values) & (values == sentinel)


def _position_missing(values, missing):
    """Give missing values a distinct coordinate below the finite observed range."""
    if not missing.any():
        return values, None
    observed = values[np.isfinite(values) & ~missing]
    position = 0.
    if observed.size:
        lower, upper = float(observed.min()), float(observed.max())
        span = .1 * upper - .1 * lower
        position = lower - (span or .05 * abs(lower) or 1.)
        if not np.isfinite(position) or position >= lower:
            position = np.nextafter(lower, -np.inf)
    return np.where(missing, position, values), position


def _label_missing_tick(ax, position):
    if position is None:
        return
    from matplotlib.ticker import AutoLocator, ScalarFormatter

    class MissingLocator(AutoLocator):
        def __call__(self):
            ticks = super().__call__()
            lower, upper = sorted(self.axis.get_view_interval())
            if not lower <= position <= upper:
                return ticks
            # Leave room between the Missing label and nearby numeric labels.
            spacing = .06 * (upper - lower)
            return np.sort(np.r_[ticks[np.abs(ticks - position) >= spacing], position])

    class MissingFormatter(ScalarFormatter):
        def __call__(self, value, pos=None):
            return "Missing" if value == position else super().__call__(value, pos)

    ax.xaxis.set_major_locator(MissingLocator())
    ax.xaxis.set_major_formatter(MissingFormatter())


def _include_missing_tick(limits, position):
    if limits is not None and position is not None:
        padding = .05 * limits[1] - .05 * position
        limits[0] = min(limits[0], position - padding)
    return limits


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


def _clip_plot_text(ax):
    """Keep SHAP value annotations inside a manually limited plotting area."""
    for annotation in ax.texts:
        annotation.set_clip_box(ax.bbox)
        annotation.set_clip_on(True)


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

    def plot(self, output_path=None, *, xlim=None, ylim=None, cap_outliers=False, missing_value=None):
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
        cap_outliers : bool, default=False
            Clip extreme values on numeric plot axes without explicit limits.
            For two-feature heatmaps, cap the effect color scale.
        missing_value : number or mapping, optional
            Numeric sentinel or feature-to-sentinel mapping. A matching grid
            value is labeled Missing and placed below the observed numeric
            coordinates on curves. None uses the result's stored setting.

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
        missing_value = _validate_missing_value(self.settings.get("missing_value") if missing_value is None
                                                else missing_value)
        metadata = self.settings["feature_metadata"]
        sentinels = [_feature_missing_value(missing_value, feature) if metadata[feature]["kind"] == "numeric"
                     else None for feature in features]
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
        missing_position = None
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
            ax.set_xticks(range(len(xs)), ["Missing" if v == sentinels[0] and v is not None else _label(v)
                                            for v in xs], rotation=45, ha="right")
            ax.set_yticks(range(len(ys)), ["Missing" if v == sentinels[1] and v is not None else _label(v)
                                            for v in ys])
            ax.set_ylabel(features[1])
            fig.colorbar(im, ax=ax, extend=extend,
                         label=self.settings["units"] + (" (centered effect)" if kind == "ale" else ""))
            for cell in self.support.filter(pl.col("unsupported")).iter_rows(named=True):
                ax.scatter(xs.index(cell["value"]), ys.index(cell["value_2"]), color="white", edgecolors="black", marker="X", s=55)
        else:
            values = self.table["value"].unique(maintain_order=True).to_list()
            numeric = metadata[features[0]]["kind"] == "numeric"
            x = np.asarray(values, dtype=float) if numeric else np.arange(len(values))
            order = slice(None)
            if numeric and sentinels[0] is not None:
                x, missing_position = _position_missing(x, _sentinel_mask(x, sentinels[0]))
                if missing_position is not None:
                    order = np.argsort(x)
            if cap_outliers and numeric and x_limits is None:
                x_cap = _include_missing_tick(_outlier_limits(x[x != missing_position]), missing_position)
            if kind == "ice":
                ids = self.table["row"].unique(maintain_order=True).to_list()
                cap = self.settings.get("display_rows", 100)
                ids = np.random.default_rng(self.settings["seed"]).choice(ids, min(cap, len(ids)), replace=False)
                displayed = []
                for row_id in ids:
                    y = self.table.filter(pl.col("row") == int(row_id))[value_column]
                    displayed.append(y.to_numpy())
                    if numeric:
                        ax.plot(x[order], y.to_numpy()[order], alpha=.25)
                    else:
                        ax.scatter(x, y, alpha=.25, s=12)
                y_values = np.concatenate(displayed) if displayed else []
            else:
                y_values = self.table[value_column].to_numpy()
                if numeric:
                    ax.plot(x[order], y_values[order], marker="o")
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
        _label_missing_tick(ax, missing_position)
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

    def export(self, directory, *, xlim=None, ylim=None, cap_outliers=False, missing_value=None):
        """Write effect tables, settings, and figures from this stored result.

        Parameters
        ----------
        directory : str or pathlib.Path
            Destination directory, created with parents if needed. Writes
            effects.csv, support.csv, settings.json, effect.png, and effect.svg.
            Existing files with these names are overwritten.
            Plot errors are printed to stderr. Tables and settings are written
            before the figures are attempted.
        xlim, ylim, cap_outliers, missing_value : optional
            Display options forwarded to ``plot()``.

        Returns
        -------
        None
        """
        from .export import _save_plot

        _metadata(directory, self.settings)
        self.table.write_csv(Path(directory) / "effects.csv")
        self.support.write_csv(Path(directory) / "support.csv")
        title = f"{self.settings['method'].upper()}: {', '.join(self.settings['features'])}"
        plot = partial(self.plot, xlim=xlim, ylim=ylim, cap_outliers=cap_outliers, missing_value=missing_value)
        _save_plot(plot, Path(directory) / "effect", title)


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

    def plot_importance(self, top_n=20, groups=None, output_path=None, *, xlim=None, cap_outliers=False):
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
        cap_outliers : bool, default=False
            Clip extreme bar lengths when xlim is omitted.

        Returns
        -------
        matplotlib.figure.Figure
            Importance chart built from stored contributions and summary weights.
        """
        import matplotlib.pyplot as plt
        import shap

        limits = _validate_axis_limits(xlim, "xlim")
        table = self.summary(groups).head(top_n)
        values = table["mean_abs_contribution"].to_numpy()
        fig, ax = plt.subplots(figsize=(8, max(4, table.height * .3)))
        if table.height:
            explanation = shap.Explanation(values=values, feature_names=table["feature"].to_list())
            shap.plots.bar(explanation, max_display=table.height, show_data=False, show=False)
        if cap_outliers and limits is None:
            limits = _outlier_limits(values, include_zero=True)
            if limits is not None:
                limits[0] = 0.
                _label_clipped_outliers(ax)
        _set_plot_limits(ax, limits)
        if limits is not None and limits != [None, None]:
            _clip_plot_text(ax)
        ax.set_xlabel(f"Mean absolute SHAP contribution ({self.settings['units']})")
        self._label_plot(ax)
        return _save(fig, output_path)

    def _plot_data(self, names, missing_value, *, position_missing=False):
        """Encode categorical values for SHAP and retain readable display labels."""
        numeric_data, display_data = [], []
        missing_positions = {}
        metadata = self.settings.get("feature_metadata", {})
        for name in names:
            feature = self.samples[name]
            kind = metadata.get(name, {}).get("kind")
            if feature.dtype.is_numeric() and kind != "categorical":
                values = feature.cast(pl.Float64).to_numpy().copy()
                values[~np.isfinite(values)] = np.nan
                sentinel = _feature_missing_value(missing_value, name)
                if sentinel is not None:
                    missing = _sentinel_mask(feature.to_numpy(), sentinel) | np.isnan(values)
                    if position_missing:
                        values, missing_positions[name] = _position_missing(values, missing)
                    else:
                        values[missing] = np.nan
                display = values.astype(object)
                if not np.isfinite(values).any():
                    values[:] = 0.
                    display[:] = "missing"
            else:
                labels = feature.cast(pl.String)
                if feature.dtype.is_float():
                    labels = labels.set(~feature.is_finite(), None)
                labels = labels.fill_null("missing")
                values = labels.rank("dense").to_numpy().astype(float) - 1
                display = labels.to_numpy()
            numeric_data.append(values)
            display_data.append(display)
        return np.column_stack(numeric_data), np.column_stack(display_data), missing_positions

    def plot_beeswarm(self, top_n=20, output_path=None, *, xlim=None, cap_outliers=False, missing_value=None):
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
            bound to keep that end automatic. Off-screen points are bounded
            for packing.
        cap_outliers : bool, default=False
            Clip extreme contributions when xlim is omitted.
        missing_value : number or mapping, optional
            Numeric sentinel or feature-to-sentinel mapping for the feature
            colors. Missing values use a neutral color.

        Returns
        -------
        matplotlib.figure.Figure
            Beeswarm of stored contributions with a relative color scale for
            each numeric feature. SHAP uses a neutral color for categories.
        """
        import matplotlib.pyplot as plt
        import shap

        limits = _validate_axis_limits(xlim, "xlim")
        missing_value = _validate_missing_value(missing_value)
        names = self.summary().head(top_n)["feature"].to_list()
        fig, ax = plt.subplots(figsize=(8, max(4, len(names) * .35)))
        if names:
            averaged = self.contributions.filter(pl.col("feature").is_in(names)).group_by(
                "row", "feature"
            ).agg(pl.col("contribution").mean())
            values = (averaged.pivot(on="feature", index="row", values="contribution")
                      .sort("row").select(names).to_numpy())
            _, display, _ = self._plot_data(names, missing_value)
            if cap_outliers and limits is None:
                limits = _outlier_limits(values, include_zero=True)
                if limits is not None:
                    _label_clipped_outliers(ax)
            if limits is not None:
                lower, upper = limits
                # Bound invisible points in the plotting copy so extreme values
                # cannot compress SHAP's horizontal bins.
                lower = -np.inf if lower is None else np.nextafter(lower, -np.inf)
                upper = np.inf if upper is None else np.nextafter(upper, np.inf)
                values = np.clip(values, lower, upper)
            explanation = shap.Explanation(values=values, data=display, feature_names=names)
            shap.plots.beeswarm(explanation, max_display=len(names), order=np.arange(len(names)),
                                show=False)
        _set_plot_limits(ax, limits)
        ax.set_xlabel(f"SHAP contribution ({self.settings['units']})")
        self._label_plot(ax)
        return _save(fig, output_path)

    def plot_waterfall(self, row=0, repeat=0, top_n=20, output_path=None, *, xlim=None, missing_value=None):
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
        missing_value : number or mapping, optional
            Numeric sentinel or feature-to-sentinel mapping for value labels.

        Returns
        -------
        matplotlib.figure.Figure
            Waterfall with baseline and final prediction on the stored scale.
        """
        import matplotlib.pyplot as plt
        import shap

        limits = _validate_axis_limits(xlim, "xlim")
        selected = (pl.col("row") == row) & (pl.col("repeat") == repeat)
        table = self.contributions.filter(selected)
        pred = self.predictions.filter(selected)
        if pred.height != 1:
            raise ValueError("Unknown row/repeat")
        if top_n is not None and top_n < 1:
            raise ValueError("top_n must be positive")
        labels = table["feature"].to_list()
        sample = self.samples.select(labels).row(row)
        display = np.asarray(["missing" if value is None else value for value in sample], dtype=object)
        missing_value = _validate_missing_value(missing_value)
        metadata = self.settings.get("feature_metadata", {})
        for index, name in enumerate(labels):
            sentinel = _feature_missing_value(missing_value, name)
            series = self.samples[name]
            if sentinel is not None and series.dtype.is_numeric() and metadata.get(name, {}).get("kind") != "categorical":
                if _sentinel_mask(series.slice(row, 1).to_numpy(), sentinel)[0]:
                    display[index] = "missing"
        explanation = shap.Explanation(values=table["contribution"].to_numpy(),
                                       base_values=pred["base_value"][0],
                                       data=display, feature_names=labels)
        fig, ax = plt.subplots()
        max_display = len(labels) if top_n is None else min(len(labels), top_n + 1)
        shap.plots.waterfall(explanation, max_display=max_display, show=False)
        _set_plot_limits(ax, limits)
        if limits is not None and limits != [None, None]:
            _clip_plot_text(ax)
            for other in fig.axes[1:]:
                other.set_xlim(ax.get_xlim())
        ax.set_xlabel(self.settings["units"])
        self._label_plot(ax)
        return _save(fig, output_path)

    def plot_dependence(self, feature, color_by=None, output_path=None, *, auto_color=False,
                        xlim=None, ylim=None, cap_outliers=False, missing_value=None):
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
            With ``color_by=None``, use SHAP's automatic interaction ranking
            to select a feature for coloring.
        xlim : pair of float or None, optional
            Displayed bounds for a numeric feature. Use None for either bound
            to keep that end automatic.
        ylim : pair of float or None, optional
            Displayed bounds for signed contributions. Use None for either
            bound to keep that end automatic.
        cap_outliers : bool, default=False
            Clip extreme feature values and contributions on axes whose limits
            are omitted.
        missing_value : number or mapping, optional
            Finite numeric sentinel or mapping keyed by feature name. Matching
            inputs appear below the lowest nonmissing value at a tick labeled
            Missing. The stored sample values and contributions are preserved.

        Returns
        -------
        matplotlib.figure.Figure
            Scatter plot on the stored prediction scale, with categorical axis
            labels and a color bar where applicable.
        """
        import matplotlib.pyplot as plt
        import shap

        x_limits = _validate_axis_limits(xlim, "xlim")
        y_limits = _validate_axis_limits(ylim, "ylim")
        values = self.contributions.filter(pl.col("feature") == feature).group_by("row").agg(
            pl.col("contribution").mean()).sort("row")
        if not values.height:
            raise ValueError(f"Unknown feature {feature}")
        contributions = values["contribution"].to_numpy()
        numeric = (self.samples.schema[feature].is_numeric()
                   and self.settings.get("feature_metadata", {}).get(feature, {}).get("kind") != "categorical")
        if not numeric and x_limits is not None:
            raise ValueError("xlim requires a numeric feature")
        if color_by is not None and color_by not in self.samples.columns:
            raise ValueError(f"Unknown color feature {color_by}")
        names = [feature]
        if color_by is not None and color_by != feature:
            names.append(color_by)
        elif auto_color and color_by is None:
            names = self.samples.columns
        data, display, missing_positions = self._plot_data(
            names, _validate_missing_value(missing_value), position_missing=True)
        primary = names.index(feature)
        # The dependence renderer needs companion feature values for coloring.
        # It only reads the primary column of the contribution matrix.
        plot_values = np.zeros_like(data)
        plot_values[:, primary] = contributions
        interaction = None
        if color_by is not None:
            interaction = names.index(color_by)
        elif auto_color and any(np.unique(column[np.isfinite(column)]).size > 1
                                for index, column in enumerate(data.T) if index != primary):
            interaction = "auto"
        fig, ax = plt.subplots(figsize=(8, 5))
        shap.dependence_plot(primary, plot_values, data, feature_names=names, display_features=display,
                             interaction_index=interaction, ax=ax, show=False)
        missing_position = missing_positions.get(feature)
        x = data[:, primary]
        x_cap = (_include_missing_tick(_outlier_limits(x[x != missing_position]), missing_position)
                 if cap_outliers and numeric and x_limits is None else None)
        y_cap = _outlier_limits(contributions, include_zero=True) if cap_outliers and y_limits is None else None
        _set_plot_limits(ax, x_cap if x_limits is None else x_limits)
        _label_missing_tick(ax, missing_position)
        _set_plot_limits(ax, y_cap if y_limits is None else y_limits, vertical=True)
        if x_cap is not None or y_cap is not None:
            _label_clipped_outliers(ax)
        ax.set_ylabel(f"SHAP contribution ({self.settings['units']})")
        self._label_plot(ax)
        return _save(fig, output_path)

    def export(self, directory, *, include_dependence=False, auto_color=False, cap_outliers=False,
               missing_value=None):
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
            Use SHAP's approximate interaction ranking to color dependence plots.
        cap_outliers : bool, default=False
            Clip extreme values on applicable plot axes.
        missing_value : number or mapping, optional
            Finite numeric sentinel or mapping keyed by feature name. Applies
            to beeswarm colors and optional dependence plots in both export
            formats.

        Returns
        -------
        None
        """
        from .export import export_explanations

        export_explanations(self, directory, include_dependence=include_dependence, auto_color=auto_color,
                            cap_outliers=cap_outliers, missing_value=missing_value)
