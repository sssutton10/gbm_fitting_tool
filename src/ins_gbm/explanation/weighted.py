"""Aggregate native tree-path explanations on the link or response scale."""

from dataclasses import replace
from inspect import signature
from time import perf_counter

import numpy as np
import polars as pl

from ins_gbm.data.dtypes import FIT_DTYPE, frame_to_fit_array, replace_value_with_nan
from ins_gbm.data.model_data import slice_model_data
from ins_gbm.ensemble.blending import FittedBlendingEnsemble
from ins_gbm.preprocessing.encoder import _NUMERIC_FILL

from .adapter import PredictionAdapter
from .results import ShapResult


def _native_input(fitted, prepared, n_threads=None):
    names = fitted.feature_names
    if fitted.framework == "lightgbm":
        converter = getattr(fitted, "native_input_fn", None)
        if converter is not None:
            return converter(prepared)
        # Numeric legacy artifacts remain usable. Never relearn categorical
        # codes from the explanation rows: they must come from the fitted map.
        info = fitted.model.dump_model().get("feature_infos", {})
        if (any(not prepared.features.schema[n].is_numeric() for n in names)
                or any(info.get(n, {}).get("values") for n in names)):
            raise ValueError("This LightGBM artifact lacks its fitted native category input adapter; "
                             "refit and save with the updated wrapper")
        return replace_value_with_nan(frame_to_fit_array(prepared.features, names), _NUMERIC_FILL)
    if fitted.framework == "xgboost":
        import xgboost as xgb
        return xgb.DMatrix(frame_to_fit_array(prepared.features, names), feature_names=names,
                           missing=_NUMERIC_FILL,
                           nthread=(fitted.params.get("nthread", fitted.params.get("n_jobs", -1))
                                    if n_threads is None else n_threads))
    from catboost import Pool
    from ins_gbm.models.catboost import _pool_matrix
    categorical = [names[i] for i in fitted.model.get_cat_feature_indices()]
    thread_kwargs = {} if n_threads is None else {"thread_count": n_threads}
    return Pool(_pool_matrix(prepared.features, names, categorical),
                feature_names=names, cat_features=categorical, **thread_kwargs)


def _native_raw(fitted, inputs, n_threads=None, model=None):
    model = fitted.model if model is None else model
    if fitted.framework == "lightgbm":
        kwargs = {} if n_threads is None else {"num_threads": n_threads}
        return model.predict(inputs, raw_score=True, **kwargs)
    if fitted.framework == "xgboost":
        return model.predict(inputs, output_margin=True)
    kwargs = {} if n_threads is None else {"thread_count": n_threads}
    return model.predict(inputs, prediction_type="RawFormulaVal", **kwargs)


def _threaded_shap(fitted, inputs, model, n_threads):
    """Native Tree SHAP entry points used by SHAP, with explicit thread knobs."""
    if fitted.framework == "lightgbm":
        output = model.predict(inputs, pred_contrib=True, num_threads=n_threads)
    elif fitted.framework == "xgboost":
        output = model.predict(inputs, pred_contribs=True, approx_contribs=False)
    else:
        output = model.get_feature_importance(inputs, type="ShapValues", thread_count=n_threads)
    output = np.asarray(output, dtype=float)
    if output.ndim != 2 or output.shape[1] != len(fitted.feature_names) + 1:
        raise ValueError("Unsupported native threaded SHAP output shape")
    if not np.allclose(output[:, -1], output[0, -1], atol=1e-6, rtol=2e-5):
        raise ValueError("Native tree-path SHAP requires a constant member baseline")
    return output[:, :-1], output[0, -1:]


def _rescale_to_response(values, raw_baseline, raw_prediction, scoring_link):
    """Apply the exponential secant slope to each signed value in a row."""
    # Compute the link difference before adding context. This preserves small
    # differences when a large scoring offset shifts both endpoints.
    difference = raw_prediction - raw_baseline
    scoring_baseline = scoring_link.astype(float) - difference
    distance = np.abs(difference)
    # Using the larger endpoint keeps the input to expm1 nonpositive.
    relative_slope = np.divide(-np.expm1(-distance), distance,
                               out=np.ones_like(distance), where=distance != 0)
    with np.errstate(over="ignore", invalid="ignore"):
        slope = np.exp(np.maximum(scoring_link, scoring_baseline)) * relative_slope
        baselines = np.exp(scoring_baseline)
        # Match the wrappers' exp precision and the blend's member input dtype.
        predictions = np.exp(scoring_link).astype(FIT_DTYPE)
        contributions = values * slope[:, None]
    return contributions, baselines, predictions


def _verified_link_shap(fitted, batch, explainer, adjustment, *, label,
                        n_threads=None, native_model=None, verification_kwargs=None):
    inputs = _native_input(fitted, batch, n_threads)
    if n_threads is not None:
        values, base = _threaded_shap(fitted, inputs, native_model, n_threads)
    else:
        values = np.asarray(explainer.shap_values(inputs, check_additivity=True), dtype=float)
        base = np.asarray(explainer.expected_value, dtype=float).reshape(-1)
    if values.shape != (batch.n_rows, len(fitted.feature_names)) or base.size != 1:
        raise ValueError(f"Unsupported native raw SHAP output for {label}")
    native = np.asarray(_native_raw(fitted, inputs, n_threads, native_model), dtype=float).reshape(-1)
    if not np.allclose(native, base[0] + values.sum(axis=1), atol=1e-6, rtol=2e-5):
        raise ValueError(f"Native raw SHAP reconstruction failed for {label}")
    # Training base margins can replace the native learned intercept.
    context_free_link = fitted.predict_fn(replace(batch, exposure=None, offset=None), "link",
                                          **(verification_kwargs or {})).to_numpy()
    delta = context_free_link.astype(float) - native
    if adjustment is None:
        adjustment = float(delta[0])
    if not np.allclose(delta, adjustment, atol=1e-6, rtol=2e-5):
        raise ValueError(f"{label.capitalize()} wrapper raw scores are not affine-equivalent to native tree output")
    baseline = float(base[0]) + adjustment
    if not np.isfinite(values).all() or not np.isfinite(context_free_link).all() or not np.isfinite(baseline):
        raise ValueError(f"Nonfinite native raw explanation for {label}")
    return values, baseline, context_free_link, adjustment


def weighted_member_shap(report, *, max_samples, weights, group_one_hot, n_threads=None,
                         prediction_type="link"):
    if type(report.adapter.ensemble) is not FittedBlendingEnsemble:
        raise ValueError("weighted_member_shap requires a fixed-weight blend, not stacking or a single model")
    if prediction_type not in ("link", "response"):
        raise ValueError("weighted_member_shap prediction_type must be 'link' or 'response'")
    response = prediction_type == "response"
    if not isinstance(group_one_hot, bool):
        raise ValueError("group_one_hot must be a bool")
    if n_threads is not None:
        from .report import _positive_integer
        n_threads = _positive_integer(n_threads, "n_threads")
    members = report.adapter.members
    if any(m.pipeline.fitted_model.framework not in {"lightgbm", "xgboost", "catboost"} for m in members):
        raise ValueError("weighted_member_shap requires boosted LightGBM/XGBoost/CatBoost members on raw log scales; "
                         "Random Forest native response scores cannot be mixed with log scores")
    blend_weights = np.asarray(report.adapter.ensemble.weights, dtype=FIT_DTYPE).astype(float)
    if (blend_weights.shape != (len(members),) or not np.isfinite(blend_weights).all()
            or np.any(blend_weights < 0) or not np.any(blend_weights > 0)):
        raise ValueError("Blend weights must be finite, nonnegative, nonzero and align with members")
    indices = report._rows(max_samples)
    summary_weights = report._weights(weights, indices)
    selected = slice_model_data(report.data, indices.tolist())
    try:
        import shap
    except ImportError as exc:
        raise ImportError("SHAP explanations require ins_gbm[explain] (pip install 'ins_gbm[explain]')") from exc

    started = perf_counter()
    report._event("weighted_member_shap", 0, len(members), n_threads=n_threads)
    columns, metadata, contributions = {}, {}, {}
    baselines, predictions = np.zeros(len(indices)), np.zeros(len(indices))
    member_settings = []
    reserved = set(report.data.features.columns)

    def qualified(index, name):
        label = f"member[{index}]::{name}"
        while label in reserved or label in columns:
            label += "#"
        return label

    for index, (member, weight) in enumerate(zip(members, blend_weights)):
        pipeline = member.pipeline
        fitted = pipeline.fitted_model
        # Single-member processed coordinates allow PCA/raw overlap across
        # members without pretending that their component games are identical.
        prepared = pipeline._prepare_data(selected)
        adapter = PredictionAdapter(pipeline, selected, "link", "processed", _prepared=prepared)
        mapping = {}
        for model_column, (coordinate, level) in adapter.members[0].columns.items():
            meta = dict(adapter.metadata[coordinate])
            component = meta["stage"] == "processed"
            if component:
                label = qualified(index, coordinate)
                values = prepared.features[model_column]
            elif level is not None and not group_one_hot:
                label = qualified(index, model_column)
                values = prepared.features[model_column]
                meta = dict(kind="numeric", stage="encoded", source_variable=coordinate, level=level)
            else:
                label = coordinate
                values = selected.features[coordinate]
            mapping[model_column] = label
            if label not in columns:
                columns[label] = values.rename(label)
                metadata[label] = {**meta, "members": [], "encoded_columns": {}}
                contributions[label] = np.zeros(len(indices))
            if index not in metadata[label]["members"]:
                metadata[label]["members"].append(index)
            metadata[label]["encoded_columns"].setdefault(str(index), []).append(model_column)

        native_model = fitted.model
        if n_threads is not None and fitted.framework == "xgboost":
            # XGBoost's prediction API has no per-call thread argument. Copy
            # once per diagnostic/member, never mutate a shared fitted booster.
            native_model = fitted.model.copy()
            native_model.set_param({"nthread": n_threads})
        explainer = None if n_threads is not None else shap.TreeExplainer(
            fitted.model, model_output="raw", feature_perturbation="tree_path_dependent",
            feature_names=fitted.feature_names)
        verification_kwargs = {}
        verification_control = "backend_defaults"
        if n_threads is not None:
            params = signature(fitted.predict_fn).parameters
            if "n_threads" in params:
                verification_kwargs["n_threads"] = n_threads
                if fitted.framework == "xgboost" and "_native_model" in params:
                    verification_kwargs["_native_model"] = native_model
                verification_control = "explicit"
            else:
                # Compact older artifacts pickle their original callbacks.
                # Preserve compatibility, and disclose this small verification
                # pass's inherited thread policy rather than ignoring it.
                verification_control = "legacy_backend_defaults"
        adjustment = None
        member_bases = []
        for start in range(0, len(indices), report.batch_size):
            stop = min(start + report.batch_size, len(indices))
            report._event("weighted_member_shap_batch", start, len(indices), member_index=index,
                          n_threads=n_threads, verification_thread_control=verification_control)
            batch = slice_model_data(prepared, list(range(start, stop)))
            values, baseline, context_free_link, adjustment = _verified_link_shap(
                fitted, batch, explainer, adjustment, label=f"member {index}", n_threads=n_threads,
                native_model=native_model, verification_kwargs=verification_kwargs)
            actual = context_free_link.astype(float)
            member_bases.append(baseline)
            if response:
                scoring_link = context_free_link
                if batch.exposure is not None or batch.offset is not None:
                    scoring_link = fitted.predict_fn(batch, "link", **verification_kwargs).to_numpy()
                values, baseline, actual = _rescale_to_response(values, baseline, actual, scoring_link)
                if not (np.isfinite(values).all() and np.isfinite(actual).all() and np.isfinite(baseline).all()):
                    raise ValueError(f"Nonfinite response-scale explanation for member {index}")
            for j, name in enumerate(fitted.feature_names):
                contributions[mapping[name]][start:stop] += weight * values[:, j]
            baselines[start:stop] += weight * baseline
            predictions[start:stop] += weight * actual.astype(float, copy=False)
        member_settings.append(dict(member_index=index, framework=fitted.framework,
                                    n_threads=n_threads, verification_thread_control=verification_control,
                                    weight=float(weight), coordinate_mapping=mapping,
                                    raw_baselines_by_batch=member_bases,
                                    wrapper_intercept_adjustment=adjustment))
        report._event("weighted_member_shap", index + 1, len(members),
                      elapsed_seconds=perf_counter() - started)

    names = list(columns)
    matrix = np.column_stack([contributions[n] for n in names])
    residual = predictions - baselines - matrix.sum(axis=1)
    if not np.allclose(predictions, baselines + matrix.sum(axis=1), atol=1e-6, rtol=2e-5):
        scale = "response-scale" if response else "raw-score"
        raise ValueError(f"Weighted member {scale} reconstruction failed")
    limits = [
        "Tree-path references are model-specific; this is not common-background raw-feature ensemble SHAP.",
        "Summed one-hot contributions are display groups, not SHAP with the original category masked as one player.",
        "Components remain member-qualified; raw inputs through PCA/other transforms are not attributed to source features.",
    ]
    if response:
        units = "severity" if report.adapter.objective == "gamma" else (
            "expected count" if selected.exposure is not None else "frequency rate")
        output_settings = dict(
            prediction_type="response", units=units, explanation_target="weighted_member_response",
            display_label="Rescaled weighted member contributions", score_label="Prediction",
            context="Scoring exposure and offset fixed per row during rescaling",
            interpretation="Signed native member contributions proportionally rescaled per row before weighting.",
        )
        limits = [
            "Proportional rescaling allocates the response difference using the member's log-score contributions.",
            "Opposing signed contributions can cancel within and across members.",
            *limits,
        ]
    else:
        output_settings = dict(
            prediction_type="weighted_member_raw", units="weighted member log score (not final blend)",
            explanation_target="weighted_member_raw", display_label="Weighted member raw-score diagnostic",
            score_label="Diagnostic score", context="Scoring exposure and offset excluded",
            interpretation="Weighted signed native member contributions; see limitations. Not causal effects.",
        )
        limits = [
            "Explains sum(weight * member context-free log score), not the final response blend or log(final blend).",
            "Fixed blend weights do not reflect row-specific response-scale influence; opposing signed effects can cancel.",
            *limits,
            "Scoring exposure and offset are excluded; fitted model parameters still reflect training context.",
        ]
    settings = report._settings(
        "weighted_member_shap", indices, summary_weights, **output_settings,
        feature_space="member_processed", feature_metadata=metadata, features=names,
        engine="tree", perturbation="tree_path_dependent", background_indices=None,
        background_distribution="Model-specific training tree paths; supplied background is not used",
        shap_version=shap.__version__, members=member_settings, blend_weights=blend_weights.tolist(),
        group_one_hot=group_one_hot, n_repeats=1, limitations=limits,
        n_threads=n_threads, execution="sequential_members_native_threads",
        elapsed_seconds=perf_counter() - started,
    )
    table = pl.DataFrame(dict(repeat=np.zeros(len(indices) * len(names), dtype=int),
                              row=np.repeat(np.arange(len(indices)), len(names)),
                              feature=pl.Series("feature", names).gather(
                                  np.tile(np.arange(len(names), dtype=np.int32), len(indices))),
                              contribution=matrix.reshape(-1)))
    prediction_table = pl.DataFrame(dict(repeat=np.zeros(len(indices), dtype=int),
                                         row=np.arange(len(indices)), source_row=indices,
                                         base_value=baselines, prediction=predictions, residual=residual))
    return ShapResult(table, prediction_table, pl.DataFrame(list(columns.values())), settings, summary_weights)
