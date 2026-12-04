"""Aggregate native tree-path explanations on the link or response scale."""

from inspect import signature
from time import perf_counter

import numpy as np
import polars as pl

from ins_gbm.data.dtypes import FIT_DTYPE
from ins_gbm.data.model_data import slice_model_data
from ins_gbm.ensemble.blending import FittedBlendingEnsemble

from ._tree_shap import _rescale_to_response, _tree_explainer, _verified_link_shap
from .adapter import PredictionAdapter
from .results import ShapResult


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
        explainer = None if n_threads is not None else _tree_explainer(
            shap, fitted.model, feature_names=fitted.feature_names)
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
