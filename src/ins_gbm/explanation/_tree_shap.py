"""SHAP construction and native tree-path verification for fitted models."""

from dataclasses import replace

import numpy as np

from ins_gbm.data.dtypes import FIT_DTYPE, frame_to_fit_array, replace_value_with_nan
from ins_gbm.preprocessing.encoder import _NUMERIC_FILL


def _tree_explainer(shap, model, *, background=None, feature_names=None):
    """Select the reference explicitly across supported SHAP versions."""
    perturbation = "tree_path_dependent" if background is None else "interventional"
    return shap.TreeExplainer(model, data=background, model_output="raw",
                              feature_perturbation=perturbation, feature_names=feature_names)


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
