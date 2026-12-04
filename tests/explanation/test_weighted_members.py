"""Contracts for weighted native member attribution on link and response scales."""

from dataclasses import replace
import json

import numpy as np
import polars as pl
import pytest

from ins_gbm import (
    CatBoostModel, EnsemblePipeline, LightGBMModel, ModelData, ModelRecipe,
    OneHotEncoder, PCAReducer, PreprocessingStep, RandomForestModel, XGBoostModel,
    load_ensemble,
)

pytest.importorskip("shap")


def portfolio(objective="poisson"):
    rng = np.random.default_rng(14)
    x, z = rng.normal(size=(2, 80))
    frame = pl.DataFrame(dict(x=x, z=z, region=["A", "B", "C", "D"] * 20))
    return ModelData(frame, pl.Series(np.exp(.4 + .3 * x - .2 * z)),
                     frame.columns, objective=objective)


def native_blend(data):
    for backend in ["lightgbm", "xgboost", "catboost"]:
        pytest.importorskip(backend)
    members = [
        ModelRecipe(LightGBMModel(), params=dict(n_estimators=8, num_threads=1,
                                                 min_data_in_leaf=2, verbosity=-1)).fit(data),
        ModelRecipe(XGBoostModel(), encoder=OneHotEncoder(), params=dict(
            n_estimators=8, max_depth=2, nthread=1)).fit(data, feature_names=["x", "region"]),
        ModelRecipe(CatBoostModel(), params=dict(iterations=8, depth=2, thread_count=1),
                    preprocessing=[PreprocessingStep("pc", PCAReducer(1), ["x", "z"])]).fit(data),
    ]
    return EnsemblePipeline(members, blend_weights=[.5, .3, .2]).run()


def single_categorical_model(backend, objective):
    pytest.importorskip(backend)
    data = portfolio(objective)
    category_effect = data.features["region"].replace_strict({"A": 1., "B": 2., "C": 4., "D": 8.})
    data = replace(data, target=data.target * category_effect)
    if backend == "lightgbm":
        recipe = ModelRecipe(LightGBMModel(), params=dict(
            n_estimators=8, num_threads=1, min_data_in_leaf=2, max_cat_to_onehot=10, verbosity=-1))
    elif backend == "catboost":
        recipe = ModelRecipe(CatBoostModel(), params=dict(iterations=8, depth=3, thread_count=1))
    else:
        recipe = ModelRecipe(XGBoostModel(), encoder=OneHotEncoder(),
                             params=dict(n_estimators=8, max_depth=3, nthread=1))
    fitted = recipe.fit(data)
    scoring = replace(data, offset=pl.Series(np.linspace(-.5, .5, data.n_rows)),
                      exposure=pl.Series(np.linspace(.5, 2, data.n_rows)) if objective == "poisson" else None)
    return fitted, data, scoring


@pytest.mark.parametrize("backend, objective", [
    ("lightgbm", "poisson"),
    ("catboost", "gamma"),
    ("xgboost", "poisson"),
])
def test_single_tree_path_response_matches_native_member(backend, objective):
    fitted, data, scoring = single_categorical_model(backend, objective)
    engine = "tree_path_dependent"
    report = fitted.explain(scoring, batch_size=3, shap_kwargs=dict(engine=engine, max_samples=9))
    result = report.shap()
    assert report.shap() is result
    assert report.inspect_shap()["selected_engine"] == engine
    assert report.inspect_shap()["background_rows"] == 0
    assert result.settings["perturbation"] == engine
    assert result.settings["background_indices"] is None
    assert result.settings["prediction_type"] == "response"
    np.testing.assert_allclose(result.predictions["prediction"],
                               fitted.predict(scoring).to_numpy()[result.settings["row_indices"]])
    predictions = result.predictions["prediction"].to_numpy()
    np.testing.assert_allclose(predictions - result.predictions["residual"].to_numpy(),
                               predictions, rtol=1e-6, atol=1e-6)
    assert result.contributions.filter(pl.col("feature") == "region")["contribution"].abs().max() > 0

    blend = EnsemblePipeline([fitted], blend_weights=[1.]).run()
    expected = blend.explain(scoring).weighted_member_shap(prediction_type="response", max_samples=9)
    np.testing.assert_allclose(result.predictions["base_value"], expected.predictions["base_value"], atol=2e-6)
    for feature in report.feature_names:
        np.testing.assert_allclose(
            result.contributions.filter(pl.col("feature") == feature)["contribution"],
            expected.contributions.filter(pl.col("feature") == feature)["contribution"],
            atol=2e-6)

    with_background = fitted.explain(scoring, background=data).shap(engine=engine, max_samples=9)
    np.testing.assert_allclose(with_background.contributions["contribution"],
                               result.contributions["contribution"], atol=2e-6)
    with pytest.raises(ValueError, match="Supply background"):
        report.shap(engine="auto")
    with pytest.raises(ValueError, match="prediction_type='response'"):
        fitted.explain(scoring, prediction_type="link").shap(engine=engine)
    with pytest.raises(ValueError, match="requires a single model"):
        blend.explain(scoring).shap(engine=engine)


@pytest.mark.parametrize("backend, objective", [
    ("lightgbm", "poisson"),
    ("catboost", "gamma"),
    ("xgboost", "poisson"),
    ("xgboost", "gamma"),
])
def test_single_categorical_tree_matches_weighted_log_scores(backend, objective):
    fitted, data, scoring = single_categorical_model(backend, objective)
    options = dict(engine="tree", max_samples=9)
    report = fitted.explain(scoring, prediction_type="link", batch_size=3)
    preview = report.inspect_shap(**options)
    assert preview["selected_engine"] == "tree_path_dependent"
    assert preview["tree_eligible"]
    assert preview["background_rows"] == 0
    assert preview["explanation_target"] == "context_free_link"
    result = report.shap(**options)
    assert result.settings["engine"] == result.settings["perturbation"] == preview["selected_engine"]
    assert result.settings["requested_engine"] == "tree"
    assert result.settings["background_indices"] is None
    assert result.settings["background_rows"] == 0
    assert result.settings["explanation_target"] == preview["explanation_target"]
    assert result.settings["context"] == "Scoring exposure and offset excluded"
    assert set(result.contributions["feature"]) == {"x", "z", "region"}

    blend = EnsemblePipeline([fitted], blend_weights=[1.]).run().explain(scoring)
    weighted = blend.weighted_member_shap(max_samples=9)
    np.testing.assert_array_equal(result.predictions["source_row"], weighted.predictions["source_row"])
    for column in ("base_value", "prediction"):
        np.testing.assert_allclose(result.predictions[column], weighted.predictions[column], atol=2e-6)
    np.testing.assert_allclose(result.predictions["residual"], 0, atol=2e-6)
    assert result.contributions.filter(pl.col("feature") == "region")["contribution"].abs().max() > 0
    for feature in report.feature_names:
        np.testing.assert_allclose(
            result.contributions.filter(pl.col("feature") == feature)["contribution"],
            weighted.contributions.filter(pl.col("feature") == feature)["contribution"],
            atol=2e-6)
    scoring_link = fitted.predict(scoring, "link").to_numpy()[result.settings["row_indices"]]
    assert not np.allclose(result.predictions["prediction"], scoring_link)

    with_background = fitted.explain(scoring, background=data, prediction_type="link", batch_size=3)
    assert with_background.inspect_shap(**options)["background_rows"] == 0
    assert with_background.inspect_shap()["selected_engine"] == "permutation"
    with_reference = with_background.shap(**options)
    assert with_reference.predictions.equals(result.predictions)
    assert with_reference.contributions.equals(result.contributions)
    raw = fitted.explain(scoring, background=data, prediction_type="link", feature_space="raw")
    assert raw.inspect_shap(**options)["selected_engine"] is None
    with pytest.raises(ValueError, match="Raw-feature"):
        raw.shap(**options)
    assert blend.member_shap(**options)[0].settings["explanation_target"] == "context_free_link"


@pytest.mark.parametrize("backend", ["lightgbm", "xgboost"])
def test_explicit_tree_preserves_numeric_behavior(backend):
    fitted, data, _ = single_categorical_model(backend, "poisson")
    numeric = fitted.recipe.fit(data, feature_names=["x", "z"])
    report = numeric.explain(data, background=data, prediction_type="link")
    assert report.inspect_shap(engine="tree")["selected_engine"] == "tree"
    assert report.shap(engine="tree", max_samples=3).settings["perturbation"] == "interventional"


def test_explicit_tree_preserves_lightgbm_one_hot_behavior():
    fitted, data, _ = single_categorical_model("lightgbm", "poisson")
    encoded = replace(fitted.recipe, encoder=OneHotEncoder()).fit(data)
    one_hot = encoded.explain(data, background=data, prediction_type="link")
    assert one_hot.inspect_shap(engine="tree")["selected_engine"] is None
    with pytest.raises(ValueError, match="Categorical/grouped one-hot"):
        one_hot.shap(engine="tree")


@pytest.mark.parametrize("objective", ["poisson", "gamma"])
def test_native_weighted_mixed_pca_categories_and_subset_reconstruction(objective, tmp_path):
    pytest.importorskip("shap")
    data = portfolio(objective)
    ensemble = native_blend(data)
    report = ensemble.explain(data, batch_size=7)  # Background deliberately absent.
    grouped = report.weighted_member_shap(max_samples=9)
    indices = grouped.settings["row_indices"]
    selected = replace(data, features=data.features[indices], target=data.target[indices])
    effective = np.asarray(ensemble.ensemble.weights, dtype=np.float32).astype(float)
    actual = sum(w * p.predict(selected, "link").to_numpy().astype(float)
                 for w, p in zip(effective, ensemble.base_pipelines))
    np.testing.assert_allclose(grouped.predictions["prediction"], actual, atol=2e-6)
    np.testing.assert_allclose(grouped.predictions["residual"], 0, atol=2e-6)
    assert set(grouped.contributions["feature"]) == {"x", "z", "region", "member[2]::pc__pca_1"}
    assert grouped.settings["explanation_target"] == "weighted_member_raw"
    assert grouped.settings["perturbation"] == "tree_path_dependent"
    assert len(grouped.settings["limitations"]) >= 5
    # This target differs from log(final response blend).
    assert np.max(np.abs(actual - np.log(ensemble.predict(selected).to_numpy()))) > 1e-4
    # Recombining signed indicators preserves their member's total contribution.
    encoded = report.weighted_member_shap(max_samples=9, group_one_hot=False)
    indicator_names = [n for n in encoded.samples.columns if n.startswith("member[1]::region__")]
    assert len(indicator_names) == 4
    ungrouped_region = encoded.contributions.filter(pl.col("feature").is_in(indicator_names + ["region"]))
    summed = ungrouped_region.group_by("row").agg(pl.col("contribution").sum()).sort("row")
    np.testing.assert_allclose(summed["contribution"],
                               grouped.contributions.filter(pl.col("feature") == "region")["contribution"], atol=1e-7)
    # Scoring context and the parent scale/background cannot change the target.
    context = replace(data, exposure=pl.Series(np.linspace(.5, 2, 80)) if objective == "poisson" else None,
                      offset=pl.Series(np.linspace(-.5, .5, 80)))
    other = ensemble.explain(context, background=context, prediction_type="link", batch_size=7)
    np.testing.assert_allclose(other.weighted_member_shap(max_samples=9).contributions["contribution"],
                               grouped.contributions["contribution"], atol=1e-7)
    for source, expected_units in [
        (report, "severity" if objective == "gamma" else "frequency rate"),
        (other, "severity" if objective == "gamma" else "expected count"),
    ]:
        response = source.weighted_member_shap(prediction_type="response", max_samples=9)
        expected = ensemble.predict(source.data).to_numpy()[indices]
        np.testing.assert_allclose(response.predictions["prediction"], expected, rtol=1e-6)
        np.testing.assert_allclose(response.predictions["residual"], 0, atol=2e-6)
        assert response.settings["prediction_type"] == "response"
        assert response.settings["units"] == expected_units

    response_threaded = other.weighted_member_shap(prediction_type="response", max_samples=9, n_threads=2)
    np.testing.assert_allclose(response_threaded.contributions["contribution"],
                               response.contributions["contribution"], atol=2e-6)
    response_encoded = other.weighted_member_shap(prediction_type="response", max_samples=9, group_one_hot=False)
    response_region = response_encoded.contributions.filter(pl.col("feature").is_in(indicator_names + ["region"]))
    response_summed = response_region.group_by("row").agg(pl.col("contribution").sum()).sort("row")
    np.testing.assert_allclose(response_summed["contribution"],
                               response.contributions.filter(pl.col("feature") == "region")["contribution"], atol=1e-7)
    ensemble.save(str(tmp_path / "ensemble"))
    restored = load_ensemble(str(tmp_path / "ensemble"))
    loaded = restored.explain(data, batch_size=7).weighted_member_shap(max_samples=9)
    np.testing.assert_allclose(loaded.contributions["contribution"], grouped.contributions["contribution"], atol=1e-7)
    restored_response = restored.explain(context, batch_size=7).weighted_member_shap(
        prediction_type="response", max_samples=9)
    np.testing.assert_allclose(restored_response.contributions["contribution"],
                               response.contributions["contribution"], atol=1e-7)


def test_response_rescales_each_member_before_weighting():
    pytest.importorskip("lightgbm")
    data = portfolio()
    recipe = ModelRecipe(LightGBMModel(), params=dict(n_estimators=8, num_threads=1,
                                                     min_data_in_leaf=2, verbosity=-1))
    members = [recipe.fit(data), recipe.fit(replace(data, target=20 * data.target))]
    ensemble = EnsemblePipeline(members, blend_weights=[.25, .75]).run()
    result = ensemble.explain(data).weighted_member_shap(prediction_type="response")
    expected_base = 0.
    expected_values = np.zeros(result.contributions.height)
    for weight, member in zip([.25, .75], members):
        raw = EnsemblePipeline([member], blend_weights=[1.]).run().explain(data).weighted_member_shap()
        baseline = raw.predictions["base_value"].to_numpy()
        difference = raw.predictions["prediction"].to_numpy() - baseline
        slope = np.exp(baseline) * np.divide(np.expm1(difference), difference,
                                            out=np.ones_like(difference), where=difference != 0)
        expected_base += weight * np.exp(baseline)
        row_slopes = slope[raw.contributions["row"].to_numpy()]
        expected_values += weight * row_slopes * raw.contributions["contribution"].to_numpy()
    np.testing.assert_allclose(result.predictions["base_value"], expected_base, atol=1e-10)
    np.testing.assert_allclose(result.contributions["contribution"], expected_values, atol=1e-10)


def test_response_rescaling_preserves_cancelling_and_small_signed_effects():
    from ins_gbm.explanation._tree_shap import _rescale_to_response

    values = np.array([[.5, -.5], [.5, -.5 + 1e-12], [.5, -.5 - 1e-12]])
    difference = values.sum(axis=1)
    contributions, baselines, predictions = _rescale_to_response(values, 0., difference, 2. + difference)
    np.testing.assert_allclose(contributions, np.exp(2.) * values, rtol=1e-12)
    np.testing.assert_allclose(baselines, np.exp(2.), rtol=1e-12)
    np.testing.assert_allclose(baselines + contributions.sum(axis=1), predictions, rtol=1e-7)


def test_components_with_same_name_keep_member_bases_separate():
    pytest.importorskip("lightgbm")
    data = portfolio()
    recipe = ModelRecipe(LightGBMModel(), encoder=OneHotEncoder(), params=dict(
        n_estimators=4, num_threads=1, verbosity=-1, min_data_in_leaf=2),
        preprocessing=[PreprocessingStep("pc", PCAReducer(1), ["x", "z"])])
    first = recipe.fit(data)
    shifted = data.with_features(data.features.with_columns((pl.col("x") * 10).alias("x")))
    second = recipe.fit(shifted)
    ensemble = EnsemblePipeline([first, second], blend_weights=[.4, .6]).run()
    result = ensemble.explain(data).weighted_member_shap(max_samples=3)
    assert {n for n in result.samples.columns if "pc__pca_1" in n} == {
        "member[0]::pc__pca_1", "member[1]::pc__pca_1"}
    assert "x" not in result.samples.columns


def test_xgboost_training_margin_and_summary_weights():
    pytest.importorskip("xgboost")
    data = replace(portfolio(), exposure=pl.Series(np.linspace(.5, 2, 80)),
                   offset=pl.Series(np.linspace(-.2, .2, 80)))
    fitted = ModelRecipe(XGBoostModel(), encoder=OneHotEncoder(), params=dict(
        n_estimators=4, nthread=1)).fit(data)
    ensemble = EnsemblePipeline([fitted], blend_weights=[1.]).run()
    result = ensemble.explain(data, batch_size=5).weighted_member_shap(max_samples=8, weights=np.arange(1, 81))
    selected = result.settings["row_indices"]
    no_context = replace(data, exposure=None, offset=None)
    np.testing.assert_allclose(result.predictions["prediction"], fitted.predict(no_context, "link").to_numpy()[selected], atol=2e-6)
    np.testing.assert_allclose(result.weights, np.arange(1, 81)[selected])
    response = ensemble.explain(data, batch_size=5).weighted_member_shap(prediction_type="response", max_samples=8)
    np.testing.assert_allclose(response.predictions["prediction"], ensemble.predict(data).to_numpy()[selected], rtol=1e-6)
    np.testing.assert_allclose(response.predictions["residual"], 0, atol=2e-6)


def test_raw_diagnostic_exports_and_plot_labels(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = portfolio()
    report = native_blend(data).explain(data)
    result = report.weighted_member_shap()
    result.export(tmp_path)
    metadata = json.loads((tmp_path / "settings.json").read_text())
    assert metadata["explanation_target"] == "weighted_member_raw"
    assert "not the final" in metadata["limitations"][0]
    assert (tmp_path / "importance.svg").exists()
    beeswarm = result.plot_beeswarm()
    assert [tick.get_text() for tick in beeswarm.axes[1].get_yticklabels()] == ["Low", "High"]
    dependence = result.plot_dependence("region", auto_color=True)
    color_feature = dependence.axes[1].get_ylabel().removesuffix(" (category codes where applicable)")
    assert color_feature in set(result.samples.columns) - {"region"}
    for fig in [result.plot_importance(), beeswarm, dependence, result.plot_waterfall()]:
        assert "raw-score diagnostic" in fig.axes[0].get_title()
        plt.close(fig)

    response = report.weighted_member_shap(prediction_type="response")
    response.export(tmp_path / "response")
    metadata = json.loads((tmp_path / "response" / "settings.json").read_text())
    assert metadata["explanation_target"] == "weighted_member_response"
    waterfall = response.plot_waterfall()
    assert waterfall.axes[0].get_title() == "Rescaled weighted member contributions"
    assert waterfall.axes[0].get_xlabel() == "frequency rate"
    plt.close(waterfall)


def test_invalid_ensemble_options_and_cancellation():
    from ins_gbm.progress import PipelineCancelled
    data = portfolio()
    ensemble = native_blend(data)
    report = ensemble.explain(data)
    for options in [dict(max_samples=0), dict(group_one_hot=1), dict(weights=[1.])]:
        with pytest.raises(ValueError):
            report.weighted_member_shap(**options)
    with pytest.raises(ValueError, match="prediction_type must be 'link' or 'response'"):
        report.weighted_member_shap(prediction_type="rate")
    with pytest.raises(ValueError, match="fixed-weight"):
        ensemble.base_pipelines[0].explain(data).weighted_member_shap()
    forest = ModelRecipe(RandomForestModel(), encoder=OneHotEncoder(),
                         params=dict(n_estimators=2)).fit(data)
    mixed = EnsemblePipeline([forest, ensemble.base_pipelines[0]], blend_weights=[.5, .5]).run()
    with pytest.raises(ValueError, match="raw log scales"):
        mixed.explain(data).weighted_member_shap()
    with pytest.raises(PipelineCancelled):
        ensemble.explain(data, should_stop=lambda: True).weighted_member_shap()


def test_native_categories_use_fitted_maps_and_prepare_once(monkeypatch):
    data = portfolio()
    ensemble = native_blend(data)
    scoring = data.with_features(data.features.with_columns(
        pl.when(pl.int_range(pl.len()) == 0).then(pl.lit("unseen"))
        .when(pl.int_range(pl.len()) == 1).then(None).otherwise(pl.col("region")).alias("region")))
    report = ensemble.explain(scoring)
    calls = []
    for i, pipeline in enumerate(ensemble.base_pipelines):
        prepare = pipeline._prepare_data

        def counted(data, original=prepare, index=i):
            calls.append(index)
            return original(data)

        monkeypatch.setattr(pipeline, "_prepare_data", counted)
    result = report.weighted_member_shap(max_samples=None)
    assert calls == [0, 1, 2]
    assert np.isfinite(result.predictions["prediction"].to_numpy()).all()
    fitted = ensemble.base_pipelines[0].fitted_model
    monkeypatch.setattr(fitted, "native_input_fn", None)
    with pytest.raises(ValueError, match="fitted native category input adapter"):
        report.weighted_member_shap(max_samples=2)


@pytest.mark.parametrize("objective", ["poisson", "gamma"])
@pytest.mark.parametrize("n_threads", [1, 2])
def test_native_thread_counts_preserve_values_and_fitted_settings(objective, n_threads, tmp_path):
    data = portfolio(objective)
    ensemble = native_blend(data)
    report = ensemble.explain(data, batch_size=5)
    original = report.weighted_member_shap(max_samples=11)
    booster = ensemble.base_pipelines[1].fitted_model.model
    config = booster.save_config()
    fitted_params = [dict(p.fitted_model.params) for p in ensemble.base_pipelines]
    events = []
    report.progress_callback = events.append
    threaded = report.weighted_member_shap(max_samples=11, n_threads=n_threads)
    np.testing.assert_allclose(threaded.contributions["contribution"], original.contributions["contribution"], atol=2e-6)
    np.testing.assert_allclose(threaded.predictions["base_value"], original.predictions["base_value"], atol=2e-6)
    np.testing.assert_allclose(threaded.predictions["residual"], 0, atol=2e-6)
    assert booster.save_config() == config
    assert [p.fitted_model.params for p in ensemble.base_pipelines] == fitted_params
    assert threaded.settings["n_threads"] == n_threads
    assert all(m["verification_thread_control"] == "explicit" for m in threaded.settings["members"])
    assert all(e.payload["n_threads"] == n_threads for e in events if e.message == "weighted_member_shap_batch")
    ensemble.save(str(tmp_path / "threaded"))
    loaded = load_ensemble(str(tmp_path / "threaded"))
    result = loaded.explain(data, batch_size=5).weighted_member_shap(max_samples=11, n_threads=n_threads)
    np.testing.assert_allclose(result.contributions["contribution"], threaded.contributions["contribution"], atol=2e-6)


def test_thread_counts_reach_native_shap_inputs_and_predictions(monkeypatch):
    data = portfolio()
    ensemble = native_blend(data)
    import catboost
    import lightgbm
    import xgboost

    calls = []

    def track(cls, name, backend):
        original = getattr(cls, name)

        def wrapper(self, *args, **kwargs):
            calls.append((backend, name, dict(kwargs)))
            return original(self, *args, **kwargs)

        monkeypatch.setattr(cls, name, wrapper)

    track(lightgbm.Booster, "predict", "lightgbm")
    track(catboost.CatBoostRegressor, "get_feature_importance", "catboost")
    track(catboost.CatBoostRegressor, "predict", "catboost")
    track(catboost.Pool, "__init__", "catboost_pool")
    track(xgboost.DMatrix, "__init__", "xgboost_matrix")
    track(xgboost.Booster, "set_param", "xgboost_config")
    original_booster = ensemble.base_pipelines[1].fitted_model.model
    xgb_instances = []
    predict = xgboost.Booster.predict

    def xgb_predict(self, *args, **kwargs):
        assert int(json.loads(self.save_config())["learner"]["generic_param"]["nthread"]) == 2
        xgb_instances.append(self)
        calls.append(("xgboost", "predict", dict(kwargs)))
        return predict(self, *args, **kwargs)

    monkeypatch.setattr(xgboost.Booster, "predict", xgb_predict)
    result = ensemble.explain(data, batch_size=4).weighted_member_shap(max_samples=9, n_threads=2)
    for backend, _, kwargs in calls:
        if backend == "lightgbm":
            assert kwargs["num_threads"] == 2
        elif backend in {"catboost", "catboost_pool"}:
            assert kwargs["thread_count"] == 2
        elif backend == "xgboost_matrix":
            assert kwargs["nthread"] == 2
    assert any(b == "lightgbm" and k.get("pred_contrib") for b, _, k in calls)
    assert any(b == "catboost" and k.get("type") == "ShapValues" for b, _, k in calls)
    assert any(b == "xgboost" and k.get("pred_contribs") for b, _, k in calls)
    assert xgb_instances and all(model is not original_booster for model in xgb_instances)
    assert all(model is xgb_instances[0] for model in xgb_instances)  # one reusable copy
    assert result.settings["execution"] == "sequential_members_native_threads"


@pytest.mark.parametrize("n_threads", [0, -1, True, 1.5, "8"])
def test_invalid_thread_counts(n_threads):
    report = native_blend(portfolio()).explain(portfolio())
    with pytest.raises(ValueError, match="n_threads must be a positive integer"):
        report.weighted_member_shap(n_threads=n_threads)


def test_legacy_callbacks_keep_native_thread_control_and_disclose_verification_policy():
    data = portfolio()
    ensemble = native_blend(data)
    for member in ensemble.base_pipelines:
        callback = member.fitted_model.predict_fn

        def legacy(data, prediction_type, original=callback):
            return original(data, prediction_type)

        member.fitted_model.predict_fn = legacy
    report = ensemble.explain(data)
    baseline = report.weighted_member_shap(max_samples=5)
    threaded = report.weighted_member_shap(max_samples=5, n_threads=2)
    np.testing.assert_allclose(threaded.contributions["contribution"], baseline.contributions["contribution"], atol=2e-6)
    assert all(m["verification_thread_control"] == "legacy_backend_defaults" for m in threaded.settings["members"])
