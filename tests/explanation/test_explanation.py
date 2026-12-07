"""Numerical contracts for explanations of individual and combined predictions."""

from dataclasses import replace
from itertools import combinations
import math
import sys

import numpy as np
import polars as pl
import pytest

from ins_gbm import (
    EnsembleResult, FittedPipeline, LightGBMModel, ModelData, ModelRecipe,
    OneHotEncoder, PCAReducer, PreprocessingStep, RandomForestModel,
)
from ins_gbm.ensemble.blending import FittedBlendingEnsemble
from ins_gbm.ensemble.stacking import FittedStackingEnsemble
from ins_gbm.explanation.results import ShapResult
from ins_gbm.models.base import FittedModel
from ins_gbm.progress import PipelineCancelled


def population():
    x, z = np.meshgrid(np.arange(4, dtype=float), np.arange(4, dtype=float))
    return ModelData(pl.DataFrame({"x": x.ravel(), "z": z.ravel()}),
                     pl.Series(np.ones(16)), ["x", "z"], objective="poisson")


def analytic(data, function, objective="poisson"):
    def predict(d, prediction_type):
        response = function(d.features)
        if objective == "poisson" and d.exposure is not None:
            response = response * d.exposure.to_numpy()
        if d.offset is not None:
            response = response * np.exp(d.offset.to_numpy())
        if prediction_type == "rate":
            return pl.Series(response / d.exposure.to_numpy() if d.exposure is not None else response)
        return pl.Series(np.log(response) if prediction_type == "link" else response)

    fitted = FittedModel(None, {}, "analytic", objective, data.feature_names,
                         predict, lambda *_: pl.DataFrame())
    return FittedPipeline(fitted, ModelRecipe(LightGBMModel()), data.feature_names,
                          None, None, None, None, None, [], None, input_schema=data.schema)


def fit(data, *, encoder=None, preprocessing=None, forest=False):
    data = replace(data, schema=None)
    model = RandomForestModel() if forest else LightGBMModel()
    params = {"n_estimators": 6, "n_jobs": 1, "min_samples_leaf": 1} if forest else {
        "n_estimators": 6, "min_data_in_leaf": 1, "num_threads": 1, "verbosity": -1}
    return ModelRecipe(model=model, encoder=encoder, preprocessing=preprocessing or [], params=params).fit(data)


def blend(pipelines):
    return EnsembleResult(FittedBlendingEnsemble([1 / len(pipelines)] * len(pipelines), pipelines), pipelines)


@pytest.mark.parametrize("scale", ["response", "rate", "link"])
def test_linear_pdp_ice_and_context(scale):
    data = population()
    data = replace(data, exposure=pl.Series(np.linspace(.4, 2, 16)),
                   offset=pl.Series(np.linspace(-.3, .4, 16)),
                   weight=pl.Series(np.arange(1, 17, dtype=float)))
    pipeline = analytic(data, lambda f: 2 + 3 * f["x"].to_numpy() + f["z"].to_numpy())
    report = pipeline.explain(data, prediction_type=scale)
    grid = [0., .5, 2.]
    pdp = report.pdp("x", grids={"x": grid})
    ice = report.ice("x", grid=grid)
    for value in grid:
        changed = data.with_features(data.features.with_columns(pl.lit(value).alias("x")))
        expected = pipeline.predict(changed, scale).to_numpy()
        selected = ice.table.filter(pl.col("value") == value)
        np.testing.assert_allclose(selected["prediction"], expected, rtol=1e-6)
        np.testing.assert_allclose(pdp.table.filter(pl.col("value") == value)["prediction"],
                                   np.average(expected, weights=data.weight), rtol=1e-6)
    centered = report.ice("x", grid=grid, centered=True, reference=.5)
    np.testing.assert_allclose(centered.table.filter(pl.col("value") == .5)["prediction"], 0)


def test_integer_numeric_interventions_are_not_truncated():
    data = population().with_features(population().features.cast(pl.Int32))
    pipeline = analytic(data, lambda f: 1 + f["x"].to_numpy())
    assert pipeline.explain(data).pdp("x", grids={"x": [.5]}).table["prediction"][0] == 1.5


def test_linear_ale_and_second_order_interaction():
    data = population()
    pipeline = analytic(data, lambda f: 2 + 3 * f["x"].to_numpy() + f["z"].to_numpy())
    result = pipeline.explain(data).ale("x", edges={"x": [0, 1, 2, 3]})
    expected = 3 * result.table["value"].to_numpy()
    expected -= np.average(expected, weights=result.support["weight"])
    np.testing.assert_allclose(result.table["effect"], expected)
    result = pipeline.explain(data).ale(["x", "z"], bins=2)
    np.testing.assert_allclose(result.table["effect"], 0, atol=1e-10)
    interaction = analytic(data, lambda f: 2 + f["x"].to_numpy() * f["z"].to_numpy())
    result = interaction.explain(data).ale(["x", "z"], bins=2)
    np.testing.assert_allclose(result.table["effect"], [.5625, -.5625, -.5625, .5625])
    assert abs(np.average(result.table["effect"], weights=result.support["weight"])) < 1e-10


def test_missing_constant_and_sparse_ale():
    data = population()
    pipeline = analytic(data, lambda f: np.ones(f.height))
    constant = data.with_features(data.features.with_columns(pl.lit(2.).alias("x")))
    np.testing.assert_allclose(pipeline.explain(constant).ale("x").table["effect"], 0)
    missing = data.with_features(data.features.with_columns(
        pl.when(pl.int_range(pl.len()) == 0).then(-999999999.).otherwise(pl.col("x")).alias("x")))
    result = pipeline.explain(missing).ale("x", bins=2)
    assert result.settings["excluded_missing_rows"] == 1
    with pytest.raises(ValueError, match="Empty"):
        pipeline.explain(data).ale(["x", "z"], bins=10)
    with pytest.raises(ValueError, match="edges"):
        pipeline.explain(data).ale("x", edges={"x": [2, 1]})


def test_ale_axis_limits_zoom_without_changing_effects(tmp_path):
    import json
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = population().with_features(population().features.with_columns(
        pl.Series("x", [0.] * 9 + [.05, .1, .2, .5, 1., 2., 100.])))
    report = analytic(data, lambda f: 1 + f["x"].to_numpy()).explain(data)
    edges = {"x": [0, .1, .5, 2, 100]}
    full = report.ale("x", edges=edges)
    zoomed = report.ale("x", edges=edges, xlim=(0, 2))
    assert zoomed.table.equals(full.table)
    assert zoomed.support.equals(full.support)
    assert zoomed.settings["edges"] == full.settings["edges"]
    assert zoomed.settings["row_indices"] == full.settings["row_indices"]
    assert zoomed.table["value"].max() > 2
    fig = zoomed.plot()
    np.testing.assert_allclose(fig.axes[0].get_xlim(), (0, 2))
    assert len(fig.axes[0].lines[0].get_xdata()) == full.table.height
    plt.close(fig)
    fig = zoomed.plot(xlim=(None, 1))
    assert fig.axes[0].get_xlim()[1] == 1
    plt.close(fig)
    fig = zoomed.plot(xlim=(None, None))
    assert fig.axes[0].get_xlim()[1] > 2
    plt.close(fig)
    assert zoomed.settings["xlim"] == [0., 2.]
    zoomed.export(tmp_path / "zoomed")
    settings = json.loads((tmp_path / "zoomed" / "settings.json").read_text())
    assert settings["xlim"] == [0., 2.]
    assert (tmp_path / "zoomed" / "effect.png").is_file()
    assert (tmp_path / "zoomed" / "effect.svg").is_file()


@pytest.mark.parametrize("xlim", [2, [0], [0, 1, 2], (2, 0), (1, 1),
                                  (0, np.inf), (np.nan, 1), ("bad", 1)])
def test_ale_invalid_axis_limits(xlim):
    data = population()
    report = analytic(data, lambda f: 1 + f["x"].to_numpy()).explain(data)
    with pytest.raises(ValueError, match="xlim"):
        report.ale("x", xlim=xlim)
    with pytest.raises(ValueError, match="xlim"):
        report.ale("x", bins=2).plot(xlim=xlim)


def test_axis_limits_reject_heatmaps_and_categories():
    data = population()
    report = analytic(data, lambda f: 1 + f["x"].to_numpy()).explain(data)
    with pytest.raises(ValueError, match="one-feature numeric"):
        report.ale(["x", "z"], bins=2, xlim=(0, 2))
    with pytest.raises(ValueError, match="one-feature numeric"):
        report.ale(["x", "z"], bins=2).plot(xlim=(0, 2))
    with pytest.raises(ValueError, match="ylim requires a one-feature"):
        report.pdp(["x", "z"], grid_size=3).plot(ylim=(0, 2))
    categorical = data.with_features(data.features.with_columns(
        pl.Series("region", ["A", "B"] * 8)))
    result = fit(categorical, encoder=OneHotEncoder()).explain(categorical).pdp("region")
    with pytest.raises(ValueError, match="one-feature numeric"):
        result.plot(xlim=(0, 2))
    import matplotlib.pyplot as plt
    figure = result.plot(ylim=(0, 2))
    assert figure.axes[0].get_ylim() == (0, 2)
    plt.close(figure)


@pytest.mark.parametrize("method", ["pdp", "ice", "ale"])
def test_effect_ylim_caps_only_the_main_plot(method):
    import matplotlib.pyplot as plt

    data = population()
    report = analytic(data, lambda f: 1 + f["x"].to_numpy() ** 3).explain(data)
    options = {"edges": {"x": [0, 1, 2, 3]}} if method == "ale" else {}
    result = getattr(report, method)("x", **options)
    full = result.plot(cap_outliers=False)
    capped = result.plot(ylim=(None, 5))
    assert full.axes[0].get_ylim()[1] > 5
    assert capped.axes[0].get_ylim()[1] == 5
    assert capped.axes[0].get_ylim()[0] >= full.axes[0].get_ylim()[0]
    assert capped.axes[1].get_ylim() == full.axes[1].get_ylim()
    plt.close(full)
    plt.close(capped)


@pytest.mark.parametrize("method", ["pdp", "ice"])
def test_effect_plot_caps_extreme_feature_and_prediction(method):
    import matplotlib.pyplot as plt

    data = population()
    report = analytic(data, lambda f: 1 + f["x"].to_numpy()).explain(data)
    grid = [0., 1., 2., 1000.]
    result = report.pdp("x", grids={"x": grid}) if method == "pdp" else report.ice("x", grid=grid)
    automatic = result.plot(cap_outliers=True)
    full = result.plot()
    manual_x = result.plot(xlim=(None, None), cap_outliers=True)
    try:
        ax = automatic.axes[0]
        assert 2 < ax.get_xlim()[1] < 10
        assert 3 < ax.get_ylim()[1] < 10
        assert ax.get_title(loc="right") == "Outliers clipped"
        assert full.axes[0].get_xlim()[1] > 1000
        assert full.axes[0].get_ylim()[1] > 1001
        assert manual_x.axes[0].get_xlim() == full.axes[0].get_xlim()
        assert manual_x.axes[0].get_ylim() == ax.get_ylim()
        assert result.table["prediction"].max() == 1001
        assert automatic.axes[1].get_ylim() == full.axes[1].get_ylim()
    finally:
        for fig in (automatic, full, manual_x):
            plt.close(fig)


def test_effect_heatmap_caps_color_scale_and_keeps_grid():
    import matplotlib.pyplot as plt

    data = population()
    report = analytic(data, lambda f: 1 + f["x"].to_numpy() + f["z"].to_numpy()
                      + 1000 * ((f["x"] == 3) & (f["z"] == 3)).to_numpy()).explain(data)
    result = report.pdp(["x", "z"], grids={"x": range(4), "z": range(4)})
    automatic, full = result.plot(cap_outliers=True), result.plot()
    try:
        image = automatic.axes[0].images[0]
        assert image.get_clim()[1] < 10
        assert image.colorbar.extend == "max"
        assert full.axes[0].images[0].get_clim()[1] == 1007
        np.testing.assert_array_equal(image.get_array(), full.axes[0].images[0].get_array())
    finally:
        plt.close(automatic)
        plt.close(full)


def test_mixed_native_one_hot_and_selected_levels():
    data = population()
    data = data.with_features(data.features.with_columns(pl.Series("region", ["A", "B"] * 8)))
    data = replace(data, schema=None)
    native, encoded = fit(data), fit(data, encoder=OneHotEncoder())
    ensemble = blend([native, encoded])
    report = ensemble.explain(data)
    np.testing.assert_allclose(report.adapter.predict(report.frame, np.arange(16)), ensemble.predict(data), rtol=1e-6)
    result = report.pdp("region", grids={"region": ["A", "B", "unseen", None]})
    for row in result.table.iter_rows(named=True):
        changed = data.with_features(data.features.with_columns(pl.lit(row["value"], dtype=pl.String).alias("region")))
        np.testing.assert_allclose(row["prediction"], ensemble.predict(changed).mean(), rtol=1e-6)
    with pytest.raises(ValueError, match="numeric"):
        report.ale("region")
    selected = ModelRecipe(model=LightGBMModel(), encoder=OneHotEncoder(), params={
        "n_estimators": 3, "num_threads": 1, "min_data_in_leaf": 1}).fit(
            data, feature_names=["x", "region__A"], feature_stage="encoded")
    selected_report = blend([native, selected]).explain(data)
    np.testing.assert_allclose(selected_report.adapter.predict(selected_report.frame, np.arange(16)),
                               blend([native, selected]).predict(data), rtol=1e-6)


def test_pca_coordinates_compatibility_and_saved_models(tmp_path):
    data = population()
    preprocessing = [PreprocessingStep("ages", PCAReducer(2), ["x", "z"])]
    pipeline = fit(data, preprocessing=preprocessing)
    report = pipeline.explain(data)
    assert report.frame.columns == ["ages__pca_1", "ages__pca_2"]
    np.testing.assert_allclose(report.adapter.predict(report.frame, np.arange(16)), pipeline.predict(data), rtol=1e-6)
    report.pdp("ages__pca_1")
    shared = blend([pipeline, pipeline])
    shared.explain(data)
    selected = ModelRecipe(model=LightGBMModel(), preprocessing=preprocessing, params={
        "n_estimators": 3, "num_threads": 1, "min_data_in_leaf": 1}).fit(
            data, feature_names=["ages__pca_1"], feature_stage="model")
    assert blend([pipeline, selected]).explain(data, feature_space="processed").feature_names == ["ages__pca_1", "ages__pca_2"]
    shared.save(str(tmp_path / "ensemble"))
    from ins_gbm import load_ensemble
    restored = load_ensemble(str(tmp_path / "ensemble"))
    restored_report = restored.explain(data)
    np.testing.assert_allclose(restored_report.adapter.predict(restored_report.frame, np.arange(16)), shared.predict(data), rtol=1e-6)
    other = fit(data.with_features(data.features.with_columns((pl.col("x") * 2).alias("x"))), preprocessing=preprocessing)
    with pytest.raises(ValueError, match="Incompatible"):
        blend([pipeline, other]).explain(data, feature_space="processed")
    with pytest.raises(ValueError, match="raw/component"):
        blend([pipeline, fit(data)]).explain(data, feature_space="processed")


def exact_shap(report, row, background):
    names = report.frame.columns
    result = np.zeros(len(names))
    source = report.frame.row(row, named=True)
    n = len(names)
    for j, feature in enumerate(names):
        rest = [name for name in names if name != feature]
        for size in range(n):
            for subset in combinations(rest, size):
                left = background.with_columns([pl.lit(source[name]).alias(name) for name in subset])
                right = left.with_columns(pl.lit(source[feature]).alias(feature))
                context = np.full(background.height, row)
                difference = report.adapter.predict(right, context).mean() - report.adapter.predict(left, context).mean()
                result[j] += math.factorial(size) * math.factorial(n - size - 1) / math.factorial(n) * difference
    return result


@pytest.mark.parametrize("scale", ["response", "rate", "link"])
def test_shap_exact_blend_and_context(scale):
    pytest.importorskip("shap")
    data = replace(population(), exposure=pl.Series(np.linspace(.4, 2, 16)),
                   offset=pl.Series(np.linspace(-.3, .4, 16)))
    first = analytic(data, lambda f: np.exp(.2 * f["x"].to_numpy() + .1 * f["z"].to_numpy()))
    second = analytic(data, lambda f: np.exp(-.4 * f["x"].to_numpy() + .3 * f["z"].to_numpy()))
    report = blend([first, second]).explain(data, background=data, prediction_type=scale)
    result = report.shap(engine="permutation", n_permutations=1)
    for row in [0, 7, 15]:
        values = result.contributions.filter(pl.col("row") == row)["contribution"]
        np.testing.assert_allclose(values, exact_shap(report, row, report.frame), atol=2e-7)
    np.testing.assert_allclose(result.predictions["residual"], 0, atol=2e-7)
    # Context-specific reference means differ when exposure/offset vary.
    if scale != "rate":
        assert result.predictions["base_value"].n_unique() > 1


def test_native_lightgbm_and_random_forest_shap():
    pytest.importorskip("shap")
    data = replace(population(), target=pl.Series(np.arange(16) + 1.))
    for forest, scale in [(False, "link"), (True, "response")]:
        pipeline = fit(data, forest=forest)
        report = pipeline.explain(data, background=data, prediction_type=scale)
        tree = report.shap(engine="tree", n_permutations=1)
        general = report.shap(engine="permutation", n_permutations=1)
        assert tree.settings["engine"] == "tree"
        np.testing.assert_allclose(tree.contributions["contribution"], general.contributions["contribution"], atol=2e-6)
    report = fit(data).explain(data, background=data)
    assert report.shap(n_permutations=1).settings["engine"] == "permutation"
    with pytest.raises(ValueError, match="ineligible"):
        report.shap(engine="tree")


@pytest.mark.parametrize("ensemble", [False, True])
def test_eager_shap_reuses_results_and_respects_overrides(ensemble):
    pytest.importorskip("shap")
    data = population()
    pipeline = analytic(data, lambda f: 1 + f["x"].to_numpy() + f["z"].to_numpy())
    model = blend([pipeline, pipeline]) if ensemble else pipeline
    events = []
    report = model.explain(data, background=data, progress_callback=events.append,
                           shap_kwargs={"max_samples": 2, "max_background": 3,
                                        "n_permutations": 1})
    assert any(event.message == "shap" for event in events)
    events.clear()
    result = report.shap()
    assert report.shap(max_samples=2) is result
    assert not events
    assert result.predictions.height == 2
    np.testing.assert_allclose(result.predictions["residual"], 0, atol=1e-6)
    changed = report.shap(max_samples=3)
    assert changed is not result
    assert changed.predictions.height == 3
    assert events
    assert report.shap(max_samples=3) is changed


def test_lazy_shap_cache_and_eager_validation():
    pytest.importorskip("shap")
    data = population()
    pipeline = analytic(data, lambda f: 1 + f["x"].to_numpy())
    report = pipeline.explain(data, background=data)
    assert report._shap_cache is None
    result = report.shap(max_samples=2, n_permutations=1, weights=np.ones(16))
    assert report.shap(max_samples=2, n_permutations=1, weights=[1.] * 16) is result
    assert report.shap(max_samples=2, n_permutations=1, weights=np.arange(1, 17)) is not result
    with pytest.raises(ValueError, match="background"):
        pipeline.explain(data, shap_kwargs={})
    with pytest.raises(TypeError, match="shap_kwargs"):
        pipeline.explain(data, shap_kwargs=True)
    with pytest.raises(TypeError, match="unexpected keyword"):
        pipeline.explain(data, background=data, shap_kwargs={"typo": 1})


def test_categorical_and_pca_shap():
    pytest.importorskip("shap")
    data = population().with_features(population().features.with_columns(pl.Series("region", ["A", "B"] * 8)))
    pipeline = fit(data, encoder=OneHotEncoder(), preprocessing=[PreprocessingStep("ages", PCAReducer(1), ["x", "z"])])
    report = pipeline.explain(data, background=data)
    result = report.shap(n_permutations=1)
    assert set(result.summary()["feature"]) == {"region", "ages__pca_1"}
    assert not any("region__" in name for name in result.summary()["feature"])
    assert result.settings["engine"] == "permutation"


def test_weighting_groups_repeats_segments_exports_and_plots(tmp_path):
    pytest.importorskip("shap")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = population()
    report = analytic(data, lambda f: (1 + f["x"].to_numpy()) * (1 + f["z"].to_numpy())).explain(data, background=data)
    result = report.shap(engine="permutation", n_permutations=1, n_repeats=2)
    grouped = result.summary(groups={"all": ["x", "z"]})
    summed = result.contributions.group_by("repeat", "row").agg(pl.col("contribution").sum())
    np.testing.assert_allclose(grouped["mean_abs_contribution"][0], summed["contribution"].abs().mean())
    assert result.segment_summary(["a", "b"] * 8).height == 4
    result.export(tmp_path / "shap")
    beeswarm = result.plot_beeswarm()
    assert beeswarm.axes[1].get_ylabel() == "Feature value"
    result.plot_waterfall(output_path=tmp_path / "waterfall.svg")
    result.plot_dependence("x", auto_color=True)
    assert len(result.plot_dependence("x").axes) == 1
    manual = result.plot_dependence("z", "x", tmp_path / "dependence.png", auto_color=True)
    assert manual.axes[1].get_ylabel() == "x"
    assert (tmp_path / "dependence.png").stat().st_size > 0
    report.pdp(["x", "z"], grid_size=3).export(tmp_path / "pdp")
    report.ice("x", grid_size=3, centered=True).export(tmp_path / "ice")
    report.ale("x", bins=2).export(tmp_path / "ale")
    assert (tmp_path / "shap/settings.json").exists()
    assert (tmp_path / "pdp/support.csv").exists()
    plt.close("all")


def test_shap_renderers_receive_weighted_and_row_specific_values(monkeypatch):
    shap = pytest.importorskip("shap")
    import matplotlib.pyplot as plt

    contributions = pl.DataFrame({"feature": ["x", "region"] * 4,
                                  "row": [0, 0, 1, 1] * 2, "repeat": [0] * 4 + [1] * 4,
                                  "contribution": [1., 4., -90., 4., 3., 4., 90., 4.]})
    predictions = pl.DataFrame({"row": [0, 1] * 2, "repeat": [0, 0, 1, 1],
                                 "base_value": [0., 1., 5., 7.]})
    samples = pl.DataFrame({"x": [1., 2.], "region": [None, "B"]})
    result = ShapResult(contributions, predictions, samples,
                        {"units": "response", "feature_metadata": {"region": {"kind": "categorical"}}},
                        np.array([9., 1.]))
    rendered = {}

    def capture(render):
        def call(explanation, **kwargs):
            rendered[render.__name__] = explanation
            return render(explanation, **kwargs)
        return call

    for name in ("bar", "beeswarm", "waterfall"):
        monkeypatch.setattr(shap.plots, name, capture(getattr(shap.plots, name)))
    figures = [result.plot_importance(), result.plot_beeswarm(), result.plot_waterfall(row=0, repeat=1)]
    try:
        assert list(rendered["bar"].feature_names) == ["x", "region"]
        np.testing.assert_allclose(rendered["bar"].values, [10.8, 4.])
        assert list(rendered["beeswarm"].feature_names) == ["x", "region"]
        np.testing.assert_allclose(rendered["beeswarm"].values, [[2., 4.], [0., 4.]])
        assert rendered["beeswarm"].data[0, 1] == "missing"
        assert rendered["waterfall"].base_values == 5.
        np.testing.assert_allclose(rendered["waterfall"].values, [3., 4.])
    finally:
        for figure in figures:
            plt.close(figure)


def test_shap_plot_limits_preserve_outliers_in_stored_values(tmp_path):
    pytest.importorskip("shap")
    import matplotlib.pyplot as plt

    contributions = pl.DataFrame({"feature": ["x"] * 4, "row": range(4), "repeat": [0] * 4,
                                  "contribution": [-1., 0., 1., 1000.]})
    predictions = pl.DataFrame({"row": range(4), "repeat": [0] * 4, "base_value": [2.] * 4,
                                 "prediction": [1., 2., 3., 1002.]})
    result = ShapResult(contributions, predictions, pl.DataFrame({"x": [0., 1., 2., 1000.]}),
                        {"units": "response", "feature_metadata": {"x": {"kind": "numeric"}}}, np.ones(4))
    full = result.plot_dependence("x")
    automatic = result.plot_dependence("x", cap_outliers=True)
    capped = result.plot_dependence("x", ylim=(None, 2), output_path=tmp_path / "capped.svg")
    assert full.axes[0].get_ylim()[1] > 1000
    assert full.axes[0].get_xlim()[1] > 1000
    assert 2 < automatic.axes[0].get_xlim()[1] < 10
    assert 1 < automatic.axes[0].get_ylim()[1] < 10
    assert capped.axes[0].get_ylim()[1] == 2
    assert -2 < capped.axes[0].get_ylim()[0] <= -1
    np.testing.assert_allclose(np.sort(capped.axes[0].collections[0].get_offsets()[:, 1]),
                               contributions["contribution"])
    assert (tmp_path / "capped.svg").is_file()

    automatic_swarm = result.plot_beeswarm(cap_outliers=True)
    assert 1 < automatic_swarm.axes[0].get_xlim()[1] < 10
    swarm = result.plot_beeswarm(xlim=(-2, 2))
    assert swarm.axes[0].get_xlim() == (-2, 2)
    offsets = np.concatenate([points.get_offsets()[:, 0] for points in swarm.axes[0].collections])
    np.testing.assert_allclose(np.sort(offsets), [-1., 0., 1., 2.])
    importance = result.plot_importance(xlim=(0, 2))
    assert importance.axes[0].get_xlim() == (0, 2)
    assert result.summary()["mean_abs_contribution"][0] == 250.5
    waterfall = result.plot_waterfall(row=3, xlim=(0, 5))
    assert all(axis.get_xlim() == (0, 5) for axis in waterfall.axes)
    assert result.contributions.equals(contributions)
    for fig in (full, automatic, capped, automatic_swarm, swarm, importance, waterfall):
        plt.close(fig)
    with pytest.raises(ValueError, match="ylim"):
        result.plot_dependence("x", ylim=(2, -2))
    with pytest.raises(ValueError, match="xlim"):
        result.plot_beeswarm(xlim=(None, np.inf))


@pytest.mark.parametrize("excel", [False, True])
def test_missing_sentinel_is_displayed_in_single_plots_and_report_export(tmp_path, monkeypatch, excel):
    pytest.importorskip("shap")
    if excel:
        pytest.importorskip("xlsxwriter")
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    sentinel = -999_999_999
    missing_value = {"x": sentinel}
    data = population()
    data = data.with_features(data.features.with_columns(
        pl.when(pl.col("z") == 0).then(sentinel).otherwise(pl.col("x")).cast(pl.Float32).alias("x")))
    stored_sentinel = float(np.float32(sentinel))
    report = analytic(data, lambda f: 2 + np.where(f["x"].to_numpy() == stored_sentinel, 50,
                                                 f["x"].to_numpy())).explain(data, background=data)
    result = report.shap(engine="permutation", n_permutations=1)

    dependence = result.plot_dependence("x", missing_value=sentinel, color_by="z")
    ax = dependence.axes[0]
    try:
        points = np.asarray(ax.collections[0].get_offsets())
        missing_x = next(tick for tick in ax.get_xticklabels() if tick.get_text() == "Missing").get_position()[0]
        assert -1 < missing_x < 0
        assert np.count_nonzero(points[:, 0] == missing_x) == 4
        assert len(points) == data.features.height
        assert ax.get_xlim()[0] > -1
        assert ax.get_ylim()[1] > points[:, 1].max()
    finally:
        plt.close(dependence)

    pdp = report.pdp("x", missing_value=missing_value, grid_size=4, percentiles=(0, 1))
    assert pdp.table["value"].to_list() == [stored_sentinel, 0, 1, 2, 3]
    assert pdp.support["count"].to_list() == [4, 3, 3, 3, 3]
    assert pdp.table["prediction"][0] == 52
    assert result.samples["x"].min() == stored_sentinel
    ale = report.ale("x", bins=2, missing_value={"x": 3})
    assert ale.settings["excluded_missing_rows"] == 7

    saved_missing = set()
    savefig = Figure.savefig

    def save(figure, path, **kwargs):
        ax = figure.axes[0]
        if any(tick.get_text() == "Missing" for tick in ax.get_xticklabels()):
            assert ax.get_xlim()[0] > -1
            saved_missing.add("dependence" if ax.get_ylabel().startswith("SHAP") else ax.get_title().split()[0].lower())
        return savefig(figure, path, **kwargs)

    monkeypatch.setattr(Figure, "savefig", save)
    destination = tmp_path / ("bundle.xlsx" if excel else "bundle")
    report.export(destination, shap_result=result, include_dependence=True, include_pdp=True,
                  missing_value=missing_value)
    assert saved_missing == {"dependence", "pdp"}
    if excel:
        assert destination.is_file()
    else:
        assert pl.read_csv(destination / "samples.csv")["x"].min() == stored_sentinel
        assert pl.read_csv(destination / "pdp" / "001_x" / "effects.csv")["value"].min() == stored_sentinel
        saved_missing.clear()
        result.export(tmp_path / "shap", include_dependence=True, missing_value=missing_value)
        assert saved_missing == {"dependence"}
        saved_missing.clear()
        report.ice("x", grid=[0, 3, sentinel], missing_value=missing_value).export(tmp_path / "ice")
        assert saved_missing == {"ice"}


def test_shap_importance_caps_extreme_bar_with_zero_origin():
    pytest.importorskip("shap")
    import matplotlib.pyplot as plt

    features = ["a", "b", "c", "d"]
    contributions = pl.DataFrame({"feature": features, "row": [0] * 4, "repeat": [0] * 4,
                                  "contribution": [1., 2., 3., 1000.]})
    result = ShapResult(contributions, pl.DataFrame(), pl.DataFrame({name: [0] for name in features}),
                        {"units": "response"}, np.ones(1))
    figure = result.plot_importance(cap_outliers=True)
    try:
        ax = figure.axes[0]
        assert ax.get_xlim()[0] == 0
        assert 3 < ax.get_xlim()[1] < 10
        assert ax.get_title(loc="right") == "Outliers clipped"
    finally:
        plt.close(figure)


def test_shap_beeswarm_keeps_sparse_effects_visible():
    pytest.importorskip("shap")
    import matplotlib.pyplot as plt

    values = [0.] * 16 + [-2., -2., -2., -1000.]
    contributions = pl.DataFrame({"feature": ["x"] * len(values), "row": range(len(values)),
                                  "repeat": [0] * len(values), "contribution": values})
    result = ShapResult(contributions, pl.DataFrame(), pl.DataFrame({"x": range(len(values))}),
                        {"units": "response", "feature_metadata": {"x": {"kind": "numeric"}}},
                        np.ones(len(values)))
    figure = result.plot_beeswarm(cap_outliers=True)
    try:
        lower, upper = figure.axes[0].get_xlim()
        assert -10 < lower < -2 < 0 < upper
    finally:
        plt.close(figure)


def test_report_export_one_pdp_and_dependence_per_ensemble_feature(tmp_path, monkeypatch):
    data = population()
    first = analytic(data, lambda f: 1 + f["x"].to_numpy())
    second = analytic(data, lambda f: 7 + 3 * f["x"].to_numpy() + f["z"].to_numpy())
    report = blend([first, second]).explain(data, background=data)
    original = ShapResult.plot_dependence
    colors = []

    def plot_dependence(self, feature, **kwargs):
        colors.append((feature, kwargs["auto_color"]))
        return original(self, feature, **kwargs)

    monkeypatch.setattr(ShapResult, "plot_dependence", plot_dependence)
    report.export(tmp_path, include_pdp=True, include_dependence=True, auto_color=True,
                  shap_kwargs={"engine": "permutation", "max_samples": 4, "n_permutations": 1},
                  pdp_kwargs={"grids": {"x": [0, 3], "z": [0, 3]}})
    assert colors == [(feature, True) for feature in report.feature_names]
    assert (tmp_path / "contributions.csv").is_file()
    assert (tmp_path / "predictions.csv").is_file()
    assert (tmp_path / "importance.svg").is_file()
    assert (tmp_path / "beeswarm.png").is_file()
    assert sorted(path.name for path in (tmp_path / "pdp").iterdir()) == ["001_x", "002_z"]
    assert len(list((tmp_path / "dependence").glob("*.png"))) == 2
    exported = pl.read_csv(tmp_path / "pdp" / "001_x" / "effects.csv")
    np.testing.assert_allclose(exported["prediction"], [4.75, 10.75])


def test_report_excel_export_bundles_tables_and_figures(tmp_path):
    pytest.importorskip("xlsxwriter")
    from xml.etree import ElementTree
    from zipfile import ZipFile

    data = population()
    data = replace(data.with_features(data.features.with_columns(pl.Series("region", ["east", "=west"] * 8))),
                   schema=None)
    report = analytic(data, lambda f: 2 + f["x"].to_numpy() + f["z"].to_numpy()).explain(
        data, background=data, feature_space="raw")
    result = report.shap(engine="permutation", max_samples=3, n_permutations=1)
    path = tmp_path / "bundle.xlsx"
    report.export(path, shap_result=result, include_pdp=True, include_dependence=True,
                  pdp_kwargs={"grids": {"x": [0, 3], "z": [0, 3], "region": ["east", "=west"]}})
    assert list(tmp_path.iterdir()) == [path]

    with ZipFile(path) as workbook:
        book = ElementTree.fromstring(workbook.read("xl/workbook.xml"))
        sheets = [sheet.attrib["name"] for sheet in book.findall(".//{*}sheet")]
        assert sheets == ["Charts", "Importance", "Samples", "Settings", "PDP", "PDP support"]
        pdp = ElementTree.fromstring(workbook.read("xl/worksheets/sheet5.xml"))
        assert [cell.text for cell in pdp.findall(".//{*}t")] == [
            "feature", "value", "prediction", "x", "x", "z", "z", "region", "east", "region", "=west",
        ]
        assert not pdp.findall(".//{*}f")
        predictions = pdp.findall(".//{*}c[@r='C2']/{*}v")
        assert float(predictions[0].text) == 3.5
        drawings = ElementTree.fromstring(workbook.read("xl/drawings/drawing1.xml"))
        assert [image.attrib["descr"] for image in drawings.findall(".//{*}cNvPr")] == [
            "SHAP importance", "SHAP beeswarm", "SHAP dependence: x", "SHAP dependence: z",
            "SHAP dependence: region", "PDP: x", "PDP: z", "PDP: region",
        ]


@pytest.mark.parametrize("excel", [False, True])
def test_report_export_continues_after_plot_and_feature_failures(tmp_path, monkeypatch, capsys, excel):
    from xml.etree import ElementTree
    from zipfile import ZipFile

    import matplotlib.pyplot as plt

    if excel:
        pytest.importorskip("xlsxwriter")
    data = population()
    report = analytic(data, lambda f: 2 + f["x"].to_numpy() + f["z"].to_numpy()).explain(data, background=data)
    result = report.shap(engine="permutation", max_samples=3, n_permutations=1)
    original_pdp = report.pdp
    original_dependence = result.plot_dependence

    def calculate_pdp(feature, **kwargs):
        if feature == "x":
            raise ValueError("no usable grid")
        return original_pdp(feature, **kwargs)

    def plot_dependence(feature, **kwargs):
        if feature == "x":
            plt.figure()
            raise RuntimeError("cannot draw points")
        return original_dependence(feature, **kwargs)

    monkeypatch.setattr(report, "pdp", calculate_pdp)
    monkeypatch.setattr(result, "plot_dependence", plot_dependence)
    destination = tmp_path / ("bundle.xlsx" if excel else "bundle")
    figures = plt.get_fignums()
    report.export(destination, shap_result=result, include_pdp=True, include_dependence=True)
    assert plt.get_fignums() == figures
    errors = capsys.readouterr().err
    assert "SHAP dependence: x: RuntimeError: cannot draw points" in errors
    assert "PDP calculation for 'x': ValueError: no usable grid" in errors
    if excel:
        with ZipFile(destination) as workbook:
            drawings = ElementTree.fromstring(workbook.read("xl/drawings/drawing1.xml"))
            assert [image.attrib["descr"] for image in drawings.findall(".//{*}cNvPr")] == [
                "SHAP importance", "SHAP beeswarm", "SHAP dependence: z", "PDP: z",
            ]
    else:
        assert (destination / "contributions.csv").is_file()
        assert not (destination / "dependence" / "001_x.png").exists()
        assert (destination / "dependence" / "002_z.png").is_file()
        assert not (destination / "pdp" / "001_x").exists()
        assert (destination / "pdp" / "002_z" / "effect.png").is_file()


def test_effect_export_keeps_tables_and_other_formats_after_save_failure(tmp_path, monkeypatch, capsys):
    from pathlib import Path

    from matplotlib.figure import Figure

    data = population()
    pdp = analytic(data, lambda f: 1 + f["x"].to_numpy()).explain(data).pdp("x")
    savefig = Figure.savefig

    def save(figure, path, **kwargs):
        if Path(path).suffix == ".png":
            Path(path).write_bytes(b"incomplete")
            raise ValueError("PNG encoding error")
        return savefig(figure, path, **kwargs)

    monkeypatch.setattr(Figure, "savefig", save)
    pdp.export(tmp_path)
    assert "PDP: x (PNG): ValueError: PNG encoding error" in capsys.readouterr().err
    assert (tmp_path / "effects.csv").is_file()
    assert (tmp_path / "effect.svg").is_file()
    assert not (tmp_path / "effect.png").exists()


@pytest.mark.parametrize("excel", [False, True])
def test_report_export_propagates_pdp_cancellation(tmp_path, excel):
    if excel:
        pytest.importorskip("xlsxwriter")
    data = population()
    report = analytic(data, lambda f: 1 + f["x"].to_numpy()).explain(data, background=data)
    result = report.shap(engine="permutation", max_samples=2, n_permutations=1)
    report.should_stop = lambda: True
    destination = tmp_path / "bundle.xlsx" if excel else tmp_path
    if excel:
        destination.write_bytes(b"previous workbook")
    with pytest.raises(PipelineCancelled):
        report.export(destination, shap_result=result, include_pdp=True)
    if excel:
        assert destination.read_bytes() == b"previous workbook"


@pytest.mark.parametrize("categorical", [False, True])
def test_dependence_uses_shap_auto_color_and_readable_labels(categorical, monkeypatch):
    shap = pytest.importorskip("shap")
    import matplotlib.pyplot as plt

    group = np.repeat(np.arange(4), 12)
    signal = np.tile(np.arange(12), 4)
    distractor = np.tile([0, 1, 1, 0], 12)
    order = np.random.default_rng(42).permutation(len(group))
    if categorical:
        primary = [f"level {value}" for value in group]
        candidate = [float(value % 3) for value in signal]
        effect = np.choose(signal % 3, [2., -3., 1.])
    else:
        primary = group
        candidate = signal.tolist()
        effect = signal
    candidate[0] = None
    samples = pl.DataFrame({"primary": primary, "distractor": distractor, "signal": candidate,
                            "tied": candidate, "missing": [None] * len(group)})[order]
    # The distractor dominates each repeat but cancels in the plotted average.
    response = (group * 100 + (2 * (group % 2) - 1) * effect)[order]
    noise = 1000 * distractor[order]
    contributions = pl.DataFrame({"feature": ["primary"] * (2 * len(group)),
                                  "row": np.tile(np.arange(len(group)), 2),
                                  "repeat": np.repeat([0, 1], len(group)),
                                  "contribution": np.r_[response + noise, response - noise]})
    metadata = {name: {"kind": "numeric"} for name in samples.columns}
    if categorical:
        for name in ("primary", "signal", "tied"):
            metadata[name]["kind"] = "categorical"
    settings = {"units": "response", "feature_metadata": metadata}
    result = ShapResult(contributions, pl.DataFrame(), samples, settings, np.ones(len(group)))
    requested_interactions = []
    render = shap.dependence_plot

    def capture(*args, **kwargs):
        requested_interactions.append(kwargs["interaction_index"])
        np.testing.assert_allclose(args[1][:, args[0]], response)
        return render(*args, **kwargs)

    monkeypatch.setattr(shap, "dependence_plot", capture)
    figure = result.plot_dependence("primary", auto_color=True)
    try:
        figure.canvas.draw()
        if categorical:
            assert {label.get_text() for label in figure.axes[0].get_xticklabels()} == set(primary)
        assert requested_interactions == ["auto"]
    finally:
        plt.close(figure)

    for fallback_samples in (samples.select("primary"), samples.select("primary").with_columns(
            pl.lit(.1).alias("constant"), pl.lit(None).alias("missing"))):
        fallback = replace(result, samples=fallback_samples).plot_dependence("primary", auto_color=True)
        try:
            assert len(fallback.axes) == 1
        finally:
            plt.close(fallback)
    assert requested_interactions[1:] == [None, None]


def test_optional_dependency_validation_cancellation_and_sampling(monkeypatch):
    data = population()
    pipeline = analytic(data, lambda f: np.ones(f.height))
    report = pipeline.explain(data)
    with pytest.raises(ValueError, match="background"):
        report.shap()
    with pytest.raises(ValueError, match="weights"):
        report.pdp("x", weights=[-1] * 16)
    with pytest.raises(ValueError, match="Unknown"):
        report.pdp("missing")
    with pytest.raises(ValueError, match="positive integer"):
        report.pdp("x", max_samples=0)
    with pytest.raises(PipelineCancelled):
        pipeline.explain(data, should_stop=lambda: True).pdp("x")
    assert report.pdp("x", max_samples=5).settings["row_indices"] == report.pdp("x", max_samples=5).settings["row_indices"]
    monkeypatch.setitem(sys.modules, "shap", None)
    with pytest.raises(ImportError, match="explain"):
        pipeline.explain(data, background=data).shap()
    assert report.pdp("x").table.height > 0


@pytest.mark.parametrize("distribution_aware", [True, False])
@pytest.mark.parametrize("scale", ["response", "rate", "link"])
def test_stacking_diagnostics_follow_actual_meta_prediction(distribution_aware, scale):
    from sklearn.linear_model import PoissonRegressor, Ridge

    data = replace(population(), exposure=pl.Series(np.linspace(.4, 2, 16)),
                   offset=pl.Series(np.linspace(-.2, .2, 16)))
    pipelines = [analytic(data, lambda f: 1 + f["x"].to_numpy()),
                 analytic(data, lambda f: 2 + f["z"].to_numpy())]
    base = np.column_stack([p.predict(data) for p in pipelines])
    x = np.log(base / (data.exposure.to_numpy() * np.exp(data.offset.to_numpy()))[:, None]) if distribution_aware else base
    meta = (PoissonRegressor(alpha=.1) if distribution_aware else Ridge()).fit(x, np.arange(16) + 1.)
    fitted = FittedStackingEnsemble(meta, pipelines, None, distribution_aware)
    ensemble = EnsembleResult(fitted, pipelines)
    report = ensemble.explain(data, prediction_type=scale)
    for value in [.5, 2.5]:
        changed = data.with_features(data.features.with_columns(pl.lit(value).alias("x")))
        expected = ensemble.predict(changed).to_numpy()
        expected = np.log(expected) if scale == "link" else expected / data.exposure.to_numpy() if scale == "rate" else expected
        actual = report.pdp("x", grids={"x": [value]}).table["prediction"][0]
        np.testing.assert_allclose(actual, expected.mean(), rtol=2e-6)


@pytest.mark.parametrize("backend", ["lightgbm", "xgboost", "catboost", "random_forest"])
@pytest.mark.parametrize("objective", ["poisson", "gamma"])
def test_backend_prediction_parity_and_shap(backend, objective):
    pytest.importorskip("shap")
    if backend != "random_forest":
        pytest.importorskip(backend)
    from ins_gbm import CatBoostModel, XGBoostModel

    models = {"lightgbm": LightGBMModel, "xgboost": XGBoostModel,
              "catboost": CatBoostModel, "random_forest": RandomForestModel}
    params = {
        "lightgbm": {"n_estimators": 3, "min_data_in_leaf": 1, "num_threads": 1, "verbosity": -1},
        "xgboost": {"n_estimators": 3, "max_depth": 2, "nthread": 1},
        "catboost": {"iterations": 3, "depth": 2, "thread_count": 1, "verbose": False},
        "random_forest": {"n_estimators": 3, "max_depth": 2, "n_jobs": 1},
    }[backend]
    data = replace(population(), target=pl.Series(np.arange(16) + 1.), objective=objective,
                   exposure=pl.Series(np.linspace(.4, 2, 16)),
                   offset=None if backend == "random_forest" else pl.Series(np.linspace(-.2, .2, 16)))
    pipeline = ModelRecipe(models[backend](objective=objective), params=params).fit(data)
    for scale in (["response", "rate", "link"] if objective == "poisson" else ["response", "link"]):
        report = pipeline.explain(data, background=data, prediction_type=scale, batch_size=5)
        np.testing.assert_allclose(report.adapter.predict(report.frame, np.arange(16)), pipeline.predict(data, scale), rtol=1e-6)
        result = report.shap(max_samples=2, n_permutations=1)
        np.testing.assert_allclose(result.predictions["residual"], 0, atol=2e-5)
    if objective == "gamma":
        with pytest.raises(ValueError, match="invalid"):
            pipeline.explain(data, prediction_type="rate")


@pytest.mark.parametrize("method", ["blending", "seed_average", "bagging", "stacking"])
def test_real_ensemble_methods_parity_shap_and_saved_artifacts(method, tmp_path):
    pytest.importorskip("shap")
    from ins_gbm import EnsemblePipeline, load_ensemble

    data = replace(population(), target=pl.Series(np.arange(16) + 1.))
    pipeline = fit(data)
    kwargs = {"n_members": 2} if method in {"bagging", "seed_average"} else {}
    if method == "blending":
        kwargs["blend_weights"] = [1.]
    ensemble = EnsemblePipeline([pipeline], method=method, **kwargs).run()
    report = ensemble.explain(data, background=data, prediction_type="link")
    np.testing.assert_allclose(report.adapter.predict(report.frame, np.arange(16)), np.log(ensemble.predict(data)), rtol=1e-6)
    result = report.shap(max_samples=2, n_permutations=1)
    np.testing.assert_allclose(result.predictions["residual"], 0, atol=2e-6)
    ensemble.save(str(tmp_path / method))
    loaded = load_ensemble(str(tmp_path / method))
    loaded_report = loaded.explain(data, background=data, prediction_type="link")
    np.testing.assert_allclose(loaded_report.pdp("x").table["prediction"], report.pdp("x").table["prediction"])


def test_native_tree_context_corrections():
    pytest.importorskip("shap")
    data = replace(population(), target=pl.Series(np.arange(16) + 1.),
                   exposure=pl.Series(np.linspace(.4, 2, 16)),
                   offset=pl.Series(np.linspace(-.2, .2, 16)))
    pipeline = fit(data)
    report = pipeline.explain(data, background=data, prediction_type="link")
    native = report.shap(engine="tree", max_samples=3, n_permutations=1)
    general = report.shap(engine="permutation", max_samples=3, n_permutations=1)
    np.testing.assert_allclose(native.contributions["contribution"], general.contributions["contribution"], atol=2e-6)
    np.testing.assert_allclose(native.predictions["base_value"], general.predictions["base_value"], atol=2e-6)


def test_categorical_plot_and_missing_masking(tmp_path):
    pytest.importorskip("shap")
    import matplotlib.pyplot as plt

    data = replace(population().with_features(population().features.with_columns(
        pl.Series("region", ["A", "B", None, "unseen"] * 4))), schema=None)
    pipeline = fit(data, encoder=OneHotEncoder())
    report = pipeline.explain(data, background=data)
    result = report.shap(n_permutations=1)
    result.plot_dependence("region", color_by="x", output_path=tmp_path / "category.png")
    report.pdp("region").export(tmp_path / "category-pdp")
    report.ice("region", centered=True).export(tmp_path / "category-ice")
    plt.close("all")


def test_zero_weight_segments_are_explicitly_undefined():
    pytest.importorskip("shap")
    data = replace(population(), weight=pl.Series([0.] * 8 + [1.] * 8))
    report = analytic(data, lambda f: 1 + f["x"].to_numpy()).explain(data, background=data)
    result = report.shap(engine="permutation", n_permutations=1)
    segments = result.segment_summary(["zero"] * 8 + ["positive"] * 8)
    assert segments.filter(pl.col("segment") == "zero")["mean_abs_contribution"].null_count() == 2
    assert report.pdp("x", weights="uniform").settings["averaging_weights"] == [1.] * 16


@pytest.mark.parametrize("scale", ["response", "rate", "link"])
def test_clipped_custom_stacker_shap_matches_coalitions(scale):
    pytest.importorskip("shap")

    class Difference:
        def predict(self, x):
            return x[:, 0] - 2 * x[:, 1]

    data = replace(population(), exposure=pl.Series(np.linspace(.4, 2, 16)))
    pipelines = [analytic(data, lambda f: 1 + 3 * f["x"].to_numpy()),
                 analytic(data, lambda f: 1 + f["z"].to_numpy())]
    ensemble = EnsembleResult(FittedStackingEnsemble(Difference(), pipelines, None), pipelines)
    report = ensemble.explain(data, background=data, prediction_type=scale)
    result = report.shap(n_permutations=1)
    for row in [0, 7, 15]:
        np.testing.assert_allclose(result.contributions.filter(pl.col("row") == row)["contribution"],
                                   exact_shap(report, row, report.frame), atol=1e-6)


def test_progress_is_reported_and_unknown_grid_keys_fail():
    data = population()
    events = []
    report = analytic(data, lambda f: 1 + f["x"].to_numpy()).explain(data, progress_callback=events.append)
    report.pdp("x", grid_size=2)
    assert events and all(event.stage == "explain" for event in events)
    with pytest.raises(ValueError, match="Grid keys"):
        report.pdp("x", grids={"typo": [1, 2]})
    with pytest.raises(ValueError, match="Edge keys"):
        report.ale("x", edges={"typo": [1, 2]})


@pytest.mark.parametrize("scale", ["response", "rate", "link"])
@pytest.mark.parametrize("stacking", [False, True])
def test_raw_pca_ensemble_shap_and_interventions(scale, stacking, tmp_path, monkeypatch):
    pytest.importorskip("shap")
    from sklearn.linear_model import PoissonRegressor
    from ins_gbm import load_ensemble

    data = replace(population(), target=pl.Series(np.arange(16) + 1.),
                   exposure=pl.Series(np.linspace(.4, 2, 16)),
                   offset=pl.Series(np.linspace(-.2, .2, 16)))
    preprocessing = [PreprocessingStep("ages", PCAReducer(1), ["x", "z"])]
    first = fit(data, preprocessing=preprocessing)
    shifted = data.with_features(data.features.with_columns((pl.col("x") * 2).alias("x")))
    second = fit(shifted, preprocessing=preprocessing)
    pipelines = [first, second, fit(data)]
    if stacking:
        base = np.column_stack([p.predict(data) for p in pipelines])
        normalized = base / (data.exposure.to_numpy() * np.exp(data.offset.to_numpy()))[:, None]
        meta = PoissonRegressor(alpha=.1).fit(np.log(normalized), data.target.to_numpy())
        ensemble = EnsembleResult(FittedStackingEnsemble(meta, pipelines, None, True), pipelines)
    else:
        ensemble = blend(pipelines)
    report = ensemble.explain(data, background=data, prediction_type=scale, batch_size=7)
    assert report.feature_names == ["x", "z"]
    assert all(meta["stage"] == "raw" for meta in report.feature_metadata.values())

    def expected(changed):
        values = ensemble.predict(changed).to_numpy()
        return np.log(values) if scale == "link" else values / data.exposure.to_numpy() if scale == "rate" else values

    np.testing.assert_allclose(report._predict(report.frame, np.arange(16)), expected(data), rtol=2e-6, atol=2e-6)
    for value in [.5, 2.5]:
        changed = data.with_features(data.features.with_columns(pl.lit(value).alias("x")))
        ice = report.ice("x", grid=[value])
        np.testing.assert_allclose(ice.table["prediction"], expected(changed), rtol=2e-6, atol=2e-6)
    assert report.ale("x", bins=2).table.height == 2
    # Explanation may transform, but must never refit a reducer or scaler.
    def no_fit(*args, **kwargs):
        raise AssertionError("Explanation attempted to refit preprocessing")
    for pipeline in pipelines[:2]:
        reducer = pipeline.preprocessors[0].fitted_preprocessor
        monkeypatch.setattr(reducer.pca, "fit", no_fit)
        monkeypatch.setattr(reducer.scaler, "fit", no_fit)
    result = report.shap(n_permutations=1, max_samples=2)
    assert result.settings["feature_space"] == "raw"
    assert result.settings["engine"] == "permutation"
    for row, source in enumerate(result.settings["row_indices"]):
        values = result.contributions.filter(pl.col("row") == row)["contribution"]
        np.testing.assert_allclose(values, exact_shap(report, source, report.frame), atol=2e-6)
    np.testing.assert_allclose(result.predictions["residual"], 0, atol=2e-6)
    ensemble.save(str(tmp_path / "mixed"))
    restored = load_ensemble(str(tmp_path / "mixed"))
    loaded = restored.explain(data, prediction_type=scale)
    assert loaded.feature_names == ["x", "z"]
    np.testing.assert_allclose(loaded._predict(loaded.frame, np.arange(16)), expected(data), rtol=2e-6, atol=2e-6)


def test_explicit_raw_single_model_and_unused_inputs():
    data = replace(population(), target=pl.Series(np.arange(16) + 1.))
    pipeline = ModelRecipe(model=LightGBMModel(), params={
        "n_estimators": 3, "num_threads": 1, "min_data_in_leaf": 1}).fit(
            data, feature_names=["x"], feature_stage="model")
    report = pipeline.explain(data, feature_space="raw")
    assert report.feature_names == ["x"]
    np.testing.assert_allclose(report._predict(report.frame, np.arange(16)), pipeline.predict(data), rtol=1e-6)
    with pytest.raises(ValueError, match="feature_space"):
        pipeline.explain(data, feature_space="invalid")
    pca = fit(data, preprocessing=[PreprocessingStep("ages", PCAReducer(1), ["x", "z"])])
    assert pca.explain(data).feature_names == ["ages__pca_1"]
    raw = pca.explain(data, background=data, feature_space="raw")
    assert raw.feature_names == ["x", "z"]
    np.testing.assert_allclose(raw._predict(raw.frame, np.arange(16)), pca.predict(data), rtol=1e-6)
    pytest.importorskip("shap")
    with pytest.raises(ValueError, match="general explainer"):
        raw.shap(engine="tree")


def test_raw_pca_ensemble_categories_and_selected_one_hot():
    pytest.importorskip("shap")
    data = population().with_features(population().features.with_columns(
        pl.Series("region", ["A", "B"] * 8)))
    data = replace(data, target=pl.Series(np.arange(16) + 1.), schema=None)
    pca = fit(data, encoder=OneHotEncoder(), preprocessing=[
        PreprocessingStep("ages", PCAReducer(1), ["x", "z"])])
    selected = ModelRecipe(model=LightGBMModel(), encoder=OneHotEncoder(), params={
        "n_estimators": 3, "num_threads": 1, "min_data_in_leaf": 1}).fit(
            data, feature_names=["x", "region__A"], feature_stage="encoded")
    ensemble = blend([pca, selected, fit(data)])
    report = ensemble.explain(data, background=data)
    assert report.feature_names == ["x", "z", "region"]
    for row in report.pdp("region", grids={"region": ["A", "B", "unseen", None]}).table.iter_rows(named=True):
        changed = data.with_features(data.features.with_columns(pl.lit(row["value"], dtype=pl.String).alias("region")))
        np.testing.assert_allclose(row["prediction"], ensemble.predict(changed).mean(), rtol=2e-6, atol=2e-6)
    result = report.shap(max_samples=2, n_permutations=2)
    assert set(result.summary()["feature"]) == {"x", "z", "region"}
    np.testing.assert_allclose(result.predictions["residual"], 0, atol=2e-6)


@pytest.mark.parametrize("scale", ["response", "rate"])
def test_native_blend_different_feature_subsets(scale):
    pytest.importorskip("shap")
    data = replace(population(), target=pl.Series(np.arange(16) + 1.),
                   exposure=pl.Series(np.linspace(.4, 2, 16)))
    members = [fit(data.select_features([name]), forest=True) for name in ["x", "z"]]
    ensemble = blend(members)
    ensemble.ensemble.weights = [.3, .7]
    report = ensemble.explain(data, background=data, prediction_type=scale)
    assert report.inspect_shap()["tree_eligible"]
    native = report.shap(engine="tree", max_samples=3)
    general = report.shap(engine="permutation", max_samples=3, n_permutations=1)
    np.testing.assert_allclose(native.contributions["contribution"],
                               general.contributions["contribution"], atol=3e-6)
    np.testing.assert_allclose(native.predictions["base_value"],
                               general.predictions["base_value"], atol=3e-6)
    assert report.shap(max_samples=3).settings["engine"] == "tree"
    assert not ensemble.explain(data, background=data, prediction_type="link").inspect_shap()["tree_eligible"]


def test_native_blend_compatible_components_and_mixed_raw_rejection():
    pytest.importorskip("shap")
    data = replace(population(), target=pl.Series(np.arange(16) + 1.))
    pca = fit(data, forest=True, preprocessing=[PreprocessingStep("pc", PCAReducer(1), ["x", "z"])])
    processed = blend([pca, pca]).explain(data, background=data, feature_space="processed")
    tree = processed.shap(engine="tree", max_samples=3)
    general = processed.shap(engine="permutation", max_samples=3, n_permutations=1)
    np.testing.assert_allclose(tree.contributions["contribution"], general.contributions["contribution"], atol=2e-6)
    mixed = blend([pca, fit(data, forest=True)]).explain(data, background=data)
    assert "PCA" in mixed.inspect_shap()["fallback_reason"]
    assert mixed.inspect_shap(engine="tree")["selected_engine"] is None
    with pytest.raises(ValueError, match="component contributions"):
        mixed.shap(engine="tree")


def test_member_native_diagnostics_keep_component_coordinates():
    pytest.importorskip("shap")
    data = replace(population(), target=pl.Series(np.arange(16) + 1.))
    pca = fit(data, preprocessing=[PreprocessingStep("pc", PCAReducer(1), ["x", "z"])])
    report = blend([pca, fit(data)]).explain(data, background=data)
    inspection = report.inspect_shap(max_samples=2)
    assert inspection["selected_engine"] == "permutation"
    assert "response" in inspection["fallback_reason"]
    members = report.member_shap(engine="tree", max_samples=2)
    assert set(members[0].contributions["feature"]) == {"pc__pca_1"}
    assert set(members[1].contributions["feature"]) == {"x", "z"}
    for index, result in members.items():
        assert result.settings["explanation_target"] == "member"
        assert result.settings["member_index"] == index
        assert result.settings["prediction_type"] == "link"
        np.testing.assert_allclose(result.predictions["residual"], 0, atol=2e-6)


@pytest.mark.parametrize("scale", ["response", "rate", "link"])
@pytest.mark.parametrize("limit", [1, 10000])
def test_optimized_permutation_matches_original_with_mixed_pca_and_categories(scale, limit):
    pytest.importorskip("shap")
    from ins_gbm import PLSReducer
    data = population().with_features(population().features.with_columns(
        pl.Series("region", ["A", "B"] * 8)))
    data = replace(data, target=pl.Series(np.arange(16) + 1.), schema=None,
                   exposure=pl.Series(np.linspace(.4, 2, 16)),
                   offset=pl.Series(np.linspace(-.2, .2, 16)))
    pca = fit(data, encoder=OneHotEncoder(), preprocessing=[
        PreprocessingStep("pc", PCAReducer(1), ["x", "z"]),
        PreprocessingStep("pls", PLSReducer(1), ["pc__pca_1", "region__A"])])
    direct = fit(data.select_features(["x", "region"]), encoder=OneHotEncoder())
    events = []
    report = blend([pca, direct]).explain(data, background=data, prediction_type=scale,
                                         batch_size=7, progress_callback=events.append)
    options = dict(engine="permutation", max_samples=2, n_permutations=3, n_repeats=2,
                   max_background=8)
    original = report.shap(optimize=False, **options)
    optimized = report.shap(optimize=True, cache_max_rows=limit, **options)
    np.testing.assert_allclose(optimized.contributions["contribution"],
                               original.contributions["contribution"], atol=3e-6)
    np.testing.assert_allclose(optimized.predictions["base_value"],
                               original.predictions["base_value"], atol=3e-6)
    stats = optimized.settings["cache_statistics"]
    assert stats["member_rows_evaluated"] < stats["member_rows_requested"]
    assert stats["transform_rows_evaluated"] > 0
    progress = [e for e in events if e.message == "shap_progress"]
    assert progress[-1].current == progress[-1].total == 4
    assert progress[-1].payload["estimated_remaining_seconds"] == 0
    assert any(e.message == "shap_engine" and e.payload["fallback_reason"] is None for e in events)


def test_unknown_transform_retains_original_inference():
    pytest.importorskip("shap")
    class CustomTransform:
        def __init__(self, original):
            self.original = original

        def transform(self, frame):
            return self.original.transform(frame)

        def component_mapping(self):
            return self.original.component_mapping()

        def output_feature_names(self):
            return self.original.output_feature_names()

    data = replace(population(), target=pl.Series(np.arange(16) + 1.))
    pca = fit(data, preprocessing=[PreprocessingStep("pc", PCAReducer(1), ["x", "z"])])
    pca.preprocessors[0].fitted_preprocessor = CustomTransform(pca.preprocessors[0].fitted_preprocessor)
    report = blend([pca, fit(data)]).explain(data, background=data)
    original = report.shap(engine="permutation", optimize=False, max_samples=2, n_permutations=2)
    optimized = report.shap(engine="permutation", max_samples=2, n_permutations=2)
    np.testing.assert_allclose(optimized.contributions["contribution"], original.contributions["contribution"], atol=2e-6)
    assert optimized.settings["cache_statistics"]["uncached_member_rows"] > 0


@pytest.mark.parametrize("options", [{"optimize": 1}, {"cache_max_rows": 0}, {"cache_max_rows": True}])
def test_shap_optimization_options_validated(options):
    data = population()
    report = analytic(data, lambda f: np.ones(f.height)).explain(data, background=data)
    with pytest.raises(ValueError):
        report.shap(**options)
    with pytest.raises(ValueError):
        report.inspect_shap(**options)


@pytest.mark.parametrize("prefer_cached", [False, True])
def test_auto_optimization_pilot_selects_path_without_changing_masks(monkeypatch, prefer_cached):
    pytest.importorskip("shap")
    data = population()
    member = analytic(data, lambda f: 1 + f["x"].to_numpy() * f["z"].to_numpy())
    report = blend([member, member]).explain(data, background=data)
    original = report.shap(engine="permutation", optimize=False, max_samples=3, n_permutations=2)
    evaluate = report._permutation_row
    choices = []

    def timed(*args, optimized):
        choices.append(optimized)
        result, _ = evaluate(*args, optimized=optimized)
        return result, 1. if optimized == prefer_cached else 2.

    monkeypatch.setattr(report, "_permutation_row", timed)
    selected = report.shap(engine="permutation", max_samples=3, n_permutations=2)
    assert choices == [True, False, prefer_cached, prefer_cached]
    assert selected.settings["optimized_selected"] == prefer_cached
    assert selected.settings["optimization_pilot"]["contributions_agree"]
    np.testing.assert_allclose(selected.contributions["contribution"], original.contributions["contribution"], atol=1e-7)
    single = report.shap(engine="permutation", max_samples=1, n_permutations=2)
    assert single.settings["optimization_pilot"] is None
    assert not single.settings["optimized_selected"]


def test_optimized_member_dependency_cache_skips_unused_features():
    from ins_gbm.explanation.cached import CachedRawPredictor
    data = population()
    members = [analytic(data.select_features([name]), lambda f, n=name: 1 + f[n].to_numpy())
               for name in ["x", "z"]]
    report = blend(members).explain(data, background=data)
    stats = dict(member_rows_requested=0, member_rows_evaluated=0,
                 transform_rows_evaluated=0, cache_hits=0, uncached_member_rows=0)
    scorer = CachedRawPredictor(report, 0, report.frame, 10000, stats)
    expected = report._predict(report.frame, np.zeros(16, dtype=int))
    np.testing.assert_allclose(scorer(report.frame), expected)
    assert stats["member_rows_evaluated"] == 8  # 4 distinct values per member, not 32 rows
    np.testing.assert_allclose(scorer(report.frame), expected)
    assert stats["member_rows_evaluated"] == 8
    assert stats["member_rows_requested"] == 64
