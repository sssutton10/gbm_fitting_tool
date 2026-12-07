# Post-fit explanations

## Start here

Run a complete example from the repository root; no input files are needed:

```bash
uv sync --all-extras --dev
.venv/bin/python examples/explain_models.py --shap --native
```

This writes single-model, final-ensemble, PCA, and reloaded-model examples under
`output/explanation_example/`. Open the PNG/SVG figures and inspect the adjacent
CSV tables and `settings.json`. Omit `--native` to use only Random Forest members;
omit `--shap` to run without SHAP. For a smaller install, use
`pip install -e '.[explain]'` from the repository root and omit `--native`.
The [notebook](../examples/example_usage.ipynb) integrates these methods into the
full modeling workflow.

| Question | Method | What to show |
| --- | --- | --- |
| Which features typically move predictions most? | SHAP `summary()` | Importance bars or beeswarm |
| Why did this prediction differ from its reference? | SHAP waterfall | One row's reference, contributions, and prediction |
| What average response shape did the model learn? | One-variable PDP | Curve or categorical points, plus sample support |
| How do two variables jointly affect predictions? | Two-variable PDP | Response heatmap and joint support |
| Does the response shape vary across profiles? | ICE / centered ICE | Individual profiles, optionally aligned at a reference value |
| What local effects appear in observed numeric regions? | ALE | Centered effect curve or second-order interaction heatmap |

Use training or development populations for exploratory model revisions. Open
the final holdout after choices are locked; changing the model after inspecting
holdout explanations uses that holdout for selection. SHAP explanations depend
on the chosen reference population. PDP/ICE can extrapolate when features are
dependent, and ALE still needs enough observations in its bins.

## First calls on your own model

`FittedPipeline.explain()` and `EnsembleResult.explain()` return the same lazy
`ExplanationReport`. They use the fitted model without refitting, selecting,
tuning, or scoring outcomes. Supply original `ModelData`, including scoring
exposure and offset where applicable. Targets are retained for the existing
data container contract but do not enter explanation calculations.

```python
report = fitted.explain(
    scoring_data,
    background=training_reference,  # reference for interventional or permutation SHAP
    prediction_type="response",
    seed=42,
    batch_size=1024,
)
# The same calls apply when fitted is an EnsembleResult.
print(report.feature_names)       # valid names for every method below
print(report.feature_metadata)    # raw/category/component descriptions
# Replace example names below with names from report.feature_names.
importance = report.shap(max_samples=20, max_background=20, n_permutations=2)
print(importance.summary())
importance.plot_waterfall(row=0)
importance.plot_beeswarm()
importance.plot_dependence("driver_age", auto_color=True)
importance.plot_dependence("driver_age", color_by="vehicle_age")
importance.export("output/explanations/shap")

age = report.pdp("driver_age")
joint = report.pdp(["driver_age", "territory"],
                   grids={"territory": ["north", "south"]})
individual = report.ice("driver_age", centered=True)
local = report.ale("driver_age", bins=20)
interaction = report.ale(["driver_age", "vehicle_age"], bins=5)
age.export("output/explanations/age")
```

`scoring_data`, `training_reference`, and `fitted` above are your original
`ModelData` population, reference `ModelData`, and fitted pipeline/ensemble.
Create the pipeline with `recipe.fit(training)` or restore it with `load_model`.
Choose a representative training/reference population with the same feature
definitions as scoring data. Do not pass `fitted.train_data`, one-hot matrices,
or manually computed PCA scores to `.explain()`.

`auto_color=True` uses SHAP's approximate interaction ranking on the plotted
sample. The colorbar names the selected companion feature when present.
Pass `color_by` to choose a feature explicitly.

The deliberately small SHAP budget is a first-run check. Increase explanation
rows, reference rows, and permutations after checking runtime and repeat stability.
All four methods return result objects; by default calculations happen when the
method is called. To calculate SHAP during `.explain()` and reuse it afterward:

```python
report = fitted.explain(
    scoring_data,
    background=training_reference,
    shap_kwargs={"max_samples": 100, "max_background": 20, "n_permutations": 2},
)
importance = report.shap()  # Already calculated, for all report features.
importance.plot_dependence("driver_age")
importance.plot_dependence("vehicle_age")
```

`shap_kwargs=None` preserves lazy construction; an empty mapping eagerly computes
SHAP with its normal defaults, including all explanation rows. Supplied options
become defaults for later `report.shap(...)` calls. Explicit arguments override
them. The report caches only the most recent SHAP result and reuses it when the
effective options match, including averaging weights. Changed options recalculate
SHAP. Treat report data, background, configuration, and cached results as immutable;
create a new report when they change. Results are retained in memory only.
PDP, ICE, and ALE do not use SHAP and are still calculated separately on every call.

Print `.table` for effects,
`.contributions`/`.predictions` for SHAP, and `.settings` to audit the calculation.

## Coordinates and encodings

Raw categorical variables are indivisible explanation features. Every member
receives the appropriate native category or fitted one-hot indicators, including
when only some indicator levels survived selection. Changes and SHAP masking
never create independent, invalid one-hot combinations. Previously unseen values
follow the fitted encoder/backend's existing behavior.

`feature_space="auto"` (the default) explains original raw features for an
ensemble and processed components for a single fitted pipeline. Set
`feature_space="raw"` or `feature_space="processed"` explicitly to use either
interpretation. The choice applies to SHAP, PDP, ICE, and ALE and is recorded
as `settings["feature_space"]` on results.

In raw space, every perturbation passes through each member's existing fitted
encoding, selection, scaling, and reducers before the ensemble combines its
predictions. Nothing is refitted. A feature used directly in one member and
through PCA in another has one attribution covering both paths. Members may
have different fitted PCA bases, including identically named components.
Only raw sources of final model features are attributed. Categorical variables
remain whole, including when only selected one-hot levels enter a model.

Raw SHAP through fitted reducers uses the general permutation explainer;
`engine="tree"` is ineligible for this interpretation. Eligible numeric
Random Forest blends without reducers can also use Tree SHAP in raw space. Raw
attributions are calculated from the complete prediction function, not allocated
from component SHAP values using loadings. Predictions and output scales stay
the same; baselines and attributions can differ from processed-space explanations.
Background masking can still produce unusual combinations of correlated raw
features. Contributions describe model behavior, not causal effects, and do not
separate direct effects from effects mediated by PCA.

In processed space, fitted reducer outputs are separate continuous features.
For a targeted PCA step called `ages`, explain `ages__pca_1`, `ages__pca_2`, etc.
Importance belongs to these scores and is never spread over their original
inputs. `report.feature_metadata` and result settings include component lineage
and, for PCA, loadings, scaler state, and explained variance. Interventions vary
component scores without implying a unique change in the source variables.

Processed-space ensembles still require compatible fitted component coordinates:
input ordering, upstream transforms, scaler, loadings, and outputs must agree.
Members can select different components of one shared basis. Raw/component
source overlap and independently fitted incompatible bases raise an error.
PLS/UMAP follow the same rule. Custom reducers need lineage metadata via
`component_mapping()`; custom encoders currently raise an explicit error.

```python
# Handles different PCA bases and raw/PCA overlap across ensemble members.
report = ensemble.explain(scoring_data, background=training_reference)
print(report.feature_names)  # original variable names
values = report.shap(max_samples=20, max_background=20, n_permutations=2)

# Optional: explain a single pipeline in original variables too.
raw_report = pca_fit.explain(scoring_data, background=training_reference,
                             feature_space="raw")
```

### Example: explain PCA scores

```python
from ins_gbm import ModelRecipe, PCAReducer, PreprocessingStep, RandomForestModel, OneHotEncoder

pca_fit = ModelRecipe(
    model=RandomForestModel(),
    encoder=OneHotEncoder(),
    preprocessing=[PreprocessingStep(
        name="ages", preprocessor=PCAReducer(n_components=2),
        feature_names=["driver_age", "vehicle_age"],
    )],
).fit(training_reference)
pca_report = pca_fit.explain(scoring_data, background=training_reference)
print(pca_report.feature_names)  # includes ages__pca_1 and ages__pca_2
print(pca_report.feature_metadata["ages__pca_1"])
pca_report.pdp("ages__pca_1").plot()
pca_report.ale("ages__pca_1", bins=5).plot()
pca_values = pca_report.shap(max_samples=20, max_background=20, n_permutations=2)
print(pca_values.summary())
```

The two original age columns have been replaced by component coordinates in
this example. A request for their raw names raises an unknown-feature error.
For explicit `feature_space="processed"` ensemble explanations, matching PCA
step configurations is insufficient: the fitted states must agree. See [ensemble explanations](ensembles.md#explaining-final-ensemble-predictions)
for compatibility and scale rules.

## Output scales

`prediction_type="response"` explains the public prediction: Poisson rates when
exposure is omitted (the default), expected counts with explicit exposure, or
Gamma severity. `"rate"` divides Poisson response by scoring exposure and is
invalid for Gamma. `"link"` explains log final response, including exposure and
offset; it is not log rate. Log explanations require positive predictions.

Ensemble diagnostics evaluate the completed combination before converting
scales. This preserves arithmetic blends, distribution-aware log-link stacking,
custom stackers, clipping, and exposure/offset normalization/restoration. There
is no averaging of member log-SHAP values to explain response blends. PDP on the
link scale averages log predictions; it does not log the average response.

Exposure and offsets stay fixed to each explained row during perturbations and
masking. They are context, not attributed features. SHAP reference values can
therefore vary between rows. Reconstruction checks verify, on the selected scale:

```text
base_value + sum(feature contributions) = prediction
```

On the response scale, a contribution of `+0.02` means an additive increase of
0.02 in the displayed response units relative to the reference. On the link
scale it is a log-response difference. Its exponential is a multiplicative
factor, not an additive rate or currency amount. Centered ICE shows differences
from the chosen grid reference; ALE is centered to zero rather than showing
absolute predicted frequency or severity.

## SHAP configuration

Install the optional dependency with `pip install 'ins_gbm[explain]'`. Other
diagnostics do not import SHAP. Defaults are:

- Up to 100 uniformly sampled reference rows; the background must be explicit.
- All supplied explanation rows, or a seeded `max_samples` cap.
- Twenty complete forward/reverse permutation cycles per row; use
  `n_permutations` to set the budget and `n_repeats` for independent seeded runs.
- `engine="auto"`: use native interventional Tree SHAP for eligible single
  models or fixed-weight Random Forest blends, otherwise permutation SHAP.
- `optimize="auto"`: for raw permutation SHAP with more than one row/run,
  time cached and ordinary prediction on the first explained row using identical
  seeds and masks. Select the faster compatible path for the remaining rows.
  A single row uses ordinary inference without a pilot. Timing can change the
  selected path across runs, while sampling and seeds remain fixed.

Interventional Tree SHAP supports numeric model columns with the same players and
background semantics: supported GBMs on the log-response scale, and Random
Forest on response/rate scales when clipping cannot intervene. Grouped one-hot
or native categorical inputs use permutation SHAP for empirical references.
Fixed-weight Random Forest blends support response/rate Tree SHAP when members have compatible numeric
players, references, and scales. Feature subsets may differ: absent features
receive zero contribution, then signed contributions and baselines are weighted
and summed. Shared processed component bases are allowed; raw explanations
through reducers require permutation SHAP. Explicit `engine="tree"` also supports
the tree-path log diagnostic below. `engine="auto"` continues to use
the empirical reference, and `"permutation"` always requests the general engine.
Results record the selected engine, reference method, and any fallback reason.

### Tree-path log contributions for categorical features

For a single fitted Poisson or Gamma model, request `engine="tree"` on the
link scale in the default processed feature space. This supports LightGBM and
CatBoost with native categories and XGBoost with one-hot indicators.

```python
report = fitted.explain(scoring_data, prediction_type="link")
values = report.shap(engine="tree", max_samples=500)
values.plot_waterfall(row=0)
```

The engine uses fitted tree statistics and reports context-free log scores.
The baseline and prediction exclude scoring exposure and offset. On the same
rows, the baseline, prediction, and signed contributions match the default
`weighted_member_shap()` diagnostic for a blend containing the same model at
weight one, within numerical tolerance. XGBoost's one-hot indicator
contributions are summed under the original feature name. Any supplied
`background=` is ignored.
`report.inspect_shap(engine="tree")` and result settings identify the
tree-path-dependent method and context-free log target. To explain the scoring
link against an empirical background, use `engine="permutation"`.

### Tree-path response contributions for a single model

For a fitted Poisson or Gamma LightGBM, CatBoost, or XGBoost model, explicitly
select `engine="tree_path_dependent"` to use the fitted model's training tree
statistics as the reference. This works with LightGBM and CatBoost native
categories and uses the single model's default processed feature space.

```python
report = fitted.explain(scoring_data, prediction_type="response")
values = report.shap(engine="tree_path_dependent", max_samples=500)
values.plot_waterfall(row=0)
```

For each row, let `b` be its link baseline and `g` its link prediction, both
including the row's scoring exposure and offset. As in
`weighted_member_shap(prediction_type="response")`, the engine sets the response
baseline to `exp(b)` and multiplies each signed link contribution by
`(exp(g) - exp(b)) / (g - b)`, using `exp(b)` when the two link scores coincide.
This allocates the response difference using the link-scale SHAP shares.
The report sums one-hot indicator contributions for display and retains fitted
components as their own features.

The engine uses `max_samples`, summary `weights`, and the report's
`batch_size`. Any supplied `background` is ignored. Use
`report.inspect_shap(engine="tree_path_dependent")` to check eligibility.

### Empirical-background explanations

Fixed weights alone do not make a Poisson/Gamma boosted blend eligible. Native
Tree SHAP explains raw/link scores, whereas the blend averages exponentiated
response predictions. Summing weighted raw-score contributions does not explain
that response blend, or its logarithm. Stacking also retains permutation SHAP.
An ineligible request never silently changes output scale, reference method,
or feature grouping.

Inspect the decision before starting a large calculation:

```python
print(report.inspect_shap(max_samples=500, max_background=50, n_permutations=5))
values = report.shap(engine="permutation", optimize="auto",
                     max_samples=500, max_background=50, n_permutations=5)
# Force bounded caches, or use optimize=False for the ordinary inference path.
cached = report.shap(engine="permutation", optimize=True, cache_max_rows=10000,
                     max_samples=500, max_background=50, n_permutations=5)
```

Inspection does not import SHAP or run explanations. Eligibility is structural;
backend support, clipping, missing values, and reconstruction are additionally
checked at execution. Its nominal prediction-work count precedes mask skipping
and caching and is not a wall-clock estimate.

Caching preserves raw-feature masking and the final prediction scale. Built-in
one-hot blocks are prepared from the row/background bank. Member predictions
are reused when their raw dependencies have not changed. PCA/PLS transforms
are cached separately on each step's inputs, so a raw feature can feed PCA in
one member and enter another directly. Chained targeted transforms, different
fitted bases, and selected one-hot levels remain supported. No component SHAP
values are spread across raw inputs. Unknown/custom and UMAP transforms use
ordinary pipeline inference, preserving their batch behavior.

Caches are discarded after each explained row/run. `cache_max_rows` bounds
retained entries per member/transform cache; memory also depends on feature
width, batch size, and the number of stages. Caching can cost more than ordinary
inference for small models. Use the automatic pilot or benchmark both forced
paths on your workload. Results record `optimized_selected`, `optimization_pilot`,
`cache_statistics`, and elapsed calculation time. Pilot cache statistics include
work performed while comparing the two paths.

For fast member-level diagnostics, keep each model's native coordinates:

```python
members = report.member_shap(engine="tree", prediction_type="link", max_samples=500)
for index, member_values in members.items():
    print(index, member_values.summary())
    member_values.export(f"output/member_{index}_shap")
```

This returns a dictionary of independent link-scale `ShapResult` objects.
PCA/PLS outputs stay component coordinates. `engine="tree"` uses interventional
Tree SHAP for eligible numeric inputs and the context-free tree-path diagnostic
for supported native categorical or XGBoost one-hot inputs. With
`engine="auto"`, a member can fall back to permutation. For separate rescaled response contributions from
boosted members with native categories, call
`report.member_shap(engine="tree_path_dependent", prediction_type="response")`.
Each result records its member index, framework, coordinates, and scale.

Compatible Tree SHAP removes permutation sampling noise while preserving the
same attribution target. Background sampling uncertainty remains. Switching to
member diagnostics changes the target; summing encoded-column attributions
would change original-category grouping and is not silently substituted.

Progress callbacks receive `shap_engine` with the selected engine and fallback
reason, `shap_optimization` with pilot timings, and `shap_progress` after each
permutation row. The latter includes `elapsed_seconds` and
`estimated_remaining_seconds`; this is a running estimate, not a guarantee.
Cancellation remains checked at row and prediction-batch boundaries.

Run a reproducible three-backend benchmark with PCA/direct-input overlap:

```bash
.venv/bin/python examples/benchmark_shap.py --features 95 --samples 10 --trees 500
```

It checks contribution parity and writes timings, actual member rows evaluated,
cache statistics, and independent-process peak RSS (including imports/fit) under
`output/shap_benchmark/`. Change rows, background size, cycles, and tree counts
to reflect your workload. Large explained populations remain expensive even
when preprocessing and member inference are accelerated.

`ShapResult` retains contributions and per-row prediction/reference/residual
tables. `summary()` returns mean absolute contributions, signed means, and
between-repeat variability. `summary(groups={"vehicle": ["make", "vehicle_age"]})`
sums signed contributions within each row before taking absolute values; this
is a display grouping, not a recomputed group Shapley game.
`segment_summary(labels)` accepts labels aligned to `result.samples` (after
any sampling). Variability across runs is an empirical diagnostic, not a
confidence interval. Dependence coloring suggests patterns; it is not an exact
SHAP interaction decomposition.

For repeat checks and segment summaries:

```python
values = report.shap(max_samples=20, max_background=30, n_permutations=5, n_repeats=3)
print(values.summary())  # repeat_std measures variation in mean absolute importance
source_rows = values.settings["row_indices"]
# Labels must match values.samples, not the unsampled full population.
labels = scoring_data.features["territory"][source_rows]
print(values.segment_summary(labels))
print(values.settings["engine"], values.settings["fallback_reason"])
print(values.predictions.select("row", "source_row", "base_value", "prediction", "residual"))
```

`plot_waterfall(row=0)` uses the local row number in the result, while
`predictions["source_row"]` and `settings["row_indices"]` identify original
population positions. Waterfalls default to the 20 largest contributions and
combine the remaining signed contributions into one row; `top_n=None` shows all.

The general engine costs roughly explanation rows × permutation cycles ×
`(2 * number_of_features + 1)` × reference rows in underlying prediction work,
before masking/caching shortcuts. Ensembles also evaluate their members. Start
small on wide datasets. `batch_size` limits prediction-call size; it does not
cap the number of rows calculated or retained in result tables.

### Display limits for explanation plots

The `ShapResult` plotting methods and report exports use SHAP's renderers.
PDP, ICE, and ALE use the library's effect plots.
Importance and beeswarm feature rankings use the report's averaging weights.
The beeswarm uses SHAP's feature color scale for numeric values and neutral
dots for categories.

Explanation figures show the full range by default. Pass `cap_outliers=True`
to clip isolated extremes outside three interquartile ranges from the outer
quartiles. Capped axes say **Outliers clipped** and capped heatmap color bars
show extensions.

| Plot | Explicit limits | Scope of `cap_outliers=True` |
| --- | --- | --- |
| SHAP importance and beeswarm | `xlim` | Contribution axis |
| SHAP waterfall | `xlim` | The full baseline-to-prediction path is shown by default |
| SHAP dependence | `xlim` for numeric features, `ylim` for contributions | Numeric axes |
| One-feature PDP, ICE, or ALE | `xlim` for numeric features, `ylim` for predictions or effects | Numeric axes |
| Two-feature PDP or ALE | Automatic feature axes | Effect color scale |

Supply `(lower, upper)` to override an axis. Either bound can be `None` for
automatic scaling on that end. On a supported axis, `(None, None)` restores its
full range even with `cap_outliers=True` or a stored ALE limit.

```python
importance.plot_dependence("driver_age", ylim=(-0.05, 0.05))
importance.plot_dependence("driver_age", xlim=(None, None), cap_outliers=True)
importance.plot_beeswarm(xlim=(-0.05, 0.05))
importance.plot_importance(xlim=(None, 0.05))
importance.plot_waterfall(row=0, xlim=(0.0, 0.5))
report.ice("driver_age").plot(ylim=(None, 0.5))
report.pdp(["driver_age", "vehicle_age"]).plot(cap_outliers=True)
```

Directory and Excel exports also accept `cap_outliers=True`. Beeswarm packing
uses bounded display values when the contribution axis is capped.

### Plotting numeric missing-value sentinels

Pass `missing_value` as one finite number for all applicable numeric features
or a mapping keyed by the names in `report.feature_names`. Use a mapping when
only certain columns use a sentinel or when the codes differ by column.
Dependence and one-feature effect plots place matching values just below the
lowest nonmissing coordinate and label the tick **Missing**. Two-feature effect
plots label matching grid entries **Missing**. Beeswarms use a neutral color
and waterfalls use a missing-value label. SHAP summaries, samples, and stored
contributions retain their original values.

```python
# Substitute a numeric feature from your report.
missing = {"prior_claim_count": -999_999_999}
importance.plot_dependence("prior_claim_count", missing_value=missing)
importance.export("output/shap", include_dependence=True, missing_value=missing)
curve = report.pdp("prior_claim_count", missing_value=missing)
curve.plot()
curve.export("output/claim_count_pdp", ylim=(0, None))
```

When calculating PDP or ICE, `missing_value` gives an observed sentinel its own
automatic grid point with an exact sentinel support count. The remaining
numeric quantiles use nonmissing values. Include the sentinel in an explicit
grid to evaluate it. An existing effect result can use
`plot(missing_value=...)` or `export(..., missing_value=...)` to relabel matching
grid points. These calls use the stored grid and predictions. Pass the option
to `report.ale()` to exclude matching rows before ALE builds its numeric bins.

## Weighted member raw-score diagnostic

For a fixed-weight Poisson/Gamma blend of LightGBM, XGBoost and/or CatBoost,
`weighted_member_shap()` provides an explicit fast alternative interpretation:

```python
report = ensemble.explain(scoring_data)  # original ModelData; no background needed
diagnostic = report.weighted_member_shap(max_samples=1000, group_one_hot=True, n_threads=8)
print(diagnostic.summary())
print(diagnostic.settings["limitations"])
diagnostic.plot_waterfall(row=0)
diagnostic.plot_dependence("driver_age")  # if present as a direct input
diagnostic.export("output/explanations/weighted_member_raw")
```

If `g_m(x)` is a member's context-free log prediction, this diagnostic reconstructs
`D(x) = sum(w_m * g_m(x))` using the fitted blend weights, with scoring exposure
and offset removed. Its baseline is the weighted sum of native member baselines;
its feature contributions are the weighted sum of **signed** native values.
Coordinates absent from a member receive zero. Importance is computed after
aggregation, so opposing member contributions can cancel. Weights are used as
stored (in inference precision), never renormalized. If they sum to one,
`exp(D(x))` is a weighted geometric mean of context-free member responses.

### Response-scale contributions

```python
response = report.weighted_member_shap(prediction_type="response", n_threads=8)
response.plot_waterfall(row=0)
```

For each member and row, let `b` be its link baseline and `g` its link
prediction, both with the row's scoring exposure and offset applied. The
response baseline is `exp(b)`. The diagnostic multiplies every signed feature
contribution in that row by `(exp(g) - exp(b)) / (g - b)`, using `exp(b)` when
the link difference is zero. It then applies the fitted ensemble weights and
sums the member results. For each explained row, the baseline plus contributions
reconstructs `ensemble.predict(scoring_data)` within numerical tolerance, in
frequency rate, expected count, or severity units. Exposure and offset are fixed
row context.

This proportional allocation uses each member's log-score Tree SHAP shares.
For response-scale SHAP with a common empirical background, use
`report.shap(engine="permutation", ...)` on a response-scale report.

### References and feature grouping

The reference method is deliberately **tree-path-dependent**, using each fitted
model's training tree statistics, to support native categorical splits without
permutation SHAP. These references differ by member; the result is not SHAP of
the ensemble under one common empirical background and one raw-feature game.
Any `background` passed to `.explain()` is unused. Set `prediction_type` on
`weighted_member_shap()` to select its scale. The parent's scale, feature space,
and `shap_kwargs` do not change this method's target or budget.
Use `.member_shap(...)` for separate member diagnostics.

By default, surviving one-hot column contributions are summed into their
original variable for display, including indicators that are zero in a row.
Native categorical contributions and grouped indicators then share that raw
variable label. This preserves additive totals but generally differs from
masking an original categorical variable as one indivisible SHAP player:
independent indicator games can include invalid encoded combinations and
allocate interaction credit differently. Set `group_one_hot=False` to retain
indicators as member-qualified coordinates instead.

PCA, PLS, UMAP, and other supported fitted reducer outputs stay in coordinates
such as `member[0]::ages__pca_1`. They are never aligned by component name alone
or redistributed using loadings. Different fitted bases remain separate. If
age feeds PCA in one model and enters another directly, the diagnostic contains
both a member-qualified component and direct age contribution. A zero direct-age
contribution from the PCA member does not mean age is unused by that member.

Options are `max_samples=1000` (None selects all records), `weights=None`
(summary averaging weights aligned to the full original population, or
`"uniform"`), and `group_one_hot=True`. `weights` does not override fitted model
weights. Selection uses the report seed, and native calls use its `batch_size`
and progress/cancellation callbacks. There are no permutations or repeats.
Native SHAP remains potentially expensive for large/deep models and many rows.

Use `n_threads=8` for an 8-core machine, or another positive integer for your
native CPU thread budget. The default None preserves existing backend defaults;
zero, negative values (including -1), booleans, and nonintegers raise. Members
still execute sequentially: eight threads are shared over each native call,
not eight parallel ensemble workers. More threads do not guarantee a speedup
for small batches/models; compare 1, 2, 4, and 8 on the same selected rows.

An explicit count is passed to LightGBM contribution/raw predictions, CatBoost
SHAP/raw predictions and Pool construction, and XGBoost matrix construction.
XGBoost predictions use one temporary booster copy per member with the requested
`nthread`, reused across batches, because its prediction API lacks a per-call
thread argument. Native calls use the same exact tree-path SHAP algorithm as
the unconfigured path. No model is retrained and original fitted model thread
configuration/parameters are not changed. This setting does not control
PCA/PLS BLAS, Polars, UMAP, plotting, or other process-wide thread pools.

Current fitted wrappers honor the count during the additional wrapper-score
verification pass. Legacy saved prediction callbacks without thread support
remain usable and retain their fitted verification thread policy; their bulk
native SHAP/input/raw-prediction calls still honor `n_threads`. Each member's
`verification_thread_control` records `explicit`, `backend_defaults`, or
`legacy_backend_defaults`. The requested count is stored as `settings["n_threads"]`
and in member settings and batch progress events. Using a newly fitted wrapper
also makes verification obey the count; simply resaving an old callback does
not upgrade its implementation.

The method requires the `explain` extra and installed member backends. It rejects
single models, stackers/custom combinations, Random Forest response-score
members, invalid blend weights, and unsupported native output shapes/scales.
It verifies native reconstruction, the wrapper's context-free intercept
convention, and reconstruction on the selected scale. Response mode also
scores the wrapper with row context when exposure or offset is provided.
Native failures raise; there is
no automatic permutation fallback. Compact newly saved artifacts retain fitted
LightGBM category maps. Legacy numeric artifacts work; a legacy native-category
LightGBM artifact without its input adapter requires refitting/resaving rather
than relearning category codes from scoring rows.

The result is a normal `ShapResult` supporting summaries, segment summaries,
dependence/importance/beeswarm/waterfall plots, and CSV/JSON/PNG/SVG export.
With the default `prediction_type="link"`, `predictions["prediction"]` holds
`D(x)`, `explanation_target` is `"weighted_member_raw"`, and the waterfall
marker reads “Diagnostic score.” With `prediction_type="response"`, the column
holds the arithmetic blend response, `explanation_target` is
`"weighted_member_response"`, and the marker reads “Prediction.” Plots and
exports identify the units, and settings record fixed blend weights, member
coordinate mappings, tree-path references, raw baselines, intercept adjustments,
and limitations.

The standalone demo includes both scales when run with `--shap --native`.
The usage notebook contains an optional three-backend example with mixed PCA
and direct inputs. To benchmark the log-score mode alongside final-prediction
permutation SHAP, run `examples/benchmark_shap.py --include-weighted` with the
repository Python interpreter; contribution parity is checked only between the
two final-prediction permutation paths, never across different targets.

## PDP, ICE, and ALE settings

PDP accepts one or two variables, including categories and processed components.
ICE accepts one variable, with optional `centered=True` and `reference=...`.
Numeric grids default to 20 distinct quantiles between the 5th and 95th
percentiles. Customize `grid_size`, `percentiles`, or `grids={name: values}`
(`grid=values` for ICE). Categorical grids use observed levels including missing;
above 30 levels an explicit grid is required. ICE displays at most 100 seeded
profiles by default, controlled by `display_rows`, while keeping all calculated
profiles in its table. `max_samples` explicitly limits the calculation population.

PDP/ICE support tables report observations assigned to the nearest numeric grid
point or exact category, including joint support for two-variable PDP. Unsupported
cells are flagged; this empirical support does not certify every perturbed
combination is realistic. Correlated variables can make PDP/ICE extrapolate.

ALE supports numeric features: 20 quantile bins for one-variable effects or ten
per axis for two-variable interaction effects. Use `bins` or `edges={name: edges}`.
Second-order ALE removes lower-order effects. Effects are centered under the
weighted bin-center empirical distribution. Empty or zero-weight cells raise
with guidance to reduce bins or supply appropriate edges. Missing values and
numeric sentinels are excluded from ALE and reported; constant variables have
zero effects. Nominal categorical ALE is unsupported; use categorical PDP/ICE.

Population averaging uses `ModelData.weight` by default, otherwise equal weights.
Override with an aligned `weights` array or `weights="uniform"`. Exposure is
never implicitly multiplied into averaging weights. SHAP background probabilities
remain uniform and are separate from summary weights. No capped sampling is
applied to PDP/ALE unless explicitly requested.

Use the same grid and population to compare PDP with ICE:

```python
grid = [25, 35, 45, 55, 65]
curve = report.pdp("driver_age", grids={"driver_age": grid}, weights="uniform")
profiles = report.ice("driver_age", grid=grid, weights="uniform")
centered = report.ice("driver_age", grid=grid, centered=True, reference=45)
print(curve.table)
print(curve.support)
```

At each grid value, the PDP equals the weighted mean of the uncentered ICE
predictions for the same rows. `display_rows` changes only ICE plotting;
`max_samples` changes which rows are calculated. Automatic grids omit numeric
missing values and the library sentinel by default. PDP/ICE predictions use all
selected rows as the reference population. See
[numeric missing-value sentinels](#plotting-numeric-missing-value-sentinels) for
including a sentinel as a separate grid point.

## Parameter reference

| Call | Main arguments and defaults |
| --- | --- |
| `fitted.explain(data, ...)` | `background=None`, `prediction_type="response"`, `seed=42`, `batch_size=1024`, `progress_callback=None`, `should_stop=None`, `shap_kwargs=None` |
| `report.shap(...)` | `engine="auto"`, `max_background=100`, `max_samples=None`, `n_permutations=20`, `n_repeats=1`, `weights=None`, `optimize="auto"`, `cache_max_rows=10000` |
| `report.shap(engine="tree_path_dependent", ...)` | Single boosted model on the response scale in processed space. Uses fitted tree paths, `max_samples`, and `weights`. |
| `report.inspect_shap(...)` | Same options/defaults as `shap`; inspect structural eligibility and nominal work |
| `report.member_shap(...)` | `prediction_type="link"`, `feature_space="processed"`, plus `shap` options |
| `report.weighted_member_shap(...)` | `prediction_type="link"` or `"response"`, `max_samples=1000`, `weights=None`, `group_one_hot=True`, `n_threads=None`; fixed boosted blends only; model-specific tree-path references |
| `report.export(destination, ...)` | `include_pdp=False`, `include_dependence=False`, `auto_color=False`, `shap_kwargs=None`, `pdp_kwargs=None`, `shap_result=None`, `cap_outliers=False`, `missing_value=None`. The destination is a directory or `.xlsx` path. |
| `report.pdp(features, ...)` | One or two feature names. `grids=None`, `grid_size=20`, `percentiles=(.05, .95)`, `weights=None`, `max_samples=None`, `missing_value=None` |
| `report.ice(feature, ...)` | One feature name. `grid=None`, `grid_size=20`, `percentiles=(.05, .95)`, `centered=False`, `reference=None`, `display_rows=100`, `weights=None`, `max_samples=None`, `missing_value=None` |
| `report.ale(features, ...)` | One or two numeric feature names. `bins=None` (20 or 10 per axis), `edges=None`, `weights=None`, `max_samples=None`, `xlim=None`, `missing_value=None` |

Use mappings for `grids` and `edges`, such as `{"driver_age": [18, 30, 50, 80]}`.
Explicit ALE edges must cover all selected nonmissing values. ICE centering
defaults to the middle nonmissing numeric grid point or the first category
when `reference` is omitted.
All supplied weight arrays align to the original explanation population, before
`max_samples` sampling. A zero-weight SHAP segment has undefined summary values
(nulls). A sampled population needs positive total averaging weight.

For a one-variable ALE with a long right tail, zoom the variable axis:

```python
loss_ratio = report.ale("prior_loss_ratio", xlim=(0, 2))
loss_ratio.plot()
loss_ratio.export("output/loss_ratio_ale")  # Figures retain these limits.
loss_ratio.plot(xlim=(None, 1))  # Override this figure only; no recalculation.
loss_ratio.plot(xlim=(None, None))  # Show the full axis again.
```

Either bound can be `None` to leave that end automatic. Limits must increase
and be finite when specified. They affect only the main effect plot; the
support panel and exported tables retain all calculated bins and rows. This
option does not change ALE averaging or centering, and is not supported for
two-feature heatmaps or categorical plots. Zooming cannot recover detail lost
to coarse bins: for a variable concentrated at zero, supply explicit `edges`
with finer boundaries near zero and a final boundary covering the maximum.
Each bin must still contain observations with positive total weight.

## Outputs and progress

All results contain reusable Polars tables, settings, scale/units, sampling
indices, feature lineage, and `.export(directory)`. Exports include CSV tables,
JSON metadata, and PNG/SVG figures. SHAP exports importance/beeswarm figures;
individual waterfalls and dependence figures can be saved with `output_path`.
Effects export their plot and support tables. Figure methods return Matplotlib
figures; callers should close figures they no longer need.

### Export a report with per-feature plots

`report.export()` writes the aggregate SHAP importance and beeswarm, their
tables, and any requested one-feature plots. `include_pdp=True` calculates a
PDP for each report feature. `include_dependence=True` plots the dependence of
each feature's SHAP contribution on its observed values. Set `auto_color=True`
to use SHAP's approximate interaction ranking for the coloring feature. Dependence plots
use one color by default. An ensemble report exports one set for the ensemble's
combined predictions.

```python
report.export(
    "output/explanations",
    include_pdp=True,
    include_dependence=True,
    auto_color=True,
    shap_kwargs={"max_samples": 250, "max_background": 50, "n_permutations": 5},
    pdp_kwargs={"max_samples": 2000, "grid_size": 12},
)
```

In a folder export, `pdp/` contains the PDP figures, curves, support tables,
and settings by feature. `dependence/` contains the SHAP dependence figures.
Use `pdp_kwargs={"grids": {...}}` to set explicit levels for categorical features
with more than 30 observed levels.
The same options work when the destination is a path ending in `.xlsx`. Install
the `excel` extra (`pip install -e '.[explain,excel]'`, included in `all`) to use
this format:

```python
report.export(
    "output/explanations.xlsx",
    shap_result=importance,
    include_pdp=True,
    include_dependence=True,
    missing_value={"prior_claim_count": -999_999_999},
)
```

The workbook embeds all requested plots on `Charts` and includes SHAP importance,
feature samples, PDP values and support, and settings on separate worksheets.
The folder export also includes row-level SHAP contributions and predictions.
In either format, `missing_value` applies to the SHAP plots and optional PDPs.
Set `pdp_kwargs["missing_value"]` to override the sentinel for PDP calculations
and plots. The figures use the full range unless you pass `cap_outliers=True`.

`shap_result` reuses an existing result from the report, including a weighted
member diagnostic. If
omitted, `report.export()` calls `shap()` with `shap_kwargs` and needs a background
population. To export just an existing SHAP result and its charts, call
`importance.export("output/shap.xlsx", include_dependence=True)`.

When an individual plot or PDP calculation fails, export prints the affected
item and the error to stderr, then continues with the remaining items. A
plotting error leaves already written tables in place. In folder exports, a
failed image format still allows the other format to be saved. Cancellation,
missing dependencies, required table failures, and workbook write failures
still raise an exception.

| Result | Table contents | Export files |
| --- | --- | --- |
| `EffectResult.table` | `value`, optional `value_2`, and `prediction` for PDP/ICE or `effect` for ALE; ICE also has local `row`, `source_row`, and `weight` | `effects.csv` |
| `EffectResult.support` | Grid/bin coordinates, `count`, `weight`, `unsupported` | `support.csv` |
| `ShapResult.contributions` | `repeat`, local `row`, `feature`, signed `contribution` | `contributions.csv` |
| `ShapResult.predictions` | `repeat`, `row`, `source_row`, `base_value`, `prediction`, `residual` | `predictions.csv` |
| `ShapResult.samples` | Diagnostic feature values aligned to local row numbers | `samples.csv` |
| `ShapResult.summary()` | `feature`, `mean_abs_contribution`, `mean_contribution`, `repeat_std` | `importance.csv` |

Folder exports also write `settings.json`. Effects write `effect.png` and
`effect.svg`. SHAP writes `importance.png/.svg` and `beeswarm.png/.svg`, and
adds per-feature dependence plots when requested. To save a selected waterfall
or dependence plot, pass `output_path=...` to the corresponding plot method.
Settings retain units, scale, input row indices, averaging weights, feature
metadata, sampling and engine configuration; SHAP also records background row
indices and version. Exports contain feature values and row positions but do
not bundle a reusable model or the full reference dataset. Save model artifacts
and retain your reference-data definition separately to reproduce results.

Pass `progress_callback` and `should_stop` to `.explain()` to use the existing
`ProgressEvent` and `PipelineCancelled` conventions. Predictions are batched.

```python
report = fitted.explain(
    scoring_data, background=training_reference,
    progress_callback=lambda event: print(event.stage, event.message, event.current, event.total),
    should_stop=lambda: False,  # replace with your cancellation flag
)
```

## Reloading a saved model or ensemble

```python
from ins_gbm import load_model, load_ensemble

restored = load_model("output/frequency_model")
restored_report = restored.explain(scoring_data, background=training_reference)
restored_report.pdp("driver_age").export("output/restored/age")

# For an ensemble saved with ensemble.save(...):
restored_ensemble = load_ensemble("output/frequency_ensemble")
ensemble_report = restored_ensemble.explain(scoring_data, background=training_reference)
```

No `training_data=` attachment is needed for explanations; supply original
scoring/reference data explicitly. The explanation results are separate exports,
not automatically part of `.save()` or `EvaluationReport.export()`.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| SHAP import error | Install the `explain` extra in the same environment/kernel used to run the model. |
| Excel export import error | Install the `excel` extra with `pip install -e '.[excel]'` from the repository root. |
| SHAP asks for a background | Pass representative original `ModelData` as `background=` to `.explain()`. |
| Unknown feature | Inspect `report.feature_names`; reducers replace raw names with processed outputs. |
| Incompatible PCA basis | Explain members individually, or use genuinely compatible fitted transformations; renaming components is insufficient. |
| Explicit `engine="tree"` fails | Use `engine="auto"` or `"permutation"`; read `settings["fallback_reason"]` on auto results. |
| SHAP takes too long | Reduce `max_samples`, `max_background`, or `n_permutations`; increase budgets after a first-run check. |
| ALE has an empty/zero-weight cell | Reduce `bins` or use suitable `edges`; two-dimensional joint support is more demanding. |
| ALE requested for a category | Use PDP or ICE for nominal categorical features. |
| More than 30 categorical levels | Provide an explicit categorical grid in `grids` (PDP) or `grid` (ICE). |
| Gamma rejects `rate` | Use `response` for severity or `link` for log severity. |
| Contributions seem to use the wrong units | Inspect `settings["prediction_type"]`/`["units"]`; link contributions are log differences. |
| Centered profiles differ from raw predictions | ICE subtracts its chosen grid reference; ALE removes its weighted mean. |

These diagnostics explain fitted model behavior. They do not establish causal
effects or predictive accuracy; use the existing evaluation tools for validation.
