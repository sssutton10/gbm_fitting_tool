# Ensembles: fitting, explaining, rates, counts, and persistence

`EnsemblePipeline` supports fixed/optimized blending, distribution-aware
stacking, seed averaging, and bagging. All methods return `EnsembleResult`
with `predict(data)`, `evaluate(holdout_data)`, `permutation_importance(holdout_data)`, `explain(data, ...)`, and
`save(directory)`. See the [explanation guide](explanations.md) for complete
SHAP/PDP/ICE/ALE settings and the [runnable example](../examples/explain_models.py)
for a synthetic portfolio.

## Permutation importance of the fitted ensemble

```python
importance = result.permutation_importance(
    holdout_data, n_repeats=5, max_samples=None, seed=42,
)
print(importance.summary)
print(importance.baseline_score)
importance.repeat_importances.write_csv("ensemble_permutation_repeats.csv")
```

Supply separate held-out data. This measures the increase in Poisson or Gamma
deviance for the final ensemble prediction, retaining the fitted members,
encoders, preprocessing, blend weights, and stacker without refitting. It works
with blending, stacking, seed averaging, bagging, and loaded ensembles without
attached training data.

Each raw feature is shuffled **once per repeat, before any member's encoding**.
All members receive that same shuffled input through their own fitted transform
chains. Ensembles can mix one-hot and native categorical models; dummy columns
for a category move together. The report covers only raw variables feeding
the final model columns, taking the union across members. Variables discarded
by selection are excluded. A category is included if any of its one-hot columns
is retained; selected preprocessing components include their contributing raw
variables. A retained model input can still have zero importance. Targets, exposure,
observation weights, offsets, and other row metadata stay aligned.

`HoldoutPermutationImportanceResult` contains `summary`, `repeat_importances`,
`baseline_score`, and `settings`. The summary reports `mean_importance` and
`std_importance` across shuffles (population standard deviation, not a confidence
interval). Positive values mean worse predictions after shuffling; negative
values are retained. `max_samples` optionally caps evaluation rows, using the
same reproducible sample for the baseline and every shuffle. Set
`show_progress_bar=False` to suppress progress output.

Custom fitted encoders and preprocessors need `component_mapping()` metadata
mapping output columns to their input columns so final model inputs can be
traced back to raw variables. Built-in encoders and reducers are supported.

This evaluates one fixed ensemble on a holdout. The individual pipeline's
`permutation_importance_cv()` instead refits its frozen specification per fold.

### CV permutation importance on training data

Use the **ensemble configuration**, rather than its fitted result, to rebuild
members on each training-data fold:

```python
from ins_gbm import CVConfig, EnsemblePipeline

configuration = EnsemblePipeline(
    [first_fit, second_fit], blend_weights=[0.6, 0.4],
)
importance = configuration.permutation_importance_cv(
    training,
    cv=CVConfig(folds="auto", n_splits=5, seed=42),
    n_repeats=5, max_samples=None, seed=42,
)
print(importance.summary)
print(importance.baseline_scores)
importance.repeat_importances.write_csv("ensemble_cv_permutation_repeats.csv")

# These configurations support the same method:
seed_configuration = EnsemblePipeline(
    [first_fit], method="seed_average", n_members=5, seed=42,
)
bag_configuration = EnsemblePipeline(
    [first_fit], method="bagging", n_members=5, sample_fraction=0.8, seed=42,
)
```

Supported strategies are fixed-weight blending, seed averaging, and bagging.
Stacking and optimized (`"oof"`/`"validation"`) blending raise an error before
fitting, avoiding nested model fitting for this diagnostic.

Every outer fold refits encoders, preprocessing, and estimators using only its
training rows. Bags sample only from those rows, fitting each member's transforms
on that member's sample. Fitted model parameters and selected encoded/model
feature subsets are frozen; selection and tuning never rerun, regardless of the
configuration's `refit` setting. Seed averaging and bagging override model seed
parameters using the ensemble's `seed`. A required frozen column missing from a
fold or bag raises an error identifying the fold and member.

All members receive the same held-out raw-feature shuffle before their own
encoding. Only raw variables feeding the final models' columns are tested,
using the same mapping and union across members as holdout importance.
Targets, exposure, weights, and offsets stay aligned. Data is supplied
explicitly; templates loaded without attached training rows work too. The final
fitted models and input data are unchanged. This audits the chosen specification;
prior selection, tuning, or weight choice on these rows is not independently
validated.

The result is the same `PermutationImportanceResult` used by individual-model
CV: `summary`, `fold_importances`, `repeat_importances`, `baseline_scores`, and
`settings`. The summary equally averages fold means; `std_importance` measures
variation across folds, while `mean_repeat_std` measures within-fold shuffle
variation. Settings include effective member parameters, weights, seeds, and
sampling settings per fold. No fitted fold models or training rows are retained.

`cv` controls outer folds independently of the ensemble configuration's inner
CV settings. `auto` uses supplied `ModelData.cv_fold` assignments, otherwise
random folds. `CVConfig.seed` controls random fold assignment, the configuration's
`seed` controls ensemble members/samples, and the method's `seed` controls
held-out sampling/shuffles. `max_samples` caps validation rows per fold, using
the same rows for baseline and shuffles; it does not shrink training samples.

With K folds and M members, the diagnostic fits K × M models. Increasing
`n_repeats` adds prediction passes, without further fitting. Fits run sequentially;
set `show_progress_bar=False` to suppress the fold progress bar.

## Rate targets by default

For **Poisson frequency**, supply nonnegative observed **rates** as
`ModelData.target` and leave `ModelData.exposure=None` (the default). Every base
pipeline and ensemble fits those rates directly. Fractional targets and zero
rates are supported. No exposure is inferred or applied. Optional
`ModelData.weight` supplies observation weights independently.

```python
predicted_rates = result.predict(scoring_features)  # Raw Polars DataFrame
```

The frame needs the raw input columns used by the fitted members. Each member
applies its fitted preprocessing. Supply `ModelData` when scoring with explicit
exposure or offsets.

Blending, stacking, seed averaging, bagging, tuning, and outer CV all follow this
same convention. `response` and `rate` predictions coincide without exposure.
Keep training and scoring targets, weights, and exposure definitions consistent.

Count modeling remains available explicitly: supply count targets and positive
exposure separately. Response predictions then represent expected counts for
that scoring row; divide by scoring exposure to obtain rates. For example, count
`0.3` at exposure `0.5` means rate `0.6`. Do not supply an exposure offset for a
target already divided by exposure. Ensemble `predict()` returns the response
scale and has no `prediction_type` argument.

For **Gamma severity**, targets and response predictions are positive severity
amounts. There is no count-to-rate conversion. Exposure is neither a severity
multiplier nor a meta-training weight. `ModelData.weight` can supply observation
weights such as claim counts, depending on the meaning of the severity target.

An explicit `ModelData.offset` is a separate **log-scale** model baseline, not
an observation weight. Backends must support offsets; Random Forest does not.
Poisson base models incorporate both `log(exposure)` and the explicit offset,
while Gamma incorporates only the explicit offset.

## Seed averaging and bagging

Start from **one** fitted template pipeline with its original training rows
attached:

```python
from ins_gbm import EnsemblePipeline

seed_average = EnsemblePipeline(
    [frequency_fit], method="seed_average", n_members=5, seed=42,
).run()

bagged = EnsemblePipeline(
    [frequency_fit], method="bagging", n_members=5, seed=42,
    sample_fraction=1.0, bootstrap=True,
).run()

# The same interface works for severity.
severity_bagged = EnsemblePipeline(
    [severity_fit], method="bagging", n_members=5,
    sample_fraction=0.8, bootstrap=False,
).run()
```

Seed averaging refits each member on all rows with a distinct model seed.
Bagging samples rows uniformly, with replacement by default. The sample size is
`floor(sample_fraction * n_rows)` and must be at least one; the fraction must be
in `(0, 1]`. `bootstrap=False` draws without replacement. Sampled exposure,
weights, offsets, comparisons, and fold IDs remain aligned with their rows;
bootstrap duplicates retain all their original row fields. Exposure does not
change a row's sampling probability.

Both methods reuse the template's fitted hyperparameters without rerunning its
tuner. Each member independently refits encoding, configured feature selection,
and preprocessing. Manually fixed encoded/model feature subsets remain fixed.
A selected indicator from the template's `OneHotEncoder` is all zeros in a
sample that lacks its level. Other missing required features still raise an
error with the member index and seed.

Members are fitted sequentially. The master seed determines model seeds and
sampling reproducibly; `result.configuration` records the member seeds and
sampling settings. Backend model seed settings are overridden for each member.
Other model settings remain unchanged. Different seeds need not produce
meaningfully different fits when the model has no active stochastic behavior.

Predictions are an equal-weight **arithmetic average on the response scale**.
For the default Poisson rate targets with no exposure, this averages rates
directly. For explicit count targets with exposure, it averages counts; dividing
by the common scoring exposure gives the average rate. Gamma averages severity.

Generated members are available through `result.base_pipelines`. Bagging
members have different training samples; do not pass them to stacking/OOF
blending, which require aligned training rows. They can be combined through
fixed or separate-validation blending. This version does not provide OOB
scores, group sampling, or per-member retuning.

## Distribution-aware stacking

```python
stacked = EnsemblePipeline(
    [first, second], method="stacking", meta_alpha=1.0,
    use_data_folds=True,
).run()

# Explicit compatibility option for the previous stacking approach:
ridge_stacked = EnsemblePipeline(
    [first, second], method="stacking", meta_learner="ridge",
).run()
```

**Default change:** `meta_learner=None` or `"auto"` selects `PoissonRegressor`
or `GammaRegressor` according to the base pipelines' common objective. These
have a log link and train on log normalized base predictions. `meta_alpha`
controls their regularization, defaulting to `1.0`; both fit an intercept and
allow up to 1,000 optimization iterations.

The meta-learner is trained on OOF predictions only. All pipelines must have
aligned original training rows, targets, exposure, weights, offsets, and fold
IDs. Predefined `ModelData.cv_fold` assignments are reused when available;
`use_data_folds=True` requires them, while `False` requests random folds.
Alternatively pass `cv=CVConfig(...)`. `refit="fixed"` reuses fitted model
parameters inside folds; `"retune"` repeats configured tuning in each training
fold. The supplied full-data fitted pipelines are used for final predictions.

### Poisson: direct rate fitting by default

With rate targets and no exposure or offset, meta-features are `log(mu_j)`,
the meta-target is the supplied rate `y`, and only optional observation weights
are passed. Predictions are rates directly. No exposure-derived weights or
count conversion are applied. Explicit offsets are normalized and restored as
described below.

### Optional counts with exposure

Let `y` be observed count, `mu_j` each base model's expected count, `e` exposure,
`o` explicit log offset, and `w` observation weight. Missing exposure/weight is
one; missing offset is zero. Define:

```text
b = e * exp(o)
meta features:      log(mu_j / b)
meta target:        y / b
meta sample weight: b * w
predicted count:    b_scoring * meta_model.predict(meta_features_scoring)
ordinary rate:      predicted count / e_scoring
```

Without an explicit offset, `b=e`: targets become observed rates and training
weights are exposure times observation weight. Zero claim counts remain valid.
Scoring multiplies the fitted rate by the **scoring row's** exposure, exactly
once. It does not use training exposure averages.

With an explicit offset, the internal mean is also adjusted for `exp(o)`.
It is not the ordinary claim rate: the ordinary rate retains the offset factor.
For example, if `e=0.5`, `exp(o)=2`, and the meta-model's normalized mean is
`0.3`, the returned expected count is `0.3` and the ordinary rate is `0.6`.
Changing exposure to `1.0` returns count `0.6` and rate `0.6`. The offset and
exposure already present in base response predictions are removed before
meta-fitting and restored once afterward, avoiding double application.

### Gamma: severity fitting

For Gamma, `b=exp(o)`. The features are `log(mu_j / b)`, target is `y / b`,
sample weight is `w`, and returned severity is `b_scoring` times the normalized
meta-prediction. With no offset, the target stays severity. Exposure has no
role in this calculation. Positive severity and positive finite base means
are required.

### Ridge and custom learners

`meta_learner="ridge"` retains response-scale OOF inputs and response targets,
with positive clipping of predictions. Custom estimators follow the same
response-scale contract, must implement `fit`/`predict`, and must accept
`sample_weight` when observation weights are supplied. Custom estimators are
copied before fitting. Observation weights are passed without multiplying them
by exposure. These response-scale learners do not enforce the exposure/offset
scaling guarantees of the built-in distribution learners.

## Blending loss and final evaluation

`metric="auto"` selects Poisson/Gamma deviance when optimizing validation or
OOF blend weights; explicit `"poisson_deviance"` / `"gamma_deviance"` must match
the model objective. The default remains `"mse"`.

Without exposure, Poisson deviance and MSE compare supplied rates and predicted
rates directly, using only optional observation weights.

With explicit count targets and exposure, Poisson deviance is evaluated on
`y/e` and `mu/e`, weighted by `e*w`, consistent
with the evaluation report. The explicit offset is already incorporated in
`mu` and is not a second metric weight. MSE measures **response-scale** errors for
Poisson, using observation weights without an additional exposure multiplier.
Gamma deviance uses severity and observation weights.

Always assess the completed ensemble on a separate holdout. OOF predictions
used to fit weights or a stacker are training evidence for that combination,
not an independent evaluation of the fitted ensemble.

## Parallel OOF blending

Direct OOF blending refits independent model/fold pairs in worker processes.
The default is **four workers with two threads each**, intended for a machine
with eight cores and 64 GB RAM:

```python
result = EnsemblePipeline(
    [frequency_fit, another_frequency_fit], blend_mode="oof", metric="auto",
    n_jobs=4, threads_per_worker=2, show_progress_bar=True,
).run()
```

`BlendingEnsemble(mode="oof", ...)` accepts the same settings. Worker and thread
counts must be positive integers. Workers are capped by available CPUs and the
number of fold fits; threads per worker are capped to the available CPU budget.
`n_jobs=1` runs in the parent process and preserves the models' configured thread
settings. Other configurations use processes even when CPU limits allow only
one worker. `result.configuration` records requested and effective counts;
`effective_threads_per_worker=None` denotes serial execution without an override.

Parallel workers override model thread settings on independent parameter copies
for LightGBM, XGBoost, CatBoost, and Random Forest. Native numerical-library and
Polars thread limits are set before worker imports. Retuning runs one tuning
trial at a time per worker, with thread parameters excluded from its search
space. Folds, features, seeds, loss definitions, and row alignment are preserved;
the final weight solver runs after all predictions have been assembled.

The parent displays a completed-fit progress bar. Enable INFO logging for
`ins_gbm.ensemble.blending` to see separate OOF-generation and weight-solver
times. Failures identify the model and fold and stop remaining workers. Custom
components must support cloudpickle serialization and respect their own resource
limits; use `n_jobs=1` if a component cannot be serialized.

Each active worker can hold raw data, transformed fold matrices, and model
buffers. The 64 GB baseline is not an enforced memory limit. Reduce `n_jobs` for
large datasets or expensive transforms; four workers do not guarantee fourfold
speedup. Fixed/validation blending, stacking, seed averaging, bagging, and
**nested ensemble cross-validation remain sequential** and do not use these
parallel settings.

To compare CPU layouts on Linux, run:

```bash
./.venv/bin/python examples/benchmark_oof_blending.py --rows 100000 --trees 300
```

The benchmark compares serial execution using eight model threads, four workers
with two threads each, and eight workers with one thread each. It reports total
OOF-fitting time, separate generation/solver times, and peak aggregate process
RSS. Base-model fitting is excluded from timing and included in the memory
sample. Shared pages are counted for each process, giving a conservative memory
estimate. Use a peak-memory target below 48 GB to leave approximately 16 GB for
the OS and other applications; the implementation does not enforce that target.

One local run with eight CPU cores, 250,000 rows, 16 numeric features, four
LightGBM models, four folds, and 400 trees per fit produced:

| Layout | Total blend fit | OOF generation | Weight solver | Peak aggregate RSS |
| --- | ---: | ---: | ---: | ---: |
| Serial, 8 model threads | 7.28 s | 7.10 s | 0.15 s | 0.46 GiB |
| 4 workers, 2 threads each | 6.36 s | 6.19 s | 0.14 s | 2.04 GiB |
| 8 workers, 1 thread each | 6.31 s | 6.13 s | 0.15 s | 3.42 GiB |

Learned weights matched exactly across these layouts. A smaller run (60,000
rows, 180 trees) was faster serially: 1.43 s versus 1.70 s with four workers.
These are single synthetic runs, not a guarantee for other data or hardware.

## Comparing candidates before opening the final holdout

Use training-data outer CV to select between single models and ensembles. The
runner accepts ordinary `ModelRecipe` objects and `EnsemblePipeline`
configurations; no ensemble `.run()` call is needed before CV.

```python
from dataclasses import replace
from ins_gbm import (
    CVConfig, EnsemblePipeline, cross_validate_candidates,
    compare_reports, compare_cv_double_lift, load_cv_result,
)

# first and second were fitted/tuned on train. Reuse selected parameters.
single_recipe = replace(
    first.recipe, tuning=None, params=first.fitted_model.params,
)
inner = CVConfig(n_splits=3, seed=42, folds="random")
candidates = {
    "single": single_recipe,
    "blend": EnsemblePipeline(
        [first, second], blend_mode="oof", metric="auto", cv=inner,
    ),
    "stack": EnsemblePipeline([first, second], method="stacking", cv=inner),
}
results = cross_validate_candidates(
    candidates, train,
    cv=CVConfig(n_splits=5, seed=42),  # shared outer evaluation folds
    base_refit="fixed",
)
print(compare_reports(results))
print(compare_cv_double_lift(results["single"], results["stack"]))
print(results["stack"].cv_config["execution"])

results["stack"].save("output/stack_cv")
restored_cv = load_cv_result("output/stack_cv")
# Supply train when both compared CV results were loaded from disk.
# compare_cv_double_lift(restored_cv, another_loaded_cv, data=train)

# After choosing an ensemble from the CV evidence:
selected = candidates["stack"].run()  # replace "stack" with your chosen candidate
final_report = selected.evaluate(holdout)  # first use of the reserved holdout
```

Regular recipes keep their own configured tuning and selection behavior. The
`single_recipe` example reuses selected parameters and its configured feature
selection. If the original fit instead used a **manually fixed raw, encoded, or
model feature subset**, use
`EnsemblePipeline([first], blend_weights=[1.0])` as the single-model candidate.
That rebuilds exactly the template's feature specification and shares matching
fits with other ensembles. This also avoids introducing extra raw features
from a broader common candidate pool. Global `feature_names` / `feature_stage`
overrides are unsupported for ensemble reports; each template defines its own
inputs and feature stages.

Individual ensemble CV and the existing report interface are also supported:

```python
from ins_gbm import CrossValidationReport

stack_cv = candidates["stack"].cross_validate(train, cv=outer_cv)
stack_cv = CrossValidationReport(
    recipe=candidates["stack"], data=train, cv=outer_cv,
    base_refit="fixed", show_progress_bar=False,
).run()
```

Here `outer_cv` is a `CVConfig` chosen for your evaluation. The returned
`CVResult` uses the existing `"gbm"` prediction column for compatibility with
comparisons, double lift, plots, and persistence. The column name also represents
ensemble predictions. Poisson OOF predictions are **rates** by default, with
exposure omitted; metrics compare rates directly. Explicit count targets with
exposure produce count OOF predictions, exposure-weighted rate deviance, and count MSE.
Gamma OOF predictions are severity. Exposure and offsets follow the same
normalization/restoration formulas documented above.

### What happens inside an outer fold

Every model, encoder, configured selector, and preprocessor is rebuilt using
outer training rows only. Outer held-out targets are used only for scoring.
Source fitted models/transforms never predict outer held-out rows. Explicit
`train` data supplies the rows, so compact loaded templates work even though
their original training data is not attached.

For a fixed encoded feature list, CV retains the selected `OneHotEncoder`
indicators even when their levels are absent from a training split. Those
columns are all zeros during that fit. Held-out rows use their actual category
values, and every fold contributes predictions. Ensemble CV resolves the
selected levels from the fitted templates. `ModelRecipe.cross_validate(...,
feature_stage="encoded")` resolves the explicitly named indicators against the
input data. A fold can learn an effect from an indicator only when it varies
in that fold's training rows. The original raw input is required, and unknown
encoded feature names still raise an error.

Fixed blends apply their fixed weights. OOF blends and stackers generate
**inner** OOF predictions within the outer training rows to learn the
combination. Bagging/seed averaging train members directly on those rows,
avoiding an unused preliminary model when reusing parameters. Validation blends
reserve an internal blend subset (`validation_fraction=0.2`) and train bases
only on the remaining subset; bases are not refitted after learning weights.
Ensemble CV rejects external `validation_data`, so the final holdout cannot
accidentally become the blend set.

Outer `cv` and inner folds are separate. Inner defaults come from each ensemble
configuration; passing `inner_cv=CVConfig(...)` to the runner or individual CV
call overrides them. Predefined inner folds reuse only the groups remaining
in an outer training fold. Validation blending holds out complete predefined
groups when the inner policy is `"auto"` with fold IDs or `"predefined"`.
Its split seed is the inner seed plus the outer fold's ordinal position.
Random inner policies split rows. If too few groups/rows remain, CV fails before
training; it never silently substitutes random folds. For example, two
predefined outer groups leave only one group for inner OOF learning. Choose
appropriate nested groups or explicitly select a random inner policy if rows
within groups may be split. The small-budget example above intentionally uses
random inner folds; retain grouped inner folds for genuinely grouped data.

`base_refit="fixed"` reuses ensemble templates' selected model parameters.
`base_refit="retune"` runs their configured tuning inside outer training data;
templates with no tuner simply refit. The ensemble's own `refit` setting
independently controls inner fits. Retuning bagging/seed-average templates
selects parameters once per outer fold, then trains all members without tuning.
The standard tuning pipeline also performs its final template fit in this
optional retuning path. No hyperparameter search is shared between candidates.

### Runtime and fit sharing

The multi-candidate runner shares matching fixed-parameter base fits and their
response predictions within each outer fold. For example, a single model,
a blend, and a stacker can reuse matching outer fits; blends and stackers with
the same bases and inner folds reuse inner fits/predictions. Their weights and
meta-models are always learned separately. Fits differ when model parameters,
seeds, transforms, selection, feature stages, or ordered training rows differ.
Bootstrap duplicates and row ordering are part of the identity. Custom
configurations that cannot be reliably fingerprinted bypass sharing.

The runner processes regular recipes first, allowing their resolved backend
parameters to match fitted templates. Exact matching is conservative: equivalent
parameter aliases are not universally normalized, so some equivalent
configurations can still train separately. No sharing occurs across invocations
or outer folds. Models and caches are released after each fold; raw training
rows and unused diagnostic state are removed from cached fitted pipelines.
Samples are generated one at a time to limit index-array memory.

`cv_config["execution"]` contains totals for the **whole runner invocation**,
repeated on each candidate's result:

- `pipeline_fits`: successful final pipeline fits, including cache misses.
- `tuned_pipeline_fits`: those pipeline fits that ran a configured tuner.
- `fit_cache_hits`: fitting requests served by an existing matching pipeline.
- `prediction_cache_hits`: prediction requests served from the response cache.

These are not counts of individual fits inside tuning or feature selection.
Those additional fits can dominate runtime. Keeping parameters fixed, using a
small inner-fold budget, and comparing related candidates together reduces
cost. As a regression-test example, one single model plus a two-base OOF blend
and stacker requires 18 base fits together versus 39 in separate calls with
three predefined outer groups and two remaining inner groups. This is a fit
count, not a wall-time guarantee.

### Interpreting the comparison

CV evaluates the specified candidates before final holdout evaluation. Reused
parameters and manually fixed feature subsets define a **conditional**
evaluation: when selected using all training data, that earlier search is not
independently evaluated by these folds. Configured selectors are refitted per
fold; optional retuning evaluates configured tuning within the outer folds.
Selecting among many candidates can still make the best CV score optimistic.
Keep the reserved holdout for the final selected model or ensemble.

CV artifacts retain metrics, outer OOF predictions, fold provenance, fit counts,
and serializable per-fold member/combination parameters. They do not retain
fold models, raw training features, or the fitting caches. Comparing different
feature sets is supported when evaluation rows, objective, weights, exposure,
and outer folds align.

## Explaining final ensemble predictions

Use the same `.explain()` interface as an individual fitted pipeline. Pass
original scoring `ModelData`; each member applies its own fitted representation.
For example, with original `train` and `scoring_data` containing `driver_age`,
`vehicle_age`, and categorical `territory`:

```python
from ins_gbm import EnsemblePipeline, LightGBMModel, ModelRecipe, OneHotEncoder, RandomForestModel

native = ModelRecipe(model=LightGBMModel()).fit(train)
one_hot = ModelRecipe(model=RandomForestModel(), encoder=OneHotEncoder()).fit(train)
combined = EnsemblePipeline([native, one_hot], blend_weights=[0.6, 0.4]).run()

report = combined.explain(scoring_data, background=train, prediction_type="response")
print(report.feature_names)  # original territory, not territory__north/etc.
report.pdp("territory").export("output/ensemble_explanations/territory")
report.pdp(["driver_age", "territory"], grid_size=10).plot()
report.ice("driver_age", centered=True, max_samples=100).plot()
report.ale("driver_age", bins=5).plot()
values = report.shap(max_samples=20, max_background=20, n_permutations=2)
values.export("output/ensemble_explanations/shap")
```

Install `lightgbm` and `explain` extras for this example, or run
`.venv/bin/python examples/explain_models.py --shap --native` after installing
all extras. The general SHAP engine evaluates the final ensemble function;
all PDP, ICE, and ALE calculations likewise use final combined predictions.
No member-level explanation extraction is needed.

To bundle the ensemble's aggregate SHAP charts, one-variable PDPs, and SHAP
dependence plots, reuse `values` from the example above:

```python
report.export(
    "output/ensemble_explanations.xlsx",
    shap_result=values,
    include_pdp=True,
    include_dependence=True,
    auto_color=True,
    pdp_kwargs={"grid_size": 10},
)
```

Use the `excel` extra for the workbook or pass a directory for CSV tables,
JSON settings, and PNG/SVG figures. SHAP renders the attribution charts and
uses its approximate interaction ranking for dependence plots when
`auto_color=True`. The PDP curves show average ensemble predictions.
Plots show the full range by default. Set `cap_outliers=True` to clip extremes
in the exported figures. If an original input uses a numeric missing-value
sentinel, pass a mapping such as `missing_value={"vehicle_age": -999_999_999}`
to the same export call. The dependence plot labels those rows **Missing** and
the PDP evaluates the observed sentinel as a separate grid point.
See the [report export guide](explanations.md#export-a-report-with-per-feature-plots).

| Scale | Final quantity explained |
| --- | --- |
| `response` | Poisson rates without exposure, expected counts with exposure, or Gamma severity |
| `rate` | Poisson final response divided by scoring exposure; invalid for Gamma |
| `link` | Log final response, including applicable exposure/offset |

Blend/seed-average/bagging predictions are combined on the existing response
scale. Stackers apply their actual fitted meta-model, including normalization,
offset restoration, and clipping. Conversion to `rate` or `link` follows that
combination. In particular, log member attributions are not averaged to explain
an arithmetic response blend. Exposure and offset remain fixed per explained
row, and SHAP reference values may differ between rows because of that context.

### PCA and original features

Ensemble `.explain()` defaults to raw-feature explanations. Every SHAP mask or
effect intervention passes through each member's fitted preprocessing before
combination. No transforms or models are refitted. A variable used through PCA
in one member and directly in another receives one attribution covering both
paths. Different fitted PCA bases, including bagged or seed-averaged bases, are
supported. SHAP uses the general permutation engine.

Permutation SHAP automatically pilots cached versus ordinary inference on its
first explained row, then uses the faster compatible path. Force either with
`report.shap(optimize=True, ...)` or `optimize=False`. Built-in encoding,
PCA/PLS transforms, and member predictions are cached within each explained row;
members reuse predictions when their raw dependencies have not changed. Other
transforms retain ordinary inference. This preserves the raw-variable game,
including PCA/direct-input overlap and different fitted bases.

Use `report.inspect_shap(...)` to preview engine eligibility and nominal work.
Tree SHAP can combine eligible numeric fixed-weight Random Forest members on
response/rate scales, aligning different feature subsets with zero contributions
for absent features. Boosted Poisson/Gamma response blends still need permutation
SHAP: native raw/link contributions do not explain averages of exponentiated
predictions. `report.member_shap(engine="tree", prediction_type="link", ...)`
provides separate member diagnostics where supported, retaining each member's
processed component coordinates. For LightGBM and CatBoost members with native
categories and XGBoost members with one-hot indicators, this uses the fitted
tree paths and excludes scoring exposure and offset from the log score.
To get separate rescaled response
contributions from boosted members with native categories, use
`report.member_shap(engine="tree_path_dependent", prediction_type="response")`.
Each member uses its own fitted tree statistics as the reference. See the
[single-model tree-path guide](explanations.md#tree-path-response-contributions-for-a-single-model).

For an aggregated fast diagnostic of a fixed boosted blend, explicitly select
`report.weighted_member_shap(max_samples=1000, n_threads=8)` on an 8-core machine.
It aligns and weights **signed**
member log-score contributions, fills absent coordinates with zero, sums one-hot
indicators for display, and keeps components as `member[0]::ages__pca_1`, etc.
Different feature subsets, native/one-hot categories, different fitted bases,
and PCA/direct-input overlap are supported. The default target is the weighted
sum of context-free member log scores. Set `prediction_type="response"` on
`weighted_member_shap()` to proportionally rescale each member's contributions
per row before weighting. Its baseline and contributions reconstruct the
arithmetic response blend with scoring exposure and offset included.
Both scales use each member's tree-path reference without an explicit background
or permutation fallback. The diagnostic supports fixed LightGBM/XGBoost/CatBoost
Poisson/Gamma blends. See [weighted member diagnostics](explanations.md#weighted-member-raw-score-diagnostic)
for options, interpretation, and export labels.

`n_threads` controls native threading within each sequential member (None keeps
backend defaults; otherwise use a positive integer), not OOF `n_jobs` or
`threads_per_worker`. Native SHAP and verification calls in current wrappers
honor it without changing fitted models; XGBoost uses a reusable temporary
booster copy. Older saved callbacks retain their own verification thread policy,
which is disclosed per member in settings. Preprocessing pools are independent.

Use `feature_space="processed"` to explain component scores instead. In that
mode, members must share compatible fitted input order, upstream transforms,
scaler, loadings, and output names/order. Different subsets of a shared basis
are allowed. Raw/component overlap and incompatible fitted bases raise an error;
matching component names or PCA configuration is insufficient. PLS/UMAP follow
the same conservative processed-space rule.

Raw contributions describe model behavior relative to the reference population,
including all preprocessing paths; they do not isolate causal or direct effects.
Correlated raw-feature masking can still produce unusual input combinations.
See [explanation coordinates](explanations.md#coordinates-and-encodings) for
explicit raw/processed selection and the unchanged single-model default.

## Saving and loading

```python
from ins_gbm import load_ensemble, save_ensemble

bagged.save("output/frequency_bagged")
# Equivalent: save_ensemble(bagged, "output/frequency_bagged")
loaded = load_ensemble("output/frequency_bagged")
predicted_rates = loaded.predict(scoring_data)
report = loaded.evaluate(holdout)
# Original feature data is supplied explicitly; training attachment is unnecessary.
explanations = loaded.explain(scoring_data, background=train)
```

All ensemble methods save `ensemble.pkl` and `metadata.json`, including the
objective, configuration, member metadata, model seeds, and resolved stacking
learner. Artifacts omit members' raw training rows and stacking OOF arrays;
a loaded stacker's `oof_predictions` is `None`. The original in-memory result
keeps its training rows and OOF predictions. Loaded results support prediction,
holdout evaluation, and explanations with explicit scoring/reference data.
Explanation result exports are separate from `.save()`; see
[output files](explanations.md#outputs-and-progress). Training-dependent workflows
require the original training data. Use trusted pickle artifacts in compatible
package environments.
