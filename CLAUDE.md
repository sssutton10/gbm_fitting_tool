# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment

Use the project virtual environment for Python and tests:

```bash
./.venv/bin/python -m pytest
```

> **Warning:** A separate `gbm_fitting` package (the "GBM Fitting Codex") is already installed in this environment. This library is named `ins_gbm` to avoid collision. Never rename it back to `gbm_fitting`.

## Commands

```bash
# Install (all model extras + dev)
uv sync --all-extras --dev

# Run all tests
./.venv/bin/python -m pytest

# Run a single test
./.venv/bin/python -m pytest tests/models/test_lightgbm.py::test_lgb_poisson_fit_predict -v

# Run a test module
./.venv/bin/python -m pytest tests/test_pipeline.py -v

# Run explanation tests and the user walkthrough
./.venv/bin/python -m pytest tests/explanation -q
./.venv/bin/python examples/explain_models.py --shap --native
```

## Architecture

Layered library. Public API is Polars-native; NumPy conversion happens only at fitting and prediction boundaries. Float64 `ModelData` columns are downcast to Float32, and dense model-fitting buffers use `numpy.float32`; evaluation calculations may use Float64 accumulation.

```
src/ins_gbm/
  data/           — ModelData, FeatureSchema, loader
  preprocessing/  — OneHotEncoder, PreprocessingStep, PCAReducer, PLSReducer, UMAPReducer
  selection/      — BorutaSelector, ImportancePruner
  models/         — base Protocol + LightGBM, XGBoost, CatBoost, RandomForest wrappers
  tuning/         — HyperparameterTuner (Optuna + MedianPruner)
  evaluation/     — metrics, plots, EvaluationReport
  explanation/    — shared coordinates, SHAP/PDP/ICE/ALE, plots and exports
  pipeline.py     — ModelRecipe, ModelPipeline, FittedPipeline
  ensemble/       — BlendingEnsemble, StackingEnsemble, EnsemblePipeline
  persistence/    — ReproducibilityMetadata, save_pipeline, load_pipeline
```

## Key Type Contracts

- **`ModelData`** — central data container (`features`, `target`, `exposure`, `weight`, `feature_names`, `schema`, `objective`). Call `.validate()` after construction. `.with_features(df)` returns a copy with new features + updated feature names; `.select_features(names)` returns a schema-filtered view while preserving all row-level fields.
- **`FittedModel`** — wraps a trained model. Fields `predict_fn` and `importance_fn` are callables (NOT `_predict_fn` — leading underscore breaks dataclass `__init__`). `.predict(data, prediction_type)` where `prediction_type ∈ {"response", "rate", "link"}`.
- **`ModelRecipe`** — unfitted config (`model`, `encoder`, `selection`, `preprocessing`, `tuning`, `params`, `selection_scope`). Prefer `recipe.fit(data)` and `recipe.cross_validate(data, cv=CVConfig(...))`; the older `ModelPipeline` interface remains supported.
- **`FittedPipeline`** — result of `ModelPipeline.run()`. `train_data` reconstructs every supplied training row after encoding, selection, and preprocessing; `raw_train_data` retains selected raw inputs in memory for fold refits but is omitted from persistence. Call `.evaluate(holdout_data)` for explicit holdout metrics and plots.

## Reusable Fits and Targeted Preprocessing

- Load the complete candidate feature pool once, then call `recipe.fit(data, feature_names=[...])` for each iteration. Fitted pipelines remember the subset for prediction and evaluation.
- A `PreprocessingStep` fits only its `feature_names`, replaces those inputs with outputs prefixed by its unique `name`, and passes other columns through. Steps run sequentially, so later steps may target outputs of earlier ones.
- Targeted names refer to the feature frame at that point in the chain (normally after encoding and selection). Keep step names unique; missing, duplicate, and colliding feature names are rejected.

## Post-fit Explanations

- User guide: [docs/explanations.md](docs/explanations.md); runnable examples:
  [examples/explain_models.py](examples/explain_models.py) and
  [examples/example_usage.ipynb](examples/example_usage.ipynb).
- `FittedPipeline.explain(original_data, background=reference, prediction_type="response")`
  and `EnsembleResult.explain(...)` return a lazy `ExplanationReport` with
  `.shap()`, `.pdp()`, `.ice()`, and `.ale()`. Inspect `.feature_names` and
  `.feature_metadata`; SHAP needs an explicit original-data background.
- Keep categories as whole raw-variable players across one-hot/native members.
  Attribute PCA/PLS/UMAP outputs to processed coordinates. Never redistribute
  component importance to original variables or align components by name alone.
  Component-level ensembles require compatible fitted transformations; raw/PCA
  mixtures and different fitted bases raise only in processed space. Raw-space
  ensembles support both by replaying each member's fitted chain.
- Evaluate the actual final ensemble combination before converting scales.
  `link` means log final response, including applicable exposure/offset.
  Keep row exposure and offset fixed during interventions/masking. Native tree
  SHAP is allowed only when its feature game, reference, and scale agree;
  eligible fixed-weight numeric Random Forest blends may combine native values.
  Boosted response blends and raw explanations through reducers use permutation
  SHAP. Its auto optimization pilots row-local encoder/PCA/PLS/member caches
  against ordinary inference; custom/UMAP chains retain ordinary inference.
  `inspect_shap()` previews eligibility; `member_shap()` keeps member scales and
  component coordinates separate from final ensemble attributions. This engine is separate
  from the existing deviance-based permutation-importance diagnostic.
- `weighted_member_shap()` uses model-specific tree-path references for fixed
  boosted blends. It sums one-hot columns for display and retains member-qualified
  components. The default mode weights signed native values and baselines on
  the context-free log scale. Response mode rescales each member's signed values
  per row before weighting and keeps scoring exposure/offset fixed. Its totals
  reconstruct the public response prediction within numerical tolerance.
  Require supported LightGBM/XGBoost/CatBoost members; no permutation fallback.
  Use fitted native category maps, never infer them from explanation rows.
  Record limitations in exports and label plots with the selected diagnostic.
  `n_threads` optionally sets positive native thread counts for sequential
  members. Use per-call LightGBM/CatBoost knobs and a reusable XGBoost booster
  copy; never mutate shared fitted settings. Current verification callbacks
  accept this count; legacy callbacks retain their recorded thread policy.
- Return `ShapResult`/`EffectResult` with Polars tables and independent exports.
  `ExplanationReport.export()` bundles aggregate SHAP plots with opt-in
  per-feature PDPs and SHAP dependence plots. Auto-color applies to dependence
  plots. Plot ranges are full by default. `cap_outliers=True` opts into
  clipping. Pass `missing_value` as a numeric sentinel or feature mapping to
  individual charts and exports. PDP/ICE can evaluate an observed sentinel
  separately, and ALE excludes matching rows before binning.
  Ensemble PDPs use the combined predictor. A `.xlsx` destination
  embeds the selected charts and tables through the optional `excel` extra.
  Model `.save()` and `EvaluationReport.export()` do not include explanations.
  SHAP imports lazily from the optional `explain` extra; PDP/ICE/ALE use core deps.
- Relevant checks live in `tests/explanation/`, including reconstruction,
  response/rate/link scaling, encoding, fitted PCA compatibility, and saved loads.

## Missing Value Convention

The library expects missing values to arrive **pre-filled** before `OneHotEncoder.fit()` is called — upstream data preparation is responsible for this, not the library.

| Column type | Expected sentinel | How the library handles it |
|---|---|---|
| Numeric / ordinal | `-999999999.0` | Passed through by `OneHotEncoder`; converted back to `NaN` before LightGBM/CatBoost training so those frameworks use their native missing-value branch logic; declared as `missing=` in XGBoost `DMatrix` for the same effect |
| Categorical | `"-999999999"` | Treated as an explicit level during `OneHotEncoder.fit()`; gets its own indicator column like any other category |

`_NUMERIC_FILL = -999_999_999.0` and `_MISSING_LEVEL = "-999999999"` are the authoritative constants in `src/ins_gbm/preprocessing/encoder.py`. Import them in model wrappers rather than hard-coding the value.

Random Forest (sklearn) has no native missing-value support, so it receives the filled sentinel as a real number — this is a known limitation documented in `RandomForestModel`.

## Objectives & Prediction

- `"poisson"`: frequency. Default to nonnegative rate targets and leave `exposure=None` across all fits and ensembles. `response` and `rate` then both return rates. Exposure is optional; supply positive exposure only with count targets, enabling `init_score=log(exposure)` in LightGBM and `base_margin=log(exposure)` in XGBoost. `prediction_type="rate"` is invalid for gamma.
- `"gamma"`: severity. Target must be strictly positive. CatBoost Gamma uses `Tweedie:variance_power=1.99` (CatBoost rejects exactly 2.0).

## Leakage Guardrails

- By default, fitting completes encoding and learned selection on the supplied training rows before tuning. Tuning refits preprocessors within each training fold. Set `selection_scope="fold"` to refit encoding and selection within each tuning fold. Keep the final holdout entirely separate.
- `PLSReducer` is supervised (requires target at fit time); never let it see validation target during CV.
- Blend weights and stacking meta-learner are fit only on training/OOF data; test set is evaluation-only.
- The standard order is optional raw-feature subset → encode and select on all supplied training rows → tune on folds with the selected features → fit preprocessors and model on all supplied rows → explicit holdout evaluation.

## Persistence

Uses `cloudpickle` (not standard `joblib`) to serialize `FittedPipeline` because `predict_fn` and `importance_fn` are locally-defined closures that `pickle` cannot handle.

```python
from ins_gbm.persistence.io import save_pipeline, load_pipeline
save_pipeline(result, "output/my_model")
loaded = load_pipeline("output/my_model")
loaded_for_oof = load_pipeline(
    "output/my_model",
    training_data=original_training_data,
)
```

Compact loads support prediction, evaluation, and importance. Reattach the
original rows in their original order for `train_data` or OOF ensembles; only
the saved `input_feature_names` are required. Default saves prune unused inputs,
encoder state, preprocessing branches, and selection diagnostics. Required
component inputs are retained; opaque custom transforms keep their full input
contract. Compact refits freeze retained feature selection. Use
`result.save(path, include_training_data=True)` to preserve original training
rows, the complete feature contract, and the original selection recipe. Full
loads restore attached training rows automatically. Ensembles use the same flag.

## Test Fixtures

`tests/conftest.py` provides:
- `poisson_raw` / `poisson_parquet` — 400 rows, features `x1` (float), `x2` (str A/B/C), `x3` (float), `exposure`, `claim_count`
- `gamma_raw` / `gamma_parquet` — 300 rows, features `x1` (float), `x2` (str A/B), `severity`, `weight`

Boruta and ImportancePruner tests use only `["x1", "x3"]` (numeric). In the full pipeline, OHE encoding precedes variable selection.
