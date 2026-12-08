from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import polars as pl

from ins_gbm.data.folds import CVConfig
from ins_gbm.data.model_data import ModelData

if TYPE_CHECKING:
    from ins_gbm.evaluation.cv_report import CVResult
    from ins_gbm.evaluation.permutation import (
        HoldoutPermutationImportanceResult, PermutationImportanceResult,
    )
    from ins_gbm.pipeline import FittedPipeline


@dataclass
class EnsembleResult:
    """Result of running an :class:`EnsemblePipeline`.

    Args:
        ensemble (Any): Fitted blending or stacking ensemble.
        base_pipelines (list['FittedPipeline']): Fitted pipelines used by the ensemble.
    """

    ensemble: Any  # FittedBlendingEnsemble or FittedStackingEnsemble
    base_pipelines: list[FittedPipeline]
    configuration: dict = field(default_factory=dict)

    def save(self, output_dir: str, *, include_training_data: bool = False) -> None:
        """Persist prediction dependencies, optionally including full training state."""
        from ins_gbm.persistence.ensemble_io import save_ensemble

        save_ensemble(self, output_dir, include_training_data=include_training_data)

    def predict(self, data: ModelData | pl.DataFrame) -> pl.Series:
        """Return predicted rates for Poisson rate targets with exposure omitted.

        This default workflow fits and combines rates directly. Optional count
        targets with explicit exposure return expected counts; divide those by
        scoring exposure for rates. Gamma returns expected severity.

        Args:
            data (ModelData | pl.DataFrame): Raw scoring features. Use ModelData
                to supply scoring exposure or offset. A DataFrame needs only
                the features required by the fitted members.
        """
        return self.ensemble.predict(data)

    def explain(self, data: ModelData, **kwargs):
        """Create an explanation report for the final ensemble prediction.

        Parameters
        ----------
        data : ModelData
            Original population to explain, with scoring exposure/offset where
            applicable. Do not supply encoded or member-transformed matrices.
            Targets are not used to calculate explanations.
        background : ModelData, optional
            Original reference population for shap() and for interventional or
            permutation member_shap(). May equal data. Tree-path member
            diagnostics, PDP, ICE, and ALE do not use it.
        prediction_type : {'response', 'rate', 'link'}, default='response'
            Scale of the combined prediction. Response includes row exposure
            where applicable; Poisson rate divides it out. Link is log final
            response, not log rate. Gamma supports response and link only.
            Exposure/offset stay fixed per explained row.
        seed : int, default=42
            Seed for reproducible row/background sampling, permutation SHAP,
            and selection of displayed ICE curves.
        batch_size : int, default=1024
            Maximum rows per adapter prediction call. Larger values reduce call
            overhead at higher memory cost; does not cap explained rows.
        feature_space : {'auto', 'raw', 'processed'}, default='auto'
            Auto uses raw features for ensembles. Raw interventions replay each
            member's fitted preprocessing before combining predictions. Processed
            requires compatible fitted component coordinates across members and
            raises ValueError for incompatible bases or raw/component overlap.
            ``report.feature_names`` lists accepted names.
        progress_callback : callable, optional
            Receives ``ProgressEvent`` objects at method/prediction boundaries.
        should_stop : callable, optional
            Zero-argument callback checked at progress boundaries; returning true
            raises ``PipelineCancelled``.
        shap_kwargs : mapping, optional
            Options forwarded to ``report.shap()``: engine, max_background,
            max_samples, n_permutations, n_repeats, weights, optimize, and
            cache_max_rows. A supplied mapping
            computes SHAP immediately and sets defaults for future SHAP calls.
            An empty mapping uses SHAP defaults, including all data rows. None
            keeps construction lazy. Background is required for eager SHAP.

        Returns
        -------
        ExplanationReport
            SHAP, PDP, ICE, and ALE for the final combined prediction. Only the
            most recent SHAP result is cached in memory. Keep data, background,
            and report configuration unchanged while reusing the report.
        """
        from ins_gbm.explanation import ExplanationReport

        return ExplanationReport(self, data, **kwargs)

    def permutation_importance(
        self,
        holdout_data: ModelData,
        *,
        n_repeats: int = 5,
        max_samples: int | None = None,
        seed: int = 42,
        show_progress_bar: bool = True,
    ) -> HoldoutPermutationImportanceResult:
        """Measure final-ensemble deviance increases after raw-feature shuffles.

        Supply separate held-out data. Each shuffle is shared across members
        before their fitted encoding and preprocessing. Nothing is refitted.
        Only raw sources of final model columns are tested, unioned across members.
        Positive importance means worse predictions; standard deviations
        describe variation across shuffles. Sampling uses the same rows for
        the baseline and every repeat, without changing the supplied data.
        """
        from ins_gbm.evaluation.permutation import ensemble_permutation_importance

        return ensemble_permutation_importance(
            self, holdout_data, n_repeats=n_repeats, max_samples=max_samples,
            seed=seed, show_progress_bar=show_progress_bar,
        )

    def evaluate(self, holdout_data: ModelData):
        """Evaluate the fitted ensemble on separately supplied holdout data.

        Args:
            holdout_data (ModelData): Separate data used for evaluation.
        """
        from ins_gbm.evaluation.report import EvaluationReport
        from ins_gbm.models.base import FittedModel

        def _predict_fn(data: ModelData, prediction_type: str) -> pl.Series:
            """Predict through the ensemble using the fitted model interface.

            Args:
                data (ModelData): Model data to fit, transform, predict, or evaluate.
                prediction_type (str): Prediction scale: "response", "rate", or "link"; "rate" is
                    unavailable for Gamma.
            """
            response = self.ensemble.predict(data)
            if prediction_type == "link":
                return response.log()
            if prediction_type == "rate" and data.exposure is not None:
                return response / data.exposure
            return response

        def _importance_fn(_importance_type: str | None = None):
            """Return ensemble feature importance when available.

            Args:
                _importance_type (Optional[str]): Optional importance measure requested by the caller.
            """
            return pl.DataFrame(
                {
                    "feature": pl.Series([], dtype=pl.Utf8),
                    "importance": pl.Series([], dtype=pl.Float64),
                }
            )

        first = self.base_pipelines[0]
        proxy_model = FittedModel(
            model=self.ensemble,
            params={},
            framework="ensemble",
            objective=first.fitted_model.objective,
            feature_names=first.fitted_model.feature_names,
            predict_fn=_predict_fn,
            importance_fn=_importance_fn,
        )
        comparison_predictions = None
        if holdout_data.comparisons is not None:
            comparison_predictions = {
                name: holdout_data.comparisons[name]
                for name in holdout_data.comparisons.columns
            }
        return EvaluationReport(
            fitted_model=proxy_model,
            evaluation_data=holdout_data,
            train_data=None,
            comparison_predictions=comparison_predictions,
        )


@dataclass
class EnsemblePipeline:
    """Unified interface for blending and stacking pre-fitted pipelines.

    Parameters
    ----------
    fitted_pipelines : list[FittedPipeline]
        Base pipelines to combine. Seed averaging and bagging require exactly
        one template with its original training rows attached.
    method : {"blending", "stacking", "seed_average", "bagging"}
        Ensemble strategy.
    blend_mode : {"fixed", "validation", "oof"}
        Blending weight strategy (used only when ``method="blending"``).
    blend_weights : list[float] or None
        Fixed weights for ``blend_mode="fixed"``.
    validation_data : ModelData or None
        Held-out blend set for ``blend_mode="validation"``.
    cv_folds : int
        CV folds for stacking OOF generation or blending OOF mode.
    seed : int
        Random seed.
    meta_learner : sklearn estimator or None
        None/"auto" selects Poisson/Gamma stacking. "ridge" retains the
        previous response-scale Ridge behavior; custom estimators are supported.

    refit : {"fixed", "retune"}
        Use fitted model parameters in each OOF fold, or retune each fold.
    use_data_folds : bool or None
        None reuses ``ModelData.cv_fold`` when present, True requires it, and
        False generates random OOF folds.
    cv : CVConfig or None
        Override ``cv_folds`` and ``seed`` with the shared fold configuration.
        Cannot be combined with ``use_data_folds``.
    n_members : int
        Number of seed-average/bagging members, fitted sequentially. Default 5.
        Tuned parameters are reused; transforms/selection are refitted.
    sample_fraction : float
        Fraction of training rows per bag, in (0, 1]. Default 1.0.
    bootstrap : bool
        Bagging samples with replacement by default; False samples without it.
    meta_alpha : float
        Regularization for built-in stacking learners. Default 1.0.
    metric : {"mse", "auto", "poisson_deviance", "gamma_deviance"}
        Loss for optimizing blend weights. "auto" selects deviance for the
        base models' distribution. Defaults to MSE. Used only for blending.
    n_jobs : int
        Concurrent direct OOF blending processes. Default 4; 1 keeps serial behavior.
    threads_per_worker : int
        Threads per OOF worker, capped to available CPUs. Default 2.
    show_progress_bar : bool
        Show direct OOF blend progress. Default True. Parallel settings do not
        apply to stacking, other blend modes, or nested ensemble cross-validation.
    """

    fitted_pipelines: list[FittedPipeline]
    method: Literal["blending", "stacking", "seed_average", "bagging"] = "blending"
    blend_mode: str = "fixed"
    blend_weights: list[float] | None = None
    validation_data: ModelData | None = None
    cv_folds: int = 5
    seed: int = 42
    meta_learner: Any | None = None
    refit: str = "fixed"
    use_data_folds: bool | None = None
    cv: CVConfig | None = None
    metric: str = "mse"
    n_members: int = 5
    sample_fraction: float = 1.0
    bootstrap: bool = True
    meta_alpha: float = 1.0
    n_jobs: int = 4
    threads_per_worker: int = 2
    show_progress_bar: bool = True

    def cross_validate(
        self, data: ModelData, *, cv: CVConfig | None = None,
        base_refit: str = "fixed", inner_cv: CVConfig | None = None,
        validation_fraction: float = 0.2, show_progress_bar: bool = True,
    ) -> CVResult:
        """Evaluate this ensemble on training-data outer folds, returning CVResult.

        Rebuild all models and transforms within each outer training fold.
        Weight learning/stacking uses inner folds; validation blending uses an
        internal split. The reserved final holdout is never needed. Outer
        ``base_refit`` defaults to fitted params; ``self.refit`` independently
        controls inner fitting. ``inner_cv`` overrides this candidate's inner
        fold settings. Outputs are Poisson rates when exposure is omitted, counts
        when exposure is supplied, or Gamma severity.
        """
        from ins_gbm.evaluation.candidates import cross_validate_candidates

        return cross_validate_candidates(
            {"ensemble": self}, data, cv=cv, base_refit=base_refit,
            inner_cv=inner_cv, validation_fraction=validation_fraction,
            show_progress_bar=show_progress_bar,
        )["ensemble"]

    def permutation_importance_cv(
        self,
        data: ModelData,
        *,
        cv: CVConfig | None = None,
        n_repeats: int = 5,
        max_samples: int | None = None,
        seed: int = 42,
        show_progress_bar: bool = True,
    ) -> PermutationImportanceResult:
        """Refit fixed blends, seed averages, or bags on training-data CV folds.

        Reuse fitted member parameters and feature selections without tuning
        or selection. Refit encoders, preprocessing, and estimators on each
        fold's training rows (or each bag's sample). Shuffle held-out raw
        variables once per repeat, shared across members before encoding.
        Only raw sources of final model columns are tested, unioned across members.
        ``cv`` controls outer folds; ``self.seed`` controls ensemble members;
        ``seed`` controls validation sampling/shuffles. Optimized blending and
        stacking are unsupported. No attached training data is required.
        """
        from ins_gbm.evaluation.permutation import ensemble_permutation_importance_cv

        return ensemble_permutation_importance_cv(
            self, data, cv=cv, n_repeats=n_repeats, max_samples=max_samples,
            seed=seed, show_progress_bar=show_progress_bar,
        )

    def run(self) -> EnsembleResult:
        """Fit the ensemble using the base pipelines' complete training data."""

        if self.method == "blending":
            fitted_ensemble = self._run_blending()
        elif self.method == "stacking":
            fitted_ensemble = self._run_stacking()
        elif self.method in {"seed_average", "bagging"}:
            from ins_gbm.ensemble.resampling import ResamplingEnsemble

            fitted_ensemble, settings = ResamplingEnsemble(
                method=self.method, n_members=self.n_members, seed=self.seed,
                sample_fraction=self.sample_fraction, bootstrap=self.bootstrap,
            ).fit(self.fitted_pipelines)
            return EnsembleResult(
                ensemble=fitted_ensemble,
                base_pipelines=fitted_ensemble.fitted_pipelines,
                configuration=settings,
            )
        else:
            raise ValueError(
                f"Unknown method: {self.method!r}. Choose 'blending', 'stacking', "
                "'seed_average', or 'bagging'."
            )

        return EnsembleResult(
            ensemble=fitted_ensemble,
            base_pipelines=list(self.fitted_pipelines),
            configuration={
                "method": self.method, "blend_mode": self.blend_mode,
                "metric": self.metric, "refit": self.refit,
                "cv_folds": self.cv.n_splits if self.cv is not None else self.cv_folds,
                "seed": self.cv.seed if self.cv is not None else self.seed,
                "folds": self.cv.folds if self.cv is not None else (
                    "auto" if self.use_data_folds is None
                    else "predefined" if self.use_data_folds else "random"
                ),
                "meta_learner": type(fitted_ensemble.meta_learner).__name__
                if self.method == "stacking" else None,
                "meta_alpha": self.meta_alpha,
                **(
                    fitted_ensemble.oof_configuration
                    if self.method == "blending" and self.blend_mode == "oof" else {}
                ),
            },
        )

    def _run_blending(self):
        """Fit a blending ensemble from the configured pipelines."""
        from ins_gbm.ensemble.blending import BlendingEnsemble

        blender = BlendingEnsemble(
            mode=self.blend_mode,
            weights=self.blend_weights,
            cv_folds=self.cv_folds,
            seed=self.seed,
            refit=self.refit,
            use_data_folds=self.use_data_folds,
            cv=self.cv,
            metric=self.metric,
            n_jobs=self.n_jobs,
            threads_per_worker=self.threads_per_worker,
            show_progress_bar=self.show_progress_bar,
        )
        return blender.fit(self.fitted_pipelines, validation_data=self.validation_data)

    def _run_stacking(self):
        """Fit a stacking ensemble from the configured pipelines."""
        from ins_gbm.ensemble.stacking import StackingEnsemble

        stacker = StackingEnsemble(
            cv_folds=self.cv_folds,
            seed=self.seed,
            meta_learner=self.meta_learner,
            meta_alpha=self.meta_alpha,
            refit=self.refit,
            use_data_folds=self.use_data_folds,
            cv=self.cv,
        )
        return stacker.fit(self.fitted_pipelines)
