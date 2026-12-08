import warnings

import datasets
import numpy as np
import pandas as pd

import fev


class StatsForecastModel(fev.ForecastingModel):
    """Model wrapper for the StatsForecast library."""

    model_name = "statsforecast"

    def __init__(
        self,
        model: str = "seasonalnaive",
        max_context_length: int | None = 1_000,
        max_season_length: int | None = None,
        interval_guard_k: float | None = None,
    ):
        super().__init__()
        self.model = model.lower().replace("-", "").replace("_", "").replace(" ", "")
        self.max_context_length = max_context_length
        self.max_season_length = max_season_length
        # If set, the quantiles of a model are replaced by the SeasonalNaive quantiles for every series where, at any step
        # of the horizon, a quantile is not finite or the widest interval is larger than `interval_guard_k` times the range
        # of the context. Point forecasts are not changed. None (default) keeps the original behavior.
        self.interval_guard_k = interval_guard_k

    def _get_models(self, seasonality: int) -> list:
        from statsforecast.models import (
            AutoARIMA,
            AutoCES,
            AutoETS,
            AutoTheta,
            DynamicOptimizedTheta,
            Naive,
            RandomWalkWithDrift,
            SeasonalNaive,
        )

        models = {
            "naive": [Naive()],
            "drift": [RandomWalkWithDrift()],
            "seasonalnaive": [SeasonalNaive(season_length=seasonality)],
            "autoarima": [AutoARIMA(season_length=seasonality)],
            "autoets": [AutoETS(season_length=seasonality)],
            "autotheta": [AutoTheta(season_length=seasonality)],
            "statensemble": [
                AutoETS(season_length=seasonality),
                AutoARIMA(season_length=seasonality),
                DynamicOptimizedTheta(season_length=seasonality),
                AutoCES(season_length=seasonality),
            ],
        }
        if self.model not in models:
            raise ValueError(f"Unknown model '{self.model}'. Available: {list(models)}")
        return models[self.model]

    def _fit_predict(self, task: fev.Task) -> list[datasets.DatasetDict]:
        from autogluon.timeseries.utils.datetime import get_seasonality
        from statsforecast import StatsForecast
        from statsforecast.models import SeasonalNaive

        task.load_full_dataset()
        seasonality = max(task.seasonality, get_seasonality(task.freq))
        if self.max_season_length is not None and seasonality > self.max_season_length:
            seasonality = 1
        if self.max_context_length is not None and seasonality > self.max_context_length:
            seasonality = 1
        models = self._get_models(seasonality=seasonality)
        predictor = StatsForecast(
            freq="D",
            models=models,
            fallback_model=SeasonalNaive(season_length=seasonality),
            n_jobs=-1,
            verbose=False,
        )

        guard_predictor = None
        if self.interval_guard_k is not None:
            guard_predictor = StatsForecast(
                freq="D", models=[SeasonalNaive(season_length=seasonality)], n_jobs=-1, verbose=False
            )

        predictions_per_window = []
        for window in task.iter_windows():
            predictions = self._predict_window(
                window, predictor, quantile_levels=task.quantile_levels, guard_predictor=guard_predictor
            )
            predictions_per_window.append(predictions)
        return predictions_per_window

    def _predict_window(
        self, window: fev.EvaluationWindow, predictor, quantile_levels: list[float], guard_predictor=None
    ) -> datasets.DatasetDict:
        train_df, _, _ = fev.convert_input_data(window, adapter="nixtla", as_univariate=True)

        if train_df["y"].isna().any():
            train_df["y"] = train_df.groupby("unique_id", sort=False)["y"].ffill()
            train_df = train_df.fillna(0.0)

        if (train_df["ds"] > pd.Timestamp.max).any():
            train_df["ds"] = train_df.groupby("unique_id", sort=False).cumcount()
            predictor.freq = 1
            if guard_predictor is not None:
                guard_predictor.freq = 1

        if self.max_context_length is not None:
            train_df = (
                train_df.groupby("unique_id", as_index=False).tail(self.max_context_length).reset_index(drop=True)
            )

        levels = sorted(set([round(abs(q - 0.5) * 200) for q in quantile_levels]))
        with self._record_inference_time():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                forecast_df = predictor.forecast(h=window.horizon, df=train_df[["unique_id", "ds", "y"]], level=levels)

        model_names = [str(m) for m in predictor.models]
        if guard_predictor is not None:
            with self._record_inference_time():
                forecast_df = self._apply_interval_guard(
                    forecast_df, train_df, model_names, levels, window.horizon, quantile_levels, guard_predictor
                )
        forecast_df["predictions"] = forecast_df[model_names].median(1)
        for q in quantile_levels:
            suffix = self._quantile_to_suffix(q)
            forecast_df[str(q)] = forecast_df[[m + suffix for m in model_names]].median(1).to_numpy()

        forecast_df = forecast_df.fillna(0.0)

        return fev.utils.convert_forecast_df_to_predictions(
            forecast_df,
            horizon=window.horizon,
            quantile_levels=quantile_levels,
            target_columns=window.target_columns,
        )

    def _apply_interval_guard(
        self,
        forecast_df: pd.DataFrame,
        train_df: pd.DataFrame,
        model_names: list[str],
        levels: list[int],
        horizon: int,
        quantile_levels: list[float],
        guard_predictor,
    ) -> pd.DataFrame:
        """Replace the quantiles of series with a non-finite or implausibly wide interval by those of SeasonalNaive."""
        item_ids = forecast_df["unique_id"]
        context = train_df.groupby("unique_id")["y"].agg(["min", "max", "mean"])
        context_range = np.maximum(context["max"] - context["min"], 1e-6 * context["mean"].abs().clip(lower=1.0))
        max_width = item_ids.map(self.interval_guard_k * context_range).astype("float64")
        suffixes = [self._quantile_to_suffix(q) for q in quantile_levels]

        flagged = {}
        for m in model_names:
            width = (forecast_df[f"{m}-hi-{max(levels)}"] - forecast_df[f"{m}-lo-{max(levels)}"]).abs()
            is_finite = np.isfinite(forecast_df[[m + suffix for suffix in suffixes]]).all(axis=1)
            # Check each step before grouping. Aggregating the width first would skip NaN steps.
            flagged[m] = (~is_finite | (width > max_width)).groupby(item_ids).transform("any").to_numpy()

        any_flagged = np.any(list(flagged.values()), axis=0)
        if not any_flagged.any():
            return forecast_df

        fallback_train_df = train_df[train_df["unique_id"].isin(item_ids[any_flagged].unique())]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fallback_df = guard_predictor.forecast(
                h=horizon, df=fallback_train_df[["unique_id", "ds", "y"]], level=levels
            )
        assert (fallback_df["unique_id"].to_numpy() == item_ids[any_flagged].to_numpy()).all()

        forecast_df = forecast_df.copy()
        for m, rows in flagged.items():
            for suffix in suffixes:
                fallback_values = fallback_df.loc[rows[any_flagged], "SeasonalNaive" + suffix].to_numpy()
                forecast_df.loc[rows, m + suffix] = fallback_values
        return forecast_df

    @staticmethod
    def _quantile_to_suffix(q: float) -> str:
        if q < 0.5:
            return f"-lo-{int(100 - 200 * q)}"
        return f"-hi-{int(200 * q - 100)}"
