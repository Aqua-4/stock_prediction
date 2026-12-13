import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = next(
    (
        candidate
        for candidate in (Path.cwd(), *Path.cwd().parents)
        if (candidate / "data/raw/BTC_USDT.csv").exists()
    ),
    None,
)
if PROJECT_ROOT is None:
    raise FileNotFoundError("Could not find project root containing data/raw/BTC_USDT.csv")

DATA_PATH = PROJECT_ROOT / "data/raw/BTC_USDT.csv"
REPORT_DIR = PROJECT_ROOT / "quantitative_analysis/classification/reports/experiment_004"
ARTIFACT_DIR = PROJECT_ROOT / "quantitative_analysis/classification/artifacts/experiment_004"

OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]
BASE_FEATURES = [
    "candle_return",
    "body_pct",
    "range_pct",
    "upper_wick_pct",
    "lower_wick_pct",
    "log_volume",
    "log_volume_change",
    "current_candle_direction",
    "return_lag_1h",
    "return_lag_2h",
    "return_lag_3h",
    "return_lag_6h",
    "return_lag_12h",
    "return_lag_24h",
    "return_volatility_24h",
    "return_volatility_72h",
    "log_volume_mean_24h",
    "log_volume_std_24h",
]
E08_FEATURES = [
    "candle_return",
    "return_lag_1h",
    "return_lag_2h",
    "return_lag_3h",
    "return_lag_6h",
    "return_lag_12h",
    "return_lag_24h",
    "body_pct",
    "range_pct",
    "upper_wick_pct",
    "lower_wick_pct",
]
FOLDS = [
    ("fold_1_2022_h1", "2022-01-01", "2022-07-01"),
    ("fold_2_2022_h2", "2022-07-01", "2023-01-01"),
    ("fold_3_2023_h1", "2023-01-01", "2023-07-01"),
    ("fold_4_2023_h2", "2023-07-01", "2024-01-01"),
]
MODEL_CONFIGS = [
    ("E00-corrected", "hist_gradient_boosting", BASE_FEATURES),
    ("E08", "hist_gradient_boosting", E08_FEATURES),
    ("E08", "logistic_regression", E08_FEATURES),
    ("E08-B-no-body_pct", "hist_gradient_boosting", [feature for feature in E08_FEATURES if feature != "body_pct"]),
    ("E08-C-no-candle_return", "hist_gradient_boosting", [feature for feature in E08_FEATURES if feature != "candle_return"]),
]


def load_hourly_ohlcv(path=DATA_PATH):
    raw = pd.read_csv(path, parse_dates=["datetime"])
    raw["datetime"] = pd.to_datetime(raw["datetime"], utc=True)
    raw = raw.set_index("datetime").sort_index()
    raw = raw[OHLCV_COLUMNS].apply(pd.to_numeric, errors="coerce")
    return raw.asfreq("h")


def build_feature_frame(hourly):
    missing_current = hourly[OHLCV_COLUMNS].isna().all(axis=1)
    close_return = hourly["close"].pct_change(fill_method=None)
    log_volume = np.log1p(hourly["volume"])
    features = pd.DataFrame(index=hourly.index)
    features["candle_return"] = close_return
    features["body_pct"] = (hourly["close"] - hourly["open"]) / hourly["open"]
    features["range_pct"] = (hourly["high"] - hourly["low"]) / hourly["open"]
    features["upper_wick_pct"] = (
        hourly["high"] - hourly[["open", "close"]].max(axis=1)
    ) / hourly["open"]
    features["lower_wick_pct"] = (
        hourly[["open", "close"]].min(axis=1) - hourly["low"]
    ) / hourly["open"]
    features["log_volume"] = log_volume
    features["log_volume_change"] = log_volume.diff()
    features["current_candle_direction"] = np.sign(hourly["close"] - hourly["open"])
    for lag in [1, 2, 3, 6, 12, 24]:
        features[f"return_lag_{lag}h"] = close_return.shift(lag)
    features["return_volatility_24h"] = close_return.rolling(24, min_periods=24).std().shift(1)
    features["return_volatility_72h"] = close_return.rolling(72, min_periods=72).std().shift(1)
    features["log_volume_mean_24h"] = log_volume.rolling(24, min_periods=24).mean().shift(1)
    features["log_volume_std_24h"] = log_volume.rolling(24, min_periods=24).std().shift(1)

    finite = ~np.isinf(features).any(axis=1)
    retained = ~missing_current & finite & features[BASE_FEATURES].notna().all(axis=1)
    return features.loc[retained].copy()


def load_feature_frame(path=DATA_PATH):
    return build_feature_frame(load_hourly_ohlcv(path))


def load_model_frame(path=DATA_PATH):
    hourly = load_hourly_ohlcv(path)
    features = build_feature_frame(hourly)
    missing_current = hourly[OHLCV_COLUMNS].isna().all(axis=1)
    next_open = hourly["open"].shift(-1)
    next_close = hourly["close"].shift(-1)
    missing_next = ~missing_current & (next_open.isna() | next_close.isna())
    doji_target = ~missing_current & ~missing_next & next_close.eq(next_open) & next_open.notna()

    target = pd.Series(np.nan, index=hourly.index, name="target", dtype=float)
    target.loc[next_close > next_open] = 1
    target.loc[next_close < next_open] = 0

    eligible = ~(missing_current | missing_next | doji_target)
    frame = features.join(target).loc[eligible].copy()
    frame["target"] = frame["target"].astype(int)
    return frame


def make_pipeline(model_name):
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if model_name == "hist_gradient_boosting":
        steps.append(
            (
                "model",
                HistGradientBoostingClassifier(
                    learning_rate=0.05,
                    max_iter=100,
                    l2_regularization=1.0,
                    random_state=42,
                ),
            )
        )
    elif model_name == "logistic_regression":
        steps.extend(
            [
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=1000, solver="lbfgs", random_state=42)),
            ]
        )
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    return Pipeline(steps)


def expected_calibration_error(y_true, probabilities, bins=10):
    edges = np.linspace(0.0, 1.0, bins + 1)
    bucket = np.minimum(np.digitize(probabilities, edges[1:-1], right=False), bins - 1)
    error = 0.0
    for bucket_id in range(bins):
        selected = bucket == bucket_id
        if selected.any():
            error += selected.mean() * abs(probabilities[selected].mean() - y_true[selected].mean())
    return float(error)


def calculate_metrics(y_true, probabilities):
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.clip(np.asarray(probabilities, dtype=float), 1e-15, 1 - 1e-15)
    predictions = (probabilities >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)) if np.unique(y_true).size == 2 else np.nan,
        "log_loss": float(log_loss(y_true, probabilities, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y_true, probabilities)),
        "ece_10": expected_calibration_error(y_true, probabilities),
    }


def block_bootstrap_difference(frame, block_size, repeats=1000, seed=42):
    values = frame[["current_candle_direction", "target"]].to_numpy()
    red = values[:, 0] == -1
    green = values[:, 0] == 1
    if not red.any() or not green.any():
        return np.nan, np.nan, np.nan
    observed = float(values[red, 1].mean() - values[green, 1].mean())
    rng = np.random.default_rng(seed)
    starts = np.arange(0, len(values), block_size)
    differences = []
    blocks_per_sample = math.ceil(len(values) / block_size)
    for _ in range(repeats):
        chosen = rng.choice(starts, size=blocks_per_sample, replace=True)
        indices = np.concatenate(
            [np.arange(start, min(start + block_size, len(values))) for start in chosen]
        )[: len(values)]
        sample = values[indices]
        sample_red = sample[:, 0] == -1
        sample_green = sample[:, 0] == 1
        if sample_red.any() and sample_green.any():
            differences.append(float(sample[sample_red, 1].mean() - sample[sample_green, 1].mean()))
    if not differences:
        return observed, np.nan, np.nan
    low, high = np.quantile(differences, [0.025, 0.975])
    return observed, float(low), float(high)


def confidence_bucket_rows(frame, fold_name, config, model_name, probabilities):
    confidence = np.maximum(probabilities, 1 - probabilities)
    bucket = pd.cut(
        confidence,
        bins=[0.5, 0.55, 0.65, 0.75, 1.000001],
        labels=["0.50-0.55", "0.55-0.65", "0.65-0.75", "0.75-1.00"],
        include_lowest=True,
        right=False,
    )
    rows = []
    for label in bucket.categories:
        selected = np.asarray(bucket == label)
        if not selected.any():
            continue
        rows.append(
            {
                "fold": fold_name,
                "configuration": config,
                "model": model_name,
                "confidence_bucket": str(label),
                "rows": int(selected.sum()),
                "mean_confidence": float(confidence[selected].mean()),
                "accuracy": float((np.asarray(frame["target"])[selected] == (probabilities[selected] >= 0.5)).mean()),
                "green_probability": float(np.asarray(frame["target"])[selected].mean()),
            }
        )
    return rows


def metric_summary(metrics):
    metric_names = [
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "log_loss",
        "brier_score",
        "ece_10",
    ]
    rows = []
    for (configuration, model), group in metrics.groupby(["configuration", "model"], sort=False):
        row = {"configuration": configuration, "model": model, "folds": len(group)}
        for name in metric_names:
            row[f"{name}_mean"] = group[name].mean()
            row[f"{name}_median"] = group[name].median()
            row[f"{name}_std"] = group[name].std(ddof=0)
            row[f"{name}_min"] = group[name].min()
            row[f"{name}_max"] = group[name].max()
        rows.append(row)
    return pd.DataFrame(rows)


def write_table(name, table):
    for directory in (REPORT_DIR, ARTIFACT_DIR):
        table.to_csv(directory / name, index=False)


def build_report(summary, fold_table, metrics_summary):
    lines = [
        "# Experiment 004: Temporal robustness and model stability",
        "",
        "## Protocol",
        "",
        "BTC/USDT hourly next-candle direction was evaluated with four expanding-window folds. Each fold trains only on eligible observations whose next-candle labels are realized before validation begins; a one-hour purge prevents the final training label from crossing the fold boundary. Validation spans the subsequent calendar half-year. Feature engineering and target alignment match Experiment 003, and all preprocessing is fit within each training fold.",
        "",
        "The evaluation compares the corrected 18-feature HGB baseline, E08 HGB, E08 Logistic Regression, and HGB E08 ablations removing `body_pct` or `candle_return`. The two ablations assess the suspected feature redundancy without changing model parameters.",
        "",
        "All reported predictions are out-of-sample within their fold. No thresholds or model parameters were selected on the validation folds. Confidence buckets use fixed confidence intervals; calibration error is the 10-bin expected calibration error (ECE). Volatility regimes use tercile cutoffs estimated from each fold's training period.",
        "",
        "## Results",
        "",
        f"Eligible rows: {summary['eligible_rows']:,} ({summary['data_start']} to {summary['data_end']}). Validation covers {summary['validation_rows']:,} observations across four folds.",
        "",
        "| Configuration | Model | Mean accuracy | Mean balanced accuracy | Mean ROC-AUC | Mean log loss | Mean Brier | Worst-fold balanced accuracy |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in metrics_summary.to_dict(orient="records"):
        lines.append(
            f"| {row['configuration']} | {row['model']} | {row['accuracy_mean']:.4f} | {row['balanced_accuracy_mean']:.4f} | {row['roc_auc_mean']:.4f} | {row['log_loss_mean']:.4f} | {row['brier_score_mean']:.4f} | {row['balanced_accuracy_min']:.4f} |"
        )
    lines.extend(
        [
            "",
            "The fold-level CSV is the primary result: the mean does not replace inspecting variation between market periods. Importance values are fold-specific validation permutation drops in balanced accuracy; ranks and positive-importance consistency are also exported.",
            "",
            "Reversal results report the red-minus-green difference in next-candle green probability for each fold. Confidence intervals are block-bootstrap estimates using 24, 72, and 168 eligible rows as approximate hourly block lengths. Monthly metrics and reversal rates, plus training-defined volatility-regime metrics, are provided separately.",
            "",
            "Directional classification and calibration do not establish trading profitability. This experiment excludes fees, slippage, execution, position sizing, and live-market validation. The historical test segment from Experiment 003 is not reused as a final untouched holdout.",
            "",
            "## Exports",
            "",
            "- `walk_forward_fold_definitions.csv`: exact fold calendar boundaries and observed row/date ranges.",
            "- `walk_forward_validation_metrics.csv`: complete fold-level metric table for every model/configuration.",
            "- `walk_forward_metric_summary.csv`: mean, median, standard deviation, minimum, and maximum across folds.",
            "- `walk_forward_predictions.csv`: row-level out-of-sample predictions and probabilities.",
            "- `permutation_importance.csv` and `permutation_importance_stability.csv`: per-fold importances and cross-fold consistency.",
            "- `confidence_buckets.csv`, `monthly_metrics.csv`, `volatility_regime_metrics.csv`: calibration and conditional performance.",
            "- `reversal_by_fold.csv`, `reversal_block_bootstrap.csv`, `reversal_by_month.csv`: reversal estimates and bootstrap sensitivity.",
            "- `experiment_004_summary.json`: machine-readable run summary.",
            "",
            "Re-run from the repository root with `uv run python quantitative_analysis/classification/src/task4_temporal_robustness.py`.",
        ]
    )
    return "\n".join(lines) + "\n"


def run_experiment():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    frame = load_model_frame()
    metric_rows = []
    prediction_frames = []
    importance_rows = []
    confidence_rows = []
    monthly_rows = []
    regime_rows = []
    reversal_rows = []
    bootstrap_rows = []
    reversal_month_rows = []
    fold_rows = []

    for fold_number, (fold_name, validation_start, validation_end) in enumerate(FOLDS):
        start = pd.Timestamp(validation_start, tz="UTC")
        end = pd.Timestamp(validation_end, tz="UTC")
        train = frame.loc[frame.index < start - pd.Timedelta(hours=1)]
        validation = frame.loc[(frame.index >= start) & (frame.index < end)]
        if train.empty or validation.empty:
            raise ValueError(f"Fold {fold_name} has an empty train or validation period")
        if train.index.max() + pd.Timedelta(hours=1) >= validation.index.min():
            raise AssertionError(f"Fold {fold_name} has a training label overlapping validation")

        fold_rows.append(
            {
                "fold": fold_name,
                "train_start": train.index.min(),
                "train_end": train.index.max(),
                "train_rows": len(train),
                "validation_start": validation.index.min(),
                "validation_end": validation.index.max(),
                "validation_rows": len(validation),
                "calendar_validation_start": start,
                "calendar_validation_end_exclusive": end,
            }
        )
        volatility_cutoffs = train["return_volatility_24h"].quantile([1 / 3, 2 / 3]).to_numpy()
        volatility_regime = pd.cut(
            validation["return_volatility_24h"],
            bins=[-np.inf, volatility_cutoffs[0], volatility_cutoffs[1], np.inf],
            labels=["low", "medium", "high"],
            include_lowest=True,
        )

        for configuration, model_name, features in MODEL_CONFIGS:
            pipeline = make_pipeline(model_name)
            pipeline.fit(train[features], train["target"])
            probabilities = pipeline.predict_proba(validation[features])[:, 1]
            predictions = (probabilities >= 0.5).astype(int)
            metric_rows.append(
                {
                    "fold": fold_name,
                    "configuration": configuration,
                    "model": model_name,
                    "feature_count": len(features),
                    "train_rows": len(train),
                    "validation_rows": len(validation),
                    "train_start": train.index.min(),
                    "train_end": train.index.max(),
                    "validation_start": validation.index.min(),
                    "validation_end": validation.index.max(),
                    **calculate_metrics(validation["target"], probabilities),
                }
            )
            prediction_frames.append(
                pd.DataFrame(
                    {
                        "datetime": validation.index,
                        "fold": fold_name,
                        "configuration": configuration,
                        "model": model_name,
                        "y_true": validation["target"].to_numpy(),
                        "probability_green": probabilities,
                        "prediction": predictions,
                        "confidence": np.maximum(probabilities, 1 - probabilities),
                        "correct": predictions == validation["target"].to_numpy(),
                        "current_candle_direction": validation["current_candle_direction"].to_numpy(),
                        "return_volatility_24h": validation["return_volatility_24h"].to_numpy(),
                    }
                )
            )
            confidence_rows.extend(
                confidence_bucket_rows(validation, fold_name, configuration, model_name, probabilities)
            )

            if model_name == "hist_gradient_boosting":
                importance = permutation_importance(
                    pipeline,
                    validation[features],
                    validation["target"],
                    scoring="balanced_accuracy",
                    n_repeats=5,
                    random_state=42 + fold_number,
                    n_jobs=-1,
                )
                for feature, mean, std in zip(features, importance.importances_mean, importance.importances_std):
                    importance_rows.append(
                        {
                            "fold": fold_name,
                            "configuration": configuration,
                            "model": model_name,
                            "feature": feature,
                            "importance_mean": float(mean),
                            "importance_std": float(std),
                        }
                    )

            month_keys = validation.index.strftime("%Y-%m")
            monthly_groups = validation.groupby(month_keys, sort=True)
            for month, month_frame in monthly_groups:
                month_probabilities = probabilities[month_keys == month]
                monthly_rows.append(
                    {
                        "fold": fold_name,
                        "month": str(month),
                        "configuration": configuration,
                        "model": model_name,
                        "rows": len(month_frame),
                        **calculate_metrics(month_frame["target"], month_probabilities),
                    }
                )

            for regime in ["low", "medium", "high"]:
                mask = np.asarray(volatility_regime == regime)
                if mask.any():
                    regime_frame = validation.iloc[np.flatnonzero(mask)]
                    regime_rows.append(
                        {
                            "fold": fold_name,
                            "volatility_regime": regime,
                            "configuration": configuration,
                            "model": model_name,
                            "rows": len(regime_frame),
                            "training_volatility_cutoff_low": volatility_cutoffs[0],
                            "training_volatility_cutoff_high": volatility_cutoffs[1],
                            **calculate_metrics(regime_frame["target"], probabilities[mask]),
                        }
                    )

        red = validation["current_candle_direction"] == -1
        green = validation["current_candle_direction"] == 1
        reversal_rows.append(
            {
                "fold": fold_name,
                "rows": len(validation),
                "red_rows": int(red.sum()),
                "green_rows": int(green.sum()),
                "green_next_probability_after_red": float(validation.loc[red, "target"].mean()),
                "green_next_probability_after_green": float(validation.loc[green, "target"].mean()),
                "difference_red_minus_green": float(
                    validation.loc[red, "target"].mean() - validation.loc[green, "target"].mean()
                ),
            }
        )
        for block_size in [24, 72, 168]:
            observed, low, high = block_bootstrap_difference(
                validation, block_size=block_size, seed=42 + fold_number
            )
            bootstrap_rows.append(
                {
                    "fold": fold_name,
                    "block_size_eligible_rows": block_size,
                    "repeats": 1000,
                    "difference_red_minus_green": observed,
                    "ci_low": low,
                    "ci_high": high,
                }
            )
        for month, month_frame in validation.groupby(validation.index.strftime("%Y-%m"), sort=True):
            for direction, encoded in [("red", -1), ("green", 1)]:
                subset = month_frame.loc[month_frame["current_candle_direction"] == encoded]
                if len(subset):
                    reversal_month_rows.append(
                        {
                            "fold": fold_name,
                            "month": str(month),
                            "current_candle": direction,
                            "rows": len(subset),
                            "green_next_probability": float(subset["target"].mean()),
                        }
                    )

    fold_table = pd.DataFrame(fold_rows)
    metrics = pd.DataFrame(metric_rows)
    summaries = metric_summary(metrics)
    importance = pd.DataFrame(importance_rows)
    if not importance.empty:
        importance["importance_rank"] = importance.groupby(
            ["configuration", "fold"]
        )["importance_mean"].rank(method="min", ascending=False)
        importance_stability = (
            importance.groupby(["configuration", "feature"], as_index=False)
            .agg(
                folds_present=("fold", "nunique"),
                positive_importance_folds=("importance_mean", lambda values: int((values > 0).sum())),
                importance_mean=("importance_mean", "mean"),
                importance_std_across_folds=("importance_mean", "std"),
                mean_rank=("importance_rank", "mean"),
                rank_std=("importance_rank", "std"),
            )
            .sort_values(["configuration", "mean_rank"])
        )
    else:
        importance_stability = pd.DataFrame()

    tables = {
        "walk_forward_fold_definitions.csv": fold_table,
        "walk_forward_validation_metrics.csv": metrics,
        "walk_forward_metric_summary.csv": summaries,
        "walk_forward_predictions.csv": pd.concat(prediction_frames, ignore_index=True),
        "permutation_importance.csv": importance,
        "permutation_importance_stability.csv": importance_stability,
        "confidence_buckets.csv": pd.DataFrame(confidence_rows),
        "monthly_metrics.csv": pd.DataFrame(monthly_rows),
        "volatility_regime_metrics.csv": pd.DataFrame(regime_rows),
        "reversal_by_fold.csv": pd.DataFrame(reversal_rows),
        "reversal_block_bootstrap.csv": pd.DataFrame(bootstrap_rows),
        "reversal_by_month.csv": pd.DataFrame(reversal_month_rows),
    }
    for name, table in tables.items():
        write_table(name, table)

    summary = {
        "experiment": "Experiment 004",
        "instrument": "BTC/USDT",
        "target": "next hourly candle green/red",
        "dataset": str(DATA_PATH.relative_to(PROJECT_ROOT)),
        "eligible_rows": len(frame),
        "data_start": str(frame.index.min()),
        "data_end": str(frame.index.max()),
        "fold_count": len(fold_table),
        "validation_rows": int(fold_table["validation_rows"].sum()),
        "model_configurations": [
            {"configuration": config, "model": model, "feature_count": len(features)}
            for config, model, features in MODEL_CONFIGS
        ],
        "folds": fold_table.assign(
            train_start=fold_table["train_start"].astype(str),
            train_end=fold_table["train_end"].astype(str),
            validation_start=fold_table["validation_start"].astype(str),
            validation_end=fold_table["validation_end"].astype(str),
            calendar_validation_start=fold_table["calendar_validation_start"].astype(str),
            calendar_validation_end_exclusive=fold_table["calendar_validation_end_exclusive"].astype(str),
        ).to_dict(orient="records"),
        "reversal_positive_folds": int(
            (pd.DataFrame(reversal_rows)["difference_red_minus_green"] > 0).sum()
        ),
        "note": "Results are directional classification and calibration evidence, not trading profitability.",
    }
    for directory in (REPORT_DIR, ARTIFACT_DIR):
        (directory / "experiment_004_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        (directory / "README.md").write_text(build_report(summary, fold_table, summaries))

    print(json.dumps({
        "eligible_rows": summary["eligible_rows"],
        "validation_rows": summary["validation_rows"],
        "folds": summary["fold_count"],
        "outputs": [str(REPORT_DIR), str(ARTIFACT_DIR)],
    }, indent=2))


if __name__ == "__main__":
    run_experiment()