import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = next(
    (
        candidate
        for candidate in (Path.cwd(), *Path.cwd().parents)
        if (candidate / "data/intermediate/BTCUSDT-USDT-M-1h.csv").exists()
    ),
    None,
)
if PROJECT_ROOT is None:
    raise FileNotFoundError(
        "Could not find project root containing data/intermediate/BTCUSDT-USDT-M-1h.csv"
    )

DATA_PATH = PROJECT_ROOT / "data/intermediate/BTCUSDT-USDT-M-1h.csv"
REPORT_DIR = PROJECT_ROOT / "quantitative_analysis/classification/reports/experiment_007"
ARTIFACT_DIR = PROJECT_ROOT / "quantitative_analysis/classification/artifacts/experiment_007"
OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]
RAW_COLUMNS = ["datetime", *OHLCV_COLUMNS, "candle color"]
FEATURE_COLUMNS = [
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


def _valid_ohlcv(frame):
    values = frame[OHLCV_COLUMNS].apply(pd.to_numeric, errors="coerce")
    finite = pd.Series(np.isfinite(values.to_numpy()).all(axis=1), index=frame.index)
    positive_prices = values[["open", "high", "low", "close"]].gt(0).all(axis=1)
    nonnegative_volume = values["volume"].ge(0)
    valid_range = (
        values["high"].ge(values[["open", "close", "low"]].max(axis=1))
        & values["low"].le(values[["open", "close", "high"]].min(axis=1))
    )
    return finite & positive_prices & nonnegative_volume & valid_range


def load_hourly_dataset(path=DATA_PATH):
    return load_hourly_dataset_from_frame(pd.read_csv(path))


def load_hourly_dataset_from_frame(raw):
    raw = raw.copy()
    missing_columns = set(RAW_COLUMNS) - set(raw.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    source_rows = len(raw)
    timestamps = pd.to_datetime(raw["datetime"], utc=True, errors="coerce")
    invalid_timestamp_rows = int(timestamps.isna().sum())
    keep = timestamps.notna()
    raw = raw.loc[keep].copy()
    timestamps = timestamps.loc[keep]
    out_of_order = not timestamps.is_monotonic_increasing
    raw["datetime"] = timestamps
    raw[OHLCV_COLUMNS] = raw[OHLCV_COLUMNS].apply(pd.to_numeric, errors="coerce")
    raw["candle color"] = raw["candle color"].astype("string").str.strip().str.lower()

    duplicate_rows = raw.loc[raw["datetime"].duplicated(keep=False)]
    conflicting_timestamps = []
    for timestamp, group in duplicate_rows.groupby("datetime", sort=False):
        if len(group.drop(columns="datetime").drop_duplicates()) > 1:
            conflicting_timestamps.append(timestamp)
    if conflicting_timestamps:
        examples = [timestamp.isoformat() for timestamp in conflicting_timestamps[:5]]
        raise ValueError(f"Conflicting rows for duplicate timestamps: {examples}")

    duplicate_identical_rows = int(raw["datetime"].duplicated().sum())
    hourly = (
        raw.drop_duplicates(subset="datetime", keep="first")
        .set_index("datetime")
        .sort_index()
    )
    missing_hours = 0
    if len(hourly):
        expected = pd.date_range(hourly.index.min(), hourly.index.max(), freq="h")
        missing_hours = len(expected.difference(hourly.index))

    valid = _valid_ohlcv(hourly)
    expected_color = pd.Series(
        np.where(hourly["close"] > hourly["open"], "green", "red"),
        index=hourly.index,
        dtype="string",
    )
    color_valid = hourly["candle color"].isin(["green", "red"])
    color_mismatch = valid & color_valid & hourly["candle color"].ne(expected_color)
    audit = {
        "source_rows": int(source_rows),
        "invalid_timestamp_rows": invalid_timestamp_rows,
        "input_was_out_of_order": bool(out_of_order),
        "identical_duplicate_rows_removed": duplicate_identical_rows,
        "unique_timestamp_rows": len(hourly),
        "missing_hour_timestamps": int(missing_hours),
        "invalid_ohlcv_rows": int((~valid).sum()),
        "invalid_or_missing_candle_color_rows": int((~color_valid).sum()),
        "candle_color_ohlc_mismatches": int(color_mismatch.sum()),
        "start": hourly.index.min().isoformat() if len(hourly) else None,
        "end": hourly.index.max().isoformat() if len(hourly) else None,
    }
    hourly.attrs["data_audit"] = audit
    return hourly, audit


def build_next_hour_targets(hourly):
    if not isinstance(hourly.index, pd.DatetimeIndex):
        raise TypeError("hourly must have a DatetimeIndex")
    if not hourly.index.is_unique or not hourly.index.is_monotonic_increasing:
        raise ValueError("hourly timestamps must be unique and sorted")
    missing_columns = set(RAW_COLUMNS[1:]) - set(hourly.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    target_times = hourly.index + pd.Timedelta(hours=1)
    next_candles = hourly.reindex(target_times).copy()
    next_candles.index = hourly.index
    target = pd.Series(pd.NA, index=hourly.index, name="target", dtype="Int64")
    reasons = pd.Series("valid", index=hourly.index, name="exclusion_reason", dtype="string")
    current_valid = _valid_ohlcv(hourly)
    next_valid = _valid_ohlcv(next_candles)
    exists = target_times.isin(hourly.index)
    reasons.loc[~current_valid] = "invalid_current_candle"
    reasons.loc[~exists] = "missing_next_hour"

    eligible_next = current_valid & pd.Series(exists, index=hourly.index) & next_valid
    invalid_next = current_valid & pd.Series(exists, index=hourly.index) & ~next_valid
    reasons.loc[invalid_next] = "invalid_next_candle"
    expected_color = pd.Series(
        np.where(next_candles["close"] > next_candles["open"], "green", "red"),
        index=hourly.index,
        dtype="string",
    )
    next_color = next_candles["candle color"].astype("string").str.strip().str.lower()
    color_valid = next_color.isin(["green", "red"])
    color_mismatch = eligible_next & (~color_valid | next_color.ne(expected_color))
    reasons.loc[color_mismatch] = "next_candle_color_mismatch"
    eligible_next &= ~color_mismatch
    target.loc[eligible_next] = next_candles.loc[eligible_next, "close"].gt(
        next_candles.loc[eligible_next, "open"]
    ).astype(int)

    audit = pd.DataFrame(
        {
            "timestamp": hourly.index,
            "target_timestamp": target_times,
            "target": target,
            "next_open": next_candles["open"].to_numpy(),
            "next_close": next_candles["close"].to_numpy(),
            "exclusion_reason": reasons.to_numpy(),
        }
    ).set_index("timestamp")
    return target, audit


def build_feature_frame(hourly):
    if not isinstance(hourly.index, pd.DatetimeIndex):
        raise TypeError("hourly must have a DatetimeIndex")
    if not hourly.index.is_unique or not hourly.index.is_monotonic_increasing:
        raise ValueError("hourly timestamps must be unique and sorted")
    missing_columns = set(OHLCV_COLUMNS) - set(hourly.columns)
    if missing_columns:
        raise ValueError(f"Missing OHLCV columns: {sorted(missing_columns)}")
    if hourly.empty:
        return pd.DataFrame(index=hourly.index, columns=FEATURE_COLUMNS, dtype=float)

    full_index = pd.date_range(hourly.index.min(), hourly.index.max(), freq="h")
    hourly_grid = hourly[OHLCV_COLUMNS].reindex(full_index).apply(pd.to_numeric, errors="coerce")
    close_return = hourly_grid["close"].pct_change(fill_method=None)
    log_volume = np.log1p(hourly_grid["volume"].where(hourly_grid["volume"] >= 0))
    features = pd.DataFrame(index=full_index)
    features["candle_return"] = close_return
    features["body_pct"] = (hourly_grid["close"] - hourly_grid["open"]) / hourly_grid["open"]
    features["range_pct"] = (hourly_grid["high"] - hourly_grid["low"]) / hourly_grid["open"]
    features["upper_wick_pct"] = (
        hourly_grid["high"] - hourly_grid[["open", "close"]].max(axis=1)
    ) / hourly_grid["open"]
    features["lower_wick_pct"] = (
        hourly_grid[["open", "close"]].min(axis=1) - hourly_grid["low"]
    ) / hourly_grid["open"]
    features["log_volume"] = log_volume
    features["log_volume_change"] = log_volume.diff()
    features["current_candle_direction"] = np.sign(hourly_grid["close"] - hourly_grid["open"])
    for lag in (1, 2, 3, 6, 12, 24):
        features[f"return_lag_{lag}h"] = close_return.shift(lag)
    features["return_volatility_24h"] = close_return.rolling(24, min_periods=24).std().shift(1)
    features["return_volatility_72h"] = close_return.rolling(72, min_periods=72).std().shift(1)
    features["log_volume_mean_24h"] = log_volume.rolling(24, min_periods=24).mean().shift(1)
    features["log_volume_std_24h"] = log_volume.rolling(24, min_periods=24).std().shift(1)
    features = features.replace([np.inf, -np.inf], np.nan)
    return features.reindex(hourly.index)


def build_model_frame(hourly):
    features = build_feature_frame(hourly)
    target, target_audit = build_next_hour_targets(hourly)
    current_valid = _valid_ohlcv(hourly)
    frame = features.join(target).loc[current_valid].dropna(
        subset=[*FEATURE_COLUMNS, "target"]
    ).copy()
    frame["target"] = frame["target"].astype(int)
    return frame, target_audit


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


def build_walk_forward_folds(
    timestamps, min_train_months=12, validation_months=3, test_months=6
):
    timestamps = pd.DatetimeIndex(timestamps)
    if timestamps.empty:
        raise ValueError("timestamps must not be empty")
    if not timestamps.is_unique or not timestamps.is_monotonic_increasing:
        raise ValueError("timestamps must be unique and sorted")
    if min(min_train_months, validation_months, test_months) <= 0:
        raise ValueError("fold durations must be positive")

    first_month = timestamps.min().normalize().replace(day=1)
    last_month = timestamps.max().normalize().replace(day=1)
    test_start = last_month - pd.DateOffset(months=test_months - 1)
    validation_start = first_month + pd.DateOffset(months=min_train_months)
    folds = []
    while validation_start + pd.DateOffset(months=validation_months) <= test_start:
        validation_end = validation_start + pd.DateOffset(months=validation_months)
        folds.append(
            {
                "name": f"validation_{validation_start:%Y_%m}",
                "validation_start": validation_start,
                "validation_end_exclusive": validation_end,
            }
        )
        validation_start = validation_end

    if not folds:
        raise ValueError("Insufficient history for configured train, validation, and test windows")
    return folds, test_start, timestamps.max() + pd.Timedelta(hours=1)


def fit_calibrated_model(train, model_name):
    estimator = make_pipeline(model_name)
    calibrated = CalibratedClassifierCV(
        estimator=estimator,
        method="sigmoid",
        cv=TimeSeriesSplit(n_splits=3),
        ensemble=True,
    )
    return calibrated.fit(train[FEATURE_COLUMNS], train["target"])


def expected_calibration_error(y_true, probabilities, bins=10):
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    bucket = np.minimum(np.digitize(probabilities, edges[1:-1]), bins - 1)
    return float(
        sum(
            (bucket == bucket_id).mean()
            * abs(probabilities[bucket == bucket_id].mean() - y_true[bucket == bucket_id].mean())
            for bucket_id in range(bins)
            if (bucket == bucket_id).any()
        )
    )


def calculate_metrics(y_true, probabilities, threshold=0.5):
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    if y_true.size == 0 or probabilities.shape != y_true.shape:
        raise ValueError("metrics require non-empty, shape-matched labels and probabilities")
    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("labels must be binary values 0 or 1")
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("probabilities must be finite values in [0, 1]")

    predictions = (probabilities >= threshold).astype(int)
    true_negative, false_positive, false_negative, true_positive = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()
    return {
        "threshold": float(threshold),
        "rows": int(y_true.size),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "green_precision": float(precision_score(y_true, predictions, zero_division=0)),
        "green_recall": float(recall_score(y_true, predictions, zero_division=0)),
        "red_precision": float(true_negative / (true_negative + false_negative))
        if true_negative + false_negative
        else 0.0,
        "red_recall": float(true_negative / (true_negative + false_positive))
        if true_negative + false_positive
        else 0.0,
        "macro_f1": float(f1_score(y_true, predictions, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities))
        if np.unique(y_true).size == 2
        else np.nan,
        "pr_auc": float(average_precision_score(y_true, probabilities))
        if np.unique(y_true).size == 2
        else np.nan,
        "brier_score": float(brier_score_loss(y_true, probabilities)),
        "log_loss": float(log_loss(y_true, probabilities, labels=[0, 1])),
        "ece_10": expected_calibration_error(y_true, probabilities),
        "true_negative": int(true_negative),
        "false_positive": int(false_positive),
        "false_negative": int(false_negative),
        "true_positive": int(true_positive),
        "predicted_green_rows": int(predictions.sum()),
    }


def threshold_sensitivity(y_true, probabilities, thresholds):
    rows = []
    for threshold in thresholds:
        metrics = calculate_metrics(y_true, probabilities, threshold)
        rows.append(
            {
                "threshold": float(threshold),
                "green_precision": metrics["green_precision"],
                "green_recall": metrics["green_recall"],
                "green_f1": float(
                    f1_score(y_true, np.asarray(probabilities) >= threshold, zero_division=0)
                ),
                "predicted_green_rows": metrics["predicted_green_rows"],
            }
        )
    return pd.DataFrame(rows)


def validation_baselines(train, validation):
    prevalence = float(train["target"].mean())
    majority_probability = np.full(len(validation), prevalence)
    direction_probability = np.where(
        validation["current_candle_direction"].to_numpy() > 0, 1.0, 0.0
    )
    return {
        "majority": majority_probability,
        "previous_direction": direction_probability,
    }


def load_experiment_config(path=None):
    config_path = Path(path) if path is not None else PROJECT_ROOT / "quantitative_analysis/classification/experiment_007_config.yaml"
    with config_path.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    if config["experiment"] != "007":
        raise ValueError("Expected Experiment 007 configuration")
    if config["data"]["source"] != "data/intermediate/BTCUSDT-USDT-M-1h.csv":
        raise ValueError("Experiment 007 must use the documented intermediate dataset")
    if config["models"] != ["logistic_regression", "hist_gradient_boosting"]:
        raise ValueError("Unexpected Experiment 007 model matrix")
    return config


def validate_final_test_config(config):
    final_test = config["final_test"]
    if final_test["enabled"] and not final_test.get("provenance_confirmed", False):
        raise ValueError(
            "Final test is enabled but provenance_confirmed is false; refusing test evaluation"
        )


def _prediction_rows(fold_name, model_name, timestamps, labels, probabilities):
    return pd.DataFrame(
        {
            "fold": fold_name,
            "model": model_name,
            "timestamp": timestamps,
            "y_true": np.asarray(labels, dtype=int),
            "p_green": np.asarray(probabilities, dtype=float),
        }
    )


def _write_validation_report(
    data_audit,
    model_frame,
    fold_definitions,
    validation_metrics,
    selected_model,
    threshold,
    selected_metrics,
    final_test_metrics=None,
):
    pooled = validation_metrics.loc[validation_metrics["fold"] == "pooled_validation"]
    selected_at_default = pooled.loc[pooled["model"] == selected_model].iloc[0]
    majority = pooled.loc[pooled["model"] == "majority"].iloc[0]
    if final_test_metrics is None:
        test_status = "No independent final test is reported: prior experiments also used this dataset, so the reserved period has already been exposed and cannot be treated as an untouched holdout."
    else:
        test_status = (
            f"Final test evaluated once after provenance confirmation: accuracy "
            f"{final_test_metrics['accuracy']:.3f}, green precision "
            f"{final_test_metrics['green_precision']:.3f}, green recall "
            f"{final_test_metrics['green_recall']:.3f}."
        )
    lines = [
        "# Experiment 007: Next-Hour Candle-Color Classification",
        "",
        "## Data",
        "",
        f"- Rows: {data_audit['unique_timestamp_rows']:,}; eligible modeling rows: {len(model_frame):,}.",
        f"- Coverage: {data_audit['start']} through {data_audit['end']}.",
        f"- Missing hourly timestamps: {data_audit['missing_hour_timestamps']:,}.",
        f"- Invalid OHLCV rows: {data_audit['invalid_ohlcv_rows']:,}; candle-color/OHLC mismatches: {data_audit['candle_color_ohlc_mismatches']:,}.",
        "- Target: exact next-hour candle color; doji is red. Samples without the next exact hour are excluded.",
        "",
        "## Walk-Forward Validation",
        "",
        f"- Validation folds: {len(fold_definitions)}; each fold trains on earlier data only.",
        f"- Selected model by pooled validation macro F1 at 0.50: {selected_model}.",
        f"- At 0.50, selected model accuracy/macro F1/ROC-AUC: {selected_at_default['accuracy']:.3f}/{selected_at_default['macro_f1']:.3f}/{selected_at_default['roc_auc']:.3f}; majority baseline accuracy/macro F1: {majority['accuracy']:.3f}/{majority['macro_f1']:.3f}.",
        f"- Validation threshold selected by maximum green F1: {threshold:.2f}.",
        f"- At the selected threshold: {selected_metrics['predicted_green_rows']:,}/{selected_metrics['rows']:,} validation rows predicted green; green precision {selected_metrics['green_precision']:.3f}, green recall {selected_metrics['green_recall']:.3f}, macro F1 {selected_metrics['macro_f1']:.3f}.",
        "- Interpret the threshold alongside its prediction coverage: a threshold that predicts nearly every row green is not a selective operating point.",
        "- Threshold and model selection use validation predictions only.",
        "",
        "## Final Test Status",
        "",
        test_status,
        "",
        "## Conclusion",
        "",
        f"At the 0.50 cutoff, {selected_model} achieved {selected_at_default['accuracy']:.1%} accuracy and {selected_at_default['green_precision']:.1%} green precision, only modestly above the roughly 50% class baseline. The validation-selected {threshold:.2f} cutoff predicted green for {selected_metrics['predicted_green_rows']:,} of {selected_metrics['rows']:,} observations, so it does not provide a selective green signal.",
        "These results do not demonstrate a reliable trading edge. Because the same dataset was used in prior experiments, the reported validation is development evidence, not an independent confirmation of performance. Do not use this classifier as a standalone trading signal. This conclusion applies to this target, feature set, model, and dataset; it does not prove that classification can never be useful for another well-defined problem.",
        "",
        "This is a classification experiment, not evidence of profitability or readiness for live trading.",
    ]
    (REPORT_DIR / "experiment_007_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_experiment(config_path=None):
    config = load_experiment_config(config_path)
    validate_final_test_config(config)
    hourly, data_audit = load_hourly_dataset(DATA_PATH)
    model_frame, target_audit = build_model_frame(hourly)
    split_config = config["validation"]
    folds, test_start, test_end = build_walk_forward_folds(
        model_frame.index,
        min_train_months=split_config["min_train_months"],
        validation_months=split_config["validation_months"],
        test_months=split_config["reserved_test_months"],
    )

    prediction_frames = []
    fold_metric_rows = []
    regime_frames = []
    for fold in folds:
        validation_start = fold["validation_start"]
        validation_end = fold["validation_end_exclusive"]
        train_end_exclusive = validation_start - pd.Timedelta(hours=1)
        train = model_frame.loc[model_frame.index < train_end_exclusive]
        validation = model_frame.loc[
            (model_frame.index >= validation_start) & (model_frame.index < validation_end)
        ]
        if train["target"].nunique() < 2 or validation.empty:
            raise ValueError(f"Fold {fold['name']} lacks two-class training data or validation rows")
        volatility_cutoffs = train["return_volatility_24h"].quantile([1 / 3, 2 / 3]).to_numpy()
        validation_regime = pd.cut(
            validation["return_volatility_24h"],
            bins=[-np.inf, volatility_cutoffs[0], volatility_cutoffs[1], np.inf],
            labels=["low", "medium", "high"],
            include_lowest=True,
        )
        regime_frames.append(
            pd.DataFrame(
                {
                    "fold": fold["name"],
                    "timestamp": validation.index,
                    "volatility_regime": validation_regime.astype("string").to_numpy(),
                }
            )
        )

        baseline_probabilities = validation_baselines(train, validation)
        for baseline_name, probabilities in baseline_probabilities.items():
            prediction_frames.append(
                _prediction_rows(
                    fold["name"], baseline_name, validation.index, validation["target"], probabilities
                )
            )
        for model_name in config["models"]:
            calibrated_model = fit_calibrated_model(train, model_name)
            probabilities = calibrated_model.predict_proba(validation[FEATURE_COLUMNS])[:, 1]
            prediction_frames.append(
                _prediction_rows(
                    fold["name"], model_name, validation.index, validation["target"], probabilities
                )
            )

    predictions = pd.concat(prediction_frames, ignore_index=True)
    for (fold_name, model_name), group in predictions.groupby(["fold", "model"], sort=False):
        metrics = calculate_metrics(group["y_true"], group["p_green"])
        fold_metric_rows.append({"fold": fold_name, "model": model_name, **metrics})
    validation_metrics = pd.DataFrame(fold_metric_rows)

    pooled_rows = []
    for model_name, group in predictions.groupby("model", sort=False):
        metrics = calculate_metrics(group["y_true"], group["p_green"])
        pooled_rows.append({"fold": "pooled_validation", "model": model_name, **metrics})
    validation_metrics = pd.concat(
        [validation_metrics, pd.DataFrame(pooled_rows)], ignore_index=True
    )
    candidate_metrics = validation_metrics.loc[
        validation_metrics["fold"] == "pooled_validation"
    ].loc[lambda rows: rows["model"].isin(config["models"])]
    selected_model = candidate_metrics.sort_values(
        ["macro_f1", "green_precision", "model"], ascending=[False, False, True]
    ).iloc[0]["model"]
    selected_predictions = predictions.loc[predictions["model"] == selected_model]
    thresholds = np.arange(
        config["threshold_selection"]["min"],
        config["threshold_selection"]["max"] + config["threshold_selection"]["step"] / 2,
        config["threshold_selection"]["step"],
    )
    threshold_table = threshold_sensitivity(
        selected_predictions["y_true"].to_numpy(),
        selected_predictions["p_green"].to_numpy(),
        thresholds,
    )
    chosen_threshold = float(
        threshold_table.sort_values(
            ["green_f1", "green_precision", "threshold"], ascending=[False, False, False]
        ).iloc[0]["threshold"]
    )
    selected_validation_metrics = calculate_metrics(
        selected_predictions["y_true"], selected_predictions["p_green"], chosen_threshold
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    model_frame.rename_axis("datetime").reset_index().to_csv(
        ARTIFACT_DIR / "clean_labeled_dataset.csv", index=False
    )
    target_audit.reset_index().to_csv(ARTIFACT_DIR / "target_audit.csv", index=False)
    predictions.to_csv(ARTIFACT_DIR / "walk_forward_predictions.csv", index=False)
    validation_metrics.to_csv(REPORT_DIR / "validation_metrics.csv", index=False)
    threshold_table.to_csv(REPORT_DIR / "threshold_sensitivity.csv", index=False)
    calibration_columns = [
        "fold",
        "model",
        "brier_score",
        "log_loss",
        "ece_10",
    ]
    validation_metrics[calibration_columns].to_csv(
        REPORT_DIR / "calibration_metrics.csv", index=False
    )
    calibration_rows = []
    calibration_group = selected_predictions.copy()
    calibration_group["probability_bin"] = pd.cut(
        calibration_group["p_green"],
        bins=np.linspace(0.0, 1.0, 11),
        include_lowest=True,
        duplicates="drop",
    )
    for probability_bin, group in calibration_group.groupby("probability_bin", observed=True):
        calibration_rows.append(
            {
                "probability_bin": str(probability_bin),
                "rows": len(group),
                "mean_probability": float(group["p_green"].mean()),
                "observed_green_rate": float(group["y_true"].mean()),
            }
        )
    pd.DataFrame(calibration_rows).to_csv(REPORT_DIR / "calibration_curve.csv", index=False)

    monthly_rows = []
    selected_with_threshold = selected_predictions.copy()
    selected_with_threshold["month"] = pd.to_datetime(
        selected_with_threshold["timestamp"], utc=True
    ).dt.strftime("%Y-%m")
    for month, group in selected_with_threshold.groupby("month", sort=True):
        monthly_rows.append(
            {"month": month, **calculate_metrics(group["y_true"], group["p_green"], chosen_threshold)}
        )
    pd.DataFrame(monthly_rows).to_csv(REPORT_DIR / "monthly_metrics.csv", index=False)
    regime_predictions = selected_predictions.merge(
        pd.concat(regime_frames, ignore_index=True), on=["fold", "timestamp"], how="left"
    )
    regime_rows = []
    for regime, group in regime_predictions.groupby("volatility_regime", sort=True):
        regime_rows.append(
            {
                "volatility_regime": regime,
                **calculate_metrics(group["y_true"], group["p_green"], chosen_threshold),
            }
        )
    pd.DataFrame(regime_rows).to_csv(REPORT_DIR / "regime_metrics.csv", index=False)

    feature_audit = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "availability": [
                "current or earlier candle only; rolling windows shifted to exclude future data"
            ]
            * len(FEATURE_COLUMNS),
            "target_derived": [False] * len(FEATURE_COLUMNS),
            "uses_next_candle": [False] * len(FEATURE_COLUMNS),
        }
    )
    feature_audit.to_csv(ARTIFACT_DIR / "feature_leakage_audit.csv", index=False)

    final_test_metrics = None
    final_test_config = config["final_test"]
    final_test_enabled = bool(final_test_config["enabled"])
    if final_test_enabled:
        test_train_end_exclusive = test_start - pd.Timedelta(hours=1)
        final_train = model_frame.loc[model_frame.index < test_train_end_exclusive]
        final_test = model_frame.loc[
            (model_frame.index >= test_start) & (model_frame.index < test_end)
        ]
        if final_train["target"].nunique() < 2 or final_test.empty:
            raise ValueError("Final test requires two-class training data and non-empty test rows")
        final_model = fit_calibrated_model(final_train, selected_model)
        test_probabilities = final_model.predict_proba(final_test[FEATURE_COLUMNS])[:, 1]
        final_test_metrics = calculate_metrics(
            final_test["target"], test_probabilities, chosen_threshold
        )
        test_predictions = _prediction_rows(
            "final_test", selected_model, final_test.index, final_test["target"], test_probabilities
        )
        test_predictions["threshold"] = chosen_threshold
        test_predictions["prediction"] = (test_probabilities >= chosen_threshold).astype(int)
        test_predictions.to_csv(REPORT_DIR / "test_predictions.csv", index=False)
        pd.DataFrame([{"model": selected_model, **final_test_metrics}]).to_csv(
            REPORT_DIR / "test_metrics.csv", index=False
        )

    fold_frame = pd.DataFrame(
        [
            {
                "fold": fold["name"],
                "validation_start": fold["validation_start"].isoformat(),
                "validation_end_exclusive": fold["validation_end_exclusive"].isoformat(),
                "train_start": model_frame.index[model_frame.index < fold["validation_start"] - pd.Timedelta(hours=1)].min().isoformat(),
                "train_end_exclusive": (model_frame.index[model_frame.index < fold["validation_start"] - pd.Timedelta(hours=1)].max() + pd.Timedelta(hours=1)).isoformat(),
                "train_rows": int((model_frame.index < fold["validation_start"] - pd.Timedelta(hours=1)).sum()),
                "validation_rows": int(
                    (
                        (model_frame.index >= fold["validation_start"])
                        & (model_frame.index < fold["validation_end_exclusive"])
                    ).sum()
                ),
            }
            for fold in folds
        ]
    )
    fold_frame.to_csv(REPORT_DIR / "walk_forward_fold_definitions.csv", index=False)
    with (ARTIFACT_DIR / "data_quality_summary.json").open("w", encoding="utf-8") as summary_file:
        json.dump(data_audit, summary_file, indent=2)
    summary = {
        "experiment": "007",
        "target": "exact next-hour candle color; green=1, red=0, doji=red",
        "data_audit": data_audit,
        "candidate_rows": len(model_frame),
        "folds": [
            {
                "name": fold["name"],
                "validation_start": fold["validation_start"].isoformat(),
                "validation_end_exclusive": fold["validation_end_exclusive"].isoformat(),
            }
            for fold in folds
        ],
        "reserved_test_start": test_start.isoformat(),
        "reserved_test_end_exclusive": test_end.isoformat(),
        "final_test_evaluated": final_test_metrics is not None,
        "final_test_status": "evaluated_once" if final_test_metrics is not None else "not_independent_dataset_previously_exposed",
        "final_test_metrics": final_test_metrics,
        "selected_model": selected_model,
        "selected_threshold": chosen_threshold,
        "selected_validation_metrics": selected_validation_metrics,
    }
    with (ARTIFACT_DIR / "run_summary.json").open("w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=2)
    _write_validation_report(
        data_audit,
        model_frame,
        folds,
        validation_metrics,
        selected_model,
        chosen_threshold,
        selected_validation_metrics,
        final_test_metrics,
    )
    return summary


if __name__ == "__main__":
    run_experiment()