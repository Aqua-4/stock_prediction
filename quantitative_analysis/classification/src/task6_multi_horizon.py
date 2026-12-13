import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from quantitative_analysis.classification.src import task4_temporal_robustness as experiment4


PROJECT_ROOT = experiment4.PROJECT_ROOT
CONFIG_PATH = PROJECT_ROOT / "quantitative_analysis/classification/experiment_006_config.yaml"
REPORT_DIR = PROJECT_ROOT / "quantitative_analysis/classification/reports/experiment_006"
ARTIFACT_DIR = PROJECT_ROOT / "quantitative_analysis/classification/artifacts/experiment_006"
HORIZONS = (1, 3, 6, 12, 24)
METRIC_NAMES = (
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "log_loss",
    "brier_score",
    "ece_10",
    "positive_class_prevalence",
    "majority_class_baseline_accuracy",
)
AUDIT_COLUMNS = (
    "timestamp",
    "horizon_hours",
    "entry_timestamp",
    "exit_timestamp",
    "entry_open",
    "exit_close",
    "target_return",
    "label",
    "exclusion_reason",
)


def build_horizon_targets(ohlcv, horizons=HORIZONS, candidate_timestamps=None):
    if not isinstance(ohlcv.index, pd.DatetimeIndex):
        raise TypeError("ohlcv must have a DatetimeIndex")
    if not ohlcv.index.is_unique:
        raise ValueError("ohlcv timestamps must be unique")
    if not ohlcv.index.is_monotonic_increasing:
        raise ValueError("ohlcv timestamps must be sorted")

    missing_columns = set(experiment4.OHLCV_COLUMNS) - set(ohlcv.columns)
    if missing_columns:
        raise ValueError(f"Missing OHLCV columns: {sorted(missing_columns)}")

    horizons = tuple(int(horizon) for horizon in horizons)
    if not horizons or any(horizon <= 0 for horizon in horizons):
        raise ValueError("horizons must contain positive integers")
    candidates = pd.DatetimeIndex(
        ohlcv.index if candidate_timestamps is None else candidate_timestamps
    )
    if not candidates.is_unique:
        raise ValueError("candidate timestamps must be unique")

    rows = []
    for timestamp in candidates:
        for horizon in horizons:
            entry_timestamp = timestamp + pd.Timedelta(hours=1)
            exit_timestamp = timestamp + pd.Timedelta(hours=horizon)
            entry_open = np.nan
            exit_close = np.nan
            target_return = np.nan
            label = pd.NA

            if _missing_candle(ohlcv, timestamp):
                reason = "missing_current_candle"
            elif _missing_candle(ohlcv, entry_timestamp):
                reason = "missing_entry_candle"
            else:
                entry_open = pd.to_numeric(
                    pd.Series([ohlcv.at[entry_timestamp, "open"]]), errors="coerce"
                ).iloc[0]
                if not np.isfinite(entry_open) or entry_open <= 0:
                    reason = "invalid_entry_price"
                elif _missing_candle(ohlcv, exit_timestamp):
                    reason = "missing_exit_candle"
                else:
                    exit_close = pd.to_numeric(
                        pd.Series([ohlcv.at[exit_timestamp, "close"]]), errors="coerce"
                    ).iloc[0]
                    if not np.isfinite(exit_close) or exit_close <= 0:
                        reason = "invalid_exit_price"
                    else:
                        target_return = (exit_close - entry_open) / entry_open
                        if not np.isfinite(target_return):
                            target_return = np.nan
                            reason = "invalid_exit_price"
                        elif target_return == 0:
                            reason = "zero_return"
                        else:
                            label = int(target_return > 0)
                            reason = "valid"

            rows.append(
                {
                    "timestamp": timestamp,
                    "horizon_hours": horizon,
                    "entry_timestamp": entry_timestamp,
                    "exit_timestamp": exit_timestamp,
                    "entry_open": entry_open,
                    "exit_close": exit_close,
                    "target_return": target_return,
                    "label": label,
                    "exclusion_reason": reason,
                }
            )

    audit = pd.DataFrame.from_records(rows, columns=AUDIT_COLUMNS)
    wide = pd.DataFrame(index=candidates)
    wide.index.name = "timestamp"
    for horizon in horizons:
        horizon_rows = audit.loc[audit["horizon_hours"] == horizon].set_index("timestamp")
        wide[f"return_{horizon}h"] = horizon_rows["target_return"].reindex(candidates)
        wide[f"target_{horizon}h"] = pd.array(
            horizon_rows["label"].reindex(candidates), dtype="Int64"
        )
        wide[f"exclusion_reason_{horizon}h"] = horizon_rows[
            "exclusion_reason"
        ].reindex(candidates)
    return wide, audit


def _missing_candle(ohlcv, timestamp):
    if timestamp not in ohlcv.index:
        return True
    return bool(ohlcv.loc[timestamp, experiment4.OHLCV_COLUMNS].isna().all())


def purge_training_samples(train_timestamps, validation_start, horizon_hours):
    timestamps = pd.DatetimeIndex(train_timestamps)
    horizon = int(horizon_hours)
    if horizon <= 0:
        raise ValueError("horizon_hours must be positive")
    validation_start = pd.Timestamp(validation_start)
    target_end = timestamps + pd.Timedelta(hours=horizon)
    return timestamps[target_end < validation_start]


def calculate_horizon_metrics(y_true, probabilities):
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    if y_true.size == 0:
        raise ValueError("metrics require at least one observation")
    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("labels must be binary values 0 or 1")
    if probabilities.shape != y_true.shape:
        raise ValueError("probabilities must have the same shape as labels")
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("probabilities must be finite values in [0, 1]")

    if np.unique(y_true).size == 2:
        metrics = experiment4.calculate_metrics(y_true, probabilities)
    else:
        predictions = (probabilities >= 0.5).astype(int)
        metrics = {
            "accuracy": float(experiment4.accuracy_score(y_true, predictions)),
            "balanced_accuracy": np.nan,
            "precision": float(experiment4.precision_score(y_true, predictions, zero_division=0)),
            "recall": float(experiment4.recall_score(y_true, predictions, zero_division=0)),
            "f1": float(experiment4.f1_score(y_true, predictions, zero_division=0)),
            "roc_auc": np.nan,
            "log_loss": float(experiment4.log_loss(y_true, probabilities, labels=[0, 1])),
            "brier_score": float(experiment4.brier_score_loss(y_true, probabilities)),
            "ece_10": experiment4.expected_calibration_error(y_true, probabilities),
        }
    prevalence = float(y_true.mean())
    metrics["positive_class_prevalence"] = prevalence
    metrics["majority_class_baseline_accuracy"] = max(prevalence, 1 - prevalence)
    return metrics


def _resolve_features(model_config):
    source = model_config["feature_source"]
    if source == "BASE_FEATURES":
        features = list(experiment4.BASE_FEATURES)
    elif source == "E08_FEATURES":
        features = list(experiment4.E08_FEATURES)
    else:
        raise ValueError(f"Unsupported feature source: {source}")
    for feature in model_config.get("excluded_features", []):
        if feature not in features:
            raise ValueError(f"Cannot exclude unknown feature {feature!r} from {source}")
        features.remove(feature)
    return features


def load_experiment_config(path=CONFIG_PATH):
    with Path(path).open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    if config["horizons_hours"] != list(HORIZONS):
        raise ValueError("Experiment 006 must evaluate exactly the five configured horizons")
    expected_folds = [
        {"name": name, "validation_start": start, "validation_end_exclusive": end}
        for name, start, end in experiment4.FOLDS
    ]
    if config["folds"] != expected_folds:
        raise ValueError("Experiment 006 folds must match Experiment 004")

    models = config["models"]
    expected_models = ("E00-HGB", "E08-B-HGB")
    if tuple(model["id"] for model in models) != expected_models:
        raise ValueError("Experiment 006 must evaluate exactly E00-HGB and E08-B-HGB")
    for model in models:
        features = _resolve_features(model)
        if model["model"] != "hist_gradient_boosting":
            raise ValueError("Experiment 006 uses the fixed HGB model only")
        if len(features) != model["feature_count"]:
            raise ValueError(f"Feature count mismatch for {model['id']}")
    return config


def _metric_row(y_true, probabilities):
    return calculate_horizon_metrics(y_true, probabilities)


def _calibration_values(y_true, probabilities):
    metrics = _metric_row(y_true, probabilities)
    return {
        "log_loss": metrics["log_loss"],
        "brier_score": metrics["brier_score"],
        "ece_10": metrics["ece_10"],
        "mean_predicted_probability": float(np.mean(probabilities)),
        "positive_class_prevalence": metrics["positive_class_prevalence"],
    }


def fit_fold_model(train_features, train_labels, validation_features, model):
    pipeline = experiment4.make_pipeline(model["model"])
    pipeline.fit(train_features[model["features"]], train_labels)
    return pipeline.predict_proba(validation_features[model["features"]])[:, 1]


def _write_table(name, table):
    table.to_csv(REPORT_DIR / name, index=False)
    table.to_csv(ARTIFACT_DIR / name, index=False)


def _build_report(horizon_summary, fold_metrics, audit):
    lines = [
        "# Experiment 006: Multi-Horizon Direction Classification",
        "",
        "## Protocol",
        "",
        "BTC/USDT hourly features at candle close are evaluated against the executable holding-period return from the next candle open to the exact future candle close. Five fixed horizons and two fixed HGB feature configurations are evaluated on the four chronological Experiment 004 folds. There is no model or threshold tuning and no execution simulation.",
        "",
        "Targets use exact UTC timestamps; absent entry or exit candles are excluded rather than replaced by later rows. Training samples are retained only when their target end timestamp is strictly before validation begins. Preprocessing is fitted within each fold on training observations only.",
        "",
        "The report treats the historical folds as development-validation results, not a pristine final holdout. Experiment 005's 2024–2026 data is not presented as untouched confirmation.",
        "",
        f"Candidate timestamp/horizon records in the audit: {len(audit):,}. Valid targets: {(audit['exclusion_reason'] == 'valid').sum():,}; excluded targets: {(audit['exclusion_reason'] != 'valid').sum():,}.",
        "",
        "## Pooled Out-Of-Fold Results",
        "",
        "| Model | Horizon | Rows | Pooled accuracy | Majority baseline | Pooled balanced accuracy | Fold-mean balanced accuracy | Pooled ROC-AUC | Fold-mean ROC-AUC | Pooled log loss | Pooled Brier |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in horizon_summary.to_dict(orient="records"):
        lines.append(
            f"| {row['model_id']} | {row['horizon_hours']}h | {row['pooled_rows']} | "
            f"{row['pooled_accuracy']:.4f} | {row['pooled_majority_class_baseline_accuracy']:.4f} | "
            f"{row['pooled_balanced_accuracy']:.4f} | {row['unweighted_fold_mean_balanced_accuracy']:.4f} | "
            f"{row['pooled_roc_auc']:.4f} | {row['unweighted_fold_mean_roc_auc']:.4f} | "
            f"{row['pooled_log_loss']:.4f} | {row['pooled_brier_score']:.4f} |"
        )
    lines.extend(
        [
            "Pooled out-of-fold metrics are calculated over all validation predictions; fold means give equal weight to each fold and are reported separately. Fold-level metrics, purge counts, date ranges, class prevalence, and majority-class baselines are in `fold_metrics.csv`.",
            "",
            "## Conclusions",
            "",
        ]
    )
    one_hour = horizon_summary.loc[horizon_summary["horizon_hours"] == 1].set_index("model_id")
    twenty_four_hour = horizon_summary.loc[
        horizon_summary["horizon_hours"] == 24
    ].set_index("model_id")
    for model_id in one_hour.index:
        first = one_hour.loc[model_id]
        last = twenty_four_hour.loc[model_id]
        model_folds = fold_metrics.loc[
            (fold_metrics["model_id"] == model_id)
            & (fold_metrics["horizon_hours"] == 24)
        ]
        fold_low = model_folds["balanced_accuracy"].min()
        fold_high = model_folds["balanced_accuracy"].max()
        lines.append(
            f"{model_id}: pooled balanced accuracy changes from {first['pooled_balanced_accuracy']:.4f} "
            f"at 1h to {last['pooled_balanced_accuracy']:.4f} at 24h; pooled ROC-AUC changes "
            f"from {first['pooled_roc_auc']:.4f} to {last['pooled_roc_auc']:.4f}. The 24h "
            f"fold balanced-accuracy range is {fold_low:.4f}-{fold_high:.4f}."
        )
    last_baseline = twenty_four_hour["pooled_majority_class_baseline_accuracy"].iloc[0]
    last_accuracy = twenty_four_hour["pooled_accuracy"]
    lines.extend(
        [
            "",
            f"At 24h, the majority-class accuracy baseline is {last_baseline:.4f}; model pooled accuracies are "
            + ", ".join(
                f"{model_id} {value:.4f}"
                for model_id, value in last_accuracy.items()
            )
            + ". Neither model shows stronger pooled discrimination at 24h than at 1h, so this run does not support the hypothesis that longer horizons improve the directional signal. The 12h and 24h metrics are near chance and should not be read as evidence of useful predictive power.",
            "",
            "",
            "## Calibration and Regimes",
            "",
            "Log loss, Brier score, and 10-bin expected calibration error are reported by fold and on pooled out-of-fold predictions. Low, medium, and high volatility cutoffs are estimated from each fold's purged training sample and applied to that fold's validation data. See `calibration_metrics.csv` and `regime_metrics.csv`.",
            "",
            "## Limitations",
            "",
            "Longer horizons change both class prevalence and return distributions; raw accuracy is not sufficient for cross-horizon comparison. Results should be judged by balanced accuracy, ROC-AUC, probability quality, baseline comparison, and consistency across folds. Directional classification does not establish profitability and excludes fees, slippage, position sizing, and execution effects.",
            "",
            "The audit includes all candidate timestamps and horizons with an explicit target return, label, and exclusion reason. Training sample counts before and after horizon-aware purging are recorded for each fold and horizon.",
            "",
            f"Fold-level metric rows: {len(fold_metrics):,}.",
        ]
    )
    return "\n".join(lines) + "\n"


def run_experiment(data_path=experiment4.DATA_PATH, config_path=CONFIG_PATH):
    config = load_experiment_config(config_path)
    hourly = experiment4.load_hourly_ohlcv(data_path)
    features_frame = experiment4.build_feature_frame(hourly)
    targets, audit = build_horizon_targets(
        hourly,
        horizons=config["horizons_hours"],
        candidate_timestamps=features_frame.index,
    )

    model_specs = [
        {
            **model,
            "features": _resolve_features(model),
        }
        for model in config["models"]
    ]
    fold_metric_rows = []
    regime_rows = []
    calibration_rows = []
    prediction_frames = []

    for fold in config["folds"]:
        fold_name = fold["name"]
        validation_start = pd.Timestamp(fold["validation_start"], tz="UTC")
        validation_end = pd.Timestamp(fold["validation_end_exclusive"], tz="UTC")

        for horizon in config["horizons_hours"]:
            target_column = f"target_{horizon}h"
            labels = targets[target_column]
            train_candidate_index = features_frame.index[
                (features_frame.index < validation_start)
                & labels.notna().to_numpy()
            ]
            train_index = purge_training_samples(
                train_candidate_index,
                validation_start=validation_start,
                horizon_hours=horizon,
            )
            validation_index = features_frame.index[
                (features_frame.index >= validation_start)
                & (features_frame.index < validation_end)
                & labels.notna().to_numpy()
            ]
            if train_index.empty or validation_index.empty:
                raise ValueError(f"Empty train or validation set for {fold_name}, {horizon}h")
            if not (train_index + pd.Timedelta(hours=horizon) < validation_start).all():
                raise AssertionError(f"Purging failed for {fold_name}, {horizon}h")
            if train_index.max() >= validation_index.min():
                raise AssertionError(f"Chronological split failed for {fold_name}, {horizon}h")

            train_features = features_frame.loc[train_index]
            train_labels = labels.loc[train_index].astype(int)
            validation_features = features_frame.loc[validation_index]
            validation_labels = labels.loc[validation_index].astype(int)
            volatility_cutoffs = train_features["return_volatility_24h"].quantile(
                [1 / 3, 2 / 3]
            ).to_numpy()
            validation_regimes = pd.cut(
                validation_features["return_volatility_24h"],
                bins=[-np.inf, volatility_cutoffs[0], volatility_cutoffs[1], np.inf],
                labels=["low", "medium", "high"],
                include_lowest=True,
            )

            for model in model_specs:
                probabilities = fit_fold_model(
                    train_features,
                    train_labels,
                    validation_features,
                    model,
                )
                metrics = _metric_row(validation_labels, probabilities)
                fold_metric_rows.append(
                    {
                        "fold": fold_name,
                        "model_id": model["id"],
                        "configuration": model["source_configuration"],
                        "model": model["model"],
                        "horizon_hours": horizon,
                        "feature_count": len(model["features"]),
                        "pre_purge_train_rows": len(train_candidate_index),
                        "post_purge_train_rows": len(train_index),
                        "validation_rows": len(validation_index),
                        "train_start": train_index.min(),
                        "train_end": train_index.max(),
                        "validation_start": validation_index.min(),
                        "validation_end": validation_index.max(),
                        "training_volatility_cutoff_low": volatility_cutoffs[0],
                        "training_volatility_cutoff_high": volatility_cutoffs[1],
                        **metrics,
                    }
                )
                calibration_rows.append(
                    {
                        "evaluation_scope": "fold",
                        "fold": fold_name,
                        "model_id": model["id"],
                        "horizon_hours": horizon,
                        "rows": len(validation_index),
                        **_calibration_values(validation_labels, probabilities),
                    }
                )
                prediction_frames.append(
                    pd.DataFrame(
                        {
                            "timestamp": validation_index,
                            "fold": fold_name,
                            "model_id": model["id"],
                            "configuration": model["source_configuration"],
                            "horizon_hours": horizon,
                            "y_true": validation_labels.to_numpy(),
                            "probability_positive": probabilities,
                        }
                    )
                )

                for regime in ("low", "medium", "high"):
                    mask = np.asarray(validation_regimes == regime)
                    regime_labels = validation_labels.to_numpy()[mask]
                    regime_probabilities = probabilities[mask]
                    regime_metrics = (
                        _metric_row(regime_labels, regime_probabilities)
                        if mask.any()
                        else {name: np.nan for name in METRIC_NAMES}
                    )
                    regime_rows.append(
                        {
                            "fold": fold_name,
                            "model_id": model["id"],
                            "configuration": model["source_configuration"],
                            "horizon_hours": horizon,
                            "volatility_regime": regime,
                            "rows": int(mask.sum()),
                            "training_volatility_cutoff_low": volatility_cutoffs[0],
                            "training_volatility_cutoff_high": volatility_cutoffs[1],
                            **regime_metrics,
                        }
                    )

    predictions = pd.concat(prediction_frames, ignore_index=True)
    fold_metrics = pd.DataFrame(fold_metric_rows)
    horizon_summary_rows = []
    for (model_id, horizon), group in predictions.groupby(
        ["model_id", "horizon_hours"], sort=False
    ):
        pooled = _metric_row(group["y_true"], group["probability_positive"])
        fold_group = fold_metrics.loc[
            (fold_metrics["model_id"] == model_id)
            & (fold_metrics["horizon_hours"] == horizon)
        ]
        summary = {
            "model_id": model_id,
            "horizon_hours": horizon,
            "pooled_rows": len(group),
            "folds": len(fold_group),
        }
        for name in METRIC_NAMES:
            summary[f"pooled_{name}"] = pooled[name]
            summary[f"unweighted_fold_mean_{name}"] = fold_group[name].mean()
            summary[f"fold_min_{name}"] = fold_group[name].min()
            summary[f"fold_max_{name}"] = fold_group[name].max()
        horizon_summary_rows.append(summary)
        calibration_rows.append(
            {
                "evaluation_scope": "pooled_oof",
                "fold": "all",
                "model_id": model_id,
                "horizon_hours": horizon,
                "rows": len(group),
                **_calibration_values(group["y_true"], group["probability_positive"]),
            }
        )

    horizon_summary = pd.DataFrame(horizon_summary_rows)
    regime_metrics = pd.DataFrame(regime_rows)
    calibration_metrics = pd.DataFrame(calibration_rows)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    _write_table("horizon_target_audit.csv", audit)
    _write_table("fold_metrics.csv", fold_metrics)
    _write_table("horizon_summary.csv", horizon_summary)
    _write_table("regime_metrics.csv", regime_metrics)
    _write_table("calibration_metrics.csv", calibration_metrics)
    (REPORT_DIR / "experiment_006_report.md").write_text(
        _build_report(horizon_summary, fold_metrics, audit), encoding="utf-8"
    )
    summary = {
        "experiment": "006",
        "horizons_hours": list(config["horizons_hours"]),
        "models": [model["id"] for model in config["models"]],
        "candidate_target_rows": int(len(audit)),
        "valid_target_rows": int((audit["exclusion_reason"] == "valid").sum()),
        "excluded_target_rows": int((audit["exclusion_reason"] != "valid").sum()),
        "fold_metric_rows": int(len(fold_metrics)),
        "result": "development_validation",
    }
    (ARTIFACT_DIR / "experiment_006_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return {
        "audit": audit,
        "fold_metrics": fold_metrics,
        "horizon_summary": horizon_summary,
        "regime_metrics": regime_metrics,
        "calibration_metrics": calibration_metrics,
        "summary": summary,
    }


if __name__ == "__main__":
    run_experiment()