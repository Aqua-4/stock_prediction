import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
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
    (candidate for candidate in (Path.cwd(), *Path.cwd().parents)
     if (candidate / "data/raw/BTC_USDT.csv").exists()),
    None,
)
if PROJECT_ROOT is None:
    raise FileNotFoundError("Could not find project root")

DATA_PATH = PROJECT_ROOT / "data/raw/BTC_USDT.csv"
REPORT_DIR = PROJECT_ROOT / "quantitative_analysis/classification/reports/experiment_003"
ARTIFACT_DIR = PROJECT_ROOT / "quantitative_analysis/classification/artifacts/experiment_003"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

raw = pd.read_csv(DATA_PATH, parse_dates=["datetime"])
raw["datetime"] = pd.to_datetime(raw["datetime"], utc=True)
raw = raw.set_index("datetime").sort_index()
raw = raw[["open", "high", "low", "close", "volume"]].apply(pd.to_numeric, errors="coerce")
hourly = raw.asfreq("h")
ohlcv = ["open", "high", "low", "close", "volume"]
missing_current = hourly[ohlcv].isna().all(axis=1)
next_open = hourly["open"].shift(-1)
next_close = hourly["close"].shift(-1)
missing_next = ~missing_current & (next_open.isna() | next_close.isna())
doji_target = ~missing_current & ~missing_next & next_close.eq(next_open) & next_open.notna()

target = pd.Series(np.nan, index=hourly.index, name="target", dtype=float)
target.loc[next_close > next_open] = 1
target.loc[next_close < next_open] = 0

close_return = hourly["close"].pct_change(fill_method=None)
log_volume = np.log1p(hourly["volume"])
features = pd.DataFrame(index=hourly.index)
features["candle_return"] = close_return
features["body_pct"] = (hourly["close"] - hourly["open"] ) / hourly["open"]
features["range_pct"] = (hourly["high"] - hourly["low"] ) / hourly["open"]
features["upper_wick_pct"] = (hourly["high"] - hourly[["open", "close"]].max(axis=1)) / hourly["open"]
features["lower_wick_pct"] = (hourly[["open", "close"]].min(axis=1) - hourly["low"]) / hourly["open"]
features["log_volume"] = log_volume
features["log_volume_change"] = log_volume.diff()
features["current_candle_direction"] = np.sign(hourly["close"] - hourly["open"])
for lag in [1, 2, 3, 6, 12, 24]:
    features[f"return_lag_{lag}h"] = close_return.shift(lag)
features["return_volatility_24h"] = close_return.rolling(24, min_periods=24).std().shift(1)
features["return_volatility_72h"] = close_return.rolling(72, min_periods=72).std().shift(1)
features["log_volume_mean_24h"] = log_volume.rolling(24, min_periods=24).mean().shift(1)
features["log_volume_std_24h"] = log_volume.rolling(24, min_periods=24).std().shift(1)
features["volume_ratio_24h"] = log_volume / features["log_volume_mean_24h"]
features["volume_z_24h"] = (log_volume - features["log_volume_mean_24h"]) / features["log_volume_std_24h"].replace(0, np.nan)
features["volatility_ratio_24h_72h"] = features["return_volatility_24h"] / features["return_volatility_72h"].replace(0, np.nan)

base_features = [
    "candle_return", "body_pct", "range_pct", "upper_wick_pct", "lower_wick_pct",
    "log_volume", "log_volume_change", "current_candle_direction",
    "return_lag_1h", "return_lag_2h", "return_lag_3h", "return_lag_6h",
    "return_lag_12h", "return_lag_24h", "return_volatility_24h",
    "return_volatility_72h", "log_volume_mean_24h", "log_volume_std_24h",
]

eligible = ~(missing_current | missing_next | doji_target)
infinite_mask = np.isinf(features).any(axis=1)
retained = eligible & ~infinite_mask & features[base_features].notna().all(axis=1)
frame = features.join(target).loc[retained].copy()
frame["target"] = frame["target"].astype(int)

train_end = int(len(frame) * 0.70)
validation_end = int(len(frame) * 0.85)
train = frame.iloc[:train_end].copy()
validation = frame.iloc[train_end:validation_end].copy()
test = frame.iloc[validation_end:].copy()

candle_features = ["body_pct", "range_pct", "upper_wick_pct", "lower_wick_pct"]
momentum_features = ["candle_return", "return_lag_1h", "return_lag_2h", "return_lag_3h", "return_lag_6h", "return_lag_12h", "return_lag_24h"]
volatility_features = ["return_volatility_24h", "return_volatility_72h"]
volume_features = ["log_volume", "log_volume_change", "log_volume_mean_24h", "log_volume_std_24h"]

remove = lambda columns, excluded: [column for column in columns if column not in excluded]
experiment_features = {
    "E00-original": [column.replace("current_candle_direction", "current_candle_direction") for column in base_features],
    "E00-corrected": base_features,
    "E01": remove(base_features, ["body_pct"]),
    "E02": remove(base_features, ["candle_return"]),
    "E03": remove(base_features, ["current_candle_direction"]),
    "E04": remove(base_features, ["body_pct", "candle_return"]),
    "E05": remove(base_features, ["return_volatility_72h"]),
    "E06": remove(base_features, volume_features) + ["volume_ratio_24h", "volume_z_24h"],
    "E07": base_features + ["volatility_ratio_24h_72h"],
    "E08": momentum_features + candle_features,
    "E09": momentum_features + volatility_features,
}

# Match the original baseline on the corrected 18-feature run.
def make_hgb(columns):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", HistGradientBoostingClassifier(learning_rate=0.05, max_iter=100,
                                                   l2_regularization=1.0, random_state=42)),
    ])

def make_lr(columns):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000, solver="lbfgs", random_state=42)),
    ])

def probability_metrics(y_true, probabilities):
    predictions = (probabilities >= 0.5).astype(int)
    return {
        "accuracy": accuracy_score(y_true, predictions),
        "balanced_accuracy": balanced_accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "log_loss": log_loss(y_true, probabilities, labels=[0, 1]),
        "brier_score": brier_score_loss(y_true, probabilities),
    }

train_direction_original = train["current_candle_direction"].copy()
validation_direction_original = validation["current_candle_direction"].copy()

rows = []
fit_models = {}
for experiment, columns in experiment_features.items():
    X_train = train[columns].copy()
    X_validation = validation[columns].copy()
    y_train = train["target"]
    y_validation = validation["target"]

    if experiment == "E00-corrected":
        X_train["current_candle_direction"] = train_direction_original
        X_validation["current_candle_direction"] = validation_direction_original
    elif experiment == "E00-original":
        X_train["current_candle_direction"] = train_direction_original.replace({-1: 0})
        X_validation["current_candle_direction"] = validation_direction_original.replace({-1: 0})

    for model_name, factory in [("hist_gradient_boosting", make_hgb), ("logistic_regression", make_lr)]:
        pipeline = factory(columns)
        pipeline.fit(X_train, y_train)
        probabilities = pipeline.predict_proba(X_validation)[:, 1]
        metrics = probability_metrics(y_validation, probabilities)
        row = {"experiment": experiment, "model": model_name, "feature_count": len(columns), **metrics}
        rows.append(row)
        fit_models[(experiment, model_name)] = (pipeline, columns)

metrics = pd.DataFrame(rows)
metrics.to_csv(ARTIFACT_DIR / "validation_experiment_metrics.csv", index=False)
metrics.to_csv(REPORT_DIR / "validation_experiment_metrics.csv", index=False)

# Select only by validation HGB metrics, reporting accuracy and probability quality together.
ranking = metrics[(metrics["model"] == "hist_gradient_boosting")].copy()
ranking["rank_score"] = ranking["roc_auc"] - ranking["log_loss"] * 0.1
ranking = ranking.sort_values(["rank_score", "balanced_accuracy"], ascending=False)
ranking.to_csv(ARTIFACT_DIR / "validation_experiment_ranking.csv", index=False)

selected_experiment = ranking.iloc[0]["experiment"]
selected_columns = experiment_features[selected_experiment]
selected_pipeline, _ = fit_models[(selected_experiment, "hist_gradient_boosting")]

# Refit the selected validation winner on train + validation for one historical test report.
train_validation = pd.concat([train, validation])
X_train_validation = train_validation[selected_columns].copy()
X_test = test[selected_columns].copy()
if selected_experiment == "E00-corrected":
    X_train_validation["current_candle_direction"] = pd.concat([train_direction_original, validation_direction_original])
    X_test["current_candle_direction"] = test["current_candle_direction"]
elif selected_experiment == "E00-original":
    X_train_validation["current_candle_direction"] = pd.concat([train_direction_original, validation_direction_original]).replace({-1: 0})
    X_test["current_candle_direction"] = test["current_candle_direction"].replace({-1: 0})

final_pipeline = clone(selected_pipeline)
final_pipeline.fit(X_train_validation, train_validation["target"])
test_probabilities = final_pipeline.predict_proba(X_test)[:, 1]
test_metrics = probability_metrics(test["target"], test_probabilities)
with open(ARTIFACT_DIR / "selected_result.json", "w") as output:
    json.dump({
        "selected_experiment": selected_experiment,
        "selected_model": "hist_gradient_boosting",
        "selected_features": selected_columns,
        "validation_rows": len(validation),
        "historical_test_rows": len(test),
        "historical_test_metrics": test_metrics,
    }, output, indent=2)

# Permutation importance on validation only.
permutation = permutation_importance(selected_pipeline, validation[selected_columns], validation["target"],
                                     scoring="balanced_accuracy", n_repeats=30, random_state=42, n_jobs=-1)
permutation_table = pd.DataFrame({
    "feature": selected_columns,
    "importance_mean": permutation.importances_mean,
    "importance_std": permutation.importances_std,
}).sort_values("importance_mean", ascending=False)
permutation_table.to_csv(ARTIFACT_DIR / "validation_permutation_importance.csv", index=False)

# Reversal probabilities and block bootstrap confidence intervals.
conditional_rows = []
for split_name, split_frame in [("train", train), ("validation", validation)]:
    direction_series = split_frame["current_candle_direction"].replace({-1: "red", 0: "doji", 1: "green"})
    for direction in ["red", "green"]:
        subset = split_frame.loc[direction_series == direction]
        if len(subset):
            conditional_rows.append({
                "split": split_name,
                "current_candle": direction,
                "rows": len(subset),
                "green_next_probability": subset["target"].mean(),
            })
conditional = pd.DataFrame(conditional_rows)
conditional.to_csv(ARTIFACT_DIR / "reversal_conditionals.csv", index=False)

def block_bootstrap_difference(frame, block_size=24, repeats=1000, seed=42):
    rng = np.random.default_rng(seed)
    values = frame[["current_candle_direction", "target"]].copy()
    red = values["current_candle_direction"] == -1
    green = values["current_candle_direction"] == 1
    observed = values.loc[red, "target"].mean() - values.loc[green, "target"].mean()
    n = len(values)
    starts = np.arange(0, n, block_size)
    differences = []
    for _ in range(repeats):
        chosen = rng.choice(starts, size=math.ceil(n / block_size), replace=True)
        indices = np.concatenate([np.arange(start, min(start + block_size, n)) for start in chosen])[:n]
        sample = values.iloc[indices]
        sample_red = sample.loc[sample["current_candle_direction"] == -1, "target"]
        sample_green = sample.loc[sample["current_candle_direction"] == 1, "target"]
        if len(sample_red) and len(sample_green):
            differences.append(sample_red.mean() - sample_green.mean())
    return observed, np.quantile(differences, [0.025, 0.975])

observed, interval = block_bootstrap_difference(validation)
bootstrap = pd.DataFrame([{"difference_red_minus_green": observed, "ci_low": interval[0], "ci_high": interval[1], "block_size_hours": 24, "repeats": 1000}])
bootstrap.to_csv(ARTIFACT_DIR / "reversal_block_bootstrap.csv", index=False)

# Monthly reversal stability.
monthly_rows = []
for month, month_frame in validation.groupby(validation.index.to_period("M")):
    for direction, encoded in [("red", -1), ("green", 1)]:
        subset = month_frame.loc[month_frame["current_candle_direction"] == encoded]
        if len(subset):
            monthly_rows.append({"month": str(month), "current_candle": direction, "rows": len(subset),
                                 "green_next_probability": subset["target"].mean()})
pd.DataFrame(monthly_rows).to_csv(ARTIFACT_DIR / "reversal_by_month.csv", index=False)

# Monthly and volatility-regime reversal stability.
volatility = validation["return_volatility_24h"]
regime = pd.qcut(volatility, q=3, labels=["low", "medium", "high"])
regime_rows = []
for name in ["low", "medium", "high"]:
    subset = validation.loc[regime == name]
    for direction, encoded in [("red", -1), ("green", 1)]:
        direction_subset = subset.loc[subset["current_candle_direction"] == encoded]
        if len(direction_subset):
            regime_rows.append({"volatility_regime": name, "current_candle": direction,
                                "rows": len(direction_subset),
                                "green_next_probability": direction_subset["target"].mean()})
pd.DataFrame(regime_rows).to_csv(ARTIFACT_DIR / "reversal_by_volatility_regime.csv", index=False)

# PSI and distributions for drift-investigation artifacts.
def psi(reference, current, bins=10):
    finite = np.asarray(reference.dropna(), dtype=float)
    finite = finite[np.isfinite(finite)]
    edges = np.unique(np.quantile(finite, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    r = np.histogram(finite, bins=edges)[0].astype(float) + 1.0
    c = np.histogram(np.asarray(current.dropna(), dtype=float), bins=edges)[0].astype(float) + 1.0
    r /= r.sum()
    c /= c.sum()
    return float(np.sum((r - c) * np.log(r / c)))

psi_rows = []
distribution_rows = []
for feature in base_features:
    train_vs_validation = psi(train[feature], validation[feature])
    train_vs_test = psi(train[feature], test[feature])
    psi_rows.append({"feature": feature, "train_vs_validation_psi": train_vs_validation,
                     "train_vs_test_psi": train_vs_test})
    for split_name, split_frame in [("train", train), ("validation", validation), ("test", test)]:
        values = split_frame[feature].replace([np.inf, -np.inf], np.nan).dropna()
        distribution_rows.append({"feature": feature, "split": split_name, "count": len(values),
                                  "mean": values.mean(), "std": values.std(), "p10": values.quantile(0.10),
                                  "p25": values.quantile(0.25), "median": values.median(),
                                  "p75": values.quantile(0.75), "p90": values.quantile(0.90)})
psi_table = pd.DataFrame(psi_rows).sort_values("train_vs_test_psi", ascending=False)
distributions = pd.DataFrame(distribution_rows)
psi_table.to_csv(ARTIFACT_DIR / "drift_psi.csv", index=False)
distributions.to_csv(ARTIFACT_DIR / "drift_distributions.csv", index=False)

figure, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.ravel()
for axis, feature in zip(axes, psi_table.head(5)["feature"]):
    for split_name, split_frame in [("train", train), ("validation", validation), ("test", test)]:
        values = split_frame[feature].replace([np.inf, -np.inf], np.nan)
        values = values[np.isfinite(values)].clip(lower=values.quantile(0.01), upper=values.quantile(0.99))
        axis.hist(values, bins=40, density=True, alpha=0.45, label=split_name)
    axis.set_title(feature)
    axis.legend(fontsize=8)
figure.tight_layout()
figure.savefig(ARTIFACT_DIR / "top_drift_histograms.png", dpi=150)
plt.close(figure)

summary = {
    "experiment": "Experiment 003",
    "instrument": "BTC/USDT",
    "target": "next candle green/red",
    "train_rows": len(train),
    "validation_rows": len(validation),
    "historical_test_rows": len(test),
    "train_dates": [str(train.index.min()), str(train.index.max())],
    "validation_dates": [str(validation.index.min()), str(validation.index.max())],
    "test_dates": [str(test.index.min()), str(test.index.max())],
    "selected_experiment": selected_experiment,
    "selected_features": selected_columns,
    "reversal_red_minus_green_validation": float(conditional.loc[(conditional["split"] == "validation") & (conditional["current_candle"] == "red"), "green_next_probability"].iloc[0] - conditional.loc[(conditional["split"] == "validation") & (conditional["current_candle"] == "green"), "green_next_probability"].iloc[0]),
    "reversal_block_bootstrap_ci": interval.tolist(),
    "top_drift_features_vs_test": psi_table.head(5)["feature"].tolist(),
}
with open(REPORT_DIR / "experiment_003_summary.json", "w") as output:
    json.dump(summary, output, indent=2)

print(json.dumps(summary, indent=2))
