import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

PROJECT_ROOT = next(
    (candidate for candidate in (Path.cwd(), *Path.cwd().parents)
     if (candidate / "data/raw/BTC_USDT.csv").exists()),
    None,
)
if PROJECT_ROOT is None:
    raise FileNotFoundError("Could not find project root")

DATA_PATH = PROJECT_ROOT / "data/raw/BTC_USDT.csv"
ARTIFACT_DIR = PROJECT_ROOT / "quantitative_analysis/classification/artifacts"
REPORT_DIR = PROJECT_ROOT / "quantitative_analysis/classification/reports/experiment_002/task2"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

raw = pd.read_csv(DATA_PATH, parse_dates=["datetime"])
raw["datetime"] = pd.to_datetime(raw["datetime"], utc=True)
raw = raw.set_index("datetime").sort_index()
raw = raw[["open", "high", "low", "close", "volume"]]
raw = raw.apply(pd.to_numeric, errors="coerce")

hourly = raw.asfreq("h")
ohlcv = ["open", "high", "low", "close", "volume"]
missing_current = hourly[ohlcv].isna().all(axis=1)

next_open = hourly["open"].shift(-1)
next_close = hourly["close"].shift(-1)
missing_next = ~missing_current & (next_open.isna() | next_close.isna())
doji_target = (~missing_current & ~missing_next & next_close.eq(next_open) & next_open.notna())

target = pd.Series(np.nan, index=hourly.index, name="target", dtype=float)
target.loc[next_close > next_open] = 1
target.loc[next_close < next_open] = 0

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
feature_columns = features.columns.tolist()

eligible = ~(missing_current | missing_next | doji_target)
feature_inf = np.isinf(features[feature_columns])
feature_inf_mask = feature_inf.any(axis=1)
infinite_values = eligible & feature_inf_mask
feature_warmup = eligible & ~infinite_values & features[feature_columns].isna().any(axis=1)
retained_mask = eligible & ~infinite_values & ~feature_warmup & features[feature_columns].notna().all(axis=1)

frame = features.join(target).loc[retained_mask].copy()
frame["target"] = frame["target"].astype(int)
train_end = int(len(frame) * 0.70)
validation_end = int(len(frame) * 0.85)
train_frame = frame.iloc[:train_end].copy()
validation_frame = frame.iloc[train_end:validation_end].copy()
test_frame = frame.iloc[validation_end:].copy()

exclusion_audit = pd.DataFrame([
    {"disposition": "missing_current_candle_ohlcv", "rows": int(missing_current.sum())},
    {"disposition": "missing_next_candle", "rows": int(missing_next.sum())},
    {"disposition": "doji_target", "rows": int(doji_target.sum())},
    {"disposition": "infinite_feature_values", "rows": int((feature_inf_mask & eligible).sum())},
    {"disposition": "feature_warmup_or_missing_feature", "rows": int(feature_warmup.sum())},
    {"disposition": "retained_model_rows", "rows": int(retained_mask.sum())},
])
exclusion_audit["cumulative_rows"] = exclusion_audit["rows"].cumsum()
exclusion_audit.to_csv(REPORT_DIR / "exclusion_audit.csv", index=False)

category_counts = exclusion_audit.set_index("disposition")["rows"]
if int(category_counts.sum()) != len(hourly):
    raise RuntimeError("Exclusion categories do not account for every hourly row")

correlation = frame[feature_columns].corr(method="pearson")
correlation.to_csv(REPORT_DIR / "feature_correlation_matrix.csv")

def psi(reference, current, bins=10):
    finite = np.asarray(reference.dropna(), dtype=float)
    finite = finite[np.isfinite(finite)]
    if len(finite) == 0:
        return np.nan
    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(finite, quantiles))
    if len(edges) < 2:
        return 0.0
    r = np.histogram(finite, bins=edges)[0].astype(float) + 1.0
    c = np.histogram(np.asarray(current.dropna(), dtype=float), bins=edges)[0].astype(float) + 1.0
    r /= r.sum()
    c /= c.sum()
    return float(np.sum((r - c) * np.log(r / c)))

psi_rows = []
for feature in feature_columns:
    psi_rows.append({
        "feature": feature,
        "train_vs_validation_psi": psi(train_frame[feature], validation_frame[feature]),
        "train_vs_test_psi": psi(train_frame[feature], test_frame[feature]),
    })
psi_table = pd.DataFrame(psi_rows).sort_values("train_vs_test_psi", ascending=False)
psi_table.to_csv(REPORT_DIR / "feature_psi.csv", index=False)

distribution_rows = []
for feature in feature_columns:
    for split_name, split_frame in [("train", train_frame), ("validation", validation_frame), ("test", test_frame)]:
        values = split_frame[feature].replace([np.inf, -np.inf], np.nan).dropna()
        distribution_rows.append({
            "feature": feature,
            "split": split_name,
            "count": int(values.count()),
            "mean": float(values.mean()),
            "std": float(values.std()),
            "min": float(values.min()),
            "p05": float(values.quantile(0.05)),
            "p25": float(values.quantile(0.25)),
            "median": float(values.median()),
            "p75": float(values.quantile(0.75)),
            "p95": float(values.quantile(0.95)),
            "max": float(values.max()),
        })
distributions = pd.DataFrame(distribution_rows)
distributions.to_csv(REPORT_DIR / "train_validation_test_distributions.csv", index=False)

conditional_rows = []
for split_name, split_frame in [("train", train_frame), ("validation", validation_frame)]:
    grouped = split_frame.assign(
        current_direction=split_frame["current_candle_direction"].replace({-1: "red", 0: "doji", 1: "green"})
    ).groupby("current_direction", observed=False)
    for direction, direction_frame in grouped:
        conditional_rows.append({
            "split": split_name,
            "current_candle": direction,
            "rows": len(direction_frame),
            "green_next_probability": float(direction_frame["target"].mean()),
        })
conditional = pd.DataFrame(conditional_rows)
conditional.to_csv(REPORT_DIR / "current_vs_next_candle_direction.csv", index=False)

conditional_target_rows = []
for split_name, split_frame in [("train", train_frame), ("validation", validation_frame), ("test", test_frame)]:
    for feature in feature_columns:
        subset = split_frame[[feature, "target"]].replace([np.inf, -np.inf], np.nan).dropna()
        for target_value in [0, 1]:
            values = subset.loc[subset["target"] == target_value, feature]
            conditional_target_rows.append({
                "split": split_name,
                "feature": feature,
                "target": target_value,
                "count": int(values.count()),
                "mean": float(values.mean()),
                "std": float(values.std()),
                "median": float(values.median()),
            })
conditional_targets = pd.DataFrame(conditional_target_rows)
conditional_targets.to_csv(REPORT_DIR / "feature_target_conditionals.csv", index=False)

bundle = joblib.load(ARTIFACT_DIR / "selected_pipeline.joblib")
model = bundle["pipeline"] if isinstance(bundle, dict) and "pipeline" in bundle else bundle
X_test = test_frame[feature_columns]
y_test = test_frame["target"]
permutation = permutation_importance(model, X_test, y_test, scoring="balanced_accuracy", n_repeats=30, random_state=42, n_jobs=-1)
permutation_table = pd.DataFrame({
    "feature": feature_columns,
    "importance_mean": permutation.importances_mean,
    "importance_std": permutation.importances_std,
}).sort_values("importance_mean", ascending=False)
permutation_table.to_csv(REPORT_DIR / "permutation_importance.csv", index=False)

summary = {
    "feature_scope": "model_feature_matrix",
    "feature_count": len(feature_columns),
    "model_rows": len(frame),
    "train_rows": len(train_frame),
    "validation_rows": len(validation_frame),
    "test_rows": len(test_frame),
    "exclusion_audit": category_counts.to_dict(),
    "high_psi_features_vs_test": psi_table.loc[psi_table["train_vs_test_psi"] >= 0.25, "feature"].tolist(),
    "current_direction_encoding": {"green": 1, "doji": 0, "red": -1},
}
with open(REPORT_DIR / "task2_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(json.dumps(summary, indent=2))
