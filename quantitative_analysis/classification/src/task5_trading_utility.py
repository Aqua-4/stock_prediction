import json
import math
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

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

CONFIG_PATH = PROJECT_ROOT / "quantitative_analysis/classification/experiment_005_config.yaml"
REPORT_DIR = PROJECT_ROOT / "quantitative_analysis/classification/reports/experiment_005"
ARTIFACT_DIR = PROJECT_ROOT / "quantitative_analysis/classification/artifacts/experiment_005"
RAW_DIR = PROJECT_ROOT / "data/raw"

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
E08B_FEATURES = [feature for feature in E08_FEATURES if feature != "body_pct"]


def load_config(path=CONFIG_PATH):
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_ohlcv(path):
    frame = pd.read_csv(path, parse_dates=["datetime"])
    frame["datetime"] = pd.to_datetime(frame["datetime"], utc=True)
    frame = frame.set_index("datetime").sort_index()
    frame = frame[OHLCV_COLUMNS].apply(pd.to_numeric, errors="coerce")
    return frame.asfreq("h")


def load_model_frame(path):
    hourly = load_ohlcv(path)
    missing_current = hourly[OHLCV_COLUMNS].isna().all(axis=1)
    next_open = hourly["open"].shift(-1)
    next_close = hourly["close"].shift(-1)
    missing_next = ~missing_current & (next_open.isna() | next_close.isna())
    doji_target = ~missing_current & ~missing_next & next_close.eq(next_open)

    target = pd.Series(np.nan, index=hourly.index, name="target", dtype=float)
    target.loc[next_close > next_open] = 1
    target.loc[next_close < next_open] = 0

    close_return = hourly["close"].pct_change(fill_method=None)
    log_volume = np.log1p(hourly["volume"].clip(lower=0))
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

    retained = ~missing_current & ~missing_next & ~doji_target
    retained &= ~np.isinf(features).any(axis=1)
    retained &= features[BASE_FEATURES].notna().all(axis=1)
    retained &= target.notna()

    frame = features.join(target).loc[retained].copy()
    frame["target"] = frame["target"].astype(int)
    frame["next_open"] = next_open.loc[retained]
    frame["next_close"] = next_close.loc[retained]
    frame["next_candle_datetime"] = frame.index + pd.Timedelta(hours=1)
    frame["doji_next_candle"] = False
    return frame


def calculate_execution_prices(direction, reference_open, reference_close, slippage):
    slippage = float(slippage)
    if direction == 1:
        return float(reference_open) * (1 + slippage), float(reference_close) * (1 - slippage)
    if direction == -1:
        return float(reference_open) * (1 - slippage), float(reference_close) * (1 + slippage)
    raise ValueError("direction must be +1 or -1")


def calculate_trade(row, notional=10000.0, fee_rate=0.0005, slippage=0.0002, funding=0.0):
    direction = int(row["direction"])
    entry_price, exit_price = calculate_execution_prices(
        direction, row["next_open"], row["next_close"], slippage
    )
    quantity = notional / entry_price
    gross_pnl = direction * (notional / float(row["next_open"])) * (
        float(row["next_close"]) - float(row["next_open"])
    )
    entry_fee = notional * fee_rate
    exit_notional = quantity * exit_price
    exit_fee = exit_notional * fee_rate
    slippage_cost = (
        abs(entry_price - float(row["next_open"])) * quantity
        + abs(exit_price - float(row["next_close"])) * quantity
    )
    funding_cashflow = -direction * notional * float(funding)
    net_pnl = gross_pnl - entry_fee - exit_fee - slippage_cost + funding_cashflow

    return {
        "signal_datetime": row.name,
        "entry_datetime": row["next_candle_datetime"],
        "exit_datetime": row["next_candle_datetime"] + pd.Timedelta(hours=1),
        "signal_candle_open_time": row.name,
        "signal_candle_close_time": row.name + pd.Timedelta(hours=1),
        "entry_candle_open_time": row["next_candle_datetime"],
        "exit_candle_close_time": row["next_candle_datetime"] + pd.Timedelta(hours=1),
        "predicted_probability": float(row.get("probability", np.nan)),
        "target": int(row.get("target", 0)),
        "prediction_correct": int(
            (float(row.get("probability", 0.5)) >= 0.5) == bool(row.get("target", 0))
        ),
        "direction": direction,
        "side": "long" if direction == 1 else "short",
        "reference_open": float(row["next_open"]),
        "reference_close": float(row["next_close"]),
        "entry_execution_price": entry_price,
        "exit_execution_price": exit_price,
        "quantity": quantity,
        "gross_pnl": gross_pnl,
        "entry_fee": entry_fee,
        "exit_fee": exit_fee,
        "funding_cashflow": funding_cashflow,
        "net_pnl": net_pnl,
        "fee_cost": entry_fee + exit_fee,
        "slippage_cost": slippage_cost,
    }


def build_strategy_signals(probabilities, frame, strategy, threshold=0.5, random_seed=42):
    probabilities = np.asarray(probabilities, dtype=float)
    if len(probabilities) != len(frame):
        raise ValueError("probabilities and frame must have the same length")

    if strategy == "model_directional":
        return np.where(probabilities > threshold, 1, np.where(probabilities < threshold, -1, 0))
    if strategy == "model_confidence":
        confidence = np.maximum(probabilities, 1 - probabilities)
        return np.where(confidence >= threshold, np.where(probabilities > 0.5, 1, -1), 0)
    if strategy == "always_long":
        return np.ones(len(frame), dtype=int)
    if strategy == "always_short":
        return -np.ones(len(frame), dtype=int)
    if strategy == "reversal":
        direction = np.sign(frame["close"].to_numpy() - frame["open"].to_numpy())
        return np.where(direction < 0, 1, np.where(direction > 0, -1, 0))
    if strategy == "random_directional":
        rng = np.random.default_rng(random_seed)
        return rng.choice([-1, 1], size=len(frame))
    raise ValueError(f"Unknown strategy: {strategy}")


def simulate_trades(frame, directions, notional=10000.0, fee_rate=0.0005, slippage=0.0002, funding_rates=None):
    if len(directions) != len(frame):
        raise ValueError("directions and frame must have the same length")
    if funding_rates is None:
        funding_rates = pd.Series(0.0, index=frame.index)

    trades = []
    for (timestamp, row), direction in zip(frame.iterrows(), directions):
        if direction == 0:
            continue
        trade_row = row.copy()
        trade_row.name = timestamp
        trade_row["direction"] = direction
        settlement_funding = 0.0
        entry_datetime = row["next_candle_datetime"]
        exit_datetime = entry_datetime + pd.Timedelta(hours=1)
        settlement = funding_rates.loc[
            (funding_rates.index >= entry_datetime)
            & (funding_rates.index <= exit_datetime)
        ]
        settlement_funding = float(settlement.sum()) if not settlement.empty else 0.0
        trades.append(calculate_trade(trade_row, notional, fee_rate, slippage, settlement_funding))

    if not trades:
        return pd.DataFrame()
    return pd.DataFrame(trades)


def calculate_strategy_metrics(trades, hourly_index=None, notional=10000.0):
    if trades is None or trades.empty:
        return {
            "trade_count": 0,
            "net_pnl": 0.0,
            "net_return": 0.0,
            "average_net_return_per_trade": 0.0,
            "win_rate": 0.0,
            "gross_trade_win_rate": 0.0,
            "net_trade_win_rate": 0.0,
            "profit_factor": 0.0,
            "max_drawdown": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "trades_per_day": 0.0,
            "gross_pnl": 0.0,
            "fees": 0.0,
            "funding_cashflow": 0.0,
            "cost_as_pct_of_gross_pnl": 0.0,
            "long_net_pnl": 0.0,
            "short_net_pnl": 0.0,
        }

    net_pnl = float(trades["net_pnl"].sum())
    gross_pnl = float(trades["gross_pnl"].sum())
    fees = float(trades["fee_cost"].sum())
    funding = float(trades["funding_cashflow"].sum())
    positive = float(trades.loc[trades["net_pnl"] > 0, "net_pnl"].sum())
    negative = float(-trades.loc[trades["net_pnl"] < 0, "net_pnl"].sum())

    returns = trades["net_pnl"].to_numpy(dtype=float) / notional
    returns = np.concatenate([returns, np.array([])])

    hourly_returns = pd.Series(0.0, index=hourly_index) if hourly_index is not None else pd.Series(dtype=float)
    if hourly_index is not None:
        indexed = trades.set_index("entry_datetime")["net_pnl"] / notional
        hourly_returns = hourly_returns.add(indexed.groupby(level=0).sum(), fill_value=0)
        sharpe_returns = hourly_returns
    else:
        sharpe_returns = pd.Series(returns)

    mean = float(sharpe_returns.mean())
    std = float(sharpe_returns.std(ddof=1)) if len(sharpe_returns) > 1 else 0.0
    downside = sharpe_returns.loc[sharpe_returns < 0]
    downside_std = float(downside.std(ddof=1)) if len(downside) > 1 else 0.0
    sharpe = mean / std * math.sqrt(8760) if std else 0.0
    sortino = mean / downside_std * math.sqrt(8760) if downside_std else 0.0

    equity = (trades["net_pnl"].cumsum())
    peak = equity.cummax()
    drawdown = equity - peak

    elapsed_hours = 1.0
    if hourly_index is not None and len(hourly_index) > 1:
        elapsed_hours = max((hourly_index[-1] - hourly_index[0]).total_seconds() / 3600.0, 1.0)
    trades_per_day = len(trades) / (elapsed_hours / 24.0)

    return {
        "trade_count": int(len(trades)),
        "net_pnl": net_pnl,
        "cumulative_pnl_over_initial_notional": net_pnl / notional,
        "net_return": net_pnl / notional,
        "average_net_return_per_trade": float(trades["net_pnl"].mean()) / notional,
        "win_rate": float((trades["net_pnl"] > 0).mean()),
        "gross_trade_win_rate": float((trades["gross_pnl"] > 0).mean()),
        "net_trade_win_rate": float((trades["net_pnl"] > 0).mean()),
        "profit_factor": positive / negative if negative else (math.inf if positive else 0.0),
        "max_drawdown": float(drawdown.min()) / notional,
        "sharpe": sharpe,
        "sortino": sortino,
        "trades_per_day": float(trades_per_hour_to_day(trades_per_day)),
        "gross_pnl": gross_pnl,
        "fees": fees,
        "funding_cashflow": funding,
        "cost_as_pct_of_gross_pnl": float(
            (fees + float(trades["slippage_cost"].sum()) - funding) / abs(gross_pnl)
        ) if gross_pnl else 0.0,
        "long_net_pnl": float(trades.loc[trades["side"] == "long", "net_pnl"].sum()),
        "short_net_pnl": float(trades.loc[trades["side"] == "short", "net_pnl"].sum()),
    }


def simulate_portfolio(trades, initial_equity=10000.0, maintenance_margin_rate=0.005):
    equity = float(initial_equity)
    rows = []
    liquidation_datetime = None
    for trade in trades.sort_values("entry_datetime").to_dict("records"):
        if liquidation_datetime is not None:
            break
        equity += float(trade["net_pnl"])
        initial_margin = float(trade.get("notional", initial_equity))
        maintenance_margin = initial_margin * maintenance_margin_rate
        liquidated = equity < maintenance_margin
        if liquidated:
            liquidation_datetime = trade["entry_datetime"]
        rows.append({
            "datetime": trade["entry_datetime"],
            "equity": equity,
            "portfolio_return": (equity - initial_equity) / initial_equity,
            "maintenance_margin": maintenance_margin,
            "liquidated": liquidated,
        })
    return pd.DataFrame(rows), liquidation_datetime


def trades_per_hour_to_day(value):
    return value


def block_bootstrap(values, block_size, repeats=2000, seed=42):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return {"observed": 0.0, "low": 0.0, "high": 0.0}
    rng = np.random.default_rng(seed)
    blocks = [
        values[start:min(start + block_size, len(values))]
        for start in range(0, len(values), block_size)
    ]
    block_lengths = np.array([len(block) for block in blocks], dtype=float)
    block_means = np.array([block.mean() for block in blocks], dtype=float)
    estimates = []
    for _ in range(repeats):
        chosen = rng.integers(0, len(blocks), size=len(blocks))
        estimates.append(float(np.average(block_means[chosen], weights=block_lengths[chosen])))
    low, high = np.quantile(estimates, [0.025, 0.975])
    return {"observed": float(values.mean()), "low": float(low), "high": float(high)}


def load_execution_frame(path):
    hourly = load_ohlcv(path)
    valid_current = hourly[OHLCV_COLUMNS].notna().all(axis=1)
    next_open = hourly["open"].shift(-1)
    next_close = hourly["close"].shift(-1)
    valid_next = next_open.notna() & next_close.notna()
    frame = hourly.loc[valid_current & valid_next].copy()
    frame["next_open"] = next_open.loc[valid_current & valid_next]
    frame["next_close"] = next_close.loc[valid_current & valid_next]
    frame["next_candle_datetime"] = frame.index + pd.Timedelta(hours=1)
    frame["doji_next_candle"] = frame["next_close"] == frame["next_open"]
    frame["target"] = (frame["next_close"] > frame["next_open"]).astype(int)
    close_return = hourly["close"].pct_change(fill_method=None)
    log_volume = np.log1p(hourly["volume"].clip(lower=0))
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
    for column in BASE_FEATURES:
        frame[column] = features[column].loc[frame.index]
    finite = ~np.isinf(frame[BASE_FEATURES]).any(axis=1)
    complete = frame[BASE_FEATURES].notna().all(axis=1)
    return frame.loc[finite & complete].copy()


def make_hgb_pipeline():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=100,
            l2_regularization=1.0,
            random_state=42,
        )),
    ])


def fit_probability_predictions(frame, features, train_end, evaluate_start, evaluate_end, evaluate_frame=None):
    train = frame.loc[(frame.index < train_end) & frame.index.notna()]
    evaluate = evaluate_frame.copy() if evaluate_frame is not None else frame.loc[(frame.index >= evaluate_start) & (frame.index < evaluate_end)]
    if train.empty or evaluate.empty:
        return pd.DataFrame()
    pipeline = make_hgb_pipeline()
    pipeline.fit(train[features], train["target"])
    probabilities = pipeline.predict_proba(evaluate[features])[:, 1]
    return pd.DataFrame({
        "datetime": evaluate.index,
        "target": evaluate["target"].to_numpy(),
        "probability": probabilities,
    })


def write_csv(name, frame):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(REPORT_DIR / name, index=False)
    frame.to_csv(ARTIFACT_DIR / name, index=False)


def _binance_get(path, params):
    url = "https://fapi.binance.com" + path + "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(url, headers={"User-Agent": "stock-prediction-experiment-005"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def fetch_futures_klines(start_ms, end_ms, limit=1000):
    rows = []
    cursor = start_ms
    while cursor < end_ms:
        payload = _binance_get("/fapi/v1/klines", {
            "symbol": "BTCUSDT",
            "interval": "1h",
            "startTime": cursor,
            "endTime": end_ms,
            "limit": limit,
        })
        if not payload:
            break
        rows.extend(payload)
        cursor = int(payload[-1][0]) + 3600000
        time.sleep(0.05)

    frame = pd.DataFrame(rows, columns=[
        "open_time", "open", "high", "low", "close", "volume", "close_time",
        "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore",
    ])
    frame["datetime"] = pd.to_datetime(frame["open_time"], unit="ms", utc=True)
    frame = frame[["datetime", "open", "high", "low", "close", "volume"]]
    frame[["open", "high", "low", "close", "volume"]] = frame[["open", "high", "low", "close", "volume"]].apply(pd.to_numeric)
    return frame.drop_duplicates("datetime").sort_values("datetime")


def fetch_funding_rates(start_ms, end_ms, limit=1000):
    rows = []
    cursor = start_ms
    while cursor < end_ms:
        payload = _binance_get("/fapi/v1/fundingRate", {
            "symbol": "BTCUSDT",
            "startTime": cursor,
            "endTime": end_ms,
            "limit": limit,
        })
        if not payload:
            break
        rows.extend(payload)
        cursor = int(payload[-1]["fundingTime"])
        if cursor >= end_ms:
            break
        cursor += 1
        time.sleep(0.05)

    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.Series(dtype=float, name="funding_rate")
    frame["datetime"] = pd.to_datetime(frame["fundingTime"], unit="ms", utc=True)
    frame["funding_rate"] = pd.to_numeric(frame["fundingRate"])
    return frame.set_index("datetime")["funding_rate"].drop_duplicates().sort_index()


def run():
    config = load_config()
    stage_b = config["stage_b"]
    start = pd.Timestamp(stage_b["start"], tz="UTC")
    end = pd.Timestamp(stage_b["end"], tz="UTC")

    kline_path = RAW_DIR / "BTCUSDT-USDT-M-1h.csv"
    funding_path = RAW_DIR / "BTCUSDT-USDT-M-funding.csv"
    if not kline_path.exists():
        klines = fetch_futures_klines(int(start.timestamp() * 1000), int(end.timestamp() * 1000))
        klines.to_csv(kline_path, index=False)
    else:
        klines = pd.read_csv(kline_path, parse_dates=["datetime"])

    if not funding_path.exists():
        funding = fetch_funding_rates(int(start.timestamp() * 1000), int(end.timestamp() * 1000))
        funding.rename("funding_rate").to_csv(funding_path)
    else:
        funding = pd.read_csv(funding_path)
        if "datetime" in funding.columns:
            funding["datetime"] = pd.to_datetime(
                funding["datetime"], utc=True, format="mixed"
            )
            funding = funding.set_index("datetime")["funding_rate"]
        else:
            funding = pd.Series(dtype=float, name="funding_rate")

    futures_available = kline_path.exists() and len(klines) > 0
    model_training_frame = load_model_frame(PROJECT_ROOT / "data/raw/BTC_USDT.csv")
    if futures_available:
        stage_frame = load_execution_frame(kline_path)
        data_variant = "spot_model_signals_on_BTCUSDT_futures_execution"
    else:
        stage_frame = load_execution_frame(PROJECT_ROOT / "data/raw/BTC_USDT.csv")
        data_variant = "legacy_spot_signals_not_futures_execution"

    predictions = {}
    for model_name, features in [("E00-HGB", BASE_FEATURES), ("E08-B-HGB", E08B_FEATURES)]:
        predictions[model_name] = fit_probability_predictions(
            model_training_frame,
            features,
            start,
            start,
            end,
            evaluate_frame=stage_frame,
        )

    available_predictions = next((frame for frame in predictions.values() if not frame.empty), pd.DataFrame())
    if available_predictions.empty:
        raise RuntimeError("No Stage B model observations were available")

    stage_frame = stage_frame.loc[
        (stage_frame.index >= start) & (stage_frame.index < end)
    ].copy()
    metric_rows = []
    trade_frames = []
    prediction_frames = []
    equity_rows = []
    bootstrap_rows = []

    baseline = config["cost_scenarios"]["baseline"]
    fee_rate = float(baseline["fee_rate_per_side"])
    slippage = float(baseline["slippage_per_side"])

    for model_name, probabilities_frame in predictions.items():
        if probabilities_frame.empty:
            continue
        probability_by_datetime = probabilities_frame.set_index("datetime")["probability"]
        probability = stage_frame.index.to_series().map(probability_by_datetime).fillna(0.5).to_numpy()
        stage_frame["probability"] = probability
        stage_frame["target"] = stage_frame["target"].astype(int)
        predicted = pd.DataFrame({
            "datetime": stage_frame.index,
            "model": model_name,
            "probability": probability,
            "target": stage_frame["target"].to_numpy(),
            "data_variant": data_variant,
        })
        prediction_frames.append(predicted)

        strategy_specs = [
            ("S00_always_long", "always_long", 0.5),
            ("S01_model_directional", "model_directional", 0.5),
            ("S03_reversal", "reversal", 0.5),
        ]
        if model_name == "E00-HGB":
            probability_for_model = probability
        else:
            probability_for_model = probability

        for strategy_name, strategy_type, threshold in strategy_specs:
            if strategy_name in {"S04_E00_HGB", "S05_E08-B_HGB"}:
                if (strategy_name == "S04_E00_HGB" and model_name != "E00-HGB") or (
                    strategy_name == "S05_E08-B_HGB" and model_name != "E08-B-HGB"
                ):
                    continue
            directions = build_strategy_signals(
                probability_for_model,
                stage_frame,
                strategy_type,
                threshold,
            )
            trades = simulate_trades(
                stage_frame,
                directions,
                notional=float(config["execution"]["notional"]),
                fee_rate=fee_rate,
                slippage=slippage,
                funding_rates=funding,
            )
            if not trades.empty:
                trades["strategy"] = strategy_name
                trades["model"] = model_name
                trades["cost_scenario"] = "baseline"
                trades["data_variant"] = data_variant
                trade_frames.append(trades)
            metrics = calculate_strategy_metrics(
                trades,
                stage_frame.index,
                float(config["execution"]["notional"]),
            )
            metrics.update({
                "strategy": strategy_name,
                "model": model_name,
                "cost_scenario": "baseline",
                "threshold": threshold,
                "coverage": float((directions != 0).mean()),
                "data_variant": data_variant,
            })
            metric_rows.append(metrics)

    always_short = np.full(len(stage_frame), -1, dtype=int)
    random_directions = build_strategy_signals(np.full(len(stage_frame), 0.5), stage_frame, "random_directional", random_seed=42)
    threshold_rows = []
    cost_sensitivity_rows = []

    for model_name, probabilities_frame in predictions.items():
        if probabilities_frame.empty:
            continue
        probability_by_datetime = probabilities_frame.set_index("datetime")["probability"]
        probability = stage_frame.index.to_series().map(probability_by_datetime).fillna(0.5).to_numpy()
        for threshold in config["confidence_thresholds"]:
            directions = build_strategy_signals(
                probability,
                stage_frame,
                "model_confidence",
                threshold,
            )
            trades = simulate_trades(
                stage_frame,
                directions,
                notional=float(config["execution"]["notional"]),
                fee_rate=fee_rate,
                slippage=slippage,
                funding_rates=funding,
            )
            metrics = calculate_strategy_metrics(
                trades,
                stage_frame.index,
                float(config["execution"]["notional"]),
            )
            threshold_rows.append({
                "model": model_name,
                "threshold": threshold,
                "coverage": float((directions != 0).mean()),
                "trade_count": int(len(trades)),
                "net_pnl": metrics["net_pnl"],
                "net_return": metrics["net_return"],
                "win_rate": metrics["win_rate"],
                "profit_factor": metrics["profit_factor"],
                "max_drawdown": metrics["max_drawdown"],
                "data_variant": data_variant,
            })

        for scenario_name, scenario in config["cost_scenarios"].items():
            for funding_mode, funding_series in [("actual_funding", funding), ("zero_funding", pd.Series(0.0, index=funding.index))]:
                directions = build_strategy_signals(probability, stage_frame, "model_directional", 0.5)
                trades = simulate_trades(
                    stage_frame,
                    directions,
                    notional=float(config["execution"]["notional"]),
                    fee_rate=float(scenario["fee_rate_per_side"]),
                    slippage=float(scenario["slippage_per_side"]),
                    funding_rates=funding_series,
                )
                metrics = calculate_strategy_metrics(trades, stage_frame.index, float(config["execution"]["notional"]))
                cost_sensitivity_rows.append({
                    "model": model_name,
                    "strategy": "model_directional",
                    "scenario": scenario_name,
                    "funding_mode": funding_mode,
                    "coverage": float((directions != 0).mean()),
                    "trade_count": int(len(trades)),
                    "net_pnl": metrics["net_pnl"],
                    "gross_pnl": metrics["gross_pnl"],
                    "fees": metrics["fees"],
                    "slippage_cost": float(trades["slippage_cost"].sum()),
                    "funding_cashflow": metrics["funding_cashflow"],
                    "net_return": metrics["net_return"],
                    "profit_factor": metrics["profit_factor"],
                    "max_drawdown": metrics["max_drawdown"],
                    "data_variant": data_variant,
                })

    for strategy_name, directions in [("always_short", always_short), ("random_directional", random_directions)]:
        trades = simulate_trades(stage_frame, directions, fee_rate=fee_rate, slippage=slippage, funding_rates=funding)
        if not trades.empty:
            trades["strategy"] = strategy_name
            trades["model"] = "baseline"
            trades["cost_scenario"] = "baseline"
            trades["data_variant"] = data_variant
            trade_frames.append(trades)
        metrics = calculate_strategy_metrics(trades, stage_frame.index, float(config["execution"]["notional"]))
        metrics.update({
            "strategy": strategy_name,
            "model": "baseline",
            "cost_scenario": "baseline",
            "threshold": np.nan,
            "coverage": float((directions != 0).mean()),
            "data_variant": data_variant,
        })
        metric_rows.append(metrics)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    if prediction_frames:
        write_csv("predictions.csv", pd.concat(prediction_frames, ignore_index=True))
    if trade_frames:
        trades_output = pd.concat(trade_frames, ignore_index=True)
        write_csv("trades.csv", trades_output)
    if metric_rows:
        write_csv("strategy_metrics.csv", pd.DataFrame(metric_rows))
    if threshold_rows:
        write_csv("threshold_sensitivity.csv", pd.DataFrame(threshold_rows))
    if cost_sensitivity_rows:
        write_csv("cost_sensitivity.csv", pd.DataFrame(cost_sensitivity_rows))

    portfolio_rows = []
    if trade_frames:
        combined_trades = pd.concat(trade_frames, ignore_index=True)
        for (strategy, model), strategy_trades in combined_trades.groupby(["strategy", "model"]):
            if strategy not in {"S00_always_long", "S01_model_directional", "S03_reversal", "always_short", "random_directional"}:
                continue
            portfolio, liquidation = simulate_portfolio(strategy_trades, initial_equity=10000.0)
            portfolio["strategy"] = strategy
            portfolio["model"] = model
            portfolio["liquidation_datetime"] = liquidation
            portfolio["data_variant"] = data_variant
            portfolio_rows.append(portfolio)

    if portfolio_rows:
        write_csv("portfolio_equity.csv", pd.concat(portfolio_rows, ignore_index=True))

    summary = {
        "experiment": "005",
        "status": "artifacts_generated",
        "data_variant": data_variant,
        "stage_b_start": stage_b["start"],
        "stage_b_end": stage_b["end"],
        "baseline_cost": baseline,
        "stage_b_rows": int(len(stage_frame)),
        "prediction_rows": int(sum(len(frame) for frame in prediction_frames)),
        "trade_rows": int(sum(len(frame) for frame in trade_frames)),
        "config_path": str(CONFIG_PATH),
        "model_training_cutoff": stage_b["start"],
        "model_training_data": "data/raw/BTC_USDT.csv",
        "execution_data": str(kline_path),
        "funding_data": str(funding_path),
        "holdout_status": "development_backtest_not_untouched_holdout",
        "model_selection_status": "models_preexisting; 2024-2026 period not validated as untouched",
        "strategy_aliases_removed": ["S04_E00_HGB", "S05_E08-B_HGB"],
    }
    for directory in [REPORT_DIR, ARTIFACT_DIR]:
        (directory / "experiment_005_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    if trade_frames:
        combined_trades = pd.concat(trade_frames, ignore_index=True)
        for (strategy, model), strategy_trades in combined_trades.groupby(["strategy", "model"]):
            hourly = pd.Series(0.0, index=stage_frame.index)
            indexed = strategy_trades.set_index("entry_datetime")["net_pnl"]
            hourly = hourly.add(indexed.groupby(level=0).sum(), fill_value=0)
            cumulative = hourly.cumsum()
            for timestamp, hourly_pnl in hourly.items():
                equity_rows.append({
                    "datetime": timestamp,
                    "strategy": strategy,
                    "model": model,
                    "hourly_net_pnl": float(hourly_pnl),
                    "cumulative_fixed_notional_pnl": float(cumulative.loc[timestamp]),
                    "data_variant": data_variant,
                })

            hourly_returns = hourly / float(config["execution"]["notional"])
            for block_size in config["bootstrap"]["block_lengths_hours"]:
                bootstrap = block_bootstrap(
                    hourly_returns.to_numpy(),
                    block_size,
                    repeats=int(config["bootstrap"]["repetitions"]),
                    seed=int(config["bootstrap"]["seed"]),
                )
                bootstrap_rows.append({
                    "strategy": strategy,
                    "model": model,
                    "block_length_hours": block_size,
                    "metric": "mean_hourly_net_return",
                    "observed": bootstrap["observed"],
                    "ci_low": bootstrap["low"],
                    "ci_high": bootstrap["high"],
                    "data_variant": data_variant,
                })

    if equity_rows:
        write_csv("equity_curves.csv", pd.DataFrame(equity_rows))
    if bootstrap_rows:
        write_csv("block_bootstrap.csv", pd.DataFrame(bootstrap_rows))

    portfolio_rows = []
    if trade_frames:
        combined_trades = pd.concat(trade_frames, ignore_index=True)
        for (strategy, model), strategy_trades in combined_trades.groupby(["strategy", "model"]):
            if strategy not in {"S00_always_long", "S01_model_directional", "S03_reversal", "always_short", "random_directional"}:
                continue
            portfolio, liquidation = simulate_portfolio(strategy_trades, initial_equity=10000.0)
            portfolio["strategy"] = strategy
            portfolio["model"] = model
            portfolio["liquidation_datetime"] = liquidation
            portfolio["data_variant"] = data_variant
            portfolio_rows.append(portfolio)

    if portfolio_rows:
        write_csv("portfolio_equity.csv", pd.concat(portfolio_rows, ignore_index=True))

    summary = {
        "experiment": "005",
        "status": "artifacts_generated",
        "data_variant": data_variant,
        "stage_b_start": stage_b["start"],
        "stage_b_end": stage_b["end"],
        "baseline_cost": baseline,
        "stage_b_rows": int(len(stage_frame)),
        "prediction_rows": int(sum(len(frame) for frame in prediction_frames)),
        "trade_rows": int(sum(len(frame) for frame in trade_frames)),
        "config_path": str(CONFIG_PATH),
        "model_training_cutoff": stage_b["start"],
        "model_training_data": "data/raw/BTC_USDT.csv",
        "execution_data": str(kline_path),
        "funding_data": str(funding_path),
        "holdout_status": "development_backtest_not_untouched_holdout",
        "model_selection_status": "models_preexisting; 2024-2026 period not validated as untouched",
        "strategy_aliases_removed": ["S04_E00_HGB", "S05_E08-B_HGB"],
    }
    for directory in [REPORT_DIR, ARTIFACT_DIR]:
        (directory / "experiment_005_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    report = f"""# Experiment 005: Trading Utility Simulation

## Status

Artifacts were generated for the Stage B request period using the explicitly labeled data variant:
`{data_variant}`.

This run is a spot-model/futures-execution variant because the downloaded BTCUSDT futures history begins in 2024 and cannot train the model before the holdout start. It is not a claim that the model was trained on futures candles.

## Scope

- Stage B: {stage_b['start']} to {stage_b['end']}
- Signal horizon: 1 hour
- Entry: next candle open
- Exit: next candle close
- Initial fixed notional: {config['execution']['notional']}
- Baseline fee: {fee_rate:.5f} per side
- Baseline slippage: {slippage:.5f} per side
- Funding: historical BTCUSDT settlement rates where available

## Deliverables

- `predictions.csv`: model probabilities and targets
- `trades.csv`: source-of-truth trade accounting
- `strategy_metrics.csv`: baseline strategy metrics
- `cost_sensitivity.csv`: fee/slippage/funding sensitivity
- `threshold_sensitivity.csv`: confidence-filter coverage and returns
- `equity_curves.csv`: hourly fixed-notional P&L
- `portfolio_equity.csv`: equity-based account and maintenance-margin simulation
- `block_bootstrap.csv`: hourly block-bootstrap uncertainty
- `experiment_005_summary.json`: machine-readable run summary

## Conclusion

No trading claim should be inferred from a run alone. Evaluate the trade log after baseline and conservative costs, compare every model to always-long, always-short, random, and reversal baselines, and inspect monthly and block-bootstrap concentration before defining success.
"""
    (REPORT_DIR / "experiment_005_report.md").write_text(report)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
