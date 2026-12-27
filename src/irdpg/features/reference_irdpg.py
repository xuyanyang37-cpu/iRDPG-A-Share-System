"""Reference-compatible market features from AaronKFC's original iRDPG code.

The original environment feeds 12 market columns to the recurrent encoder and
appends 2 account columns (profit, normalized margin), giving input_size=14.
Raw volume may exist in the source CSV, but the original environment's
market_observation list does NOT include volume. This module therefore keeps
volume optional and never uses it as a model feature.

Feature order (must remain stable):
  normOpen, normClose, normHigh, normLow, normUpper, normLower,
  normEma_7, normEma_56, normRsi, normSlowk, normSlowd, normMacd

The indicators follow the original TA-Lib defaults as closely as practical.
When TA-Lib is installed, its implementation is used; otherwise pandas/numpy
fallbacks are used for portability. The Dual-Thrust bands reproduce the
original rolling 240-bar range and refresh times.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

REFERENCE_MARKET_FEATURES = [
    "normOpen", "normClose", "normHigh", "normLow",
    "normUpper", "normLower", "normEma_7", "normEma_56",
    "normRsi", "normSlowk", "normSlowd", "normMacd",
]
REFERENCE_ACCOUNT_FEATURES = ["profit", "normMargin"]
REFERENCE_INPUT_SIZE = 14
_DT_REFRESH = {(9, 31), (10, 31), (13, 1), (14, 1)}


def _fallback_indicators(g: pd.DataFrame) -> pd.DataFrame:
    close = g["close"].astype(float)
    high = g["high"].astype(float)
    low = g["low"].astype(float)
    ema7 = close.ewm(span=7, adjust=False, min_periods=7).mean()
    ema56 = close.ewm(span=56, adjust=False, min_periods=56).mean()

    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    # Wilder smoothing, matching TA-Lib RSI's period convention.
    avg_gain = gain.ewm(alpha=1 / 56, adjust=False, min_periods=56).mean()
    avg_loss = loss.ewm(alpha=1 / 56, adjust=False, min_periods=56).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    rsi = rsi.where(avg_loss.ne(0), 100.0)

    ema12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    macd = ema12 - ema26
    macd_signal = macd.ewm(span=9, adjust=False, min_periods=9).mean()
    macdhist = macd - macd_signal

    lowest = low.rolling(5, min_periods=5).min()
    highest = high.rolling(5, min_periods=5).max()
    fastk = 100 * (close - lowest) / (highest - lowest).replace(0, np.nan)
    slowk = fastk.rolling(3, min_periods=3).mean()
    slowd = slowk.rolling(3, min_periods=3).mean()
    out = pd.DataFrame(index=g.index)
    out["EMA_7"], out["EMA_56"], out["RSI"] = ema7, ema56, rsi
    out["slowK"], out["slowD"], out["MACD"] = slowk, slowd, macdhist
    return out


def _talib_indicators(g: pd.DataFrame) -> pd.DataFrame | None:
    try:
        import talib
    except ImportError:
        return None
    close = g["close"].to_numpy(dtype=np.float64)
    high = g["high"].to_numpy(dtype=np.float64)
    low = g["low"].to_numpy(dtype=np.float64)
    macdhist = talib.MACD(close, fastperiod=12, slowperiod=26, signalperiod=9)[2]
    slowk, slowd = talib.STOCH(high, low, close)
    return pd.DataFrame({
        "EMA_7": talib.EMA(close, timeperiod=7),
        "EMA_56": talib.EMA(close, timeperiod=56),
        "RSI": talib.RSI(close, timeperiod=56),
        "slowK": slowk, "slowD": slowd, "MACD": macdhist,
    }, index=g.index)


def _dual_thrust_bands(g: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    # Exact rolling range construction used by preprocess2_DT.py.
    range1 = g["high"].rolling(240, min_periods=240).max() - g["close"].rolling(240, min_periods=240).min()
    range2 = g["close"].rolling(240, min_periods=240).max() - g["low"].rolling(240, min_periods=240).min()
    rng = pd.concat([range1, range2], axis=1).max(axis=1)
    upper = pd.Series(np.nan, index=g.index, dtype=float)
    lower = pd.Series(np.nan, index=g.index, dtype=float)
    current_up = np.nan
    current_low = np.nan
    for idx in g.index:
        ts = pd.Timestamp(g.at[idx, "date"])
        if (ts.hour, ts.minute) in _DT_REFRESH and pd.notna(rng.at[idx]):
            current_up = float(g.at[idx, "close"] + 0.5 * rng.at[idx])
            current_low = float(g.at[idx, "close"] - 0.5 * rng.at[idx])
        upper.at[idx] = current_up
        lower.at[idx] = current_low
    return upper, lower


def build_reference_market_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the original 12 market inputs, with no volume dependency.

    Required: date,symbol,open,high,low,close. Volume/turnover are retained
    unchanged if supplied, but are excluded from the returned feature columns.
    """
    required = {"date", "symbol", "open", "high", "low", "close"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"原版 iRDPG 特征缺少字段: {sorted(missing)}")
    data = frame.copy()
    data["date"] = pd.to_datetime(data["date"])
    data = data.sort_values(["symbol", "date"]).reset_index(drop=True)
    for col in ("open", "high", "low", "close"):
        data[col] = pd.to_numeric(data[col], errors="coerce")
    if data[["open", "high", "low", "close"]].isna().any().any():
        raise ValueError("OHLC 含缺失或非数值数据；请先清洗，不能用成交量填补")
    if (data[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("OHLC 价格必须大于 0")

    pieces = []
    for _, group in data.groupby("symbol", sort=False):
        g = group.copy()
        indicators = _talib_indicators(g)
        if indicators is None:
            indicators = _fallback_indicators(g)
        upper, lower = _dual_thrust_bands(g)
        out = pd.DataFrame(index=g.index)
        for col in ("open", "close", "high", "low"):
            out[{"open": "normOpen", "close": "normClose",
                 "high": "normHigh", "low": "normLow"}[col]] = g[col] / 4000.0
        out["normUpper"] = upper / 4000.0
        out["normLower"] = lower / 4000.0
        out["normEma_7"] = indicators["EMA_7"] / 4000.0
        out["normEma_56"] = indicators["EMA_56"] / 4000.0
        out["normRsi"] = indicators["RSI"] / 100.0
        out["normSlowk"] = indicators["slowK"] / 100.0
        out["normSlowd"] = indicators["slowD"] / 100.0
        out["normMacd"] = indicators["MACD"] / 5.0
        out.insert(0, "symbol", g["symbol"])
        out.insert(0, "date", g["date"])
        pieces.append(out)
    result = pd.concat(pieces, ignore_index=True)
    result = result.replace([np.inf, -np.inf], np.nan)
    return result


def append_reference_account_state(market_window: np.ndarray, profit: np.ndarray,
                                   normalized_margin: np.ndarray) -> np.ndarray:
    """Append the original two account channels to a [seq,12] market window."""
    market = np.asarray(market_window, dtype=np.float32)
    p = np.asarray(profit, dtype=np.float32).reshape(-1, 1)
    m = np.asarray(normalized_margin, dtype=np.float32).reshape(-1, 1)
    if market.ndim != 2 or market.shape[1] != 12:
        raise ValueError("market_window 必须为 [sequence,12]")
    if p.shape[0] != market.shape[0] or m.shape[0] != market.shape[0]:
        raise ValueError("profit/normMargin 长度必须与 market_window 一致")
    obs = np.concatenate([market, p, m], axis=1)
    if obs.shape[1] != REFERENCE_INPUT_SIZE:
        raise AssertionError("原版输入维度必须为14")
    return obs
