import numpy as np
import pandas as pd


def add_technical_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create point-in-time per-symbol features from OHLCV bars.

    Input columns: date, symbol, close, volume. Optional turnover.
    Returns a sorted copy. No future rows are referenced.
    """
    required = {"date", "symbol", "close", "volume"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"缺少字段: {sorted(missing)}")

    data = frame.copy()
    data["date"] = pd.to_datetime(data["date"])
    data = data.sort_values(["symbol", "date"]).reset_index(drop=True)
    for col in ("close", "volume"):
        data[col] = pd.to_numeric(data[col], errors="coerce")
    if (data["close"].dropna() <= 0).any():
        raise ValueError("close 必须大于 0")

    grouped = data.groupby("symbol", group_keys=False)
    data["ret_1"] = grouped["close"].pct_change(1)
    data["ret_5"] = grouped["close"].pct_change(5)
    data["ret_20"] = grouped["close"].pct_change(20)
    log_ret = grouped["close"].transform(lambda s: np.log(s).diff())
    data["volatility_20"] = log_ret.groupby(data["symbol"]).transform(
        lambda s: s.rolling(20, min_periods=5).std()
    )
    data["ma_gap_20"] = grouped["close"].transform(
        lambda s: s / s.rolling(20, min_periods=5).mean() - 1.0
    )
    data["ma_gap_60"] = grouped["close"].transform(
        lambda s: s / s.rolling(60, min_periods=10).mean() - 1.0
    )
    data["volume_z"] = grouped["volume"].transform(
        lambda s: (s - s.rolling(20, min_periods=5).mean()) /
        s.rolling(20, min_periods=5).std().replace(0, np.nan)
    )
    if "turnover" not in data:
        data["turnover"] = np.nan
    return data.replace([np.inf, -np.inf], np.nan)
