"""Download recent daily bars for one A-share and build the project's NPZ panel.

Example:
  pip install akshare
  python examples/import_002600.py --period 500 --out-dir data/002600

The source is AkShare's Eastmoney-backed daily history endpoint. Prices are
unadjusted so they remain executable in the simulator. The CSV is retained
alongside the NPZ. Features are causal (only current and prior bars).
"""
import argparse
from pathlib import Path

import akshare as ak
import numpy as np
import pandas as pd


def build_features(frame):
    close = frame["close"].astype(float)
    open_ = frame["open"].astype(float)
    high = frame["high"].astype(float)
    low = frame["low"].astype(float)
    volume = frame["volume"].astype(float)

    ret1 = close.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)
    ret5 = close.pct_change(5).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    ma5 = close.rolling(5, min_periods=1).mean()
    ma20 = close.rolling(20, min_periods=1).mean()
    ma60 = close.rolling(60, min_periods=1).mean()
    vol_ma20 = volume.rolling(20, min_periods=1).mean().replace(0, np.nan)
    intraday = ((close - open_) / open_.replace(0, np.nan)).fillna(0.0)
    range_ = ((high - low) / close.replace(0, np.nan)).fillna(0.0)
    close_ma5 = (close / ma5 - 1).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    close_ma20 = (close / ma20 - 1).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    close_ma60 = (close / ma60 - 1).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    volume_ratio = (volume / vol_ma20 - 1).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    values = np.column_stack([ret1, ret5, intraday, range_, close_ma5,
                              close_ma20, close_ma60, volume_ratio])
    return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default="002600")
    parser.add_argument("--period", type=int, default=500,
                        help="保留最近多少个交易日；默认约两年")
    parser.add_argument("--start", default="20240101", help="起始日期 YYYYMMDD")
    parser.add_argument("--end", default=None, help="结束日期 YYYYMMDD，默认今天")
    parser.add_argument("--out-dir", default="data/002600")
    args = parser.parse_args()

    end = args.end or pd.Timestamp.today().strftime("%Y%m%d")
    frame = ak.stock_zh_a_hist(symbol=args.symbol, period="daily",
                              start_date=args.start, end_date=end,
                              adjust="")
    if frame is None or frame.empty:
        raise RuntimeError("行情源没有返回数据，请检查网络、代码或日期范围。")

    frame = frame.rename(columns={
        "日期": "date", "开盘": "open", "收盘": "close",
        "最高": "high", "最低": "low", "成交量": "volume",
        "成交额": "amount", "振幅": "amplitude",
        "涨跌幅": "pct_change", "涨跌额": "change",
        "换手率": "turnover"
    })
    required = ["date", "open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise RuntimeError(f"行情字段缺失: {missing}; 实际字段: {list(frame.columns)}")

    frame["date"] = pd.to_datetime(frame["date"])
    for col in ["open", "high", "low", "close", "volume", "amount",
                "amplitude", "pct_change", "change", "turnover"]:
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.dropna(subset=["open", "high", "low", "close"])
    frame = frame.sort_values("date").drop_duplicates("date").tail(args.period).reset_index(drop=True)
    if len(frame) < 80:
        raise RuntimeError(f"仅获取到 {len(frame)} 根日线，至少需要 80 根作为初始研究样本。")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / f"{args.symbol}_daily_unadjusted.csv"
    npz_path = out / "market.npz"
    frame.to_csv(csv_path, index=False, encoding="utf-8-sig")

    panel = {
        "dates": frame["date"].dt.strftime("%Y-%m-%d").to_numpy(dtype="U10"),
        "symbols": np.asarray([args.symbol], dtype="U10"),
        "features": build_features(frame)[:, None, :],
        "open": frame["open"].to_numpy(dtype=np.float64)[:, None],
        "high": frame["high"].to_numpy(dtype=np.float64)[:, None],
        "low": frame["low"].to_numpy(dtype=np.float64)[:, None],
        "close": frame["close"].to_numpy(dtype=np.float64)[:, None],
        "volume": frame["volume"].to_numpy(dtype=np.float64)[:, None],
    }
    np.savez_compressed(npz_path, **panel)
    print(f"股票: {args.symbol}; 行数: {len(frame)}")
    print(f"日期: {frame['date'].iloc[0].date()} ~ {frame['date'].iloc[-1].date()}")
    print(f"CSV: {csv_path}")
    print(f"NPZ: {npz_path}; features shape={panel['features'].shape}")


if __name__ == "__main__":
    main()
