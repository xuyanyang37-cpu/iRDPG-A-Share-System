"""Import recent intraday bars for one A-share (default 002600).

Examples:
  pip install akshare
  python examples/import_002600_minutes.py --periods 1 5 15 30 60
  python examples/import_002600_minutes.py --periods 5 --start "2026-01-01 09:30:00"

Eastmoney/AkShare minute history is range-limited: 1-minute data is generally
limited to the latest 5 trading days; 5/15/30/60-minute bars to about 120
trading days. The script records the actual returned range and never fabricates
missing history. Minute data is saved separately from daily market.npz because
the current portfolio environment is a daily-bar simulator.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def canonicalize(frame):
    rename = {
        "时间": "datetime", "开盘": "open", "收盘": "close",
        "最高": "high", "最低": "low", "成交量": "volume",
        "成交额": "amount", "均价": "average_price",
        "最新价": "latest_price", "涨跌幅": "pct_change",
        "涨跌额": "change", "振幅": "amplitude", "换手率": "turnover",
    }
    frame = frame.rename(columns=rename).copy()
    required = ["datetime", "open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise RuntimeError(f"分钟行情缺少字段 {missing}; 实际字段: {list(frame.columns)}")
    frame["datetime"] = pd.to_datetime(frame["datetime"])
    for col in frame.columns:
        if col != "datetime":
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.dropna(subset=["open", "high", "low", "close"])
    frame = frame.sort_values("datetime").drop_duplicates("datetime").reset_index(drop=True)
    return frame


def build_minute_features(frame):
    close = frame["close"].astype(float)
    volume = frame["volume"].astype(float)
    ret1 = close.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)
    ret5 = close.pct_change(5).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    ma5 = close.rolling(5, min_periods=1).mean()
    ma20 = close.rolling(20, min_periods=1).mean()
    vol_ma20 = volume.rolling(20, min_periods=1).mean().replace(0, np.nan)
    intrabar = ((close - frame["open"]) / frame["open"].replace(0, np.nan)).fillna(0.0)
    bar_range = ((frame["high"] - frame["low"]) / close.replace(0, np.nan)).fillna(0.0)
    close_ma5 = (close / ma5 - 1).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    close_ma20 = (close / ma20 - 1).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    volume_ratio = (volume / vol_ma20 - 1).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    out = np.column_stack([ret1, ret5, intrabar, bar_range, close_ma5, close_ma20, volume_ratio])
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default="002600")
    parser.add_argument("--periods", nargs="+", choices=["1", "5", "15", "30", "60"],
                        default=["1", "5", "15", "30", "60"])
    parser.add_argument("--start", default="2026-01-01 09:30:00")
    parser.add_argument("--end", default=None)
    parser.add_argument("--out-dir", default="data/002600/minutes")
    args = parser.parse_args()

    try:
        import akshare as ak
    except ImportError as exc:
        raise SystemExit("独立运行此下载脚本需要先安装 akshare：pip install akshare；训练流程使用 BaoStock，不依赖 AkShare。") from exc

    end = args.end or pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for period in args.periods:
        raw = ak.stock_zh_a_hist_min_em(
            symbol=args.symbol, period=period,
            start_date=args.start, end_date=end, adjust=""
        )
        if raw is None or raw.empty:
            print(f"[WARN] {period}分钟：行情源未返回数据")
            continue
        frame = canonicalize(raw)
        if frame.empty:
            print(f"[WARN] {period}分钟：清洗后无有效数据")
            continue

        csv_path = out / f"{args.symbol}_{period}min_unadjusted.csv"
        npz_path = out / f"{args.symbol}_{period}min.npz"
        frame.to_csv(csv_path, index=False, encoding="utf-8-sig")
        arrays = {
            "timestamps": frame["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S").to_numpy(dtype="U19"),
            "symbol": np.asarray([args.symbol], dtype="U10"),
            "period_minutes": np.asarray([int(period)], dtype=np.int16),
            "features": build_minute_features(frame),
            "open": frame["open"].to_numpy(dtype=np.float64),
            "high": frame["high"].to_numpy(dtype=np.float64),
            "low": frame["low"].to_numpy(dtype=np.float64),
            "close": frame["close"].to_numpy(dtype=np.float64),
            "volume": frame["volume"].to_numpy(dtype=np.float64),
        }
        if "amount" in frame:
            arrays["amount"] = frame["amount"].to_numpy(dtype=np.float64)
        np.savez_compressed(npz_path, **arrays)
        item = {
            "period": period, "rows": len(frame),
            "start": str(frame["datetime"].iloc[0]),
            "end": str(frame["datetime"].iloc[-1]),
            "csv": str(csv_path), "npz": str(npz_path),
        }
        manifest.append(item)
        print(f"[OK] {period}分钟：{len(frame)}根，{item['start']} ~ {item['end']}")
    pd.DataFrame(manifest).to_json(out / "minute_manifest.json",
                                   orient="records", force_ascii=False, indent=2)
    if not manifest:
        raise RuntimeError("所有分钟周期均未获取到数据；请检查网络或行情源限制。")
    print(f"清单：{out / 'minute_manifest.json'}")


if __name__ == "__main__":
    main()
