#!/usr/bin/env python3
"""Build 60-minute (default) qfq minute-bar dataset for the SSE50 + CSI300 universe.

The daily panel (`data/sse50_csi300/`) covers 2020-2026; free minute sources do
NOT offer that history. This script records the actual returned range per symbol
and never fabricates missing bars.

Source policy (validated on this network):
  - Eastmoney minute (`stock_zh_a_hist_min_em`): blocked (non-JSON / 503).
  - Tencent minute endpoint: not available in the installed akshare version.
  - Sina minute (`stock_zh_a_hist_min_sina`): works; supports qfq/hfq; each
    period is capped around 1970 bars. For 60-minute bars the lookback is about
    2 years; shorter periods cover even less history (see README/manifest note).

Output (per symbol, one NPZ) plus a manifest JSON, mirroring the daily layout:
  <data-dir>/minutes/<symbol>_<period>min.npz
  <data-dir>/minutes/minute_manifest.json
  <data-dir>/minutes/<symbol>_<period>min.csv  (optional, for inspection)
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

import akshare as ak


def retry_call(fn, *args, attempts=3, base_delay=1.0, **kwargs):
    last = None
    for attempt in range(attempts):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - provider errors are broad
            last = exc
            if attempt + 1 < attempts:
                wait = base_delay * (2 ** attempt)
                print(f"[RETRY] {getattr(fn, '__name__', fn)} attempt={attempt+1}/{attempts} "
                      f"error={str(exc)[:140]} wait={wait:.1f}s", flush=True)
                time.sleep(wait)
    raise last


def sina_symbol(code: str) -> str:
    """Map a bare 6-digit code to the Sina sh/sz prefixed symbol."""
    if code.startswith(("5", "6", "9")):
        return "sh" + code
    return "sz" + code


def normalize_minute(frame: pd.DataFrame) -> pd.DataFrame:
    if frame is None or frame.empty:
        raise RuntimeError("provider returned an empty minute frame")
    rename = {"day": "datetime", "时间": "datetime", "开盘": "open", "收盘": "close",
              "最高": "high", "最低": "low", "成交量": "volume", "成交额": "amount"}
    frame = frame.rename(columns=rename).copy()
    needed = ["datetime", "open", "high", "low", "close", "volume"]
    missing = [c for c in needed if c not in frame.columns]
    if missing:
        raise RuntimeError(f"minute frame missing fields {missing}; cols={list(frame.columns)}")
    frame["datetime"] = pd.to_datetime(frame["datetime"], errors="coerce")
    for col in frame.columns:
        if col != "datetime":
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.dropna(subset=["open", "high", "low", "close"])
    frame = frame[(frame["open"] > 0) & (frame["high"] > 0) & (frame["low"] > 0)
                  & (frame["close"] > 0) & (frame["high"] >= frame["low"])]
    frame = frame.sort_values("datetime").drop_duplicates("datetime", keep="last").reset_index(drop=True)
    if frame.empty:
        raise RuntimeError("minute frame empty after OHLC/order validation")
    return frame


def minute_features(frame: pd.DataFrame) -> np.ndarray:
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


def load_symbols(manifest_path: Path) -> list:
    meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    symbols = meta.get("symbols") or meta.get("loaded_symbols") or []
    if not symbols:
        raise RuntimeError(f"no symbols in {manifest_path}")
    return sorted(set(str(s) for s in symbols))


def fetch_one(code: str, period: str, adjust: str) -> pd.DataFrame:
    frame = retry_call(ak.stock_zh_a_hist_min_sina,
                       symbol=sina_symbol(code), period=period, adjust=adjust,
                       attempts=3, base_delay=1.0)
    return normalize_minute(frame)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--symbols-manifest", default="data/sse50_csi300/universe_manifest.json",
                   help="daily universe manifest JSON; minute dataset reuses its symbols")
    p.add_argument("--data-dir", default="data/sse50_csi300")
    p.add_argument("--period", default="60", choices=["1", "5", "15", "30", "60"],
                   help="Sina minute period; 60m covers the longest history (~2y)")
    p.add_argument("--adjust", choices=["qfq", "hfq", ""], default="qfq",
                   help="qfq matches the daily data-v1 basis")
    p.add_argument("--delay", type=float, default=0.3)
    p.add_argument("--max-stocks", type=int, default=291)
    p.add_argument("--keep-csv", action="store_true", help="also dump per-symbol CSV for inspection")
    a = p.parse_args()

    symbols = load_symbols(Path(a.symbols_manifest))[: a.max_stocks]
    out_dir = Path(a.data_dir) / "minutes"
    out_dir.mkdir(parents=True, exist_ok=True)

    per_symbol = []
    failures = []
    total_rows = 0
    for i, code in enumerate(symbols, 1):
        record = {"symbol": code, "period": a.period, "adjust": a.adjust, "provider": "Sina"}
        try:
            frame = fetch_one(code, a.period, a.adjust)
            arrays = {
                "timestamps": frame["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S").to_numpy(dtype="U19"),
                "symbol": np.asarray([code], dtype="U10"),
                "period_minutes": np.asarray([int(a.period)], dtype=np.int16),
                "features": minute_features(frame),
                "open": frame["open"].to_numpy(dtype=np.float64),
                "high": frame["high"].to_numpy(dtype=np.float64),
                "low": frame["low"].to_numpy(dtype=np.float64),
                "close": frame["close"].to_numpy(dtype=np.float64),
                "volume": frame["volume"].to_numpy(dtype=np.float64),
            }
            if "amount" in frame.columns:
                arrays["amount"] = frame["amount"].to_numpy(dtype=np.float64)
            npz_path = out_dir / f"{code}_{a.period}min.npz"
            np.savez_compressed(npz_path, **arrays)
            record.update({
                "rows": int(len(frame)),
                "start": str(frame["datetime"].iloc[0]),
                "end": str(frame["datetime"].iloc[-1]),
                "npz": str(npz_path),
            })
            if a.keep_csv:
                csv_path = out_dir / f"{code}_{a.period}min.csv"
                frame.to_csv(csv_path, index=False, encoding="utf-8-sig")
                record["csv"] = str(csv_path)
            total_rows += len(frame)
            per_symbol.append(record)
            print(f"[MIN] {i}/{len(symbols)} {code} rows={len(frame)} "
                  f"{record['start']} ~ {record['end']}", flush=True)
        except Exception as exc:  # noqa: BLE001
            record["error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
            failures.append(record)
            print(f"[DATA-ERROR] {i}/{len(symbols)} {code}: {record['error']}", flush=True)
        time.sleep(a.delay)

    manifest = {
        "symbols": [r["symbol"] for r in per_symbol],
        "symbol_count": len(per_symbol),
        "failed_symbol_count": len(failures),
        "period_minutes": int(a.period),
        "adjust": a.adjust,
        "provider": "Sina (stock_zh_a_hist_min_sina)",
        "feature_count": 7,
        "total_minute_rows": total_rows,
        "history_note": ("Free minute history is range-limited; each series is capped around "
                         "1970 bars. 60m covers ~2 years; shorter periods cover less. The "
                         "2020-2026 window only exists in the daily panel. No missing bars "
                         "are fabricated; per-symbol actual range is recorded below."),
        "per_symbol": per_symbol,
        "failures": failures,
    }
    (out_dir / "minute_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"ok": len(per_symbol), "failed": len(failures),
                      "total_rows": total_rows, "manifest": str(out_dir / "minute_manifest.json")},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
