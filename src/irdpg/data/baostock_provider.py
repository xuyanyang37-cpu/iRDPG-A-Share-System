"""Free BaoStock minute-bar provider for A-share research.

BaoStock supports 5/15/30/60-minute bars, not 1-minute bars.
1-minute bars are cache-only; missing data is never synthesized.
"""
from pathlib import Path
import time
import pandas as pd
import baostock as bs


def _symbol(code):
    code = str(code).zfill(6)
    return ("sh." if code.startswith(("5", "6", "9")) else "sz.") + code


def _empty():
    return pd.DataFrame(columns=["datetime", "open", "high", "low", "close", "volume", "amount"])


def fetch_baostock(symbol, period, start, end):
    """Fetch one BaoStock period and normalize its native fields."""
    if int(period) not in (5, 15, 30, 60):
        raise ValueError("BaoStock does not provide 1-minute bars")
    login = bs.login()
    if login.error_code != "0":
        raise RuntimeError(f"BaoStock login failed: {login.error_code} {login.error_msg}")
    try:
        rs = bs.query_history_k_data_plus(
            _symbol(symbol),
            "date,time,code,open,high,low,close,volume,amount",
            start_date=pd.Timestamp(start).strftime("%Y-%m-%d"),
            end_date=pd.Timestamp(end).strftime("%Y-%m-%d"),
            frequency=str(int(period)),
            adjustflag="3",
        )
        if rs.error_code != "0":
            raise RuntimeError(f"BaoStock {period}m query failed: {rs.error_code} {rs.error_msg}")
        rows = []
        while rs.next():
            rows.append(rs.get_row_data())
        if not rows:
            return _empty()
        frame = pd.DataFrame(rows, columns=rs.fields)
        # BaoStock time is YYYYMMDDHHMMSSsss. Preserve second precision.
        frame["datetime"] = pd.to_datetime(frame["time"].astype(str).str[:14],
                                           format="%Y%m%d%H%M%S", errors="coerce")
        for col in ("open", "high", "low", "close", "volume", "amount"):
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        frame = frame.dropna(subset=["datetime", "open", "high", "low", "close"])
        frame = frame[["datetime", "open", "high", "low", "close", "volume", "amount"]]
        return frame.sort_values("datetime").drop_duplicates("datetime").reset_index(drop=True)
    finally:
        bs.logout()


def load_or_fetch(symbol, period, start, end, data_dir):
    """Use cached 1m only; use BaoStock for 5/15/30/60 and merge cache."""
    folder = Path(data_dir)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{symbol}_{period}min_unadjusted.csv"
    old = pd.DataFrame()
    if path.exists():
        try:
            old = pd.read_csv(path, parse_dates=["datetime"])
        except Exception as exc:
            print(f"[WARN] {period}m cache unreadable: {exc}", flush=True)

    if int(period) == 1:
        if old.empty:
            print("[DATA] BaoStock has no 1m endpoint; no 1m cache found. Marking 1m unavailable.", flush=True)
            return _empty()
        fresh = old
        source = "local-cache"
    else:
        # Keep requests serial and gentle; a failed timeframe must not prevent
        # attempts for the remaining periods.
        time.sleep(2)
        fresh = fetch_baostock(symbol, period, start, end)
        source = "BaoStock"

    merged = pd.concat([old, fresh], ignore_index=True) if not old.empty else fresh.copy()
    if merged.empty:
        print(f"[WARN] {period}m returned no rows from {source}", flush=True)
        return _empty()
    merged["datetime"] = pd.to_datetime(merged["datetime"])
    merged = merged.drop_duplicates("datetime", keep="last").sort_values("datetime")
    merged = merged[(merged.datetime >= pd.Timestamp(start)) & (merged.datetime <= pd.Timestamp(end))]
    merged.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"[DATA] {period}m source={source} rows={len(merged)} "
          f"{merged.datetime.min()} -> {merged.datetime.max()}", flush=True)
    return merged.reset_index(drop=True)
