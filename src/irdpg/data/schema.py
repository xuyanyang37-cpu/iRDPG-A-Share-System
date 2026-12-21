from typing import Iterable, List

import pandas as pd


BASE_COLUMNS = {"date", "symbol", "next_return"}


def validate_frame(frame: pd.DataFrame, feature_columns: Iterable[str]) -> pd.DataFrame:
    """Validate and sort panel data; does not generate features or returns."""
    required = BASE_COLUMNS | set(feature_columns)
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"数据缺少必要字段: {missing}")

    result = frame.copy()
    result["date"] = pd.to_datetime(result["date"], errors="raise")
    result["symbol"] = result["symbol"].astype(str)
    result["next_return"] = pd.to_numeric(result["next_return"], errors="coerce")
    for column in feature_columns:
        result[column] = pd.to_numeric(result[column], errors="coerce")

    result = result.dropna(subset=["date", "symbol", "next_return", *feature_columns])
    result = result.sort_values(["date", "symbol"]).reset_index(drop=True)

    duplicated = result.duplicated(["date", "symbol"])
    if duplicated.any():
        examples = result.loc[duplicated, ["date", "symbol"]].head(5).to_dict("records")
        raise ValueError(f"同一日期存在重复股票记录，例如: {examples}")
    return result


def build_asset_windows(
    frame: pd.DataFrame,
    feature_columns: List[str],
    sequence_length: int,
    max_assets: int,
):
    """Create date-aligned [assets, time, features] windows and next returns.

    This helper expects already-clean, point-in-time features. It deliberately
    does not infer survivorship-free universes or corporate-action adjustments.
    """
    dates = sorted(frame["date"].unique())
    windows, returns, symbols_by_date = [], [], []

    grouped = {symbol: group.set_index("date").sort_index()
               for symbol, group in frame.groupby("symbol")}

    for end_idx in range(sequence_length - 1, len(dates) - 1):
        end_date = dates[end_idx]
        next_date = dates[end_idx + 1]
        candidates = []
        for symbol, group in grouped.items():
            history = group.loc[group.index <= end_date].tail(sequence_length)
            if len(history) != sequence_length or end_date not in group.index:
                continue
            if next_date not in group.index:
                continue
            candidates.append((symbol, history, float(group.loc[next_date, "next_return"])))

        candidates = candidates[:max_assets]
        if not candidates:
            continue

        windows.append([
            item[1][feature_columns].to_numpy(dtype="float32")
            for item in candidates
        ])
        returns.append([item[2] for item in candidates])
        symbols_by_date.append([item[0] for item in candidates])

    return windows, returns, symbols_by_date
