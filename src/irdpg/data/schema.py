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

    A fixed common universe is used across the generated sample so batches have
    a stable asset dimension. This is a research simplification; production
    code should model point-in-time membership and delistings explicitly.
    """
    dates = sorted(frame["date"].unique())
    if sequence_length < 1:
        raise ValueError("sequence_length 必须大于 0")

    grouped = {
        symbol: group.set_index("date").sort_index()
        for symbol, group in frame.groupby("symbol")
    }
    # Keep only symbols with complete observations for all dates in this CSV.
    # This avoids variable-size asset tensors in the baseline replay buffer.
    common_symbols = [
        symbol for symbol, group in grouped.items()
        if all(date in group.index for date in dates)
    ][:max_assets]

    if not common_symbols:
        raise ValueError(
            "没有股票覆盖 CSV 中全部日期。当前基线要求固定股票池和完整日期；"
            "请先按共同交易日对齐数据，或扩展为带资产掩码的变长股票池。"
        )

    windows, returns, symbols_by_date = [], [], []
    for end_idx in range(sequence_length - 1, len(dates) - 1):
        history_dates = dates[end_idx - sequence_length + 1:end_idx + 1]
        next_date = dates[end_idx + 1]
        state_assets, next_returns = [], []
        for symbol in common_symbols:
            group = grouped[symbol]
            history = group.loc[history_dates]
            state_assets.append(history[feature_columns].to_numpy(dtype="float32"))
            next_returns.append(float(group.loc[dates[end_idx], "next_return"]))

        windows.append(state_assets)
        returns.append(next_returns)
        symbols_by_date.append(list(common_symbols))

    return windows, returns, symbols_by_date
