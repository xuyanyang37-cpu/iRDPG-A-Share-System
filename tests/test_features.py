import pandas as pd
from src.irdpg.features.technical import add_technical_features


def test_features_are_created_from_past_bars():
    rows = []
    for day in range(1, 25):
        rows.append({"date": f"2025-01-{day:02d}", "symbol": "000001.SZ",
                     "close": 10 + day * 0.1, "volume": 1000 + day * 10})
    result = add_technical_features(pd.DataFrame(rows))
    assert "ret_1" in result
    assert result.iloc[-1]["ret_1"] > 0
    assert pd.isna(result.iloc[0]["ret_1"])
