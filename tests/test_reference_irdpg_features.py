import numpy as np
import pandas as pd

from src.irdpg.features.reference_irdpg import (
    REFERENCE_MARKET_FEATURES,
    REFERENCE_INPUT_SIZE,
    append_reference_account_state,
    build_reference_market_features,
)


def _bars(n=300, volume_scale=1.0):
    dates = pd.date_range("2025-01-02 09:31", periods=n, freq="min")
    close = 4000 + np.arange(n, dtype=float) * 0.2 + np.sin(np.arange(n) / 8)
    return pd.DataFrame({
        "date": dates,
        "symbol": "000001.SZ",
        "open": close - 0.1,
        "high": close + 1.0,
        "low": close - 1.0,
        "close": close,
        "volume": (1000 + np.arange(n)) * volume_scale,
    })


def test_reference_feature_profile_is_12_market_plus_2_account_channels():
    result = build_reference_market_features(_bars())
    assert list(result.columns) == ["date", "symbol"] + REFERENCE_MARKET_FEATURES
    assert len(REFERENCE_MARKET_FEATURES) == 12
    market = result[REFERENCE_MARKET_FEATURES].dropna().to_numpy(dtype=np.float32)
    account = append_reference_account_state(
        market[-15:], np.zeros(15, dtype=np.float32), np.ones(15, dtype=np.float32)
    )
    assert account.shape == (15, REFERENCE_INPUT_SIZE)
    assert REFERENCE_INPUT_SIZE == 14


def test_volume_is_not_a_model_input():
    a = build_reference_market_features(_bars(volume_scale=1.0))
    b = build_reference_market_features(_bars(volume_scale=100.0))
    np.testing.assert_allclose(
        a[REFERENCE_MARKET_FEATURES].to_numpy(),
        b[REFERENCE_MARKET_FEATURES].to_numpy(),
        equal_nan=True,
    )


def test_ohlc_are_required_but_volume_is_optional():
    frame = _bars().drop(columns=["volume"])
    result = build_reference_market_features(frame)
    assert result[REFERENCE_MARKET_FEATURES].shape[1] == 12
