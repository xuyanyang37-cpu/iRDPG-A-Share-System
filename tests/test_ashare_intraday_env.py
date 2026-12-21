import numpy as np
import pytest

from src.irdpg.env.ashare_intraday_env import AShareIntradayEnv


def make_env(**kwargs):
    timestamps = np.asarray([
        "2026-01-05 09:30:00", "2026-01-05 09:35:00",
        "2026-01-05 09:40:00", "2026-01-06 09:30:00",
        "2026-01-06 09:35:00",
    ])
    prices = np.full(5, 10.0)
    return AShareIntradayEnv(
        features=np.zeros((5, 3), dtype=np.float32),
        timestamps=timestamps, open_price=prices, high_price=prices * 1.01,
        low_price=prices * 0.99, close_price=prices, volume=np.full(5, 1000),
        initial_cash=100000, commission_rate=0, min_commission=0,
        stamp_tax_rate=0, transfer_fee_rate=0, slippage_rate=0,
        **kwargs
    )


def test_intraday_observation_and_step_contract():
    env = make_env()
    obs = env.reset()
    assert obs.shape == (7,)
    nxt, reward, terminated, truncated, info = env.step([0.5, 0.5])
    assert np.isfinite(nxt).all() and np.isfinite(reward)
    assert not terminated and not truncated
    assert info["shares"] > 0
    assert info["sellable_shares"] == 0


def test_t_plus_one_blocks_sale_until_next_trading_day():
    env = make_env()
    env.reset()
    env.step([1.0, 0.0])  # 在 1 月 5 日第二根 bar 买入
    _, _, _, _, same_day = env.step([0.0, 1.0])
    assert same_day["shares"] > 0
    assert same_day["sellable_shares"] == 0
    _, _, _, _, next_day = env.step([0.0, 1.0])
    assert next_day["shares"] == 0


def test_limit_up_and_limit_down_locks():
    up = np.zeros(5, dtype=bool)
    up[1] = True
    env = make_env(limit_up_locked=up)
    env.reset()
    _, _, _, _, info = env.step([1.0, 0.0])
    assert info["shares"] == 0

    down = np.zeros(5, dtype=bool)
    down[3] = True
    env = make_env(limit_down_locked=down)
    env.reset()
    env.step([1.0, 0.0])
    env.step([1.0, 0.0])
    _, _, _, _, info = env.step([0.0, 1.0])
    assert info["shares"] > 0


def test_rejects_duplicate_or_unsorted_timestamps():
    env = make_env()
    with pytest.raises(ValueError):
        AShareIntradayEnv(
            features=env.features,
            timestamps=["2026-01-05 09:30:00"] * 5,
            open_price=env.open, high_price=env.high,
            low_price=env.low, close_price=env.close,
        )
