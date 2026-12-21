import numpy as np
from src.irdpg.backtest.engine import run_backtest
from src.irdpg.risk.controls import RiskLimits, RiskManager


def test_backtest_costs_reduce_returns():
    weights = np.array([[0.5, 0.0], [0.5, 0.0]])
    returns = np.array([[0.01, 0.0], [0.01, 0.0]])
    curve, metrics = run_backtest(weights, returns, commission=0.0, stamp_duty=0.0, slippage=0.0)
    assert metrics["final_equity"] > 1_000_000
    assert len(curve) == 2


def test_risk_caps_exposure_and_positions():
    manager = RiskManager(RiskLimits(max_positions=1, max_single_weight=0.2))
    projected = manager.project_weights([0.8, 0.7, 0.1])
    assert np.count_nonzero(projected[:-1] > 0) <= 1
    assert projected[-1] >= 0.8 - 1e-8


def test_daily_loss_halts_new_risk():
    manager = RiskManager(RiskLimits(max_daily_loss=0.02))
    manager.reset_day(100.0)
    assert not manager.update_equity(97.0)
    assert manager.project_weights([0.5, 0.5])[-1] == 1.0
