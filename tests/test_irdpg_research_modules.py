import numpy as np
import pandas as pd
from src.irdpg.rewards.differential_sharpe import DifferentialSharpeRatio
from src.irdpg.experts.dual_thrust import dual_thrust_signals,hindsight_intraday_expert,hindsight_portfolio_targets
from src.irdpg.evaluation.walk_forward import performance_metrics,expanding_splits

def test_dsr_is_finite_and_updates_moments():
    dsr=DifferentialSharpeRatio(eta=0.01)
    values=[dsr(x) for x in [0.01,-0.005,0.002,0.0]]
    assert np.isfinite(values).all()
    assert np.isfinite(dsr.alpha) and np.isfinite(dsr.beta)

def test_dual_thrust_uses_previous_bars_for_threshold():
    dates=pd.date_range("2024-01-01",periods=25)
    df=pd.DataFrame({"date":dates,"symbol":"600000",
                     "open":10.0,"high":10.1,"low":9.9,"close":10.0})
    result=dual_thrust_signals(df,lookback=5)
    assert result.buy_line.iloc[:5].isna().all()
    assert result.buy_line.iloc[5:].notna().all()

def test_hindsight_expert_is_simplex_and_training_label():
    a=hindsight_intraday_expert([10,10],[10,12],[9,10],[9.1,11.9])
    assert np.allclose(a.sum(axis=1),1.0)
    assert np.allclose(a[0],[1.0,0.0])
    assert np.allclose(a[1],[0.0,1.0])

def test_metrics_and_walk_forward_dates():
    m=performance_metrics([100,101,99,103])
    assert np.isfinite(list(m.values())[:6]).all()
    dates=pd.date_range("2020-01-01",periods=1000)
    splits=expanding_splits(dates,500,200,200,100)
    assert len(splits)==2
    assert len(splits[0][0])==500 and len(splits[0][1])==200 and len(splits[0][2])==200
    assert len(splits[1][0])==600 and len(splits[1][1])==200 and len(splits[1][2])==200

def test_hindsight_portfolio_targets_have_cash_and_simplex():
    high=np.array([[11.,12.],[11.,12.]])
    low=np.array([[9.,10.],[9.,10.]])
    close=np.array([[9.1,11.9],[9.2,11.8]])
    targets=hindsight_portfolio_targets(high,low,close,max_positions=2,max_weight=.6)
    assert targets.shape==(2,3)
    assert np.allclose(targets.sum(axis=1),1.0)
    assert np.all(targets>=0)


def test_hindsight_intraday_expert_matches_original_prophetic_long_only_mapping():
    # Original Prophetic: min(open) before max(open) -> long only between extrema.
    labels=hindsight_intraday_expert([10,8,9,12,11],[11,9,10,13,12],[9,7,8,11,10],[10,8,9,12,11])
    assert np.allclose(labels,[[0,1],[1,0],[1,0],[0,1],[0,1]])
