import numpy as np
from src.irdpg.env.ashare_portfolio_env import ASharePortfolioEnv

def make_env():
    T,N,F=5,2,3
    prices=np.full((T,N),10.0)
    return ASharePortfolioEnv(features=np.zeros((T,N,F),dtype=np.float32),
        open_price=prices,high_price=prices*1.01,low_price=prices*.99,close_price=prices,
        initial_cash=100000,max_positions=2,max_weight=.5,commission_rate=0.0,
        min_commission=0.0,stamp_tax_rate=0.0,transfer_fee_rate=0.0,slippage_rate=0.0)

def test_a_share_env_observation_and_step_contract():
    env=make_env()
    obs=env.reset()
    assert obs.shape==(2*3+2+3,)
    nxt,reward,terminated,truncated,info=env.step(np.array([.4,.4,.2]))
    assert np.isfinite(nxt).all() and np.isfinite(reward)
    assert not terminated and not truncated
    assert info["equity"]>0

def test_t_plus_one_blocks_same_day_resale():
    env=make_env()
    env.reset()
    _,_,_,_,info=env.step(np.array([.5,0,.5]))
    assert info["shares"][0]>=100
    # Position bought at day 1; cannot be sold until day 2 execution.
    assert info["sellable_shares"][0]==0
    _,_,_,_,info2=env.step(np.array([0,0,1]))
    assert info2["shares"][0]==0

def test_limit_up_lock_blocks_buy():
    env=make_env()
    env.limit_up_locked[1,0]=True
    env.reset()
    _,_,_,_,info=env.step(np.array([.5,0,.5]))
    assert info["shares"][0]==0

def test_executed_portfolio_cash_exposure_and_turnover_metrics():
    env=make_env()
    env.reset()
    _,_,_,_,info=env.step(np.array([.4,.4,.2]))
    assert 0.0 <= info["cash_weight"] <= 1.0
    assert 0.0 <= info["stock_exposure"] <= 1.0
    assert np.isclose(info["cash_weight"] + info["stock_exposure"],1.0)
    assert info["active_positions"] == 2
    assert info["buy_notional"] > 0.0
    assert info["sell_notional"] == 0.0
    assert info["turnover"] > 0.0
    assert np.isclose(info["turnover"],info["traded_notional"]/100000.0)
