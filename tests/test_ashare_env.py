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


def test_single_stock_action_selects_full_target_exposure_not_softmax_fraction():
    T,N,F=5,2,3
    prices=np.full((T,N),10.0)
    env=ASharePortfolioEnv(features=np.zeros((T,N,F),dtype=np.float32),
        open_price=prices,high_price=prices*1.01,low_price=prices*.99,close_price=prices,
        initial_cash=100000,max_positions=1,max_weight=1.0,
        commission_rate=0.0,min_commission=0.0,stamp_tax_rate=0.0,
        transfer_fee_rate=0.0,slippage_rate=0.0)
    projected=env._project(np.array([1.0/3,1.0/3,1.0/3],dtype=np.float32))
    assert np.array_equal(projected,np.array([1.0,0.0,0.0]))
    cash=env._project(np.array([0.1,0.2,0.7],dtype=np.float32))
    assert np.array_equal(cash,np.array([0.0,0.0,1.0]))
