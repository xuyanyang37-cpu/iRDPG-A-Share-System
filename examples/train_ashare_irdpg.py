"""Train/evaluate A-share iRDPG from a point-in-time NPZ panel.

NPZ keys:
 dates[T], symbols[N], features[T,N,F], open/high/low/close[T,N]
 optional suspended/limit_up_locked/limit_down_locked[T,N] boolean arrays.
Features must be computed causally (no future bars); prices must be executable,
unadjusted prices. This example uses a chronological holdout, not live trading.
"""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from src.irdpg.env.ashare_portfolio_env import ASharePortfolioEnv
from src.irdpg.experts.dual_thrust import build_dual_thrust_expert_weights
from src.irdpg.rl.irdpg_agent import IRDPGAgent,IRDPGConfig
from src.irdpg.rl.irdpg_trainer import train_irdpg,indexed_weight_policy
from src.irdpg.evaluation.walk_forward import performance_metrics

def make_env(data,start,end,**kwargs):
    sl=slice(start,end)
    return ASharePortfolioEnv(features=data["features"][sl],
        open_price=data["open"][sl],high_price=data["high"][sl],
        low_price=data["low"][sl],close_price=data["close"][sl],
        suspended=data.get("suspended",None)[sl] if "suspended" in data else None,
        limit_up_locked=data.get("limit_up_locked",None)[sl] if "limit_up_locked" in data else None,
        limit_down_locked=data.get("limit_down_locked",None)[sl] if "limit_down_locked" in data else None,
        **kwargs)

def build_dual_thrust_weights(data,train_end,lookback=20):
    dates=pd.to_datetime(data["dates"][:train_end])
    symbols=[str(s) for s in data["symbols"]]
    rows=[]
    for j,symbol in enumerate(symbols):
        for t,date in enumerate(dates):
            rows.append({"date":date,"symbol":symbol,"open":data["open"][t,j],
                         "high":data["high"][t,j],"low":data["low"][t,j],
                         "close":data["close"][t,j]})
    frame=pd.DataFrame(rows)
    _,sorted_symbols,sorted_w=build_dual_thrust_expert_weights(
        frame,lookback=lookback,max_positions=min(10,len(symbols)),
        max_weight=min(0.15,1.0/max(1,min(10,len(symbols)))))
    weights=np.zeros((train_end,len(symbols)+1),dtype=np.float32)
    for k,symbol in enumerate(sorted_symbols):
        weights[:,symbols.index(symbol)]=sorted_w[:,k]
    weights[:,-1]=sorted_w[:,-1]
    return weights

def evaluate_policy(agent,env):
    obs=env.reset()
    prev=np.zeros(agent.cfg.action_dim,dtype=np.float32)
    agent.reset_noise()
    equity=[env.equity]
    while True:
        action=agent.act(obs,prev,explore=False)
        obs,reward,terminated,truncated,info=env.step(action)
        equity.append(float(info["equity"]))
        prev=action
        if terminated or truncated: break
    return np.asarray(equity,dtype=np.float64)

def evaluate_equal_weight(env):
    obs=env.reset()
    n=env.N
    k=min(env.max_positions,n) if env.max_positions>0 else n
    action=np.zeros(n+1,dtype=np.float32)
    if k:
        action[:k]=min(1.0/k,env.max_weight)
    action[-1]=1.0-action[:-1].sum()
    equity=[env.equity]
    while True:
        obs,reward,terminated,truncated,info=env.step(action)
        equity.append(float(info["equity"]))
        if terminated or truncated: break
    return np.asarray(equity,dtype=np.float64)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",required=True,help="point-in-time market panel .npz")
    parser.add_argument("--train-ratio",type=float,default=0.8)
    parser.add_argument("--episodes",type=int,default=100)
    parser.add_argument("--demo-episodes",type=int,default=20)
    parser.add_argument("--pretrain-updates",type=int,default=200)
    parser.add_argument("--output",default="training-output/multistock/oos_report.json")
    parser.add_argument("--hidden-dim",type=int,default=512)
    parser.add_argument("--num-layers",type=int,default=6)
    parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args()
    import torch, random\n    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)\n    raw=np.load(args.data,allow_pickle=True)
    data={k:raw[k] for k in raw.files}
    T,N,F=data["features"].shape
    if N>100:
        raise ValueError("此研究版仅支持预先筛选的最多100只候选股；5000只全市场需先做独立候选排序，不能直接作为Actor动作维度。")
    train_end=int(T*args.train_ratio)
    if train_end<30 or T-train_end<3: raise ValueError("数据太短，无法训练与样本外测试")
    asset_max_weight = 1.0 if N == 1 else min(0.15, 1.0 / min(10, N))
    asset_max_positions = 1 if N == 1 else min(10, N)
    # Fit feature normalization on train dates only; reuse unchanged on OOS dates.\n    train_features=np.asarray(data["features"][:train_end],dtype=np.float32)\n    mean=train_features.reshape(-1,F).mean(axis=0)\n    scale=train_features.reshape(-1,F).std(axis=0); scale[scale<1e-6]=1.0\n    data["features"]=np.clip((np.asarray(data["features"],dtype=np.float32)-mean)/scale,-10,10).astype(np.float32)\n    train_env=make_env(data,0,train_end,episode_start=0,episode_end=train_end-1,
                       max_positions=asset_max_positions,max_weight=asset_max_weight)
    demo_weights=build_dual_thrust_weights(data,train_end)
    bc_weights=hindsight_portfolio_targets(data["high"][:train_end],
        data["low"][:train_end],data["close"][:train_end],
        max_positions=asset_max_positions,
        max_weight=asset_max_weight)
    demo_policy=indexed_weight_policy(train_env,demo_weights)
    bc_policy=demo_policy
    obs_dim=train_env.reset().shape[0]
    cfg=IRDPGConfig(obs_dim=obs_dim,action_dim=N+1,hidden_dim=args.hidden_dim,num_layers=args.num_layers,
                    device="cuda" if __import__("torch").cuda.is_available() else "cpu")
    agent=IRDPGAgent(cfg)
    train_irdpg(agent,train_env,episodes=args.episodes,expert_policy=demo_policy,
        behavior_cloning_policy=bc_policy,demo_episodes=args.demo_episodes,
        pretrain_updates=args.pretrain_updates,batch_size=8,sequence_length=0,
        updates_per_episode=10,log_every=10)
    # Include the final training date as the initial observation; all fills/returns
    # after that point belong strictly to the held-out test period.
    test_env=make_env(data,train_end-1,T,episode_start=0,episode_end=T-train_end,
                      max_positions=asset_max_positions,max_weight=asset_max_weight)
    agent_equity=evaluate_policy(agent,test_env)\n    # Record action dispersion on held-out observations to detect near-constant allocations.\n    obs=test_env.reset(); actions=[]; agent.reset_noise()\n    while True:\n        act=agent.act(obs,explore=False); actions.append(act.copy())\n        obs,_,term,trunc,_=test_env.step(act)\n        if term or trunc: break\n    action_matrix=np.asarray(actions,dtype=np.float64)
    baseline_env=make_env(data,train_end-1,T,episode_start=0,episode_end=T-train_end,
                          max_positions=N,max_weight=1.0/N)
    baseline_equity=evaluate_equal_weight(baseline_env)
    report={"algorithm":"iRDPG multi-asset portfolio research", "symbols":list(map(str,data["symbols"])),\n            "symbol_count":N,"feature_count":F,"hidden_dim":cfg.hidden_dim,"num_layers":cfg.num_layers,\n            "train_dates":train_end,"oos_dates":T-train_end,\n            "oos_action_mean":action_matrix.mean(axis=0).tolist(),\n            "oos_stock_weight_std_mean":float(action_matrix[:,:-1].std(axis=0).mean()),\n            "oos_stock_weight_min":float(action_matrix[:,:-1].min()),\n            "oos_stock_weight_max":float(action_matrix[:,:-1].max()),\n            "train_feature_mean":mean.tolist(),"train_feature_scale":scale.tolist(),\n            "train_end":str(pd.to_datetime(data["dates"][train_end-1])),
            "test_start":str(pd.to_datetime(data["dates"][train_end])),
            "test_end":str(pd.to_datetime(data["dates"][-1])),
            "iRDPG":performance_metrics(agent_equity),
            "equal_weight_rebalanced":performance_metrics(baseline_equity),
            "note":"Single chronological holdout; causal Dual-Thrust demonstrations only. This N+1 portfolio actor is universe-size-specific and is not the existing 2-action Android per-stock ONNX model. Use multiple seeds and walk-forward folds before drawing conclusions."}\n    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)\n    np.savez_compressed(out.parent/"feature_normalization.npz",mean=mean,scale=scale)\n    agent.save(out.parent/"irdpg_multistock_checkpoint.pt")
    with open(args.output,"w",encoding="utf-8") as f: json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=="__main__": main()
