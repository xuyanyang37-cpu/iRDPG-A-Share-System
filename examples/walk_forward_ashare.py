"""Expanding-window out-of-sample comparison for A-share iRDPG.

Input NPZ schema is documented in train_ashare_irdpg.py. Each fold trains only
on observations strictly before its test interval; the previous close is kept
only as the test environment's initial observation.
"""
import argparse
import json
import numpy as np
import pandas as pd
from src.irdpg.env.ashare_portfolio_env import ASharePortfolioEnv
from src.irdpg.experts.dual_thrust import build_dual_thrust_expert_weights,hindsight_portfolio_targets
from src.irdpg.rl.irdpg_agent import IRDPGAgent,IRDPGConfig
from src.irdpg.rl.irdpg_trainer import train_irdpg,indexed_weight_policy
from src.irdpg.evaluation.walk_forward import performance_metrics

def env_from(data,start,end,n_positions,max_weight):
    sl=slice(start,end)
    optional={k:data[k][sl] for k in ("suspended","limit_up_locked","limit_down_locked") if k in data}
    return ASharePortfolioEnv(data["features"][sl],data["open"][sl],data["high"][sl],
        data["low"][sl],data["close"][sl],max_positions=n_positions,max_weight=max_weight,**optional)

def make_teacher_weights(data,fit_end,max_positions=3,max_weight=None):
    max_positions=min(int(max_positions),len(data["symbols"]))
    max_weight=(1.0/max_positions) if max_weight is None else float(max_weight)
    dates=pd.to_datetime(data["dates"][:fit_end]); symbols=[str(s) for s in data["symbols"]]
    records=[]
    for j,s in enumerate(symbols):
        for t,date in enumerate(dates):
            records.append({"date":date,"symbol":s,"open":data["open"][t,j],
                "high":data["high"][t,j],"low":data["low"][t,j],"close":data["close"][t,j]})
    frame=pd.DataFrame(records)
    _,ordered,w=build_dual_thrust_expert_weights(frame,lookback=20,
        max_positions=max_positions,max_weight=max_weight)
    demo=np.zeros((fit_end,len(symbols)+1),dtype=np.float32)
    for k,s in enumerate(ordered): demo[:,symbols.index(s)]=w[:,k]
    demo[:,-1]=w[:,-1]
    bc=hindsight_portfolio_targets(data["high"][:fit_end],data["low"][:fit_end],
        data["close"][:fit_end],max_positions=max_positions,
        max_weight=max_weight)
    return demo,bc

def run_policy(agent,env):
    obs=env.reset(); prev=np.zeros(agent.cfg.action_dim,dtype=np.float32)
    agent.reset_noise(); equity=[env.equity]
    while True:
        action=agent.act(obs,prev,explore=False)
        obs,_,term,trunc,info=env.step(action); prev=action
        equity.append(float(info["equity"]))
        if term or trunc: break
    return np.asarray(equity)

def run_equal_weight(env):
    obs=env.reset(); n=env.N; k=min(n,env.max_positions)
    action=np.zeros(n+1,dtype=np.float32)
    action[:k]=min(1.0/k,env.max_weight); action[-1]=1-action[:-1].sum()
    equity=[env.equity]
    while True:
        obs,_,term,trunc,info=env.step(action); equity.append(float(info["equity"]))
        if term or trunc: break
    return np.asarray(equity)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",required=True)
    ap.add_argument("--min-train-periods",type=int,default=756)
    ap.add_argument("--test-periods",type=int,default=126)
    ap.add_argument("--step-periods",type=int,default=126)
    ap.add_argument("--episodes",type=int,default=80)
    ap.add_argument("--demo-episodes",type=int,default=10)
    ap.add_argument("--pretrain-updates",type=int,default=100)
    ap.add_argument("--output",default="ashare_walk_forward.json")
    ap.add_argument("--max-positions",type=int,default=3,help="组合最大持股数（硬上限3）")
    args=ap.parse_args()
    raw=np.load(args.data,allow_pickle=True); data={k:raw[k] for k in raw.files}
    T,N,F=data["features"].shape
    if not 1 <= args.max_positions <= 3:
        raise ValueError("--max-positions 必须在 1 到 3 之间")
    if N>100:
        raise ValueError("此研究版仅支持预先筛选的最多100只候选股；5000只全市场需先做独立候选排序，不能直接作为Actor动作维度。")
    folds=[]; test_start=args.min_train_periods; fold=0
    npos=min(args.max_positions,N); maxw=1.0/npos
    while test_start+args.test_periods<=T:
        fold+=1; fit_end=test_start; test_end=test_start+args.test_periods
        train_env=env_from(data,0,fit_end,npos,maxw)
        demo_w,bc_w=make_teacher_weights(data,fit_end,npos,maxw)
        demo_policy=indexed_weight_policy(train_env,demo_w)
        bc_policy=indexed_weight_policy(train_env,bc_w)
        obs_dim=train_env.reset().shape[0]
        cfg=IRDPGConfig(obs_dim=obs_dim,action_dim=N+1,hidden_dim=128,num_layers=1)
        agent=IRDPGAgent(cfg)
        train_irdpg(agent,train_env,episodes=args.episodes,expert_policy=demo_policy,
            behavior_cloning_policy=bc_policy,demo_episodes=args.demo_episodes,
            pretrain_updates=args.pretrain_updates,batch_size=8,sequence_length=0,
            updates_per_episode=10,log_every=0)
        # Start from the final in-sample close; first fill is at first OOS open.
        test_env=env_from(data,fit_end-1,test_end,npos,maxw)
        agent_curve=run_policy(agent,test_env)
        base_env=env_from(data,fit_end-1,test_end,npos,maxw)
        baseline_curve=run_equal_weight(base_env)
        folds.append({"fold":fold,"train_end":str(pd.to_datetime(data["dates"][fit_end-1])),
            "test_start":str(pd.to_datetime(data["dates"][fit_end])),
            "test_end":str(pd.to_datetime(data["dates"][test_end-1])),
            "iRDPG":performance_metrics(agent_curve),
            "equal_weight_rebalanced":performance_metrics(baseline_curve)})
        print(f"fold {fold}: iRDPG={folds[-1]['iRDPG']} baseline={folds[-1]['equal_weight_rebalanced']}")
        test_start+=args.step_periods
    if not folds: raise ValueError("数据长度不足，无法生成 walk-forward 测试折")
    report={"folds":folds,"summary":{
        "iRDPG_mean_oos_return":float(np.mean([x["iRDPG"]["total_return"] for x in folds])),
        "equal_weight_mean_oos_return":float(np.mean([x["equal_weight_rebalanced"]["total_return"] for x in folds])),
        "iRDPG_mean_oos_sharpe":float(np.mean([x["iRDPG"]["annualized_sharpe"] for x in folds])),
        "equal_weight_mean_oos_sharpe":float(np.mean([x["equal_weight_rebalanced"]["annualized_sharpe"] for x in folds]))},
        "warning":"Fixed hyperparameters; each test fold is strictly later than its training data. This is a research comparison, not a guarantee of future performance."}
    with open(args.output,"w",encoding="utf-8") as f: json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=="__main__": main()
