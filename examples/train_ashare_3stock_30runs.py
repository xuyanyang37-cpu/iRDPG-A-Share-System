"""30-run three-stock iRDPG walk-forward training.

Six expanding windows x five seeds. Each window has separate train/validation/test
periods; early stopping uses validation CAGR + 0.5 * validation max drawdown.
The test interval is never used for model selection.
"""
import argparse, json, os, random, time, sys
from pathlib import Path

# Running a file under examples/ sets sys.path[0] to examples/, not the repo root.
# Add the checkout root explicitly so `from src...` works in GitHub Actions and locally.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
import numpy as np
import pandas as pd
import torch
from src.irdpg.env.ashare_portfolio_env import ASharePortfolioEnv
from src.irdpg.experts.dual_thrust import build_dual_thrust_expert_weights, hindsight_portfolio_targets
from src.irdpg.rl.irdpg_agent import IRDPGAgent, IRDPGConfig
from src.irdpg.rl.irdpg_trainer import collect_episode, indexed_weight_policy
from src.irdpg.evaluation.walk_forward import performance_metrics

SEEDS = [7, 21, 42, 77, 123]
MAX_POSITIONS = 3
MAX_EPISODES = 500
EVAL_EVERY = 5
PATIENCE_EVALS = 5  # 5 x 5 episodes = 25 episodes without improvement

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def make_env(data, start, end, max_positions=MAX_POSITIONS):
    sl = slice(start, end)
    optional = {k: data[k][sl] for k in ("suspended", "limit_up_locked", "limit_down_locked") if k in data}
    npos = min(max_positions, data["close"].shape[1])
    return ASharePortfolioEnv(
        features=data["features"][sl], open_price=data["open"][sl],
        high_price=data["high"][sl], low_price=data["low"][sl], close_price=data["close"][sl],
        max_positions=npos, max_weight=1.0/npos, **optional)

def teacher_targets(data, fit_end, npos):
    symbols = [str(s) for s in data["symbols"]]
    dates = pd.to_datetime(data["dates"][:fit_end])
    rows = []
    for j, symbol in enumerate(symbols):
        for t, date in enumerate(dates):
            rows.append({"date": date, "symbol": symbol, "open": data["open"][t,j],
                         "high": data["high"][t,j], "low": data["low"][t,j],
                         "close": data["close"][t,j]})
    frame = pd.DataFrame(rows)
    _, ordered, weights = build_dual_thrust_expert_weights(
        frame, lookback=20, max_positions=min(npos, len(symbols)),
        max_weight=1.0/min(npos, len(symbols)))
    demo = np.zeros((fit_end, len(symbols)+1), dtype=np.float32)
    for k, symbol in enumerate(ordered): demo[:, symbols.index(symbol)] = weights[:,k]
    demo[:,-1] = weights[:,-1]
    bc = hindsight_portfolio_targets(data["high"][:fit_end], data["low"][:fit_end],
        data["close"][:fit_end], max_positions=min(npos,len(symbols)),
        max_weight=1.0/min(npos,len(symbols)))
    return demo, bc

def evaluate(agent, env):
    obs = env.reset(); agent.reset_noise(); agent.eval()
    equity = [float(env.equity)]
    while True:
        action = agent.act(obs, explore=False)
        obs, _, term, trunc, info = env.step(action)
        equity.append(float(info["equity"]))
        if term or trunc: break
    return np.asarray(equity, dtype=np.float64)

def save_weights(agent, path, meta):
    torch.save({"rnn":agent.rnn.state_dict(), "actor":agent.actor.state_dict(),
                "critic":agent.critic.state_dict(), "config":vars(agent.cfg), "meta":meta}, path)

def train_one(data, fold, seed, fit_end, val_end, test_end, outdir, device):
    seed_all(seed)
    n_assets = len(data["symbols"]); npos = min(MAX_POSITIONS, n_assets)
    train_env = make_env(data, 0, fit_end)
    demo_w, bc_w = teacher_targets(data, fit_end, npos)
    demo_policy = indexed_weight_policy(train_env, demo_w)
    bc_policy = indexed_weight_policy(train_env, bc_w)
    obs_dim = train_env.reset().shape[0]
    cfg = IRDPGConfig(obs_dim=obs_dim, action_dim=n_assets+1,
                      hidden_dim=512, num_layers=4, device=device)
    agent = IRDPGAgent(cfg)
    val_env = make_env(data, fit_end-1, val_end)
    test_env = make_env(data, val_end-1, test_end)
    best_score = -float("inf"); best_episode = 0; stale = 0
    run_dir = Path(outdir)/f"fold{fold}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    best_path = run_dir/"best_checkpoint.pt"
    history = []
    # Expert demonstration buffer is built only from the training interval.
    from src.irdpg.rl.irdpg_trainer import collect_episode
    for _ in range(10):
        demo, _ = collect_episode(train_env, agent, demo_policy, use_expert=True,
                                  explore=False, behavior_cloning_policy=bc_policy)
        agent.replay.add_episode(demo, is_demo=True)
    for _ in range(100): agent.update(batch_size=8, sequence_length=0)
    for episode in range(1, MAX_EPISODES+1):
        # Validation switches modules to eval(); restore dropout/training mode.
        agent.train()
        rollout, reward = collect_episode(train_env, agent, demo_policy, use_expert=False,
                                          explore=True, behavior_cloning_policy=bc_policy)
        agent.replay.add_episode(rollout, is_demo=False)
        updates = [agent.update(batch_size=8, sequence_length=0) for _ in range(10)]
        valid_updates = [u for u in updates if u]
        row = {"episode":episode, "train_reward":float(reward)}
        if valid_updates:
            row.update({k:float(np.mean([u[k] for u in valid_updates])) for k in valid_updates[0]})
        history.append(row)
        if episode % EVAL_EVERY == 0:
            val_curve = evaluate(agent, val_env)
            val_metrics = performance_metrics(val_curve)
            score = float(val_metrics["cagr"] + 0.5*val_metrics["max_drawdown"])
            row.update({"validation_score":score, "validation_cagr":val_metrics["cagr"],
                        "validation_mdd":val_metrics["max_drawdown"]})
            if score > best_score + 1e-8:
                best_score, best_episode, stale = score, episode, 0
                save_weights(agent, best_path, {"fold":fold,"seed":seed,"episode":episode,
                    "max_positions":npos,"validation":val_metrics})
            else:
                stale += 1
            print(json.dumps({"fold":fold,"seed":seed,"episode":episode,
                "best_episode":best_episode,"stale_checks":stale,"val_score":score},ensure_ascii=False), flush=True)
            if stale >= PATIENCE_EVALS: break
    if not best_path.exists(): save_weights(agent, best_path, {"fold":fold,"seed":seed,"episode":episode,"max_positions":npos})
    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    agent.rnn.load_state_dict(ckpt["rnn"]); agent.actor.load_state_dict(ckpt["actor"])
    agent.critic.load_state_dict(ckpt["critic"])
    test_curve = evaluate(agent, test_env)
    metrics = performance_metrics(test_curve)
    report = {"fold":fold,"seed":seed,"train_end":str(pd.to_datetime(data["dates"][fit_end-1])),
        "validation_start":str(pd.to_datetime(data["dates"][fit_end])),
        "validation_end":str(pd.to_datetime(data["dates"][val_end-1])),
        "test_start":str(pd.to_datetime(data["dates"][val_end])),
        "test_end":str(pd.to_datetime(data["dates"][test_end-1])),
        "best_episode":best_episode,"episodes_run":episode,"max_positions":npos,
        "validation_best_score":best_score,"oos":metrics,
        "checkpoint":str(best_path)}
    (run_dir/"history.json").write_text(json.dumps(history,ensure_ascii=False,indent=2))
    (run_dir/"result.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print("RUN_RESULT "+json.dumps(report,ensure_ascii=False), flush=True)
    return report

def smoke_test(data, device):
    """Exercise env, both expert-label paths, replay, and one GRU update before the long run."""
    n=min(3, len(data["symbols"]))
    if n < 1 or data["features"].shape[0] < 40:
        raise ValueError("smoke test requires at least one stock and 40 trading days")
    sample={k:(v[:40,:n] if k in ("features","open","high","low","close") else v[:n] if k=="symbols" else v[:40] if k=="dates" else v[:40,:n])
            for k,v in data.items()}
    env=make_env(sample,0,40)
    demo_w,bc_w=teacher_targets(sample,40,n)
    demo_policy=indexed_weight_policy(env,demo_w)
    bc_policy=indexed_weight_policy(env,bc_w)
    obs_dim=env.reset().shape[0]
    cfg=IRDPGConfig(obs_dim=obs_dim,action_dim=n+1,hidden_dim=512,num_layers=4,device=device)
    agent=IRDPGAgent(cfg)
    for _ in range(2):
        rollout,_=collect_episode(env,agent,demo_policy,use_expert=True,explore=False,
                                  behavior_cloning_policy=bc_policy)
        agent.replay.add_episode(rollout,is_demo=True)
    update=agent.update(batch_size=2,sequence_length=0)
    if update is None:
        raise RuntimeError("smoke test failed: replay update returned None")
    print(json.dumps({"smoke_test":"passed","stocks":n,"days":40,
                      "obs_dim":obs_dim,"action_dim":n+1,"update":update},
                     ensure_ascii=False),flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--output", default="training-output/three-stock-30runs")
    ap.add_argument("--min-train-periods", type=int, default=756)
    ap.add_argument("--validation-periods", type=int, default=126)
    ap.add_argument("--test-periods", type=int, default=126)
    ap.add_argument("--step-periods", type=int, default=126)
    ap.add_argument("--folds", type=int, default=6)
    args=ap.parse_args()
    raw=np.load(args.data, allow_pickle=True)
    data={k:raw[k] for k in raw.files}
    T,N,_=data["features"].shape
    required=args.min_train_periods+args.validation_periods+args.test_periods+(args.folds-1)*args.step_periods
    if T < required: raise ValueError(f"数据长度不足：T={T}，6窗口至少需要 {required} 个交易日")
    device="cuda" if torch.cuda.is_available() else "cpu"
    print(json.dumps({"device":device,"gpu":torch.cuda.get_device_name(0) if device=="cuda" else None,
        "assets":N,"max_positions":MAX_POSITIONS,"seeds":SEEDS,"folds":args.folds,
        "episodes_cap":MAX_EPISODES,"early_stop_patience_episodes":25},ensure_ascii=False),flush=True)
    smoke_test(data, device)
    results=[]
    progress_path=Path(args.output)/"progress.json"
    Path(args.output).mkdir(parents=True,exist_ok=True)
    for fold in range(1,args.folds+1):
        fit_end=args.min_train_periods+(fold-1)*args.step_periods
        val_end=fit_end+args.validation_periods
        test_end=val_end+args.test_periods
        for seed in SEEDS:
            print(json.dumps({"event":"RUN_START","fold":fold,"seed":seed,
                              "completed":len(results),"expected":args.folds*len(SEEDS)},
                             ensure_ascii=False),flush=True)
            report=train_one(data,fold,seed,fit_end,val_end,test_end,args.output,device)
            results.append(report)
            progress={"runs_completed":len(results),"runs_expected":args.folds*len(SEEDS),
                      "last_completed":{"fold":fold,"seed":seed},
                      "completed_runs":results}
            progress_path.write_text(json.dumps(progress,ensure_ascii=False,indent=2))
            print(json.dumps({"event":"RUN_COMPLETED","fold":fold,"seed":seed,
                              "completed":len(results),"expected":args.folds*len(SEEDS)},
                             ensure_ascii=False),flush=True)
    # Aggregate seeds within each window first; windows are the statistical units.
    fold_rows=[]
    for fold in range(1,args.folds+1):
        group=[r for r in results if r["fold"]==fold]
        fold_rows.append({"fold":fold,"seed_count":len(group),
            "mean_cagr":float(np.mean([r["oos"]["cagr"] for r in group])),
            "mean_mdd":float(np.mean([r["oos"]["max_drawdown"] for r in group])),
            "mean_sharpe":float(np.mean([r["oos"]["annualized_sharpe"] for r in group])),
            "mean_total_return":float(np.mean([r["oos"]["total_return"] for r in group]))})
    summary={"folds":fold_rows,"window_level_mean_cagr":float(np.mean([x["mean_cagr"] for x in fold_rows])),
        "window_level_std_cagr":float(np.std([x["mean_cagr"] for x in fold_rows],ddof=1)),
        "window_level_mean_mdd":float(np.mean([x["mean_mdd"] for x in fold_rows])),
        "window_level_mean_sharpe":float(np.mean([x["mean_sharpe"] for x in fold_rows])),
        "runs_completed":len(results),"runs_expected":args.folds*len(SEEDS),
        "aggregation":"seed mean within each fold, then equal-weight across folds"}
    Path(args.output).mkdir(parents=True,exist_ok=True)
    (Path(args.output)/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    (Path(args.output)/"all_runs.json").write_text(json.dumps(results,ensure_ascii=False,indent=2))
    print("FINAL_SUMMARY "+json.dumps(summary,ensure_ascii=False),flush=True)

if __name__=="__main__": main()
