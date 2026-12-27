"""Train the 6-layer recurrent iRDPG portfolio on a deduplicated A-share panel."""
import argparse
import json
import random
from pathlib import Path
import sys
import time

# 以仓库根目录作为导入根，保证直接运行 examples 脚本时可导入 src。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch

from src.irdpg.env.ashare_portfolio_env import ASharePortfolioEnv
from src.irdpg.experts.dual_thrust import build_dual_thrust_expert_weights
from src.irdpg.rl.irdpg_agent import IRDPGAgent, IRDPGConfig
from src.irdpg.rl.irdpg_trainer import train_irdpg, indexed_weight_policy
from src.irdpg.evaluation.walk_forward import performance_metrics


def _git_commit():
    import os, subprocess
    if os.environ.get("GITHUB_SHA"): return os.environ["GITHUB_SHA"]
    try:
        return subprocess.check_output(["git","rev-parse","HEAD"],cwd=str(PROJECT_ROOT),text=True).strip()
    except Exception:
        return "unknown"

def _sha256(path):
    import hashlib
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda: f.read(1<<20), b""): h.update(chunk)
    return h.hexdigest()

def make_env(data, start, end, **kwargs):
    sl = slice(start, end)
    return ASharePortfolioEnv(
        features=data["features"][sl], open_price=data["open"][sl],
        high_price=data["high"][sl], low_price=data["low"][sl],
        close_price=data["close"][sl],
        suspended=data["suspended"][sl] if "suspended" in data else None,
        limit_up_locked=data["limit_up_locked"][sl] if "limit_up_locked" in data else None,
        limit_down_locked=data["limit_down_locked"][sl] if "limit_down_locked" in data else None,
        **kwargs
    )


def build_expert(data, train_end, max_positions, max_weight):
    symbols = [str(s) for s in data["symbols"]]
    rows = []
    dates = pd.to_datetime(data["dates"][:train_end])
    for j, symbol in enumerate(symbols):
        for t, date in enumerate(dates):
            rows.append({"date": date, "symbol": symbol,
                         "open": data["open"][t, j], "high": data["high"][t, j],
                         "low": data["low"][t, j], "close": data["close"][t, j]})
    frame = pd.DataFrame(rows)
    dates_out, ordered, weights = build_dual_thrust_expert_weights(
        frame, lookback=20, max_positions=max_positions, max_weight=max_weight)
    result = np.zeros((train_end, len(symbols) + 1), dtype=np.float32)
    result[:, -1] = 1.0
    date_index = {pd.Timestamp(d): i for i, d in enumerate(dates)}
    for row, date in enumerate(dates_out):
        target = date_index.get(pd.Timestamp(date))
        if target is None:
            continue
        result[target, :] = 0.0
        for j, symbol in enumerate(ordered):
            result[target, symbols.index(symbol)] = weights[row, j]
        result[target, -1] = weights[row, -1]
    return result


def evaluate(agent, env):
    obs = env.reset()
    agent.reset_noise()
    equity = [env.equity]
    actions = []
    execution = []
    while True:
        action = agent.act(obs, explore=False)
        actions.append(action.copy())
        obs, _, terminated, truncated, info = env.step(action)
        equity.append(float(info["equity"]))
        execution.append(info)
        if terminated or truncated:
            break
    return np.asarray(equity), np.asarray(actions), execution


def equal_weight_curve(env):
    env.reset()
    n = env.N
    action = np.zeros(n + 1, dtype=np.float32)
    k = min(env.max_positions, n) if env.max_positions > 0 else n
    if k:
        action[:k] = min(1.0 / k, env.max_weight)
    action[-1] = 1.0 - action[:-1].sum()
    curve = [env.equity]
    while True:
        _, _, terminated, truncated, info = env.step(action)
        curve.append(float(info["equity"]))
        if terminated or truncated:
            break
    return np.asarray(curve)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--train-ratio", type=float, default=0.8)
    p.add_argument("--test-end-ratio", type=float, default=1.0,
                   help="本滚动窗口测试集结束比例；与 train-ratio 配合形成扩展窗口")
    p.add_argument("--max-assets", type=int, default=100,
                   help="最多训练100只候选股；按训练期成交额排序，避免5000维组合Actor失控")
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--demo-episodes", type=int, default=10)
    p.add_argument("--pretrain-updates", type=int, default=50)
    p.add_argument("--updates-per-episode", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--hidden-dim", type=int, default=512)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--return-reward-weight", type=float, default=5.0)
    p.add_argument("--drawdown-penalty", type=float, default=2.0)
    p.add_argument("--price-mode", choices=["qfq","raw"], default="qfq",
                   help="qfq: 用 adj_factor 把价格还原为前复权序列（推荐）；raw: 原始不复权价")
    p.add_argument("--output", default="training-output/multistock/oos_report.json")
    a = p.parse_args()

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    raw = np.load(a.data, allow_pickle=True)
    data = {k: raw[k] for k in raw.files}
    T, dataset_N, F = data["features"].shape
    if dataset_N < 10:
        raise ValueError(f"有效股票只有 {dataset_N} 只，至少需要10只")
    if len(set(map(str, data["symbols"]))) != dataset_N:
        raise ValueError("股票池存在重复代码，拒绝训练")
    train_end = int(T * a.train_ratio)
    test_end = int(T * a.test_end_ratio)
    if not (0.0 < a.train_ratio < a.test_end_ratio <= 1.0):
        raise ValueError("必须满足 0 < train-ratio < test-end-ratio <= 1")
    if train_end < 60 or test_end - train_end < 20:
        raise ValueError("训练/样本外数据不足；至少需要60个训练日和20个测试日")
    if a.max_assets < 10 or a.max_assets > 100:
        raise ValueError("--max-assets 必须在10到100之间；组合Actor当前最多支持100只候选股")
    # 组合 Actor 输出 N+1 个动作；全市场数据先保留在数据集，再只用训练区流动性
    # 选股。优先用成交额，若数据源没有有效成交额则退回成交量，不读取测试期数据。
    def training_liquidity_score(key):
        values=np.asarray(data[key][:train_end],dtype=np.float64)
        valid=np.isfinite(values)&(values>0)
        if "suspended" in data:
            valid &= ~np.asarray(data["suspended"][:train_end],dtype=bool)
        count=valid.sum(axis=0)
        total=np.where(valid,values,0.0).sum(axis=0)
        score=np.divide(total,count,out=np.zeros(dataset_N,dtype=np.float64),where=count>0)
        return score
    if "amount" in data:
        liquidity_score=training_liquidity_score("amount")
        liquidity_method="highest mean daily traded amount within training dates only"
    else:
        liquidity_score=np.zeros(dataset_N,dtype=np.float64)
        liquidity_method="highest mean daily volume within training dates only"
    if not np.any(liquidity_score>0) and "volume" in data:
        liquidity_score=training_liquidity_score("volume")
        liquidity_method="highest mean daily volume within training dates only (amount unavailable)"
    if not np.any(liquidity_score>0):
        raise ValueError("训练期成交额/成交量均无有效正数，拒绝按股票代码顺序伪造流动性候选池")
    selected = np.argsort(liquidity_score)[::-1][:min(a.max_assets, dataset_N)]
    for key in ("features", "open", "high", "low", "close", "suspended", "limit_up_locked", "limit_down_locked", "volume", "amount", "adj_factor"):
        if key in data:
            data[key] = data[key][:, selected]
    data["symbols"] = np.asarray(data["symbols"])[selected]
    N = len(selected)
    if N < 10:
        raise ValueError(f"流动性筛选后只有 {N} 只股票，至少需要10只")

    # Corporate actions: unadjusted prices produce fake -50% moves on split/dividend
    # ex-dates. Apply the stored adjustment factor so fills and marking share one basis.
    if a.price_mode=="qfq":
        if "adj_factor" not in data:
            raise ValueError("数据集缺少 adj_factor，无法做前复权；请用 build_ashare_universe.py --adjust qfq 重新采集，或显式传 --price-mode raw 并接受除权失真")
        factor=np.asarray(data["adj_factor"],dtype=np.float64)
        factor=np.where(np.isfinite(factor)&(factor>0),factor,1.0)
        for key in ("open","high","low","close"):
            data[key]=np.asarray(data[key],dtype=np.float64)*factor
        price_basis="qfq-adjusted via adj_factor"
    else:
        price_basis="raw unadjusted (corporate actions NOT handled)"

    # Fit normalization on training dates only; no future-statistic leakage.
    train_x = np.asarray(data["features"][:train_end], dtype=np.float32)
    mean = train_x.reshape(-1, F).mean(axis=0)
    scale = train_x.reshape(-1, F).std(axis=0)
    scale[scale < 1e-6] = 1.0
    data["features"] = np.clip(
        (np.asarray(data["features"], dtype=np.float32) - mean) / scale,
        -10, 10).astype(np.float32)

    max_positions = min(10, N)
    max_weight = min(0.15, 1.0 / max_positions)
    train_env = make_env(data, 0, train_end, episode_start=0,
                         episode_end=train_end - 1,
                         max_positions=max_positions, max_weight=max_weight,
                         return_reward_weight=a.return_reward_weight,
                         drawdown_penalty=a.drawdown_penalty)
    expert_weights = build_expert(data, train_end, max_positions, max_weight)
    expert_policy = indexed_weight_policy(train_env, expert_weights)
    obs_dim = train_env.reset().shape[0]
    cfg = IRDPGConfig(obs_dim=obs_dim, action_dim=N + 1,
                      hidden_dim=a.hidden_dim, num_layers=a.num_layers,
                      device="cuda" if torch.cuda.is_available() else "cpu")
    agent = IRDPGAgent(cfg)
    agent.train()
    train_started=time.time()
    logs = train_irdpg(
        agent, train_env, episodes=a.episodes, expert_policy=expert_policy,
        behavior_cloning_policy=expert_policy, demo_episodes=a.demo_episodes,
        pretrain_updates=a.pretrain_updates, batch_size=a.batch_size,
        sequence_length=0, updates_per_episode=a.updates_per_episode,
        log_every=max(1, a.episodes // 5))

    train_seconds=time.time()-train_started
    # Dropout must be off during out-of-sample inference.
    agent.eval()
    # Chronological holdout: test actions and fills occur only after train_end.
    test_env = make_env(data, train_end - 1, test_end, episode_start=0,
                        episode_end=test_end - train_end,
                        max_positions=max_positions, max_weight=max_weight)
    equity, actions, execution = evaluate(agent, test_env)
    baseline_env = make_env(data, train_end - 1, test_end, episode_start=0,
                            episode_end=test_end - train_end,
                            max_positions=N, max_weight=1.0 / N)
    baseline = equal_weight_curve(baseline_env)
    execution_metrics = {
        "mean_cash_weight": float(np.mean([x["cash_weight"] for x in execution])),
        "mean_stock_exposure": float(np.mean([x["stock_exposure"] for x in execution])),
        "mean_active_positions": float(np.mean([x["active_positions"] for x in execution])),
        "mean_daily_turnover": float(np.mean([x["turnover"] for x in execution])),
        "annualized_turnover": float(np.mean([x["turnover"] for x in execution]) * 252.0),
        "total_buy_notional": float(sum(x["buy_notional"] for x in execution)),
        "total_sell_notional": float(sum(x["sell_notional"] for x in execution)),
        "max_actual_stock_weight": float(max(np.max(x["actual_weights"][:-1]) for x in execution)),
    }

    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    agent.save(out.parent / "irdpg_multistock_checkpoint.pt")
    np.savez_compressed(out.parent / "feature_normalization.npz",
                        mean=mean, scale=scale)
    report = {
        "algorithm": "iRDPG multi-asset portfolio research",
        "symbols": list(map(str, data["symbols"])), "symbol_count": N,
        "dataset_symbol_count": int(dataset_N),
        "candidate_selection": {"method":liquidity_method, "max_assets":int(a.max_assets), "selected_mean_liquidity_score":liquidity_score[selected].tolist()},
        "unique_symbol_count": len(set(map(str, data["symbols"]))),
        "feature_count": F, "hidden_dim": cfg.hidden_dim,
        "num_layers": cfg.num_layers, "episodes": a.episodes,
        "risk_reward": {"formula":"DSR + return_reward_weight * daily_return - drawdown_penalty * incremental_drawdown_increase",
                        "return_reward_weight":a.return_reward_weight,
                        "drawdown_penalty":a.drawdown_penalty},
        "demo_episodes": a.demo_episodes, "pretrain_updates": a.pretrain_updates,
        "train_dates": train_end, "oos_dates": test_end - train_end,
        "train_start": str(pd.to_datetime(data["dates"][0])),
        "train_end": str(pd.to_datetime(data["dates"][train_end - 1])),
        "test_start": str(pd.to_datetime(data["dates"][train_end])),
        "test_end": str(pd.to_datetime(data["dates"][test_end - 1])),
        "iRDPG": performance_metrics(equity),
        "executed_portfolio_metrics": execution_metrics,
        "equal_weight_rebalanced": performance_metrics(baseline),
        "oos_action_mean": actions.mean(axis=0).tolist(),
        "oos_stock_weight_std_mean": float(actions[:, :-1].std(axis=0).mean()),
        "oos_stock_weight_min": float(actions[:, :-1].min()),
        "oos_stock_weight_max": float(actions[:, :-1].max()),
        "training_log_tail": logs[-10:],
        "normalization_fit": "training dates only",
        "price_basis": price_basis,
        "provenance": {"git_commit": _git_commit(), "data_sha256": _sha256(a.data),
                       "torch_version": torch.__version__, "python": sys.version.split()[0],
                       "train_seconds": round(train_seconds, 1),
                       "seed": a.seed, "device": cfg.device,
                       "panel_symbols_before_selection": int(dataset_N)},
        "cost_model": {"commission_rate": 0.0003, "min_commission": 5.0,
                       "stamp_tax_rate": 0.0005, "transfer_fee_rate": 0.00001,
                       "slippage_rate": 0.001, "lot_size": 100},
        "benchmark_definition": "equal weight over selected symbols, rebalanced daily inside the same cost-bearing simulator",
        "baseline_reference": "2-layer GRU seed=42 single-holdout baseline is preserved in prior run 52129696909; this run is the 4-layer comparison, not a replacement.",
        "expert_labels": "causal Dual-Thrust only; no hindsight labels",
        "limitations": [
            "UNIVERSE IS NOT POINT-IN-TIME: index constituents are today's list applied back to the start date, which injects survivorship/look-ahead bias and inflates any OOS result.",
            "This is a universe-size-specific N+1 portfolio actor, not the existing 2-action Android per-stock ONNX model.",
            "A single chronological holdout is preliminary; multi-seed walk-forward and unseen-symbol tests remain required.",
            "OHLCV daily data does not contain Level-2 order book or institutional fund-flow data."
        ]
    }
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
