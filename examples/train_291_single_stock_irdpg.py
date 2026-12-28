"""Train a shared recurrent iRDPG policy over 291 A-shares with one-stock exposure.

The actor chooses one of N stocks or cash. The environment enforces max_positions=1,
100-share lots, T+1, fees, slippage and the supplied suspension/limit-lock masks.
Training uses randomized 128-session windows; replay performs truncated BPTT.
"""
import argparse
import json
import os
import random
from pathlib import Path
import sys

# Ensure the repository root is importable when this file is executed directly.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import torch

from src.irdpg.env.ashare_portfolio_env import ASharePortfolioEnv
from src.irdpg.experts.dual_thrust import (
    build_dual_thrust_expert_weights,
    hindsight_portfolio_targets,
)
from src.irdpg.rl.irdpg_agent import IRDPGAgent, IRDPGConfig
from src.irdpg.rl.irdpg_trainer import train_irdpg, indexed_weight_policy
from src.irdpg.evaluation.walk_forward import performance_metrics


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_features(raw, train_end):
    x = np.asarray(raw, dtype=np.float32)
    fit = x[:train_end]
    mean = np.nanmean(fit, axis=(0, 1), keepdims=True)
    std = np.nanstd(fit, axis=(0, 1), keepdims=True)
    mean = np.nan_to_num(mean, nan=0.0, posinf=0.0, neginf=0.0)
    std = np.where(np.isfinite(std) & (std > 1e-6), std, 1.0)
    z = (x - mean) / std
    z = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(z, -10.0, 10.0).astype(np.float32), mean.reshape(-1), std.reshape(-1)


def make_env(data, start, end, episode_length=None):
    sl = slice(start, end)
    optional = {
        key: data[key][sl]
        for key in ("suspended", "limit_up_locked", "limit_down_locked")
        if key in data
    }
    return ASharePortfolioEnv(
        features=data["features"][sl],
        open_price=data["open"][sl],
        high_price=data["high"][sl],
        low_price=data["low"][sl],
        close_price=data["close"][sl],
        max_positions=1,
        max_weight=1.0,
        episode_start=0,
        episode_end=end - start - 1,
        episode_length=episode_length,
        **optional,
    )


def make_expert_targets(data, train_end):
    dates = pd.to_datetime(data["dates"][:train_end])
    symbols = [str(s) for s in data["symbols"]]
    rows = []
    for j, symbol in enumerate(symbols):
        for t, date in enumerate(dates):
            rows.append({
                "date": date,
                "symbol": symbol,
                "open": float(data["open"][t, j]),
                "high": float(data["high"][t, j]),
                "low": float(data["low"][t, j]),
                "close": float(data["close"][t, j]),
            })
    frame = pd.DataFrame(rows)
    _, ordered_symbols, demo_sorted = build_dual_thrust_expert_weights(
        frame, lookback=20, max_positions=1, max_weight=1.0
    )
    demo = np.zeros((train_end, len(symbols) + 1), dtype=np.float32)
    for k, symbol in enumerate(ordered_symbols):
        demo[:, symbols.index(symbol)] = demo_sorted[:, k]
    demo[:, -1] = demo_sorted[:, -1]

    bc = hindsight_portfolio_targets(
        data["high"][:train_end],
        data["low"][:train_end],
        data["close"][:train_end],
        max_positions=1,
        max_weight=1.0,
    )
    return demo, bc


def run_policy(agent, env):
    obs = env.reset()
    agent.reset_noise()
    agent.eval()
    equity = [env.equity]
    actions = []
    while True:
        action = agent.act(obs, explore=False)
        obs, _, terminated, truncated, info = env.step(action)
        actions.append(np.asarray(info["target_weights"], dtype=np.float32))
        equity.append(float(info["equity"]))
        if terminated or truncated:
            break
    return np.asarray(equity), np.asarray(actions)


def run_single_stock_momentum(data, start, end):
    env = make_env(data, start, end)
    obs = env.reset()
    close = data["close"]
    n = close.shape[1]
    equity = [env.equity]
    actions = []
    while True:
        t = start + env.index
        action = np.zeros(n + 1, dtype=np.float32)
        if t >= 20:
            momentum = close[t] / np.maximum(close[t - 20], 1e-12) - 1.0
            momentum = np.where(np.isfinite(momentum), momentum, -np.inf)
            best = int(np.argmax(momentum))
            if momentum[best] > 0:
                action[best] = 1.0
            else:
                action[-1] = 1.0
        else:
            action[-1] = 1.0
        obs, _, terminated, truncated, info = env.step(action)
        actions.append(np.asarray(info["target_weights"], dtype=np.float32))
        equity.append(float(info["equity"]))
        if terminated or truncated:
            break
    return np.asarray(equity), np.asarray(actions)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--output-dir", default="artifacts/irdpg-single-stock")
    parser.add_argument("--train-ratio", type=float, default=0.80)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--demo-episodes", type=int, default=12)
    parser.add_argument("--pretrain-updates", type=int, default=30)
    parser.add_argument("--updates-per-episode", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--sequence-length", type=int, default=64)
    parser.add_argument("--episode-length", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=1024)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-end-index", type=int, default=None,
                        help="Exclusive training end index for rolling validation")
    parser.add_argument("--test-start-index", type=int, default=None,
                        help="Inclusive OOS test start index; permits a validation gap")
    parser.add_argument("--test-end-index", type=int, default=None,
                        help="Exclusive OOS test end index")
    parser.add_argument("--skip-checkpoint", action="store_true",
                        help="Skip large model/optimizer checkpoint in repeated validation runs")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    args = parser.parse_args()

    seed_everything(args.seed)
    raw = np.load(args.data, allow_pickle=True)
    data = {key: raw[key] for key in raw.files}
    required = {"dates", "symbols", "features", "open", "high", "low", "close"}
    missing = required - set(data)
    if missing:
        raise ValueError("NPZ 缺少字段: " + ", ".join(sorted(missing)))

    dates = np.asarray(data["dates"])
    symbols = np.asarray(data["symbols"]).astype(str)
    features = np.asarray(data["features"], dtype=np.float32)
    if features.ndim != 3:
        raise ValueError("features 必须是 [T,N,F]")
    t_count, n_assets, feature_dim = features.shape
    if n_assets != len(symbols) or n_assets != 291:
        raise ValueError(f"要求 291 只去重股票，实际 N={n_assets}, symbols={len(symbols)}")
    for key in ("open", "high", "low", "close"):
        if np.asarray(data[key]).shape != (t_count, n_assets):
            raise ValueError(f"{key} 形状必须是 [T,N]")
    train_end = int(args.train_end_index) if args.train_end_index is not None else int(t_count * args.train_ratio)
    test_start = int(args.test_start_index) if args.test_start_index is not None else train_end
    test_end = int(args.test_end_index) if args.test_end_index is not None else t_count
    if train_end <= max(252, args.episode_length + 2) or test_start < train_end or test_end <= test_start or test_end > t_count:
        raise ValueError("训练/验证/测试索引无效：必须满足 252 < train_end <= test_start < test_end <= T")
    if test_end - test_start < 30:
        raise ValueError("样本外测试区间至少需要30个交易日")

    normalized, feature_mean, feature_std = normalize_features(features, train_end)
    data["features"] = normalized
    train_env = make_env(data, 0, train_end, episode_length=args.episode_length)
    demo_weights, bc_weights = make_expert_targets(data, train_end)
    demo_policy = indexed_weight_policy(train_env, demo_weights)
    bc_policy = indexed_weight_policy(train_env, bc_weights)

    obs_dim = int(train_env.reset().shape[0])
    action_dim = n_assets + 1
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 CUDA，但当前运行器没有可用 CUDA GPU")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    config = IRDPGConfig(
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        gamma=0.95,
        tau=0.002,
        actor_lr=1e-4,
        critic_lr=1e-4,
        rnn_lr=1e-4,
        behavior_cloning=True,
        q_filter=False,
        actor_update_freq=3,
        device=device,
    )
    agent = IRDPGAgent(config)
    logs = train_irdpg(
        agent,
        train_env,
        episodes=args.episodes,
        expert_policy=demo_policy,
        behavior_cloning_policy=bc_policy,
        demo_episodes=args.demo_episodes,
        pretrain_updates=args.pretrain_updates,
        batch_size=args.batch_size,
        sequence_length=args.sequence_length,
        updates_per_episode=args.updates_per_episode,
        log_every=1,
    )

    test_env = make_env(data, test_start - 1, test_end)
    model_equity, model_actions = run_policy(agent, test_env)
    momentum_equity, momentum_actions = run_single_stock_momentum(data, test_start - 1, test_end)
    model_metrics = performance_metrics(model_equity)
    momentum_metrics = performance_metrics(momentum_equity)

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "irdpg_actor_critic.pt"
    if not args.skip_checkpoint:
        agent.save(str(checkpoint_path))
    np.savez_compressed(
        output / "feature_normalization.npz",
        mean=feature_mean,
        std=feature_std,
        symbols=symbols,
        feature_dim=np.asarray([feature_dim], dtype=np.int32),
    )
    np.savez_compressed(
        output / "oos_curves.npz",
        dates=dates[train_end - 1:],
        irdpg_equity=model_equity,
        momentum_equity=momentum_equity,
        irdpg_actions=model_actions,
        momentum_actions=momentum_actions,
    )
    report = {
        "algorithm": "Imitative Recurrent Deterministic Policy Gradient (iRDPG)",
        "training_mode": "actual off-policy RL with actor/critic TD updates",
        "universe_size": int(n_assets),
        "symbols": symbols.tolist(),
        "single_stock_constraint": {"max_positions": 1, "max_weight": 1.0, "cash_allowed": True},
        "data_period": {
            "start": str(pd.to_datetime(dates[0])),
            "train_end": str(pd.to_datetime(dates[train_end - 1])),
            "validation_start": str(pd.to_datetime(dates[train_end])) if test_start > train_end else None,
            "validation_end": str(pd.to_datetime(dates[test_start - 1])) if test_start > train_end else None,
            "test_start": str(pd.to_datetime(dates[test_start])),
            "test_end": str(pd.to_datetime(dates[test_end - 1])),
        },
        "architecture": {
            "input_dim": obs_dim,
            "market_feature_dim_per_stock": int(feature_dim),
            "gru_hidden_dim": args.hidden_dim,
            "gru_layers": args.num_layers,
            "action_dim": action_dim,
            "device": device,
        },
        "training": {
            "episodes": args.episodes,
            "demonstration_episodes": args.demo_episodes,
            "pretrain_updates": args.pretrain_updates,
            "updates_per_episode": args.updates_per_episode,
            "critic_update_steps": agent.update_steps,
            "actor_update_steps": agent.update_steps // config.actor_update_freq,
            "episode_length": args.episode_length,
            "bptt_sequence_length": args.sequence_length,
            "logs": logs,
        },
        "out_of_sample": {
            "iRDPG": model_metrics,
            "single_stock_20d_momentum": momentum_metrics,
            "model_mean_stock_exposure": float(model_actions[:, :-1].sum(axis=1).mean()),
            "model_cash_ratio": float(model_actions[:, -1].mean()),
            "model_active_days": int((model_actions[:, :-1].sum(axis=1) > 0.5).sum()),
            "model_switches": int(np.sum(np.argmax(model_actions[1:], axis=1) != np.argmax(model_actions[:-1], axis=1))) if len(model_actions) > 1 else 0,
            "model_max_simultaneous_positions": int((model_actions[:, :-1] > 1e-6).sum(axis=1).max()),
        },
        "limitations": [
            "data-v1 uses current SSE50/CSI300 constituents backfilled to 2020; survivorship/look-ahead bias remains",
            "daily-bar simulator is not an exchange-grade matching engine",
            "single chronological holdout is preliminary; multiple seeds and walk-forward folds are required",
            "not approved for live trading",
        ],
    }
    with open(output / "report.json", "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "symbols" and k != "training"}, ensure_ascii=False, indent=2))
    if not args.skip_checkpoint:
        print("CHECKPOINT:", checkpoint_path)
    else:
        print("CHECKPOINT: skipped for repeated validation run")
    print("REPORT:", output / "report.json")


if __name__ == "__main__":
    main()
