"""Train/evaluate single-stock iRDPG on imported intraday NPZ bars.

Example:
  python examples/train_002600_intraday_irdpg.py --data data/002600/minutes/002600_5min.npz
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.irdpg.env.ashare_intraday_env import AShareIntradayEnv
from src.irdpg.experts.dual_thrust import dual_thrust_signals, hindsight_intraday_expert
from src.irdpg.rl.irdpg_agent import IRDPGAgent, IRDPGConfig
from src.irdpg.rl.irdpg_trainer import train_irdpg
from src.irdpg.evaluation.walk_forward import performance_metrics


def make_env(data, start, end):
    sl = slice(start, end)
    return AShareIntradayEnv(
        features=data["features"][sl], timestamps=data["timestamps"][sl],
        open_price=data["open"][sl], high_price=data["high"][sl],
        low_price=data["low"][sl], close_price=data["close"][sl],
        volume=data["volume"][sl], initial_cash=100_000.0,
        max_weight=1.0, episode_start=0, episode_end=end - start - 1,
    )


def build_training_labels(data):
    """Dual Thrust 示范与盘中 hindsight BC 标签分开生成。"""
    frame = pd.DataFrame({
        "date": pd.to_datetime(data["timestamps"]),
        "symbol": str(data.get("symbol", np.asarray(["002600"]))[0]),
        "open": data["open"], "high": data["high"],
        "low": data["low"], "close": data["close"],
    })
    signals = dual_thrust_signals(frame, lookback=20)
    demo = np.zeros((len(frame), 2), dtype=np.float32)
    demo[:, 1] = 1.0
    positions = signals["expert_position"].to_numpy(dtype=np.float32)
    demo[:, 0] = positions
    demo[:, 1] = 1.0 - positions

    bc = np.zeros_like(demo)
    for _, indices in frame.groupby(frame["date"].dt.date, sort=True).groups.items():
        idx = np.asarray(list(indices), dtype=np.int64)
        bc[idx] = hindsight_intraday_expert(
            data["open"][idx], data["high"][idx], data["low"][idx], data["close"][idx]
        )
    return demo, bc


def indexed_policy(env, weights):
    def policy(observation, previous_action):
        return weights[env.index].copy()
    return policy


def evaluate(agent, env):
    obs = env.reset()
    previous = np.zeros(agent.cfg.action_dim, dtype=np.float32)
    agent.reset_noise()
    equity = [env.equity]
    while True:
        action = agent.act(obs, previous, explore=False)
        obs, _, terminated, truncated, info = env.step(action)
        equity.append(float(info["equity"]))
        previous = action
        if terminated or truncated:
            break
    return np.asarray(equity, dtype=np.float64)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="分钟导入脚本生成的单周期 NPZ")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--demo-episodes", type=int, default=5)
    parser.add_argument("--pretrain-updates", type=int, default=30)
    parser.add_argument("--output", default="intraday_irdpg_oos.json")
    args = parser.parse_args()

    with np.load(args.data, allow_pickle=False) as raw:
        data = {key: raw[key].copy() for key in raw.files}
    T = len(data["close"])
    train_end = int(T * args.train_ratio)
    if train_end < 50 or T - train_end < 3:
        raise ValueError("分钟数据太短；训练区至少 50 根，测试区至少 3 根 K 线")
    train_data = {k: (v[:train_end] if isinstance(v, np.ndarray) and v.ndim > 0
                      and len(v) == T else v) for k, v in data.items()}
    demo, bc = build_training_labels(train_data)
    train_env = make_env(data, 0, train_end)
    demo_policy = indexed_policy(train_env, demo)
    bc_policy = indexed_policy(train_env, bc)

    import torch
    obs_dim = train_env.reset().shape[0]
    agent = IRDPGAgent(IRDPGConfig(
        obs_dim=obs_dim, action_dim=2, hidden_dim=64, num_layers=1,
        device="cuda" if torch.cuda.is_available() else "cpu",
    ))
    train_irdpg(
        agent, train_env, episodes=args.episodes, expert_policy=demo_policy,
        behavior_cloning_policy=bc_policy, demo_episodes=args.demo_episodes,
        pretrain_updates=args.pretrain_updates, batch_size=4,
        sequence_length=0, updates_per_episode=5, log_every=5,
    )

    # 测试从训练区最后一根 K 线收盘观察开始；首笔成交落在测试区第一根 K 线。
    test_env = make_env(data, train_end - 1, T)
    agent_equity = evaluate(agent, test_env)
    report = {
        "data": str(Path(args.data)),
        "bars": T, "train_bars": train_end, "test_bars": T - train_end,
        "train_end": str(data["timestamps"][train_end - 1]),
        "test_end": str(data["timestamps"][-1]),
        "iRDPG": performance_metrics(agent_equity),
        "note": (
            "单次时间切分研究结果；Dual Thrust 示范与 hindsight BC 仅由训练区生成。"
            "分钟环境为简化模拟器，未模拟盘口排队、部分成交、集合竞价和成交量冲击。"
            "需使用多段 walk-forward、多个随机种子及授权历史数据进一步验证。"
        ),
    }
    with open(args.output, "w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
