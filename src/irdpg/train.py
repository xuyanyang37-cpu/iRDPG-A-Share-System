import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim import Adam

from src.irdpg.config import load_config, resolve_device
from src.irdpg.data.schema import validate_frame, build_asset_windows
from src.irdpg.env.portfolio_env import PortfolioEnv
from src.irdpg.models.networks import PortfolioActor, PortfolioCritic
from src.irdpg.rl.replay_buffer import ReplayBuffer


def soft_update(target, source, tau):
    for target_param, source_param in zip(target.parameters(), source.parameters()):
        target_param.data.mul_(1.0 - tau).add_(source_param.data, alpha=tau)


def main():
    parser = argparse.ArgumentParser(description="A-share recurrent-window DDPG research baseline")
    parser.add_argument("--data", required=True, help="符合 README 数据契约的 CSV")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = resolve_device(cfg.get("device", "auto"))
    torch.manual_seed(int(cfg.get("seed", 42)))
    np.random.seed(int(cfg.get("seed", 42)))

    data_cfg, model_cfg, train_cfg, portfolio_cfg = (
        cfg["data"], cfg["model"], cfg["training"], cfg["portfolio"]
    )
    features = data_cfg["feature_columns"]
    frame = validate_frame(pd.read_csv(args.data), features)

    windows, returns, _ = build_asset_windows(
        frame, features, int(data_cfg["sequence_length"]), int(model_cfg["max_assets"])
    )
    if len(windows) < 3:
        raise RuntimeError("可用时间窗口不足；请检查 CSV 数据长度、日期对齐和股票覆盖")

    # Use chronological split: never shuffle the time axis.
    split = max(2, int(len(windows) * 0.8))
    train_windows, train_returns = windows[:split], returns[:split]
    feature_dim = len(features)
    hidden = int(model_cfg["hidden_size"])
    heads = int(model_cfg["attention_heads"])
    dropout = float(model_cfg.get("dropout", 0.1))

    actor = PortfolioActor(feature_dim, hidden, heads, dropout).to(device)
    critic = PortfolioCritic(feature_dim, hidden, heads, dropout).to(device)
    target_actor = copy.deepcopy(actor).to(device)
    target_critic = copy.deepcopy(critic).to(device)
    actor_opt = Adam(actor.parameters(), lr=float(train_cfg["actor_lr"]))
    critic_opt = Adam(critic.parameters(), lr=float(train_cfg["critic_lr"]))
    replay = ReplayBuffer(int(train_cfg["replay_capacity"]), int(cfg.get("seed", 42)))

    env = PortfolioEnv(
        train_windows, train_returns,
        initial_cash=portfolio_cfg["initial_cash"],
        max_positions=portfolio_cfg["max_positions"],
        max_weight=portfolio_cfg["max_weight"],
        transaction_cost=portfolio_cfg["transaction_cost"],
        slippage=portfolio_cfg["slippage"],
        risk_penalty=portfolio_cfg["risk_penalty"],
        turnover_penalty=portfolio_cfg["turnover_penalty"],
    )

    gamma, tau = float(train_cfg["gamma"]), float(train_cfg["tau"])
    batch_size = int(train_cfg["batch_size"])
    warmup = int(train_cfg["warmup_steps"])
    episodes = int(train_cfg["episodes"])
    updates = int(train_cfg.get("updates_per_step", 1))
    checkpoint_dir = Path(train_cfg["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    global_step = 0
    for episode in range(episodes):
        state = env.reset()
        done, episode_reward = False, 0.0
        while not done:
            state_tensor = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
            actor.eval()
            with torch.no_grad():
                action = actor(state_tensor).squeeze(0).cpu().numpy()
            actor.train()

            # Exploration noise is applied before environment projection.
            action = np.clip(action + np.random.normal(0, 0.03, size=action.shape), 0.0, None)
            if action.sum() <= 1e-12:
                action[-1] = 1.0
            action /= action.sum()

            next_state, reward, done, info = env.step(action)
            replay.add(state, action, reward, next_state, done)
            state = next_state
            episode_reward += reward
            global_step += 1

            if len(replay) >= max(batch_size, warmup):
                for _ in range(updates):
                    states, actions, rewards, next_states, dones = replay.sample(batch_size, device)
                    with torch.no_grad():
                        next_actions = target_actor(next_states)
                        target_q = rewards + gamma * (1.0 - dones) * target_critic(next_states, next_actions)
                    current_q = critic(states, actions)
                    critic_loss = nn.functional.mse_loss(current_q, target_q)
                    critic_opt.zero_grad()
                    critic_loss.backward()
                    nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                    critic_opt.step()

                    actor_loss = -critic(states, actor(states)).mean()
                    actor_opt.zero_grad()
                    actor_loss.backward()
                    nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                    actor_opt.step()
                    soft_update(target_actor, actor, tau)
                    soft_update(target_critic, critic, tau)

        print(
            f"episode={episode + 1}/{episodes} reward={episode_reward:.6f} "
            f"equity={info['equity']:.2f} device={device}"
        )

    checkpoint = {
        "actor": actor.state_dict(),
        "critic": critic.state_dict(),
        "config": cfg,
        "feature_columns": features,
        "algorithm_note": "recurrent-window DDPG baseline; not canonical iRDPG",
    }
    output = checkpoint_dir / "research_baseline.pt"
    torch.save(checkpoint, output)
    print(f"模型已保存: {output}")


if __name__ == "__main__":
    main()
