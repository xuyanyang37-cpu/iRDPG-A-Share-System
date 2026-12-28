"""Reference-shaped recurrent iRDPG agent adapted for A-share long/cash actions.

The reference architecture uses a recurrent state encoder shared by the actor and
critic, separate target RNN/actor/critic networks, OU exploration, episodic
prioritized replay, behavior cloning and an optional Q-filter.
"""
from dataclasses import dataclass
import copy
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .irdpg_replay import EpisodePrioritizedReplay


@dataclass
class IRDPGConfig:
    obs_dim: int
    action_dim: int
    hidden_dim: int = 128
    num_layers: int = 2
    gamma: float = 0.95
    tau: float = 0.002
    actor_lr: float = 1e-4
    critic_lr: float = 1e-4
    rnn_lr: float = 1e-4
    lambda_policy: float = 0.7
    behavior_cloning: bool = True
    q_filter: bool = False
    actor_update_freq: int = 3
    grad_clip: float = 5.0
    ou_theta: float = 0.15
    ou_sigma: float = 0.2
    priority_lambda0: float = 50.0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def _fanin_init(layer):
    bound = 1.0 / np.sqrt(layer.weight.data.size(1))
    nn.init.uniform_(layer.weight.data, -bound, bound)
    if layer.bias is not None:
        nn.init.uniform_(layer.bias.data, -bound, bound)


class _RNNEncoder(nn.Module):
    """Reference RNN encoder; hidden state is shared by actor and critic."""
    def __init__(self, cfg):
        super().__init__()
        self.gru = nn.GRU(
            input_size=cfg.obs_dim,
            hidden_size=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            batch_first=True,
            bidirectional=False,
            dropout=0.3 if cfg.num_layers > 1 else 0.0,
        )

    def forward(self, observations, hidden=None):
        sequence, next_hidden = self.gru(observations, hidden)
        return sequence, next_hidden


class _Actor(nn.Module):
    """Original actor MLP: RNN hidden -> 256 -> 64 -> 32 -> action."""
    def __init__(self, cfg):
        super().__init__()
        self.fc1 = nn.Linear(cfg.hidden_dim, 256)
        self.fc2 = nn.Linear(256, 64)
        self.fc3 = nn.Linear(64, 32)
        self.fc4 = nn.Linear(32, cfg.action_dim)
        for layer in (self.fc1, self.fc2, self.fc3):
            _fanin_init(layer)
        nn.init.uniform_(self.fc4.weight.data, -0.005, 0.005)
        nn.init.zeros_(self.fc4.bias.data)

    def forward(self, features):
        x = F.relu(self.fc1(features))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return torch.softmax(self.fc4(x), dim=-1)


class _Critic(nn.Module):
    """Original state/action two-stream critic MLP."""
    def __init__(self, cfg):
        super().__init__()
        self.fc1h = nn.Linear(cfg.hidden_dim, 256)
        self.fc1a = nn.Linear(cfg.action_dim, 256)
        self.fc2 = nn.Linear(256, 64)
        self.fc3 = nn.Linear(64, 32)
        self.fc4 = nn.Linear(32, 1)
        for layer in (self.fc1h, self.fc1a, self.fc2, self.fc3):
            _fanin_init(layer)
        nn.init.uniform_(self.fc4.weight.data, -0.005, 0.005)
        nn.init.zeros_(self.fc4.bias.data)

    def forward(self, features, actions):
        h = self.fc1h(features)
        a = self.fc1a(actions)
        x = F.relu(h + a)
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return self.fc4(x)


class IRDPGAgent:
    def __init__(self, config: IRDPGConfig, replay=None):
        self.cfg = config
        self.device = torch.device(config.device)
        self.rnn = _RNNEncoder(config).to(self.device)
        self.actor = _Actor(config).to(self.device)
        self.critic = _Critic(config).to(self.device)
        self.rnn_target = copy.deepcopy(self.rnn).eval()
        self.actor_target = copy.deepcopy(self.actor).eval()
        self.critic_target = copy.deepcopy(self.critic).eval()
        for module in (self.rnn_target, self.actor_target, self.critic_target):
            for parameter in module.parameters():
                parameter.requires_grad_(False)
        self.rnn_opt = torch.optim.Adam(self.rnn.parameters(), lr=config.rnn_lr, betas=(0.3, 0.9))
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=config.actor_lr, betas=(0.3, 0.9))
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=config.critic_lr, betas=(0.3, 0.9))
        self.replay = replay or EpisodePrioritizedReplay()
        self.update_steps = 0
        self.ou_state = np.zeros(config.action_dim, dtype=np.float32)
        self.rnn_hidden = None

    def train(self):
        self.rnn.train()
        self.actor.train()
        self.critic.train()

    def eval(self):
        self.rnn.eval()
        self.actor.eval()
        self.critic.eval()

    def reset_noise(self):
        self.ou_state.fill(0.0)
        self.rnn_hidden = None

    @staticmethod
    def _straight_through_categorical(probabilities):
        """Hard one-hot action in the forward pass, softmax gradient backward."""
        indices = probabilities.argmax(dim=-1)
        hard = F.one_hot(indices, num_classes=probabilities.shape[-1]).to(probabilities.dtype)
        return hard - probabilities.detach() + probabilities

    @torch.no_grad()
    def act(self, obs, prev_action=None, explore=False):
        x = np.asarray(obs, dtype=np.float32)
        if x.ndim == 1:
            x = x.reshape(1, 1, -1)
        elif x.ndim == 2:
            x = x.reshape(1, x.shape[0], x.shape[1])
        else:
            raise ValueError("观测必须为 [特征] 或 [序列,特征]")
        tensor = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        was_training = self.rnn.training or self.actor.training
        self.rnn.eval()
        self.actor.eval()
        _, self.rnn_hidden = self.rnn(tensor, self.rnn_hidden)
        self.rnn_hidden = self.rnn_hidden.detach()
        action = self.actor(self.rnn_hidden[-1])[0].cpu().numpy()
        if was_training:
            self.rnn.train()
            self.actor.train()
        if explore:
            self.ou_state += (
                self.cfg.ou_theta * (-self.ou_state)
                + self.cfg.ou_sigma * np.random.randn(self.cfg.action_dim)
            ).astype(np.float32)
            # Explore in logit space, then execute one categorical decision.
            scores = np.log(np.clip(action, 1e-12, 1.0)) + self.ou_state
        else:
            scores = action
        selected = int(np.argmax(scores))
        hard_action = np.zeros(self.cfg.action_dim, dtype=np.float32)
        hard_action[selected] = 1.0
        return hard_action

    def _soft_update(self, source, target):
        with torch.no_grad():
            for parameter, target_parameter in zip(source.parameters(), target.parameters()):
                target_parameter.data.mul_(1.0 - self.cfg.tau).add_(parameter.data, alpha=self.cfg.tau)

    def update(self, batch_size=16, sequence_length=0):
        if len(self.replay.episodes) < 2:
            return None
        samples, weights, indices = self.replay.sample(batch_size, sequence_length)
        samples = [(i, seq) for i, (seq, _is_demo) in enumerate(samples) if len(seq) >= 2]
        if not samples:
            return None
        sample_positions = [x[0] for x in samples]
        seqs = [x[1] for x in samples]
        batch = len(seqs)
        steps = max(len(seq) for seq in seqs)
        first_obs = np.asarray(seqs[0][0].obs, dtype=np.float32)
        if first_obs.ndim == 1:
            first_obs = first_obs.reshape(1, -1)
        window, feature_dim = first_obs.shape
        action_dim = self.cfg.action_dim

        obs = np.zeros((batch, steps, window, feature_dim), dtype=np.float32)
        next_obs = np.zeros_like(obs)
        actions = np.zeros((batch, steps, action_dim), dtype=np.float32)
        experts = np.zeros_like(actions)
        rewards = np.zeros((batch, steps, 1), dtype=np.float32)
        dones = np.ones((batch, steps, 1), dtype=np.float32)
        mask = np.zeros((batch, steps, 1), dtype=np.float32)

        for b, seq in enumerate(seqs):
            for t, transition in enumerate(seq):
                current = np.asarray(transition.obs, dtype=np.float32)
                nxt = np.asarray(transition.next_obs, dtype=np.float32)
                if current.ndim == 1:
                    current = current.reshape(1, -1)
                if nxt.ndim == 1:
                    nxt = nxt.reshape(1, -1)
                if current.shape != (window, feature_dim) or nxt.shape != (window, feature_dim):
                    raise ValueError("同一 replay batch 的观测窗口形状必须一致")
                obs[b, t] = current
                next_obs[b, t] = nxt
                actions[b, t] = transition.action
                experts[b, t] = transition.expert_action
                rewards[b, t, 0] = transition.reward
                dones[b, t, 0] = float(transition.done)
                mask[b, t, 0] = 1.0

        def tensor(value):
            return torch.as_tensor(value, dtype=torch.float32, device=self.device)

        O, N = tensor(obs), tensor(next_obs)
        A, E = tensor(actions), tensor(experts)
        R, D, M = tensor(rewards), tensor(dones), tensor(mask)
        W = tensor(np.asarray(weights)[sample_positions]).view(batch, 1, 1)

        # Preserve episode order for recurrent learning. The A-share environment
        # emits one state vector per trading day, so the GRU must scan [B,T,D]
        # rather than resetting its hidden state for every transition. Legacy
        # window observations [B,T,W,F] remain supported as a compatibility path.
        flat_o = O.reshape(batch * steps, window, feature_dim)
        flat_n = N.reshape(batch * steps, window, feature_dim)
        if window == 1:
            current_sequence, _ = self.rnn(O.squeeze(2))
            current_features = current_sequence
            with torch.no_grad():
                # Include the first current observation so each target hidden
                # state contains the complete preceding episode history.
                target_input = torch.cat((O.squeeze(2)[:, :1, :], N.squeeze(2)), dim=1)
                target_sequence, _ = self.rnn_target(target_input)
                next_features = target_sequence[:, 1:, :]
        else:
            _, current_hidden = self.rnn(flat_o)
            current_features = current_hidden[-1].reshape(batch, steps, self.cfg.hidden_dim)
            with torch.no_grad():
                _, next_hidden = self.rnn_target(flat_n)
                next_features = next_hidden[-1].reshape(batch, steps, self.cfg.hidden_dim)
        with torch.no_grad():
            next_actions = self.actor_target(next_features)
            next_q = self.critic_target(next_features, next_actions)
            target_q = R + self.cfg.gamma * (1.0 - D) * next_q

        current_q = self.critic(current_features, A)
        td = target_q - current_q
        critic_loss = (F.smooth_l1_loss(current_q, target_q, reduction="none") * M * W).sum()
        critic_loss = critic_loss / M.sum().clamp_min(1.0)
        self.rnn_opt.zero_grad(set_to_none=True)
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.rnn.parameters(), self.cfg.grad_clip)
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.grad_clip)
        self.rnn_opt.step()
        self.critic_opt.step()

        self.update_steps += 1
        actor_loss_value = 0.0
        bc_value = 0.0
        if self.update_steps % self.cfg.actor_update_freq == 0:
            # Recompute the full episode sequence so actor gradients train
            # temporal dependencies in the GRU, not isolated one-step states.
            if window == 1:
                actor_sequence, _ = self.rnn(O.squeeze(2))
                actor_features = actor_sequence
            else:
                _, actor_hidden = self.rnn(flat_o)
                actor_features = actor_hidden[-1].reshape(batch, steps, self.cfg.hidden_dim)
            policy_probabilities = self.actor(actor_features)
            # The critic sees the same hard categorical action that the
            # environment executes; straight-through gradients train the actor.
            policy_actions = self._straight_through_categorical(policy_probabilities)
            q_policy = self.critic(actor_features, policy_actions)
            q_behavior = self.critic(actor_features, A)
            q_expert = self.critic(actor_features, E)
            policy_loss = -(q_policy * M).sum() / M.sum().clamp_min(1.0)
            total_loss = policy_loss
            if self.cfg.behavior_cloning and M.sum().item() > 0:
                # Imitation loss uses probabilities for a stable differentiable target.
                raw_bc = ((policy_probabilities - E) ** 2).sum(dim=-1, keepdim=True)
                bc_mask = M
                if self.cfg.q_filter:
                    # Reference Q-filter compares expert Q against replay-action Q.
                    bc_mask = bc_mask * (q_expert > q_behavior).float().detach()
                bc_loss = (raw_bc * bc_mask * W).sum() / (bc_mask * W).sum().clamp_min(1.0)
                total_loss = self.cfg.lambda_policy * policy_loss + (1.0 - self.cfg.lambda_policy) * bc_loss
                bc_value = float(bc_loss.detach().cpu())
            self.rnn_opt.zero_grad(set_to_none=True)
            self.actor_opt.zero_grad(set_to_none=True)
            self.critic_opt.zero_grad(set_to_none=True)
            total_loss.backward()
            nn.utils.clip_grad_norm_(self.rnn.parameters(), self.cfg.grad_clip)
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.grad_clip)
            self.actor_opt.step()
            self.rnn_opt.step()
            actor_loss_value = float(policy_loss.detach().cpu())

        self._soft_update(self.rnn, self.rnn_target)
        self._soft_update(self.actor, self.actor_target)
        self._soft_update(self.critic, self.critic_target)

        td_error = (td.detach().abs() * M).sum((1, 2)) / M.sum((1, 2)).clamp_min(1.0)
        action_for_grad = A.detach().requires_grad_(True)
        q_for_grad = self.critic(current_features.detach(), action_for_grad)
        action_grad = torch.autograd.grad(q_for_grad.sum(), action_for_grad, retain_graph=False)[0]
        grad_magnitude = (action_grad.abs() * M).sum((1, 2)) / M.sum((1, 2)).clamp_min(1.0)
        sampled_indices = np.asarray(indices)[sample_positions]
        self.replay.update_priorities(
            sampled_indices,
            td_error.detach().cpu().numpy(),
            grad_magnitude.detach().cpu().numpy(),
            lambda0=self.cfg.priority_lambda0,
        )
        return {
            "critic_loss": float(critic_loss.detach().cpu()),
            "actor_loss": actor_loss_value,
            "bc_loss": bc_value,
            "mean_abs_td": float(td_error.mean().cpu()),
        }

    def save(self, path):
        torch.save({
            "config": self.cfg.__dict__,
            "rnn": self.rnn.state_dict(),
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "rnn_target": self.rnn_target.state_dict(),
            "actor_target": self.actor_target.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "rnn_opt": self.rnn_opt.state_dict(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
        }, path)

    def load(self, path):
        state = torch.load(path, map_location=self.device)
        self.rnn.load_state_dict(state["rnn"])
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        self.rnn_target.load_state_dict(state["rnn_target"])
        self.actor_target.load_state_dict(state["actor_target"])
        self.critic_target.load_state_dict(state["critic_target"])
        if "rnn_opt" in state:
            self.rnn_opt.load_state_dict(state["rnn_opt"])
            self.actor_opt.load_state_dict(state["actor_opt"])
            self.critic_opt.load_state_dict(state["critic_opt"])
