import numpy as np


class PortfolioEnv:
    """Small research environment over aligned asset windows and next-period returns.

    Each step reallocates to target weights at the current close, then applies
    the next-period returns. Real A-share fills/rules must be added before use.
    """

    def __init__(
        self,
        windows,
        returns,
        initial_cash=1_000_000.0,
        max_positions=10,
        max_weight=0.15,
        transaction_cost=0.0015,
        slippage=0.001,
        risk_penalty=0.1,
        turnover_penalty=0.01,
    ):
        if len(windows) != len(returns) or len(windows) < 2:
            raise ValueError("windows 与 returns 长度必须一致且至少有两期")
        self.windows = windows
        self.returns = returns
        self.initial_cash = float(initial_cash)
        self.max_positions = int(max_positions)
        self.max_weight = float(max_weight)
        self.transaction_cost = float(transaction_cost)
        self.slippage = float(slippage)
        self.risk_penalty = float(risk_penalty)
        self.turnover_penalty = float(turnover_penalty)
        self.reset()

    def reset(self):
        self.index = 0
        self.equity = self.initial_cash
        self.weights = None
        self.peak = self.initial_cash
        return self._state()

    def _state(self):
        return np.asarray(self.windows[self.index], dtype=np.float32)

    def _project(self, action):
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        n_assets = self._state().shape[0]
        if action.size != n_assets + 1:
            raise ValueError(f"动作长度应为 {n_assets + 1}（含现金）")
        action = np.clip(action, 0.0, None)
        if action.sum() <= 1e-12:
            action[-1] = 1.0
        action /= action.sum()

        stock_weights = action[:-1]
        if self.max_positions > 0 and np.count_nonzero(stock_weights > 1e-8) > self.max_positions:
            keep = np.argsort(stock_weights)[-self.max_positions:]
            mask = np.zeros_like(stock_weights)
            mask[keep] = 1.0
            stock_weights *= mask

        stock_weights = np.minimum(stock_weights, self.max_weight)
        cash_weight = max(0.0, 1.0 - stock_weights.sum())
        return np.concatenate([stock_weights, [cash_weight]])

    def step(self, action):
        target = self._project(action)
        previous = self.weights
        if previous is None:
            previous = np.concatenate([np.zeros(target.size - 1), [1.0]])

        turnover = float(np.abs(target - previous).sum() * 0.5)
        cost_rate = turnover * (self.transaction_cost + self.slippage)

        asset_returns = np.asarray(self.returns[self.index], dtype=np.float64)
        if asset_returns.size != target.size - 1:
            raise ValueError("该期收益数量与动作股票数量不一致")
        gross_return = float(np.dot(target[:-1], asset_returns))
        net_return = (1.0 - cost_rate) * (1.0 + gross_return) - 1.0

        self.equity *= max(0.0, 1.0 + net_return)
        self.peak = max(self.peak, self.equity)
        drawdown = self.equity / max(self.peak, 1e-12) - 1.0
        reward = net_return - self.risk_penalty * abs(min(drawdown, 0.0))
        reward -= self.turnover_penalty * turnover

        self.weights = target
        self.index += 1
        done = self.index >= len(self.windows) - 1
        if not done:
            state = self._state()
        else:
            state = np.asarray(self.windows[-1], dtype=np.float32)

        info = {
            "equity": self.equity,
            "net_return": net_return,
            "gross_return": gross_return,
            "turnover": turnover,
            "drawdown": drawdown,
            "weights": target.copy(),
        }
        return state, float(reward), done, info
