from dataclasses import dataclass
import numpy as np


@dataclass
class RiskLimits:
    max_positions: int = 10
    max_single_weight: float = 0.15
    max_gross_exposure: float = 0.95
    max_daily_loss: float = 0.03
    max_drawdown: float = 0.12


class RiskManager:
    """Pre-trade portfolio constraints and account-level circuit breakers."""

    def __init__(self, limits: RiskLimits):
        self.limits = limits
        self.day_start_equity = None
        self.peak_equity = None
        self.halted = False
        self.halt_reason = ""

    def reset_day(self, equity: float):
        self.day_start_equity = float(equity)

    def update_equity(self, equity: float) -> bool:
        equity = float(equity)
        self.peak_equity = equity if self.peak_equity is None else max(self.peak_equity, equity)
        if self.day_start_equity and equity / self.day_start_equity - 1 <= -self.limits.max_daily_loss:
            self.halted, self.halt_reason = True, "触发日亏损阈值"
        if self.peak_equity and equity / self.peak_equity - 1 <= -self.limits.max_drawdown:
            self.halted, self.halt_reason = True, "触发最大回撤阈值"
        return not self.halted

    def project_weights(self, weights):
        weights = np.asarray(weights, dtype=float).copy()
        if weights.ndim != 1 or not np.isfinite(weights).all():
            raise ValueError("权重必须是一维有限数值")
        if len(weights) < 2:
            raise ValueError("权重最后一项必须为现金")
        if self.halted:
            return np.r_[np.zeros(len(weights)-1), 1.0]

        stock = np.clip(weights[:-1], 0, self.limits.max_single_weight)
        if np.count_nonzero(stock > 1e-8) > self.limits.max_positions:
            keep = np.argsort(stock)[-self.limits.max_positions:]
            mask = np.zeros_like(stock)
            mask[keep] = 1
            stock *= mask
        total = stock.sum()
        if total > self.limits.max_gross_exposure:
            stock *= self.limits.max_gross_exposure / total
        cash = max(0.0, 1.0 - stock.sum())
        return np.r_[stock, cash]
