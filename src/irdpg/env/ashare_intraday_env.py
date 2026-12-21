"""Single-symbol intraday A-share environment.

Decision at close[t] -> execution at open[t+1] -> mark at close[t+1].
This is a research simulator, not an exchange matching engine.
"""
from pathlib import Path

import numpy as np

from ..rewards.differential_sharpe import DifferentialSharpeRatio


class AShareIntradayEnv:
    """分钟级单股票长仓/现金环境，输入为一只股票的连续分钟 K 线。"""

    def __init__(
        self, features, timestamps, open_price, high_price, low_price, close_price,
        volume=None, suspended=None, limit_up_locked=None, limit_down_locked=None,
        initial_cash=100_000.0, max_weight=1.0, commission_rate=0.0003,
        min_commission=5.0, stamp_tax_rate=0.0005, transfer_fee_rate=0.00001,
        slippage_rate=0.001, lot_size=100, dsr_eta=0.01,
        episode_start=0, episode_end=None,
    ):
        self.features = np.asarray(features, dtype=np.float32)
        self.timestamps = np.asarray(timestamps).astype("U32")
        self.open = np.asarray(open_price, dtype=np.float64).reshape(-1)
        self.high = np.asarray(high_price, dtype=np.float64).reshape(-1)
        self.low = np.asarray(low_price, dtype=np.float64).reshape(-1)
        self.close = np.asarray(close_price, dtype=np.float64).reshape(-1)
        self.volume = (np.zeros_like(self.close) if volume is None
                       else np.asarray(volume, dtype=np.float64).reshape(-1))
        self.T = len(self.close)
        if self.T < 3:
            raise ValueError("分钟数据至少需要 3 根 K 线")
        if self.features.ndim != 2 or self.features.shape[0] != self.T:
            raise ValueError("features 必须为 [时间, 特征]")
        if any(len(x) != self.T for x in
               (self.timestamps, self.open, self.high, self.low, self.volume)):
            raise ValueError("时间戳、OHLCV 与 features 长度必须一致")
        if not np.all(np.diff(self.timestamps.astype("datetime64[ns]")) > np.timedelta64(0, "ns")):
            raise ValueError("时间戳必须严格递增且不能重复")
        valid = np.isfinite(self.open) & np.isfinite(self.high) & np.isfinite(self.low) & np.isfinite(self.close)
        valid &= (self.open > 0) & (self.high > 0) & (self.low > 0) & (self.close > 0)
        if not valid.all():
            raise ValueError("OHLC 含无效或 0 价格；请先清洗停牌/异常 K 线")
        if np.any(self.high < np.maximum.reduce([self.open, self.low, self.close])):
            raise ValueError("存在不合法的最高价")
        if np.any(self.low > np.minimum.reduce([self.open, self.high, self.close])):
            raise ValueError("存在不合法的最低价")
        self.suspended = self._mask(suspended)
        self.limit_up_locked = self._mask(limit_up_locked)
        self.limit_down_locked = self._mask(limit_down_locked)
        self.initial_cash = float(initial_cash)
        self.max_weight = float(max_weight)
        if self.initial_cash <= 0 or not 0 < self.max_weight <= 1:
            raise ValueError("initial_cash 必须为正数，max_weight 必须在 (0,1] 内")
        self.commission_rate = float(commission_rate)
        self.min_commission = float(min_commission)
        self.stamp_tax_rate = float(stamp_tax_rate)
        self.transfer_fee_rate = float(transfer_fee_rate)
        self.slippage_rate = float(slippage_rate)
        self.lot_size = int(lot_size)
        self.dsr_eta = float(dsr_eta)
        self.episode_start = int(episode_start)
        self.episode_end = self.T - 1 if episode_end is None else int(episode_end)
        if self.episode_start < 0 or self.episode_end >= self.T or self.episode_end - self.episode_start < 2:
            raise ValueError("episode 范围无效，至少需要三根 K 线")
        self.reset()

    def _mask(self, value):
        if value is None:
            return np.zeros(self.T, dtype=bool)
        result = np.asarray(value, dtype=bool).reshape(-1)
        if len(result) != self.T:
            raise ValueError("交易状态掩码长度必须与分钟数据一致")
        return result

    @classmethod
    def from_npz(cls, path, **kwargs):
        """读取 import_002600_minutes.py 生成的单周期 NPZ。"""
        with np.load(Path(path), allow_pickle=False) as data:
            required = {"timestamps", "features", "open", "high", "low", "close", "volume"}
            missing = required.difference(data.files)
            if missing:
                raise ValueError(f"分钟 NPZ 缺少字段: {sorted(missing)}")
            return cls(
                features=data["features"], timestamps=data["timestamps"],
                open_price=data["open"], high_price=data["high"],
                low_price=data["low"], close_price=data["close"],
                volume=data["volume"], **kwargs
            )

    def reset(self):
        self.index = self.episode_start
        self.cash = self.initial_cash
        self.shares = 0
        self.locked_shares = 0
        self.equity = self.initial_cash
        self.peak = self.initial_cash
        self.last_return = 0.0
        self.last_price = float(self.close[self.index])
        self.current_day = self.timestamps[self.index][:10]
        self.dsr = DifferentialSharpeRatio(eta=self.dsr_eta)
        return self._observation()

    def _observation(self):
        equity = max(self.equity, 1e-12)
        weight = self.shares * self.last_price / equity
        account = np.asarray([
            weight, self.cash / equity,
            np.log(equity / self.initial_cash), self.last_return,
        ], dtype=np.float32)
        return np.concatenate([self.features[self.index], account])

    def _target_weight(self, action):
        values = np.asarray(action, dtype=np.float64).reshape(-1)
        if values.size == 2:
            values = np.clip(np.nan_to_num(values, nan=0.0), 0.0, None)
            if values.sum() <= 1e-12:
                return 0.0
            weight = values[0] / values.sum()
        elif values.size == 1:
            weight = float(values[0])
        else:
            raise ValueError("单股分钟环境 action 应为 [股票权重] 或 [股票权重,现金权重]")
        return float(np.clip(np.nan_to_num(weight), 0.0, self.max_weight))

    def _fee(self, notional, is_sell):
        if notional <= 0:
            return 0.0
        commission = max(self.min_commission, notional * self.commission_rate)
        transfer = notional * self.transfer_fee_rate
        stamp = notional * self.stamp_tax_rate if is_sell else 0.0
        return commission + transfer + stamp

    def _execute(self, target_weight, bar):
        day = self.timestamps[bar][:10]
        # 跨交易日后，前一交易日买入的股份才变为可卖。
        if day != self.current_day:
            self.locked_shares = 0
            self.current_day = day
        price = float(self.open[bar])
        if self.suspended[bar]:
            return {"executed": False, "reason": "suspended"}
        equity_open = self.cash + self.shares * price
        desired_value = target_weight * equity_open
        current_value = self.shares * price

        # 先卖出；跌停封单时不允许卖出，T+1 锁定股数不能卖。
        if current_value > desired_value and not self.limit_down_locked[bar]:
            excess = current_value - desired_value
            sellable = max(0, self.shares - self.locked_shares)
            qty = min(sellable, int(excess / max(price * (1 - self.slippage_rate), 1e-12)))
            qty = (qty // self.lot_size) * self.lot_size
            if qty > 0:
                fill = price * (1 - self.slippage_rate)
                notional = qty * fill
                self.cash += notional - self._fee(notional, True)
                self.shares -= qty

        # 涨停封单时不允许买入；新买入股份当日锁定。
        current_value = self.shares * price
        if desired_value > current_value and not self.limit_up_locked[bar]:
            fill = price * (1 + self.slippage_rate)
            gap = max(0.0, desired_value - current_value)
            qty = int(gap / max(fill, 1e-12))
            qty = (qty // self.lot_size) * self.lot_size
            while qty > 0:
                notional = qty * fill
                fee = self._fee(notional, False)
                if notional + fee <= self.cash:
                    break
                qty -= self.lot_size
            if qty > 0:
                notional = qty * fill
                self.cash -= notional + self._fee(notional, False)
                self.shares += qty
                self.locked_shares += qty
        return {"executed": True, "reason": "filled_or_no_change"}

    def step(self, action):
        if self.index >= self.episode_end:
            raise RuntimeError("episode 已结束，请 reset")
        target = self._target_weight(action)
        next_bar = self.index + 1
        previous_equity = self.equity
        order_info = self._execute(target, next_bar)
        self.last_price = float(self.close[next_bar])
        self.equity = max(0.0, self.cash + self.shares * self.last_price)
        account_return = self.equity / max(previous_equity, 1e-12) - 1.0
        reward = self.dsr(account_return)
        self.last_return = account_return
        self.peak = max(self.peak, self.equity)
        drawdown = self.equity / max(self.peak, 1e-12) - 1.0
        self.index = next_bar
        terminated = self.index >= self.episode_end
        info = {
            "timestamp": self.timestamps[self.index], "equity": self.equity,
            "account_return": account_return, "dsr_reward": reward,
            "drawdown": drawdown, "cash": self.cash, "shares": self.shares,
            "sellable_shares": self.shares - self.locked_shares,
            "target_weight": target, **order_info,
        }
        return self._observation(), float(reward), terminated, False, info
