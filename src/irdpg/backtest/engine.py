import numpy as np
import pandas as pd


def run_backtest(target_weights, forward_returns, initial_cash=1_000_000.0,
                 commission=0.0003, stamp_duty=0.0005, slippage=0.001):
    """Vectorized-period portfolio backtest.

    Arrays are [period, assets]; target_weights excludes cash. The caller must
    align each target formed at t with returns earned after the assumed fill.
    This engine is a research approximation, not an exchange matching engine.
    """
    weights = np.asarray(target_weights, dtype=float)
    returns = np.asarray(forward_returns, dtype=float)
    if weights.shape != returns.shape or weights.ndim != 2:
        raise ValueError("target_weights 与 forward_returns 必须是相同二维形状")
    if not np.isfinite(weights).all() or not np.isfinite(returns).all():
        raise ValueError("权重和收益不能包含 NaN/Inf")

    equity = float(initial_cash)
    previous = np.zeros(weights.shape[1], dtype=float)
    rows = []
    peak = equity
    for i in range(len(weights)):
        target = np.clip(weights[i], 0, 1)
        if target.sum() > 0.95:
            target *= 0.95 / target.sum()
        turnover = float(np.abs(target - previous).sum())
        # Approximate sell-side stamp duty; exact fee rules depend on venue/date.
        sells = float(np.maximum(previous - target, 0).sum())
        cost = turnover * (commission + slippage) + sells * stamp_duty
        gross = float(np.dot(target, returns[i]))
        net = (1 - cost) * (1 + gross) - 1
        equity *= max(0.0, 1 + net)
        peak = max(peak, equity)
        rows.append({"period": i, "equity": equity, "gross_return": gross,
                     "net_return": net, "turnover": turnover,
                     "drawdown": equity / peak - 1, "cost": cost})
        previous = target
    result = pd.DataFrame(rows)
    if result.empty:
        return result, {}
    daily = result["net_return"]
    std = daily.std(ddof=1)
    metrics = {
        "total_return": float(result.equity.iloc[-1] / initial_cash - 1),
        "annualized_volatility": float(std * np.sqrt(252)) if pd.notna(std) else 0.0,
        "max_drawdown": float(result.drawdown.min()),
        "mean_period_return": float(daily.mean()),
        "periods": int(len(result)),
        "final_equity": float(result.equity.iloc[-1]),
    }
    metrics["sharpe_approx"] = (
        float(daily.mean() / std * np.sqrt(252)) if pd.notna(std) and std > 0 else 0.0
    )
    return result, metrics
