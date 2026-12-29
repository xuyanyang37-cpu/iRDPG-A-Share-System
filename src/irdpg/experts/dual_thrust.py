"""Dual Thrust demonstration policy for OHLCV panels.

Input is long-form pandas data with date,symbol,open,high,low,close.
Signals at date t use only bars through t-1; today's OHLC is used only to
simulate whether a previously-known breakout threshold was crossed.
For A-shares this is long/cash only (no short selling).
"""
import numpy as np
import pandas as pd

def dual_thrust_signals(frame, lookback=20, k1=0.5, k2=0.5):
    required={"date","symbol","open","high","low","close"}
    missing=required-set(frame.columns)
    if missing: raise ValueError(f"Dual Thrust 缺少字段: {sorted(missing)}")
    x=frame.copy()
    x["date"]=pd.to_datetime(x["date"])
    x=x.sort_values(["symbol","date"]).reset_index(drop=True)
    signals=[]
    for symbol,g in x.groupby("symbol",sort=False):
        g=g.copy()
        prev_close=g["close"].shift(1)
        hh=g["high"].shift(1).rolling(lookback,min_periods=lookback).max()
        ll=g["low"].shift(1).rolling(lookback,min_periods=lookback).min()
        hc=g["close"].shift(1).rolling(lookback,min_periods=lookback).max()
        lc=g["close"].shift(1).rolling(lookback,min_periods=lookback).min()
        rng=pd.concat([hh-lc,hc-ll],axis=1).max(axis=1)
        buy_line=g["open"]+k1*rng
        sell_line=g["open"]-k2*rng
        position=0
        rows=[]
        for i,row in g.iterrows():
            buy=float(buy_line.loc[i]) if pd.notna(buy_line.loc[i]) else np.nan
            sell=float(sell_line.loc[i]) if pd.notna(sell_line.loc[i]) else np.nan
            if np.isfinite(buy) and np.isfinite(sell):
                hit_buy=float(row["high"])>=buy
                hit_sell=float(row["low"])<=sell
                # If both barriers occur in one OHLC bar, intrabar order is unknown:
                # conservatively do not open a new position; close an existing one.
                if position==0 and hit_buy and not hit_sell:
                    position=1
                elif position==1 and hit_sell:
                    position=0
            strength=(float(row["close"])/float(row["open"])-1.0) if float(row["open"])>0 else 0.0
            rows.append({"date":row["date"],"symbol":symbol,"expert_position":position,
                         "buy_line":buy,"sell_line":sell,"signal_strength":strength})
        signals.extend(rows)
    return pd.DataFrame(signals).sort_values(["date","symbol"]).reset_index(drop=True)

def build_dual_thrust_expert_weights(frame, lookback=20, k1=0.5, k2=0.5,
                                     max_positions=10, max_weight=0.1):
    sig=dual_thrust_signals(frame,lookback,k1,k2)
    dates=sorted(sig["date"].unique())
    symbols=sorted(sig["symbol"].unique())
    weights=np.zeros((len(dates),len(symbols)+1),dtype=np.float32)
    weights[:,-1]=1.0
    for ti,date in enumerate(dates):
        day=sig[sig.date==date]
        active=(day[day.expert_position>0]
                .sort_values("signal_strength",ascending=False)["symbol"]
                .tolist()[:max_positions])
        if active:
            w=min(float(max_weight),1.0/len(active))
            weights[ti,:-1]=0.0
            for symbol in active: weights[ti,symbols.index(symbol)]=w
            weights[ti,-1]=1.0-w*len(active)
    return dates,symbols,weights

def hindsight_intraday_expert(open_price,high,low,close):
    """Port the original Prophetic expert's daily turning-point labels.

    The original futures implementation uses the completed session's OPEN
    path to locate its minimum and maximum, then alternates long/short regimes.
    A-shares are long-only, so the original long regimes map to [stock=1,cash=0]
    and short regimes map to [stock=0,cash=1]. This is a hindsight training
    target only; the completed-day extrema must never enter live observations.
    """
    op=np.asarray(open_price,dtype=np.float64).reshape(-1)
    hi=np.asarray(high,dtype=np.float64).reshape(-1)
    lo=np.asarray(low,dtype=np.float64).reshape(-1)
    cl=np.asarray(close,dtype=np.float64).reshape(-1)
    if not (op.shape==hi.shape==lo.shape==cl.shape) or op.size==0:
        raise ValueError("open/high/low/close 必须是相同的非空一维序列")
    valid=np.isfinite(op)&np.isfinite(hi)&np.isfinite(lo)&np.isfinite(cl)&(op>0)
    if not valid.all():
        raise ValueError("Prophetic 专家输入含无效价格")
    low_idx=int(np.argmin(op))
    high_idx=int(np.argmax(op))
    long_regime=np.zeros(len(op),dtype=bool)
    if low_idx < high_idx:
        long_regime[low_idx:high_idx]=True
    else:
        long_regime[high_idx:low_idx]=False
        long_regime[low_idx:]=True
        long_regime[:high_idx]=True
    labels=np.zeros((len(op),2),dtype=np.float32)
    labels[:,1]=1.0
    labels[long_regime]=[1.0,0.0]
    return labels

def hindsight_portfolio_targets(high,low,close,max_positions=10,max_weight=0.1):
    """Build long-only portfolio BC labels from completed-bar hindsight OHLC.

    Output shape is [T, N+1], final column is cash. These are training labels
    only and contain future-within-bar information; never use for live decisions.
    """
    high=np.asarray(high,dtype=np.float64); low=np.asarray(low,dtype=np.float64)
    close=np.asarray(close,dtype=np.float64)
    if high.shape!=low.shape or high.shape!=close.shape or high.ndim!=2:
        raise ValueError("high/low/close 必须是相同的 [时间, 股票] 矩阵")
    location=np.clip((close-low)/np.maximum(high-low,1e-12),0.0,1.0)
    scores=1.0-location
    T,N=scores.shape
    out=np.zeros((T,N+1),dtype=np.float32); out[:,-1]=1.0
    for t in range(T):
        valid=np.isfinite(scores[t]) & np.isfinite(close[t]) & (close[t]>0)
        candidates=np.where(valid)[0]
        if len(candidates)==0: continue
        chosen=candidates[np.argsort(scores[t,candidates])[-max_positions:]]
        raw=np.maximum(scores[t,chosen],0.0)
        if raw.sum()<=1e-12: continue
        weights=raw/raw.sum()
        weights=np.minimum(weights,float(max_weight))
        total=weights.sum()
        if total>1.0: weights/=total; total=1.0
        out[t,:-1]=0.0
        out[t,chosen]=weights.astype(np.float32)
        out[t,-1]=1.0-total
    return out
