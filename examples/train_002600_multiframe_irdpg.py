#!/usr/bin/env python3
"""Train the repository's recurrent iRDPG Actor-Critic on aligned 002600 multi-timeframe bars.

Data is downloaded from AkShare/Eastmoney. The 5-minute series is the execution clock;
other periods are backward-asof joined (never forward-filled from future timestamps).
This is a research baseline, not a live-trading system.
"""
import argparse, json, os, random
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch

from examples.import_002600_minutes import canonicalize, build_minute_features
from src.irdpg.env.ashare_intraday_env import AShareIntradayEnv
from src.irdpg.experts.dual_thrust import dual_thrust_signals, hindsight_intraday_expert
from src.irdpg.rl.irdpg_agent import IRDPGAgent, IRDPGConfig
from src.irdpg.rl.irdpg_trainer import train_irdpg
from src.irdpg.evaluation.walk_forward import performance_metrics

def fetch_period(symbol, period, start, end, data_dir):
    """低频分周期下载；缓存增量合并，遇到限流立即停止而不是继续轰炸接口。"""
    import time
    import requests

    data_path=Path(data_dir)
    data_path.mkdir(parents=True,exist_ok=True)
    cached=data_path/f"{symbol}_{period}min_unadjusted.csv"
    requested_start=pd.Timestamp(start)
    requested_end=pd.Timestamp(end)

    # 东方财富分钟历史有服务端可用范围限制：1m通常仅最近5个交易日，
    # 5/15/30/60m通常约120个交易日。不要反复请求不存在的更早区间。
    calendar_days=7 if int(period)==1 else 180
    available_start=max(requested_start,requested_end-pd.Timedelta(days=calendar_days))
    if available_start>requested_start:
        print(f"[DATA] {period}m 服务端历史范围有限，本次从 {available_start} 请求；"
              f"早于此日期的数据源不保证提供。",flush=True)

    old=pd.DataFrame()
    if cached.exists():
        try:
            old=canonicalize(pd.read_csv(cached))
            print(f"[DATA] {period}m 已有缓存 rows={len(old)}",flush=True)
        except Exception as exc:
            print(f"[WARN] {period}m 缓存读取失败，将重新获取：{exc}",flush=True)

    market="1" if str(symbol).startswith(("6","9")) else "0"
    url="https://push2his.eastmoney.com/api/qt/stock/kline/get"
    params={
        "secid":f"{market}.{symbol}","fields1":"f1,f2,f3,f4,f5,f6",
        "fields2":"f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
        "klt":str(period),"fqt":"0",
        "beg":available_start.strftime("%Y%m%d"),
        "end":requested_end.strftime("%Y%m%d"),
        "lmt":"10000","ut":"fa5fd1943c7b386f172d6893dbfba10b",
    }
    headers={"User-Agent":"Mozilla/5.0","Referer":"https://quote.eastmoney.com/"}
    last_error=None
    for attempt in range(2):
        try:
            # 五个周期之间低频串行请求，不并发、不调用第二套接口兜底。
            if attempt or period != 1:
                time.sleep(15)
            response=requests.get(url,params=params,headers=headers,timeout=30)
            response.raise_for_status()
            payload=response.json()
            data=payload.get("data") or {}
            rows=data.get("klines") or []
            if not rows:
                raise RuntimeError(f"Eastmoney {period}m 返回空数据: {payload}")
            parsed=[row.split(",") for row in rows]
            fresh=pd.DataFrame(parsed,columns=[
                "datetime","open","close","high","low","volume","amount",
                "amplitude","pct_change","change","turnover"])
            fresh=canonicalize(fresh)
            break
        except Exception as exc:
            last_error=exc
            msg=str(exc).lower()
            if "429" in msg or "rate" in msg or "remote end closed" in msg:
                raise RuntimeError(
                    f"{period}m 行情接口疑似限流/断连，已停止后续请求以免加重限制。"
                    f"已保留已有缓存 {cached}；稍后重跑可继续。原始错误：{exc}"
                ) from exc
            if attempt==1:
                raise RuntimeError(f"{period}m 行情请求失败：{exc}") from exc
            time.sleep(60)
    else:
        raise RuntimeError(f"{period}m 行情请求失败：{last_error}")

    merged=pd.concat([old,fresh],ignore_index=True) if not old.empty else fresh
    merged=canonicalize(merged)
    merged=merged[(merged.datetime>=requested_start)&(merged.datetime<=requested_end)]
    merged.to_csv(cached,index=False,encoding="utf-8-sig")
    print(f"[DATA] {period}m 本次新增={len(fresh)} 合并后={len(merged)} "
          f"{merged.datetime.min()} -> {merged.datetime.max()}",flush=True)
    if merged.empty:
        raise RuntimeError(f"{period}m 合并缓存后没有有效行情数据")
    return merged

def period_frame(frame, period):
    f=frame.copy()
    # AkShare labels intraday bars by their start time; shift to bar-close time
    # before backward-asof joining so an unfinished higher-timeframe bar is never used.
    f['datetime']=pd.to_datetime(f['datetime'])+pd.Timedelta(minutes=int(period))
    feats=build_minute_features(f)
    names=[f"{period}m_{n}" for n in
           ["ret1","ret5","intrabar","range","ma5_gap","ma20_gap","volume_ratio"]]
    for i,n in enumerate(names): f[n]=feats[:,i]
    f[f"{period}m_available"]=1.0
    keep=["datetime"]+names+[f"{period}m_available"]
    return f[keep]

def align_periods(frames):
    base=frames[5].copy()
    base['datetime']=pd.to_datetime(base['datetime'])+pd.Timedelta(minutes=5)
    base=base.sort_values("datetime")
    feature_cols=[]
    for p in (1,5,15,30,60):
        pf=period_frame(frames[p],p).sort_values("datetime")
        cols=[c for c in pf.columns if c!="datetime"]
        feature_cols += cols
        # Backward as-of only: latest bar timestamp not later than base timestamp.
        base=pd.merge_asof(base,pf,on="datetime",direction="backward")
    base[feature_cols]=base[feature_cols].replace([np.inf,-np.inf],np.nan).fillna(0.0)
    # Include base execution-bar OHLCV context and time-of-day cyclical context.
    minute_of_day=base.datetime.dt.hour*60+base.datetime.dt.minute
    base["tod_sin"]=np.sin(2*np.pi*minute_of_day/1440)
    base["tod_cos"]=np.cos(2*np.pi*minute_of_day/1440)
    base["volume_log"]=np.log1p(base.volume.clip(lower=0))
    xcols=feature_cols+["tod_sin","tod_cos","volume_log"]
    X=base[xcols].to_numpy(np.float32)
    # Standardize using train-only statistics later; retain raw features here.
    return base,X,xcols

class SequenceWindowEnv:
    """把分钟特征转成原论文使用的固定长度序列观测。"""
    def __init__(self,env,sequence_length=15):
        self.env=env
        self.sequence_length=int(sequence_length)
        self.window=[]

    def __getattr__(self,name):
        return getattr(self.env,name)

    def reset(self):
        raw=np.asarray(self.env.reset(),dtype=np.float32)
        market=raw[:-4]
        blank=np.concatenate([market,np.zeros(4,dtype=np.float32)])
        self.window=[blank.copy() for _ in range(self.sequence_length-1)]+[raw.copy()]
        return np.stack(self.window).astype(np.float32)

    def step(self,action):
        raw,reward,terminated,truncated,info=self.env.step(action)
        raw=np.asarray(raw,dtype=np.float32)
        market=raw[:-4]
        blank=np.concatenate([market,np.zeros(4,dtype=np.float32)])
        self.window.append(blank)
        self.window=self.window[-self.sequence_length:]
        self.window[-1]=raw.copy()
        return np.stack(self.window).astype(np.float32),reward,terminated,truncated,info


def make_env(base,X,start,end,limit_rate=0.10):
    # 002600 按主板 10% 涨跌幅计算近似封板掩码。仅凭 OHLCV 无法还原排队量，
    # 因此只标记整根 5 分钟 K 线价格被限制在涨/跌停价附近的情况。
    work=base.copy()
    work["_day"]=pd.to_datetime(work.datetime).dt.strftime("%Y-%m-%d")
    daily_close=work.groupby("_day",sort=True).close.last()
    previous_close=daily_close.shift(1)
    prev=work["_day"].map(previous_close).to_numpy(dtype=np.float64)
    up=np.round(prev*(1.0+limit_rate)+1e-8,2)
    down=np.round(prev*(1.0-limit_rate)+1e-8,2)
    op=work.open.to_numpy(dtype=np.float64)
    hi=work.high.to_numpy(dtype=np.float64)
    lo=work.low.to_numpy(dtype=np.float64)
    up_locked=np.isfinite(up)&(op>=up-0.005)&(lo>=up-0.005)
    down_locked=np.isfinite(down)&(op<=down+0.005)&(hi<=down+0.005)
    raw=AShareIntradayEnv(features=X[start:end],timestamps=base.datetime.iloc[start:end].dt.strftime("%Y-%m-%d %H:%M:%S").to_numpy(),
        open_price=base.open.iloc[start:end].to_numpy(),high_price=base.high.iloc[start:end].to_numpy(),
        low_price=base.low.iloc[start:end].to_numpy(),close_price=base.close.iloc[start:end].to_numpy(),
        volume=base.volume.iloc[start:end].to_numpy(),
        limit_up_locked=up_locked[start:end],limit_down_locked=down_locked[start:end],
        initial_cash=100000,max_weight=1.0,episode_start=0,episode_end=end-start-1)
    return SequenceWindowEnv(raw,sequence_length=15)

def weights_for(frame, bc=False):
    expert_frame=frame.copy()
    expert_frame['date']=pd.to_datetime(expert_frame['datetime'])
    expert_frame['symbol']='002600'
    sig=dual_thrust_signals(expert_frame,lookback=48)
    pos=sig["expert_position"].to_numpy(np.float32)
    demo=np.column_stack([pos,1-pos]).astype(np.float32)
    labels=np.zeros_like(demo)
    for _, ids in frame.groupby(frame.datetime.dt.date,sort=True).groups.items():
        ix=np.asarray(list(ids),dtype=np.int64)
        labels[ix]=hindsight_intraday_expert(frame.open.to_numpy()[ix],frame.high.to_numpy()[ix],
            frame.low.to_numpy()[ix],frame.close.to_numpy()[ix])
    return demo,labels

@torch.no_grad()
def evaluate(agent,env):
    agent.eval()
    obs=env.reset(); prev=np.zeros(agent.cfg.action_dim,np.float32); agent.reset_noise()
    equity=[env.equity]
    while True:
        action=agent.act(obs,prev,False)
        obs,_,term,trunc,info=env.step(action)
        equity.append(float(info["equity"])); prev=action
        if term or trunc: break
    agent.train()
    return np.asarray(equity)

class ActorExport(torch.nn.Module):
    """Export the reference shared RNN encoder + actor head for ONNX Runtime."""
    def __init__(self,rnn,actor):
        super().__init__(); self.rnn=rnn; self.actor=actor
    def forward(self,obs,hidden):
        _,next_hidden=self.rnn(obs,hidden)
        action=self.actor(next_hidden[-1])
        return action,next_hidden

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--symbol",default="002600")
    ap.add_argument("--start",default="2026-01-01 09:30:00")
    ap.add_argument("--episodes",type=int,default=30)
    ap.add_argument("--demo-episodes",type=int,default=5)
    ap.add_argument("--pretrain-updates",type=int,default=30)
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--out",default="training-output/irdpg")
    ap.add_argument("--data-dir",default="data/002600/minutes")
    a=ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(a.seed)
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    end=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    frames={}
    for p in (1,5,15,30,60):
        frames[p]=fetch_period(a.symbol,p,a.start,end,a.data_dir)
        print(f"[DATA] {p}m rows={len(frames[p])} {frames[p].datetime.iloc[0]} -> {frames[p].datetime.iloc[-1]}",flush=True)
    base,X,feature_names=align_periods(frames)
    # Require usable synchronized observations and reject invalid execution prices.
    valid=np.isfinite(X).all(1)&(base.open.to_numpy()>0)&(base.close.to_numpy()>0)
    base=base.loc[valid].reset_index(drop=True); X=X[valid]
    if len(base)<150: raise RuntimeError(f"对齐后的5分钟样本只有{len(base)}根，至少需要150根；拒绝导出未训练模型")
    split=int(len(base)*0.8)
    if split<100 or len(base)-split<10: raise RuntimeError("时间切分后训练/测试样本不足")
    # Train-only normalization; clip outliers for stable recurrent optimization.
    mean=X[:split].mean(0); scale=X[:split].std(0); scale[scale<1e-6]=1.0
    X=np.clip((X-mean)/scale,-10,10).astype(np.float32)
    train_frame=base.iloc[:split].reset_index(drop=True)
    demo,bc=weights_for(train_frame)
    env=make_env(base,X,0,split)
    def policy(weights):
        return lambda obs,prev: weights[env.index].copy()
    cfg=IRDPGConfig(obs_dim=X.shape[1]+4,action_dim=2,hidden_dim=128,num_layers=2,
        actor_lr=1e-4,critic_lr=1e-4,rnn_lr=1e-4,behavior_cloning=True,q_filter=True,
        lambda_policy=0.7,device="cuda" if torch.cuda.is_available() else "cpu")
    agent=IRDPGAgent(cfg)
    logs=train_irdpg(agent,env,episodes=a.episodes,expert_policy=policy(demo),
        behavior_cloning_policy=policy(bc),demo_episodes=a.demo_episodes,
        pretrain_updates=a.pretrain_updates,updates_per_episode=5,batch_size=4,
        sequence_length=256,log_every=5)
    # OOS environment begins at the final train bar; first fill is in the test segment.
    test_env=make_env(base,X,split-1,len(base))
    curve=evaluate(agent,test_env)
    report={"algorithm":"iRDPG","symbol":a.symbol,"execution_clock":"5min",
        "input_periods_minutes":[1,5,15,30,60],"feature_names":feature_names,
        "bars_aligned":len(base),"train_bars":split,"test_bars":len(base)-split,
        "train_start":str(base.datetime.iloc[0]),"train_end":str(base.datetime.iloc[split-1]),
        "test_start":str(base.datetime.iloc[split]),"test_end":str(base.datetime.iloc[-1]),
        "training_episodes":a.episodes,"demo_episodes":a.demo_episodes,
        "device":str(agent.device),"oos_metrics":performance_metrics(curve),
        "training_log":logs[-10:],
        "data_limitations":"AkShare/Eastmoney minute history is range-limited and may not provide 1m data over the same span as 5/15/30/60m. Backward-asof alignment uses only available past rows; missing raw features are zero-filled before train-only normalization and each timeframe has an explicit availability mask. No historical Level-2/order-book/tick/fund-flow/sector/fundamental data is fabricated.",
        "execution_limitations":"Simplified single-stock intraday simulator; limit-lock masks are inferred from OHLC and 10% limit rate for 002600, not official limit-price metadata or queue position. No partial fills/market impact. Research only."}
    with open(out/"oos_report.json","w",encoding="utf-8") as f: json.dump(report,f,ensure_ascii=False,indent=2)
    # Export recurrent actor with explicit hidden state for mobile ONNX Runtime integration.
    # Save the full training checkpoint before moving inference modules to CPU.
    agent.save(out/"irdpg_checkpoint.pt")
    actor=ActorExport(agent.rnn.cpu().eval(),agent.actor.cpu().eval())
    obs=torch.zeros(1,15,cfg.obs_dim)
    hidden=torch.zeros(cfg.num_layers,1,cfg.hidden_dim)
    torch.onnx.export(actor,(obs,hidden),str(out/"irdpg_actor.onnx"),
        input_names=["observation","hidden_in"],
        output_names=["portfolio_action","hidden_out"],
        dynamic_axes={"observation":{0:"batch",1:"sequence"},
          "hidden_in":{1:"batch"},"portfolio_action":{0:"batch"},
          "hidden_out":{1:"batch"}},opset_version=17,dynamo=False)
    np.savez_compressed(out/"normalization.npz",mean=mean,scale=scale)
    with open(out/"normalization.json","w",encoding="utf-8") as f:
        json.dump({"mean":mean.tolist(),"scale":scale.tolist()},f,ensure_ascii=False,indent=2)
    manifest={"model":"iRDPG recurrent Actor","version":"0.2.0","symbol":a.symbol,
        "obs_dim":cfg.obs_dim,"feature_dim":X.shape[1],"account_state_dim":4,
        "action_dim":2,"hidden_dim":cfg.hidden_dim,"num_layers":cfg.num_layers,
        "sequence_length":15,"onnx_inputs":["observation","hidden_in"],
        "onnx_outputs":["portfolio_action","hidden_out"],
        "feature_names":feature_names,"normalization":"normalization.json",
        "onnx":"irdpg_actor.onnx","checkpoint":"irdpg_checkpoint.pt",
        "oos_report":"oos_report.json","mobile_runtime":"ONNX Runtime; input is [batch,15,obs_dim] plus GRU hidden state [2,batch,128]"}
    with open(out/"model_manifest.json","w",encoding="utf-8") as f: json.dump(manifest,f,ensure_ascii=False,indent=2)
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)

if __name__=="__main__": main()
