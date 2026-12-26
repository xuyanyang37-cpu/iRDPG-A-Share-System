#!/usr/bin/env python3
"""Download real 002600 daily bars, build forward-5-session labels, train a small on-device classifier.
The last 20% of dates are held out chronologically. No random split.
"""
import json, os, sys, time, urllib.parse, urllib.request
import numpy as np
CODE="0.002600"
BASE="https://push2his.eastmoney.com/api/qt/stock/kline/get"
def fetch(klt, beg, end, limit=1200):
    params={"secid":CODE,"klt":str(klt),"fqt":"1","beg":beg,"end":end,"lmt":str(limit),
      "fields1":"f1,f2,f3,f4,f5,f6","fields2":"f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61"}
    url=BASE+"?"+urllib.parse.urlencode(params)
    req=urllib.request.Request(url,headers={"User-Agent":"Mozilla/5.0","Referer":"https://quote.eastmoney.com/"})
    with urllib.request.urlopen(req,timeout=25) as r: obj=json.loads(r.read().decode("utf-8"))
    data=(obj.get("data") or {}).get("klines") or []
    return [x.split(",") for x in data]
def softmax(z):
    z=z-z.max(axis=1,keepdims=True); e=np.exp(z); return e/e.sum(axis=1,keepdims=True)
def main():
    os.makedirs("training-output",exist_ok=True)
    daily=fetch(101,"20240101","20500101",1200)
    minute=[]
    try: minute=fetch(1,"20260101","20500101",10000)
    except Exception as e: print("minute history unavailable, daily training continues:",e)
    if len(daily)<150: raise SystemExit("Daily history too short; refuse to export an untrained model.")
    # Eastmoney: date,open,close,high,low,volume,amount,amplitude,pct_change,change,turnover
    rows=[]
    for i,r in enumerate(daily):
        try:
            date=r[0]; op,cl,hi,lo,vol=map(float,r[1:6])
            if min(op,cl,hi,lo)<=0: continue
            prev_cl=float(daily[i-1][2]) if i>0 else cl\n            ret=(cl/prev_cl-1)*100.0 if prev_cl>0 else 0.0
            rng=(hi-lo)/cl*100.0
            close_pos=(cl-lo)/max(hi-lo,1e-8)
            # Add minute-bar realized range where available for the same trading day.
            same=[m for m in minute if m[0][:10]==date[:10]]
            if same:
                mh=max(float(m[3]) for m in same); ml=min(float(m[4]) for m in same)
                minute_range=(mh-ml)/cl*100.0
                rng=max(rng,minute_range)
            rows.append((date,[ret,rng,close_pos],cl))
        except (ValueError,IndexError): continue
    X=[]; y=[]; dates=[]
    # Label future 5-session close return: <=-2% weak, >=+2% strong, otherwise neutral.
    for i in range(len(rows)-5):
        future=(rows[i+5][2]/rows[i][2]-1)*100.0
        label=0 if future<=-2 else (2 if future>=2 else 1)
        X.append(rows[i][1]); y.append(label); dates.append(rows[i][0])
    X=np.asarray(X,dtype=np.float64); y=np.asarray(y,dtype=np.int64)
    split=int(len(X)*0.8)
    if split<100 or len(X)-split<25: raise SystemExit("Not enough samples for chronological train/test split.")
    xt, xv=X[:split],X[split:]; yt,yv=y[:split],y[split:]
    mean=xt.mean(0); scale=xt.std(0); scale[scale<1e-8]=1
    z=(xt-mean)/scale; zv=(xv-mean)/scale
    W=np.zeros((3,3)); b=np.zeros(3); onehot=np.eye(3)[yt]; lr=0.025
    for epoch in range(3000):
        p=softmax(z@W.T+b); err=(p-onehot)/len(yt)
        W-=lr*(err.T@z+0.001*W); b-=lr*err.sum(0)
    pv=softmax(zv@W.T+b); pred=pv.argmax(1)
    accuracy=float((pred==yv).mean())
    # Macro F1 and majority-class baseline on held-out period.
    f1=[]
    for c in range(3):
        tp=int(((pred==c)&(yv==c)).sum()); fp=int(((pred==c)&(yv!=c)).sum()); fn=int(((pred!=c)&(yv==c)).sum())
        pr=tp/max(tp+fp,1); rc=tp/max(tp+fn,1); f1.append(2*pr*rc/max(pr+rc,1e-12))
    majority=int(np.bincount(yt,minlength=3).argmax()); baseline=float((yv==majority).mean())
    model={"model_name":"iRDPG-Mobile-002600-DailyClassifier","model_version":"1.0-trained",
      "feature_names":["daily_return_pct","intraday_range_pct","close_position"],
      "mean":mean.tolist(),"scale":scale.tolist(),"classes":["偏弱","中性","偏强"],
      "weights":W.tolist(),"bias":b.tolist(),"is_trained":True,
      "training_symbol":"002600","training_samples":int(len(yt)),"validation_samples":int(len(yv)),
      "label_rule":"future_5_session_return: <=-2%=weak, >=+2%=strong, else neutral",
      "train_end":dates[split-1],"validation_start":dates[split],
      "notice":"真实历史行情训练的轻量分类基线；不是论文 iRDPG 强化学习策略，不构成买卖建议。"}
    out="android-monitor/app/src/main/assets/model_weights.json"
    with open(out,"w",encoding="utf-8") as f: json.dump(model,f,ensure_ascii=False,indent=2)
    metrics={"symbol":"002600","daily_bars":len(daily),"minute_bars":len(minute),"usable_samples":len(X),
      "train_samples":len(yt),"validation_samples":len(yv),"accuracy":accuracy,
      "macro_f1":float(np.mean(f1)),"majority_baseline_accuracy":baseline,
      "validation_period":[dates[split],dates[-1]],"class_counts_train":np.bincount(yt,minlength=3).tolist(),
      "class_counts_validation":np.bincount(yv,minlength=3).tolist()}
    with open("training-output/metrics.json","w",encoding="utf-8") as f: json.dump(metrics,f,ensure_ascii=False,indent=2)
    print(json.dumps(metrics,ensure_ascii=False,indent=2))
    if not np.isfinite(W).all(): raise SystemExit("Non-finite model weights.")
if __name__=="__main__": main()
