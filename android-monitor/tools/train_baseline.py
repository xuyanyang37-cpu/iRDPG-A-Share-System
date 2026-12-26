#!/usr/bin/env python3
"""训练轻量 softmax 线性分类器。
CSV列：change_pct,intraday_range_pct,volume_ratio,label
label: 0=偏弱, 1=中性, 2=偏强。仅使用训练集拟合标准化参数和权重。
运行：python train_baseline.py quotes_labeled.csv ../app/src/main/assets/model_weights.json
注意：标签必须按未来收益/风险规则生成，严格按时间切分训练/验证集，避免未来数据泄漏。
"""
import csv, json, sys
import numpy as np

if len(sys.argv) != 3:
    raise SystemExit("用法: python train_baseline.py input.csv output.json")
rows=list(csv.DictReader(open(sys.argv[1],encoding="utf-8-sig")))
X=np.array([[float(r["change_pct"]),float(r["intraday_range_pct"]),float(r["volume_ratio"])] for r in rows],dtype=float)
y=np.array([int(r["label"]) for r in rows],dtype=int)
if len(rows)<100 or set(y)-{0,1,2}: raise SystemExit("至少100条有效样本，label只能为0/1/2")
mean=X.mean(axis=0); scale=X.std(axis=0); scale[scale<1e-8]=1
Z=(X-mean)/scale; W=np.zeros((3,3)); b=np.zeros(3); lr=0.03
Y=np.eye(3)[y]
for epoch in range(2500):
    logits=Z@W.T+b; logits-=logits.max(axis=1,keepdims=True)
    P=np.exp(logits); P/=P.sum(axis=1,keepdims=True)
    err=(P-Y)/len(y); W-=lr*(err.T@Z+0.002*W); b-=lr*err.sum(axis=0)
out={"model_name":"iRDPG-Mobile-Baseline","model_version":"0.2-trained","feature_names":["change_pct","intraday_range_pct","volume_ratio"],"mean":mean.tolist(),"scale":scale.tolist(),"classes":["偏弱","中性","偏强"],"weights":W.tolist(),"bias":b.tolist(),"is_trained":True,"train_samples":len(y),"notice":"请在独立时间段样本外验证后再用于研究决策。"}
with open(sys.argv[2],"w",encoding="utf-8") as f: json.dump(out,f,ensure_ascii=False,indent=2)
print("saved",sys.argv[2],"samples",len(y))
