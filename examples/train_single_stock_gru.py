#!/usr/bin/env python3
"""Shared single-stock GRU training on the 291-symbol data-v1 panel."""
import argparse,json,random
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
H=(5,10,20,40)
class Windows(Dataset):
 def __init__(self,x,ys,idx,L): self.x=x;self.ys=ys;self.idx=idx;self.L=L
 def __len__(self): return len(self.idx)
 def __getitem__(self,i):
  t,n=self.idx[i]
  return torch.from_numpy(self.x[t-self.L+1:t+1,n]),*(torch.as_tensor(y[t,n]) for y in self.ys)
class SharedGRU(nn.Module):
 def __init__(self,f,h=512,l=4):
  super().__init__();self.gru=nn.GRU(f,h,l,batch_first=True,dropout=.15 if l>1 else 0)
  self.trunk=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,128),nn.GELU(),nn.Dropout(.15))
  self.buy=nn.Linear(128,1);self.hold=nn.Linear(128,1);self.sell=nn.Linear(128,1)
  self.horizon=nn.Linear(128,4);self.ret=nn.Linear(128,1)
 def forward(self,x):
  z,_=self.gru(x);z=self.trunk(z[:,-1])
  return self.buy(z).squeeze(-1),self.hold(z).squeeze(-1),self.sell(z).squeeze(-1),self.horizon(z),self.ret(z).squeeze(-1)
def main():
 p=argparse.ArgumentParser()
 p.add_argument("--data",required=True);p.add_argument("--out",default="single-stock-output")
 p.add_argument("--epochs",type=int,default=18);p.add_argument("--seq-len",type=int,default=30)
 p.add_argument("--hidden",type=int,default=512);p.add_argument("--layers",type=int,default=4);p.add_argument("--seed",type=int,default=42)
 a=p.parse_args();random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
 d=np.load(a.data,allow_pickle=True);need={"dates","symbols","features","open","close","adj_factor"}
 assert need.issubset(d.files),f"missing {need-set(d.files)}"
 dates=d["dates"].astype(str);symbols=d["symbols"].astype(str);x=d["features"].astype("float32")
 op=d["open"].astype("float64");cl=d["close"].astype("float64");adj=d["adj_factor"].astype("float64")
 T,N,F=x.shape;L=a.seq_len
 assert N==291 and len(set(symbols))==291,(N,len(set(symbols)))
 assert op.shape==cl.shape==adj.shape==(T,N)
 px=cl*adj;entry=op*adj
 buy=np.zeros((T,N),np.float32);hold=buy.copy();sell=buy.copy();hor=np.zeros((T,N),np.int64);ret=buy.copy()
 valid=np.zeros((T,N),bool)
 # Forward labels only; all model inputs remain trailing 30-session features.
 for t in range(L-1,T-max(H)-1):
  rr=np.stack([px[t+h]/np.maximum(entry[t+1],1e-8)-1 for h in H])-0.003
  best=rr.max(axis=0);k=rr.argmax(axis=0)
  future=np.stack([px[t+h]/np.maximum(entry[t+1],1e-8)-1 for h in range(1,max(H)+1)])
  buy[t]=(best>.03);hold[t]=(best>.005);sell[t]=((future.min(axis=0)<-.04)|(best<=0))
  hor[t]=k;ret[t]=np.clip(best,-.5,1)
  valid[t]=np.isfinite(x[t]).all(axis=-1)&np.isfinite(best)&(entry[t+1]>0)
 cut=int(T*.70);vc=int(T*.85)
 def inds(lo,hi):
  ts,ns=np.where(valid & (np.arange(T)[:,None]>=max(L-1,lo)) & (np.arange(T)[:,None]<hi-max(H)))
  return list(zip(ts.tolist(),ns.tolist()))
 tri,vali,tei=inds(L-1,cut),inds(cut,vc),inds(vc,T-max(H)-1)
 assert tri and vali and tei,(len(tri),len(vali),len(tei))
 mu=np.nanmean(x[L-1:cut],axis=(0,1));sd=np.nanstd(x[L-1:cut],axis=(0,1));sd=np.where((sd<1e-6)|~np.isfinite(sd),1,sd)
 x=np.nan_to_num(np.clip((x-mu)/sd,-10,10),nan=0,posinf=0,neginf=0).astype("float32")
 dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
 def loader(ix,sh):return DataLoader(Windows(x,(buy,hold,sell,hor,ret),ix,L),batch_size=256,shuffle=sh)
 tr,va,te=loader(tri,True),loader(vali,False),loader(tei,False)
 m=SharedGRU(F,a.hidden,a.layers).to(dev);opt=torch.optim.AdamW(m.parameters(),lr=2e-4,weight_decay=1e-4)
 bce=nn.BCEWithLogitsLoss();ce=nn.CrossEntropyLoss();hub=nn.SmoothL1Loss()
 def loss(z,y):
  b,h,s,q,r=y
  return bce(z[0],b.float())+bce(z[1],h.float())+bce(z[2],s.float())+.5*ce(z[3],q.long())+.5*hub(z[4],r.float())
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True);best=float("inf");best_ep=0
 for ep in range(1,a.epochs+1):
  m.train();ls=[]
  for batch in tr:
   xb=batch[0].to(dev);y=[v.to(dev) for v in batch[1:]];z=m(xb);v=loss(z,y)
   opt.zero_grad();v.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step();ls.append(v.item())
  m.eval();vs=[]
  with torch.no_grad():
   for batch in va:vs.append(loss(m(batch[0].to(dev)),[v.to(dev) for v in batch[1:]]).item())
  score=float(np.mean(vs));print(json.dumps({"epoch":ep,"train_loss":float(np.mean(ls)),"val_loss":score}),flush=True)
  if score<best:
   best=score;best_ep=ep
   torch.save({"state_dict":m.state_dict(),"feature_dim":F,"hidden":a.hidden,"layers":a.layers,"seq_len":L,"horizons":H,"feature_mean":mu,"feature_std":sd,"symbols":symbols.tolist()},out/"single_stock_gru.pt")
 ck=torch.load(out/"single_stock_gru.pt",map_location=dev,weights_only=False);m.load_state_dict(ck["state_dict"]);m.eval()
 pp=[];yy=[];pr=[];yr=[]
 with torch.no_grad():
  for batch in te:
   z=m(batch[0].to(dev));pp.extend(torch.sigmoid(z[0]).cpu().numpy());yy.extend(batch[1].numpy());pr.extend(z[4].cpu().numpy());yr.extend(batch[5].numpy())
 from sklearn.metrics import roc_auc_score,brier_score_loss
 report={"model":"shared_single_stock_gru","symbols":N,"feature_dim":F,"gru_layers":a.layers,"hidden_dim":a.hidden,"sequence_length":L,"horizons":H,"train_samples":len(tri),"validation_samples":len(vali),"test_samples":len(tei),"train_end":dates[cut-1],"validation_end":dates[vc-1],"test_start":dates[vc],"test_end":dates[-1],"best_epoch":best_ep,"best_validation_loss":best,"test_buy_auc":float(roc_auc_score(yy,pp)) if len(set(yy))>1 else None,"test_buy_brier":float(brier_score_loss(yy,pp)),"test_return_mae":float(np.mean(np.abs(np.array(pr)-np.array(yr)))),"label_note":"Next-session open entry; best net close return over 5/10/20/40 sessions; 0.3% cost proxy. Supervised forward labels, not yet policy-gradient RL.","limitations":["historical current-index constituents create survivorship/look-ahead bias","one chronological holdout; walk-forward and multi-seed tests still required","not ready for live trading"]}
 (out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2));print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=="__main__":main()

# GPU-runner launch: preserve the established 4-layer GRU training configuration.
