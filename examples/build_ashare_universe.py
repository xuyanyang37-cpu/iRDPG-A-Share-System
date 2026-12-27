#!/usr/bin/env python3
"""Build a deduplicated SSE 50 + CSI 300 + quality white-chip A-share panel.

Uses AkShare public endpoints. Financial screening is deliberately fail-closed:
if the provider does not expose the required ROE/profit/cash-flow fields, a stock
is not silently labelled a white chip. Index constituents remain eligible.
"""
import argparse, json, re, time
from pathlib import Path
import numpy as np
import pandas as pd
import akshare as ak

def norm_code(value):
    m = re.search(r"(\d{6})", str(value))
    return m.group(1) if m else None

def index_codes(symbol):
    # AkShare's Eastmoney index constituent endpoint accepts index codes.
    frame = ak.index_stock_cons(symbol=symbol)
    code_col = next((c for c in frame.columns if str(c) in ("品种代码","成分券代码","股票代码","代码")), None)
    if code_col is None:
        raise RuntimeError(f"指数 {symbol} 成分接口字段变化: {list(frame.columns)}")
    return {c for c in frame[code_col].map(norm_code).dropna()}

def white_chip_pass(code, years):
    """Require 3 annual observations, positive net profit, ROE >=10%, positive CFO."""
    try:
        frame = ak.stock_financial_analysis_indicator(symbol=code, start_year=str(years[0]))
        if frame is None or frame.empty:
            return False, "no_financial_data"
        # AkShare field names vary by version; match known Chinese labels.
        cols = list(frame.columns)
        roe_col = next((c for c in cols if "净资产收益率" in str(c) or str(c).upper() == "ROE"), None)
        profit_col = next((c for c in cols if "净利润" in str(c) and "增长" not in str(c)), None)
        cash_col = next((c for c in cols if "经营活动产生的现金流量净额" in str(c) or "经营现金流量净额" in str(c) or "每股经营现金流" in str(c)), None)
        date_col = next((c for c in cols if "日期" in str(c) or "报告期" in str(c)), None)
        if not all((roe_col, profit_col, cash_col)):
            return False, "required_financial_fields_unavailable"
        x=frame.copy()
        for c in (roe_col,profit_col,cash_col):
            x[c]=pd.to_numeric(x[c].astype(str).str.replace("%","",regex=False).str.replace(",","",regex=False),errors="coerce")
        if date_col:
            x["_date"]=pd.to_datetime(x[date_col],errors="coerce")
            x=x[x["_date"].dt.year.isin(years)]
        x=x.dropna(subset=[roe_col,profit_col,cash_col]).sort_values(date_col) if date_col else x.dropna(subset=[roe_col,profit_col,cash_col])
        # Quarterly records: require at least 3 annual periods; take annual/December rows when possible.
        if date_col:
            annual=x[x["_date"].dt.month.eq(12)]
            if not annual.empty: x=annual
        x=x.tail(3)
        if len(x)<3: return False, "fewer_than_3_annual_records"
        ok=bool((x[roe_col]>=10).all() and (x[profit_col]>0).all() and (x[cash_col]>0).all())
        return ok, "pass" if ok else "financial_threshold_failed"
    except Exception as exc:
        return False, "financial_query_error:"+str(exc)[:160]

def daily_frame(code, start, end):
    x=ak.stock_zh_a_hist(symbol=code,period="daily",start_date=start,end_date=end,adjust="")
    if x is None or x.empty: return None
    rename={"日期":"date","开盘":"open","收盘":"close","最高":"high","最低":"low","成交量":"volume","成交额":"amount","换手率":"turnover"}
    x=x.rename(columns=rename)
    needed=["date","open","high","low","close","volume"]
    if not set(needed).issubset(x.columns): return None
    x["date"]=pd.to_datetime(x["date"])
    for c in needed[1:]+["amount","turnover"]:
        if c in x: x[c]=pd.to_numeric(x[c],errors="coerce")
    return x.dropna(subset=["open","high","low","close"]).drop_duplicates("date").sort_values("date")

def features(g):
    c=g.close.astype(float); o=g.open.astype(float); h=g.high.astype(float); l=g.low.astype(float); v=g.volume.astype(float)
    ma5=c.rolling(5,min_periods=1).mean(); ma20=c.rolling(20,min_periods=1).mean()
    vma20=v.rolling(20,min_periods=1).mean().replace(0,np.nan)
    # Relative volume and turnover make inputs more comparable across securities.
    turnover=pd.to_numeric(g.get("turnover",pd.Series(0,index=g.index)),errors="coerce").fillna(0)
    return pd.DataFrame({
      "ret1":c.pct_change().replace([np.inf,-np.inf],np.nan).fillna(0),
      "ret5":c.pct_change(5).replace([np.inf,-np.inf],np.nan).fillna(0),
      "intraday":((c-o)/o.replace(0,np.nan)).replace([np.inf,-np.inf],np.nan).fillna(0),
      "range":((h-l)/c.replace(0,np.nan)).replace([np.inf,-np.inf],np.nan).fillna(0),
      "ma5_gap":(c/ma5-1).replace([np.inf,-np.inf],np.nan).fillna(0),
      "ma20_gap":(c/ma20-1).replace([np.inf,-np.inf],np.nan).fillna(0),
      "relative_volume":(v/vma20-1).replace([np.inf,-np.inf],np.nan).fillna(0),
      "turnover_pct":turnover
    },index=g.index).astype(np.float32)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--start",default="20200101"); p.add_argument("--end",default=pd.Timestamp.today().strftime("%Y%m%d"))
    p.add_argument("--data-dir",default="data/multistock"); p.add_argument("--max-stocks",type=int,default=500)
    p.add_argument("--delay",type=float,default=0.25); p.add_argument("--whitechip-only",action="store_true")
    a=p.parse_args(); out=Path(a.data_dir); out.mkdir(parents=True,exist_ok=True)
    s50=index_codes("000016"); c300=index_codes("000300")
    pool={}
    for c in s50: pool.setdefault(c,set()).add("SSE50")
    for c in c300: pool.setdefault(c,set()).add("CSI300")
    # Query all remaining A-share codes once, then apply strict financial screen.
    basics=ak.stock_info_a_code_name()
    code_col=next(c for c in basics.columns if "代码" in str(c))
    name_col=next(c for c in basics.columns if "名称" in str(c))
    white=[]; screen_log=[]
    for _,row in basics.iterrows():
        code=norm_code(row[code_col]); name=str(row[name_col])
        if not code or "ST" in name.upper() or "退" in name: continue
        if code in pool: continue
        ok,reason=white_chip_pass(code,[pd.Timestamp(a.end).year-3,pd.Timestamp(a.end).year-2,pd.Timestamp(a.end).year-1])
        screen_log.append({"symbol":code,"name":name,"pass":ok,"reason":reason})
        if ok: white.append(code); pool.setdefault(code,set()).add("WHITE_CHIP")
        time.sleep(a.delay)
    symbols=sorted(pool)
    if a.whitechip_only: symbols=[s for s in symbols if "WHITE_CHIP" in pool[s]]
    # Deterministic balanced cap: index constituents first, then quality names.
    symbols=sorted(symbols,key=lambda s:(0 if "SSE50" in pool[s] else 1 if "CSI300" in pool[s] else 2,s))[:a.max_stocks]
    names=dict(zip(basics[code_col].map(norm_code),basics[name_col].astype(str)))
    rows=[]; loaded=[]
    for i,s in enumerate(symbols,1):
        try:
            f=daily_frame(s,a.start,a.end)
            if f is not None and len(f)>=120:
                f["symbol"]=s; f["name"]=names.get(s,""); f["sources"]=";".join(sorted(pool[s]))
                rows.append(f); loaded.append(s)
            print(f"[DATA] {i}/{len(symbols)} {s} rows={0 if f is None else len(f)}",flush=True)
        except Exception as e: print(f"[WARN] {s}: {e}",flush=True)
        time.sleep(a.delay)
    if len(loaded)<10: raise RuntimeError(f"有效股票仅{len(loaded)}只，至少10只才启动多股票训练")
    long=pd.concat(rows,ignore_index=True)
    dates=pd.DatetimeIndex(sorted(long.date.unique())); syms=sorted(loaded)
    T,N=len(dates),len(syms); F=8
    arrays={k:np.full((T,N),np.nan,dtype=np.float64) for k in ("open","high","low","close")}
    feat=np.zeros((T,N,F),dtype=np.float32); suspended=np.ones((T,N),dtype=bool)
    for j,s in enumerate(syms):
        g=long[long.symbol==s].sort_values("date").drop_duplicates("date").set_index("date").reindex(dates)
        for k in arrays: arrays[k][:,j]=g[k].to_numpy(dtype=float)
        suspended[:,j]=~np.isfinite(arrays["close"][:,j])
        # Forward-fill prices for valuation only; suspension mask prevents trades on missing sessions.
        for k in arrays: arrays[k][:,j]=pd.Series(arrays[k][:,j]).ffill().to_numpy()
        valid=g[["open","high","low","close","volume"]].notna().all(axis=1)
        ff=features(g.loc[valid])
        feat[valid.to_numpy(),j,:]=ff.to_numpy(dtype=np.float32)
    valid_rows=np.isfinite(arrays["close"]).any(axis=1)
    dates=dates[valid_rows]; feat=feat[valid_rows]; suspended=suspended[valid_rows]
    for k in arrays: arrays[k]=arrays[k][valid_rows]
    # Fill initial pre-listing holes with zero; they remain suspended and never tradable.
    for k in arrays: arrays[k]=np.nan_to_num(arrays[k],nan=0.0)
    np.savez_compressed(out/"panel.npz",dates=dates.strftime("%Y-%m-%d").to_numpy(dtype="U10"),
      symbols=np.asarray(syms,dtype="U6"),features=feat,open=arrays["open"],high=arrays["high"],
      low=arrays["low"],close=arrays["close"],suspended=suspended)
    meta={"symbols":syms,"symbol_count":N,"unique_symbol_count":len(set(syms)),
      "duplicates_removed":int(len(s50)+len(c300)+len(white)-len(set(s50)|set(c300)|set(white))),
      "source_counts":{"SSE50":len(s50),"CSI300":len(c300),"WHITE_CHIP_passed":len(white)},
      "date_start":str(dates.min().date()),"date_end":str(dates.max().date()),
      "white_chip_rule":"3 completed annual records; each year net profit>0, ROE>=10%, operating cash flow (or positive per-share operating cash flow proxy)>0; unavailable fields fail closed",
      "screen_log":screen_log,"loaded_symbols":syms}
    (out/"universe_manifest.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")
    long[long.symbol.isin(syms)].to_csv(out/"daily_long.csv",index=False,encoding="utf-8-sig")
    print(json.dumps(meta,ensure_ascii=False,indent=2),flush=True)
if __name__=="__main__": main()
