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
import requests
import baostock as bs

# Network resilience: retry transient TLS resets/timeouts before switching provider.
def retry_call(fn, *args, attempts=4, base_delay=1.5, **kwargs):
    last = None
    for attempt in range(attempts):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            last = exc
            if attempt + 1 < attempts:
                wait = base_delay * (2 ** attempt)
                print(f"[RETRY] {getattr(fn, '__name__', fn)} attempt={attempt+1}/{attempts} error={str(exc)[:140]} wait={wait:.1f}s", flush=True)
                time.sleep(wait)
    raise last

_BS_LOGGED_IN = False
def baostock_login():
    global _BS_LOGGED_IN
    if not _BS_LOGGED_IN:
        result = retry_call(bs.login, attempts=3)
        if result.error_code != "0":
            raise RuntimeError("BaoStock login failed: " + result.error_msg)
        _BS_LOGGED_IN = True

def baostock_logout():
    global _BS_LOGGED_IN
    if _BS_LOGGED_IN:
        try: bs.logout()
        finally: _BS_LOGGED_IN = False

def baostock_stock_basics(end_date):
    baostock_login()
    day = pd.to_datetime(end_date)
    last_error = None
    for offset in range(0, 16):
        candidate = (day - pd.Timedelta(days=offset)).strftime("%Y-%m-%d")
        try:
            rs = retry_call(bs.query_all_stock, candidate, attempts=2, base_delay=1)
            if rs.error_code != "0":
                last_error = rs.error_msg; continue
            rows=[]
            while (rs.error_code == "0") and rs.next():
                rows.append(rs.get_row_data())
            if rows:
                frame=pd.DataFrame(rows,columns=rs.fields)
                frame=frame[frame["code"].str.match(r"^(sh|sz)\.(600|601|603|605|688|000|001|002|003|300|301)",na=False)]
                frame["code"]=frame["code"].str.replace(r"^(sh|sz)\.","",regex=True)
                return frame.rename(columns={"code":"代码","code_name":"名称"})[["代码","名称"]]
        except Exception as exc: last_error=exc
    raise RuntimeError(f"BaoStock A-share list unavailable: {last_error}")

def norm_code(value):
    m = re.search(r"(\d{6})", str(value))
    return m.group(1) if m else None

def index_codes(symbol):
    # Try the usual AkShare endpoint, then the CSI provider endpoint.
    errors=[]
    for provider in (lambda: retry_call(ak.index_stock_cons, symbol=symbol),
                     lambda: retry_call(ak.index_stock_cons_csindex, symbol=symbol)):
        try:
            frame=provider()
            code_col=next((c for c in frame.columns if str(c) in ("品种代码","成分券代码","股票代码","代码","成分券代码")),None)
            if code_col is None:
                code_col=next((c for c in frame.columns if "代码" in str(c)),None)
            if code_col is None: raise RuntimeError(f"指数成分字段变化: {list(frame.columns)}")
            codes={c for c in frame[code_col].map(norm_code).dropna()}
            if len(codes)<20: raise RuntimeError(f"指数成分数量异常: {len(codes)}")
            print(f"[INDEX] {symbol} constituents={len(codes)}",flush=True)
            return codes
        except Exception as exc: errors.append(str(exc)[:180])
    raise RuntimeError(f"无法获取指数 {symbol} 成分，已尝试AkShare与中证接口: {' | '.join(errors)}")

def white_chip_pass(code, years):
    """Require 3 annual observations, positive net profit, ROE >=10%, positive CFO."""
    try:
        frame = retry_call(ak.stock_financial_analysis_indicator, symbol=code, start_year=str(years[0]), attempts=3, base_delay=1.0)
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

def _normalize_daily(x):
    if x is None or x.empty: return None
    rename={"日期":"date","开盘":"open","收盘":"close","最高":"high","最低":"low","成交量":"volume","成交额":"amount","换手率":"turnover"}
    x=x.rename(columns=rename)
    needed=["date","open","high","low","close","volume"]
    if not set(needed).issubset(x.columns): return None
    x["date"]=pd.to_datetime(x["date"],errors="coerce")
    for col in needed[1:]+["amount","turnover"]:
        if col in x: x[col]=pd.to_numeric(x[col],errors="coerce")
    if "amount" not in x.columns: x["amount"]=np.nan
    if "volume" not in x.columns: x["volume"]=np.nan
    x=x.dropna(subset=["date","open","high","low","close"])
    x=x[(x["open"]>0)&(x["high"]>0)&(x["low"]>0)&(x["close"]>0)&(x["high"]>=x["low"])]
    duplicate_count=int(x.duplicated("date",keep="last").sum())
    x=x.drop_duplicates("date",keep="last").sort_values("date")
    x.attrs["duplicate_dates_removed"]=duplicate_count
    return x

_EM_FAILS = 0
def daily_frame(code, start, end, adjust=""):
    global _EM_FAILS
    errors=[]
    if _EM_FAILS < 2:
        try:
            x=retry_call(ak.stock_zh_a_hist,symbol=code,period="daily",start_date=start,end_date=end,adjust=adjust,attempts=2,base_delay=1.0)
            result=_normalize_daily(x)
            if result is not None and not result.empty: return result
            _EM_FAILS += 1
        except Exception as exc:
            _EM_FAILS += 1; errors.append("AkShare:"+str(exc)[:120])
    else:
        errors.append("AkShare:skipped-after-repeated-failure")
    # Tencent daily is network-diverse from Eastmoney; good fallback when the
    # Eastmoney host or BaoStock account is unavailable from this network.
    try:
        prefix="sh" if code.startswith(("5","6","9")) else "sz"
        x=retry_call(ak.stock_zh_a_hist_tx,symbol=prefix+code,start_date=start,end_date=end,adjust=adjust,attempts=3,base_delay=1.0)
        result=_normalize_daily(x)
        if result is not None and not result.empty:
            # Tencent turnover is a fraction; normalize to percent to match Eastmoney.
            if "turnover" in result.columns and result["turnover"].median(skipna=True)<1:
                result["turnover"]=result["turnover"]*100.0
            result.attrs["provider"]="Tencent"
            return result
    except Exception as exc: errors.append("Tencent:"+str(exc)[:120])
    # BaoStock is an independent fallback for daily OHLCV; no fabricated bars.
    try:
        baostock_login()
        prefix="sh." if code.startswith(("5","6","9")) else "sz."
        rs=retry_call(bs.query_history_k_data_plus,prefix+code,
            "date,open,high,low,close,volume,amount,turn",
            start_date=pd.to_datetime(start).strftime("%Y-%m-%d"),
            end_date=pd.to_datetime(end).strftime("%Y-%m-%d"),
            frequency="d",adjustflag={"qfq":"2","hfq":"1"}.get(adjust,"3"),attempts=3,base_delay=1.0)
        if rs.error_code!="0": raise RuntimeError(rs.error_msg)
        rows=[]
        while rs.next(): rows.append(rs.get_row_data())
        if rows:
            x=pd.DataFrame(rows,columns=rs.fields).rename(columns={"turn":"turnover"})
            return _normalize_daily(x)
    except Exception as exc: errors.append("BaoStock:"+str(exc)[:120])
    print(f"[DATA-ERROR] {code}: {' | '.join(errors)}",flush=True)
    return None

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

def index_constituents(symbol):
    """Constituent code -> name map from the CSI provider (csi.com.cn)."""
    frame=retry_call(ak.index_stock_cons_csindex,symbol=symbol,attempts=3,base_delay=1.5)
    code_col=next((c for c in frame.columns if "成分券代码" in str(c)),None) or next(c for c in frame.columns if "代码" in str(c))
    name_col=next((c for c in frame.columns if "成分券名称" in str(c)),None) or next(c for c in frame.columns if "名称" in str(c))
    out={}
    for _,row in frame.iterrows():
        code=norm_code(row[code_col])
        if code: out[code]=str(row[name_col])
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--start",default="20200101"); p.add_argument("--end",default=pd.Timestamp.today().strftime("%Y%m%d"))
    p.add_argument("--data-dir",default="data/multistock"); p.add_argument("--max-stocks",type=int,default=5500)
    p.add_argument("--delay",type=float,default=0.15); p.add_argument("--whitechip-only",action="store_true")
    p.add_argument("--adjust",choices=["qfq","none"],default="qfq",
                   help="qfq: 采集前复权因子用于特征/净值，撮合仍用原始价；none: 不复权")
    p.add_argument("--universe",choices=["index","all"],default="index",
                   help="index: SSE50 + CSI300 union only; all: broad A-share market with financial screen")
    a=p.parse_args(); out=Path(a.data_dir); out.mkdir(parents=True,exist_ok=True)
    s50=index_codes("000016"); c300=index_codes("000300")
    pool={}
    for c in s50: pool.setdefault(c,set()).add("SSE50")
    for c in c300: pool.setdefault(c,set()).add("CSI300")
    names={}
    white=[]; screen_log=[]; market_codes=set()
    if a.universe=="index":
        # Index-only universe: no financial screen, no full-market listing request.
        for symbol in ("000016","000300"):
            try:
                names.update(index_constituents(symbol))
            except Exception as exc:
                print(f"[WARN] constituent names unavailable for {symbol}: {exc}",flush=True)
        basics=None; code_col=name_col=None
        print(f"[UNIVERSE] SSE50 + CSI300 union: {len(pool)} unique codes",flush=True)
    else:
        # Query all remaining A-share codes once, then apply strict financial screen.
        try:
            basics=retry_call(ak.stock_info_a_code_name,attempts=3,base_delay=1.5)
            code_col=next(c for c in basics.columns if "代码" in str(c))
            name_col=next(c for c in basics.columns if "名称" in str(c))
        except Exception as exc:
            print(f"[FALLBACK] AkShare stock list unavailable: {exc}; switching to BaoStock",flush=True)
            basics=baostock_stock_basics(a.end)
            code_col,name_col="代码","名称"
        for _,row in basics.iterrows():
            code=norm_code(row[code_col]); name=str(row[name_col])
            if not code or "ST" in name.upper() or "退" in name: continue
            # 扩展到全部可识别的正常 A 股；指数成分与白马标签作为来源标签保留。
            market_codes.add(code)
            pool.setdefault(code,set()).add("A_SHARE_MARKET")
            ok,reason=white_chip_pass(code,[pd.Timestamp(a.end).year-3,pd.Timestamp(a.end).year-2,pd.Timestamp(a.end).year-1])
            screen_log.append({"symbol":code,"name":name,"pass":ok,"reason":reason})
            if ok:
                white.append(code)
                pool.setdefault(code,set()).add("WHITE_CHIP")
            time.sleep(a.delay)
    symbols=sorted(pool)
    if a.whitechip_only: symbols=[s for s in symbols if "WHITE_CHIP" in pool[s]]
    # 优先保留指数核心成分，其次严格财务筛选通过的白马股，再纳入其他正常 A 股。
    symbols=sorted(symbols,key=lambda s:(0 if "SSE50" in pool[s] else 1 if "CSI300" in pool[s] else 2 if "WHITE_CHIP" in pool[s] else 3,s))[:a.max_stocks]
    if basics is not None:
        names=dict(zip(basics[code_col].map(norm_code),basics[name_col].astype(str)))
    rows=[]; loaded=[]; duplicate_counts={}
    for i,s in enumerate(symbols,1):
        try:
            f=daily_frame(s,a.start,a.end)
            if f is not None and len(f)>=120:
                f["provider"]=f.attrs.get("provider","Eastmoney")
                if a.adjust=="qfq":
                    try:
                        q=daily_frame(s,a.start,a.end,adjust="qfq")
                        if q is not None and not q.empty:
                            raw_close=f.set_index("date")["close"]
                            qfq_close=q.set_index("date")["close"].reindex(raw_close.index)
                            fac=(qfq_close/raw_close).replace([np.inf,-np.inf],np.nan).ffill().bfill()
                            if fac.notna().any(): f["adj_factor"]=fac.to_numpy()
                    except Exception as exc: print(f"[WARN] qfq {s}: {exc}",flush=True)
                if "adj_factor" not in f.columns: f["adj_factor"]=1.0
                duplicate_counts[s]=int(f.attrs.get("duplicate_dates_removed",0))
                f["symbol"]=s; f["name"]=names.get(s,""); f["sources"]=";".join(sorted(pool[s]))
                rows.append(f); loaded.append(s)
            print(f"[DATA] {i}/{len(symbols)} {s} rows={0 if f is None else len(f)}",flush=True)
        except Exception as e: print(f"[WARN] {s}: {e}",flush=True)
        time.sleep(a.delay)
    if len(loaded)<10: raise RuntimeError(f"有效股票仅{len(loaded)}只，至少10只才启动多股票训练")
    long=pd.concat(rows,ignore_index=True)
    dates=pd.DatetimeIndex(sorted(long.date.unique())); syms=sorted(loaded)
    T,N=len(dates),len(syms); F=8
    arrays={k:np.full((T,N),np.nan,dtype=np.float64) for k in ("open","high","low","close","volume","amount","adj_factor")}
    limit_up_locked=np.zeros((T,N),dtype=bool); limit_down_locked=np.zeros((T,N),dtype=bool)
    feat=np.zeros((T,N,F),dtype=np.float32); suspended=np.ones((T,N),dtype=bool)
    per_symbol_quality=[]
    for j,s in enumerate(syms):
        g=long[long.symbol==s].sort_values("date").drop_duplicates("date").set_index("date").reindex(dates)
        for k in arrays: arrays[k][:,j]=g[k].to_numpy(dtype=float)
        valid=g[["open","high","low","close","volume"]].notna().all(axis=1)
        valid &= (g["open"]>0)&(g["high"]>0)&(g["low"]>0)&(g["close"]>0)&(g["high"]>=g["low"])&(g["volume"]>0)
        positions=np.flatnonzero(valid.to_numpy())
        first=int(positions[0]) if len(positions) else None
        last=int(positions[-1]) if len(positions) else None
        span=(last-first+1) if first is not None else 0
        per_symbol_quality.append({
          "symbol":s,"valid_daily_rows":int(valid.sum()),
          "panel_calendar_days":int(T),
          "missing_sessions_after_listing":int(span-int(valid.sum())),
          "coverage_after_listing":round(float(valid.sum()/span),6) if span else 0.0,
          "first_valid_date":str(dates[first].date()) if first is not None else None,
          "last_valid_date":str(dates[last].date()) if last is not None else None,
          "duplicate_dates_removed":int(duplicate_counts.get(s,0))
        })
        suspended[:,j]=~valid.to_numpy()
        # 仅为组合估值前向填充价格；缺失/停牌日仍由 suspended 掩码禁止交易。
        for k in arrays: arrays[k][:,j]=pd.Series(arrays[k][:,j]).ffill().to_numpy()
        factor=pd.Series(arrays["adj_factor"][:,j],index=dates).ffill().fillna(1.0).clip(1e-6,1e6)
        gadj=g.copy()
        for col in ("open","high","low","close"): gadj[col]=g[col]*factor
        ff=features(gadj.loc[valid])
        feat[valid.to_numpy(),j,:]=ff.to_numpy(dtype=np.float32)
        # 涨跌停锁单：一字板（最高=最低）且涨跌幅触及板块限幅，则当日不可买/不可卖
        raw_close=g["close"].to_numpy(dtype=float)
        prev=np.roll(raw_close,1); prev[0]=np.nan
        pct=np.divide(raw_close-prev,prev,out=np.zeros(T),where=np.isfinite(prev)&(prev>0))
        ratio=np.full(T,0.10)
        if s.startswith(("300","301","688")):
            ratio[:]=np.where(dates>=pd.Timestamp("2020-08-24"),0.20,0.10)
        elif s.startswith(("4","8")): ratio[:]=0.30
        one_price=(g["high"].to_numpy(dtype=float)==g["low"].to_numpy(dtype=float))&(raw_close>0)
        limit_up_locked[1:,j]=(pct[1:]>=ratio[1:]-0.005)&one_price[1:]
        limit_down_locked[1:,j]=(pct[1:]<=-(ratio[1:]-0.005))&one_price[1:]
    valid_rows=np.isfinite(arrays["close"]).any(axis=1)
    dates=dates[valid_rows]; feat=feat[valid_rows]; suspended=suspended[valid_rows]
    limit_up_locked=limit_up_locked[valid_rows]; limit_down_locked=limit_down_locked[valid_rows]
    for k in arrays: arrays[k]=arrays[k][valid_rows]
    # Fill initial pre-listing holes with zero; they remain suspended and never tradable.
    for k in arrays: arrays[k]=np.nan_to_num(arrays[k],nan=0.0)
    np.savez_compressed(out/"panel.npz",dates=dates.strftime("%Y-%m-%d").to_numpy(dtype="U10"),
      symbols=np.asarray(syms,dtype="U6"),features=feat,open=arrays["open"],high=arrays["high"],
      low=arrays["low"],close=arrays["close"],volume=arrays["volume"],amount=arrays["amount"],
      suspended=suspended,adj_factor=arrays["adj_factor"],
      limit_up_locked=limit_up_locked,limit_down_locked=limit_down_locked)
    membership_count=sum(len(v) for v in pool.values())
    total_valid_rows=int(sum(x["valid_daily_rows"] for x in per_symbol_quality))
    total_missing_after_listing=int(sum(x["missing_sessions_after_listing"] for x in per_symbol_quality))
    meta={"symbols":syms,"symbol_count":N,"unique_symbol_count":len(set(syms)),
      "duplicates_removed":int(membership_count-len(pool)),
      "source_counts":{"SSE50":len(s50),"CSI300":len(c300),"A_SHARE_MARKET":len(market_codes),"WHITE_CHIP_passed":len(white)},
      "requested_date_start":pd.to_datetime(a.start).strftime("%Y-%m-%d"),"requested_date_end":pd.to_datetime(a.end).strftime("%Y-%m-%d"),
      "actual_panel_date_start":str(dates.min().date()),"actual_panel_date_end":str(dates.max().date()),
      "data_frequency":"daily OHLCV","calendar_date_count":int(len(dates)),
      "adjust_policy":("qfq factor stored in adj_factor; features/equity use adjusted prices, fills use unadjusted open" if a.adjust=="qfq" else "unadjusted"),
      "universe_asof":"current index constituents (not point-in-time); survivorship/look-ahead must be disclosed",
      "provider_counts":{k:int((long.provider==k).sum()) for k in long["provider"].dropna().unique()},
      "limit_lock_rule":"one-price session (high==low) with board limit ratio: 10% main board, 20% ChiNext/STAR after 2020-08-24, 30% BSE",
      "limit_up_locked_days":int(limit_up_locked.sum()),"limit_down_locked_days":int(limit_down_locked.sum()),
      "white_chip_rule":"3 completed annual records; each year net profit>0, ROE>=10%, operating cash flow (or positive per-share operating cash flow proxy)>0; unavailable fields fail closed",
      "screen_log":screen_log,"loaded_symbols":syms,
      "panel_quality":{"valid_daily_rows":total_valid_rows,
        "missing_sessions_after_listing":total_missing_after_listing,
        "mean_coverage_after_listing":round(float(np.mean([x["coverage_after_listing"] for x in per_symbol_quality])),6),
        "duplicate_daily_rows_removed":int(sum(x["duplicate_dates_removed"] for x in per_symbol_quality)),
        "symbols_below_80pct_coverage":[x["symbol"] for x in per_symbol_quality if x["coverage_after_listing"]<0.8]},
      "per_symbol_quality":per_symbol_quality}
    (out/"universe_manifest.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")
    long[long.symbol.isin(syms)].to_csv(out/"daily_long.csv",index=False,encoding="utf-8-sig")
    print(json.dumps(meta,ensure_ascii=False,indent=2),flush=True)
    baostock_logout()
if __name__=="__main__":
    try: main()
    finally: baostock_logout()
