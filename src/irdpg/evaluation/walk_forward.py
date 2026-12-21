"""Leakage-aware expanding walk-forward evaluation helpers."""
import numpy as np
import pandas as pd

def performance_metrics(equity,periods_per_year=252):
    equity=np.asarray(equity,dtype=np.float64)
    if equity.ndim!=1 or len(equity)<2: raise ValueError("equity 至少需要两个点")
    rets=equity[1:]/np.maximum(equity[:-1],1e-12)-1.0
    std=float(np.std(rets,ddof=1)) if len(rets)>1 else 0.0
    sharpe=float(np.mean(rets)/std*np.sqrt(periods_per_year)) if std>1e-12 else 0.0
    peaks=np.maximum.accumulate(equity)
    drawdowns=equity/np.maximum(peaks,1e-12)-1.0
    total=float(equity[-1]/max(equity[0],1e-12)-1.0)
    years=max(len(rets)/periods_per_year,1e-12)
    cagr=float((equity[-1]/max(equity[0],1e-12))**(1.0/years)-1.0) if equity[-1]>0 else -1.0
    return {"total_return":total,"cagr":cagr,"annualized_sharpe":sharpe,
            "annualized_volatility":std*np.sqrt(periods_per_year),
            "max_drawdown":float(drawdowns.min()),
            "win_rate":float(np.mean(rets>0)),"periods":int(len(rets))}

def expanding_splits(dates,min_train_periods=756,validation_periods=126,test_periods=126,step_periods=126):
    dates=pd.Index(pd.to_datetime(pd.Series(dates).drop_duplicates().sort_values()))
    splits=[]
    start=min_train_periods
    while start+validation_periods+test_periods<=len(dates):
        train=dates[:start]
        validation=dates[start:start+validation_periods]
        test=dates[start+validation_periods:start+validation_periods+test_periods]
        splits.append((train,validation,test))
        start+=step_periods
    if not splits: raise ValueError("样本长度不足以形成一个 train/validation/test 滚动窗口")
    return splits

def run_walk_forward(data,fit_model,predict_weights,simulate, date_col="date",
                     min_train_periods=756,validation_periods=126,
                     test_periods=126,step_periods=126):
    """Callbacks keep model/data schemas explicit and prevent hidden look-ahead.

    fit_model(train_frame, validation_frame) -> fitted model
    predict_weights(model, test_frame) -> target weights aligned to test dates/assets
    simulate(test_frame, weights) -> equity curve (including initial equity)
    All preprocessing/scalers must be fitted inside fit_model on train only.
    """
    frame=data.copy()
    frame[date_col]=pd.to_datetime(frame[date_col])
    dates=frame[date_col].drop_duplicates().sort_values()
    results=[]
    for fold,(train_dates,val_dates,test_dates) in enumerate(expanding_splits(
        dates,min_train_periods,validation_periods,test_periods,step_periods),1):
        train=frame[frame[date_col].isin(train_dates)].copy()
        val=frame[frame[date_col].isin(val_dates)].copy()
        test=frame[frame[date_col].isin(test_dates)].copy()
        model=fit_model(train,val)
        weights=predict_weights(model,test)
        equity=simulate(test,weights)
        results.append({"fold":fold,"train_start":str(train_dates[0].date()),
                        "train_end":str(train_dates[-1].date()),
                        "validation_start":str(val_dates[0].date()),
                        "validation_end":str(val_dates[-1].date()),
                        "test_start":str(test_dates[0].date()),
                        "test_end":str(test_dates[-1].date()),
                        **performance_metrics(equity)})
    return pd.DataFrame(results)
