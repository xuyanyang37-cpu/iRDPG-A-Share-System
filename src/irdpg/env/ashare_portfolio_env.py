"""Daily-bar A-share portfolio simulator with conservative execution constraints.

Decision at close[t] -> orders at open[t+1] -> mark at close[t+1].
This is a research simulator, not an exchange matching engine. Inputs must be
point-in-time aligned and use unadjusted executable prices for fills.
"""
import numpy as np
from ..rewards.differential_sharpe import DifferentialSharpeRatio

class ASharePortfolioEnv:
    def __init__(self,features,open_price,high_price,low_price,close_price,
                 suspended=None,limit_up_locked=None,limit_down_locked=None,
                 initial_cash=1_000_000.0,max_positions=10,max_weight=0.15,
                 commission_rate=0.0003,min_commission=5.0,stamp_tax_rate=0.0005,
                 transfer_fee_rate=0.00001,slippage_rate=0.001,lot_size=100,
                 dsr_eta=0.01,episode_start=0,episode_end=None,
                 return_reward_weight=5.0,drawdown_penalty=2.0):
        self.features=np.asarray(features,dtype=np.float32)
        self.open=np.asarray(open_price,dtype=np.float64)
        self.high=np.asarray(high_price,dtype=np.float64)
        self.low=np.asarray(low_price,dtype=np.float64)
        self.close=np.asarray(close_price,dtype=np.float64)
        if self.close.ndim!=2: raise ValueError("价格矩阵必须为 [时间, 股票]")
        self.T,self.N=self.close.shape
        if self.open.shape!=self.close.shape or self.high.shape!=self.close.shape or self.low.shape!=self.close.shape:
            raise ValueError("OHLC 矩阵形状必须一致")
        if self.features.shape[:2]!=(self.T,self.N): raise ValueError("features 前两维必须为 [时间, 股票]")
        shape=self.close.shape
        self.suspended=self._mask(suspended,shape,False)
        self.limit_up_locked=self._mask(limit_up_locked,shape,False)
        self.limit_down_locked=self._mask(limit_down_locked,shape,False)
        self.initial_cash=float(initial_cash); self.max_positions=int(max_positions)
        self.max_weight=float(max_weight); self.commission_rate=float(commission_rate)
        self.min_commission=float(min_commission); self.stamp_tax_rate=float(stamp_tax_rate)
        self.transfer_fee_rate=float(transfer_fee_rate); self.slippage_rate=float(slippage_rate)
        self.lot_size=int(lot_size); self.episode_start=int(episode_start)
        self.episode_end=self.T-1 if episode_end is None else int(episode_end)
        if self.episode_start<0 or self.episode_end>=self.T or self.episode_end-self.episode_start<2:
            raise ValueError("episode 日期范围无效，至少需要三个交易日")
        self.dsr_eta=float(dsr_eta)
        self.return_reward_weight=float(return_reward_weight)
        self.drawdown_penalty=float(drawdown_penalty)
        self.reset()

    @staticmethod
    def _mask(x,shape,default):
        return np.full(shape,default,dtype=bool) if x is None else np.asarray(x,dtype=bool)

    def reset(self):
        self.index=self.episode_start
        self.cash=self.initial_cash
        self.shares=np.zeros(self.N,dtype=np.int64)
        self.locked_shares=np.zeros(self.N,dtype=np.int64)
        self.equity=self.initial_cash
        self.peak=self.initial_cash
        self.last_return=0.0
        # Track drawdown magnitude so the reward penalizes only NEW deterioration,
        # not the same underwater drawdown repeatedly on every subsequent day.
        self.previous_drawdown=0.0
        self.dsr=DifferentialSharpeRatio(eta=self.dsr_eta)
        return self._observation()

    def _observation(self):
        market=self.features[self.index].reshape(-1)
        equity=max(self.equity,1e-12)
        close=np.nan_to_num(self.close[self.index],nan=0.0)
        values=self.shares*close
        weights=values/equity
        account=np.concatenate([weights,np.asarray([self.cash/equity,
            np.log(equity/self.initial_cash),self.last_return],dtype=np.float32)])
        return np.concatenate([market.astype(np.float32),account.astype(np.float32)])

    def _project(self,action):
        a=np.asarray(action,dtype=np.float64).reshape(-1)
        if a.size!=self.N+1: raise ValueError(f"action 维度必须是 N+1={self.N+1}，最后一维为现金")
        a=np.clip(np.nan_to_num(a,nan=0.0,posinf=0.0,neginf=0.0),0.0,None)
        if a.sum()<=1e-12: a[-1]=1.0
        a/=a.sum()
        stock=a[:-1]
        if self.max_positions>0 and np.count_nonzero(stock>1e-8)>self.max_positions:
            keep=np.argsort(stock)[-self.max_positions:]
            mask=np.zeros(self.N); mask[keep]=1.0; stock*=mask
        stock=np.minimum(stock,self.max_weight)
        cash=max(0.0,1.0-stock.sum())
        return np.concatenate([stock,[cash]])

    def _fee(self,notional,is_sell):
        if notional<=0: return 0.0
        commission=max(self.min_commission,notional*self.commission_rate)
        transfer=notional*self.transfer_fee_rate
        stamp=notional*self.stamp_tax_rate if is_sell else 0.0
        return commission+transfer+stamp

    def _execute_next_open(self,target,day):
        op=self.open[day]
        buy_notional=0.0
        sell_notional=0.0
        # Yesterday's purchases become sellable today; today's new buys are locked.
        self.locked_shares.fill(0)
        valid=np.isfinite(op)&(op>0)&(~self.suspended[day])
        equity_open=self.cash+float(np.dot(self.shares,np.nan_to_num(op,nan=0.0)))
        desired_value=target[:-1]*equity_open
        current_value=self.shares*np.nan_to_num(op,nan=0.0)
        # Sell first. T+1: shares bought on this same trading day cannot be sold.
        for j in range(self.N):
            if not valid[j] or self.limit_down_locked[day,j]: continue
            sellable=max(0,int(self.shares[j]-self.locked_shares[j]))
            excess=max(0.0,current_value[j]-desired_value[j])
            qty=min(sellable,int(excess/max(op[j]*(1-self.slippage_rate),1e-12)))
            qty=(qty//self.lot_size)*self.lot_size
            if qty<=0: continue
            px=op[j]*(1-self.slippage_rate); notional=qty*px
            self.cash+=notional-self._fee(notional,True)
            sell_notional+=notional
            self.shares[j]-=qty
            if self.shares[j]==0: self.locked_shares[j]=0
        # Buy only if not locked at limit-up; lot-size rounding and cash check.
        for j in range(self.N):
            if not valid[j] or self.limit_up_locked[day,j]: continue
            px=op[j]*(1+self.slippage_rate)
            held_value=self.shares[j]*op[j]
            gap=max(0.0,desired_value[j]-held_value)
            qty=int(gap/max(px,1e-12))
            qty=(qty//self.lot_size)*self.lot_size
            while qty>0:
                notional=qty*px; fee=self._fee(notional,False)
                if notional+fee<=self.cash: break
                qty-=self.lot_size
            if qty<=0: continue
            notional=qty*px; fee=self._fee(notional,False)
            self.cash-=notional+fee
            buy_notional+=notional
            self.shares[j]+=qty
            self.locked_shares[j]+=qty
        traded_notional=buy_notional+sell_notional
        return {"cash_after_orders":self.cash,"buy_notional":buy_notional,"sell_notional":sell_notional,"traded_notional":traded_notional}

    def step(self,action):
        if self.index>=self.episode_end: raise RuntimeError("episode 已结束，请 reset")
        target=self._project(action)
        next_day=self.index+1
        previous_equity=self.equity
        order_info=self._execute_next_open(target,next_day)
        close=self.close[next_day]
        marked=np.where(np.isfinite(close)&(close>0),close,0.0)
        self.equity=max(0.0,self.cash+float(np.dot(self.shares,marked)))
        account_return=self.equity/max(previous_equity,1e-12)-1.0
        dsr_reward=self.dsr(account_return)
        self.last_return=account_return
        self.peak=max(self.peak,self.equity)
        drawdown=self.equity/max(self.peak,1e-12)-1.0
        current_drawdown=max(0.0,-drawdown)
        drawdown_increase=max(0.0,current_drawdown-self.previous_drawdown)
        reward=(dsr_reward + self.return_reward_weight*account_return
                - self.drawdown_penalty*drawdown_increase)
        self.previous_drawdown=current_drawdown
        self.index=next_day
        terminated=self.index>=self.episode_end
        position_values=self.shares*marked
        actual_weights=np.concatenate([position_values/max(self.equity,1e-12),np.asarray([self.cash/max(self.equity,1e-12)])])
        turnover=order_info["traded_notional"]/max(previous_equity,1e-12)
        info={"equity":self.equity,"account_return":account_return,"dsr_reward":dsr_reward,
              "drawdown":drawdown,"drawdown_increase":drawdown_increase,
              "risk_adjusted_reward":reward,"cash":self.cash,"cash_weight":float(actual_weights[-1]),
              "shares":self.shares.copy(),"actual_weights":actual_weights,
              "stock_exposure":float(actual_weights[:-1].sum()),
              "active_positions":int(np.count_nonzero(self.shares)),"turnover":float(turnover),
              "buy_notional":order_info["buy_notional"],"sell_notional":order_info["sell_notional"],
              "target_weights":target.copy(),"sellable_shares":self.shares-self.locked_shares,
              "execution_day":self.index,**order_info}
        return self._observation(),float(reward),terminated,False,info
