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
                 episode_length=None):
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
        self._episode_end_bound=self.T-1 if episode_end is None else int(episode_end)
        self.episode_length=None if episode_length is None else int(episode_length)
        if self.episode_start<0 or self._episode_end_bound>=self.T or self._episode_end_bound-self.episode_start<2:
            raise ValueError("episode 日期范围无效，至少需要三个交易日")
        if self.episode_length is not None and (self.episode_length<2 or self.episode_length>self._episode_end_bound-self.episode_start):
            raise ValueError("episode_length 必须在 2 到可用训练区间长度之间")
        self.episode_end=self._episode_end_bound
        self.dsr_eta=float(dsr_eta); self.reset()

    @staticmethod
    def _mask(x,shape,default):
        return np.full(shape,default,dtype=bool) if x is None else np.asarray(x,dtype=bool)

    def reset(self):
        # Randomized training windows reduce repeated exposure to one fixed
        # historical path. OOS environments leave episode_length unset.
        if self.episode_length is not None:
            latest_start=self._episode_end_bound-self.episode_length
            self.index=int(np.random.randint(self.episode_start,latest_start+1))
            self.episode_end=self.index+self.episode_length
        else:
            self.index=self.episode_start
            self.episode_end=self._episode_end_bound
        self.cash=self.initial_cash
        self.shares=np.zeros(self.N,dtype=np.int64)
        self.locked_shares=np.zeros(self.N,dtype=np.int64)
        self.equity=self.initial_cash
        self.peak=self.initial_cash
        self.last_return=0.0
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
        # With a one-stock mandate, the action is categorical (one stock or cash),
        # not a fractional 292-way softmax allocation. Convert the selected stock
        # to the configured maximum exposure so probability dilution cannot leave
        # the account accidentally almost entirely in cash.
        if self.max_positions == 1:
            selected = int(np.argmax(a))
            projected = np.zeros(self.N + 1, dtype=np.float64)
            if selected < self.N:
                projected[selected] = min(self.max_weight, 1.0)
                projected[-1] = 1.0 - projected[selected]
            else:
                projected[-1] = 1.0
            return projected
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
            self.shares[j]+=qty
            self.locked_shares[j]+=qty
        return {"cash_after_orders":self.cash}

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
        reward=self.dsr(account_return)
        self.last_return=account_return
        self.peak=max(self.peak,self.equity)
        drawdown=self.equity/max(self.peak,1e-12)-1.0
        self.index=next_day
        terminated=self.index>=self.episode_end
        info={"equity":self.equity,"account_return":account_return,"dsr_reward":reward,
              "drawdown":drawdown,"cash":self.cash,"shares":self.shares.copy(),
              "target_weights":target.copy(),
              "sellable_shares":self.shares-self.locked_shares,
              "execution_day":self.index,**order_info}
        return self._observation(),float(reward),terminated,False,info
