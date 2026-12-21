"""Moody-Saffell differential Sharpe ratio used as iRDPG's step reward.

The reward is the derivative of the exponentially updated Sharpe ratio,
not the raw account return. The implementation is numerically guarded.
"""
from dataclasses import dataclass
import math

@dataclass
class DifferentialSharpeRatio:
    eta: float = 0.01
    epsilon: float = 1e-12
    alpha: float = 0.0
    beta: float = 1e-4
    initialized: bool = False

    def reset(self):
        self.alpha=0.0
        self.beta=1e-4
        self.initialized=False

    def __call__(self, account_return: float) -> float:
        r=float(account_return)
        da=r-self.alpha
        db=r*r-self.beta
        variance=max(self.beta-self.alpha*self.alpha,self.epsilon)
        reward=(self.beta*da-0.5*self.alpha*db)/(variance**1.5)
        self.alpha += self.eta*da
        self.beta += self.eta*db
        # Keep the exponential moment estimates unchanged; clamp only the
        # denominator variance above when evaluating the next DSR reward.
        self.initialized=True
        if not math.isfinite(reward):
            return 0.0
        return float(reward)

    def state_dict(self):
        return {"eta":self.eta,"alpha":self.alpha,"beta":self.beta,"initialized":self.initialized}

    def load_state_dict(self,state):
        self.eta=float(state["eta"]); self.alpha=float(state["alpha"])
        self.beta=float(state["beta"]); self.initialized=bool(state.get("initialized",True))
