"""Episode-based prioritized replay for recurrent iRDPG.

Complete episodes are stored; sampled windows are contiguous and never cross
episode boundaries. Demonstration episodes are protected from agent-data eviction.
"""
from dataclasses import dataclass
from typing import List, Sequence
import random
import numpy as np

@dataclass
class IRDPGTransition:
    obs: np.ndarray
    prev_action: np.ndarray
    action: np.ndarray
    expert_action: np.ndarray
    reward: float
    next_obs: np.ndarray
    done: bool
    has_expert: bool = True

@dataclass
class _Episode:
    items: List[IRDPGTransition]
    is_demo: bool
    priority: float

class EpisodePrioritizedReplay:
    def __init__(self, capacity=20000, alpha=0.6, beta=0.4,
                 beta_increment=1e-4, demo_priority_floor=0.1, seed=42):
        if capacity < 2: raise ValueError("capacity must be >= 2")
        self.capacity=int(capacity); self.alpha=float(alpha); self.beta=float(beta)
        self.beta_increment=float(beta_increment); self.demo_priority_floor=float(demo_priority_floor)
        self.rng=random.Random(seed); self.episodes=[]; self.max_priority=1.0

    def __len__(self):
        return sum(len(ep.items) for ep in self.episodes)

    def add_episode(self, transitions: Sequence[IRDPGTransition], is_demo=False):
        if not transitions: return
        if len(self.episodes)>=self.capacity:
            victim=next((i for i,e in enumerate(self.episodes) if not e.is_demo),None)
            if victim is None:
                if not is_demo: return
                victim=0
            self.episodes.pop(victim)
        p=max(self.max_priority,self.demo_priority_floor if is_demo else 1e-5)
        self.episodes.append(_Episode(list(transitions),bool(is_demo),p))

    def sample(self,batch_size,sequence_length):
        if not self.episodes: raise RuntimeError("empty iRDPG replay")
        n=min(int(batch_size),len(self.episodes))
        raw=np.asarray([max(e.priority,1e-6)**self.alpha for e in self.episodes],dtype=np.float64)
        probs=raw/raw.sum()
        idx=np.asarray(self.rng.choices(range(len(self.episodes)),weights=probs.tolist(),k=n),dtype=np.int64)
        self.beta=min(1.0,self.beta+self.beta_increment)
        weights=(len(self.episodes)*probs[idx])**(-self.beta)
        weights=(weights/weights.max()).astype(np.float32)
        result=[]
        for i in idx:
            seq=self.episodes[int(i)].items
            # The reference replay samples contiguous trajectory windows. The
            # observation itself contains the preceding market lookback window,
            # so the recurrent hidden state can be reset at this sampled boundary.
            if sequence_length is None or int(sequence_length)<=0 or len(seq)<=int(sequence_length):
                window=seq
            else:
                width=int(sequence_length)
                start=self.rng.randrange(0,len(seq)-width+1)
                window=seq[start:start+width]
            result.append((window,self.episodes[int(i)].is_demo))
        return result,weights,idx

    def update_priorities(self,indices,td_errors,actor_gradients=None,lambda0=1.0,epsilon=1e-5):
        if actor_gradients is None:
            actor_gradients=np.zeros_like(np.asarray(td_errors,dtype=np.float64))
        for i,td,grad in zip(indices,td_errors,actor_gradients):
            i=int(i)
            if 0<=i<len(self.episodes):
                # Paper Eq. (10): mean |TD error| + lambda0 * mean |dQ/da|
                # plus epsilon_D for demonstration episodes.
                demo_bonus=self.demo_priority_floor if self.episodes[i].is_demo else 0.0
                p=abs(float(td))+float(lambda0)*abs(float(grad))+demo_bonus+float(epsilon)
                self.episodes[i].priority=max(p,1e-8)
                self.max_priority=max(self.max_priority,self.episodes[i].priority)
