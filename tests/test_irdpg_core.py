import numpy as np
import torch
from src.irdpg.rl.irdpg_agent import IRDPGAgent, IRDPGConfig
from src.irdpg.rl.irdpg_replay import EpisodePrioritizedReplay, IRDPGTransition

def make_episode(n=8,obs_dim=5,action_dim=3):
    result=[]; prev=np.zeros(action_dim,dtype=np.float32)
    for i in range(n):
        obs=np.random.randn(obs_dim).astype(np.float32)
        a=np.array([0.5,0.3,0.2],dtype=np.float32)
        nxt=np.random.randn(obs_dim).astype(np.float32)
        result.append(IRDPGTransition(obs,prev.copy(),a,a,0.01,nxt,i==n-1,True))
        prev=a
    return result

def test_episode_replay_keeps_demo_and_samples_sequences():
    replay=EpisodePrioritizedReplay(capacity=3,seed=1)
    replay.add_episode(make_episode(),is_demo=True)
    replay.add_episode(make_episode(),is_demo=False)
    batch,weights,idx=replay.sample(2,4)
    assert len(batch)==2 and len(weights)==2 and len(idx)==2
    assert all(1<=len(seq)<=4 for seq,_ in batch)

def test_irdpg_update_cpu_smoke():
    cfg=IRDPGConfig(obs_dim=5,action_dim=3,hidden_dim=16,num_layers=1,device="cpu",actor_update_freq=1)
    replay=EpisodePrioritizedReplay(capacity=10,seed=2)
    replay.add_episode(make_episode(),is_demo=True)
    replay.add_episode(make_episode(),is_demo=False)
    agent=IRDPGAgent(cfg,replay)
    metrics=agent.update(batch_size=2,sequence_length=5)
    assert metrics is not None
    assert np.isfinite(metrics["critic_loss"])
    assert np.isfinite(metrics["actor_loss"])


def make_window_episode(n=8, window=4, obs_dim=5, action_dim=2):
    result=[]
    prev=np.zeros(action_dim,dtype=np.float32)
    for i in range(n):
        obs=np.random.randn(window,obs_dim).astype(np.float32)
        nxt=np.random.randn(window,obs_dim).astype(np.float32)
        action=np.array([0.6,0.4],dtype=np.float32)
        expert=np.array([1.0,0.0],dtype=np.float32)
        result.append(IRDPGTransition(obs,prev.copy(),action,expert,0.01,nxt,i==n-1,True))
        prev=action
    return result


def test_reference_shared_rnn_agent_accepts_sequence_windows():
    cfg=IRDPGConfig(obs_dim=5,action_dim=2,hidden_dim=16,num_layers=1,
                    device="cpu",actor_update_freq=1)
    replay=EpisodePrioritizedReplay(capacity=10,seed=7)
    replay.add_episode(make_window_episode(),is_demo=True)
    replay.add_episode(make_window_episode(),is_demo=False)
    agent=IRDPGAgent(cfg,replay)
    action=agent.act(np.zeros((4,5),dtype=np.float32),np.zeros(2,dtype=np.float32))
    assert action.shape==(2,)
    assert np.isclose(action.sum(),1.0)
    assert agent.rnn_hidden.shape==(1,1,16)
    metrics=agent.update(batch_size=2,sequence_length=5)
    assert metrics is not None
    assert np.isfinite(metrics["critic_loss"])
    assert np.isfinite(metrics["actor_loss"])
