"""Generic episode collector/trainer for the iRDPG algorithm.

Environment API: reset()->obs; step(action)->obs,reward,terminated,truncated,info.
Expert policy: callable(obs, previous_action)->simplex action.
"""
import numpy as np
from .irdpg_replay import IRDPGTransition

def collect_episode(env,agent,expert_policy=None,use_expert=False,explore=True,
                    behavior_cloning_policy=None):
    obs=np.asarray(env.reset(),dtype=np.float32)
    prev=np.zeros(agent.cfg.action_dim,dtype=np.float32); agent.reset_noise()
    trajectory=[]; total_reward=0.0
    while True:
        # Demonstration policy and hindsight BC labels are separate by design:
        # Dual Thrust populates the demo buffer; the paper's intraday-greedy
        # expert supplies BC targets. BC targets must never become live inputs.
        label_policy=behavior_cloning_policy or expert_policy
        has_expert=label_policy is not None
        expert=np.asarray(label_policy(obs,prev),dtype=np.float32) if has_expert else np.zeros(agent.cfg.action_dim,dtype=np.float32)
        demo_action=np.asarray(expert_policy(obs,prev),dtype=np.float32) if expert_policy is not None else expert
        action=demo_action.copy() if use_expert else agent.act(obs,prev,explore=explore)
        next_obs,reward,terminated,truncated,info=env.step(action)
        next_obs=np.asarray(next_obs,dtype=np.float32); done=bool(terminated or truncated)
        executed_action=np.asarray(info.get("target_weights",info.get("weights",action)),dtype=np.float32)
        trajectory.append(IRDPGTransition(obs.copy(),prev.copy(),executed_action.copy(),expert.copy(),
                                          float(reward),next_obs.copy(),done,has_expert))
        total_reward+=float(reward); obs,prev=next_obs,executed_action
        if done: break
    return trajectory,total_reward

def train_irdpg(agent,env,episodes=1000,expert_policy=None,behavior_cloning_policy=None,
                demo_episodes=100,pretrain_updates=200,updates_per_episode=20,batch_size=16,
                sequence_length=0,log_every=10):
    # Expert warm-up is explicitly stored as demonstration episodes.
    if expert_policy is not None:
        for _ in range(demo_episodes):
            demo,_=collect_episode(env,agent,expert_policy,use_expert=True,explore=False,
                                    behavior_cloning_policy=behavior_cloning_policy)
            agent.replay.add_episode(demo,is_demo=True)
        # Paper-style imitation pre-training happens before policy exploration.
        for _ in range(int(pretrain_updates)):
            agent.update(batch_size,sequence_length)
    logs=[]
    for episode in range(1,episodes+1):
        rollout,episode_reward=collect_episode(env,agent,expert_policy,False,True,
                                               behavior_cloning_policy=behavior_cloning_policy)
        agent.replay.add_episode(rollout,is_demo=False)
        updates=[x for x in (agent.update(batch_size,sequence_length) for _ in range(updates_per_episode)) if x]
        row={"episode":episode,"reward":episode_reward}
        if updates:
            row.update({k:float(np.mean([m[k] for m in updates])) for k in updates[0]})
        logs.append(row)
        if log_every and episode%log_every==0: print(row)
    return logs

def indexed_weight_policy(env,weight_matrix):
    """Create an expert callback aligned to env.index (one row per market date)."""
    weights=np.asarray(weight_matrix,dtype=np.float32)
    def policy(observation,previous_action):
        return weights[env.index].copy()
    return policy
