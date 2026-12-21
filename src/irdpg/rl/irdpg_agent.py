"""Imitative Recurrent Deterministic Policy Gradient (iRDPG).

This implements the central paper mechanisms: recurrent deterministic actor-critic,
target networks, OU exploration, expert demonstration cloning, optional Q-filter,
and prioritized episode replay. Actions are simplex portfolio weights.
"""
from dataclasses import dataclass
import copy
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .irdpg_replay import EpisodePrioritizedReplay

@dataclass
class IRDPGConfig:
    obs_dim:int
    action_dim:int
    hidden_dim:int=128
    num_layers:int=2
    gamma:float=0.95
    tau:float=0.002
    actor_lr:float=1e-4
    critic_lr:float=1e-4
    lambda_policy:float=0.7
    behavior_cloning:bool=True
    q_filter:bool=False
    actor_update_freq:int=3
    grad_clip:float=5.0
    ou_theta:float=0.18
    ou_sigma:float=0.3
    priority_lambda0:float=1.0
    device:str="cuda" if torch.cuda.is_available() else "cpu"

class _Actor(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.gru=nn.GRU(c.obs_dim+c.action_dim,c.hidden_dim,c.num_layers,batch_first=True,
                        dropout=0.0 if c.num_layers==1 else 0.1)
        self.head=nn.Sequential(nn.Linear(c.hidden_dim,c.hidden_dim),nn.ReLU(),
                                nn.Linear(c.hidden_dim,c.action_dim))
    def forward(self,obs,prev_action,hidden=None):
        h,state=self.gru(torch.cat((obs,prev_action),dim=-1),hidden)
        return torch.softmax(self.head(h),dim=-1),state

class _Critic(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.gru=nn.GRU(c.obs_dim+c.action_dim,c.hidden_dim,c.num_layers,batch_first=True,
                        dropout=0.0 if c.num_layers==1 else 0.1)
        self.head=nn.Sequential(nn.Linear(c.hidden_dim+c.action_dim,c.hidden_dim),nn.ReLU(),
                                nn.Linear(c.hidden_dim,c.hidden_dim//2),nn.ReLU(),
                                nn.Linear(c.hidden_dim//2,1))
    def forward(self,obs,prev_action,action):
        h,state=self.gru(torch.cat((obs,prev_action),dim=-1))
        return self.head(torch.cat((h,action),dim=-1)),state

class IRDPGAgent:
    def __init__(self,config:IRDPGConfig,replay=None):
        self.cfg=config; self.device=torch.device(config.device)
        self.actor=_Actor(config).to(self.device); self.critic=_Critic(config).to(self.device)
        self.actor_target=copy.deepcopy(self.actor).eval(); self.critic_target=copy.deepcopy(self.critic).eval()
        for p in self.actor_target.parameters(): p.requires_grad_(False)
        for p in self.critic_target.parameters(): p.requires_grad_(False)
        self.actor_opt=torch.optim.Adam(self.actor.parameters(),lr=config.actor_lr)
        self.critic_opt=torch.optim.Adam(self.critic.parameters(),lr=config.critic_lr)
        self.replay=replay or EpisodePrioritizedReplay()
        self.update_steps=0; self.ou_state=np.zeros(config.action_dim,dtype=np.float32)
        self.actor_hidden=None

    def reset_noise(self):
        self.ou_state.fill(0.0)
        self.actor_hidden=None

    @torch.no_grad()
    def act(self,obs,prev_action,explore=False):
        o=torch.as_tensor(np.asarray(obs),dtype=torch.float32,device=self.device).reshape(1,1,-1)
        p=torch.as_tensor(np.asarray(prev_action),dtype=torch.float32,device=self.device).reshape(1,1,-1)
        self.actor.eval()
        action,self.actor_hidden=self.actor(o,p,self.actor_hidden)
        self.actor_hidden=self.actor_hidden.detach()
        a=action[0,0].cpu().numpy()
        self.actor.train()
        if explore:
            self.ou_state += (self.cfg.ou_theta*(-self.ou_state)+self.cfg.ou_sigma*np.random.randn(self.cfg.action_dim)).astype(np.float32)
            logits=np.log(np.clip(a,1e-8,1.0))+self.ou_state
            logits-=logits.max(); a=np.exp(logits)/np.exp(logits).sum()
        return a.astype(np.float32)

    def update(self,batch_size=16,sequence_length=0):
        if len(self.replay.episodes)<2: return None
        samples,weights,indices=self.replay.sample(batch_size,sequence_length)
        pairs=[(j,int(idx),seq) for j,(idx,(seq,_demo)) in enumerate(zip(indices,samples)) if len(seq)>=2]
        if not pairs: return None
        sample_positions=[x[0] for x in pairs]
        indices=np.asarray([x[1] for x in pairs],dtype=np.int64)
        seqs=[x[2] for x in pairs]
        B=len(seqs); T=max(len(s) for s in seqs); od=self.cfg.obs_dim; ad=self.cfg.action_dim
        obs=np.zeros((B,T,od),np.float32); prev=np.zeros((B,T,ad),np.float32)
        act=np.zeros((B,T,ad),np.float32); expert=np.zeros((B,T,ad),np.float32)
        rew=np.zeros((B,T,1),np.float32); nxt=np.zeros((B,T,od),np.float32)
        done=np.ones((B,T,1),np.float32); mask=np.zeros((B,T,1),np.float32)
        expert_mask=np.zeros((B,T,1),np.float32)
        for b,seq in enumerate(seqs):
            for t,tr in enumerate(seq):
                obs[b,t]=tr.obs; prev[b,t]=tr.prev_action; act[b,t]=tr.action
                expert[b,t]=tr.expert_action; rew[b,t,0]=tr.reward; nxt[b,t]=tr.next_obs
                done[b,t,0]=float(tr.done); mask[b,t,0]=1.0
                expert_mask[b,t,0]=float(tr.has_expert)
        def ten(x): return torch.as_tensor(x,dtype=torch.float32,device=self.device)
        O,P,A,E,R,N,D,M,EM=map(ten,(obs,prev,act,expert,rew,nxt,done,mask,expert_mask))
        W=ten(weights[sample_positions]).view(B,1,1)
        # One-step bootstrap through target recurrent policy and value networks.
        with torch.no_grad():
            # Reconstruct target recurrent history from episode start. For each
            # transition t, bootstrap from the target Q at the next observation
            # after replaying [o_0,...,o_t,o_{t+1}] through the target GRUs.
            ext_obs=torch.cat([O[:,:1,:],N],dim=1)
            ext_prev=torch.cat([P[:,:1,:],A],dim=1)
            ext_action,_=self.actor_target(ext_obs,ext_prev)
            ext_q,_=self.critic_target(ext_obs,ext_prev,ext_action)
            next_q=ext_q[:,1:,:]
            y=R+self.cfg.gamma*(1.0-D)*next_q
        q,_=self.critic(O,P,A); td=y-q
        critic_loss=(F.smooth_l1_loss(q,y,reduction="none")*M*W).sum()/M.sum().clamp_min(1.0)
        self.critic_opt.zero_grad(set_to_none=True); critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(),self.cfg.grad_clip); self.critic_opt.step()
        self.update_steps+=1; actor_loss_value=0.0; bc_value=0.0
        if self.update_steps%self.cfg.actor_update_freq==0:
            policy_a,_=self.actor(O,P); q_policy,_=self.critic(O,P,policy_a)
            policy_loss=-(q_policy*M).sum()/M.sum().clamp_min(1.0)
            total=policy_loss
            if self.cfg.behavior_cloning and EM.sum().item()>0:
                q_expert,_=self.critic(O,P,E)
                bc=((policy_a-E)**2).sum(dim=-1,keepdim=True)*EM
                if self.cfg.q_filter: bc=bc*(q_expert>q_policy).float().detach()
                bc_loss=(bc*M*W).sum()/(M*EM).sum().clamp_min(1.0)
                total=self.cfg.lambda_policy*policy_loss+(1.0-self.cfg.lambda_policy)*bc_loss
                bc_value=float(bc_loss.detach().cpu())
            self.actor_opt.zero_grad(set_to_none=True); total.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(),self.cfg.grad_clip); self.actor_opt.step()
            actor_loss_value=float(policy_loss.detach().cpu())
            self._soft_update(self.actor,self.actor_target); self._soft_update(self.critic,self.critic_target)
        td_err=(td.detach().abs()*M).sum((1,2))/M.sum((1,2)).clamp_min(1.0)
        # Paper Eq. (10) also prioritizes episodes with large actor action-gradients.
        action_for_grad=A.detach().requires_grad_(True)
        q_for_grad,_=self.critic(O,P,action_for_grad)
        grad_action=torch.autograd.grad(q_for_grad.sum(),action_for_grad,retain_graph=False,
                                        create_graph=False,allow_unused=False)[0]
        grad_mag=(grad_action.abs()*M).sum((1,2))/M.sum((1,2)).clamp_min(1.0)
        self.replay.update_priorities(indices,td_err.detach().cpu().numpy(),
                                      grad_mag.detach().cpu().numpy(),
                                      lambda0=self.cfg.priority_lambda0)
        return {"critic_loss":float(critic_loss.detach().cpu()),"actor_loss":actor_loss_value,
                "bc_loss":bc_value,"mean_abs_td":float(td_err.mean().cpu())}

    def _soft_update(self,source,target):
        with torch.no_grad():
            for p,tp in zip(source.parameters(),target.parameters()):
                tp.data.mul_(1.0-self.cfg.tau).add_(p.data,alpha=self.cfg.tau)

    def save(self,path):
        torch.save({"config":self.cfg.__dict__,"actor":self.actor.state_dict(),"critic":self.critic.state_dict(),
                    "actor_target":self.actor_target.state_dict(),"critic_target":self.critic_target.state_dict(),
                    "actor_opt":self.actor_opt.state_dict(),"critic_opt":self.critic_opt.state_dict()},path)

    def load(self,path):
        state=torch.load(path,map_location=self.device)
        self.actor.load_state_dict(state["actor"]); self.critic.load_state_dict(state["critic"])
        self.actor_target.load_state_dict(state["actor_target"]); self.critic_target.load_state_dict(state["critic_target"])
        if "actor_opt" in state: self.actor_opt.load_state_dict(state["actor_opt"])
        if "critic_opt" in state: self.critic_opt.load_state_dict(state["critic_opt"])
