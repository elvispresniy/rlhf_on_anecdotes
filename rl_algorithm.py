import torch
import torch.nn as nn
from torch.distributions import Categorical
import torch.nn.functional as F

from copy import deepcopy

from utils import Memory

class Reinforce(nn.Module):
    def __init__(
            self,
            net: nn.Module,
            gamma: float = 0.99,
            entropy_coef: float = 0.0
    ):
        super().__init__()

        self.net = net
        self.gamma = gamma
        self.entropy_coef = entropy_coef

        self.memory = Memory()

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.to(self.device)
        self.train()

    def get_pdparams(self, x: torch.Tensor, net=None):
        net = self.net if net is None else net
        return net(x)

    def act(self, state, net=None):
        net = self.net if net is None else net
        x = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        pdparams = self.get_pdparams(x, net)
        pd = Categorical(logits=pdparams)
        action = pd.sample()
        log_probs = pd.log_prob(action)
        entropy = pd.entropy()

        self.memory.update(
            log_probs=log_probs,
            entropy=entropy
        )

        return action.item()

    def calc_rets(self, batch) -> torch.Tensor:
        rewards = batch['rewards']
        T = len(rewards)

        rets = torch.zeros(T, device=self.device)
        future_ret = 0

        for t in reversed(range(T)):
            future_ret = rets[t] = rewards[t] + self.gamma * future_ret

        return rets

    def calc_policy_loss(self, batch, rets):
        log_probs = batch['log_probs']
        entropy = batch['entropy'].sum()
        loss = - (rets * log_probs).sum() - self.entropy_coef * entropy
        return loss
    
class A2C(Reinforce):
    def __init__(
            self,
            actor_net: nn.Module,
            critic_net: nn.Module,
            gamma: float = 0.99,
            entropy_coef: float = 0.0,
            lam: float|None = None,
            n_step: int|None = None
    ):
        super().__init__(actor_net, gamma, entropy_coef)

        self.critic = critic_net
        assert lam or n_step

        self.lam = lam
        self.n_step = n_step

        self.to(self.device)

    def calc_v(self, x):
        return self.critic(x).view(-1)

    def calc_nstep_rets(self, batch, next_v_pred):
        rewards = batch['rewards']
        rets = torch.zeros_like(rewards)
        future_ret = next_v_pred
        not_dones = 1 - batch['dones']

        T = min(len(rewards), self.n_step)
        for t in reversed(range(T)):
            rets[t] = future_ret = rewards[t] + self.gamma * future_ret * not_dones[t]

        return rets

    def calc_gaes(self, batch, v_preds):
        rewards = batch['rewards']
        not_dones = 1 - batch['dones']
        T = len(rewards)

        future_gae = torch.tensor(0.0, dtype=rewards.dtype, device=self.device)
        gaes = torch.zeros(T, device=self.device)

        for t in reversed(range(T)):
            delta = rewards[t] + self.gamma * v_preds[t + 1] * not_dones[t] - v_preds[t]
            gaes[t] = future_gae = delta + self.gamma * self.lam * not_dones[t] * future_gae

        return gaes

    def calc_advs_v_targets(self, batch, v_preds):
        next_state = batch['next_states'][-1]

        with torch.no_grad():
            next_v_pred = self.calc_v(next_state)
        v_preds = v_preds.detach()

        if self.lam:
            v_preds_all = torch.cat((v_preds, next_v_pred), dim=0)
            advs = self.calc_gaes(batch, v_preds_all)
        else:
            advs = self.calc_nstep_rets(batch, next_v_pred)
            advs -= v_preds

        v_targets = advs + v_preds
        return advs, v_targets


    def calc_v_loss(self, v_preds, v_targets):
        return F.mse_loss(v_preds, v_targets)
    
class PPO(A2C):
    def __init__(
            self,
            in_dim: int, out_dim: int,
            hid_dim: int,
            gamma: float = 0.99,
            entropy_coef: float = 0.0,
            lam: float|None = None,
            n_step: int|None = None,
            clip_eps: float = 0.1,
    ):
        super().__init__(in_dim, out_dim, hid_dim, gamma, entropy_coef, lam, n_step)

        self.old_net = deepcopy(self.net)

        self.clip_eps = clip_eps

        self.to(self.device)

    def calc_policy_loss(self, batch, advs):
        actions = batch['actions']
        states = batch['states']

        pdparams = self.get_pdparams(states)
        pd = Categorical(logits=pdparams)
        log_probs = pd.log_prob(actions)

        old_log_probs = batch['log_probs'].detach()

        ratios = torch.exp(log_probs - old_log_probs)
        sur1 = ratios * advs
        sur2 = torch.clip(ratios, 1 - self.clip_eps, 1 + self.clip_eps) * advs

        clip_loss = -torch.min(sur1, sur2).mean()
        entropy = pd.entropy().mean()
        entropy_penalty = -entropy * self.entropy_coef

        return clip_loss + entropy_penalty