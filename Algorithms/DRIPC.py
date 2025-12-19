import copy
import numpy as np
import random
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

'''
Original TD3-BC code - https://github.com/sfujim/TD3_BC
Vectorised Linear code - https://github.com/tinkoff-ai/CORL/blob/main/algorithms/sac_n.py
'''

def AvgL1Norm(x, eps=1e-8):
    return x / x.abs().mean(-1, keepdim=True).clamp(min=eps)

class VectorizedLinear(nn.Module):
    def __init__(self, in_features, out_features, ensemble_size):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.ensemble_size = ensemble_size

        self.weight = nn.Parameter(torch.empty(ensemble_size, in_features, out_features))
        self.bias = nn.Parameter(torch.empty(ensemble_size, 1, out_features))

        self.reset_parameters()

    def reset_parameters(self):
        # default pytorch init for nn.Linear module
        for layer in range(self.ensemble_size):
            nn.init.kaiming_uniform_(self.weight[layer], a=math.sqrt(5))

        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight[0])
        bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # input: [ensemble_size, batch_size, input_size]
        # weight: [ensemble_size, input_size, out_size]
        # out: [ensemble_size, batch_size, out_size]
        return x @ self.weight + self.bias


class VectorizedCritic(nn.Module):
    def __init__(self, state_dim, action_dim, num_critics=2, hidden_dim=256):
        super(VectorizedCritic, self).__init__()

        self.l1 = VectorizedLinear(state_dim + action_dim, hidden_dim, num_critics)
        self.l2 = VectorizedLinear(hidden_dim, hidden_dim, num_critics)
        self.l3 = VectorizedLinear(hidden_dim, hidden_dim, num_critics)
        self.qs = VectorizedLinear(hidden_dim, 1, num_critics)

        self.num_critics = num_critics

    def forward(self, state, action):
        state_action = torch.cat([state, action], dim=-1)
        state_action = state_action.unsqueeze(0).repeat_interleave(self.num_critics, dim=0)

        q_values = F.relu(self.l1(state_action))
        q_values = F.relu(self.l2(q_values))
        q_values = F.relu(self.l3(q_values))
        q_values = self.qs(q_values)

        return q_values.squeeze(-1)


class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action, hidden_dim=256, use_dropout=False, dropout_p=0.1):
        super(Actor, self).__init__()

        self.l1 = nn.Linear(state_dim, hidden_dim)
        self.l2 = nn.Linear(hidden_dim, hidden_dim)
        self.l2b = nn.Linear(hidden_dim, hidden_dim)
        self.l3 = nn.Linear(hidden_dim, action_dim)
        self.use_dropout = use_dropout
        self.dropout_p = dropout_p
        if use_dropout:
            self.dropout1 = nn.Dropout(p=dropout_p)
            self.dropout2 = nn.Dropout(p=dropout_p)
            self.dropout3 = nn.Dropout(p=dropout_p)

        self.max_action = max_action

    def forward(self, state):
        a = F.relu(self.l1(state))
        if self.use_dropout:
            a = self.dropout1(a)
        a = F.relu(self.l2(a))
        if self.use_dropout:
            a = self.dropout2(a)
        a = F.relu(self.l2b(a))
        if self.use_dropout:
            a = self.dropout3(a)
        a = self.max_action * torch.tanh(self.l3(a))

        return a


class Encoder(nn.Module):
    def __init__(self, state_dim, action_dim, num_critics, zs_dim=256, hdim=256, activ=F.relu):
        super(Encoder, self).__init__()

        self.activ = activ
        self.num_critics = num_critics

        # state encoder
        self.zs1 = nn.Linear(state_dim, hdim)
        self.zs2 = nn.Linear(hdim, hdim)
        self.zs3 = nn.Linear(hdim, zs_dim)

        # state-action encoder
        self.zsa1 = VectorizedLinear(zs_dim + action_dim, hdim, num_critics)
        self.zsa2 = VectorizedLinear(hdim, hdim, num_critics)
        self.zsa3 = VectorizedLinear(hdim, zs_dim, num_critics)
        self.zsa4 = VectorizedLinear(hdim, 1, num_critics)

    def zs(self, state):
        zs = self.activ(self.zs1(state))
        zs = self.activ(self.zs2(zs))
        zs = AvgL1Norm(self.zs3(zs))
        return zs

    def zsa(self, zs, action):
        state_action = torch.cat([zs, action], dim=-1)
        state_action = state_action.unsqueeze(0).repeat_interleave(self.num_critics, dim=0)
        zsa = self.activ(self.zsa1(state_action))
        zsa = self.activ(self.zsa2(zsa))
        zsa = self.zsa3(zsa)
        return zsa


### DRIPC Agent ###
class DRIPC(object):
    def __init__(self, state_dim, action_dim, max_action, theta, decay=0.99, decay_freq=20000, num_critics=2,
                 batch_size=256, gamma=0.99, tau=0.005, lr=3e-4,
                 policy_noise=0.2, noise_clip=0.5, policy_freq=2, device="cpu",
                 use_min=True, use_dropout=False, dropout_p=0.0):

        self.use_min = use_min
        self.use_dropout = use_dropout
        self.dropout_p = dropout_p

        self.actor = Actor(state_dim, action_dim, max_action, use_dropout=use_dropout, dropout_p=dropout_p).to(device)
        self.actor_target = copy.deepcopy(self.actor)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)

        self.critic = VectorizedCritic(state_dim, action_dim, num_critics).to(device)
        self.critic_target = copy.deepcopy(self.critic)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=lr)

        self.encoder = Encoder(state_dim, action_dim, 10, 256, 256).to(device)
        self.encoder_optimizer = torch.optim.Adam(self.encoder.parameters(), lr=3e-4)
        self.fixed_encoder = copy.deepcopy(self.encoder)

        self.max_action = max_action
        self.gamma = gamma
        self.tau = tau
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self.policy_freq = policy_freq
        self.device = device
        self.batch_size = batch_size
        self.num_critics = num_critics

        self.critic_loss_history = []
        self.actor_loss_history = []
        self.theta = theta
        self.decay = decay
        self.decay_freq = decay_freq

        self.bc_ratio = 1
        self.total_it = 0

    def choose_action(self, state):
        with torch.no_grad():
            state = torch.Tensor(state.reshape(1, -1)).to(self.device)
            action = self.actor(state)

        return action.cpu().numpy().flatten()

    def train_offline(self, replay_buffer, iterations=1, beta=0.4):

        log_dict = {}
        for it in range(iterations):
            indices = torch.randint(0, len(replay_buffer[0]), size=(self.batch_size,))
            state = torch.index_select(replay_buffer[0], 0, indices).to(self.device)
            action = torch.index_select(replay_buffer[1], 0, indices).to(self.device)
            reward = torch.index_select(replay_buffer[2], 0, indices).to(self.device)
            next_state = torch.index_select(replay_buffer[3], 0, indices).to(self.device)
            done = torch.index_select(replay_buffer[4], 0, indices).to(self.device)

            # Critic #
            self.total_it += 1

            with torch.no_grad():
                next_zs = self.fixed_encoder.zs(next_state)
            zs = self.encoder.zs(state)
            pred_zs = self.encoder.zsa(zs, action)
            next_zs=next_zs.unsqueeze(0).repeat_interleave(10, dim=0)

            encoder_loss = F.mse_loss(pred_zs, next_zs)
            self.encoder_optimizer.zero_grad()
            encoder_loss.backward()
            self.encoder_optimizer.step()

            with torch.no_grad():
                noise = (torch.randn_like(action) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
                next_action = (self.actor_target(next_state) + noise).clamp(-self.max_action, self.max_action)
                if self.use_min:
                    q_values = self.critic_target(next_state, next_action).min(0)[0]
                else:
                    q_values = self.critic_target(next_state, next_action)

                targetQ = reward + (1 - done) * self.gamma * q_values
            q_values_all = self.critic(state, action)
            std_q = torch.std(q_values_all, dim=0)
            std_zs=torch.mean(torch.std(pred_zs, dim=0),dim=1)
            
            zs_ = self.encoder.zs(next_state)
            pred_zs_ = self.encoder.zsa(zs_, next_action)
            std_zs_=torch.mean(torch.std(pred_zs_, dim=0),dim=1)

            q_values_all_next = self.critic(next_state, next_action)
            std_q_next = torch.std(q_values_all_next, dim=0)

            critic_loss = F.mse_loss(q_values_all,
                                     targetQ - self.theta * std_zs.detach())  # Ignore warning if using shared targets - we want broadcasting

            log_dict["it"] = self.total_it
            log_dict["critic_loss"] = critic_loss.item()
            log_dict["std_zs_"] = std_zs_.mean().item()
            log_dict["std_zs"] = std_zs.mean().item()
            log_dict["Usa"] = std_q.mean().item()
            log_dict["Us,a,"] = std_q_next.mean().item()
            log_dict["Qs,a,"] = q_values_all_next.mean().item()
            log_dict["Qsa"] = q_values_all.mean().item()
            log_dict["targetQ"] = targetQ.mean().item()

            self.critic_loss_history.append(critic_loss.item())
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            self.critic_optimizer.step()

            if self.total_it % self.decay_freq == 0:
                self.bc_ratio = self.bc_ratio * self.decay
                print("bc_ratio",self.bc_ratio)
                print("mean", torch.mean(q_values_all, dim=0).mean())
                print("std", torch.std(q_values_all, dim=0).mean())
                print("max", q_values_all.max(0)[0].mean())
                print("min", q_values_all.min(0)[0].mean())

            # Actor #
            if self.total_it % self.policy_freq == 0:
                policy_actions = self.actor(state)
                Q = self.critic(state, policy_actions)
                std_q_pred = torch.std(Q, dim=0)
                log_dict["Usa,"] = std_q_pred.mean().item()


                Q = Q.min(0)[0]
                Q_in = self.critic(state, action).min(0)[0]


                Q_in = Q_in / Q.abs().mean().detach()

                Q /= Q.abs().mean().detach()

                bc_loss = F.mse_loss(policy_actions, action)
                q_bc_loss = F.mse_loss(Q_in, Q)

                actor_loss = -Q.mean() + beta * self.bc_ratio * bc_loss \
                             + beta * (1 - self.bc_ratio) * q_bc_loss

                self.actor_loss_history.append(actor_loss.item())
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                self.actor_optimizer.step()

                for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                    target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

                for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                    target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
                for param, target_param in zip(self.encoder.parameters(), self.fixed_encoder.parameters()):
                    target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        return log_dict

    def save(self, path):
        """Save complete Agent state, including model parameters, optimizer states, and training progress"""
        state = {
            'encoder_state_dict': self.encoder.state_dict(),
            'actor_state_dict': self.actor.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
            'encoder_optimizer_state_dict': self.encoder_optimizer.state_dict(),
            'actor_optimizer_state_dict': self.actor_optimizer.state_dict(),
            'critic_optimizer_state_dict': self.critic_optimizer.state_dict(),
            'total_it': self.total_it,
            # Additional parameters can be added here if needed
        }
        torch.save(state, path)
        print(f"Agent state saved to: {path}")

    def load(self, path):
        """Load complete Agent state from the given path"""
        state = torch.load(path, map_location=self.device)
        self.encoder.load_state_dict(state['encoder_state_dict'])
        self.actor.load_state_dict(state['actor_state_dict'])
        self.critic.load_state_dict(state['critic_state_dict'])
        self.encoder_optimizer.load_state_dict(state['encoder_optimizer_state_dict'])
        self.actor_optimizer.load_state_dict(state['actor_optimizer_state_dict'])
        self.critic_optimizer.load_state_dict(state['critic_optimizer_state_dict'])
        self.total_it = state['total_it']
        # Synchronize target networks
        self.fixed_encoder = copy.deepcopy(self.encoder)
        self.actor_target = copy.deepcopy(self.actor)
        self.critic_target = copy.deepcopy(self.critic)
        print(f"Agent state loaded from {path}, current iteration: {self.total_it}")


class Agent(object):
    def __init__(self, state_dim, action_dim, max_action, theta, decay=0.99, decay_freq=20000, num_critics=2,
                 batch_size=256, gamma=0.99, tau=0.005, lr=3e-4,
                 policy_noise=0.2, noise_clip=0.5, policy_freq=2, device="cpu"):

        self.actor = Actor(state_dim, action_dim, max_action).to(device)
        self.actor_target = copy.deepcopy(self.actor)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)

        self.critic = VectorizedCritic(state_dim, action_dim, num_critics).to(device)
        self.critic_target = copy.deepcopy(self.critic)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=lr)

        self.encoder = Encoder(state_dim, action_dim, 10, 256, 256).to(device)
        self.encoder_optimizer = torch.optim.Adam(self.encoder.parameters(), lr=3e-4)
        self.fixed_encoder = copy.deepcopy(self.encoder)

        self.max_action = max_action
        self.gamma = gamma
        self.tau = tau
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self.policy_freq = policy_freq
        self.device = device
        self.batch_size = batch_size
        self.num_critics = num_critics

        self.critic_loss_history = []
        self.actor_loss_history = []
        self.theta = theta
        self.decay = decay
        self.decay_freq = decay_freq

        self.bc_ratio = 1
        self.total_it = 0

    def choose_action(self, state):
        with torch.no_grad():
            state = torch.Tensor(state.reshape(1, -1)).to(self.device)
            action = self.actor(state)

        return action.cpu().numpy().flatten()

    def train_offline(self, replay_buffer, iterations=1, beta=0.4):

        log_dict = {}
        for it in range(iterations):
            indices = torch.randint(0, len(replay_buffer[0]), size=(self.batch_size,))
            state = torch.index_select(replay_buffer[0], 0, indices).to(self.device)
            action = torch.index_select(replay_buffer[1], 0, indices).to(self.device)
            reward = torch.index_select(replay_buffer[2], 0, indices).to(self.device)
            next_state = torch.index_select(replay_buffer[3], 0, indices).to(self.device)
            done = torch.index_select(replay_buffer[4], 0, indices).to(self.device)

            # Critic #
            self.total_it += 1

            with torch.no_grad():
                next_zs = self.fixed_encoder.zs(next_state)
            zs = self.encoder.zs(state)
            pred_zs = self.encoder.zsa(zs, action)
            next_zs = next_zs.unsqueeze(0).repeat_interleave(10, dim=0)
            # print("pred_zs",pred_zs.shape)
            # print("next_zs", next_zs.shape)

            encoder_loss = F.mse_loss(pred_zs, next_zs)
            self.encoder_optimizer.zero_grad()
            encoder_loss.backward()
            self.encoder_optimizer.step()

            with torch.no_grad():
                noise = (torch.randn_like(action) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
                next_action = (self.actor_target(next_state) + noise).clamp(-self.max_action, self.max_action)
                # q_values = self.critic_target(next_state, next_action).min(0)[0]
                q_values = self.critic_target(next_state, next_action)

                targetQ = reward + (1 - done) * self.gamma * q_values
            q_values_all = self.critic(state, action)
            std_q = torch.std(q_values_all, dim=0)
            std_zs = torch.mean(torch.std(pred_zs, dim=0), dim=1)

            zs_ = self.encoder.zs(next_state)
            pred_zs_ = self.encoder.zsa(zs_, next_action)
            std_zs_ = torch.mean(torch.std(pred_zs_, dim=0), dim=1)
            # print(std_zs.shape)
            random_act = 2 * torch.rand(action.shape, device=action.device) - 1
            pred_zs_r = self.encoder.zsa(zs, random_act)
            std_zs_r = torch.mean(torch.std(pred_zs_r, dim=0), dim=1)

            q_values_all_next = self.critic(next_state, next_action)
            std_q_next = torch.std(q_values_all_next, dim=0)
            # print(q_values_all.shape)
            # print(targetQ.shape)
            # print(std_zs.shape)
            critic_loss = F.mse_loss(q_values_all,
                                     targetQ - self.theta * std_zs.detach())  # Ignore warning if using shared targets - we want broadcasting

            log_dict["it"] = self.total_it
            log_dict["critic_loss"] = critic_loss.item()
            log_dict["std_zs_"] = std_zs_.mean().item()
            log_dict["std_zs"] = std_zs.mean().item()
            log_dict["std_zs_r"] = std_zs_r.mean().item()
            log_dict["Usa"] = std_q.mean().item()
            log_dict["Us,a,"] = std_q_next.mean().item()
            log_dict["Qs,a,"] = q_values_all_next.mean().item()
            log_dict["Qsa"] = q_values_all.mean().item()
            log_dict["targetQ"] = targetQ.mean().item()

            self.critic_loss_history.append(critic_loss.item())
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            self.critic_optimizer.step()

            if self.total_it % self.decay_freq == 0:
                self.bc_ratio = self.bc_ratio * self.decay
                print("bc_ratio", self.bc_ratio)
                print("mean", torch.mean(q_values_all, dim=0).mean())
                print("std", torch.std(q_values_all, dim=0).mean())
                print("max", q_values.max(0)[0].mean())
                print("min", q_values.min(0)[0].mean())

            # Actor #
            if self.total_it % self.policy_freq == 0:
                policy_actions = self.actor(state)
                Q = self.critic(state, policy_actions)
                std_q_pred = torch.std(Q, dim=0)
                log_dict["Usa,"] = std_q_pred.mean().item()

                Q = Q.min(0)[0]

                Q_in = self.critic(state, action).min(0)[0]
                Q_in = Q_in / Q.abs().mean().detach()

                Q /= Q.abs().mean().detach()

                bc_loss = F.mse_loss(policy_actions, action)
                q_bc_loss = F.mse_loss(Q_in, Q)

                actor_loss = -Q.mean() + beta * self.bc_ratio * bc_loss \
                             + beta * (1 - self.bc_ratio) * q_bc_loss

                self.actor_loss_history.append(actor_loss.item())
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                self.actor_optimizer.step()

                for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                    target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

                for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                    target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
                for param, target_param in zip(self.encoder.parameters(), self.fixed_encoder.parameters()):
                    target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        return log_dict

    def update_w_policy(self, replay_buffer, iterations=1, beta=0.4):

        log_dict = {}
        for it in range(iterations):
            indices = torch.randint(0, len(replay_buffer[0]), size=(self.batch_size,))
            state = torch.index_select(replay_buffer[0], 0, indices).to(self.device)
            action = torch.index_select(replay_buffer[1], 0, indices).to(self.device)
            reward = torch.index_select(replay_buffer[2], 0, indices).to(self.device)
            next_state = torch.index_select(replay_buffer[3], 0, indices).to(self.device)
            done = torch.index_select(replay_buffer[4], 0, indices).to(self.device)

            # Critic #
            self.total_it += 1

            with torch.no_grad():
                next_zs = self.fixed_encoder.zs(next_state)
            zs = self.encoder.zs(state)
            pred_zs = self.encoder.zsa(zs, action)
            next_zs = next_zs.unsqueeze(0).repeat_interleave(10, dim=0)

            encoder_loss = F.mse_loss(pred_zs, next_zs)
            self.encoder_optimizer.zero_grad()
            encoder_loss.backward()
            self.encoder_optimizer.step()

            with torch.no_grad():
                noise = (torch.randn_like(action) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
                next_action = (self.actor_target(next_state) + noise).clamp(-self.max_action, self.max_action)
                target_out = self.critic_target(next_state, next_action)
                random_idx = np.random.permutation(target_out.shape[0])
                q_values = target_out[random_idx][:2, :].min(dim=0).values

                targetQ = reward + (1 - done) * self.gamma * q_values
            q_values_all = self.critic(state, action)
            std_q = torch.std(q_values_all, dim=0)
            std_zs = torch.mean(torch.std(pred_zs, dim=0), dim=1)

            zs_ = self.encoder.zs(next_state)
            pred_zs_ = self.encoder.zsa(zs_, next_action)
            std_zs_ = torch.mean(torch.std(pred_zs_, dim=0), dim=1)
            # print(std_zs.shape)

            q_values_all_next = self.critic(next_state, next_action)
            std_q_next = torch.std(q_values_all_next, dim=0)
            # print(q_values_all.shape)
            # print(targetQ.shape)
            # print(std_zs.shape)
            critic_loss = F.mse_loss(q_values_all,
                                     targetQ - self.theta * std_zs.detach())  # Ignore warning if using shared targets - we want broadcasting

            log_dict["it"] = self.total_it
            log_dict["critic_loss"] = critic_loss.item()
            log_dict["std_zs_"] = std_zs_.mean().item()
            log_dict["std_zs"] = std_zs.mean().item()
            log_dict["Usa"] = std_q.mean().item()
            log_dict["Us,a,"] = std_q_next.mean().item()
            log_dict["Qs,a,"] = q_values_all_next.mean().item()
            log_dict["Qsa"] = q_values_all.mean().item()
            log_dict["targetQ"] = targetQ.mean().item()

            self.critic_loss_history.append(critic_loss.item())
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            self.critic_optimizer.step()

            if self.total_it % self.decay_freq == 0:
                self.bc_ratio = self.bc_ratio * self.decay
                print("bc_ratio", self.bc_ratio)
                print("mean", torch.mean(q_values_all, dim=0).mean())
                print("std", torch.std(q_values_all, dim=0).mean())
                print("max", q_values_all.max(0)[0].mean())
                print("min", q_values_all.min(0)[0].mean())

            # Actor #
            if self.total_it % self.policy_freq == 0:
                policy_actions = self.actor(state)
                Q = self.critic(state, policy_actions)
                std_q_pred = torch.std(Q, dim=0)
                log_dict["Usa,"] = std_q_pred.mean().item()

                Q = Q.min(0)[0]
                Q_in = self.critic(state, action).min(0)[0]

                # Q = Q.mean(0)
                # Q_in = self.critic(state, action).mean(0)

                Q_in = Q_in / Q.abs().mean().detach()

                Q /= Q.abs().mean().detach()

                bc_loss = F.mse_loss(policy_actions, action)
                q_bc_loss = F.mse_loss(Q_in, Q)

                actor_loss = -Q.mean() + beta * self.bc_ratio * bc_loss \
                             + beta * (1 - self.bc_ratio) * q_bc_loss

                self.actor_loss_history.append(actor_loss.item())
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                self.actor_optimizer.step()

                for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                    target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

                for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                    target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
                for param, target_param in zip(self.encoder.parameters(), self.fixed_encoder.parameters()):
                    target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        return log_dict

    def update_wo_policy(self, replay_buffer, iterations=1):

        for it in range(iterations):
            indices = torch.randint(0, len(replay_buffer[0]), size=(self.batch_size,))
            state = torch.index_select(replay_buffer[0], 0, indices).to(self.device)
            action = torch.index_select(replay_buffer[1], 0, indices).to(self.device)
            reward = torch.index_select(replay_buffer[2], 0, indices).to(self.device)
            next_state = torch.index_select(replay_buffer[3], 0, indices).to(self.device)
            done = torch.index_select(replay_buffer[4], 0, indices).to(self.device)

            with torch.no_grad():
                next_zs = self.fixed_encoder.zs(next_state)
            zs = self.encoder.zs(state)
            pred_zs = self.encoder.zsa(zs, action)
            next_zs = next_zs.unsqueeze(0).repeat_interleave(10, dim=0)
            # print("pred_zs",pred_zs.shape)
            # print("next_zs", next_zs.shape)

            encoder_loss = F.mse_loss(pred_zs, next_zs)
            self.encoder_optimizer.zero_grad()
            encoder_loss.backward()
            self.encoder_optimizer.step()

            with torch.no_grad():
                noise = (torch.randn_like(action) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
                next_action = (self.actor_target(next_state) + noise).clamp(-self.max_action, self.max_action)
                # q_values = self.critic_target(next_state, next_action).min(0)[0]
                target_out = self.critic_target(next_state, next_action)
                random_idx = np.random.permutation(target_out.shape[0])
                q_values = target_out[random_idx][:2, :].min(dim=0).values

                targetQ = reward + (1 - done) * self.gamma * q_values
            q_values_all = self.critic(state, action)
            std_zs = torch.mean(torch.std(pred_zs, dim=0), dim=1)
            critic_loss = F.mse_loss(q_values_all,
                                     targetQ - self.theta * std_zs.detach())  # Ignore warning if using shared targets - we want broadcasting

            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            self.critic_optimizer.step()

            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
            for param, target_param in zip(self.encoder.parameters(), self.fixed_encoder.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

    def save(self, path):
        """保存完整的Agent状态，包括模型参数、优化器状态和训练进度"""
        state = {
            'encoder_state_dict': self.encoder.state_dict(),
            'actor_state_dict': self.actor.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
            'encoder_optimizer_state_dict': self.encoder_optimizer.state_dict(),
            'actor_optimizer_state_dict': self.actor_optimizer.state_dict(),
            'critic_optimizer_state_dict': self.critic_optimizer.state_dict(),
            'total_it': self.total_it,
            # 可添加更多需要保存的参数
        }
        torch.save(state, path)
        print(f"Agent状态已保存至: {path}")

    def load(self, path):
        """从路径加载完整的Agent状态"""
        state = torch.load(path, map_location=self.device)
        self.encoder.load_state_dict(state['encoder_state_dict'])
        self.actor.load_state_dict(state['actor_state_dict'])
        self.critic.load_state_dict(state['critic_state_dict'])
        self.encoder_optimizer.load_state_dict(state['encoder_optimizer_state_dict'])
        self.actor_optimizer.load_state_dict(state['actor_optimizer_state_dict'])
        self.critic_optimizer.load_state_dict(state['critic_optimizer_state_dict'])
        # self.total_it = state['total_it']
        # 同步更新target网络
        self.fixed_encoder = copy.deepcopy(self.encoder)
        self.actor_target = copy.deepcopy(self.actor)
        self.critic_target = copy.deepcopy(self.critic)
        # print(f"Agent状态已从{path}加载，当前迭代次数: {self.total_it}")