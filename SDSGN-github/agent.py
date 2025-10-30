import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ReplayBuffer(object):
    # <<< 修正：修改__init__以正确处理整数state_dim
    def __init__(self, state_dim, action_dim, max_size=int(1e6)):
        self.max_size = max_size
        self.ptr = 0
        self.size = 0

        # 当state_dim是整数时，我们直接使用它，不再需要解包操作 *
        self.state = np.zeros((max_size, state_dim))
        self.action = np.zeros((max_size, action_dim))
        self.reward = np.zeros((max_size, 1))
        self.next_state = np.zeros((max_size, state_dim))
        self.done = np.zeros((max_size, 1))

        self.device = device

    def add(self, state, action, reward, next_state, done):
        self.state[self.ptr] = state
        self.action[self.ptr] = action
        self.reward[self.ptr] = reward
        self.next_state[self.ptr] = next_state
        self.done[self.ptr] = done
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size):
        ind = np.random.randint(0, self.size, size=batch_size)

        return (
            torch.FloatTensor(self.state[ind]).to(self.device),
            torch.FloatTensor(self.action[ind]).to(self.device),
            torch.FloatTensor(self.reward[ind]).to(self.device),
            torch.FloatTensor(self.next_state[ind]).to(self.device),
            torch.FloatTensor(self.done[ind]).to(self.device)
        )

class Enhanced_Actor(nn.Module):
    """
    增强的Actor网络，接收每个节点的特征，输出该节点的指导向量
    """

    def __init__(self, state_dim, action_dim, net_width, max_action):
        super(Enhanced_Actor, self).__init__()
        self.l1 = nn.Linear(state_dim, net_width)
        self.ln1 = nn.LayerNorm(net_width)
        self.l2 = nn.Linear(net_width, net_width)
        self.ln2 = nn.LayerNorm(net_width)
        self.l3 = nn.Linear(net_width, action_dim)
        self.max_action = max_action

    def forward(self, state):
        a = F.relu(self.ln1(self.l1(state)))
        a = F.relu(self.ln2(self.l2(a)))
        # 使用 tanh 将输出限制在 [-1, 1]，然后乘以 max_action
        return self.max_action * torch.tanh(self.l3(a))


class Enhanced_Q_Critic(nn.Module):
    """
    增强的Critic网络，评估在某个节点状态下，执行某个指导向量的好坏
    """

    def __init__(self, state_dim, action_dim, net_width):
        super(Enhanced_Q_Critic, self).__init__()
        # Q1 Network
        self.q1_l1 = nn.Linear(state_dim + action_dim, net_width)
        self.q1_ln1 = nn.LayerNorm(net_width)
        self.q1_l2 = nn.Linear(net_width, net_width)
        self.q1_ln2 = nn.LayerNorm(net_width)
        self.q1_l3 = nn.Linear(net_width, 1)

        # Q2 Network
        self.q2_l1 = nn.Linear(state_dim + action_dim, net_width)
        self.q2_ln1 = nn.LayerNorm(net_width)
        self.q2_l2 = nn.Linear(net_width, net_width)
        self.q2_ln2 = nn.LayerNorm(net_width)
        self.q2_l3 = nn.Linear(net_width, 1)

    def forward(self, state, action):
        sa = torch.cat([state, action], -1)  # 在最后一个维度上拼接

        q1 = F.relu(self.q1_ln1(self.q1_l1(sa)))
        q1 = F.relu(self.q1_ln2(self.q1_l2(q1)))
        q1 = self.q1_l3(q1)

        q2 = F.relu(self.q2_ln1(self.q2_l1(sa)))
        q2 = F.relu(self.q2_ln2(self.q2_l2(q2)))
        q2 = self.q2_l3(q2)
        return q1, q2

    def Q1(self, state, action):
        sa = torch.cat([state, action], -1)
        q1 = F.relu(self.q1_ln1(self.q1_l1(sa)))
        q1 = F.relu(self.q1_ln2(self.q1_l2(q1)))
        q1 = self.q1_l3(q1)
        return q1


class TD3_Agent(object):
    def __init__(self, state_dim, action_dim, max_action, batch_size=256,
                 gamma=0.99, net_width=128, a_lr=1e-4, c_lr=1e-4, policy_delay_freq=2):

        self.actor = Enhanced_Actor(state_dim, action_dim, net_width, max_action).to(device)
        self.actor_target = copy.deepcopy(self.actor)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=a_lr)

        self.q_critic = Enhanced_Q_Critic(state_dim, action_dim, net_width).to(device)
        self.q_critic_target = copy.deepcopy(self.q_critic)
        self.q_critic_optimizer = torch.optim.Adam(self.q_critic.parameters(), lr=c_lr)

        self.max_action = max_action
        self.gamma = gamma
        self.policy_noise = 0.2
        self.noise_clip = 0.5
        self.tau = 0.005
        self.batch_size = batch_size
        self.delay_counter = -1
        self.delay_freq = policy_delay_freq

    def select_action(self, state):
        # state.shape: (K, state_dim)
        with torch.no_grad():
            state = torch.FloatTensor(state).to(device)
            action = self.actor(state)
        return action.cpu().numpy()

    def train(self, replay_buffer):
        self.delay_counter += 1

        state, action, reward, next_state, done = replay_buffer.sample(self.batch_size)

        with torch.no_grad():
            noise = (torch.randn_like(action) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
            next_action = (self.actor_target(next_state) + noise).clamp(-self.max_action, self.max_action)

            target_q1, target_q2 = self.q_critic_target(next_state, next_action)
            target_q = torch.min(target_q1, target_q2)
            target_q = reward + (1 - done) * self.gamma * target_q

        current_q1, current_q2 = self.q_critic(state, action)
        q_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)

        self.q_critic_optimizer.zero_grad()
        q_loss.backward()
        self.q_critic_optimizer.step()

        if self.delay_counter % self.delay_freq == 0:
            actor_loss = -self.q_critic.Q1(state, self.actor(state)).mean()
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()

            for param, target_param in zip(self.q_critic.parameters(), self.q_critic_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
            for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

    def save(self, filename):
        torch.save(self.q_critic.state_dict(), filename + "_critic")
        torch.save(self.actor.state_dict(), filename + "_actor")

    def load(self, filename):
        self.q_critic.load_state_dict(torch.load(filename + "_critic"))
        self.q_critic_target = copy.deepcopy(self.q_critic)
        self.actor.load_state_dict(torch.load(filename + "_actor"))
        self.actor_target = copy.deepcopy(self.actor)