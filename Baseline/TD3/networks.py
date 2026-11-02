"""TD3 使用的双隐藏层感知机与两个独立 Q 网络。"""

import torch
from torch import nn


def _mlp(input_dim, output_dim, hidden_sizes):
    layers = []
    for hidden_dim in hidden_sizes:
        layers.extend([nn.Linear(input_dim, hidden_dim), nn.ReLU()])
        input_dim = hidden_dim
    layers.append(nn.Linear(input_dim, output_dim))
    return nn.Sequential(*layers)


class Actor(nn.Module):
    """输入编码状态，输出归一化左右推进器变化率。"""

    def __init__(self, state_dim, action_dim, hidden_sizes=(256, 256)):
        super().__init__()
        self.model = _mlp(state_dim, action_dim, hidden_sizes)

    def forward(self, state):
        return torch.tanh(self.model(state))


class TwinCritic(nn.Module):
    """两个 Q 网络独立参数化，目标值取两者较小值。"""

    def __init__(self, state_dim, action_dim, hidden_sizes=(256, 256)):
        super().__init__()
        self.q1 = _mlp(state_dim + action_dim, 1, hidden_sizes)
        self.q2 = _mlp(state_dim + action_dim, 1, hidden_sizes)

    def forward(self, state, action):
        inputs = torch.cat((state, action), dim=-1)
        return self.q1(inputs), self.q2(inputs)

    def q1_value(self, state, action):
        return self.q1(torch.cat((state, action), dim=-1))
