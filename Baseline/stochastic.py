"""固定温度原生 SAC（Soft Actor-Critic），实现与统一训练/评估/协同回放接口的精确衔接。

从暂存提交 43aa86e596b08ee6d07daf62c3712c3d94daf5c3 仅移植原生 SAC 算法，补齐：
  1. observe() 返回 (slot, generation)，支持有界漏报优先回放索引；
  2. update_from_batch(raw_batch) 复用于优先回放混合批次，空池时与原生 update() 逐位等价；
  3. save_training_state() / load_training_state() 完整持久化与恢复回放池（含槽代际与总写入数）、
     策略独立随机流 self.rng 与更新计数（CUDA RNG 恢复失败立即报错，禁止静默重置）；
  4. uses_stochastic_exploration 标记，确保训练期随机探索动作与确定性验证/采集严格隔离。
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from Baseline.common import ReplayBuffer
from Baseline.TD3.networks import Actor, TwinCritic


DEFAULT_CONFIG = {
    "name": "SAC",
    "hidden_sizes": [256, 256],
    "gamma": 0.99,
    "actor_lr": 3e-4,
    "critic_lr": 3e-4,
    "batch_size": 256,
    "log_std_init": -1.6,
    "alpha": 0.2,
    "tau": 0.005,
    "buffer_size": 1_000_000,
}


class Agent:
    """固定温度 SAC 统一算法接口；回放池延迟到首次 observe 创建。"""

    uses_stochastic_exploration = True

    def __init__(self, state_dim, action_dim, config, device, seed):
        self.config = copy.deepcopy(DEFAULT_CONFIG)
        self.config.update(copy.deepcopy(config))
        c = self.config
        if str(c.get("name", "")) != "SAC":
            raise ValueError(f"SAC Agent 的 algorithm.name 必须为 SAC，收到：{c.get('name')!r}")

        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        if min(self.state_dim, self.action_dim) <= 0:
            raise ValueError("状态和动作维度必须为正数")
        h = c["hidden_sizes"]
        if not h or any(isinstance(n, bool) or not isinstance(n, int) or n <= 0 for n in h):
            raise ValueError("hidden_sizes 必须包含正整数")
        for key in ("batch_size", "buffer_size"):
            val = c[key]
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(f"{key} 必须为正整数")
        if c["buffer_size"] < c["batch_size"]:
            raise ValueError("buffer_size 不能小于 batch_size，否则永远无法更新")
        if float(c["alpha"]) < 0.0:
            raise ValueError("SAC alpha 不得为负")
        if not (0.0 < float(c["tau"]) <= 1.0):
            raise ValueError("SAC tau 必须位于 (0, 1]")

        self.device = torch.device(device)
        self.seed = int(seed)
        self.rng = torch.Generator(device=self.device).manual_seed(self.seed + 1)
        self._buffer_seed = self.seed + 2

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed)
            self.actor = Actor(self.state_dim, self.action_dim, h).to(self.device)
            self.std_head = nn.Linear(h[-1], self.action_dim).to(self.device)
            nn.init.zeros_(self.std_head.weight)
            nn.init.constant_(self.std_head.bias, float(c["log_std_init"]))
            self.critic = TwinCritic(self.state_dim, self.action_dim, h).to(self.device)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
        self._critic_params = list(self.critic.parameters())
        self._critic_target_params = list(self.critic_target.parameters())

        self.params = list(self.actor.parameters()) + list(self.std_head.parameters())
        self.actor_optimizer = torch.optim.Adam(self.params, lr=float(c["actor_lr"]))
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=float(c["critic_lr"]))
        self.update_count = 0
        self.critic_update_count = 0
        self.actor_update_count = 0
        self.buffer = None

    def tensor(self, x):
        return torch.as_tensor(x, device=self.device, dtype=torch.float32)

    def _sample_with_stats(self, states, raw=None):
        """保留压缩前动作，避免饱和时反算 atanh；SAC 的熵含变换雅可比。"""
        features = self.actor.model[:-1](states)
        mean = self.actor.model[-1](features)
        log_std = self.std_head(features).clamp(-5, 2)
        if raw is None:
            raw = mean + log_std.exp() * torch.randn(mean.shape, generator=self.rng, device=self.device)
        logp = torch.distributions.Normal(mean, log_std.exp()).log_prob(raw)
        logp -= 2 * (math.log(2) - raw - F.softplus(-2 * raw))
        return raw, logp.sum(-1, keepdim=True), mean, log_std

    def sample(self, states, raw=None):
        """保留压缩前动作，避免饱和时反算 atanh；SAC 的熵含变换雅可比。"""
        raw, logp, _, _ = self._sample_with_stats(states, raw=raw)
        return raw, logp

    @torch.no_grad()
    def act_batch(self, states, deterministic=False):
        """批量前向推理；确定性模式仅走均值网络，严禁消耗探索随机数 self.rng。"""
        states = np.asarray(states, dtype=np.float32)
        if states.ndim != 2 or states.shape[1] != self.state_dim:
            raise ValueError(f"states 的形状必须为 (B, {self.state_dim})")
        tensor = self.tensor(states)
        if deterministic:
            return self.actor(tensor).cpu().numpy().astype(np.float32)
        raw, _ = self.sample(tensor)
        return raw.tanh().cpu().numpy().astype(np.float32)

    def act(self, state, deterministic=False):
        state = np.asarray(state, dtype=np.float32)
        if state.shape != (self.state_dim,):
            raise ValueError(f"state 的形状必须为 ({self.state_dim},)")
        return self.act_batch(state[None], deterministic=deterministic)[0]

    def observe(self, transition):
        """写入回放池并返回 (slot, generation)，与 TD3 / ErrorReplayHook 契约严格一致。"""
        if self.buffer is None:
            self.buffer = ReplayBuffer(
                self.state_dim,
                self.action_dim,
                self.config["buffer_size"],
                seed=self._buffer_seed,
            )
        return self.buffer.add(transition)

    def update(self):
        batch_size = int(self.config["batch_size"])
        if self.buffer is None or len(self.buffer) < batch_size:
            return {}
        return self.update_from_batch(self.buffer.sample(batch_size))

    def update_from_batch(self, raw_batch):
        """使用给定经验批次执行完全相同的原生固定温度 SAC 更新（不改变奖励、终止掩码或损失公式）。"""
        c = self.config
        b = {k: self.tensor(x) for k, x in raw_batch.items()}
        with torch.no_grad():
            raw, lp = self.sample(b["next_state"])
            q = torch.minimum(*self.critic_target(b["next_state"], raw.tanh()))
            y = b["reward"] + c["gamma"] * (1.0 - b["terminated"]) * (q - c["alpha"] * lp)
        critic_loss = sum(F.mse_loss(q_val, y) for q_val in self.critic(b["state"], b["action"]))
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        self.critic.requires_grad_(False)
        try:
            raw, lp, mean, log_std = self._sample_with_stats(b["state"])
            action = raw.tanh()
            q = torch.minimum(*self.critic(b["state"], action))
            entropy_term = c["alpha"] * lp
            loss = (entropy_term - q).mean()
            self.actor_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.actor_optimizer.step()
        finally:
            self.critic.requires_grad_(True)

        with torch.no_grad():
            torch._foreach_lerp_(self._critic_target_params, self._critic_params, float(c["tau"]))
        self.update_count += 1
        self.critic_update_count += 1
        self.actor_update_count += 1
        return dict(
            actor_loss=loss.detach(),
            critic_loss=critic_loss.detach(),
            q_mean=q.detach().mean(),
            entropy_term=entropy_term.detach().mean(),
            log_std_mean=log_std.detach().mean(),
            action_sat_frac=(action.detach().abs() > 0.95).float().mean(),
            mean_abs=mean.detach().abs().mean(),
        )

    def update_sac(self):
        return self.update()

    def components(self):
        return ["actor", "critic", "std_head", "actor_optimizer", "critic_optimizer", "critic_target"]

    def save(self, path, metadata=None):
        """保存网络、标准差头与优化器状态；元数据仅允许 JSON 原生值，不保存回放池。"""
        metadata = json.loads(json.dumps({} if metadata is None else metadata, allow_nan=False))
        path = Path(path)
        path.parent.mkdir(exist_ok=True, parents=True)
        checkpoint = {
            "config": copy.deepcopy(self.config),
            "metadata": metadata,
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "update_count": int(self.update_count),
            "critic_update_count": int(self.critic_update_count),
            "actor_update_count": int(self.actor_update_count),
            **{k: getattr(self, k).state_dict() for k in self.components()},
        }
        torch.save(checkpoint, path)

    def load(self, path):
        data = torch.load(path, map_location=self.device, weights_only=True)
        if data["config"]["name"] != self.config["name"]:
            raise ValueError(
                f"算法与检查点不一致：checkpoint={data['config']['name']!r} != agent={self.config['name']!r}"
            )
        if (int(data["state_dim"]), int(data["action_dim"])) != (self.state_dim, self.action_dim):
            raise ValueError("检查点的状态/动作维度与 Agent 不一致")
        if list(data["config"]["hidden_sizes"]) != list(self.config["hidden_sizes"]):
            raise ValueError("检查点网络尺寸与 Agent 不一致")
        for k in self.components():
            getattr(self, k).load_state_dict(data[k])
        self.config = copy.deepcopy(data["config"])
        self.update_count = int(data["update_count"])
        self.critic_update_count = int(data.get("critic_update_count", self.update_count))
        self.actor_update_count = int(data.get("actor_update_count", self.update_count))
        self.buffer = None
        return copy.deepcopy(data["metadata"])

    def save_training_state(self, state_dir):
        """保存 500k 分叉与精确续训所需的完整回放池（含槽代际与总写入数）及独立策略 RNG 状态。"""
        out_dir = Path(state_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        has_buffer = self.buffer is not None
        buffer_meta = None
        buffer_file = None
        if has_buffer:
            buffer_path = out_dir / "replay_buffer.npz"
            buffer_meta = self.buffer.save_arrays(buffer_path, save_slot_generation=True)
            buffer_file = buffer_path.name
        return {
            "algorithm": str(self.config["name"]),
            "has_buffer": bool(has_buffer),
            "buffer_file": buffer_file,
            "buffer_meta": buffer_meta,
            "buffer_seed": int(self._buffer_seed),
            "rng_state": self.rng.get_state().detach().to(device="cpu", dtype=torch.uint8).clone(),
            "rng_device_type": str(self.device.type),
            "update_count": int(self.update_count),
            "critic_update_count": int(self.critic_update_count),
            "actor_update_count": int(self.actor_update_count),
        }

    def load_training_state(self, state_dir, state):
        """在 load() 恢复权重与优化器之后，精确恢复回放池（含槽代际）、独立策略 RNG 与更新计数。"""
        if state.get("algorithm") not in (None, self.config["name"]):
            raise ValueError(
                f"训练状态算法失配：state={state.get('algorithm')!r} != agent={self.config['name']!r}"
            )
        if int(state["update_count"]) != int(self.update_count):
            raise ValueError(
                f"训练状态 update_count 失配：state={state['update_count']} != agent={self.update_count}"
            )
        if "critic_update_count" in state and int(state["critic_update_count"]) != int(self.critic_update_count):
            raise ValueError(
                f"训练状态 critic_update_count 失配：{state['critic_update_count']} != {self.critic_update_count}"
            )
        if "actor_update_count" in state and int(state["actor_update_count"]) != int(self.actor_update_count):
            raise ValueError(
                f"训练状态 actor_update_count 失配：{state['actor_update_count']} != {self.actor_update_count}"
            )
        self._buffer_seed = int(state["buffer_seed"])
        rng_state = state.get("rng_state")
        if rng_state is None:
            raise RuntimeError("SAC 续训缺少策略独立 rng_state，禁止静默重置 RNG")
        if not isinstance(rng_state, torch.Tensor):
            rng_state = torch.as_tensor(rng_state, dtype=torch.uint8, device="cpu")
        else:
            rng_state = rng_state.detach().to(device="cpu", dtype=torch.uint8).clone()
        try:
            self.rng.set_state(rng_state)
        except Exception as exc:
            raise RuntimeError(
                f"SAC 策略独立 RNG 状态恢复失败（禁止静默重置，device={self.device}）：{exc}"
            ) from exc

        if bool(state.get("has_buffer", False)):
            buf_path = Path(state_dir) / str(state["buffer_file"])
            self.buffer = ReplayBuffer(
                self.state_dim,
                self.action_dim,
                self.config["buffer_size"],
                seed=self._buffer_seed,
            )
            self.buffer.load_arrays(buf_path, state["buffer_meta"], require_slot_generation=True)
        else:
            self.buffer = None
