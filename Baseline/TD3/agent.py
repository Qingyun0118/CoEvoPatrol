"""项目内 TD3：双 Critic、目标策略平滑、延迟 Actor/目标网络更新。

算法依据 Fujimoto 等人的 TD3 论文及作者实现：
https://arxiv.org/abs/1802.09477
https://github.com/sfujim/TD3
"""

import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from Baseline.common import ReplayBuffer
from .networks import Actor, TwinCritic


DEFAULT_CONFIG = {
    "name": "TD3", "hidden_sizes": [256, 256],
    "actor_lr": 3e-4, "critic_lr": 3e-4, "gamma": 0.99, "tau": 0.005,
    "batch_size": 256, "buffer_size": 1_000_000,
    "exploration_noise": 0.1, "policy_noise": 0.2,
    "noise_clip": 0.5, "policy_delay": 2,
}


class Agent:
    """统一算法接口；回放池延迟到首次 observe 创建。"""

    def __init__(self, state_dim, action_dim, config, device, seed):
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.device = torch.device(device)
        self.config = copy.deepcopy(DEFAULT_CONFIG)
        self.config.update(copy.deepcopy(config))
        if self.config["name"] != "TD3":
            raise ValueError("TD3 Agent 的 algorithm.name 必须为 TD3")
        if min(self.state_dim, self.action_dim) <= 0:
            raise ValueError("状态和动作维度必须为正数")
        for name in ("batch_size", "buffer_size", "policy_delay"):
            value = self.config[name]
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} 必须为正整数")
        if self.config["buffer_size"] < self.config["batch_size"]:
            raise ValueError("buffer_size 不能小于 batch_size，否则永远无法更新")
        hidden_sizes = self.config["hidden_sizes"]
        if not hidden_sizes or any(isinstance(n, bool) or not isinstance(n, int) or n <= 0
                                   for n in hidden_sizes):
            raise ValueError("hidden_sizes 必须包含正整数")

        # 网络先在 CPU 初始化，仅临时使用并还原 CPU 的全局随机状态。
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(seed))
            self.actor = Actor(self.state_dim, self.action_dim, hidden_sizes).to(self.device)
            self.critic = TwinCritic(self.state_dim, self.action_dim, hidden_sizes).to(self.device)
        self.actor_target = copy.deepcopy(self.actor).requires_grad_(False)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.config["actor_lr"])
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.config["critic_lr"])
        self._actor_params = list(self.actor.parameters())
        self._actor_target_params = list(self.actor_target.parameters())
        self._critic_params = list(self.critic.parameters())
        self._critic_target_params = list(self.critic_target.parameters())
        self._exploration_rng = np.random.default_rng(seed)
        self._target_noise_rng = torch.Generator(device=self.device).manual_seed(int(seed) + 1)
        self._buffer_seed = int(seed) + 2
        self.buffer = None
        self.update_count = 0

    def act(self, state, deterministic=False):
        """评估不采样噪声；训练添加高斯探索噪声后裁剪到 [-1,1]。"""
        state = np.asarray(state, dtype=np.float32)
        if state.shape != (self.state_dim,):
            raise ValueError(f"state 的形状必须为 ({self.state_dim},)")
        with torch.no_grad():
            tensor = torch.as_tensor(state, device=self.device).unsqueeze(0)
            action = self.actor(tensor)[0].cpu().numpy()
        if not deterministic and self.config["exploration_noise"] > 0:
            action = action + self._exploration_rng.normal(
                0.0, self.config["exploration_noise"], size=self.action_dim)
        return np.clip(action, -1.0, 1.0).astype(np.float32)

    def act_batch(self, states, deterministic=False):
        """批量并行前向推理（用于多进程向量化环境），单次 GPU 核函数完成全部动作计算。"""
        states = np.asarray(states, dtype=np.float32)
        if states.ndim != 2 or states.shape[1] != self.state_dim:
            raise ValueError(f"states 的形状必须为 (B, {self.state_dim})")
        with torch.no_grad():
            tensor = torch.as_tensor(states, device=self.device)
            actions = self.actor(tensor).cpu().numpy()
        if not deterministic and self.config["exploration_noise"] > 0:
            actions = actions + self._exploration_rng.normal(
                0.0, self.config["exploration_noise"], size=actions.shape)
        return np.clip(actions, -1.0, 1.0).astype(np.float32)

    def observe(self, transition):
        """接收 trainer 已编码的经验，包括 warmup 随机动作；返回写入的 (slot, generation)。"""
        if self.buffer is None:
            self.buffer = ReplayBuffer(self.state_dim, self.action_dim,
                                       self.config["buffer_size"], seed=self._buffer_seed)
        return self.buffer.add(transition)

    def update(self):
        """执行一次 Critic 更新；只有真实更新才推进延迟计数。"""
        batch_size = self.config["batch_size"]
        if self.buffer is None or len(self.buffer) < batch_size:
            return {}
        return self.update_from_batch(self.buffer.sample(batch_size))

    def update_from_batch(self, raw_batch):
        """使用给定经验批次执行完全相同的 TD3 Critic/Actor 更新（供有限混合采样复用，不改损失公式）。"""
        batch = {name: torch.as_tensor(value, dtype=torch.float32, device=self.device)
                 for name, value in raw_batch.items()}
        self.update_count += 1
        state, action = batch["state"], batch["action"]
        with torch.no_grad():
            noise = torch.randn(action.shape, generator=self._target_noise_rng,
                                device=self.device, dtype=action.dtype)
            noise = (noise * self.config["policy_noise"]).clamp(
                -self.config["noise_clip"], self.config["noise_clip"])
            next_action = (self.actor_target(batch["next_state"]) + noise).clamp(-1.0, 1.0)
            next_q1, next_q2 = self.critic_target(batch["next_state"], next_action)
            # 时间上限仍保留 bootstrap；只有真实终止状态屏蔽后续价值。
            target = batch["reward"] + self.config["gamma"] * (
                1.0 - batch["terminated"]) * torch.minimum(next_q1, next_q2)

        q1, q2 = self.critic(state, action)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()
        losses = {"critic_loss": critic_loss.detach()}

        if self.update_count % self.config["policy_delay"] == 0:
            # Actor 仍需通过 Q1 对动作求导，但无需再次累计 Critic 参数梯度。
            self.critic.requires_grad_(False)
            try:
                actor_loss = -self.critic.q1_value(state, self.actor(state)).mean()
                self.actor_optimizer.zero_grad(set_to_none=True)
                actor_loss.backward()
                self.actor_optimizer.step()
            finally:
                self.critic.requires_grad_(True)
            losses["actor_loss"] = actor_loss.detach()
            with torch.no_grad():
                tau = self.config["tau"]
                torch._foreach_lerp_(self._actor_target_params, self._actor_params, tau)
                torch._foreach_lerp_(self._critic_target_params, self._critic_params, tau)
        return losses

    def save(self, path, metadata=None):
        """保存网络和优化状态；元数据仅允许 JSON 值，不保存大型回放池。"""
        metadata = json.loads(json.dumps({} if metadata is None else metadata, allow_nan=False))
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "state_dim": self.state_dim, "action_dim": self.action_dim,
            "config": copy.deepcopy(self.config), "metadata": metadata,
            "actor": self.actor.state_dict(), "actor_target": self.actor_target.state_dict(),
            "critic": self.critic.state_dict(), "critic_target": self.critic_target.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "update_count": self.update_count,
        }
        torch.save(checkpoint, path)

    def load(self, path):
        """按当前设备加载并返回元数据；不声称恢复 replay 的精确训练时序。"""
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        if (checkpoint["state_dim"], checkpoint["action_dim"]) != (self.state_dim, self.action_dim):
            raise ValueError("检查点的状态/动作维度与 Agent 不一致")
        if checkpoint["config"]["hidden_sizes"] != self.config["hidden_sizes"]:
            raise ValueError("检查点网络尺寸与 Agent 不一致")
        self.actor.load_state_dict(checkpoint["actor"])
        self.actor_target.load_state_dict(checkpoint["actor_target"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.critic_target.load_state_dict(checkpoint["critic_target"])
        self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
        self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
        self.config = copy.deepcopy(checkpoint["config"])
        self.update_count = int(checkpoint["update_count"])
        self.buffer = None
        return copy.deepcopy(checkpoint["metadata"])

    def save_training_state(self, state_dir):
        """保存分支续训所需的回放池与独立探索/目标噪声 RNG 状态，不改变普通 save() 语义。"""
        out_dir = Path(state_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        has_buffer = self.buffer is not None
        buffer_meta = None
        buffer_file = None
        if has_buffer:
            buffer_path = out_dir / "replay_buffer.npz"
            buffer_meta = self.buffer.save_arrays(buffer_path)
            buffer_file = buffer_path.name
        return {
            "has_buffer": bool(has_buffer),
            "buffer_file": buffer_file,
            "buffer_meta": buffer_meta,
            "buffer_seed": int(self._buffer_seed),
            "exploration_rng_state": copy.deepcopy(self._exploration_rng.bit_generator.state),
            "target_noise_rng_state": self._target_noise_rng.get_state().detach().to(device="cpu", dtype=torch.uint8).clone(),
            "update_count": int(self.update_count),
        }

    def load_training_state(self, state_dir, state):
        """在 load() 恢复权重与优化器之后，精确恢复回放池与三套独立 RNG 状态。"""
        if int(state["update_count"]) != int(self.update_count):
            raise ValueError(
                f"训练状态 update_count 失配：state={state['update_count']} != agent={self.update_count}"
            )
        self._buffer_seed = int(state["buffer_seed"])
        self._exploration_rng.bit_generator.state = copy.deepcopy(state["exploration_rng_state"])
        noise_state = state["target_noise_rng_state"]
        if not isinstance(noise_state, torch.Tensor):
            noise_state = torch.as_tensor(noise_state, dtype=torch.uint8, device="cpu")
        else:
            noise_state = noise_state.detach().to(device="cpu", dtype=torch.uint8).clone()
        self._target_noise_rng.set_state(noise_state)
        if bool(state.get("has_buffer", False)):
            buf_path = Path(state_dir) / str(state["buffer_file"])
            self.buffer = ReplayBuffer(
                self.state_dim, self.action_dim, self.config["buffer_size"], seed=self._buffer_seed
            )
            self.buffer.load_arrays(buf_path, state["buffer_meta"])
        else:
            self.buffer = None
