"""离策略方法共用的轻量经验回放池。"""

import copy
from pathlib import Path

import numpy as np


class ReplayBuffer:
    """固定容量环形存储；采样使用独立随机数，不干扰环境和探索。"""

    def __init__(self, state_dim, action_dim, capacity, seed=0):
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.capacity = int(capacity)
        if min(self.state_dim, self.action_dim, self.capacity) <= 0:
            raise ValueError("state_dim、action_dim 和 capacity 必须为正整数")
        self.rng = np.random.default_rng(seed)
        self.position = 0
        self.size = 0
        self.data = {
            "state": np.empty((self.capacity, self.state_dim), dtype=np.float32),
            "action": np.empty((self.capacity, self.action_dim), dtype=np.float32),
            "reward": np.empty((self.capacity, 1), dtype=np.float32),
            "next_state": np.empty((self.capacity, self.state_dim), dtype=np.float32),
            "terminated": np.empty((self.capacity, 1), dtype=np.bool_),
            "truncated": np.empty((self.capacity, 1), dtype=np.bool_),
        }

    def __len__(self):
        return self.size

    def add(self, transition):
        """复制一条经验；两种结束标志分开保存，不能合成 done。"""
        values = {}
        for name, size in (("state", self.state_dim), ("action", self.action_dim),
                           ("next_state", self.state_dim)):
            value = np.asarray(transition[name], dtype=np.float32)
            if value.shape != (size,):
                raise ValueError(f"{name} 的形状必须为 ({size},)")
            values[name] = value
        values["reward"] = float(transition["reward"])
        values["terminated"] = bool(transition["terminated"])
        values["truncated"] = bool(transition["truncated"])
        for name, value in values.items():
            self.data[name][self.position] = value
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        """均匀有放回采样，返回 NumPy 数组字典。"""
        if self.size == 0 or int(batch_size) <= 0:
            raise ValueError("经验池非空且 batch_size 为正时才能采样")
        indices = self.rng.integers(self.size, size=int(batch_size))
        return {name: values[indices] for name, values in self.data.items()}

    def meta_state(self):
        """返回经验池标量状态与独立采样 RNG 状态（用于分支断点续训）。"""
        return {
            "state_dim": int(self.state_dim),
            "action_dim": int(self.action_dim),
            "capacity": int(self.capacity),
            "position": int(self.position),
            "size": int(self.size),
            "rng_state": copy.deepcopy(self.rng.bit_generator.state),
        }

    def save_arrays(self, npz_path):
        """仅将已写入的有效切片无压缩保存为 .npz，兼顾精确性与落盘速度。"""
        path = Path(npz_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        valid = {name: arr[:self.size] for name, arr in self.data.items()}
        np.savez(path, **valid)
        return self.meta_state()

    def load_arrays(self, npz_path, meta):
        """从 .npz 与元状态精确恢复经验池内容、写指针与独立采样 RNG。"""
        if (int(meta["state_dim"]), int(meta["action_dim"])) != (self.state_dim, self.action_dim):
            raise ValueError(
                f"回放池维度不匹配：存档 ({meta['state_dim']}, {meta['action_dim']}) != 当前 ({self.state_dim}, {self.action_dim})"
            )
        if int(meta["capacity"]) != self.capacity:
            raise ValueError(
                f"回放池容量不匹配：存档 capacity={meta['capacity']} != 当前 capacity={self.capacity}"
            )
        size = int(meta["size"])
        position = int(meta["position"])
        if not (0 <= size <= self.capacity):
            raise ValueError(f"回放池有效长度 {size} 超过当前容量 {self.capacity}")
        if not (0 <= position < self.capacity):
            raise ValueError(f"回放池写指针 {position} 越界 [0, {self.capacity})")
        if size < self.capacity and position != size:
            raise ValueError(
                f"未满回放池写指针不一致：size={size} < capacity={self.capacity}，但 position={position}"
            )
        with np.load(Path(npz_path)) as loaded:
            for name, arr in self.data.items():
                if name not in loaded:
                    raise KeyError(f"回放池存档缺少字段：{name}")
                src = loaded[name]
                if src.dtype != arr.dtype:
                    raise ValueError(f"回放池字段 {name} 类型失配：{src.dtype} != {arr.dtype}")
                if src.shape[0] != size or src.shape[1:] != arr.shape[1:]:
                    raise ValueError(f"回放池字段 {name} 形状失配：{src.shape} vs ({size}, {arr.shape[1:]})")
                if size > 0:
                    arr[:size] = src
        self.size = size
        self.position = position
        self.rng.bit_generator.state = copy.deepcopy(meta["rng_state"])
