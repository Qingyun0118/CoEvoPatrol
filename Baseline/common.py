"""离策略方法共用的轻量经验回放池。"""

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
