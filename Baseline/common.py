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
        self.total_writes = 0
        self.slot_generation = np.zeros((self.capacity,), dtype=np.int64)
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
        slot = int(self.position)
        for name, value in values.items():
            self.data[name][slot] = value
        self.total_writes += 1
        gen = int(self.total_writes)
        self.slot_generation[slot] = gen
        self.position = (slot + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        return slot, gen

    def sample(self, batch_size):
        """均匀有放回采样，返回 NumPy 数组字典。"""
        if self.size == 0 or int(batch_size) <= 0:
            raise ValueError("经验池非空且 batch_size 为正时才能采样")
        indices = self.rng.integers(self.size, size=int(batch_size))
        return {name: values[indices] for name, values in self.data.items()}

    def get_by_indices(self, indices):
        """按显式槽位索引数组取出经验切片，不消耗采样随机数。"""
        idx = np.asarray(indices, dtype=np.int64)
        if idx.ndim != 1 or len(idx) == 0:
            raise ValueError("indices 必须为非空一维索引数组")
        if int(idx.min()) < 0 or int(idx.max()) >= self.size:
            raise IndexError(f"indices 越界：range=[{int(idx.min())}, {int(idx.max())}], size={self.size}")
        return {name: values[idx] for name, values in self.data.items()}

    def sample_excluding(self, count, exclude_slots):
        """使用本回放池独立 RNG 均匀采样 count 条经验，严格排除 exclude_slots 中的槽位。"""
        n_need = int(count)
        if n_need <= 0:
            return None
        if self.size == 0:
            raise ValueError("经验池为空，无法采样")
        excl = {int(s) for s in exclude_slots if 0 <= int(s) < self.size}
        if not excl:
            return self.sample(n_need)
        if len(excl) >= self.size:
            raise ValueError("exclude_slots 覆盖了整个回放池，无法补齐普通样本")
        chosen: list[int] = []
        while len(chosen) < n_need:
            rem = n_need - len(chosen)
            draw = self.rng.integers(self.size, size=max(rem * 2, 16))
            for idx in draw.tolist():
                if idx not in excl:
                    chosen.append(idx)
                    if len(chosen) == n_need:
                        break
        return self.get_by_indices(np.asarray(chosen, dtype=np.int64))

    def meta_state(self):
        """返回经验池标量状态与独立采样 RNG 状态（用于分支断点续训）。"""
        return {
            "state_dim": int(self.state_dim),
            "action_dim": int(self.action_dim),
            "capacity": int(self.capacity),
            "position": int(self.position),
            "size": int(self.size),
            "total_writes": int(self.total_writes),
            "rng_state": copy.deepcopy(self.rng.bit_generator.state),
        }

    def save_arrays(self, npz_path, *, save_slot_generation=False):
        """仅将已写入的有效切片无压缩保存为 .npz；默认保持既有 TD3 格式，SAC 续训可显式持久化槽代际。"""
        path = Path(npz_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        valid = {name: arr[:self.size] for name, arr in self.data.items()}
        if save_slot_generation:
            valid["slot_generation"] = self.slot_generation[:self.size]
        np.savez(path, **valid)
        meta = self.meta_state()
        if save_slot_generation:
            meta["has_slot_generation"] = True
        return meta

    def load_arrays(self, npz_path, meta, *, require_slot_generation=False):
        """从 .npz 与元状态精确恢复经验池内容、写指针、槽代际与独立采样 RNG。"""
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
        total_writes = int(meta.get("total_writes", 0))
        if total_writes < 0:
            raise ValueError(f"回放池 total_writes 不得为负：{total_writes}")
        must_have_gen = bool(require_slot_generation) or bool(meta.get("has_slot_generation", False))
        if must_have_gen:
            expected_size = min(total_writes, self.capacity)
            expected_pos = total_writes % self.capacity
            if size != expected_size or position != expected_pos:
                raise ValueError(
                    f"回放池写入计数与指针/长度不一致：total_writes={total_writes}, "
                    f"size={size} (expected {expected_size}), position={position} (expected {expected_pos})"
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
            self.slot_generation.fill(0)
            if "slot_generation" in loaded:
                gen_src = loaded["slot_generation"]
                if gen_src.dtype != np.int64:
                    raise ValueError(f"回放池字段 slot_generation 类型失配：{gen_src.dtype} != int64")
                if gen_src.shape != (size,):
                    raise ValueError(f"回放池字段 slot_generation 形状失配：{gen_src.shape} vs ({size},)")
                if must_have_gen and size > 0:
                    if total_writes <= self.capacity:
                        expected_gen = np.arange(1, total_writes + 1, dtype=np.int64)
                    else:
                        expected_gen = np.empty((self.capacity,), dtype=np.int64)
                        if position > 0:
                            expected_gen[:position] = np.arange(total_writes - position + 1, total_writes + 1, dtype=np.int64)
                        expected_gen[position:] = np.arange(total_writes - self.capacity + 1, total_writes - position + 1, dtype=np.int64)
                    if not np.array_equal(gen_src, expected_gen):
                        raise ValueError("回放池 slot_generation 与环形写入顺序不一致（疑似清零、颠倒或损坏）")
                elif size > 0:
                    if int(gen_src.min()) < 0 or int(gen_src.max()) > total_writes:
                        raise ValueError(
                            f"回放池 slot_generation 越界：range=[{int(gen_src.min())}, {int(gen_src.max())}], "
                            f"total_writes={total_writes}"
                        )
                if size > 0:
                    self.slot_generation[:size] = gen_src
            elif must_have_gen:
                raise KeyError("回放池存档缺少 slot_generation 字段，禁止静默清零")
        self.size = size
        self.position = position
        self.total_writes = total_writes
        self.rng.bit_generator.state = copy.deepcopy(meta["rng_state"])
