"""P-PC 的固定控制探针、策略条件投影和发布折叠。"""

import hashlib
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from Decision.coevo.models import OnlineResidualCapabilityHead


PROBE_SEED = 20261227
PROTOCOL = {
    "name": "fixed_actor_response_v1",
    "probe_seed_base": PROBE_SEED,
    "strata": "nearest_surface_rank_4_then_speed_rank_2",
    "per_stratum": 32,
    "features": ["mean_thrust", "mean_absolute_differential"],
    "reference": "shared_500k",
    "dimension": 16,
}


def _response(agent, states):
    # 确定性前向不消耗探索噪声，也不触碰回放采样器。
    actions = np.asarray(agent.act_batch(states, deterministic=True), dtype=np.float32)
    if actions.shape != (256, 2) or not np.isfinite(actions).all():
        raise ValueError("策略探针动作无效")
    left, right = actions.T
    pairs = np.stack(((left + right) / 2, np.abs(left - right) / 2), axis=1)
    return pairs.reshape(8, 32, 2).mean(axis=1).reshape(-1)


@dataclass(frozen=True)
class PolicyProbes:
    indices: np.ndarray
    states: np.ndarray
    reference: np.ndarray
    digest: str
    reference_step: int

    @classmethod
    def from_agent(cls, agent, seed, step):
        states = agent.buffer.data["state"][:len(agent.buffer)]
        if states.shape != (int(step), 45) or step not in (32, 500_000):
            raise ValueError("必须在共享分叉点读取有效的 45 维回放状态")
        # local_goal 布局：9 维艇态、目标与终点各 2 维、2 维流速、5×5 障碍、5 维掩码。
        obj = states[:, 15:40].reshape(-1, 5, 5)
        clearance = np.hypot(obj[:, :, 0], obj[:, :, 1]) - obj[:, :, 4]
        clearance[states[:, 40:] == 0] = np.inf
        nearest = clearance.min(axis=1)
        speed = np.hypot(states[:, 4], states[:, 5])
        rng = np.random.default_rng(PROBE_SEED + seed)
        # 无可见障碍时距离并列，先随机置换，防止按回放写入时间分层。
        perm = rng.permutation(len(states))
        order = perm[np.argsort(nearest[perm], kind="stable")]
        groups = []
        for quartile in np.array_split(order, 4):
            ranked = quartile[np.argsort(speed[quartile], kind="stable")]
            for group in np.array_split(ranked, 2):
                # 仅 32 步的合成冒烟样本允许有放回。
                groups.append(rng.choice(group, 32, replace=step == 32))
        indices = np.concatenate(groups).astype(np.int64)
        probes = states[indices].copy()
        if not np.isfinite(probes).all():
            raise ValueError("探针状态非有限")
        digest = hashlib.sha256(indices.tobytes() + probes.tobytes()).hexdigest()
        return cls(indices, probes, _response(agent, probes), digest, int(step))

    def delta(self, agent):
        return _response(agent, self.states) - self.reference

    def payload(self):
        return {"indices": torch.from_numpy(self.indices.copy()), "states": torch.from_numpy(self.states.copy()),
                "reference": torch.from_numpy(self.reference.copy()), "probe_sha256": self.digest,
                "reference_step": self.reference_step}


class ConditionedResidualHead(OnlineResidualCapabilityHead):
    """训练时分样本加 Wz，发布时把同一窗口的 Wz 并入首层偏置。"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.projection = nn.Parameter(torch.zeros(self.bottleneck_dim, 16))
        # 版本指纹不参与参数 EMA，候选被拒绝时保留旧指纹。
        self.register_buffer("active_z", torch.zeros(16), persistent=False)

    def folded_bias(self):
        return self.trunk[0].bias + self.projection @ self.active_z

    def forward(self, h_leg, z=None):
        if z is None:
            if self.training:
                raise ValueError("条件训练缺少样本指纹")
            feat = F.linear(h_leg, self.trunk[0].weight, self.folded_bias())
        else:
            if z.shape != (len(h_leg), 16):
                raise ValueError("样本指纹形状失配")
            feat = self.trunk[0](h_leg) + F.linear(z, self.projection)
        for layer in list(self.trunk)[1:]:
            feat = layer(feat)
        return (self.eff_bound * torch.tanh(self.eff_out(feat)),
                self.coll_bound * torch.tanh(self.coll_out(feat)))

    @torch.no_grad()
    def folded_state(self):
        sd = {k: v.cpu().clone() for k, v in self.state_dict().items() if k != "projection"}
        sd["trunk.0.bias"] = self.folded_bias().cpu().clone()
        return sd


@torch.no_grad()
def fingerprint_diagnostic(head, cache, z, temperature):
    """在拟合前比较本窗与上一发布策略指纹，使用同一批真实航段和同一生成样本。"""
    device = head.projection.device
    h = torch.as_tensor(cache["h_leg"], device=device)
    logits = torch.as_tensor(cache["base_coll_logit_s"], device=device)
    coll = torch.as_tensor(cache["y_coll"], device=device)
    ok = torch.as_tensor(cache["y_fail"], device=device) < 0.5
    costs = torch.as_tensor(cache["cost_norm"], device=device)
    base = torch.as_tensor(cache["base_cost_mean"], device=device)
    def score(code):
        eff, dc = head(h, code.expand(len(h), -1))
        p = torch.sigmoid((logits + dc) / max(temperature, 0.2)).mean(dim=1)
        mae = (base[ok, :4] + eff[ok] - costs[ok, :4]).abs().mean() if ok.any() else None
        return {"collision_brier": float((p - coll).square().mean()),
                "normalized_eff_mae": float(mae) if mae is not None else None}
    return {"current": score(z), "previous_published": score(head.active_z),
            "delta_l2": float((z - head.active_z).norm()), "n": len(h)}


def verify_policy_binding(probe_file, version_file, seed, midpoint, reports):
    """只读校验归档的固定探针、最后实际生效的策略条件及其折叠参数。"""
    probe = torch.load(probe_file, map_location="cpu", weights_only=True)
    version = torch.load(version_file, map_location="cpu", weights_only=True)
    policy = version["policy"]
    digest = hashlib.sha256(probe["indices"].numpy().tobytes() + probe["states"].numpy().tobytes()).hexdigest()
    if (digest != probe["probe_sha256"] or digest != policy["probe_sha256"]
            or version["seed"] != seed or probe["reference_step"] != midpoint
            or policy["reference_step"] != midpoint or probe["states"].shape != (256, 45)
            or probe["reference"].shape != (16,) or not torch.isfinite(probe["reference"]).all()):
        raise RuntimeError("策略探针来源失配")
    z = policy["fingerprint"]
    if z.shape != (16,) or not torch.isfinite(z).all():
        raise RuntimeError("策略指纹无效")
    if version["version_id"] == 0:
        if policy["controller_step"] != midpoint or z.any():
            raise RuntimeError("初始策略条件失配")
    else:
        accepted = [w for w in reports if w["accepted"] and w["published_version_id"] == version["version_id"]]
        if (len(accepted) != 1 or accepted[0]["trigger_step"] != policy["controller_step"]
                or accepted[0]["probe_sha256"] != digest or accepted[0]["policy_z"] != z.tolist()):
            raise RuntimeError("发布版本和采集指纹失配")
    raw = policy["full_state_dict"]
    folded = version["state_dict"]
    if set(raw) != set(folded) | {"projection"}:
        raise RuntimeError("折叠头键失配")
    for k, val in folded.items():
        expected = raw[k] + raw["projection"] @ z if k == "trunk.0.bias" else raw[k]
        if not torch.allclose(expected, val, atol=1e-6, rtol=1e-6):
            raise RuntimeError(f"折叠头参数不一致：{k}")
    return digest
