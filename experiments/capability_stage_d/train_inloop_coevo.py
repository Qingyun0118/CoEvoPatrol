"""阶段 D 细粒度在线周期三元协同进化（10 代，每 50,000 步自动演化 C_ψ 与 π_H）启动脚本。"""

from __future__ import annotations

import sys

from experiments.capability_stage_d.inloop_coevo_trainer import main


if __name__ == "__main__":
    default_args = [
        "-C",
        "experiments/capability_stage_d/config_inloop_coevo.json",
        "--experiment",
        "pi1_capability_tour_coevo",
    ]
    main(default_args + sys.argv[1:])
    sys.exit(0)
