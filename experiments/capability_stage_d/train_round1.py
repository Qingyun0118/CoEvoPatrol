"""阶段 D 第 1 轮训练入口（Actor-only 从单航段 π_a^0 微调 50 万步，使用能力模型 C^(0)）。"""

from __future__ import annotations

import sys

from experiments.configuration import experiment_main


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if "-C" not in args and "--config" not in args:
        args = ["-C", "experiments/capability_stage_d/config_round1.json", *args]
    return experiment_main("pi1_capability_tour", args)


if __name__ == "__main__":
    main()
