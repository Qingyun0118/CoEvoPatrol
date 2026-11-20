"""阶段 D 第 2 轮协同演化训练入口（Actor+Critic 从第 1 轮续训 50 万步，累计新增 100 万步）。"""

from __future__ import annotations

import sys

from experiments.configuration import experiment_main


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if "-C" not in args and "--config" not in args:
        args = ["-C", "experiments/capability_stage_d/config_round2.json", *args]
    return experiment_main("pi1_capability_tour_coevo", args)


if __name__ == "__main__":
    main()
