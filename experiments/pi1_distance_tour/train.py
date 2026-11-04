"""欧氏距离完整巡回微调入口，复用统一训练循环。"""

from experiments.configuration import experiment_main


def main(argv=None):
    return experiment_main("pi1_distance_tour", argv)


if __name__ == "__main__":
    main()
