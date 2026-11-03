"""pi2_curriculum 训练入口，复用共同主循环。"""

from experiments.configuration import experiment_main

def main(argv=None):
    return experiment_main("pi2_curriculum", argv)

if __name__ == "__main__":
    main()
