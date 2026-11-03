"""pi1_direct 训练入口，复用共同主循环。"""

from experiments.configuration import experiment_main

def main(argv=None):
    return experiment_main("pi1_direct", argv)

if __name__ == "__main__":
    main()
