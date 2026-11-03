"""Actor 与双 Critic 迁移微调，复用共同训练循环。"""

from experiments.configuration import experiment_main


def main(argv=None):
    return experiment_main("pi1_finetune_actor_critic", argv)


if __name__ == "__main__":
    main()
