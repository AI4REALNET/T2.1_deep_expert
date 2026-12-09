"""PPO agent trained in the loop of its heuristics, with the expert knowledge given in training (see
``scripts/ppo_expert/README.md``)"""
from ExpertAgent.PPOExpert.actions import build_action_list, load_actions
from ExpertAgent.PPOExpert.danger_env import DangerEnv, HEURISTICS
from ExpertAgent.PPOExpert.imitation import Teacher, LabelBuffer, ImitationCallback, pretrain

__all__ = ["build_action_list", "load_actions", "DangerEnv", "HEURISTICS", "Teacher", "LabelBuffer",
           "ImitationCallback", "pretrain", "ExpertProposer"]


def __getattr__(name):
    # ExpertOp4Grid is imported only when the expert is used
    if name == "ExpertProposer":
        from ExpertAgent.PPOExpert.expert import ExpertProposer
        return ExpertProposer
    raise AttributeError(name)
