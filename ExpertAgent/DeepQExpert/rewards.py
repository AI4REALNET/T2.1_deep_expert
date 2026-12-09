"""Rewards to train DeepQExpert, besides grid2op's L2RPNReward.

``L2RPNReward`` gives at each step the sum over the lines of ``1 - min(rho, 1) ** 2``, and 0 at game over:

- its scale (up to ``n_line`` per step, Q-values in the thousands with a discount of 0.99) makes the regression of
  the Q-values harder;
- the differences between actions are small compared with this scale, as most lines are not affected by an action;
- an overloaded line counts as 0 whatever its overload, so it gives no signal on how dangerous an overload is;
- a disconnected line counts as a line without flow, so as fully satisfactory.
"""
import numpy as np
from grid2op.Reward import BaseReward, L2RPNReward
from grid2op.dtypes import dt_float


class ScaledL2RPNReward(L2RPNReward):
    """L2RPNReward divided by the number of lines: same optimum, rewards in [0, 1] instead of [0, n_line]."""

    def initialize(self, env):
        super().initialize(env)
        self._n_line = dt_float(env.n_line)
        self.reward_min = dt_float(0.0)
        self.reward_max = dt_float(1.0)

    def __call__(self, action, env, has_error, is_done, is_illegal, is_ambiguous):
        return dt_float(super().__call__(action, env, has_error, is_done, is_illegal, is_ambiguous) / self._n_line)


class MarginReward(BaseReward):
    """Rewards the survival of the grid and the margin of its most loaded line.

    - game over: -1;
    - else ``1 - clip((max_rho - rho_safe) / (rho_limit - rho_safe), 0, 1)``: 1 while every connected line is loaded
      at ``rho_safe`` (80%) or less, decreasing to 0 when the most loaded one reaches ``rho_limit`` (120%).

    The rewards stay in [-1, 1]. The most loaded line is the one that endangers the grid, so the reward depends on what
    a topological action changes; disconnected lines are not counted as satisfactory.
    """

    def __init__(self, logger=None, rho_safe=0.8, rho_limit=1.2):
        BaseReward.__init__(self, logger=logger)
        self.rho_safe = float(rho_safe)
        self.rho_limit = float(rho_limit)
        self.reward_min = dt_float(-1.0)
        self.reward_max = dt_float(1.0)

    def __call__(self, action, env, has_error, is_done, is_illegal, is_ambiguous):
        if has_error:
            return self.reward_min
        obs = env.get_obs(_do_copy=False)
        rho = np.asarray(obs.rho, dtype=float)[np.asarray(obs.line_status, dtype=bool)]
        worst = float(rho.max()) if rho.size else 0.
        penalty = np.clip((worst - self.rho_safe) / (self.rho_limit - self.rho_safe), 0., 1.)
        return dt_float(1.0 - penalty)


REWARDS = {"l2rpn": L2RPNReward, "l2rpn_scaled": ScaledL2RPNReward, "margin": MarginReward}
