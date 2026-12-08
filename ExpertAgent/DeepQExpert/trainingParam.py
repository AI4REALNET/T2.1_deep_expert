import os
import json
import numpy as np
from l2rpn_baselines.utils.trainingParam import TrainingParam


class TrainingParamCustom(TrainingParam):
    """Training parameters of :class:`DeepQExpert`.

    On top of the ones of :class:`l2rpn_baselines.utils.TrainingParam`, they control the exploration guided by
    the expert (ExpertOp4Grid). When the agent explores (probability ``epsilon``) and the grid is stressed (a line
    is loaded at ``expert_rho_threshold`` or more), it takes one of the expert actions with probability
    ``epsilon2``, else a random action of the whole action space.

    - ``initial_epsilon2`` / ``final_epsilon2`` / ``step_for_final_epsilon2``: ``epsilon2`` decreases
      exponentially from ``initial_epsilon2`` to ``final_epsilon2`` in ``step_for_final_epsilon2`` training
      steps (``step_for_final_epsilon`` if None), and stays at ``final_epsilon2`` afterwards. A
      ``final_epsilon2`` close to ``initial_epsilon2`` gives a slow decay. ``initial_epsilon2 = 0`` never
      queries the expert: the agent then explores like a standard DQN.
    - ``expert_rho_threshold``: the expert is queried when a line is loaded at this value or more. Below 1, the
      lines between this threshold and 1 are not overloaded yet: see ``expert_min_relief``.
    - ``expert_min_relief``: when no line is overloaded (all ``rho < 1``), ExpertOp4Grid cannot score its
      candidate actions (its score needs an overload). An expert candidate is then kept if, in simulation, it
      lowers the maximum ``rho`` of the grid by at least this value, without game over nor new overload.
    - ``expert_exploration``: what the agent explores when it follows the expert. ``"actions"``: one of the actions
      proposed by the expert. ``"zone"``: a random action among all the actions of the agent that change a
      substation of the zone studied by the expert (its zone of interest).
    - ``expert_zone_size``: with ``expert_exploration = "zone"``, only the ``expert_zone_size`` substations ranked
      first by the expert are kept in the zone (all of them if 0).

    Learning (the defaults keep the training of l2rpn_baselines):

    - ``huber_delta``: if > 0, the temporal difference error is penalised with a Huber loss of this threshold instead
      of the squared error (more robust to large errors).
    - ``max_global_norm_grad``: if set, the gradients are rescaled so that their global norm is at most this value.
    - ``bootstrap_truncation``: if 1, an episode stopped by the curriculum (``max_iter``) or by the end of the
      scenario is not stored as a game over: its last transition keeps the reward of the environment and the value
      of the next state (with 0, as l2rpn_baselines, it is stored as terminal with the maximum reward).
    - ``n_step``: if > 1, n-step returns: the target of a transition is the discounted sum of the next ``n_step``
      rewards plus ``discount_factor ** n_step`` times the value of the state reached ``n_step`` steps later (less
      at the end of an episode). A game over a few steps after an action then reaches its Q-value in one update.

    Fixed rules (see :mod:`ExpertAgent.DeepQExpert.rules`):

    - ``reconnect``: if 1, a disconnected line is reconnected as soon as it can be (cooldown over, simulation
      without game over), on top of the action of the network, in training and in evaluation.
    - ``rule_weight``: if > 0, the rules act as a teacher in the loss (large margin loss of DQfD): when the grid is
      in its reference topology or can safely go back to it, and when doing so keeps the most loaded line below
      ``rule_rho_danger``, the Q-value of the rule action (do nothing, or put a substation back on bus 1 if it keeps
      the most loaded line below ``rule_rho_safe``) is pushed above the others by ``rule_margin``. This term is
      weighted by ``rule_weight``. When the rules do not solve the situation, the network learns from the reward
      only.
    - ``epsilon_unlabelled``: if >= 0, exploration that depends on the state: in the states where the rules give no
      label (they do not solve the situation), the agent explores with probability
      ``max(epsilon, epsilon_unlabelled)`` (with the expert with probability ``epsilon2``, as usual). In the other states, ``epsilon`` is used: the
      teacher already says what to do there. Disabled if < 0.
    - ``unlabelled_teacher``: who gives the label in the states where the rules give none: ``"none"`` (the network
      learns from the reward only), ``"expert"`` (the action proposed by the expert of lowest simulated maximum rho),
      ``"zone"`` (the same among the actions of the zone of the expert, see ``expert_zone_size``) or ``"oracle"``
      (the same among all the actions of the agent). The label is given only if this action does better than do
      nothing in simulation. It needs ``rule_weight`` > 0 (same loss as the labels of the rules).
    - ``teacher_horizon``: if > 0, the teacher of the states without label judges an action over this number of
      steps instead of the next one: the ``teacher_top`` candidates of lowest simulated maximum rho are played, then
      do nothing, with the real next injections of the scenario (the teacher sees the future, the network does not).
      The label is the candidate that survives the most steps, then of lowest maximum rho over them, if it does
      better than do nothing over the same steps.
    - ``rule_revert_danger``: if 1, one more label of the rules: when the grid is in danger (do nothing keeps the
      most loaded line above ``rule_rho_danger``), putting a substation back in its reference topology is the label
      if it lowers the maximum rho, even if it stays above ``rule_rho_safe``. It is a label of the loss only: the
      network learns it (or not), nothing forces it at play time.
    - ``teacher_no_radial``: if 1, the teacher of the states without label never labels an action that leaves a
      generator or a load on a bus connected to the grid by a single line (see
      :func:`ExpertAgent.DeepQExpert.rules.radial_action_ids`): such a topology can relieve the grid for a while,
      then end in a game over when this line overloads and trips. The agent can still play these actions.
    """
    _tol_float_equal = float(1e-8)
    EXPERT_EXPLORATIONS = ("actions", "zone")
    UNLABELLED_TEACHERS = ("none", "expert", "zone", "oracle")

    _int_attr = ["buffer_size", "minibatch_size", "step_for_final_epsilon",
                 "min_observation", "last_step", "num_frames", "update_freq",
                 "min_iter", "max_iter", "update_tensorboard_freq", "save_model_each", "_update_nb_iter",
                 "step_increase_nb_iter", "min_observe", "sample_one_random_action_begin",
                 "step_for_final_epsilon2", "expert_zone_size", "reconnect", "bootstrap_truncation",
                 "n_step", "teacher_horizon", "teacher_top", "rule_revert_danger", "teacher_no_radial"]

    _float_attr = ["_final_epsilon", "_initial_epsilon", "_final_epsilon2", "_initial_epsilon2",
                   "lr", "lr_decay_steps", "lr_decay_rate", "discount_factor", "tau", "oversampling_rate",
                   "max_global_norm_grad", "max_value_grad", "max_loss",
                   "expert_rho_threshold", "expert_min_relief",
                   "huber_delta", "rule_weight", "rule_margin", "rule_rho_safe", "rule_rho_danger",
                   "epsilon_unlabelled"]

    def __init__(self,
                 buffer_size=40000,
                 minibatch_size=64,
                 step_for_final_epsilon=100000,  # step at which min_espilon is obtain
                 min_observation=5000,  # 5000
                 final_epsilon=1./(7*288.),  # have on average 1 random action per week of approx 7*288 time steps
                 initial_epsilon=0.4,
                 final_epsilon2=1./(7*288.),
                 initial_epsilon2=0.6,
                 lr=1e-4,
                 lr_decay_steps=10000,
                 lr_decay_rate=0.999,
                 num_frames=1,
                 discount_factor=0.99,
                 tau=0.01,
                 update_freq=256,
                 min_iter=50,
                 max_iter=8064,  # 1 month
                 update_nb_iter=10,
                 step_increase_nb_iter=0,  # by default no oversampling / under sampling based on difficulty
                 update_tensorboard_freq=1000,  # update tensorboard every "update_tensorboard_freq" steps
                 save_model_each=10000,  # save the model every "update_tensorboard_freq" steps
                 random_sample_datetime_start=None,
                 oversampling_rate=None,
                 max_global_norm_grad=None,
                 max_value_grad=None,
                 max_loss=None,

                 # observer: let the neural network "observe" for a given amount of time
                 # all actions are replaced by a do nothing
                 min_observe=None,

                 # i do a random action at the beginning of an episode until a certain number of step
                 # is made
                 # it's recommended to have "min_observe" to be larger that this (this is an int)
                 sample_one_random_action_begin=None,

                 # exploration guided by the expert, see the class documentation
                 step_for_final_epsilon2=None,
                 expert_rho_threshold=0.99,
                 expert_min_relief=0.05,
                 expert_exploration="actions",
                 expert_zone_size=0,

                 # learning and fixed rules, see the class documentation
                 huber_delta=0.,
                 bootstrap_truncation=0,
                 n_step=1,
                 reconnect=0,
                 rule_weight=0.,
                 rule_margin=1.,
                 rule_rho_safe=0.8,
                 rule_rho_danger=0.95,
                 epsilon_unlabelled=-1.,
                 unlabelled_teacher="none",
                 teacher_horizon=0,
                 teacher_top=5,
                 rule_revert_danger=0,
                 teacher_no_radial=0,
                 ):
        super().__init__(buffer_size,minibatch_size,step_for_final_epsilon, min_observation, final_epsilon, initial_epsilon, lr, lr_decay_steps, lr_decay_rate, \
                         num_frames, discount_factor, tau, update_freq, min_iter, max_iter, update_nb_iter, step_increase_nb_iter, update_tensorboard_freq, \
                         save_model_each, random_sample_datetime_start, oversampling_rate, max_global_norm_grad, max_value_grad, max_loss, min_observe, sample_one_random_action_begin)

        self._final_epsilon2 = float(final_epsilon2)
        self._initial_epsilon2 = float(initial_epsilon2)
        self.step_for_final_epsilon2 = None if step_for_final_epsilon2 is None else int(step_for_final_epsilon2)
        self.expert_rho_threshold = float(expert_rho_threshold)
        self.expert_min_relief = float(expert_min_relief)
        self.expert_exploration = expert_exploration
        self.expert_zone_size = int(expert_zone_size)
        self.huber_delta = float(huber_delta)
        self.bootstrap_truncation = int(bootstrap_truncation)
        self.reconnect = int(reconnect)
        self.rule_weight = float(rule_weight)
        self.rule_margin = float(rule_margin)
        self.rule_rho_safe = float(rule_rho_safe)
        self.rule_rho_danger = float(rule_rho_danger)
        self.epsilon_unlabelled = float(epsilon_unlabelled)
        self.unlabelled_teacher = unlabelled_teacher
        self.n_step = int(n_step)
        self.teacher_horizon = int(teacher_horizon)
        self.teacher_top = int(teacher_top)
        self.rule_revert_danger = int(rule_revert_danger)
        self.teacher_no_radial = int(teacher_no_radial)
        if self.n_step < 1:
            raise ValueError(f"n_step should be at least 1, not {n_step}")
        self._compute_exp_facto2()

    @property
    def unlabelled_teacher(self):
        return self._unlabelled_teacher

    @unlabelled_teacher.setter
    def unlabelled_teacher(self, value):
        if value not in self.UNLABELLED_TEACHERS:
            raise ValueError(f"unlabelled_teacher should be one of {self.UNLABELLED_TEACHERS}, not {value!r}")
        self._unlabelled_teacher = value

    def custom_training_step(self):
        """Whether the network is trained with :func:`DeepQ_NN.train` of this package (Huber loss, gradient
        clipping, rule teacher, n-step returns) rather than with the squared error of l2rpn_baselines"""
        return self.huber_delta > 0 or self.rule_weight > 0 or self.max_global_norm_grad is not None \
            or self.n_step > 1

    def uses_rules(self):
        return bool(self.reconnect) or self.rule_weight > 0 or self.targeted_exploration()

    def targeted_exploration(self):
        """Whether the exploration depends on the label of the rules (see ``epsilon_unlabelled``)"""
        return self.epsilon_unlabelled is not None and self.epsilon_unlabelled >= 0

    @property
    def expert_exploration(self):
        return self._expert_exploration

    @expert_exploration.setter
    def expert_exploration(self, value):
        if value not in self.EXPERT_EXPLORATIONS:
            raise ValueError(f"expert_exploration should be one of {self.EXPERT_EXPLORATIONS}, not {value!r}")
        self._expert_exploration = value

    def to_dict(self):
        res = super().to_dict()
        res["expert_exploration"] = self.expert_exploration
        res["unlabelled_teacher"] = self.unlabelled_teacher
        return res

    @property
    def final_epsilon2(self):
        return self._final_epsilon2

    @final_epsilon2.setter
    def final_epsilon2(self, final_epsilon2):
        self._final_epsilon2 = final_epsilon2
        self._compute_exp_facto2()

    @property
    def initial_epsilon2(self):
        return self._initial_epsilon2

    @initial_epsilon2.setter
    def initial_epsilon2(self, initial_epsilon2):
        self._initial_epsilon2 = initial_epsilon2
        self._compute_exp_facto2()

    def _compute_exp_facto2(self):
        if self.final_epsilon2 is not None and self.initial_epsilon2 is not None \
                and self.final_epsilon2 > 0 and self.initial_epsilon2 > 0:
            self._exp_facto2 = np.log(self.initial_epsilon2/self.final_epsilon2)
        else:
            # initial_epsilon2 = 0: the expert is never used, the decay does not matter
            self._exp_facto2 = 1.

    def _steps_epsilon2(self):
        return self.step_for_final_epsilon2 if self.step_for_final_epsilon2 is not None \
            else self.step_for_final_epsilon

    def get_next_epsilon2(self, current_step):
        """get epsilon2: the probability to explore an expert action rather than a random one,
        when the agent explores and the grid is stressed"""
        nb_steps = self._steps_epsilon2()
        if nb_steps is None or self.initial_epsilon2 is None \
                or self._exp_facto2 is None or self.final_epsilon2 is None:
            res = 0.
        elif self.initial_epsilon2 <= 0.:
            res = 0.
        elif current_step > nb_steps:
            res = self.final_epsilon2
        else:
            # exponential decrease
            res = self.initial_epsilon2 * np.exp(- (current_step / nb_steps) * self._exp_facto2)
        return float(res)

    @staticmethod
    def from_dict(tmp):
        """initialize this instance from a dictionary (the base class would lose the attributes of this one)"""
        if not isinstance(tmp, dict):
            raise RuntimeError("TrainingParam from dict must be called with a dictionary, and not {}".format(tmp))
        res = TrainingParamCustom()
        for attr_nm in TrainingParamCustom._int_attr:
            if attr_nm in tmp:
                setattr(res, attr_nm, None if tmp[attr_nm] is None else int(tmp[attr_nm]))
        for attr_nm in TrainingParamCustom._float_attr:
            if attr_nm in tmp:
                setattr(res, attr_nm, None if tmp[attr_nm] is None else float(tmp[attr_nm]))
        if tmp.get("expert_exploration") is not None:
            res.expert_exploration = tmp["expert_exploration"]
        if tmp.get("unlabelled_teacher") is not None:
            res.unlabelled_teacher = tmp["unlabelled_teacher"]
        res.update_nb_iter = res._update_nb_iter
        res.initial_epsilon = res._initial_epsilon
        res._compute_exp_facto()
        res._compute_exp_facto2()
        return res

    @staticmethod
    def from_json(json_path):
        """initialize this instance from a json"""
        if not os.path.exists(json_path):
            raise FileNotFoundError("No path are located at \"{}\"".format(json_path))
        with open(json_path, "r") as f:
            dict_ = json.load(f)
        return TrainingParamCustom.from_dict(dict_)
