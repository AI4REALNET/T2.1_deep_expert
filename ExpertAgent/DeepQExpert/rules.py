"""Fixed rules of DeepQExpert: reconnection of the lines and the "teacher" of the network.

- :meth:`GridRules.with_reconnection`: a disconnected line is reconnected as soon as its cooldown is over, if the
  simulation of the reconnection does not end in a game over. It is added to the action of the network, it is not
  something the network learns.
- :meth:`GridRules.teacher`: the action the rules would take, used as a label in the loss of the network (see
  ``rule_weight`` in :class:`TrainingParamCustom`):

  * put a substation back in its reference topology (all its elements on bus 1) if the simulation keeps the most
    loaded line below ``rho_safe`` (the one of lowest maximum rho if several substations can be put back);
  * else do nothing.

  The label is given only when the rules solve the situation: the simulation of the rule action ends without game
  over and with the most loaded line below ``rho_danger``. Else (the grid is stressed and the rules do not relieve
  it), there is no label and the network learns from the reward only, unless a teacher of these states is used:
- :meth:`GridRules.best_action`: in the states without label of the rules, the candidate (actions of the expert,
  of its zone, or all the actions) of lowest simulated maximum rho, if it does better than do nothing.

All the simulations are made from the current observation (``obs.simulate``) and do not change the random draws of
numpy.
"""
from typing import Optional, Tuple

import numpy as np

NO_LABEL = -1


class GridRules:
    """The fixed rules, for the actions ``all_actions`` of the agent (the list of its converter)."""

    def __init__(self, action_space, all_actions, rho_safe: float = 0.8, rho_danger: float = 0.95):
        self.action_space = action_space
        self.all_actions = list(all_actions)
        self.rho_safe = float(rho_safe)
        self.rho_danger = float(rho_danger)
        self._do_nothing = action_space({})
        self.topo_to_sub = np.asarray(action_space._topo_vect_to_sub, dtype=int)

        self.do_nothing_id = None
        # substation -> id of the action that puts all its elements on bus 1
        self.reference_ids = {}
        for action_id, action in enumerate(self.all_actions):
            set_bus = np.asarray(action.set_bus)
            changed = np.where(set_bus != 0)[0]
            if changed.size == 0 and not action.get_topological_impact()[0].any():
                if self.do_nothing_id is None:
                    self.do_nothing_id = action_id
                continue
            subs = set(self.topo_to_sub[changed].tolist())
            if len(subs) == 1 and (set_bus[changed] == 1).all():
                self.reference_ids.setdefault(subs.pop(), action_id)
        if self.do_nothing_id is None:
            raise ValueError("the actions of the agent should contain do nothing to use the rules")

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _simulate(obs, action) -> Tuple[bool, float, dict]:
        """(ok, max rho, info) of the simulation of ``action`` from ``obs``: ok means no game over, legal and not
        ambiguous"""
        sim_obs, _, done, info = obs.simulate(action, time_step=1)
        ok = not done and not info.get("is_illegal", False) and not info.get("is_ambiguous", False) \
            and not info.get("exception")
        rho = float(np.max(sim_obs.rho)) if ok else np.inf
        return ok, rho, info

    def _keep_rng(fun):
        def wrapper(self, *args, **kwargs):
            state = np.random.get_state()
            try:
                return fun(self, *args, **kwargs)
            finally:
                np.random.set_state(state)
        wrapper.__doc__ = fun.__doc__
        wrapper.__name__ = fun.__name__
        return wrapper

    def subs_off_reference(self, obs):
        """Substations with at least one connected element on another bus than 1"""
        topo = np.asarray(obs.topo_vect)
        return sorted(set(self.topo_to_sub[topo >= 2].tolist()))

    # ------------------------------------------------------------------ reconnection
    @_keep_rng
    def reconnection(self, obs):
        """The reconnection of the disconnected line (cooldown over) of lowest simulated maximum rho, None if there
        is none or if every reconnection ends in a game over"""
        can_reco = ~np.asarray(obs.line_status, dtype=bool) & (np.asarray(obs.time_before_cooldown_line) == 0)
        best, best_rho = None, np.inf
        for line_id in np.where(can_reco)[0]:
            action = self.action_space({"set_line_status": [(int(line_id), +1)]})
            ok, rho, _ = self._simulate(obs, action)
            if ok and rho < best_rho:
                best, best_rho = action, rho
        return best

    @_keep_rng
    def with_reconnection(self, obs, action):
        """``action`` plus the reconnection of a line if one can be reconnected. Returns (action, reconnected).

        If the combination is illegal or ambiguous (for instance two line status changes: a topology action that
        sets the bus of the end of another disconnected line reconnects it), ``action`` is played alone and the line
        waits for the next step; but if ``action`` alone is refused too (the environment would replace it by do
        nothing), the reconnection is played alone."""
        reco = self.reconnection(obs)
        if reco is None:
            return action, False
        if action == self._do_nothing:
            return reco, True
        combined = action + reco
        if self._is_valid(obs, combined):
            return combined, True
        if self._is_valid(obs, action):
            return action, False
        return reco, True

    @staticmethod
    def _is_valid(obs, action):
        """Whether ``action`` is legal and not ambiguous from ``obs`` (simulated)"""
        _, _, _, info = obs.simulate(action, time_step=1)
        return not info.get("is_illegal", False) and not info.get("is_ambiguous", False)

    # ------------------------------------------------------------------ teacher
    @_keep_rng
    def teacher(self, obs) -> Tuple[int, Optional[str]]:
        """(label, kind): the id of the action the rules would take and ``"revert"`` or ``"do_nothing"``, or
        ``(NO_LABEL, None)`` when the rules do not solve the situation"""
        cooldown = np.asarray(obs.time_before_cooldown_sub)
        best, best_rho = None, np.inf
        for sub in self.subs_off_reference(obs):
            action_id = self.reference_ids.get(sub)
            if action_id is None or cooldown[sub] > 0:
                continue
            ok, rho, _ = self._simulate(obs, self.all_actions[action_id])
            if ok and rho < self.rho_safe and rho < best_rho:
                best, best_rho = action_id, rho
        if best is not None:
            return best, "revert"
        ok, rho, _ = self._simulate(obs, self._do_nothing)
        if ok and rho < self.rho_danger:
            return self.do_nothing_id, "do_nothing"
        return NO_LABEL, None

    @_keep_rng
    def best_action(self, obs, candidate_ids) -> Tuple[int, float, int]:
        """(id, simulated max rho, number of simulations) of the candidate of lowest simulated maximum rho, if it
        is lower than the one of do nothing; (NO_LABEL, inf, n) otherwise. Used as label in the states where the
        rules give none (see ``unlabelled_teacher`` in :class:`TrainingParamCustom`)."""
        ok, dn_rho, _ = self._simulate(obs, self._do_nothing)
        best, best_rho, n_sim = NO_LABEL, (dn_rho if ok else np.inf), 1
        for action_id in candidate_ids:
            if action_id == self.do_nothing_id:
                continue
            ok, rho, _ = self._simulate(obs, self.all_actions[action_id])
            n_sim += 1
            if ok and rho < best_rho:
                best, best_rho = int(action_id), rho
        return best, (best_rho if best != NO_LABEL else np.inf), n_sim

    def policy(self, obs):
        """The rules alone (for the evaluation): reconnection, else back to the reference topology, else do
        nothing"""
        label, kind = self.teacher(obs)
        action = self.all_actions[label] if kind == "revert" else self._do_nothing
        return self.with_reconnection(obs, action)[0]

    _keep_rng = staticmethod(_keep_rng)
