"""Fixed rules of DeepQExpert: reconnection of the lines and the "teacher" of the network.

- :meth:`GridRules.with_reconnection`: a disconnected line is reconnected as soon as its cooldown is over, if the
  simulation of the reconnection does not end in a game over. It is added to the action of the network, it is not
  something the network learns.
- :meth:`GridRules.teacher`: the action the rules would take, used as a label in the loss of the network (see
  ``rule_weight`` in :class:`TrainingParamCustom`):

  * put a substation back in its reference topology (all its elements on bus 1) if the simulation keeps the most
    loaded line below ``rho_safe`` (the one of lowest maximum rho if several substations can be put back);
  * else do nothing;
  * with ``revert_danger``: if do nothing leaves the grid in danger (game over or most loaded line above
    ``rho_danger``), put back the substation whose return lowers the maximum rho the most (label kind
    ``"revert_danger"``), even if it stays above ``rho_safe``.

  Otherwise the label is given only when the rules solve the situation: the simulation of the rule action ends
  without game over and with the most loaded line below ``rho_danger``. Else (the grid is stressed and the rules do not relieve
  it), there is no label and the network learns from the reward only, unless a teacher of these states is used:
- :meth:`GridRules.best_action`: in the states without label of the rules, the candidate (actions of the expert,
  of its zone, or all the actions) of lowest simulated maximum rho, if it does better than do nothing. With a
  look-ahead (``teacher_horizon``), the best candidates are judged over several steps (the candidate, then do
  nothing), with the real next injections of the scenario (:func:`future_injections`): the teacher sees the
  future, the network does not. The candidates in ``excluded_ids`` are never labels (for instance the actions of
  :func:`radial_action_ids`).

All the simulations are made from the current observation (``obs.simulate`` or a forecast environment built from it)
and do not change the random draws of numpy.
"""
from typing import Optional, Tuple

import numpy as np

NO_LABEL = -1


class GridRules:
    """The fixed rules, for the actions ``all_actions`` of the agent (the list of its converter)."""

    def __init__(self, action_space, all_actions, rho_safe: float = 0.8, rho_danger: float = 0.95,
                 revert_danger: bool = False, excluded_ids=()):
        self.action_space = action_space
        self.all_actions = list(all_actions)
        self.rho_safe = float(rho_safe)
        self.rho_danger = float(rho_danger)
        self.revert_danger = bool(revert_danger)
        self.excluded_ids = frozenset(int(i) for i in excluded_ids)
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
        """(label, kind): the id of the action the rules would take and ``"revert"``, ``"do_nothing"`` or
        ``"revert_danger"`` (with ``revert_danger``), or ``(NO_LABEL, None)`` when the rules do not solve the
        situation"""
        cooldown = np.asarray(obs.time_before_cooldown_sub)
        best, best_rho = None, np.inf
        any_best, any_rho = None, np.inf  # best return to the reference topology, whatever its max rho
        for sub in self.subs_off_reference(obs):
            action_id = self.reference_ids.get(sub)
            if action_id is None or cooldown[sub] > 0:
                continue
            ok, rho, _ = self._simulate(obs, self.all_actions[action_id])
            if ok and rho < self.rho_safe and rho < best_rho:
                best, best_rho = action_id, rho
            if ok and rho < any_rho:
                any_best, any_rho = action_id, rho
        if best is not None:
            return best, "revert"
        ok, rho, _ = self._simulate(obs, self._do_nothing)
        if ok and rho < self.rho_danger:
            return self.do_nothing_id, "do_nothing"
        if self.revert_danger and any_best is not None and (not ok or any_rho < rho):
            return any_best, "revert_danger"
        return NO_LABEL, None

    @_keep_rng
    def best_action(self, obs, candidate_ids, future=None, top: int = 5) -> Tuple[int, float, int, int]:
        """(id, max rho, number of simulations, number of look-ahead steps) of the best candidate, if it does better
        than do nothing; (NO_LABEL, inf, n, n_steps) otherwise. Used as label in the states where the rules give
        none (see ``unlabelled_teacher`` in :class:`TrainingParamCustom`).

        - ``future`` None: the candidate of lowest simulated maximum rho at the next step (``obs.simulate``).
        - ``future`` given (the next injections of the scenario, see :func:`future_injections`): the ``top``
          candidates of lowest simulated maximum rho at the next step are played, then do nothing, over the rows of
          ``future`` (a forecast environment built from ``obs``). The best one survives the most steps, then has
          the lowest maximum rho over these steps; it must do better than do nothing over the same steps. An action
          that relieves the grid at the next step but leads to a game over a few steps later is not a label.
        """
        ok, dn_rho, _ = self._simulate(obs, self._do_nothing)
        n_sim = 1
        ranked = []
        for action_id in candidate_ids:
            if action_id == self.do_nothing_id or action_id in self.excluded_ids:
                continue
            ok_a, rho, _ = self._simulate(obs, self.all_actions[action_id])
            n_sim += 1
            if ok_a:
                ranked.append((rho, int(action_id)))
        if future is None:
            best, best_rho = NO_LABEL, (dn_rho if ok else np.inf)
            for rho, action_id in ranked:
                if rho < best_rho:
                    best, best_rho = action_id, rho
            return best, (best_rho if best != NO_LABEL else np.inf), n_sim, 0
        if not ranked:
            return NO_LABEL, np.inf, n_sim, 0
        ranked.sort()
        forecast_env = obs.get_env_from_external_forecasts(**future, with_maintenance=True)
        try:
            n_rows = len(future["load_p"])
            best_score, n_steps = self._rollout(forecast_env, self._do_nothing, n_rows)
            best = NO_LABEL
            for _, action_id in ranked[:max(int(top), 1)]:
                score, steps = self._rollout(forecast_env, self.all_actions[action_id], n_rows)
                n_steps += steps
                if score > best_score:
                    best, best_score = action_id, score
        finally:
            forecast_env.close()
        return best, (-best_score[1] if best != NO_LABEL else np.inf), n_sim, n_steps

    @staticmethod
    def _rollout(forecast_env, action, n_rows: int) -> Tuple[Tuple[int, float], int]:
        """((steps survived, - max rho over these steps), steps played) of ``action`` then do nothing for
        ``n_rows`` steps in ``forecast_env`` (from its initial state)"""
        forecast_env.reset()
        do_nothing = forecast_env.action_space({})
        survived, max_rho = 0, 0.
        for step in range(n_rows):
            sim_obs, _, done, info = forecast_env.step(action if step == 0 else do_nothing)
            if done or (step == 0 and (info.get("is_illegal") or info.get("is_ambiguous"))):
                return (survived, -np.inf if survived == 0 else -max_rho), step + 1
            survived += 1
            max_rho = max(max_rho, float(np.max(sim_obs.rho)))
        return (survived, -max_rho), n_rows

    def policy(self, obs):
        """The rules alone (for the evaluation): reconnection, else back to the reference topology, else do
        nothing"""
        label, kind = self.teacher(obs)
        action = self.all_actions[label] if kind in ("revert", "revert_danger") else self._do_nothing
        return self.with_reconnection(obs, action)[0]

    _keep_rng = staticmethod(_keep_rng)


def future_injections(env, obs, horizon: int):
    """The injections of the next ``horizon`` steps of the scenario played by ``env`` (dict of arrays for
    :meth:`BaseObservation.get_env_from_external_forecasts`), None if they cannot be read or are not aligned with
    ``obs``. This is privileged information: it is used by the teacher only (to judge an action over several
    steps), never by the network."""
    if horizon <= 0:
        return None
    try:
        data = env.chronics_handler.real_data.data
        i = int(data.current_index)
        if not np.allclose(data.load_p[i], obs.load_p, atol=1e-3):
            return None
        rows = slice(i + 1, i + 1 + int(horizon))
        future = {"load_p": data.load_p[rows], "load_q": data.load_q[rows],
                  "gen_p": data.prod_p[rows], "gen_v": data.prod_v[rows]}
    except (AttributeError, IndexError, TypeError):
        return None
    return future if len(future["load_p"]) > 0 else None


def radial_action_ids(action_space, all_actions):
    """Ids of the actions of ``all_actions`` that leave a generator or a load on a bus connected to the rest of the
    grid by a single line, in one of the substations they change. Such a topology can relieve the grid for a while,
    then end in a game over: when this line overloads and trips (for instance when the generator ramps up), the
    element is cut off from the grid. On l2rpn_case14_sandbox, 70 of the 179 topological actions are radial."""
    topo_to_sub = np.asarray(action_space._topo_vect_to_sub, dtype=int)
    line_pos = set(np.asarray(action_space.line_or_pos_topo_vect).tolist()) \
        | set(np.asarray(action_space.line_ex_pos_topo_vect).tolist())
    injection_pos = set(np.asarray(action_space.gen_pos_topo_vect).tolist()) \
        | set(np.asarray(action_space.load_pos_topo_vect).tolist())
    radial = []
    for action_id, action in enumerate(all_actions):
        set_bus = np.asarray(action.set_bus)
        changed = np.where(set_bus != 0)[0]
        found = False
        for sub in set(topo_to_sub[changed].tolist()):
            in_sub = changed[topo_to_sub[changed] == sub]
            for bus in (1, 2):
                elements = [int(p) for p in in_sub if set_bus[p] == bus]
                n_lines = sum(p in line_pos for p in elements)
                if n_lines == 1 and any(p in injection_pos for p in elements):
                    found = True
        if found:
            radial.append(action_id)
    return radial
