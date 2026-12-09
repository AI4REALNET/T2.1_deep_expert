"""Environment of the PPO agent: grid2op played by the heuristics of :class:`ExpertAgent.ExpertAgent.ExpertAgentRL`,
the policy is asked only in the states they leave to it.

``ExpertAgentRL`` trains PPO on the raw environment (a decision at every step, no heuristic), then wraps it in
heuristics at inference: the network is asked only in danger, after the reconnection and the return to the
reference topology. Its training states are not its inference states. Here the training uses the same loop as the
inference:

- ``reconnect``: a disconnected line is reconnected as soon as possible (if the simulation is safe), on top of the
  action of the step;
- ``recover_safe``: when the grid is safe (simulated maximum rho below ``rho_safe``), a substation out of its
  reference topology is put back in it if the simulated maximum rho stays below ``rho_reference``;
- ``recover_danger``: in danger (maximum rho at or above ``rho_danger``), the same first, with ``rho_danger`` as
  threshold;
- else, in danger, the policy decides (one PPO step); in the other states, do nothing.

Each heuristic can be removed from ``fixed``: it is then left to the policy. Without ``recover_safe``, the policy is
also asked in the safe states where the grid is out of its reference topology (it must learn when to put it back);
without ``recover_danger``, in every danger state. ``every_step=True`` asks the policy at every step (the training
of ``ExpertAgentRL``).

One PPO step covers the decision and the steps played by the heuristics until the next decision: its reward is the
sum of their rewards (times ``reward_scale``). ``expert_slots`` adds outputs to the policy: output
``len(actions) + k`` plays the k-th action proposed by the expert system for the current state (see
:class:`ExpertAgent.PPOExpert.expert.ExpertProposer`), do nothing if it proposes fewer. The expert is queried only
when the policy chooses such an output, and these actions are not limited to the action list.
"""
import os
import collections
from typing import Optional, Sequence

import numpy as np
import gymnasium
from gymnasium import spaces
from grid2op.gym_compat import BoxGymObsSpace

from ExpertAgent.DeepQExpert.rules import GridRules

HEURISTICS = ("reconnect", "recover_safe", "recover_danger")


class DangerEnv(gymnasium.Env):
    metadata = {"render_modes": []}

    def __init__(self, env, actions: Sequence, obs_attrs: Sequence[str] = ("rho",), rho_danger: float = 0.99,
                 rho_safe: float = 0.9, rho_reference: float = 0.8, fixed: Sequence[str] = HEURISTICS,
                 every_step: bool = False, expert=None, expert_slots: int = 0, reward_scale: float = 0.01,
                 chronics: Optional[Sequence[str]] = None, max_steps: Optional[int] = None, seed: int = 0,
                 labeller=None):
        unknown = set(fixed) - set(HEURISTICS)
        if unknown:
            raise ValueError(f"unknown heuristics {sorted(unknown)}, choose among {HEURISTICS}")
        if expert_slots and expert is None:
            raise ValueError("expert_slots needs an expert (ExpertProposer)")
        self.env = env
        self.actions = list(actions)
        self.n_fixed_actions = len(self.actions)
        self.do_nothing = env.action_space({})
        self.fixed = set(fixed)
        self.every_step = bool(every_step)
        self.rho_danger = float(rho_danger)
        self.rho_safe = float(rho_safe)
        self.rho_reference = float(rho_reference)
        self.expert = expert
        self.expert_slots = int(expert_slots)
        self.reward_scale = float(reward_scale)
        self.chronics = list(chronics) if chronics else None
        self.max_steps = max_steps
        self.labeller = labeller
        self._converter = BoxGymObsSpace(env.observation_space, attr_to_keep=list(obs_attrs))
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=self._converter.shape, dtype=np.float32)
        self.action_space = spaces.Discrete(self.n_fixed_actions + self.expert_slots)
        # the reconnection of DeepQExpert (simulated, combined with the action when it is legal)
        self._rules = GridRules(env.action_space, [self.do_nothing])
        self._rng = np.random.default_rng(seed)
        env.seed(int(seed))
        self.obs = None
        self.stats = collections.Counter()
        self.last_decision = {}
        self.current_label = None  # label of the teacher for self.obs
        self.last_transition = None  # the last decision and its outcome, for the recording
        self.episode = 0

    # ------------------------------------------------------------------ helpers
    def to_gym(self, obs):
        return np.asarray(self._converter.to_gym(obs), dtype=np.float32)

    @staticmethod
    def _sim_max_rho(obs, action):
        sim_obs, _, done, info = obs.simulate(action, time_step=1)
        if done or info.get("exception") or info.get("is_illegal") or info.get("is_ambiguous"):
            return np.inf
        rho = float(np.max(sim_obs.rho))
        return rho if rho > 0. else np.inf

    def _recovery(self, obs, base, threshold):
        """The return of a substation to its reference topology of lowest simulated maximum rho, if it stays below
        ``min(max rho, threshold)`` (``RecoverInitTopoModule`` of ExpertAgentRL), else None"""
        candidates = self.env.action_space.get_back_to_ref_state(obs).get("substation", None) or []
        cooldown = np.asarray(obs.time_before_cooldown_sub)
        limit = min(float(np.max(obs.rho)), float(threshold))
        best, best_rho = None, np.inf
        for action in candidates:
            sub = int(action.as_dict()["set_bus_vect"]["modif_subs_id"][0])
            if cooldown[sub] > 0:
                continue
            rho = self._sim_max_rho(obs, action + base)
            if 0. < rho < limit and rho < best_rho:
                best, best_rho = action, rho
        return best

    def _base(self, obs):
        if "reconnect" in self.fixed:
            return self._rules.with_reconnection(obs, self.do_nothing)[0]
        return self.do_nothing

    def _off_reference(self, obs):
        return bool((np.asarray(obs.topo_vect) >= 2).any())

    def _step_plan(self, obs):
        """(decision, action): whether the policy must decide in ``obs``, else the action of the heuristics"""
        if self.every_step:
            return True, None
        base = self._base(obs)
        max_rho = float(np.max(obs.rho))
        if max_rho >= self.rho_danger:
            if "recover_danger" in self.fixed:
                recovery = self._recovery(obs, base, self.rho_danger)
                if recovery is not None:
                    self.stats["auto_recover_danger"] += 1
                    return False, base + recovery
            return True, None
        if self._off_reference(obs):
            if "recover_safe" in self.fixed:
                if self._sim_max_rho(obs, base) < self.rho_safe:
                    recovery = self._recovery(obs, base, self.rho_reference)
                    if recovery is not None:
                        self.stats["auto_recover_safe"] += 1
                        return False, base + recovery
            elif max_rho < self.rho_safe:
                return True, None
        return False, base

    def decode(self, obs, action_id: int):
        """The grid2op action of output ``action_id`` in ``obs`` (with the reconnection if it is fixed); a negative
        id is do nothing"""
        action_id = int(action_id)
        self.last_decision = {"action_id": action_id, "slot": None}
        if action_id < 0:  # do nothing, even if it is not in the actions (evaluation of a policy without it)
            action = self.do_nothing
        elif action_id < self.n_fixed_actions:
            action = self.actions[action_id]
        else:
            slot = action_id - self.n_fixed_actions
            proposals, info = self.expert.proposals(obs)
            self.stats["expert_slot"] += 1
            self.last_decision.update(slot=slot, n_proposals=len(proposals), expert_time=info["time"],
                                      expert_zone=info.get("zone", []))
            if slot < len(proposals):
                action = proposals[slot]
            else:
                self.stats["expert_slot_empty"] += 1
                action = self.do_nothing
        if "reconnect" in self.fixed:
            action = self._rules.with_reconnection(obs, action)[0]
        return action

    def _advance(self, obs):
        """Play the heuristics until the policy must decide: (obs, total reward, steps, done, game over)"""
        total, steps = 0., 0
        while True:
            decision, action = self._step_plan(obs)
            if decision:
                return obs, total, steps, False, False
            obs, reward, done, info = self.env.step(action)
            total += float(reward)
            steps += 1
            if done:
                return obs, total, steps, True, bool(info.get("exception"))

    def _new_episode(self, chronic=None):
        if chronic is None and self.chronics:
            chronic = self.chronics[int(self._rng.integers(len(self.chronics)))]
        if chronic is not None:
            self.env.set_id(chronic)
        if self.max_steps:
            self.env.set_max_iter(int(self.max_steps))
        return self.env.reset()

    # ------------------------------------------------------------------ gymnasium API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self.env.seed(int(seed))
        chronic = (options or {}).get("chronic")
        for _ in range(1000):  # an episode can end without any decision (no danger at all)
            obs = self._new_episode(chronic)
            obs, _, steps, done, _ = self._advance(obs)
            self.stats["env_steps"] += steps
            if not done:
                break
            self.stats["episodes_without_decision"] += 1
        self.episode += 1
        self.obs = obs
        gym_obs = self.to_gym(obs)
        self.current_label = self.labeller(self, obs, gym_obs) if self.labeller is not None else None
        return gym_obs, {}

    def step(self, action_id):
        obs = before = self.obs
        label = self.current_label
        chronic = os.path.basename(os.path.normpath(str(self.env.chronics_handler.get_id())))
        action = self.decode(obs, action_id)
        self.stats["decisions"] += 1
        obs, reward, done, info = self.env.step(action)
        after = None if done else float(np.max(obs.rho))
        total, steps, game_over = float(reward), 1, bool(info.get("exception"))
        if not done:
            obs, more, n, done, game_over = self._advance(obs)
            total += more
            steps += n
        self.stats["env_steps"] += steps
        self.last_transition = {"obs": before, "action": action, "action_id": int(action_id), "label": label,
                                "chronic": chronic, "episode": self.episode, "rho_after_max": after,
                                "steps": steps, "done": bool(done), "game_over": bool(game_over),
                                **{k: v for k, v in self.last_decision.items() if k != "action_id"}}
        self.obs = obs
        gym_obs = self.to_gym(obs)
        self.current_label = None
        if not done and self.labeller is not None:
            self.current_label = self.labeller(self, obs, gym_obs)
        info = {"env_steps": steps, "game_over": game_over}
        if done:
            info["episode_steps"] = int(self.env.nb_time_step)
        return gym_obs, total * self.reward_scale, done and game_over, done and not game_over, info

    # ------------------------------------------------------------------ evaluation
    def run_episode(self, chronic, policy, seed: int = 0, max_steps: Optional[int] = None):
        """Play one scenario with ``policy(gym_obs, obs) -> action id`` asked where the policy decides; returns the
        steps survived, the decisions, the actions chosen (other than do nothing) and the heuristic steps"""
        self.env.seed(int(seed))
        self.env.set_id(chronic)
        if max_steps:
            self.env.set_max_iter(int(max_steps))
        obs = self.env.reset()
        survived, decisions, actions, reward = 0, 0, collections.Counter(), 0.
        before = self.stats.copy()
        while True:
            decision, action = self._step_plan(obs)
            if decision:
                action_id = int(policy(self.to_gym(obs), obs))
                decisions += 1
                if action_id >= 0 and (action_id != 0 or self.actions[0] != self.do_nothing):
                    actions[action_id] += 1
                action = self.decode(obs, action_id)
            obs, r, done, info = self.env.step(action)
            if done:
                break
            survived += 1
            reward += float(r)
        diff = self.stats - before
        return {"chronic": chronic, "survived": survived, "reward": round(reward, 3), "decisions": decisions,
                "actions": dict(sorted(actions.items())), "auto_recover_safe": diff["auto_recover_safe"],
                "auto_recover_danger": diff["auto_recover_danger"], "expert_slot": diff["expert_slot"]}
