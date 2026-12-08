"""Record a DeepQExpert training, to replay it afterwards (see demo/training_dashboard).

A :class:`TrainingRecorder` passed to :func:`DeepQExpert.train` writes in its run directory:

- ``grid.json``: the grid (substations, lines, layout), to draw it without grid2op;
- ``episodes.csv``: one row per training episode (length, reward, how it ended, how its actions were chosen);
- ``windows.csv``: one row per window of ``window`` training steps (exploration counts, expert queries, loss...);
- ``decisions.jsonl``: snapshots of single decisions, with the state of the grid, the action, how it was chosen and
  the zone of interest of the expert. A snapshot is taken at the first stressed step (a line loaded at
  ``rho_threshold`` or more) every ``snapshot_every`` steps (``"reason": "sample"``, comparable between agents),
  and at every exploration of an expert action (``"reason": "expert"``);
- ``eval.csv``: every ``eval_every`` steps, the greedy policy (highest Q-value, no exploration, no heuristic) is
  played on fixed scenarios of ``eval_env``; ``eval_do_nothing.csv`` gives the same for "do nothing" as reference.
  When the agent trains with fixed rules (see :mod:`ExpertAgent.DeepQExpert.rules`), the reconnection of the lines
  is added to the greedy policy, and ``eval_rules.csv`` gives the rules alone (reconnection, back to the reference
  topology, else do nothing) as a second reference.

The zone of interest of a snapshot is the one computed by the expert when it was queried for this decision, else it
is computed only for the snapshot (``"zone_from": "shadow"``), without changing the decision nor the random draws.
"""
import os
import csv
import json
import time
import logging
from typing import Iterable, Optional

import numpy as np
import networkx as nx

logger = logging.getLogger(__name__)

SOURCES = ("exploit", "explore_random", "explore_expert")


def substation_graph(env, line_status) -> nx.Graph:
    """Substations linked by the power lines in service."""
    graph = nx.Graph()
    graph.add_nodes_from(range(env.n_sub))
    for line_id in np.where(line_status)[0]:
        graph.add_edge(int(env.line_or_to_subid[line_id]), int(env.line_ex_to_subid[line_id]))
    return graph


def zone_distance(env, line_status, subs: list, zone: list) -> Optional[int]:
    """Number of hops between the closest substation of ``subs`` and the ``zone``, on the grid in service.
    None if one of them is empty or if they are not connected."""
    if not subs or not zone:
        return None
    distances = nx.multi_source_dijkstra_path_length(substation_graph(env, line_status), set(zone))
    reachable = [distances[s] for s in subs if s in distances]
    return int(min(reachable)) if reachable else None


def action_impact(action, env, line_status):
    """Substations and lines changed by a topological action."""
    lines, subs = action.get_topological_impact(line_status)
    return sorted(int(s) for s in np.where(subs)[0]), sorted(int(l) for l in np.where(lines)[0])


class _CsvFile:
    def __init__(self, path, columns):
        self.columns = list(columns)
        self._file = open(path, "w", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=self.columns)
        self._writer.writeheader()
        self._file.flush()

    def write(self, row):
        self._writer.writerow({k: row.get(k) for k in self.columns})
        self._file.flush()

    def close(self):
        self._file.close()


class TrainingRecorder:
    EPISODE_COLUMNS = ["episode", "start_step", "end_step", "length", "reward", "end", "cap", "chronic",
                       "n_exploit", "n_explore_random", "n_explore_expert", "epsilon", "epsilon2", "wall_time"]
    WINDOW_COLUMNS = ["step", "wall_time", "epsilon", "epsilon2", "lr", "loss", "n_exploit", "n_explore_random",
                      "n_explore_expert", "n_stressed", "n_overloaded", "mean_max_rho", "expert_queries",
                      "expert_queries_with_actions", "expert_overload", "expert_preventive", "expert_errors",
                      "expert_time", "shadow_queries", "shadow_time", "episodes_ended", "cap",
                      "q_max_mean", "td_loss", "margin_loss", "n_labelled", "n_label_revert", "n_exploit_labelled",
                      "n_rule_agree", "n_reconnect", "n_unlabelled", "n_explore_unlabelled",
                      "n_teacher_labelled", "n_exploit_teacher", "n_teacher_agree", "teacher_queries",
                      "teacher_simulations", "teacher_time", "teacher_lookahead_steps",
                      "n_label_danger", "n_exploit_danger", "n_danger_agree"]
    EVAL_COLUMNS = ["step", "chronic", "survived", "max_steps", "reward", "wall_time"]

    def __init__(self,
                 run_dir: str,
                 env,
                 rho_threshold: float = 0.99,
                 window: int = 1000,
                 snapshot_every: int = 250,
                 shadow_expert: bool = True,
                 eval_env=None,
                 eval_chronics: Iterable = (),
                 eval_every: int = 10000,
                 eval_max_steps: int = 2016,
                 verbose: bool = True):
        self.run_dir = os.path.abspath(run_dir)
        os.makedirs(self.run_dir, exist_ok=True)
        self.env = env
        self.rho_threshold = float(rho_threshold)
        self.window = int(window)
        self.snapshot_every = int(snapshot_every)
        self.shadow_expert = bool(shadow_expert)
        self.eval_env = eval_env
        self.eval_chronics = [str(c) for c in eval_chronics]
        self.eval_every = int(eval_every)
        self.eval_max_steps = int(eval_max_steps)
        self.verbose = bool(verbose)

        self._episodes = _CsvFile(os.path.join(self.run_dir, "episodes.csv"), self.EPISODE_COLUMNS)
        self._windows = _CsvFile(os.path.join(self.run_dir, "windows.csv"), self.WINDOW_COLUMNS)
        self._eval = _CsvFile(os.path.join(self.run_dir, "eval.csv"), self.EVAL_COLUMNS)
        self._decisions = open(os.path.join(self.run_dir, "decisions.jsonl"), "w")
        self._write_grid()

        self._t0 = time.time()
        self._win_eps = (None, None)
        self._episode = 0
        self._next_snapshot = 0
        self._pending = None
        self._reset_episode(0)
        self._reset_window()
        self._last_eval_step = None
        self._last_source = None
        self._last_update = None

    # ------------------------------------------------------------------ files
    def _write_grid(self):
        env = self.env
        layout = env.grid_layout or {}
        grid = {"env_name": os.path.basename(os.path.normpath(env.get_path_env())),
                "n_sub": int(env.n_sub), "n_line": int(env.n_line),
                "name_sub": [str(n) for n in env.name_sub],
                "name_line": [str(n) for n in env.name_line],
                "line_or_to_subid": [int(s) for s in env.line_or_to_subid],
                "line_ex_to_subid": [int(s) for s in env.line_ex_to_subid],
                "gen_to_subid": [int(s) for s in env.gen_to_subid],
                "load_to_subid": [int(s) for s in env.load_to_subid],
                "sub_layout": [list(map(float, layout[n])) if n in layout else None for n in env.name_sub]}
        with open(os.path.join(self.run_dir, "grid.json"), "w") as f:
            json.dump(grid, f, indent=1)

    def _wall(self):
        return round(time.time() - self._t0, 2)

    def _reset_episode(self, start_step):
        self._ep = {"start_step": start_step, "reward": 0., "length": 0,
                    "n_exploit": 0, "n_explore_random": 0, "n_explore_expert": 0}

    def _reset_window(self):
        self._win = {k: 0 for k in self.WINDOW_COLUMNS}
        self._win.update(loss=[], max_rho=[], expert_time=0., shadow_time=0., q_max=[], td_loss=[], margin_loss=[],
                         teacher_time=0.)

    # ------------------------------------------------------------------ training hooks
    def start(self, agent):
        """Before the first training step: reference "do nothing" evaluation and evaluation of the initial network."""
        if self.eval_env is not None and self.eval_chronics:
            rows = self._play(None)
            with open(os.path.join(self.run_dir, "eval_do_nothing.csv"), "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=self.EVAL_COLUMNS)
                writer.writeheader()
                for row in rows:
                    writer.writerow(row)
            if getattr(agent, "rules", None) is not None:
                rows = self._play("rules", rules=agent.rules)
                with open(os.path.join(self.run_dir, "eval_rules.csv"), "w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=self.EVAL_COLUMNS)
                    writer.writeheader()
                    for row in rows:
                        writer.writerow(row)
        self.maybe_eval(agent, 0, force=True)

    def before_step(self, agent, step, obs, decision, epsilon, epsilon2):
        """After the agent chose its action, before it is played. Prepares a snapshot when one is due (the expert
        can only simulate from the current observation, so the shadow zone must be computed now)."""
        source = decision.get("source", "exploit")
        rho = np.asarray(obs.rho, dtype=float)
        stressed = bool(rho.max() >= self.rho_threshold)
        expert = decision.get("expert")

        win = self._win
        self._last_source = source
        if decision.get("q_max") is not None:
            win["q_max"].append(float(decision["q_max"]))
        win[f"n_{source}"] += 1
        self._ep[f"n_{source}"] += 1
        win["max_rho"].append(float(rho.max()))
        win["n_stressed"] += int(stressed)
        win["n_overloaded"] += int(rho.max() > 1.)
        if expert is not None:
            win["expert_queries"] += 1
            win["expert_queries_with_actions"] += int(bool(expert.get("explore_ids", expert["action_ids"])))
            win["expert_overload"] += int(expert["rule"] == "overload")
            win["expert_preventive"] += int(expert["rule"] == "preventive")
            win["expert_errors"] += int(expert["error"] is not None)
            win["expert_time"] += float(expert["time"])

        reason = None
        if source == "explore_expert":
            reason = "expert"
        elif stressed and step >= self._next_snapshot:
            reason = "sample"
        if reason is None:
            self._pending = None
            return
        if reason == "sample":
            self._next_snapshot = step + self.snapshot_every

        zone_from, info = None, expert
        if expert is not None:
            zone_from = "query"
        elif self.shadow_expert and agent.deep_q is not None:
            info = agent.deep_q.get_expert_knowledge(self.env, obs)
            zone_from = "shadow"
            win["shadow_queries"] += 1
            win["shadow_time"] += float(info["time"])

        self._pending = {
            "step": int(step), "episode": self._episode, "t": int(obs.current_step),
            "chronic": self._chronic(), "reason": reason, "source": source,
            "rho": [round(float(r), 3) for r in rho], "line_status": [bool(s) for s in obs.line_status],
            "epsilon": round(float(epsilon), 5), "epsilon2": round(float(epsilon2), 5),
            "q_max": decision.get("q_max"), "q_chosen": decision.get("q_chosen"),
            "zone_from": zone_from,
            "zone": list(info["zone"]) if info else [],
            "zone_ranked": list(info.get("zone_ranked", [])) if info else [],
            "rule": info["rule"] if info else None,
            "ltc": list(info["ltc"]) if info else [],
            "expert_actions": [int(a) for a in info["action_ids"]] if info else [],
            "guide": getattr(agent._training_param, "expert_exploration", "actions"),
            "explore_candidates": len(info["explore_ids"]) if info and "explore_ids" in info else None,
            "expert_error": info["error"] if info else None,
            "_line_status": np.array(obs.line_status),
        }

    def after_step(self, agent, step, action_id, action, new_obs, reward, done, capped, info, loss, lr, cap):
        """After the action was played (``reward`` and ``done`` as returned by the environment, ``capped`` when the
        episode is stopped by the curriculum of the training)."""
        self._ep["reward"] += float(reward)
        self._ep["length"] += 1
        if loss is not None and np.isfinite(loss) and loss != 0.:
            self._win["loss"].append(float(loss))
        self._win["lr"] = lr
        self._win["cap"] = cap
        rules = getattr(agent, "last_rules", None) if getattr(agent, "rules", None) is not None else None
        if rules:
            label = rules.get("label", -1)
            # label of the rules (the label of the teacher of the unlabelled states is counted apart)
            rule_label = rules.get("rule_label", label)
            if rules.get("teacher") and rule_label < 0:
                self._win["n_unlabelled"] += 1
                self._win["n_explore_unlabelled"] += int(self._last_source != "exploit")
            teacher = rules.get("unlabelled_teacher")
            if teacher is not None:
                self._win["teacher_queries"] += 1
                self._win["teacher_simulations"] += int(teacher["simulations"])
                self._win["teacher_lookahead_steps"] += int(teacher.get("lookahead_steps", 0))
                self._win["teacher_time"] += float(teacher["time"])
                if label >= 0:
                    self._win["n_teacher_labelled"] += 1
                    if self._last_source == "exploit":
                        self._win["n_exploit_teacher"] += 1
                        self._win["n_teacher_agree"] += int(int(action_id) == label)
            if rule_label >= 0:
                label = rule_label
                self._win["n_labelled"] += 1
                self._win["n_label_revert"] += int(rules.get("label_kind") == "revert")
                if self._last_source == "exploit":
                    self._win["n_exploit_labelled"] += 1
                    self._win["n_rule_agree"] += int(int(action_id) == label)
                if rules.get("label_kind") == "revert_danger":
                    self._win["n_label_danger"] += 1
                    if self._last_source == "exploit":
                        self._win["n_exploit_danger"] += 1
                        self._win["n_danger_agree"] += int(int(action_id) == label)
            self._win["n_reconnect"] += int(bool(rules.get("reconnected")))
        stats = getattr(agent.deep_q, "last_train_stats", None) if agent.deep_q is not None else None
        if stats and stats.get("update") != self._last_update:
            self._last_update = stats.get("update")
            self._win["td_loss"].append(stats["td_loss"])
            self._win["margin_loss"].append(stats["margin_loss"])

        if self._pending is not None:
            snap = self._pending
            line_status = snap.pop("_line_status")
            subs, lines = action_impact(action, self.env, line_status)
            snap.update(action_id=int(action_id), action_subs=subs, action_lines=lines,
                        in_zone=bool(set(subs) & set(snap["zone"])) if subs and snap["zone"] else None,
                        distance=zone_distance(self.env, line_status, subs, snap["zone"]),
                        rho_after_max=None if done else round(float(np.max(new_obs.rho)), 3),
                        reward=round(float(reward), 4), done=bool(done))
            if rules:
                snap.update(rule_label=int(rules.get("label", -1)), rule_kind=rules.get("label_kind"),
                            reconnected=bool(rules.get("reconnected")))
            self._decisions.write(json.dumps(snap) + "\n")
            self._decisions.flush()
            self._pending = None

        if done or capped:
            end = "cap" if capped and not done else ("game_over" if info.get("exception") else "end_of_data")
            self._episodes.write({**self._ep, "episode": self._episode, "end_step": int(step), "end": end,
                                  "cap": cap, "chronic": self._chronic(),
                                  "epsilon": self._win_eps[0], "epsilon2": self._win_eps[1],
                                  "reward": round(self._ep["reward"], 3), "wall_time": self._wall()})
            self._win["episodes_ended"] += 1
            self._episode += 1
            self._reset_episode(step + 1)

        if (step + 1) % self.window == 0:
            self._flush_window(step)
        self.maybe_eval(agent, step + 1)

    def set_epsilons(self, epsilon, epsilon2):
        self._win_eps = (round(float(epsilon), 6), round(float(epsilon2), 6))

    def _flush_window(self, step):
        win = self._win
        row = {k: win.get(k) for k in self.WINDOW_COLUMNS}
        row.update(step=int(step + 1), wall_time=self._wall(),
                   epsilon=self._win_eps[0], epsilon2=self._win_eps[1],
                   lr=None if win["lr"] is None else float(win["lr"]),
                   loss=round(float(np.mean(win["loss"])), 6) if win["loss"] else None,
                   mean_max_rho=round(float(np.mean(win["max_rho"])), 4) if win["max_rho"] else None,
                   q_max_mean=round(float(np.mean(win["q_max"])), 4) if win["q_max"] else None,
                   td_loss=round(float(np.mean(win["td_loss"])), 6) if win["td_loss"] else None,
                   margin_loss=round(float(np.mean(win["margin_loss"])), 6) if win["margin_loss"] else None,
                   expert_time=round(win["expert_time"], 3), shadow_time=round(win["shadow_time"], 3),
                   teacher_time=round(win["teacher_time"], 3))
        self._windows.write(row)
        if self.verbose:
            teacher = (f" | teacher {row['teacher_queries']:>4d} ({row['teacher_time']:.0f}s)"
                       if row["teacher_queries"] else "")
            print(f"step {row['step']:>8d} | {row['wall_time']:>8.0f}s | eps {row['epsilon']:.4f} eps2 {row['epsilon2']:.3f}"
                  f" | explore random {row['n_explore_random']:>4d} expert {row['n_explore_expert']:>4d}"
                  f" | expert queries {row['expert_queries']:>4d} ({row['expert_time']:.0f}s){teacher}"
                  f" | episodes {row['episodes_ended']:>4d} cap {row['cap']}", flush=True)
        self._reset_window()

    def _chronic(self):
        try:
            return os.path.basename(os.path.normpath(self.env.chronics_handler.get_id()))
        except Exception:
            return None

    # ------------------------------------------------------------------ evaluation
    def maybe_eval(self, agent, step, force=False):
        if self.eval_env is None or not self.eval_chronics:
            return
        if not force and (self.eval_every <= 0 or step % self.eval_every != 0 or step == self._last_eval_step):
            return
        self._last_eval_step = step
        rows = self._play(agent)
        for row in rows:
            row["step"] = int(step)
            self._eval.write(row)
        if self.verbose:
            print(f"eval at step {step}: survived {np.mean([r['survived'] for r in rows]):.0f} steps on average"
                  f" over {len(rows)} scenarios", flush=True)

    def _play(self, agent, rules=None):
        """Play the greedy policy of ``agent`` (do nothing if None, the rules alone if ``"rules"``) on the evaluation
        scenarios. The greedy policy reconnects the lines if the agent trains with this rule."""
        env = self.eval_env
        if agent is not None and agent != "rules":
            tp = agent._training_param
            if getattr(agent, "rules", None) is not None and getattr(tp, "reconnect", 0):
                rules = agent.rules
        rows = []
        rng_state = np.random.get_state()
        for chronic in self.eval_chronics:
            start = time.time()
            env.set_id(chronic)
            env.seed(0)
            obs = env.reset()
            survived, total = 0, 0.
            while survived < self.eval_max_steps:
                if agent is None:
                    action = env.action_space({})
                elif agent == "rules":
                    action = rules.policy(obs)
                else:
                    state = np.asarray(agent.convert_obs(obs), dtype=np.float32).reshape(1, -1)
                    q_values = np.asarray(agent.deep_q._model.predict_on_batch(state))
                    action = agent.action_space.convert_act(int(np.argmax(q_values[0])))
                    if rules is not None:
                        action = rules.with_reconnection(obs, action)[0]
                obs, reward, done, _ = env.step(action)
                if done:
                    break
                survived += 1
                total += float(reward)
            rows.append({"step": 0, "chronic": chronic, "survived": survived, "max_steps": self.eval_max_steps,
                         "reward": round(total, 3), "wall_time": round(time.time() - start, 2)})
        np.random.set_state(rng_state)
        return rows

    def close(self, step):
        if self._win["n_exploit"] + self._win["n_explore_random"] + self._win["n_explore_expert"] > 0:
            self._flush_window(step - 1)
        for f in (self._episodes, self._windows, self._eval):
            f.close()
        self._decisions.close()
