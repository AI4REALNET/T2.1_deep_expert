"""Evaluate trained DeepQExpert agents on scenarios that none of them saw in training.

The greedy policy of each run of a study (the action of highest Q-value, plus the reconnection of the lines if the
run trained with this rule) plays ``--n_scenarios`` scenarios of the environment that are neither training scenarios
nor evaluation scenarios of these runs (evenly spread among them), as well as two references: do nothing and the rules
alone (reconnection, back to the reference topology). Example::

    python ExpertAgent/DeepQExpert/evaluate_unseen.py --study safe --jobs 4

Written in each run folder: ``eval_unseen.csv`` (one row per scenario: steps survived, reward, number of actions that
are not do nothing and which ones); in the first run folder of the study: ``eval_unseen_do_nothing.csv`` and
``eval_unseen_rules.csv``. A summary per variant is printed (and written in ``<study>_eval_unseen.csv`` in the folder
of the runs). An existing ``eval_unseen.csv`` with the same scenarios is reused (``--overwrite`` to play again).

The expert knowledge is meant to be learned in training, so the policy evaluated is the network alone. With
``--with_revert_danger``, each run is also played with the "revert in danger" rule applied at play time (when do
nothing leaves the grid in danger, a substation is put back in its reference topology if it lowers the maximum rho,
see ``revert_danger`` in :class:`ExpertAgent.DeepQExpert.rules.GridRules`), written in
``eval_unseen_revert_danger.csv``, with the rules alone plus this rule as a reference
(``eval_unseen_rules_danger.csv``). The gap between the network alone and the network plus the rule shows how much
of the rule the network did not learn.
"""
import os
import re
import csv
import sys
import json
import glob
import argparse
import collections
import statistics
import warnings
import multiprocessing as mp

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
# the repository, for the processes of --jobs too (they import this module again)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

DEFAULT_ENV = "l2rpn_case14_sandbox"
NAME = "DeepQExpert"
COLUMNS = ["chronic", "survived", "max_steps", "reward", "n_actions", "actions", "n_rule_overrides"]
CONVERTER = {"set_line_status": False, "change_line_status": False, "change_bus_vect": False, "set_topo_vect": True,
             "redispatch": False, "curtail": False, "storage": False}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--study", required=True, help="the runs <study>_<variant>_s<seed> are evaluated")
    parser.add_argument("--runs", default=None, help="only these runs (comma separated names)")
    parser.add_argument("--env_name", default=DEFAULT_ENV)
    parser.add_argument("--runs_dir", default=None,
                        help="default: local_data/<env_name>/DeepQExpert (see EXPERTAGENT_LOCAL_DATA)")
    parser.add_argument("--data_dir", default=None, help="folder of the grid2op environments (default: grid2op's)")
    parser.add_argument("--n_scenarios", type=int, default=50)
    parser.add_argument("--scenarios", default=None, help="these scenarios instead (comma separated)")
    parser.add_argument("--max_steps", type=int, default=2016, help="steps per scenario (default: 1 week)")
    parser.add_argument("--jobs", type=int, default=1, help="number of processes")
    parser.add_argument("--no_references", action="store_true", help="do not play do nothing and the rules alone")
    parser.add_argument("--with_revert_danger", action="store_true",
                        help="also play each run with the 'revert in danger' rule applied at play time (diagnostic: "
                             "what the network did not learn of this rule)")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def runs_of_study(root, study, names=None):
    runs = {}
    for path in sorted(glob.glob(os.path.join(root, f"{study}_*", "run.json"))):
        info = json.load(open(path))
        if info.get("study") != study or info.get("status") != "finished":
            continue
        if names is not None and info["run_name"] not in names:
            continue
        runs[info["run_name"]] = dict(info, dir=os.path.dirname(path))
    return runs


def as_list(value):
    """train_chronics / eval_chronics of run.json (a list, or its string if it was written as one)"""
    if isinstance(value, str):
        return re.findall(r"\d+", value) if value.startswith("[") else [value]
    return list(value or [])


def unseen_scenarios(env_path, runs, n):
    seen = set()
    for run in runs.values():
        seen.update(as_list(run.get("train_chronics")))
        seen.update(as_list(run.get("eval_chronics")))
        pattern = run.get("train_filter")
        if pattern:
            seen.update(c for c in os.listdir(os.path.join(env_path, "chronics")) if re.match(pattern, c))
    candidates = sorted(c for c in os.listdir(os.path.join(env_path, "chronics")) if c not in seen)
    if n >= len(candidates):
        return candidates
    return [candidates[round(i * (len(candidates) - 1) / (n - 1))] for i in range(n)] if n > 1 else candidates[:1]


def make_env(env_path, reward):
    import grid2op
    from grid2op.Parameters import Parameters
    from ExpertAgent.DeepQExpert.rewards import REWARDS
    try:
        from lightsim2grid import LightSimBackend as Backend
    except ImportError:
        from grid2op.Backend import PandaPowerBackend as Backend
    param = Parameters()
    param.NB_TIMESTEP_COOLDOWN_SUB = 2
    param.NB_TIMESTEP_COOLDOWN_LINE = 2
    return grid2op.make(env_path, param=param, reward_class=REWARDS.get(reward, REWARDS["l2rpn"]), backend=Backend())


def play(task):
    """Play one policy on the scenarios: a run ("run", or "run_danger" with the revert in danger rule at play
    time), or "do_nothing" / "rules" / "rules_danger" with the rules of ``run``"""
    policy, run, env_path, scenarios, max_steps, out_path = task
    import numpy as np
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    from grid2op.Converter import IdToAct
    from ExpertAgent.DeepQExpert.deepQExpert import DeepQExpert
    from ExpertAgent.DeepQExpert.DeepQ_NNParam import DeepQ_NNParam
    from ExpertAgent.DeepQExpert.rules import GridRules
    from ExpertAgent.DeepQExpert.trainingParam import TrainingParamCustom

    env = make_env(env_path, run.get("reward"))
    tp = TrainingParamCustom.from_json(os.path.join(run["dir"], "model", NAME, "training_params.json"))
    agent = None
    if policy in ("run", "run_danger"):
        archi = run["nn_architecture"]
        nn_archi = DeepQ_NNParam(observation_size=archi["observation_size"], sizes=archi["sizes"],
                                 activs=archi["activs"], list_attr_obs=archi["list_attr_obs"],
                                 action_size=archi["action_size"])
        agent = DeepQExpert(action_space=env.action_space, nn_archi=nn_archi, name=NAME, istraining=False,
                            verbose=False, all_actions=None, **CONVERTER)
        agent.load(os.path.join(run["dir"], "model"))
        agent.init_obs_extraction(env.observation_space)
        all_actions = agent.action_space.all_actions
    else:
        converter = IdToAct(env.action_space)
        converter.init_converter(**CONVERTER)
        all_actions = converter.all_actions
    danger = policy in ("run_danger", "rules_danger")
    rules = GridRules(env.action_space, all_actions, tp.rule_rho_safe, tp.rule_rho_danger, revert_danger=danger)
    reconnect = policy in ("rules", "rules_danger") or (policy in ("run", "run_danger") and bool(tp.reconnect))

    rows = []
    for chronic in scenarios:
        env.set_id(chronic)
        env.seed(0)
        obs = env.reset()
        survived, total, actions, overrides = 0, 0., collections.Counter(), 0
        while survived < max_steps:
            if policy == "do_nothing":
                action = env.action_space({})
            elif policy in ("rules", "rules_danger"):
                action = rules.policy(obs)
            else:
                state = np.asarray(agent.convert_obs(obs), dtype=np.float32).reshape(1, -1)
                action_id = int(np.argmax(np.asarray(agent.deep_q._model.predict_on_batch(state))[0]))
                if danger:
                    label, kind = rules.teacher(obs)
                    if kind == "revert_danger" and label != action_id:
                        action_id = label
                        overrides += 1
                if action_id != rules.do_nothing_id:
                    actions[action_id] += 1
                action = agent.action_space.convert_act(action_id)
                if reconnect:
                    action = rules.with_reconnection(obs, action)[0]
            obs, reward, done, _ = env.step(action)
            if done:
                break
            survived += 1
            total += float(reward)
        rows.append({"chronic": chronic, "survived": survived, "max_steps": max_steps, "reward": round(total, 3),
                     "n_actions": sum(actions.values()), "actions": json.dumps(dict(sorted(actions.items()))),
                     "n_rule_overrides": overrides})
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def read_rows(path, scenarios, max_steps):
    """The rows of ``path`` if it has exactly these scenarios and steps, else None"""
    if not os.path.exists(path):
        return None
    rows = list(csv.DictReader(open(path)))
    if [r["chronic"] for r in rows] != list(scenarios) or any(int(r["max_steps"]) != max_steps for r in rows):
        return None
    return rows


def summary(runs, results, references, max_steps, results_danger=None):
    dn = {r["chronic"]: int(r["survived"]) for r in references.get("do_nothing", [])}
    by_variant = collections.defaultdict(list)
    for name, run in runs.items():
        by_variant[run["variant"]].append(name)
    lines = []

    def line(label, rows, seeds=None):
        survived = [int(r["survived"]) for r in rows]
        actions = collections.Counter()
        for r in rows:
            actions.update({int(k): v for k, v in json.loads(r.get("actions") or "{}").items()})
        better = sum(int(r["survived"]) > dn[r["chronic"]] for r in rows) if dn else None
        worse = sum(int(r["survived"]) < dn[r["chronic"]] for r in rows) if dn else None
        lines.append({"policy": label, "seeds": seeds or "", "scenarios": len(rows),
                      "mean_survived": round(statistics.mean(survived), 1),
                      "full": sum(s >= max_steps for s in survived),
                      "better_than_do_nothing": better, "worse_than_do_nothing": worse,
                      "distinct_actions": len(actions),
                      "top_actions": " ".join(f"{a}:{n}" for a, n in actions.most_common(4)),
                      "rule_overrides": sum(int(r.get("n_rule_overrides") or 0) for r in rows)})

    def mean_line(label, res, names):
        means = [statistics.mean(int(r["survived"]) for r in res[n]) for n in names]
        spread = f" ± {statistics.pstdev(means):.0f}" if len(means) > 1 else ""
        lines.append({"policy": f"{label} (mean of {len(means)} seeds)", "seeds": "", "scenarios": len(res[names[0]]),
                      "mean_survived": round(statistics.mean(means), 1), "full": "", "spread": spread})

    for label in ("do_nothing", "rules", "rules_danger"):
        if label in references:
            line(label, references[label])
    for variant in sorted(by_variant):
        names = sorted(by_variant[variant])
        for name in names:
            line(name, results[name], seeds=str(runs[name]["seed"]))
        mean_line(variant, results, names)
        if results_danger:
            for name in names:
                line(f"{name} + rule", results_danger[name], seeds=str(runs[name]["seed"]))
            mean_line(f"{variant} + revert rule", results_danger, names)
    return lines


def main(argv=None):
    args = parse_args(argv)
    import grid2op
    from ExpertAgent.utils.local_data import get_local_data_dir

    root = args.runs_dir or os.path.join(get_local_data_dir(create=False), args.env_name, NAME)
    runs = runs_of_study(root, args.study, None if args.runs is None else set(args.runs.split(",")))
    if not runs:
        raise SystemExit(f"error: no finished run of the study {args.study!r} in {root}")
    data_dir = args.data_dir or grid2op.get_current_local_dir()
    env_path = os.path.join(os.path.abspath(os.path.expanduser(data_dir)), args.env_name)
    if args.scenarios:
        scenarios = [c.strip() for c in args.scenarios.split(",") if c.strip()]
    else:
        scenarios = unseen_scenarios(env_path, runs, args.n_scenarios)
    print(f"{len(runs)} runs of {args.study!r}, {len(scenarios)} scenarios: {', '.join(scenarios)}", flush=True)

    first = runs[sorted(runs)[0]]
    jobs = {name: ("run", run, os.path.join(run["dir"], "eval_unseen.csv")) for name, run in runs.items()}
    if args.with_revert_danger:
        jobs.update({f"{name}+danger": ("run_danger", run, os.path.join(run["dir"], "eval_unseen_revert_danger.csv"))
                     for name, run in runs.items()})
    ref_labels = ("do_nothing", "rules") + (("rules_danger",) if args.with_revert_danger else ())
    if not args.no_references:
        for label in ref_labels:
            jobs[label] = (label, first, os.path.join(first["dir"], f"eval_unseen_{label}.csv"))
    tasks = [(policy, run, env_path, scenarios, args.max_steps, path) for name, (policy, run, path) in jobs.items()
             if args.overwrite or read_rows(path, scenarios, args.max_steps) is None]
    print(f"{len(tasks)} policies to play ({len(jobs) - len(tasks)} already evaluated)", flush=True)
    if tasks:
        if args.jobs > 1:
            with mp.get_context("spawn").Pool(min(args.jobs, len(tasks))) as pool:
                for path in pool.imap_unordered(play, tasks):
                    print(f"  done: {path}", flush=True)
        else:
            for task in tasks:
                print(f"  done: {play(task)}", flush=True)

    results = {name: read_rows(jobs[name][2], scenarios, args.max_steps) for name in runs}
    results_danger = {name: read_rows(jobs[f"{name}+danger"][2], scenarios, args.max_steps)
                      for name in runs} if args.with_revert_danger else None
    references = {label: read_rows(jobs[label][2], scenarios, args.max_steps)
                  for label in ref_labels if label in jobs}
    lines = summary(runs, results, references, args.max_steps, results_danger)
    out = os.path.join(root, f"{args.study}_eval_unseen.csv")
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for line in lines for k in line)))
        writer.writeheader()
        writer.writerows(lines)
    print(f"\nmean steps survived over {len(scenarios)} unseen scenarios (out of {args.max_steps}); "
          f"'better/worse' compare each scenario with do nothing")
    for line in lines:
        extra = (f" full {line['full']:>2}  better/worse {line['better_than_do_nothing']}/"
                 f"{line['worse_than_do_nothing']}  actions {line['distinct_actions']} [{line['top_actions']}]"
                 + (f"  rule overrides {line['rule_overrides']}" if line.get("rule_overrides") else "")
                 if "distinct_actions" in line and line.get("better_than_do_nothing") is not None else "")
        print(f"  {line['policy']:36s} {line['mean_survived']:7.1f}{line.get('spread', '')}{extra}")
    print(f"summary written in {out}")


if __name__ == "__main__":
    main()
