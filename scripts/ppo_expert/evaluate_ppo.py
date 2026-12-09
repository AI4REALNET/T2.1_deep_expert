"""Evaluate trained PPO agents (train_ppo.py) on scenarios none of them played in training.

Each run is played in several modes, on the scenarios kept unseen by its training (``unseen_chronics`` of
``run.json``), with several seeds of the opponent:

- ``own``: its training loop, greedy (``raw``: a decision at every step without heuristic; the other variants:
  the heuristics they trained with, the policy in danger);
- ``danger``: the heuristics of ExpertAgentRL (reconnection, return to the reference topology), the greedy policy
  in danger (for ``raw``: the network asked in states it was not trained on);
- ``topk``: the inference of ExpertAgentRL without its optimisation module: the same heuristics, and in danger the
  ``--top_k`` actions the policy prefers are simulated, the one of lowest maximum rho is played if it lowers it,
  else do nothing.

The gap between ``own`` and ``topk`` shows what the simulation at inference still adds to the policy: if it is
small, the policy has learned what the simulation was doing for it. References (first run of the study): do
nothing, and the heuristics alone (do nothing in danger).

Written in each run folder: ``eval_unseen_<mode>.csv``; in the first one ``eval_unseen_do_nothing.csv`` and
``eval_unseen_heuristics.csv``; summary in ``<study>_eval_unseen.csv`` next to the runs. Example::

    python scripts/ppo_expert/evaluate_ppo.py --study ppo --jobs 6
"""
import os
import sys
import csv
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
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

DEFAULT_ENV = "ai4realnet_small"
NAME = "PPOExpert"
MODES = ("own", "danger", "topk")
COLUMNS = ["chronic", "seed", "survived", "max_steps", "reward", "decisions", "n_actions", "actions", "expert_slot"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--study", required=True)
    p.add_argument("--runs", default=None, help="only these runs (comma separated)")
    p.add_argument("--env_name", default=DEFAULT_ENV)
    p.add_argument("--runs_dir", default=None, help="default: local_data/<env_name>/PPOExpert")
    p.add_argument("--modes", default="own,topk", help=f"comma separated, among {', '.join(MODES)}")
    p.add_argument("--top_k", type=int, default=20)
    p.add_argument("--scenarios", default=None, help="these scenarios instead of the unseen ones of the runs")
    p.add_argument("--seeds", default="0,1,2", help="seeds of the opponent, each scenario is played with each")
    p.add_argument("--max_steps", type=int, default=2016)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--no_references", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args(argv)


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


def play(task):
    """Play one policy (a run in a mode, or a reference) on the scenarios and seeds; writes its csv"""
    kind, mode, run, scenarios, seeds, max_steps, top_k, out_path = task
    import numpy as np
    import torch
    torch.set_num_threads(1)
    os.makedirs(os.path.join(run["dir"], "work"), exist_ok=True)
    os.chdir(os.path.join(run["dir"], "work"))
    from scripts.ppo_expert.train_ppo import make_env
    from ExpertAgent.PPOExpert import DangerEnv, HEURISTICS, load_actions

    env = make_env(run["env_name"], 0)
    cfg, args = run["config"], run["args"]
    actions = load_actions(env.action_space, os.path.join(run["dir"], "model", "actions.npz"))
    expert = None
    if kind == "run" and cfg["expert_slots"]:
        from ExpertAgent.PPOExpert.expert import ExpertProposer
        expert = ExpertProposer(env)
    if kind == "do_nothing" or (kind == "run" and mode == "own"):
        fixed, every_step = (() if kind == "do_nothing" else cfg["fixed"]), (kind == "do_nothing" or cfg["every_step"])
    else:
        fixed, every_step = HEURISTICS, False
    denv = DangerEnv(env, actions, obs_attrs=args["obs_attrs"].split(","), rho_danger=args["rho_danger"],
                     rho_safe=args["rho_safe"], rho_reference=args["rho_reference"], fixed=fixed,
                     every_step=every_step, expert=expert, expert_slots=cfg["expert_slots"] if expert else 0)
    if kind == "run":
        from stable_baselines3 import PPO
        model = PPO.load(os.path.join(run["dir"], "model", "ppo"), device="cpu")

        def logits_of(gym_obs):
            with torch.no_grad():
                obs_t = torch.as_tensor(gym_obs).reshape(1, -1)
                return model.policy.get_distribution(obs_t).distribution.logits[0].numpy()

        if mode in ("own", "danger"):
            def policy(gym_obs, obs):
                return int(np.argmax(logits_of(gym_obs)))
        else:
            def policy(gym_obs, obs):
                # top-k simulation of ExpertAgentRL: the best of the k preferred actions if it lowers the max rho
                best, best_rho = -1, float(np.max(obs.rho))
                for action_id in np.argsort(-logits_of(gym_obs))[:top_k]:
                    action = denv.decode(obs, int(action_id))
                    rho = denv._sim_max_rho(obs, action)
                    if rho < best_rho:
                        best, best_rho = int(action_id), rho
                return best
    else:
        def policy(gym_obs, obs):
            return -1

    rows = []
    for chronic in scenarios:
        for seed in seeds:
            res = denv.run_episode(chronic, policy, seed=seed, max_steps=max_steps)
            rows.append({"chronic": chronic, "seed": seed, "survived": res["survived"], "max_steps": max_steps,
                         "reward": res["reward"], "decisions": res["decisions"],
                         "n_actions": sum(res["actions"].values()), "actions": json.dumps(res["actions"]),
                         "expert_slot": res["expert_slot"]})
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def read_rows(path, scenarios, seeds, max_steps):
    if not os.path.exists(path):
        return None
    rows = list(csv.DictReader(open(path)))
    expected = [(c, str(s)) for c in scenarios for s in seeds]
    if [(r["chronic"], r["seed"]) for r in rows] != expected or any(int(r["max_steps"]) != max_steps for r in rows):
        return None
    return rows


def main(argv=None):
    args = parse_args(argv)
    from ExpertAgent.utils.local_data import get_local_data_dir
    root = args.runs_dir or os.path.join(get_local_data_dir(create=False), args.env_name, NAME)
    runs = runs_of_study(root, args.study, None if args.runs is None else set(args.runs.split(",")))
    if not runs:
        raise SystemExit(f"error: no finished run of the study {args.study!r} in {root}")
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    if set(modes) - set(MODES):
        raise SystemExit(f"error: modes among {MODES}")
    first = runs[sorted(runs)[0]]
    if args.scenarios:
        scenarios = [c.strip() for c in args.scenarios.split(",") if c.strip()]
    else:
        scenarios = list(first["unseen_chronics"])
        if any(list(r["unseen_chronics"]) != scenarios for r in runs.values()):
            raise SystemExit("error: the runs do not share their unseen scenarios, give --scenarios")
    seeds = [int(s) for s in args.seeds.split(",")]
    print(f"{len(runs)} runs of {args.study!r}, modes {modes}, {len(scenarios)} scenarios x {len(seeds)} seeds",
          flush=True)

    jobs = {}
    for name, run in runs.items():
        for mode in modes:
            jobs[(name, mode)] = ("run", mode, run, os.path.join(run["dir"], f"eval_unseen_{mode}.csv"))
    references = [] if args.no_references else ["do_nothing", "heuristics"]
    for ref in references:
        jobs[(ref, None)] = (ref, None, first, os.path.join(first["dir"], f"eval_unseen_{ref}.csv"))
    tasks = [(kind, mode, run, scenarios, seeds, args.max_steps, args.top_k, path)
             for (kind, mode, run, path) in jobs.values()
             if args.overwrite or read_rows(path, scenarios, seeds, args.max_steps) is None]
    print(f"{len(tasks)} policies to play ({len(jobs) - len(tasks)} already evaluated)", flush=True)
    if tasks:
        if args.jobs > 1:
            with mp.get_context("spawn").Pool(min(args.jobs, len(tasks))) as pool:
                for path in pool.imap_unordered(play, tasks):
                    print(f"  done: {path}", flush=True)
        else:
            for task in tasks:
                print(f"  done: {play(task)}", flush=True)

    results = {key: read_rows(job[3], scenarios, seeds, args.max_steps) for key, job in jobs.items()}
    dn = {(r["chronic"], r["seed"]): int(r["survived"]) for r in results.get(("do_nothing", None)) or []}
    lines = []

    def line(label, rows, extra=None):
        survived = [int(r["survived"]) for r in rows]
        actions = collections.Counter()
        for r in rows:
            actions.update({int(k): v for k, v in json.loads(r.get("actions") or "{}").items()})
        key = lambda r: (r["chronic"], r["seed"])
        lines.append(dict({"policy": label, "episodes": len(rows), "mean_survived": round(statistics.mean(survived), 1),
                           "full": sum(s >= args.max_steps for s in survived),
                           "better_than_do_nothing": sum(int(r["survived"]) > dn[key(r)] for r in rows) if dn else "",
                           "worse_than_do_nothing": sum(int(r["survived"]) < dn[key(r)] for r in rows) if dn else "",
                           "decisions": sum(int(r["decisions"]) for r in rows),
                           "distinct_actions": len(actions),
                           "top_actions": " ".join(f"{a}:{n}" for a, n in actions.most_common(4)),
                           "expert_slot": sum(int(r.get("expert_slot") or 0) for r in rows)}, **(extra or {})))

    for ref in references:
        line(ref, results[(ref, None)])
    by_variant = collections.defaultdict(list)
    for name, run in runs.items():
        by_variant[run["variant"]].append(name)
    for variant in sorted(by_variant):
        for mode in modes:
            names = sorted(by_variant[variant])
            for name in names:
                line(f"{name} [{mode}]", results[(name, mode)])
            means = [statistics.mean(int(r["survived"]) for r in results[(n, mode)]) for n in names]
            lines.append({"policy": f"{variant} [{mode}] (mean of {len(names)} seeds)",
                          "mean_survived": round(statistics.mean(means), 1),
                          "spread": f" ± {statistics.pstdev(means):.0f}" if len(means) > 1 else ""})
    out = os.path.join(root, f"{args.study}_eval_unseen.csv")
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for l in lines for k in l)))
        writer.writeheader()
        writer.writerows(lines)
    print(f"\nmean steps survived over {len(scenarios)} unseen scenarios x {len(seeds)} opponent seeds "
          f"(out of {args.max_steps}); 'better/worse' compare each episode with do nothing")
    for l in lines:
        extra = (f" full {l['full']:>2}  better/worse {l['better_than_do_nothing']}/{l['worse_than_do_nothing']}"
                 f"  decisions {l['decisions']}  actions {l['distinct_actions']} [{l['top_actions']}]"
                 + (f"  expert outputs {l['expert_slot']}" if l["expert_slot"] else "")) if "full" in l else ""
        print(f"  {l['policy']:44s} {l['mean_survived']:7.1f}{l.get('spread', '')}{extra}")
    print(f"summary written in {out}")


if __name__ == "__main__":
    main()
