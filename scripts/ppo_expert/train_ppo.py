"""Train the PPO agent of ExpertAgentRL in the loop of its heuristics, with the expert knowledge given in training.

Variants (see README.md):

- ``raw``: the training of ``ExpertAgentRL`` (``main_expert_rl_train.py``): a decision at every step, no heuristic,
  the 603 actions of ``whole_action_space.npz``, reward ``MaxRhoReward`` per step;
- ``danger``: the heuristics of the inference play every step they decide (reconnection, return to the reference
  topology), the policy is asked only in danger, with do nothing added to the actions;
- ``taught``: ``danger`` plus a teacher that labels the decision states the agent visits, imitated after each PPO
  update (the expert knowledge enters the training, not only the inference);
- ``expert``: ``taught`` plus outputs that play the actions the expert system proposes for the current state,
  queried online (actions outside the 603).

The run goes to ``local_data/<env>/PPOExpert/<study>_<variant>_s<seed>/``: ``run.json``, ``eval.csv`` (greedy policy
on the evaluation scenarios every ``--eval_every`` decisions), ``eval_heuristics.csv`` and
``eval_do_nothing.csv`` (references), ``windows.csv`` (one row per PPO update: decisions, steps, teacher labels,
agreement, expert queries...), ``episodes.csv``, ``progress.csv`` (logger of stable-baselines3), ``model/``, and for
the replay of the dashboard ``grid.json`` and ``decisions.jsonl`` (a decision every ``--snapshot_every``, and every
decision that plays an expert output).

Example::

    python scripts/ppo_expert/train_ppo.py --variant taught --seed 0 --timesteps 100000 --study ppo
"""
import os
import sys
import csv
import json
import time
import socket
import argparse
import platform
import subprocess
import warnings
import datetime

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

DEFAULT_ENV = "ai4realnet_small"
NAME = "PPOExpert"
VARIANTS = ("raw", "danger", "taught", "expert")
EVAL_COLUMNS = ["step", "chronic", "survived", "max_steps", "reward", "decisions", "n_actions", "actions",
                "expert_slot", "wall_time"]
WINDOW_COLUMNS = ["step", "wall_time", "env_steps", "decisions", "episodes", "mean_episode_steps", "game_overs",
                  "auto_recover_safe", "auto_recover_danger", "teacher_queries", "teacher_labels",
                  "label_topology", "label_reference", "label_do_nothing", "label_expert", "greedy_agree_rate",
                  "teacher_simulations",
                  "imitation_loss", "imitation_agree", "imitation_weight", "expert_slot", "expert_slot_empty",
                  "expert_queries", "expert_time"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--variant", choices=VARIANTS, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--study", default="ppo")
    p.add_argument("--run_name", default=None, help="default: <study>_<variant>_s<seed>")
    p.add_argument("--env_name", default=DEFAULT_ENV)
    p.add_argument("--timesteps", type=int, default=100_000,
                   help="PPO steps, i.e. decisions of the policy (every env step for raw, the danger states else)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--threads", type=int, default=None)

    s = p.add_argument_group("scenarios")
    s.add_argument("--n_eval", type=int, default=10, help="evaluation scenarios (followed during the training)")
    s.add_argument("--n_unseen", type=int, default=10, help="scenarios kept for evaluate_ppo.py, never played")
    s.add_argument("--max_steps", type=int, default=2016, help="steps per episode (1 week)")

    a = p.add_argument_group("actions and heuristics")
    a.add_argument("--actions", default=None, help="npz of action vectors (default: whole_action_space.npz)")
    a.add_argument("--no_radial_actions", action="store_true",
                   help="remove the actions that leave a generator or a load on a bus fed by a single line")
    a.add_argument("--learn_recovery", action="store_true",
                   help="the return to the reference topology is not a fixed heuristic any more: the reference "
                        "actions are added to the actions and the policy is asked in the safe states out of the "
                        "reference topology too (labelled by the teacher in taught / expert)")
    a.add_argument("--rho_danger", type=float, default=0.99)
    a.add_argument("--rho_safe", type=float, default=0.9)
    a.add_argument("--rho_reference", type=float, default=0.8)
    a.add_argument("--expert_slots", type=int, default=3, help="expert variant: number of expert outputs")
    a.add_argument("--expert_prior", type=float, default=0.2,
                   help="expert variant: initial probability of the expert outputs together (else a new policy "
                        "picks one of them about 0.5%% of the time and never learns their value)")
    a.add_argument("--reward_scale", type=float, default=0.01)

    t = p.add_argument_group("teacher (taught and expert)")
    t.add_argument("--teacher", choices=("topk", "all"), default="topk")
    t.add_argument("--teacher_top_k", type=int, default=20)
    t.add_argument("--teacher_random", type=int, default=20)
    t.add_argument("--teacher_no_radial", action=argparse.BooleanOptionalAction, default=True,
                   help="the teacher never labels a radial action (default: on)")
    t.add_argument("--teacher_expert_rate", type=float, default=0.1,
                   help="expert variant: share of the danger states where the teacher also queries the expert "
                        "and can label an expert output (about 3 s per query on ai4realnet_small)")
    t.add_argument("--imitation_weight", type=float, default=1.)
    t.add_argument("--imitation_decay", type=float, default=1.,
                   help="the weight is multiplied by this value after each PPO update")
    t.add_argument("--imitation_batches", type=int, default=20)
    t.add_argument("--pretrain_labels", type=int, default=0,
                   help="labels collected by following the teacher before the PPO training, then imitated")
    t.add_argument("--pretrain_epochs", type=int, default=20)

    o = p.add_argument_group("PPO")
    # agentRL uses 1e-3 and 800,1000,1000,800: with them the first updates saturate the tanh layers and the
    # policy plays the same action in every state (that of agentRL too)
    o.add_argument("--lr", type=float, default=3e-4)
    o.add_argument("--net_arch", default="256,256")
    o.add_argument("--target_kl", type=float, default=0.03,
                   help="stops the epochs of an update when the policy moves more than that (0: no limit)")
    o.add_argument("--n_steps", type=int, default=2048)
    o.add_argument("--batch_size", type=int, default=64)
    o.add_argument("--n_epochs", type=int, default=10)
    o.add_argument("--gamma", type=float, default=0.99)
    o.add_argument("--ent_coef", type=float, default=0.01)
    o.add_argument("--obs_attrs", default="rho")

    r = p.add_argument_group("recording")
    r.add_argument("--eval_every", type=int, default=10_000, help="decisions between two evaluations, 0: none")
    r.add_argument("--save_every", type=int, default=50_000)
    r.add_argument("--snapshot_every", type=int, default=50, help="decisions between two recorded snapshots")
    return p.parse_args(argv)


def scenario_split(env, n_eval, n_unseen):
    """(train, eval, unseen): every 6th scenario (from the 3rd) for the evaluation, every 6th (from the 6th) kept
    unseen, the rest for the training (on ai4realnet_small: 40 / 10 / 10)"""
    names = sorted(os.path.basename(p.rstrip("/")) for p in env.chronics_handler.real_data.subpaths)
    names = [n for n in names if n != "chronic_example"]
    eval_ids = [n for i, n in enumerate(names) if i % 6 == 2][:n_eval]
    unseen = [n for i, n in enumerate(names) if i % 6 == 5][:n_unseen]
    train = [n for n in names if n not in eval_ids and n not in unseen]
    return train, eval_ids, unseen


def make_env(env_name, seed):
    import grid2op
    from lightsim2grid import LightSimBackend
    from LJNAgent.modules.rewards import MaxRhoReward
    env = grid2op.make(env_name, backend=LightSimBackend(), reward_class=MaxRhoReward)
    env.seed(int(seed))
    return env


def variant_config(args):
    """The DangerEnv / teacher configuration of a variant"""
    from ExpertAgent.PPOExpert import HEURISTICS
    raw = args.variant == "raw"
    fixed = () if raw else tuple(h for h in HEURISTICS
                                 if not (args.learn_recovery and h in ("recover_safe", "recover_danger")))
    return {"every_step": raw, "fixed": list(fixed), "do_nothing": not raw,
            "references": bool(args.learn_recovery and not raw), "no_radial": bool(args.no_radial_actions),
            "teacher": args.variant in ("taught", "expert"),
            "expert_slots": args.expert_slots if args.variant == "expert" else 0,
            "reward_scale": 1. if raw else args.reward_scale}


def write_grid(env, path):
    """The grid (substations, lines, layout), to draw it without grid2op (same format as DeepQExpert)"""
    layout = env.grid_layout or {}
    grid = {"env_name": os.path.basename(os.path.normpath(env.get_path_env())),
            "n_sub": int(env.n_sub), "n_line": int(env.n_line),
            "name_sub": [str(n) for n in env.name_sub], "name_line": [str(n) for n in env.name_line],
            "line_or_to_subid": [int(s) for s in env.line_or_to_subid],
            "line_ex_to_subid": [int(s) for s in env.line_ex_to_subid],
            "gen_to_subid": [int(s) for s in env.gen_to_subid],
            "load_to_subid": [int(s) for s in env.load_to_subid],
            "sub_layout": [list(map(float, layout[n])) if n in layout else None for n in env.name_sub]}
    with open(path, "w") as f:
        json.dump(grid, f, indent=1)


def snapshot(denv, model, step, act_info, reason):
    """The last decision of ``denv`` as a json-serialisable dict (state of the grid, action, teacher, expert)"""
    import numpy as np
    import torch
    from ExpertAgent.DeepQExpert.training_recorder import action_impact
    tr = denv.last_transition
    obs, action_id = tr["obs"], tr["action_id"]
    line_status = np.asarray(obs.line_status, dtype=bool)
    subs, lines = action_impact(tr["action"], denv.env, line_status)
    with torch.no_grad():
        obs_t = torch.as_tensor(denv.to_gym(obs)).reshape(1, -1)
        probs = model.policy.get_distribution(obs_t).distribution.probs[0].numpy()
    top = np.argsort(-probs)[:3]
    n_fixed = denv.n_fixed_actions
    reference_ids = set(act_info["reference_ids"].values())

    def kind(i):
        if i is None:
            return None
        if i >= n_fixed:
            return "expert"
        if i == act_info["do_nothing_id"]:
            return "do_nothing"
        return "reference" if i in reference_ids else "topology"

    snap = {"step": int(step), "reason": reason, "episode": tr["episode"], "chronic": tr["chronic"],
            "t": int(obs.current_step), "rho": [round(float(r), 3) for r in obs.rho],
            "line_status": line_status.tolist(), "action_id": action_id, "action_kind": kind(action_id),
            "action_subs": subs, "action_lines": lines, "prob": round(float(probs[action_id]), 3),
            "top_actions": [[int(i), round(float(probs[i]), 3)] for i in top],
            "rho_after_max": None if tr["rho_after_max"] is None else round(tr["rho_after_max"], 3),
            "steps_to_next_decision": tr["steps"], "done": tr["done"], "game_over": tr["game_over"],
            "teacher_label": tr["label"], "teacher_kind": kind(tr["label"]),
            "zone": [int(s) for s in tr.get("expert_zone") or []]}
    if tr.get("slot") is not None:
        snap.update(slot=tr["slot"], n_proposals=tr.get("n_proposals"),
                    expert_action_in_list=bool(subs) and any(tr["action"] == a for a in denv.actions))
    return snap


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=os.path.dirname(os.path.abspath(__file__)),
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def build_danger_env(env, cfg, args, actions, chronics=None, labeller=None, expert=None, seed=0, max_steps=None):
    from ExpertAgent.PPOExpert import DangerEnv
    return DangerEnv(env, actions, obs_attrs=args.obs_attrs.split(","), rho_danger=args.rho_danger,
                     rho_safe=args.rho_safe, rho_reference=args.rho_reference, fixed=cfg["fixed"],
                     every_step=cfg["every_step"], expert=expert, expert_slots=cfg["expert_slots"],
                     reward_scale=cfg["reward_scale"], chronics=chronics, max_steps=max_steps, seed=seed,
                     labeller=labeller)


def main(argv=None):
    args = parse_args(argv)
    if args.pretrain_labels and args.variant not in ("taught", "expert"):
        raise SystemExit("error: --pretrain_labels needs a teacher (variant taught or expert)")
    if args.learn_recovery and args.variant == "raw":
        raise SystemExit("error: --learn_recovery does not apply to the raw variant (no heuristic)")
    if args.threads:
        os.environ["OMP_NUM_THREADS"] = str(args.threads)
    import numpy as np
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback, CallbackList
    from stable_baselines3.common.logger import configure
    from ExpertAgent.utils.local_data import get_run_dir
    from ExpertAgent.PPOExpert import build_action_list, Teacher, LabelBuffer, ImitationCallback, pretrain
    if args.threads:
        torch.set_num_threads(args.threads)

    run_name = args.run_name or f"{args.study}_{args.variant}_s{args.seed}"
    run_dir = get_run_dir(args.env_name, NAME, run_name, create=False)
    if os.path.exists(os.path.join(run_dir, "run.json")) and not args.overwrite:
        raise SystemExit(f"error: the run {run_dir} already exists (use --overwrite to replace it)")
    if args.overwrite:  # the recordings are appended to: remove those of the previous run
        for name in os.listdir(run_dir) if os.path.isdir(run_dir) else []:
            if name.endswith(".csv") or name == "run.json":
                os.remove(os.path.join(run_dir, name))
    os.makedirs(os.path.join(run_dir, "model"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "work"), exist_ok=True)
    os.chdir(os.path.join(run_dir, "work"))  # ExpertOp4Grid writes csv files in the current directory

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    cfg = variant_config(args)
    env = make_env(args.env_name, args.seed)
    eval_env = make_env(args.env_name, args.seed + 10_000)
    train_ids, eval_ids, unseen_ids = scenario_split(env, args.n_eval, args.n_unseen)
    actions, act_info = build_action_list(env.action_space, args.actions, do_nothing=cfg["do_nothing"],
                                          references=cfg["references"], no_radial=cfg["no_radial"])
    write_grid(env, os.path.join(run_dir, "grid.json"))
    np.savez_compressed(os.path.join(run_dir, "model", "actions.npz"),
                        action_space=np.stack([a.to_vect() for a in actions]))

    expert = None
    if cfg["expert_slots"]:
        from ExpertAgent.PPOExpert.expert import ExpertProposer
        expert = ExpertProposer(env)
    buffer = teacher = None
    obs_size = None
    if cfg["teacher"]:
        probe = build_danger_env(env, cfg, args, actions, expert=expert)
        obs_size = probe.observation_space.shape[0]
        buffer = LabelBuffer(obs_size)
        teacher = Teacher(buffer, mode=args.teacher, top_k=args.teacher_top_k, n_random=args.teacher_random,
                          excluded=act_info["radial_ids"] if args.teacher_no_radial else (),
                          reference_ids=list(act_info["reference_ids"].values()),
                          rho_reference=args.rho_reference,
                          expert_rate=args.teacher_expert_rate if cfg["expert_slots"] else 0., seed=args.seed)
    denv = build_danger_env(env, cfg, args, actions, chronics=train_ids, labeller=teacher, expert=expert,
                            seed=args.seed, max_steps=args.max_steps)
    eval_denv = build_danger_env(eval_env, cfg, args, actions, expert=expert, seed=args.seed + 10_000)

    info = {"run_name": run_name, "study": args.study, "variant": args.variant, "seed": args.seed,
            "env_name": args.env_name, "agent": NAME, "timesteps": args.timesteps, "status": "running",
            "started": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "config": cfg, "args": vars(args), "actions": {k: v for k, v in act_info.items()
                                                          if k not in ("radial_ids", "substations")},
            "n_radial_actions": len(act_info["radial_ids"]), "train_chronics": train_ids,
            "eval_chronics": eval_ids, "unseen_chronics": unseen_ids, "git_commit": git_commit(),
            "host": socket.gethostname(), "python": platform.python_version(),
            "slurm_job": os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID"),
            "slurm_array_task": os.environ.get("SLURM_ARRAY_TASK_ID"), "argv": sys.argv[1:]}

    def write_info():
        with open(os.path.join(run_dir, "run.json"), "w") as f:
            json.dump(info, f, indent=1)

    write_info()
    slots = f" + {cfg['expert_slots']} expert outputs" if cfg["expert_slots"] else ""
    print(f"run {run_name}: {args.variant}, seed {args.seed}, {args.timesteps} decisions, {len(actions)} actions"
          f"{slots}, heuristics {cfg['fixed'] or 'none'} -> {run_dir}", flush=True)

    model = PPO("MlpPolicy", denv, learning_rate=args.lr, n_steps=args.n_steps, batch_size=args.batch_size,
                n_epochs=args.n_epochs, gamma=args.gamma, ent_coef=args.ent_coef, seed=args.seed, device="cpu",
                target_kl=args.target_kl or None,
                policy_kwargs={"net_arch": [int(x) for x in args.net_arch.split(",")]}, verbose=0)
    model.set_logger(configure(run_dir, ["csv"]))
    if cfg["expert_slots"] and args.expert_prior > 0:
        # the logits of a new policy are about 0: biases such that the expert outputs together have this probability
        n_fixed, k = len(actions), cfg["expert_slots"]
        bias = float(np.log(args.expert_prior * n_fixed / (k * (1. - args.expert_prior))))
        with torch.no_grad():
            model.policy.action_net.bias[n_fixed:] = bias
    if teacher is not None:
        teacher.model = model
    start = time.perf_counter()

    # ---------------------------------------------------------------- evaluation and recording
    def evaluate(step, policy, path, label):
        rows = []
        for chronic in eval_ids:
            t0 = time.perf_counter()
            res = eval_denv.run_episode(chronic, policy, seed=0, max_steps=args.max_steps)
            rows.append({"step": step, "chronic": chronic, "survived": res["survived"], "max_steps": args.max_steps,
                         "reward": res["reward"], "decisions": res["decisions"],
                         "n_actions": sum(res["actions"].values()), "actions": json.dumps(res["actions"]),
                         "expert_slot": res["expert_slot"], "wall_time": round(time.perf_counter() - t0, 2)})
        new = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=EVAL_COLUMNS)
            if new:
                writer.writeheader()
            writer.writerows(rows)
        mean = np.mean([r["survived"] for r in rows])
        print(f"eval {label} at decision {step}: survived {mean:.0f} steps on average over {len(rows)} scenarios",
              flush=True)

    def greedy(gym_obs, obs):
        return int(model.predict(gym_obs, deterministic=True)[0])

    do_nothing_id = act_info["do_nothing_id"]
    if args.eval_every:
        if do_nothing_id is not None:
            evaluate(0, lambda g, o: do_nothing_id, os.path.join(run_dir, "eval_heuristics.csv"), "heuristics")
        from ExpertAgent.PPOExpert import DangerEnv
        dn_env = DangerEnv(eval_env, [eval_env.action_space({})], fixed=(), every_step=True)
        rows = [dict(dn_env.run_episode(c, lambda g, o: 0, seed=0, max_steps=args.max_steps), step=0,
                     max_steps=args.max_steps) for c in eval_ids]
        with open(os.path.join(run_dir, "eval_do_nothing.csv"), "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["step", "chronic", "survived", "max_steps", "reward"],
                                    extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        evaluate(0, greedy, os.path.join(run_dir, "eval.csv"), "policy")

    imitation = ImitationCallback(buffer, weight=args.imitation_weight, decay=args.imitation_decay,
                                  batches=args.imitation_batches, seed=args.seed) if buffer is not None else None

    class Recorder(BaseCallback):
        def __init__(self):
            super().__init__()
            self.prev_env, self.prev_teacher = denv.stats.copy(), (teacher.stats.copy() if teacher else None)
            self.prev_expert = (0, 0.)
            self.episode_steps, self.game_overs = [], 0
            self.next_eval = args.eval_every
            self.next_save = args.save_every
            self.episodes_file = open(os.path.join(run_dir, "episodes.csv"), "w", newline="")
            self.episodes = csv.writer(self.episodes_file)
            self.episodes.writerow(["decision", "env_steps", "game_over"])
            self.windows_new = True
            self.decisions_file = open(os.path.join(run_dir, "decisions.jsonl"), "w")

        def _on_step(self) -> bool:
            if denv.last_transition is not None:
                expert_used = denv.last_transition.get("slot") is not None
                if expert_used or (args.snapshot_every and self.num_timesteps % args.snapshot_every == 0):
                    snap = snapshot(denv, model, self.num_timesteps, act_info, "expert" if expert_used else "sample")
                    self.decisions_file.write(json.dumps(snap) + "\n")
                    self.decisions_file.flush()
            for done, inf in zip(self.locals["dones"], self.locals["infos"]):
                if done:
                    steps = int(inf.get("episode_steps", 0))
                    self.episode_steps.append(steps)
                    self.game_overs += int(inf.get("game_over", False))
                    self.episodes.writerow([self.num_timesteps, steps, int(inf.get("game_over", False))])
            if args.eval_every and self.num_timesteps >= self.next_eval:
                self.next_eval += args.eval_every
                evaluate(self.num_timesteps, greedy, os.path.join(run_dir, "eval.csv"), "policy")
            if args.save_every and self.num_timesteps >= self.next_save:
                self.next_save += args.save_every
                model.save(os.path.join(run_dir, "model", "ppo"))
            return True

        def _on_rollout_end(self) -> None:
            env_d = denv.stats - self.prev_env
            self.prev_env = denv.stats.copy()
            row = {"step": self.num_timesteps, "wall_time": round(time.perf_counter() - start, 1),
                   "env_steps": env_d["env_steps"], "decisions": env_d["decisions"],
                   "episodes": len(self.episode_steps),
                   "mean_episode_steps": round(float(np.mean(self.episode_steps)), 1) if self.episode_steps else "",
                   "game_overs": self.game_overs, "auto_recover_safe": env_d["auto_recover_safe"],
                   "auto_recover_danger": env_d["auto_recover_danger"], "expert_slot": env_d["expert_slot"],
                   "expert_slot_empty": env_d["expert_slot_empty"]}
            self.episode_steps, self.game_overs = [], 0
            if teacher is not None:
                t_d = teacher.stats - self.prev_teacher
                self.prev_teacher = teacher.stats.copy()
                row.update(teacher_queries=t_d["queries"], teacher_labels=t_d["labels"],
                           label_topology=t_d["label_topology"], label_reference=t_d["label_reference"],
                           label_do_nothing=t_d["label_do_nothing"], label_expert=t_d["label_expert"],
                           teacher_simulations=t_d["simulations"],
                           greedy_agree_rate=round(t_d["greedy_agree"] / t_d["greedy_queries"], 3)
                           if t_d["greedy_queries"] else "")
                if imitation is not None:
                    row.update(imitation.last)
            if expert is not None:
                row.update(expert_queries=expert.n_queries - self.prev_expert[0],
                           expert_time=round(expert.total_time - self.prev_expert[1], 1))
                self.prev_expert = (expert.n_queries, expert.total_time)
            with open(os.path.join(run_dir, "windows.csv"), "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=WINDOW_COLUMNS, extrasaction="ignore")
                if self.windows_new:
                    writer.writeheader()
                    self.windows_new = False
                writer.writerow(row)
            agree = row.get("greedy_agree_rate", "")
            print(f"decision {self.num_timesteps:8d} | {row['wall_time']:7.0f}s | env steps {row['env_steps']:7d} | "
                  f"episodes {row['episodes']:4d} mean {row['mean_episode_steps']} steps"
                  + (f" | teacher {row['teacher_labels']} labels, greedy agrees {agree}" if teacher else "")
                  + (f" | expert outputs {row['expert_slot']} ({row.get('expert_time', 0)}s)" if expert else ""),
                  flush=True)

        def _on_training_end(self) -> None:
            self.episodes_file.close()
            self.decisions_file.close()

    try:
        if args.pretrain_labels:
            print(f"collecting {args.pretrain_labels} labels by following the teacher", flush=True)
            gym_obs, _ = denv.reset(seed=args.seed)
            while buffer.n_added < args.pretrain_labels:
                action = teacher.last_label if teacher.last_label is not None else (do_nothing_id or 0)
                gym_obs, _, terminated, truncated, _ = denv.step(action)
                if terminated or truncated:
                    gym_obs, _ = denv.reset()
            pretrain(model, buffer, epochs=args.pretrain_epochs, seed=args.seed)
            info["pretraining"] = {"labels": buffer.n_added, "teacher": dict(teacher.stats)}
            if args.eval_every:
                evaluate(0, greedy, os.path.join(run_dir, "eval_pretrained.csv"), "pretrained policy")
        callbacks = [Recorder()] + ([imitation] if imitation is not None else [])
        model.learn(total_timesteps=args.timesteps, callback=CallbackList(callbacks), reset_num_timesteps=True)
        model.save(os.path.join(run_dir, "model", "ppo"))
        info["status"] = "finished"
    except BaseException as exc:
        info["status"] = f"failed: {type(exc).__name__}: {exc}"
        raise
    finally:
        info["finished"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        info["duration_s"] = round(time.perf_counter() - start, 1)
        info["stats"] = {"env": dict(denv.stats), "teacher": dict(teacher.stats) if teacher else None,
                         "expert": {"queries": expert.n_queries, "time": round(expert.total_time, 1),
                                    "errors": expert.n_errors} if expert else None}
        write_info()
    print(f"run {run_name} finished in {info['duration_s'] / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
