"""Train one DeepQExpert agent (one variant, one seed) with the expert knowledge given during training only, and
record its training.

- ``--variant expert``: when it explores and the grid is stressed, the agent takes an action proposed by the expert
  (ExpertOp4Grid) with probability ``epsilon2``; with ``--teach_unlabelled``, in the states the rules do not solve,
  it is taught the best action of the expert (simulated);
- ``--variant zone``: the same with the actions of the zone studied by the expert;
- ``--variant oracle``: explores at random; with ``--teach_unlabelled``, it is taught the best of all its actions
  (simulated): the strongest teacher, a reference;
- ``--variant baseline``: explores at random, no teacher where the rules give no label (learns from the reward).

``--preset safe`` gives the options of the study ``safe`` (see README.md in this folder); options given after it
replace those of the preset. Examples::

    python ExpertAgent/DeepQExpert/train_variant.py --preset safe --variant expert --seed 0
    python ExpertAgent/DeepQExpert/train_variant.py --preset safe --variant oracle --seed 0

The run is written in ``local_data/l2rpn_case14_sandbox/DeepQExpert/<study>_<variant>_s<seed>/`` (``run.json``,
recordings, greedy evaluations along the training, ``model/``, ``logs/``). Evaluate the runs on unseen scenarios with
``evaluate_unseen.py``.
"""
import os
import re
import sys
import json
import time
import random
import argparse
import platform
import subprocess
import warnings
from datetime import datetime, timezone

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

DEFAULT_ENV = "l2rpn_case14_sandbox"
# the training scenarios of ExpertAgent/DeepQExpert/train.py
TRAIN_FILTER = {"l2rpn_case14_sandbox": r".*((03)|(72)|(57))$", "ai4realnet_small": r".*(_1)$"}
VARIANTS = ("expert", "zone", "baseline", "oracle")
# the default evaluation scenarios: the first 10 scenarios of the environment (with the default training filter of
# l2rpn_case14_sandbox, only 0003 is also a training scenario)
N_EVAL_DEFAULT = 10
# teacher of the states without label of the rules, per variant (with --teach_unlabelled)
UNLABELLED_TEACHER = {"expert": "expert", "zone": "zone", "oracle": "oracle", "baseline": "none"}
# sets of options (the options given on the command line after them replace them)
PRESETS = {
    "safe": ["--study", "safe", "--iterations", "500000", "--train_filter", r"^(?!000).*[27]$",
             "--obs_attrs", "rho,topo_vect,line_status", "--sizes", "256,256,256", "--reward", "margin",
             "--update_freq", "16", "--tau", "0.001", "--huber_delta", "1", "--max_grad_norm", "10",
             "--bootstrap_truncation", "--final_epsilon", "0.01", "--expert_rho_threshold", "0.8",
             "--epsilon_unlabelled", "0.3", "--reconnect", "--rule_weight", "1", "--rule_margin", "1",
             "--teach_unlabelled", "--teacher_no_radial", "--rule_revert_danger"],
}


def parse_args(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    preset = argparse.ArgumentParser(add_help=False)
    preset.add_argument("--preset", choices=tuple(PRESETS), default=None)
    known, _ = preset.parse_known_args(argv)
    if known.preset:
        argv = PRESETS[known.preset] + argv
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--preset", choices=tuple(PRESETS), default=None,
                        help="a set of options: 'safe' gives those of the study safe (see README.md); the options "
                             "given on the command line replace those of the preset")
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--study", default="run", help="prefix of the run names, to group the runs of a comparison")
    parser.add_argument("--run_name", default=None, help="default: <study>_<variant>_s<seed>")
    parser.add_argument("--env_name", default=DEFAULT_ENV)
    parser.add_argument("--train_filter", default=None,
                        help="regular expression on the names of the training scenarios, default: the one of "
                             "ExpertAgent/DeepQExpert/train.py (31 scenarios of l2rpn_case14_sandbox)")
    parser.add_argument("--data_dir", default=None,
                        help="folder of the grid2op environments, default: the grid2op one (~/data_grid2op)")
    parser.add_argument("--iterations", type=int, default=1_000_000,
                        help="training steps (1M as the released model)")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing run of the same name")

    exploration = parser.add_argument_group("exploration (same for all variants, except epsilon2 for the baseline)")
    exploration.add_argument("--initial_epsilon", type=float, default=0.4)
    exploration.add_argument("--final_epsilon", type=float, default=1. / (2 * 7 * 288.))
    exploration.add_argument("--step_for_final_epsilon", type=int, default=100_000)
    exploration.add_argument("--initial_epsilon2", type=float, default=0.6, help="expert and zone variants only")
    exploration.add_argument("--final_epsilon2", type=float, default=0.3,
                             help="expert and zone variants: close to initial_epsilon2 for a slow decay")
    exploration.add_argument("--step_for_final_epsilon2", type=int, default=None,
                             help="expert and zone variants, default: --iterations")
    exploration.add_argument("--expert_rho_threshold", type=float, default=0.99,
                             help="the expert is queried when a line is loaded at this value or more")
    exploration.add_argument("--expert_zone_size", type=int, default=2,
                             help="zone variant: substations ranked first by the expert kept in the zone (0: all)")
    exploration.add_argument("--expert_min_relief", type=float, default=0.05,
                             help="without overload, an expert action is kept if it lowers the max rho by this value")

    learning = parser.add_argument_group("learning (same for all variants)")
    learning.add_argument("--update_freq", type=int, default=128,
                          help="training steps between two updates of the network (128: as the released model)")
    learning.add_argument("--obs_attrs", default="rho",
                          help="comma separated attributes of the observation given to the network, for instance "
                               "rho,topo_vect,line_status (they are not scaled: prefer attributes of order 1)")
    learning.add_argument("--reward", choices=("l2rpn", "l2rpn_scaled", "margin"), default="l2rpn",
                          help="l2rpn: grid2op L2RPNReward (as the released model); l2rpn_scaled: the same divided "
                               "by the number of lines; margin: margin of the most loaded line, -1 at game over "
                               "(see ExpertAgent/DeepQExpert/rewards.py)")
    learning.add_argument("--sizes", default="800,800,800,494,494,494",
                          help="comma separated sizes of the hidden layers (default: as the released model)")
    learning.add_argument("--tau", type=float, default=0.01,
                          help="rate of the update of the target network after each update of the network")
    learning.add_argument("--huber_delta", type=float, default=0.,
                          help="if > 0, Huber loss of this threshold instead of the squared error")
    learning.add_argument("--max_grad_norm", type=float, default=None,
                          help="if set, the global norm of the gradients is clipped to this value")
    learning.add_argument("--bootstrap_truncation", action="store_true",
                          help="an episode stopped by the curriculum or the end of the scenario is not stored as a "
                               "game over (default: stored as a game over with the maximum reward, as l2rpn_baselines)")
    learning.add_argument("--n_step", type=int, default=1,
                          help="n-step returns: the target sums the next n rewards before the value of the state "
                               "reached n steps later (default 1: one-step target)")

    rules = parser.add_argument_group("fixed rules (same for all variants, see ExpertAgent/DeepQExpert/rules.py)")
    rules.add_argument("--reconnect", action="store_true",
                       help="reconnect a disconnected line as soon as possible, on top of the action of the network "
                            "(training and evaluation)")
    rules.add_argument("--rule_weight", type=float, default=0.,
                       help="if > 0, the rules teach the network: weight of the large margin loss towards the rule "
                            "action (do nothing, or back to the reference topology)")
    rules.add_argument("--rule_margin", type=float, default=1.,
                       help="margin of the rule action over the other Q-values (in reward units)")
    rules.add_argument("--rule_rho_safe", type=float, default=0.8,
                       help="a substation is put back in its reference topology if the max rho stays below this value")
    rules.add_argument("--rule_rho_danger", type=float, default=0.95,
                       help="the rules give a label only if their action keeps the max rho below this value")
    rules.add_argument("--teach_unlabelled", action="store_true",
                       help="in the states where the rules give no label, the label is the best action (simulated) "
                            "among those of the expert (expert variant), of its zone (zone variant) or all the actions "
                            "(oracle variant); none for the baseline. Needs --rule_weight > 0")
    rules.add_argument("--teacher_horizon", type=int, default=0,
                       help="with --teach_unlabelled: judge the candidates over this number of steps (the candidate "
                            "then do nothing, with the real next injections of the scenario) instead of the next step "
                            "only (default 0)")
    rules.add_argument("--teacher_top", type=int, default=5,
                       help="with --teacher_horizon: number of candidates (lowest simulated max rho at the next step) "
                            "judged over the horizon")
    rules.add_argument("--rule_revert_danger", action="store_true",
                       help="training label only: when the grid is in danger (do nothing keeps the max rho above "
                            "--rule_rho_danger), the rules label the return of a substation to its reference topology "
                            "if it lowers the max rho, even above --rule_rho_safe. Needs --rule_weight > 0")
    rules.add_argument("--teacher_no_radial", action="store_true",
                       help="with --teach_unlabelled: the teacher never labels an action that leaves a generator or a "
                            "load on a bus connected to the grid by a single line (the agent can still play them)")
    rules.add_argument("--epsilon_unlabelled", type=float, default=None,
                       help="exploration that depends on the state: in the states where the rules give no label, "
                            "the agent explores with probability max(epsilon, this value), elsewhere with epsilon; "
                            "default: epsilon everywhere")

    recording = parser.add_argument_group("recording")
    recording.add_argument("--window", type=int, default=1000, help="steps per row of windows.csv")
    recording.add_argument("--snapshot_every", type=int, default=250,
                           help="at most one sampled decision snapshot every this number of steps")
    recording.add_argument("--snapshot_rho", type=float, default=None,
                           help="a decision is sampled when a line is loaded at this value or more, "
                                "default: --expert_rho_threshold")
    recording.add_argument("--no_shadow", action="store_true",
                           help="do not compute the expert zone of the snapshots when the expert was not queried")
    recording.add_argument("--eval_every", type=int, default=20_000, help="0 to disable the greedy evaluations")
    recording.add_argument("--eval_max_steps", type=int, default=2016, help="steps per evaluation scenario (1 week)")
    recording.add_argument("--eval_chronics", default=None,
                           help="comma separated scenarios, default: the first 10 scenarios of the environment "
                                "(0000 to 0009 for l2rpn_case14_sandbox)")
    recording.add_argument("--save_model_each", type=int, default=100_000)

    parser.add_argument("--threads", type=int, default=None,
                        help="CPU threads of tensorflow, default: $SLURM_CPUS_PER_TASK if set")
    return parser.parse_args(argv)


def git_commit(repo_dir):
    try:
        out = subprocess.run(["git", "-C", repo_dir, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "-C", repo_dir, "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, timeout=10)
        return out.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "") if out.returncode == 0 else None
    except Exception:
        return None


def make_envs(args):
    import grid2op
    from grid2op.Parameters import Parameters
    from grid2op.Chronics import MultifolderWithCache
    from ExpertAgent.DeepQExpert.rewards import REWARDS
    try:
        from lightsim2grid import LightSimBackend
        backend_cls = LightSimBackend
    except ImportError:
        from grid2op.Backend import PandaPowerBackend
        backend_cls = PandaPowerBackend

    data_dir = args.data_dir or grid2op.get_current_local_dir()
    env_path = os.path.join(os.path.abspath(os.path.expanduser(data_dir)), args.env_name)
    if not os.path.isdir(env_path):
        raise SystemExit(f"error: environment not found in {env_path} (see --data_dir)")

    param = Parameters()
    param.NB_TIMESTEP_COOLDOWN_SUB = 2
    param.NB_TIMESTEP_COOLDOWN_LINE = 2

    reward_class = REWARDS[args.reward]
    env = grid2op.make(env_path, param=param, reward_class=reward_class, backend=backend_cls(),
                       chronics_class=MultifolderWithCache)
    env.chronics_handler._set_max_iter(7 * 288)
    pattern = args.train_filter or TRAIN_FILTER.get(args.env_name)
    if pattern is not None:
        env.chronics_handler.real_data.set_filter(
            lambda x: re.match(pattern, os.path.basename(os.path.normpath(x))) is not None)
    env.chronics_handler.real_data.reset()
    env.seed(args.seed)

    eval_env = grid2op.make(env_path, param=param, reward_class=reward_class, backend=backend_cls())
    all_chronics = sorted(os.path.basename(os.path.normpath(p)) for p in env.chronics_handler.real_data.subpaths)
    train_chronics = [c for c in all_chronics if pattern is None or re.match(pattern, c) is not None]
    if not train_chronics:
        raise SystemExit(f"error: no training scenario matches {pattern!r}")
    if args.eval_chronics:
        eval_chronics = [c.strip() for c in args.eval_chronics.split(",") if c.strip()]
    else:
        eval_chronics = all_chronics[:N_EVAL_DEFAULT]
    return env, eval_env, env_path, train_chronics, eval_chronics


def main(argv=None):
    args = parse_args(argv)
    run_name = args.run_name or f"{args.study}_{args.variant}_s{args.seed}"
    threads = args.threads or (int(os.environ["SLURM_CPUS_PER_TASK"]) if os.environ.get("SLURM_CPUS_PER_TASK") else None)

    import numpy as np
    import tensorflow as tf
    if threads:
        tf.config.threading.set_intra_op_parallelism_threads(threads)
        tf.config.threading.set_inter_op_parallelism_threads(max(1, threads // 2))
    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.keras.utils.set_random_seed(args.seed)

    from ExpertAgent.utils.local_data import get_run_dir
    from ExpertAgent.DeepQExpert.deepQExpert import DeepQExpert, DEFAULT_NAME
    from ExpertAgent.DeepQExpert.DeepQ_NNParam import DeepQ_NNParam
    from ExpertAgent.DeepQExpert.trainingParam import TrainingParamCustom
    from ExpertAgent.DeepQExpert.training_recorder import TrainingRecorder

    # checked before the run folder is created
    if args.variant == "oracle" and not args.teach_unlabelled:
        raise SystemExit("error: the oracle variant needs --teach_unlabelled (else it is the baseline)")
    if args.teach_unlabelled and args.rule_weight <= 0:
        raise SystemExit("error: --teach_unlabelled needs --rule_weight > 0")
    if args.teacher_horizon > 0 and not args.teach_unlabelled:
        raise SystemExit("error: --teacher_horizon needs --teach_unlabelled")
    if args.n_step < 1:
        raise SystemExit("error: --n_step should be at least 1")
    if args.rule_revert_danger and args.rule_weight <= 0:
        raise SystemExit("error: --rule_revert_danger needs --rule_weight > 0 (it is a label of the rule loss)")
    if args.teacher_no_radial and not args.teach_unlabelled:
        raise SystemExit("error: --teacher_no_radial needs --teach_unlabelled")

    run_dir = get_run_dir(args.env_name, DEFAULT_NAME, run_name, create=False)
    if os.path.exists(os.path.join(run_dir, "run.json")) and not args.overwrite:
        raise SystemExit(f"error: the run {run_dir} already exists (use --overwrite to replace it)")
    os.makedirs(run_dir, exist_ok=True)
    save_path = os.path.join(run_dir, "model")
    logs_dir = os.path.join(run_dir, "logs")
    work_dir = os.path.join(run_dir, "work")  # ExpertOp4Grid writes csv files in the current directory
    os.makedirs(work_dir, exist_ok=True)

    env, eval_env, env_path, train_chronics, eval_chronics = make_envs(args)

    expert = args.variant in ("expert", "zone")
    tp = TrainingParamCustom()
    # same training parameters as ExpertAgent/DeepQExpert/train.py
    tp.lr = 1e-4
    tp.lr_decay_steps = 30000
    tp.minibatch_size = 256
    tp.update_freq = args.update_freq
    tp.step_increase_nb_iter = 100
    tp.min_iter = 10
    tp.update_nb_iter = 100
    tp.oversampling_rate = 3
    tp.buffer_size = 1000000
    tp.min_observation = 10000
    tp.random_sample_datetime_start = None
    tp.update_tensorboard_freq = 256
    tp.save_model_each = args.save_model_each
    # exploration
    tp.initial_epsilon = args.initial_epsilon
    tp.final_epsilon = args.final_epsilon
    tp.step_for_final_epsilon = args.step_for_final_epsilon
    tp.initial_epsilon2 = args.initial_epsilon2 if expert else 0.
    tp.final_epsilon2 = args.final_epsilon2 if expert else 0.
    tp.step_for_final_epsilon2 = args.step_for_final_epsilon2 or args.iterations
    tp.expert_rho_threshold = args.expert_rho_threshold
    tp.expert_min_relief = args.expert_min_relief
    tp.expert_exploration = "zone" if args.variant == "zone" else "actions"
    tp.expert_zone_size = args.expert_zone_size
    # learning and fixed rules
    tp.tau = args.tau
    tp.huber_delta = args.huber_delta
    tp.max_global_norm_grad = args.max_grad_norm
    tp.bootstrap_truncation = int(args.bootstrap_truncation)
    tp.n_step = int(args.n_step)
    tp.teacher_horizon = int(args.teacher_horizon)
    tp.teacher_top = int(args.teacher_top)
    tp.reconnect = int(args.reconnect)
    tp.rule_weight = args.rule_weight
    tp.rule_margin = args.rule_margin
    tp.rule_rho_safe = args.rule_rho_safe
    tp.rule_rho_danger = args.rule_rho_danger
    tp.epsilon_unlabelled = -1. if args.epsilon_unlabelled is None else args.epsilon_unlabelled
    tp.unlabelled_teacher = UNLABELLED_TEACHER[args.variant] if args.teach_unlabelled else "none"
    tp.rule_revert_danger = int(args.rule_revert_danger)
    tp.teacher_no_radial = int(args.teacher_no_radial)
    sizes = [int(x) for x in args.sizes.split(",") if x.strip()]

    li_attr_obs_X = [a.strip() for a in args.obs_attrs.split(",") if a.strip()]
    known = list(env.observation_space.attr_list_vect)
    unknown = [a for a in li_attr_obs_X if a not in known]
    if unknown:
        raise SystemExit(f"error: unknown observation attributes {unknown}, choose among {known}")
    kwargs_archi = {"observation_size": DeepQ_NNParam.get_obs_size(env, li_attr_obs_X),
                    "sizes": sizes,
                    "activs": ["relu" for _ in sizes],
                    "list_attr_obs": li_attr_obs_X}
    kwargs_converters = {"all_actions": None, "set_line_status": False, "change_line_status": False,
                         "change_bus_vect": False, "set_topo_vect": True, "redispatch": False,
                         "curtail": False, "storage": False}
    kwargs_archi["action_size"] = DeepQExpert.get_action_size(env.action_space, None, kwargs_converters)
    nn_archi = DeepQ_NNParam(**kwargs_archi)

    repo_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    run_info = {
        "run_name": run_name, "study": args.study, "variant": args.variant, "seed": args.seed,
        "env_name": args.env_name, "agent": DEFAULT_NAME, "iterations": args.iterations,
        "status": "running", "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "finished": None, "duration_s": None,
        "training_param": tp.to_dict(), "nn_architecture": {k: v for k, v in kwargs_archi.items()},
        "action_size": int(kwargs_archi["action_size"]), "reward": args.reward,
        "train_filter": args.train_filter or TRAIN_FILTER.get(args.env_name),
        "train_chronics": train_chronics, "eval_chronics": eval_chronics, "eval_max_steps": args.eval_max_steps,
        "eval_chronics_unseen": [c for c in eval_chronics if c not in set(train_chronics)],
        "recording": {"window": args.window, "snapshot_every": args.snapshot_every,
                      "snapshot_rho": args.snapshot_rho or args.expert_rho_threshold,
                      "shadow_expert": not args.no_shadow, "eval_every": args.eval_every},
        "git_commit": git_commit(repo_dir), "host": platform.node(), "python": sys.version.split()[0],
        "slurm_job": os.environ.get("SLURM_JOB_ID"), "slurm_array_task": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "threads": threads, "argv": sys.argv[1:] if argv is None else list(argv),
    }

    def write_run_info():
        with open(os.path.join(run_dir, "run.json"), "w") as f:
            json.dump(run_info, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))

    write_run_info()
    print(f"run {run_name}: {args.variant}, seed {args.seed}, {args.iterations} steps -> {run_dir}", flush=True)

    agent = DeepQExpert(action_space=env.action_space, nn_archi=nn_archi, name=DEFAULT_NAME,
                        istraining=True, verbose=False, **kwargs_converters)
    recorder = TrainingRecorder(run_dir, env,
                                rho_threshold=args.snapshot_rho or args.expert_rho_threshold,
                                window=args.window, snapshot_every=args.snapshot_every,
                                shadow_expert=not args.no_shadow,
                                eval_env=eval_env if args.eval_every > 0 else None,
                                eval_chronics=eval_chronics, eval_every=args.eval_every,
                                eval_max_steps=args.eval_max_steps)

    start = time.time()
    cwd = os.getcwd()
    os.chdir(work_dir)
    try:
        agent.train(env, args.iterations, save_path=save_path, logdir=logs_dir, training_param=tp,
                    recorder=recorder)
        run_info["status"] = "finished"
    except BaseException as exc:
        run_info["status"] = f"failed: {type(exc).__name__}: {exc}"
        raise
    finally:
        os.chdir(cwd)
        run_info["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        run_info["duration_s"] = round(time.time() - start, 1)
        run_info["expert_errors"] = int(getattr(agent.deep_q, "_expert_errors", 0) or 0)
        write_run_info()
    print(f"run {run_name} finished in {run_info['duration_s'] / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
