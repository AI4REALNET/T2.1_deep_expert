# PPO agent trained in the loop of its heuristics, with the expert knowledge in training

`ExpertAgentRL` ([`agentRL.py`](../../ExpertAgent/ExpertAgent/agentRL.py)) uses the expert knowledge in two ways:

- **before the training**: its action space is the 603 actions of
  [`whole_action_space.npz`](../../ExpertAgent/assets/whole_action_space.npz), every action the expert system
  ExpertOp4Grid found that clears an overload in one step (score 3 or 4) on many scenarios, see
  [`00_action_extraction_explained.ipynb`](../../getting_started/00_action_extraction_explained.ipynb);
- **at inference**, as heuristics around the network: reconnection of the lines, return to the reference topology
  when the grid is safe or in danger, the network asked only in danger (max $\rho$ ≥ 0.99), its 20 preferred
  actions simulated and the best one played, then an optimisation of redispatching and curtailment.

PPO itself is trained on the raw environment: a decision at every step, no heuristic. It learns in states it will
never meet at inference, and the heuristics do part of its job only after the training. This folder trains the
same PPO in the loop of the heuristics, and gives it the expert knowledge **during** the training, as done for
DeepQExpert in [`demo/training_dashboard`](../../demo/training_dashboard/README.md), to see how far the policy can do
without the heuristics of the inference.

Three facts measured on `ai4realnet_small` while building this:

- the 603 actions do not contain **do nothing**: an agent asked only in danger must be able to leave the grid as
  it is, so it is added (action 0);
- **105 of the 603 actions are radial** (they leave a generator or a load on a bus fed by a single line): on case14
  such actions taught DeepQExpert a topology that ends in a game over 45 steps later;
- **about half of the actions the expert proposes online in danger states are not among the 603** (6 to 13 of 14
  to 24 kept proposals in the states tried): the offline extraction, made along do-nothing trajectories, misses
  many of them. The `expert` variant lets the agent reach them.

## Variants

| Variant | Policy asked | Heuristics in training | Expert knowledge in training |
|---|---|---|---|
| `raw` | every step | none | the 603 actions (the training of `ExpertAgentRL`) |
| `danger` | in danger only | reconnection, return to the reference topology (safe and in danger) | the 603 actions + do nothing |
| `taught` | in danger only | the same | + a teacher that labels the danger states the agent visits, imitated after each PPO update |
| `expert` | in danger only | the same | + 3 outputs "play the k-th action the expert proposes now", queried online |

**The environment** ([`danger_env.py`](../../ExpertAgent/PPOExpert/danger_env.py)) plays the heuristics of the
inference at every step they decide, and asks the policy only in danger. One PPO step covers the decision and the
steps played by the heuristics until the next decision; its reward is the sum of their `MaxRhoReward` (times
`--reward_scale`). The optimisation module (redispatching, curtailment, storage) is not used: it is continuous
control, outside this study.

**The teacher** ([`imitation.py`](../../ExpertAgent/PPOExpert/imitation.py)) labels each danger state the agent
visits: the candidate of lowest simulated max $\rho$ if it does better than do nothing, else do nothing. PPO only
learns from its own trajectories, so the margin loss of DeepQExpert does not apply: the labels are imitated instead
(cross-entropy, a few gradient steps after each PPO update, as in demo augmented policy gradient). They run once
the update is done: run between the rollout and the update, they would change the policy that played the rollout,
and PPO would clip all its samples and learn nothing. The candidates
are the 20 actions the policy prefers, 20 random ones, do nothing and the reference actions: the top-k simulation
of the inference becomes a training signal. About 0.25 s per decision. `--teacher all` simulates all the actions
(about 1.4 s). Radial actions are never labels (`--no-teacher_no_radial` to allow them).

**The expert outputs** (`expert` variant): output `n + k` plays the k-th action the expert proposes for the current
state (do nothing if it proposes fewer). The expert is queried only when such an output is chosen (0.1 to 24 s per
query, about 3 s on average), and its answer is kept for the state. A new policy would pick one of 3 outputs among
607 about 0.5% of the time and never learn their value: `--expert_prior` (0.2) sets their initial probability
together. The teacher also queries the expert in `--teacher_expert_rate` (10%) of the danger states, and can label
an expert output. This variant is about 10 times slower per decision than `taught`.

**Learning the recovery** (`--learn_recovery`): the return to the reference topology is no longer a fixed
heuristic. One action per substation that puts it back is added, and the policy is also asked in the safe states
where the grid is out of its reference topology. With a teacher, it is labelled as the heuristic would act
(back to the reference topology if the max $\rho$ then stays below 0.8). The evaluation in `own` mode then plays the
policy without this heuristic.

## Train

```bash
python scripts/ppo_expert/train_ppo.py --variant taught --seed 0 --timesteps 100000 --study ppo
```

| Option | Default | Meaning |
|---|---|---|
| `--timesteps` | 100000 | PPO steps, i.e. decisions (every step for `raw`, the danger states for the others) |
| `--learn_recovery` | off | the return to the reference topology is learned, not fixed |
| `--no_radial_actions` | off | remove the radial actions from the action space (a heuristic of the designer, for comparison) |
| `--teacher` | `topk` | candidates of the teacher: `topk` (policy's top 20 + 20 random) or `all` |
| `--teacher_no_radial` | on | the teacher never labels a radial action |
| `--imitation_weight`, `--imitation_decay` | 1, 1 | weight of the imitation, multiplied by the decay after each PPO update |
| `--pretrain_labels` | 0 | labels collected by following the teacher, imitated before the PPO training |
| `--expert_slots`, `--expert_prior`, `--teacher_expert_rate` | 3, 0.2, 0.1 | `expert` variant, see above |
| `--rho_danger`, `--rho_safe`, `--rho_reference` | 0.99, 0.9, 0.8 | thresholds of the heuristics (those of `ExpertAgentRL`) |
| `--net_arch`, `--lr`, `--target_kl`, `--ent_coef` | 256,256, 3e-4, 0.03, 0.01 | see below |

**Why not the PPO settings of `ExpertAgentRL`** (800,1000,1000,800, learning rate 1e-3, no KL limit): with them
the second and third updates move the policy by a KL of 20 or more, the tanh layers saturate and the network gives
the same logits in every state. All the runs of the first study ended so (the greedy policy played one single
action on the unseen scenarios), and so does the model of `ExpertAgentRL` (`PPO_SB3.zip`): over 10,035 danger
states its preferred action is always the same, with probability 1.0. Its top-20 list barely changes either
(23 different lists), so at inference the top-k simulation chooses, not the network.

The 60 scenarios are split once for all runs: 40 for the training, 10 followed during the training (`eval.csv`),
10 never played until `evaluate_ppo.py`.

**On a Slurm cluster**, from the root of the repository, with the code pushed and pulled:

```bash
mkdir -p slurm_logs
VARIANTS="raw danger taught" sbatch --array=0-14 scripts/ppo_expert/slurm_train_ppo.sh --timesteps 100000 --study ppo
VARIANTS="expert" sbatch --array=0-4 scripts/ppo_expert/slurm_train_ppo.sh --timesteps 30000 --study ppo
VARIANTS="taught" sbatch --array=0-4 scripts/ppo_expert/slurm_train_ppo.sh --timesteps 100000 --learn_recovery --study recovery
```

Expected durations on one 4-core node: `raw` and `danger` a few hours, `taught` about 8 to 10 hours, `expert`
about a day for 30,000 decisions. Copy the runs back with the `rsync` of the DeepQExpert README, on
`local_data/ai4realnet_small/PPOExpert/`.

## Evaluate on unseen scenarios

```bash
python scripts/ppo_expert/evaluate_ppo.py --study ppo --jobs 6
python scripts/ppo_expert/evaluate_ppo.py --study recovery --modes own,topk --jobs 6
```

Each run plays the 10 unseen scenarios with 3 seeds of the opponent, in two modes (`--modes`):

- `own`: its training loop, greedy, without simulation;
- `topk`: the inference of `ExpertAgentRL` (its heuristics, and the 20 preferred actions simulated in danger);
- `danger` (optional): the heuristics, and the greedy policy in danger (for `raw`, its network asked in states it was
  not trained on).

The gap between `own` and `topk` is what the simulation at inference still adds: if it is small, the policy has
learned what the simulation did for it. References: do nothing, and the heuristics alone.

## What a run contains

`local_data/ai4realnet_small/PPOExpert/<study>_<variant>_s<seed>/`:

| File | Content |
|---|---|
| `run.json` | variant, configuration, scenarios (train / eval / unseen), git commit, host, status, statistics |
| `eval.csv` | every `--eval_every` decisions, the greedy policy in its training loop on the 10 evaluation scenarios |
| `eval_heuristics.csv`, `eval_do_nothing.csv` | the references on the same scenarios |
| `windows.csv` | one row per PPO update: decisions, environment steps, episodes and their length, recoveries played by the heuristics, labels of the teacher by kind and how often the greedy policy agrees with them, imitation loss, expert outputs chosen, expert queries and time |
| `episodes.csv`, `progress.csv` | episode lengths; the logger of stable-baselines3 |
| `model/` | `ppo.zip` and `actions.npz` (the action list of the run, to rebuild it) |
| `eval_unseen_<mode>.csv` | written by `evaluate_ppo.py` |
