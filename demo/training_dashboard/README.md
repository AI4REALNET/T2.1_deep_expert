# DeepQExpert training dashboard: exploring with the expert vs. at random

This demo compares trainings of the DeepQExpert agent on `l2rpn_case14_sandbox` that only differ by how they explore:

| Variant | When the agent explores (probability $\varepsilon$) and the grid is stressed | Explored among (case14) |
|---|---|---|
| `expert` | with probability $\varepsilon_2$, one of the actions proposed by the expert ([ExpertOp4Grid](https://github.com/Mleyliabadi/ExpertOp4Grid)), else a random action | ~10 actions |
| `zone` | with probability $\varepsilon_2$, a random action among those that change one of the 2 substations ranked first by the expert, else a random action | ~57 actions |
| `baseline` | a random action of the whole action space ($\varepsilon_2 = 0$: the expert is never queried) | 179 actions |
| `oracle` | as `baseline`; with `--teach_unlabelled`, taught by the best of all its actions where the rules stop (see [below](#fixed-rules-and-the-rules-as-teacher)) | 179 actions |

Everything else is identical: network, training parameters, scenarios and seeds. With the same seed the random draws
are the same in all variants, so two runs only differ from the first time the expert acts.

The runs are trained without display (on a HPC cluster for instance), recorded on disk, and replayed afterwards in the
dashboard.

## How the expert exploration works

At each training step:

1. with probability $1-\varepsilon$, the agent exploits: it takes the action of highest Q-value;
2. else it explores. If a line is loaded at `expert_rho_threshold` or more, with probability $\varepsilon_2$ the expert
   is queried and the agent takes one of its actions at random;
3. else, or if the expert has nothing to propose, the agent takes a random action of its action space.

- $\varepsilon$ decreases from `initial_epsilon` (0.4) to `final_epsilon` in `step_for_final_epsilon` steps (100k).
- $\varepsilon_2$ decreases slowly, from `initial_epsilon2` (0.6) to `final_epsilon2` (0.3) over the whole training
  (`step_for_final_epsilon2`, by default `--iterations`).
- What the expert proposes depends on the state:
  - **a line is overloaded** ($\rho > 1$): the expert studies the lines loaded at `max(expert_rho_threshold, 0.99)` or
    more, and its actions of simulated score 3 or 4 are kept (rule `overload`, as before);
  - **no line is overloaded yet** (possible when `expert_rho_threshold < 1`, for instance 0.8): ExpertOp4Grid cannot
    score its actions, its score needs an overload. The expert studies the most loaded line, and an action is kept if,
    simulated, it lowers the maximum $\rho$ of the grid by at least `expert_min_relief` (0.05) without game over nor
    new overload (rule `preventive`).

The actions of the expert are those of the action space of the agent (179 topological actions on case14), so all
variants choose in the same set: the expert only changes *which* actions are tried while exploring.

**The `zone` variant** follows the zone of the expert rather than its actions. The expert is queried in the same way,
and the zone is made of the substations it studies, in the order AlphaDeesp ranks them (most promising first). Only the
`--expert_zone_size` first ones are kept (2 by default, 0 for all): the whole zone is about 5 of the 14 substations,
but it usually contains the largest ones and covers about 55% of the actions, almost a random exploration. With the 2
first substations, the agent explores about 32% of the actions, which contain an action of the expert in 94% of the
states (measured at a 0.8 threshold). As the zone does not depend on the score of the expert, it is also defined
when no line is overloaded.

### Changes to the agent made for this comparison

Some of them change the training, so these runs are not comparable with the released model `models-v1`:

- the greedy action is the one of highest Q-value (`argmax(Q)`), and no longer of highest `|Q|`, which could pick
  the action the network rates worst;
- the target network of the Double DQN has its own weights: it was built on the layers of the trained network, so it
  was the same network and did not stabilise the training (this comes from l2rpn-baselines);
- the update of the target network works with Keras 3 (the l2rpn-baselines one fails at the first training step);
- $\varepsilon_2$ decreases along the training instead of staying constant, and the threshold of the expert is a
  parameter, with the `preventive` rule below 1;
- the expert no longer prints at each call, and its failures fall back to a random exploration instead of stopping
  the training.

## Train the runs

### Locally

From the root of the repository:

```bash
python demo/training_dashboard/run_training.py --variant expert   --seed 0
python demo/training_dashboard/run_training.py --variant baseline --seed 0
```

Each call trains one agent and writes it in `local_data/l2rpn_case14_sandbox/DeepQExpert/<study>_<variant>_s<seed>/`
(`demo_expert_s0`, `demo_baseline_s0`...). An existing run is not replaced unless `--overwrite` is given.
`python demo/training_dashboard/run_training.py --help` lists all the options; the main ones:

| Option | Default | |
|---|---|---|
| `--iterations` | 1000000 | training steps, as the released model |
| `--study` | `demo` | prefix of the run names, to keep several comparisons apart |
| `--expert_rho_threshold` | 0.99 | the expert is queried when a line is loaded at this value or more |
| `--initial_epsilon2`, `--final_epsilon2` | 0.6, 0.3 | slow decay of $\varepsilon_2$ (expert and zone variants) |
| `--expert_zone_size` | 2 | substations ranked first by the expert kept in the zone (zone variant, 0 for all) |
| `--step_for_final_epsilon` | 100000 | steps for $\varepsilon$ to reach its final value (all variants) |
| `--final_epsilon` | 0.00025 | final value of $\varepsilon$, kept until the end (all variants) |
| `--update_freq` | 128 | training steps between two updates of the network |
| `--obs_attrs` | `rho` | attributes of the observation given to the network, e.g. `rho,topo_vect,line_status` |
| `--reward` | `l2rpn` | `l2rpn`, `l2rpn_scaled` or `margin`, see [Reward](#reward) |
| `--sizes` | `800,800,800,494,494,494` | sizes of the hidden layers of the network |
| `--tau` | 0.01 | rate of the update of the target network after each update of the network |
| `--huber_delta` | 0 | if > 0, Huber loss of this threshold instead of the squared error |
| `--max_grad_norm` | none | if set, the global norm of the gradients is clipped to this value |
| `--bootstrap_truncation` | off | an episode stopped by the curriculum or the end of the scenario is not stored as a game over |
| `--n_step` | 1 | n-step returns: the target sums the next n rewards before the value of the state reached n steps later |
| `--reconnect` | off | fixed rule: reconnect a disconnected line as soon as possible, see [Fixed rules](#fixed-rules-and-the-rules-as-teacher) |
| `--rule_weight` | 0 | if > 0, the rules teach the network, weight of their loss |
| `--rule_margin` | 1 | margin of the rule action over the other Q-values, in reward units |
| `--rule_rho_safe` | 0.8 | a substation is put back in its reference topology if the max $\rho$ stays below this value |
| `--rule_rho_danger` | 0.95 | the rules give a label only if their action keeps the max $\rho$ below this value |
| `--epsilon_unlabelled` | none | exploration that depends on the state: in the states without label, explore with probability $\max(\varepsilon, \text{this value})$ |
| `--teach_unlabelled` | off | in the states without rule label, the label is the best simulated action of the expert (`expert`), of its zone (`zone`) or of all the actions (`oracle`); none for `baseline` |
| `--teacher_horizon` | 0 | with `--teach_unlabelled`: judge the candidates over this number of steps instead of the next one, see [below](#fixed-rules-and-the-rules-as-teacher) |
| `--teacher_top` | 5 | with `--teacher_horizon`: number of candidates judged over the horizon |
| `--rule_revert_danger` | off | one more label of the rules (training only): when do nothing leaves the grid in danger, put back the substation whose return lowers the max $\rho$, see [below](#fixed-rules-and-the-rules-as-teacher) |
| `--teacher_no_radial` | off | with `--teach_unlabelled`: the teacher never labels an action that leaves a generator or a load on a bus fed by a single line (the agent can still play them) |
| `--train_filter` | `.*((03)\|(72)\|(57))$` | regular expression on the names of the training scenarios (31 by default) |
| `--eval_every` | 20000 | steps between two evaluations of the greedy policy |
| `--snapshot_every` | 250 | steps between two sampled decisions (see below) |

The defaults are those of the released model. With them, the network is updated only every 128 steps (about 7,700
updates in 1M steps), sees only the line loads, and $\varepsilon$ is almost 0 after 50k steps: in the first studies,
the greedy policies end up playing one fixed topology and survive about as long as "do nothing". `--update_freq 4`
(32 times more updates, about 3 times slower), `--obs_attrs rho,topo_vect,line_status` and `--final_epsilon 0.01`
address these three points. The attributes of the observation are not scaled: prefer those of order 1 (`rho`,
`topo_vect`, `line_status`, `time_before_cooldown_sub`...) to powers in MW.

These options alone make it worse (pilots of 500k steps, 3 seeds): with 32 times more updates, the squared error, a
large network and a target network that follows the trained one after about 100 updates, the Q-values diverge (up to
13 times the maximum possible return with `margin`). The differences between the actions are then smaller than the
errors on the values, and the greedy policy changes the topology 25 to 80 times per scenario, mostly on noise. The
next options make the learning stable and teach the network when not to act.

### Fixed rules and the rules as teacher

The rules are in [`ExpertAgent/DeepQExpert/rules.py`](../../ExpertAgent/DeepQExpert/rules.py), the same for all the
variants:

- **reconnection** (`--reconnect`), a fixed rule: a disconnected line is reconnected as soon as its cooldown is over,
  if its simulation ends without game over. It is added to the action of the network, in training and in evaluation.
  The action space of the network has no line action, so without it a line tripped by an overload stays out until the
  end of the episode.
- **teacher** (`--rule_weight` > 0): at each step, the rules give the action they would take, from the 179 actions of
  the network: put a substation back in its reference topology (all on bus 1) if the simulation keeps the max $\rho$
  below `--rule_rho_safe`, else do nothing. The action is a label of the transition only if the rules solve the
  situation: its simulation ends without game over and with the max $\rho$ below `--rule_rho_danger`. The network is
  trained with the large margin loss of DQfD (Deep Q-learning from Demonstrations) on top of the temporal difference
  loss:

  $$L = \mathrm{Huber}(\text{TD error}) + \lambda \left[\max_a \big(Q(s,a) + m\,\mathbb{1}_{a \neq a_R}\big) - Q(s,a_R)\right]$$

  with $a_R$ the label, $\lambda$ `--rule_weight` and $m$ `--rule_margin` (on the labelled transitions only). The
  Q-value of the rule action is pushed above the others by $m$, but it is a preference, not a constraint: when
  another action really leads to a better return, the temporal difference wins and the network learns to deviate.
  When the grid is stressed and the rules do not relieve it, there is no label: the network learns from the reward
  only, and this is where the expert exploration acts. The margin is in reward units: use it with a reward between 0
  and 1 (`margin` or `l2rpn_scaled`).

The evaluation plays the greedy network alone (plus the reconnection with `--reconnect`): the dashboard shows what the
network has learned. "Rules alone" (reconnection, back to the reference topology, else do nothing) is a second
reference, next to "do nothing": the network has to beat it.

**Exploration that depends on the state** (`--epsilon_unlabelled`). In the pilots (500k steps, 3 seeds), the teacher
makes the training stable: the greedy network takes the rule action in 90 to 97% of the labelled states and survives
at least as long as "do nothing" (1026 to 1166 steps on average at the end, against 1026), while without the teacher
it falls to 300 to 500 steps. Its gains come from the few states without label (about 2% of the states after 100k
steps: overloads that the rules do not relieve), for instance scenario 0003 (1083 steps instead of 2). But
$\varepsilon$ is then 0.01, so the agent hardly explores there. With `--epsilon_unlabelled 0.3`, it explores with
probability $\max(\varepsilon, 0.3)$ in the states without label, and with $\varepsilon$ elsewhere, where the
teacher already says what to do. $\varepsilon_2$ applies to these explorations: the expert and zone variants are then
compared where the rules stop. `windows.csv` counts these states (`n_unlabelled`) and the explorations made there
(`n_explore_unlabelled`).

**Teacher of the states the rules do not solve** (`--teach_unlabelled`). With the targeted exploration (study
`targeted`, 5 seeds), the agents explore there about 10 times more, but all the variants still end near "do nothing"
(1044 to 1122 steps on average). Yet these states can be solved with a few actions: on the 10 evaluation scenarios,
the rules plus, in each state without label, the best simulated action survive much longer:

| Reference policy (simulated, one step ahead) | Steps survived (mean) | Scenarios survived to the end |
|---|---|---|
| do nothing = rules alone | 1026 | 2 / 10 |
| rules + best action of the expert | 1762 | 7 / 10 |
| rules + best of the 179 actions | 2016 | 10 / 10 (3 to 18 interventions per scenario) |

The network does not find these few actions by exploring (1 to 2% of the states, one good action among 179). With
`--teach_unlabelled`, they get a label too, with the same margin loss as the rules: the action of lowest simulated
maximum $\rho$ among the actions of the expert (`expert` variant), of the actions of its zone (`zone`) or of all
the actions (`oracle`), if it does better than do nothing. The `baseline` keeps no label there. The expert and zone
variants then use the expert twice: to explore and to teach (one query per state, reused). On case14 the expert is
not cheaper than simulating the 179 actions (about 0.25 s per query); on larger grids, simulating every action is no
longer possible, while the expert keeps proposing a few candidates. `windows.csv` counts these labels
(`n_teacher_labelled`), the greedy decisions on them and those taking the label (`n_exploit_teacher`,
`n_teacher_agree`), and the cost of the teacher (`teacher_queries`, `teacher_simulations`, `teacher_time`).

**Results of the teacher, and why it must look further than one step.** Study `taught` (5 seeds per variant,
500k steps, 199 training scenarios), greedy policies evaluated by [`evaluate.py`](#evaluate-on-unseen-scenarios) on
50 scenarios that none of them saw in training:

| Policy (study `taught`, 50 unseen scenarios) | Steps survived (mean, 5 seeds) | Scenarios survived to the end | Better / worse than do nothing (scenarios) | Actions used |
|---|---|---|---|---|
| do nothing = rules alone | 1092 | 11 | – | – |
| baseline | 1092 (all seeds) | 11 | 0–1 / 0 | almost none |
| **expert** | **1421** (all seeds) | **24** | **32 / 0** | 80, then back with 69 |
| zone | 903 ± 30 | 6–10 | 13–16 / 25–28 | 138, then back with 84 |
| oracle | 893 ± 60 | 5–9 | 12–15 / 25–31 | 138, then back with 84 |

The expert agents learned one move: split substation 4 (action 80) when the max $\rho$ reaches about 0.93, and put
it back (the revert label of the rules) about 100 steps later, when the load has dropped. The zone and oracle agents
learned action 138 (a split of substation 5) instead: its simulated max $\rho$ one step ahead is the lowest, which
is what their teacher measures, but it can end in a game over later (see the study `lookahead` below for the
mechanism). The reference "rules + best of the 179 actions" above survives because it simulates again at every step
and leaves 138 in time; a network that has learned 138 does not. Two options were tried first:

- **The teacher judges an action over several steps** (`--teacher_horizon`, e.g. 12 steps = 1 hour). The
  `--teacher_top` candidates of lowest simulated max $\rho$ at the next step are played, then do nothing, in a
  forecast environment built from the observation (`obs.get_env_from_external_forecasts`) with the *real* next
  injections of the scenario. The label is the candidate that survives the most steps, then of lowest max $\rho$ over
  them, if it does better than do nothing over the same steps. The teacher sees the future, the network does not: it
  only learns from the labels, as from an oracle in imitation learning. The same criterion holds for the expert, zone
  and oracle teachers: they only differ by their candidates, which makes the comparison with the oracle fair. On 322
  states without rule label of 6 training scenarios, the look-ahead changes 25% of the labels of the oracle; 3.4% of
  its one-step labels end in a game over within the hour. It costs about 0.1 s per query (12-step rollouts of 6
  actions at about 1 ms per step). `windows.csv` counts the steps played (`teacher_lookahead_steps`). The labels of
  the rules (do nothing, back to the reference topology) are unchanged.
- **n-step returns** (`--n_step`, e.g. 5): the target of a transition is the discounted sum of its next n rewards plus
  $\gamma^n$ times the value of the state reached n steps later (fewer at the end of an episode). With the one-step
  target, a game over two steps after an action needs several updates, in states that were visited, to reach the
  Q-value of the action; with n-step returns it reaches it in one. The returns are those of the actions actually
  played (with exploration), as in Rainbow: a small bias, for a faster propagation.

**Results of the look-ahead, and the trap of action 138.** Study `lookahead` (the same with `--teacher_horizon 12
--n_step 5`), 50 unseen scenarios:

| Policy (50 unseen scenarios) | `taught` | `lookahead` | Actions used |
|---|---|---|---|
| do nothing = rules alone | 1092 | 1092 | – |
| baseline | 1092 | 1090 ± 4 | almost none |
| expert | 1421 (32 / 0) | 1415 ± 6 (31–32 / 0–1) | 80 + 69 |
| zone | 903 ± 30 | 833 ± 29 | 138 + 84 |
| oracle | 893 ± 60 | 859 ± 39 | 138 + 84 |

No gain, for 1.6 to 2 times the training time. Replaying the zone agents shows why:

- **They play 138 where the teacher is not asked.** At a max $\rho$ of 0.90 to 0.94, do nothing keeps the grid
  below `--rule_rho_danger`: the rules give the label "do nothing", and the network overrides it with 138, learned
  in the more stressed states nearby where the teacher labels it. Greedy, the network takes the teacher label in
  only 8 to 17% of the states without rule label.
- **The cost of 138 comes about 45 steps later, beyond any horizon tried.** 138 leaves generator 3 on a bus fed by
  line 7 alone. For the next hour it is better than do nothing (max $\rho$ 0.906 against 0.960, scenario 0010), so
  the 12-step look-ahead approves it. When generator 3 ramps up (15.6 to 24.6 MW), all its power goes through line
  7, which overloads (0.83 to 1.03) and trips: the generator is cut off ("non connected grid") at step 424, where
  do nothing reaches 515 (line 7 at 0.69 in the reference topology).
- **The rules do not undo it**: they put a substation back only if its max $\rho$ then stays below
  `--rule_rho_safe` (0.8); here it would be 0.89. Putting substation 5 back at step 419 saves the scenario.

70 of the 179 actions leave a generator or a load on a bus fed by a single line ("radial" topologies, among them
138 and several frequent labels of the look-ahead teacher: 71, 87, 88, 147); 80, 69 and 84 are not. Two options keep
the expert knowledge on the side of the training, so that what the network does in evaluation is what it learned:

- **`--rule_revert_danger`**: one more label of the rules. When do nothing leaves the grid in danger (game over or
  max $\rho$ above `--rule_rho_danger`), the label is the return of a substation to its reference topology that
  lowers the max $\rho$ the most, even above `--rule_rho_safe`. It takes priority over the teacher of the states
  without label. Nothing forces it at play time: `windows.csv` counts these labels and how often the greedy network
  takes them (`n_label_danger`, `n_exploit_danger`, `n_danger_agree`), and `evaluate.py --with_revert_danger`
  measures what the network did not learn of it (the network alone against the network plus the rule at play time).
- **`--teacher_no_radial`**: the teacher never labels a radial action. The agent keeps the 179 actions and can still
  play them: whether it learns to avoid them is part of the result. Removing them from the action space would be a
  heuristic of the designer, not something learned.

**Scenarios.** The training uses the 31 scenarios of `--train_filter` (by default those of
`ExpertAgent/DeepQExpert/train.py`), and the evaluation the first 10 scenarios of the environment (0000 to 0009):
9 of them are not training scenarios, only 0003 is. `run.json` gives both lists (`train_chronics`,
`eval_chronics_unseen`). To train on more scenarios, none of them evaluated, for instance 199:
`--train_filter '^(?!000).*[27]$'` (the cache of the scenarios takes about 0.6 MB each).

### Reward

| `--reward` | Per step | At game over |
|---|---|---|
| `l2rpn` | grid2op `L2RPNReward`: sum over the lines of $1-\min(\rho,1)^2$, between 0 and the number of lines (20) | 0 |
| `l2rpn_scaled` | the same divided by the number of lines, between 0 and 1 | 0 |
| `margin` | 1 while every line is loaded at 80% or less, decreasing to 0 when the most loaded one reaches 120% | -1 |

`l2rpn` gives Q-values in the thousands (about 16 per step, discount 0.99), while an action only changes the loads of a
few lines: the differences between actions are small compared with the values to learn. An overloaded line counts 0
whatever its overload, and a disconnected line counts as a line without flow, i.e. fully satisfactory. `l2rpn_scaled`
only changes the scale; `margin` follows the most loaded line, the one that endangers the grid, and penalises the game
over. The rewards are defined in [`ExpertAgent/DeepQExpert/rewards.py`](../../ExpertAgent/DeepQExpert/rewards.py).

### On a HPC cluster (Slurm)

1. **Install**, on the cluster, the repository and its prerequisites as in the main [README](../../README.md)
   (ExpertOp4Grid, l2rpn-baselines, lightsim2grid). Install this package in editable mode, so that the runs go to the
   `local_data` folder of the repository:
   ```bash
   pip install -e .
   ```
   Otherwise set `EXPERTAGENT_LOCAL_DATA` to the folder to use, for instance in `slurm_train.sh`.
2. **Download the environment** on the login node (compute nodes often have no internet access):
   ```bash
   python -c "import grid2op; grid2op.make('l2rpn_case14_sandbox')"
   ```
   It goes to `~/data_grid2op`; use `--data_dir` if it is somewhere else.
3. **Check** with a short run that everything works:
   ```bash
   python demo/training_dashboard/run_training.py --variant expert --seed 0 --study test --iterations 2000 --eval_every 1000
   ```
4. **Submit** the 15 trainings (3 variants × 5 seeds) as a job array, after adapting the `#SBATCH` lines of
   [`slurm_train.sh`](slurm_train.sh) (partition, qos, time) and the activation of your python environment.
   Options given after the script go to every run:
   ```bash
   mkdir -p slurm_logs
   sbatch demo/training_dashboard/slurm_train.sh --expert_rho_threshold 0.8 --study demo80
   ```
   To train only some variants, set `VARIANTS` and an `--array` of (number of variants × 5) tasks, for instance
   to add the zone variant to a study trained before it existed:
   ```bash
   VARIANTS="zone" sbatch --array=0-4 demo/training_dashboard/slurm_train.sh --expert_rho_threshold 0.8 --study demo80
   ```
   A longer exploration phase, the same for all the variants:
   ```bash
   sbatch demo/training_dashboard/slurm_train.sh --expert_rho_threshold 0.8 --step_for_final_epsilon 300000 --study demo80_long
   ```
   With the stable learning and the rules (see [Fixed rules](#fixed-rules-and-the-rules-as-teacher)), a pilot of
   the baseline variant, 3 seeds, 500k steps, first with the line loads only, then with the topology:
   ```bash
   COMMON="--expert_rho_threshold 0.8 --iterations 500000 --final_epsilon 0.01 --update_freq 16 --reward margin \
       --sizes 256,256,256 --tau 0.001 --huber_delta 1 --max_grad_norm 10 --bootstrap_truncation \
       --reconnect --rule_weight 1 --rule_margin 1"
   VARIANTS="baseline" SEEDS="0 1 2" sbatch --array=0-2 demo/training_dashboard/slurm_train.sh $COMMON --study rules_rho
   VARIANTS="baseline" SEEDS="0 1 2" sbatch --array=0-2 demo/training_dashboard/slurm_train.sh $COMMON \
       --obs_attrs rho,topo_vect,line_status --study rules_obs
   ```
   The comparison of the 3 variants (15 runs) with the exploration that depends on the state:
   ```bash
   sbatch demo/training_dashboard/slurm_train.sh $COMMON --obs_attrs rho,topo_vect,line_status \
       --epsilon_unlabelled 0.3 --study targeted
   ```
   The 4 variants (20 runs) with the teacher of the states the rules do not solve, on 199 training scenarios:
   ```bash
   VARIANTS="expert zone baseline oracle" sbatch --array=0-19 demo/training_dashboard/slurm_train.sh $COMMON \
       --obs_attrs rho,topo_vect,line_status --epsilon_unlabelled 0.3 --teach_unlabelled \
       --train_filter '^(?!000).*[27]$' --study taught
   ```
   The same with the teacher that looks 12 steps ahead and 5-step returns:
   ```bash
   VARIANTS="expert zone baseline oracle" sbatch --array=0-19 demo/training_dashboard/slurm_train.sh $COMMON \
       --obs_attrs rho,topo_vect,line_status --epsilon_unlabelled 0.3 --teach_unlabelled \
       --teacher_horizon 12 --n_step 5 --train_filter '^(?!000).*[27]$' --study lookahead
   ```
   The same as `taught` (one-step teacher) with the revert label in danger and a teacher that avoids the radial
   topologies:
   ```bash
   VARIANTS="expert zone baseline oracle" sbatch --array=0-19 demo/training_dashboard/slurm_train.sh $COMMON \
       --obs_attrs rho,topo_vect,line_status --epsilon_unlabelled 0.3 --teach_unlabelled \
       --rule_revert_danger --teacher_no_radial --train_filter '^(?!000).*[27]$' --study safe
   ```
   Define `COMMON` in the same shell as `sbatch` (check with `echo "$COMMON"`): if it is empty, the runs stop at once
   with `error: --teach_unlabelled needs --rule_weight > 0`.
   Keep the single quotes around the filter: `!` and `$` must reach python unchanged.
   Each run prints one line every 1000 steps in `slurm_logs/`, and `run.json` gives its status
   (`running`, `finished` or `failed: ...`).

   Resources: CPU only, 4 cores and 8 GB per run. On a laptop CPU (4 threads per run), a run of 1M steps takes
   about 3 to 4 hours: ~150 training steps per second, up to 85 s per evaluation (50 evaluations), and 0.2 to 0.3 s
   per expert query (about 1000 to 2000 queries, almost all in the first 100k steps, while $\varepsilon$ is high).
   The script asks for 1 day to keep a margin on slower cores. Progress goes to `slurm_logs/*.out`, errors and tracebacks to `slurm_logs/*.err`.

5. **Copy the runs back** to your machine. The dashboard needs the recordings only; `evaluate.py` also needs the
   trained networks (`model/`, about 27 MB per run, without the target network):
   ```bash
   rsync -av --exclude logs/ --exclude work/ --exclude '*_target.h5' \
       <user>@<cluster>:<path>/T2.1_deep_expert/local_data/l2rpn_case14_sandbox/DeepQExpert/ \
       local_data/l2rpn_case14_sandbox/DeepQExpert/
   ```
   Add `--exclude model/` if you only use the dashboard, remove `--exclude logs/` to get the tensorboard logs.

A run cannot be resumed: if a job reaches its time limit, train it again with `--overwrite` and more time.

## What a run contains

| File | Content |
|---|---|
| `run.json` | variant, seed, all the parameters, git commit, host, status and duration |
| `grid.json` | the grid (substations, lines, layout), to draw it without grid2op |
| `episodes.csv` | one row per training episode: length, reward, how it ended (`game_over`, or `cap` when the curriculum of the training stops it), scenario, number of actions exploited / explored at random / explored from the expert |
| `windows.csv` | one row per 1000 steps: $\varepsilon$, $\varepsilon_2$, loss, explorations, stressed states, expert queries and their time; mean highest Q-value of the decisions; with the rules: temporal difference and margin losses, labelled steps (`n_labelled`, `n_label_revert`), greedy decisions on a labelled step and those taking the label (`n_exploit_labelled`, `n_rule_agree`), reconnections, states without label and explorations there (`n_unlabelled`, `n_explore_unlabelled`); labels of the teacher of these states and their cost (`n_teacher_labelled`, `n_exploit_teacher`, `n_teacher_agree`, `teacher_queries`, `teacher_simulations`, `teacher_time`, `teacher_lookahead_steps`); with `--rule_revert_danger`, its labels, the greedy decisions on them and those taking them (`n_label_danger`, `n_exploit_danger`, `n_danger_agree`) |
| `decisions.jsonl` | snapshots of single decisions: state of the grid ($\rho$, lines in service), action, how it was chosen, zone of interest of the expert, distance between the action and the zone; with the rules, their label and whether a line was reconnected |
| `eval.csv` | every `--eval_every` steps, the greedy policy (no exploration, with the reconnection if `--reconnect`) played on 10 fixed scenarios for one week (2016 steps): steps survived and reward |
| `eval_do_nothing.csv` | the same for "do nothing", as reference |
| `eval_rules.csv` | with `--reconnect` or `--rule_weight`, the same for the rules alone, as second reference |
| `model/`, `logs/` | the trained network and the tensorboard logs |
| `eval_unseen.csv` | written by `evaluate.py`: the final greedy policy on scenarios none of the runs of the study saw in training: steps survived, reward, actions taken (other than do nothing) |
| `eval_unseen_do_nothing.csv`, `eval_unseen_rules.csv` | the same for the two references (first run of the study only) |
| `eval_unseen_revert_danger.csv`, `eval_unseen_rules_danger.csv` | with `evaluate.py --with_revert_danger`: the network plus the revert rule in danger at play time (`n_rule_overrides`: steps where the rule replaced the action of the network), and the rules alone with it (first run only) |

A decision is recorded at every exploration guided by the expert (`"reason": "expert"`), and, in all variants, at the
first stressed step every `--snapshot_every` steps (`"reason": "sample"`): the sampled decisions are the ones to
compare between variants. Their zone of interest is the one the expert computed for the decision when it was
queried, else it is computed for the snapshot only (`"zone_from": "shadow"`), without changing the training.

The convergence is measured on `eval.csv`: the training episodes are shortened by a curriculum (10 steps at first,
then longer as the agent succeeds), so their length is not comparable along the training.

## Evaluate on unseen scenarios

`eval.csv` follows the training on 10 scenarios. To check that a result is not a fit to these 10, evaluate the final
networks of a study on more scenarios, none of them a training or an evaluation scenario of its runs:

```bash
python demo/training_dashboard/evaluate.py --study taught --jobs 4                    # 50 scenarios by default
python demo/training_dashboard/evaluate.py --study taught --runs taught_expert_s0 --n_scenarios 100
```

Each run plays its greedy policy (with the reconnection if it trained with it) for one week (2016 steps) on each
scenario, as well as do nothing and the rules alone. It prints, per run and per variant, the mean steps survived, the
scenarios survived to the end, the scenarios where it does better or worse than do nothing, and the actions it uses;
the summary also goes to `<study>_eval_unseen.csv`, next to the runs. A policy already evaluated on the same scenarios
is not played again (`--overwrite` to replay it). About 5 minutes per run and per process for 50 scenarios.

The policy evaluated is the network alone: the expert knowledge is meant to be learned in training. As a diagnostic,
`--with_revert_danger` also plays each run with the revert rule in danger applied at play time (and the rules alone
with it): if the network alone is close to the network plus the rule, it learned the rule; the gap is what it did not
learn.

## Dashboard

```bash
pip install -r demo/training_dashboard/requirements.txt   # dash, dash-bootstrap-components, plotly, pandas
python demo/training_dashboard/app.py                      # then open http://127.0.0.1:8050
```

It reads the runs of `local_data/l2rpn_case14_sandbox/DeepQExpert/` (`--runs_dir` to read them elsewhere) and groups
them by study. It rereads the files every minute, so it can also follow runs still being copied or trained.

- **Summary**: for each variant, the steps survived by the greedy policy at the last evaluation (mean ± standard
  deviation over the seeds), the number of expert explorations and the training time per run.
- **Convergence**: steps survived by the greedy policy along the training, mean over the seeds with the min–max band,
  "do nothing" (and "rules alone" when the study uses the rules) as reference. Against training steps, or training
  time: the expert costs computation time, and the comparison should hold on both.
- **Does the network learn the rules?**: when the rules give an action, share of the greedy decisions that take it.
- **Where the rules stop**: in the states without rule label, share of the greedy decisions taking the action of the
  teacher (with `--teach_unlabelled`), and explorations made there.
- **Are the Q-values sound?**: mean highest Q-value of the decisions; above the maximum return ($1/(1-0.99) = 100$
  with a reward between 0 and 1), the training diverged.
- **How the agents explore**: explorations per 1000 steps, guided by the expert or random, per variant.
- **Does the learned policy act where the expert would?**: share of the sampled greedy decisions on a stressed grid
  whose action changes a substation of the expert zone.
- **Replay**: for one seed, the agents of the study side by side at the training step of the slider (▶ to play): the grid
  with the line loads, the expert zone and the substations changed by the agent, and how the action was chosen.
