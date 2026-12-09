# DeepQExpert: a DQN agent taught by the expert

DeepQExpert is a deep Q-network that controls the topology of the grid (179 bus configurations of
`l2rpn_case14_sandbox`). The expert knowledge is used **during training only**: as labels in the loss of the network
(fixed rules, and a teacher built on ExpertOp4Grid in the stressed states) and to guide its exploration. At play time,
the network alone chooses the action (highest Q-value), plus the reconnection of the lines.

This page gives the minimal commands to train the agent and compare it with **do nothing** and with the **oracle**
(the same agent taught by the best of all its actions). Python 3.12, with the package installed (`pip install -e .`
from the root of the repository) and the environment `l2rpn_case14_sandbox` downloaded by grid2op.

## Variants

All the variants share the network, the reward, the rules and the training parameters. They differ in their
exploration and in the teacher of the states the rules do not solve:

| Variant | Exploration | Label where the rules give none |
|---|---|---|
| `expert` | actions proposed by ExpertOp4Grid | best simulated action of the expert |
| `oracle` | random | best simulated action among the 179 (reference, costly) |
| `zone` | actions of the substations studied by the expert | best simulated action of this zone |
| `baseline` | random | none: learns from the reward only |

## 1. Train

One call trains one agent (one variant, one seed). `--preset safe` gives all the options of the reference study:

```bash
python ExpertAgent/DeepQExpert/train_variant.py --preset safe --variant expert --seed 0
python ExpertAgent/DeepQExpert/train_variant.py --preset safe --variant oracle --seed 0
python ExpertAgent/DeepQExpert/train_variant.py --preset safe --variant baseline --seed 0   # optional, without teacher
```

Each run trains 500,000 steps on 199 scenarios, about 1 to 1.5 hours with 4 CPU threads (`--threads 4`; no GPU
needed). It is written in `local_data/l2rpn_case14_sandbox/DeepQExpert/safe_<variant>_s<seed>/`: `run.json` (all the
parameters, status), `model/` (the network), and recordings of the training, among them `eval.csv` (the greedy policy
on 10 fixed scenarios every 20,000 steps, with `eval_do_nothing.csv` as reference). Options given after the preset
replace its values, for instance `--iterations 100000` for a shorter run, or `--seed 1` for another seed.

## 2. Compare with do nothing and the oracle

```bash
python ExpertAgent/DeepQExpert/evaluate_unseen.py --study safe --jobs 4
```

It plays the final network of every finished run of the study, and two references, *do nothing* and *the rules
alone*, on 50 scenarios that none of the runs saw (neither in training nor in the evaluations along training), for
one week each (2016 steps). It prints, per run and per variant, the mean number of steps survived, the scenarios
survived to the end, the scenarios where the agent does better or worse than do nothing, and the actions it uses. The
summary is written in `safe_eval_unseen.csv` next to the runs, and the results of each run in its `eval_unseen.csv`.

Reference results (5 seeds per variant):

| Policy, 50 unseen scenarios | Steps survived (mean, out of 2016) | Scenarios survived to the end |
|---|---|---|
| do nothing = rules alone | 1092 | 11 |
| baseline | 1092 | 11 |
| expert | 1421 | 24 (better than do nothing in 32, never worse) |
| oracle | 1441 (1421 to 1522 depending on the seed) | 24 to 28 |
| zone | 1421 | 24 |

## Main options

`--preset safe` stands for the options below; any of them can be changed on the command line.

| Option | Value in `safe` | Meaning |
|---|---|---|
| `--variant` | (required) | `expert`, `oracle`, `zone` or `baseline` |
| `--seed` | 0 | random seed |
| `--iterations` | 500000 | training steps |
| `--train_filter` | `^(?!000).*[27]$` | regular expression of the training scenarios (199) |
| `--obs_attrs` | `rho,topo_vect,line_status` | observation of the network (97 values) |
| `--sizes` | `256,256,256` | hidden layers |
| `--reward` | `margin` | reward of the margin of the most loaded line, -1 at game over |
| `--update_freq`, `--tau`, `--huber_delta`, `--max_grad_norm` | 16, 0.001, 1, 10 | one update every 16 steps, target network, Huber loss, gradient clipping |
| `--bootstrap_truncation` | on | an episode cut by the curriculum is not a game over |
| `--final_epsilon` | 0.01 | exploration $0.4 \to 0.01$ over 100k steps |
| `--expert_rho_threshold` | 0.8 | the expert is queried when a line is loaded at 80% or more |
| `--epsilon_unlabelled` | 0.3 | more exploration in the states the rules do not solve |
| `--reconnect` | on | a disconnected line is reconnected as soon as possible (also at play time) |
| `--rule_weight`, `--rule_margin` | 1, 1 | weight and margin of the large margin loss (DQfD) towards the labels |
| `--teach_unlabelled` | on | the teacher of the variant labels the states the rules do not solve |
| `--teacher_no_radial` | on | the teacher never labels an action that leaves a generator or a load on a bus fed by a single line |
| `--rule_revert_danger` | on | label: put a substation back in its reference topology when the grid is in danger |

`python ExpertAgent/DeepQExpert/train_variant.py --help` lists all the options. `evaluate_unseen.py
--with_revert_danger` also plays each run with the "revert in danger" rule applied at play time, to measure how much
of this rule the network did not learn.

## How the expert knowledge is learned

At each training step, the rules (put a substation back in its reference topology, or do nothing) or, where they
give none, the teacher of the variant, give a label: an action the network should prefer. The agent still plays its
own action (greedy or exploring); the label is stored with the transition in the replay buffer, and the network is
updated with

$$\mathcal{L} = \mathcal{L}_\text{TD} + \lambda \, \frac{1}{|\mathcal{B}_\ell|}\sum_{i \in \mathcal{B}_\ell}
\Big[\max_a \big(Q(s_i,a) + m\,\mathbb{1}(a \neq \ell_i)\big) - Q(s_i,\ell_i)\Big]$$

the Double DQN loss plus the large margin loss of DQfD on the labelled transitions $\mathcal{B}_\ell$. The second term
is zero when the label leads every other action by the margin $m$: the greedy agent then plays it. The code is in
`rules.py` (rules and teacher), `deepQExpert.py` (training loop), `DeepQ_NN.py` (loss) and `trainingParam.py` (all
the parameters, documented).
