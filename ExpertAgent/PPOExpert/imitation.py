"""Teacher of the PPO agent and the imitation of its labels.

PPO learns from its own trajectories only (on policy): the margin loss of DeepQExpert, applied to transitions of a
replay buffer, does not apply. The expert knowledge enters the training through imitation instead:

- :class:`Teacher` labels the decision states the agent visits (the states of its own trajectories, as in DAgger):
  in danger, the candidate of lowest simulated maximum rho if it does better than do nothing, else do nothing; in a
  safe state out of the reference topology (when the agent must learn the recovery), the return of a substation to
  its reference topology if it keeps the maximum rho below ``rho_reference``, else do nothing. The candidates are,
  with ``mode="topk"``, the ``top_k`` actions the policy prefers, ``n_random`` random ones, do nothing and the
  reference actions (the top-k simulation of ``ExpertAgentRL`` at inference, turned into a training signal), or
  all the actions with ``mode="all"`` (about 1.4 s per state on ai4realnet_small). ``excluded`` actions (for
  instance the radial ones) are never labels. With ``expert_rate`` > 0 (and expert outputs in the environment), in
  this share of the danger states the expert system is queried too and its first proposals are candidates: the
  label can then be an expert output.
- :class:`ImitationCallback`: after each PPO update, a few gradient steps on the cross-entropy between the policy
  and the labels (weight ``weight * decay ** n``, n the number of updates), as in demo augmented policy gradient
  (DAPG). :func:`pretrain` does the same before the PPO training.
"""
import collections
from typing import Optional, Sequence

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback


class LabelBuffer:
    """Ring buffer of (observation, label)"""

    def __init__(self, obs_size: int, capacity: int = 200_000):
        self.obs = np.zeros((capacity, obs_size), dtype=np.float32)
        self.labels = np.zeros(capacity, dtype=np.int64)
        self.capacity = int(capacity)
        self.size = 0
        self._next = 0
        self.n_added = 0

    def add(self, obs, label: int):
        self.obs[self._next] = obs
        self.labels[self._next] = int(label)
        self._next = (self._next + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        self.n_added += 1

    def sample(self, batch_size: int, rng):
        idx = rng.integers(self.size, size=min(int(batch_size), self.size))
        return self.obs[idx], self.labels[idx]

    def __len__(self):
        return self.size


class Teacher:
    """Labeller of the decision states of :class:`ExpertAgent.PPOExpert.danger_env.DangerEnv` (see the module)"""

    def __init__(self, buffer: LabelBuffer, mode: str = "topk", top_k: int = 20, n_random: int = 20,
                 excluded: Sequence[int] = (), reference_ids: Sequence[int] = (), rho_reference: float = 0.8,
                 expert_rate: float = 0., seed: int = 0):
        if mode not in ("topk", "all"):
            raise ValueError(f"teacher mode should be 'topk' or 'all', not {mode!r}")
        self.buffer = buffer
        self.mode = mode
        self.top_k = int(top_k)
        self.n_random = int(n_random)
        self.excluded = set(int(i) for i in excluded)
        self.reference_ids = [int(i) for i in reference_ids]
        self.rho_reference = float(rho_reference)
        self.expert_rate = float(expert_rate)
        self.model = None  # the PPO model, for mode="topk"
        self.rng = np.random.default_rng(seed)
        self.stats = collections.Counter()
        self.last_label = None

    def _policy_logits(self, gym_obs):
        if self.model is None:
            return None
        with torch.no_grad():
            obs_t = torch.as_tensor(gym_obs, device=self.model.device).reshape(1, -1)
            return self.model.policy.get_distribution(obs_t).distribution.logits[0].cpu().numpy()

    def _sim(self, denv, obs, action_id, action=None):
        action = denv.actions[action_id] if action is None else action
        if "reconnect" in denv.fixed:
            action = denv._rules.with_reconnection(obs, action)[0]
        return denv._sim_max_rho(obs, action)

    def __call__(self, denv, obs, gym_obs):
        """Label ``obs`` (stored in the buffer with ``gym_obs``); returns the label, None if there is none"""
        n_actions = denv.n_fixed_actions
        do_nothing = 0 if denv.actions[0] == denv.do_nothing else None
        logits = self._policy_logits(gym_obs)
        greedy = int(np.argmax(logits)) if logits is not None else None
        max_rho = float(np.max(obs.rho))
        self.stats["queries"] += 1
        if max_rho < denv.rho_danger:
            # safe state out of the reference topology: back to it, or do nothing
            candidates = [i for i in self.reference_ids if i not in self.excluded]
            limit = self.rho_reference
        else:
            if self.mode == "all":
                candidates = list(range(n_actions))
            else:
                candidates = set(self.reference_ids)
                if logits is not None:
                    candidates.update(int(i) for i in np.argsort(-logits[:n_actions])[:self.top_k])
                candidates.update(int(i) for i in self.rng.choice(n_actions, size=min(self.n_random, n_actions),
                                                                     replace=False))
                candidates = sorted(candidates)
            candidates = [i for i in candidates if i not in self.excluded and i != do_nothing]
            limit = np.inf
        dn_rho = self._sim(denv, obs, do_nothing) if do_nothing is not None else np.inf
        self.stats["simulations"] += len(candidates) + (do_nothing is not None)
        # safe state: a reference action is the label if it keeps the max rho below rho_reference (the recovery
        # rule); in danger: the candidate must do better than do nothing
        best, best_rho = do_nothing, (limit if max_rho < denv.rho_danger else dn_rho)
        for i in candidates:
            rho = self._sim(denv, obs, i)
            if rho < best_rho:
                best, best_rho = i, rho
        if max_rho >= denv.rho_danger and denv.expert_slots and self.expert_rate > 0 \
                and self.rng.random() < self.expert_rate:
            proposals, _ = denv.expert.proposals(obs)
            self.stats["expert_queries"] += 1
            for slot, action in enumerate(proposals[:denv.expert_slots]):
                rho = self._sim(denv, obs, None, action)
                self.stats["simulations"] += 1
                if rho < best_rho:
                    best, best_rho = n_actions + slot, rho
        self.last_label = best
        if best is None:
            self.stats["no_label"] += 1
            return None
        kind = "do_nothing" if best == do_nothing else ("reference" if best in self.reference_ids else
                                                        ("expert" if best >= n_actions else "topology"))
        self.stats[f"label_{kind}"] += 1
        self.stats["labels"] += 1
        if greedy is not None:
            self.stats["greedy_queries"] += 1
            self.stats["greedy_agree"] += int(greedy == best)
        self.buffer.add(gym_obs, best)
        return best


def imitation_step(model, buffer: LabelBuffer, batch_size: int, weight: float, rng, max_grad_norm: float = 0.5):
    """One gradient step of ``weight`` times the cross-entropy between the policy and a batch of labels"""
    obs, labels = buffer.sample(batch_size, rng)
    obs_t = torch.as_tensor(obs, device=model.device)
    labels_t = torch.as_tensor(labels, device=model.device)
    model.policy.set_training_mode(True)
    distribution = model.policy.get_distribution(obs_t)
    loss = -distribution.log_prob(labels_t).mean()
    model.policy.optimizer.zero_grad()
    (weight * loss).backward()
    torch.nn.utils.clip_grad_norm_(model.policy.parameters(), max_grad_norm)
    model.policy.optimizer.step()
    with torch.no_grad():
        agree = float((distribution.distribution.logits.argmax(dim=1) == labels_t).float().mean())
    return float(loss), agree


def pretrain(model, buffer: LabelBuffer, epochs: int = 10, batch_size: int = 256, seed: int = 0, log=print):
    """Imitation of the labels of ``buffer`` before the PPO training"""
    rng = np.random.default_rng(seed)
    n_batches = max(1, len(buffer) // batch_size)
    for epoch in range(int(epochs)):
        losses, agrees = zip(*(imitation_step(model, buffer, batch_size, 1., rng, model.max_grad_norm)
                               for _ in range(n_batches)))
        log(f"pretraining epoch {epoch + 1}/{epochs}: loss {np.mean(losses):.3f}, "
            f"agreement with the teacher {np.mean(agrees):.2f} ({len(buffer)} labels)")


class ImitationCallback(BaseCallback):
    """After each PPO update, ``batches`` gradient steps on the labels of the teacher

    They run when the next rollout starts, so after ``model.train()``: run between the rollout and the
    update, they would change the policy that collected the rollout, its probability ratios would all be
    clipped and PPO would no longer learn.
    """

    def __init__(self, buffer: LabelBuffer, weight: float = 1., decay: float = 1., batches: int = 20,
                 batch_size: int = 256, min_labels: int = 256, seed: int = 0):
        super().__init__()
        self.buffer = buffer
        self.weight = float(weight)
        self.decay = float(decay)
        self.batches = int(batches)
        self.batch_size = int(batch_size)
        self.min_labels = int(min_labels)
        self.rng = np.random.default_rng(seed)
        self.n_updates = 0
        self.last = {}

    def _on_step(self) -> bool:
        return True

    def _on_rollout_start(self) -> None:
        if self.num_timesteps == 0:  # no update yet
            return
        weight = self.weight * self.decay ** self.n_updates
        self.n_updates += 1
        if weight < 1e-6 or len(self.buffer) < self.min_labels:
            return
        losses, agrees = zip(*(imitation_step(self.model, self.buffer, self.batch_size, weight, self.rng,
                                              self.model.max_grad_norm) for _ in range(self.batches)))
        self.last = {"imitation_loss": float(np.mean(losses)), "imitation_agree": float(np.mean(agrees)),
                     "imitation_weight": weight}
        for key, value in self.last.items():
            self.logger.record(f"imitation/{key}", value)
