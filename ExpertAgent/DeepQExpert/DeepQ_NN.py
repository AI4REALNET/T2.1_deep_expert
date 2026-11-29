import os
import logging
import warnings
warnings.filterwarnings("ignore")

import time
import contextlib
from copy import deepcopy
from typing import Optional
import configparser
import numpy as np
import pandas as pd
import tensorflow as tf

# from ExpertOp4Grid
from alphaDeesp.core.grid2op.Grid2opSimulation import Grid2opSimulation
from alphaDeesp.core.graphsAndPaths import OverFlowGraph
from alphaDeesp.core.alphadeesp import AlphaDeesp

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", category=FutureWarning)
    from keras.models import Model, Sequential
    from keras.layers import Activation, Dense
    from keras.layers import Input

from l2rpn_baselines.utils import BaseDeepQ

from ExpertAgent.DeepQExpert.trainingParam import TrainingParamCustom
from ExpertAgent.utils import get_package_root

logger = logging.getLogger(__name__)

class DeepQ_NN(BaseDeepQ):
    """
    Constructs the desired deep q learning network

    Attributes
    ----------
    schedule_lr_model:
        The schedule for the learning rate.
    """

    def __init__(self,
                 nn_params,
                 training_param: Optional[TrainingParamCustom]=None):
        if training_param is None:
            training_param = TrainingParamCustom()
        BaseDeepQ.__init__(self,
                           nn_params,
                           training_param)
        self._training_param = training_param
        self.schedule_lr_model = None
        self._explore_total_num = 0
        self._explore_expert_num = 0
        self._exploit_num = 0
        self._action_dict = {}
        self._all_actions = []
        self._expert_errors = 0
        self._action_subs = None
        self._target_update = None
        self._train_step = None
        self.last_train_stats = None
        # expert knowledge already computed for the current observation (by the teacher), reused by the exploration
        self._pending_expert = None
        self.last_decision = {"source": "exploit", "expert": None}
        # for ExpertOp4Grid
        self.config_parser = configparser.ConfigParser()
        self.config_parser.read(os.path.join(get_package_root(), "DeepQExpert", "config.ini"))
        
        self.construct_q_network()

    def construct_q_network(self):
        """
        The network architecture can be changed with the :attr:`l2rpn_baselines.BaseDeepQ.nn_archi`

        This function will make 2 identical models, one will serve as a target model, the other one will be trained
        regurlarly. The two models have their own layers: the target model of l2rpn_baselines reuses the layers of the
        trained one, so that it is the same network and does not stabilise the training.
        """
        self._model = self._build_network()
        self._schedule_lr_model, self._optimizer_model = self.make_optimiser()
        self._model.compile(loss='mse', optimizer=self._optimizer_model)

        self._target_model = self._build_network()
        self._target_model.set_weights(self._model.get_weights())

    def _build_network(self):
        input_layer = Input(shape=(self._nn_archi.observation_size,),
                            name="state")
        lay = input_layer
        for lay_num, (size, act) in enumerate(zip(self._nn_archi.sizes, self._nn_archi.activs)):
            lay = Dense(size, name="layer_{}".format(lay_num))(lay)  # put at self.action_size
            lay = Activation(act)(lay)

        output = Dense(self._action_size, name="output")(lay)
        return Model(inputs=[input_layer], outputs=[output])

    def target_train(self, tau=None):
        """Update the target model towards the trained one (Polyak averaging, rate ``tau``).

        Same as :func:`BaseDeepQ.target_train`, which fails with Keras 3 (``Variable.value`` is no longer a method).
        """
        if tau is None:
            tau = self._training_param.tau
        key = (id(self._model), id(self._target_model))
        if self._target_update is None or self._target_update[0] != key:
            sources, targets = self._model.trainable_variables, self._target_model.trainable_variables

            @tf.function
            def update(rate):
                for src, dest in zip(sources, targets):
                    dest.assign(rate * src.value + (1.0 - rate) * dest.value)
            self._target_update = (key, update)
        self._target_update[1](tf.constant(tau, dtype=tf.float32))

    def train(self, s_batch, a_batch, r_batch, d_batch, s2_batch, tf_writer=None, batch_size=None, labels=None,
              n_steps=None):
        """One update of the network on a minibatch (Double DQN target).

        Without Huber loss, gradient clipping nor rule teacher (see :meth:`TrainingParamCustom.custom_training_step`),
        this is the update of l2rpn_baselines (squared error). Else the loss is

            Huber(TD error) + rule_weight * mean over the labelled transitions of
            [max_a (Q(s, a) + rule_margin * 1(a != label)) - Q(s, label)]

        (large margin loss of DQfD), with ``labels`` the action of the rules or -1 when the rules give no label.
        With n-step returns (``n_step`` > 1), ``r_batch`` is the discounted sum of ``n_steps`` rewards and the value
        of ``s2_batch`` is discounted by ``discount_factor ** n_steps``.
        The statistics of the last update are kept in :attr:`last_train_stats`.
        """
        tp = self._training_param
        if not (isinstance(tp, TrainingParamCustom) and tp.custom_training_step()):
            return super().train(s_batch, a_batch, r_batch, d_batch, s2_batch, tf_writer=tf_writer,
                                 batch_size=batch_size)
        if labels is None:
            labels = np.full(len(a_batch), -1, dtype=np.int32)
        if n_steps is None:
            n_steps = np.ones(len(a_batch), dtype=np.float32)
        step = self._get_train_step()
        td, margin, q_mean, n_labelled = step(
            tf.convert_to_tensor(np.asarray(s_batch, dtype=np.float32)),
            tf.convert_to_tensor(np.asarray(a_batch, dtype=np.int32).reshape(-1)),
            tf.convert_to_tensor(np.asarray(r_batch, dtype=np.float32).reshape(-1)),
            tf.convert_to_tensor(np.asarray(d_batch, dtype=np.float32).reshape(-1)),
            tf.convert_to_tensor(np.asarray(s2_batch, dtype=np.float32)),
            tf.convert_to_tensor(np.asarray(labels, dtype=np.int32).reshape(-1)),
            tf.convert_to_tensor(np.asarray(n_steps, dtype=np.float32).reshape(-1)))
        self._n_updates = getattr(self, "_n_updates", 0) + 1
        self.last_train_stats = {"td_loss": float(td), "margin_loss": float(margin), "q_mean": float(q_mean),
                                 "n_labelled": int(n_labelled), "update": self._n_updates}
        return float(td) + tp.rule_weight * float(margin)

    def _get_train_step(self):
        """The update of :meth:`train`, compiled once (keyed on the networks, like :meth:`target_train`)"""
        key = (id(self._model), id(self._target_model), id(self._optimizer_model))
        if getattr(self, "_train_step", None) is not None and self._train_step[0] == key:
            return self._train_step[1]
        tp = self._training_param
        model, target, optimizer = self._model, self._target_model, self._optimizer_model
        gamma = float(tp.discount_factor)
        delta = float(tp.huber_delta)
        clip = None if tp.max_global_norm_grad is None else float(tp.max_global_norm_grad)
        weight, margin_value = float(tp.rule_weight), float(tp.rule_margin)
        n_actions = int(self._action_size)
        n_step = int(tp.n_step)

        @tf.function
        def step(s, a, r, d, s2, labels, n_steps):
            # Double DQN: the next action is chosen by the trained network, valued by the target network
            next_a = tf.argmax(model(s2, training=False), axis=1, output_type=tf.int32)
            next_q = tf.gather(target(s2, training=False), next_a, axis=1, batch_dims=1)
            # n-step returns: s2 is reached n_steps steps after s
            discount = tf.pow(gamma, n_steps) if n_step > 1 else gamma
            y = tf.stop_gradient(r + discount * (1. - d) * next_q)
            with tf.GradientTape() as tape:
                q = model(s, training=True)
                q_a = tf.gather(q, a, axis=1, batch_dims=1)
                err = y - q_a
                if delta > 0:
                    abs_err = tf.abs(err)
                    quad = tf.minimum(abs_err, delta)
                    td = tf.reduce_mean(0.5 * tf.square(quad) + delta * (abs_err - quad))
                else:
                    td = tf.reduce_mean(tf.square(err))
                has_label = tf.cast(labels >= 0, tf.float32)
                n_labelled = tf.reduce_sum(has_label)
                if weight > 0:
                    safe_labels = tf.maximum(labels, 0)
                    margins = margin_value * (1. - tf.one_hot(safe_labels, n_actions))
                    large_margin = tf.reduce_max(q + margins, axis=1) - tf.gather(q, safe_labels, axis=1,
                                                                                   batch_dims=1)
                    margin = tf.reduce_sum(large_margin * has_label) / tf.maximum(n_labelled, 1.)
                    loss = td + weight * margin
                else:
                    margin = tf.constant(0.)
                    loss = td
            grads = tape.gradient(loss, model.trainable_variables)
            if clip is not None:
                grads, _ = tf.clip_by_global_norm(grads, clip)
            optimizer.apply_gradients(zip(grads, model.trainable_variables))
            return td, margin, tf.reduce_mean(q_a), n_labelled

        self._train_step = (key, step)
        return step

    def predict_movement(self, data, epsilon, env=None, obs=None, epsilon2=None, batch_size=None, training=False):
        """Choose the action, epsilon-greedy with an exploration guided by the expert.

        - with probability ``1 - epsilon``: the action of highest Q-value (exploitation);
        - with probability ``epsilon`` the agent explores. If the grid is stressed (see
          :attr:`TrainingParamCustom.expert_rho_threshold`), with probability ``epsilon2`` it follows the expert
          (ExpertOp4Grid): it takes at random one of the actions proposed by the expert, or, with
          ``expert_exploration = "zone"``, one of the actions that change a substation of the zone studied by the
          expert. Else, or if the expert has nothing to propose, it takes a random action of the whole action space.

        ``epsilon2 = 0`` gives a standard DQN, which never queries the expert. The random draws are the same with and
        without the expert, so that two agents trained with the same seed only differ when the expert acts.

        How the action was chosen is kept in :attr:`last_decision`.
        """
        if batch_size is None:
            batch_size = data.shape[0]
        if epsilon2 is None:
            epsilon2 = self._training_param.initial_epsilon2

        # exploit (predict_on_batch: ~3 times faster than calling the model for a single state)
        if training:
            q_actions = self._model(data, training=True).numpy()
        else:
            q_actions = np.asarray(self._model.predict_on_batch(data))
        opt_policy = np.argmax(q_actions, axis=-1)
        self._exploit_num += 1
        self.last_decision = {"source": "exploit", "expert": None}
        q_max = float(np.max(q_actions[0]))

        if epsilon > 0:
            rand_val = np.random.random()
            if (rand_val < epsilon):
                # Explore
                self._exploit_num -= 1
                rand_val = np.random.random()
                expert = None
                if rand_val < epsilon2 and self.is_stressed(obs):
                    # Explore the expert agent actions (the teacher may have queried the expert for this observation)
                    expert = self.take_pending_expert(obs)
                    if expert is None:
                        expert = self.get_expert_knowledge(env, obs)
                if expert is not None:
                    expert["explore_ids"] = self._expert_explore_ids(expert)
                if expert is not None and expert["explore_ids"]:
                    opt_policy = np.array([np.random.choice(expert["explore_ids"])])
                    self._explore_expert_num += 1
                    self.last_decision = {"source": "explore_expert", "expert": expert}
                else:
                    # Explore the whole action space (also when the expert has no action to propose)
                    opt_policy = np.random.randint(0, self._action_size, size=1)
                    self._explore_total_num += 1
                    self.last_decision = {"source": "explore_random", "expert": expert}

        self.last_decision["q_max"] = q_max
        self.last_decision["q_chosen"] = float(q_actions[0, opt_policy[0]])
        return opt_policy, q_actions[0, opt_policy]

    def set_pending_expert(self, obs, expert):
        """Keep the expert knowledge computed for ``obs`` (None to forget it), so that it is not computed again"""
        self._pending_expert = None if expert is None else (obs, expert)

    def take_pending_expert(self, obs):
        """The expert knowledge kept for ``obs`` (a copy, with a time of 0: it was counted where it was computed),
        None if there is none"""
        if self._pending_expert is not None and self._pending_expert[0] is obs:
            expert = dict(self._pending_expert[1])
            expert["time"] = 0.
            expert["reused"] = True
            return expert
        return None

    def _expert_explore_ids(self, expert):
        """The actions among which the agent explores when it follows the expert"""
        if getattr(self._training_param, "expert_exploration", "actions") == "zone":
            size = int(getattr(self._training_param, "expert_zone_size", 0) or 0)
            zone = expert["zone_ranked"][:size] if size > 0 else expert["zone"]
            return self.zone_action_ids(zone)
        return list(expert["action_ids"])

    def zone_action_ids(self, zone):
        """Ids of the actions of the agent that change at least one substation of ``zone`` (do nothing excluded)"""
        if not zone:
            return []
        if self._action_subs is None or len(self._action_subs) != len(self._all_actions):
            self._action_subs = []
            for action in self._all_actions:
                _, subs = action.get_topological_impact()
                self._action_subs.append(frozenset(int(s) for s in np.where(subs)[0]))
        zone = set(zone)
        return [i for i, subs in enumerate(self._action_subs) if subs & zone]

    def is_stressed(self, obs):
        """Whether the expert can be queried: a line is loaded at ``expert_rho_threshold`` or more"""
        return obs is not None and float(np.max(obs.rho)) >= self._training_param.expert_rho_threshold

    def set_grid_path(self, grid_path):
        """Path of the grid used by ExpertOp4Grid (the one of config.ini is only an example)"""
        self.config_parser.set("DEFAULT", "gridPath", str(grid_path))

    def get_expert_knowledge(self, env, obs):
        """Actions proposed by the expert (ExpertOp4Grid) for the observation ``obs``.

        - if a line is overloaded (``rho > 1``), the expert works on the lines loaded at
          ``max(expert_rho_threshold, 0.99)`` or more, and its actions of simulated score 3 or 4 are kept (rule
          ``"overload"``);
        - else (rule ``"preventive"``), it works on the most loaded line. ExpertOp4Grid cannot score its candidates
          without an overload, so a candidate is kept if, simulated, it lowers the maximum ``rho`` of the grid by at
          least ``expert_min_relief`` without game over nor new overload.

        Returns a dictionary with:

        - ``action_ids``: the ids of the kept actions in the action space of the agent;
        - ``zone``: the substations studied by the expert (its "zone of interest");
        - ``zone_ranked``: the same, in the order of the expert (most promising first);
        - ``rule``, ``ltc`` (the lines given to the expert), ``n_candidates``, ``n_kept`` (kept actions, some may be
          missing from the action space of the agent), ``time`` (seconds) and ``error`` (None if no error).

        The global numpy random state is restored afterwards, the expert does not change the random draws of the
        training. ExpertOp4Grid writes csv files in the current directory and prints a lot: its prints are hidden.
        """
        res = {"action_ids": [], "zone": [], "zone_ranked": [], "rule": None, "ltc": [], "n_candidates": 0, "n_kept": 0,
               "time": 0., "error": None}
        rho = np.asarray(obs.rho, dtype=float)
        if rho.max() < self._training_param.expert_rho_threshold:
            return res

        if rho.max() > 1.:
            res["rule"] = "overload"
            threshold = max(self._training_param.expert_rho_threshold, 0.99)
            ltc = [int(l) for l in np.argsort(-rho) if rho[l] >= threshold]
        else:
            res["rule"] = "preventive"
            ltc = [int(np.argmax(rho))]
        res["ltc"] = ltc

        rng_state = np.random.get_state()
        start = time.perf_counter()
        try:
            with open(os.devnull, "w") as devnull, \
                    contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
                sim = Grid2opSimulation(obs,
                                        env.action_space,
                                        env.observation_space,
                                        param_options=self.config_parser["DEFAULT"],
                                        debug=False,
                                        ltc=ltc,
                                        plot=False)
                g_over = OverFlowGraph(sim.topo, ltc, sim.get_dataframe())
                simulator_data = {"substations_elements": sim.get_substation_elements(),
                                  "substation_to_node_mapping": sim.get_substation_to_node_mapping(),
                                  "internal_to_external_mapping": sim.get_internal_to_external_mapping()}
                alphadeesp = AlphaDeesp(g_over.get_graph(), sim.get_dataframe(), simulator_data,
                                        sim.substation_in_cooldown)
                alphadeesp.identify_routing_buses()
                ranked_combinations = alphadeesp.get_ranked_combinations()
                expert_system_results, actions = sim.compute_new_network_changes(ranked_combinations)

            zone = pd.to_numeric(expert_system_results["Substation ID"], errors="coerce").dropna()
            res["zone"] = sorted({int(s) for s in zone if 0 <= s < obs.n_sub})
            # the substations come in the order AlphaDeesp ranked them
            res["zone_ranked"] = list(dict.fromkeys(int(s) for s in zone if 0 <= s < obs.n_sub))
            res["n_candidates"] = int(expert_system_results.shape[0])

            if res["rule"] == "overload":
                scores = pd.to_numeric(expert_system_results["Topology simulated score"], errors="coerce")
                kept_idx = list(expert_system_results[scores >= 3].index)
            else:
                kept_idx = []
                for idx in expert_system_results.index:
                    sim_obs, _, done, info = obs.simulate(actions[idx], time_step=0)
                    if done or info.get("exception"):
                        continue
                    new_rho = np.asarray(sim_obs.rho, dtype=float)
                    if new_rho.max() < 1. and new_rho.max() <= rho.max() - self._training_param.expert_min_relief:
                        kept_idx.append(idx)

            action_list = []
            for idx in kept_idx:
                if actions[idx] not in action_list:
                    action_list.append(actions[idx])
            res["n_kept"] = len(action_list)
            for action in action_list:
                if action in self._all_actions:
                    res["action_ids"].append(self._all_actions.index(action))
                elif self.action_symmetry(action) in self._all_actions:
                    res["action_ids"].append(self._all_actions.index(self.action_symmetry(action)))
        except Exception as exc:  # the expert must not stop a long training
            res["error"] = f"{type(exc).__name__}: {exc}"
            res["action_ids"] = []
            self._expert_errors += 1
            if self._expert_errors <= 10:
                logger.warning("ExpertOp4Grid failed (%s), a random action is explored instead", res["error"])
        finally:
            res["time"] = time.perf_counter() - start
            np.random.set_state(rng_state)
        return res

    def _get_expert_knowledge(self, env, obs):
        """Ids of the actions proposed by the expert, see :func:`get_expert_knowledge`"""
        return self.get_expert_knowledge(env, obs)["action_ids"]

    @staticmethod
    def action_symmetry(action):
        """
        find the symmetry of the given action
        """
        action_sym = deepcopy(action)
        tmp = deepcopy(action.sub_set_bus)
        tmp[action.sub_set_bus==1] = 2
        tmp[action.sub_set_bus==2] = 1
        action_sym.set_bus = np.array(tmp, dtype=np.int32)
        
        return action_sym
    
    def _set_all_actions(self, actions):
        self._all_actions = actions
    
    def save_tensorboard(self, step_tb):
        pass