import os
import copy
import collections
import random
import numpy as np
from grid2op.Converter import IdToAct
from l2rpn_baselines.utils.deepQAgent import DeepQAgent
from l2rpn_baselines.utils.replayBuffer import ReplayBuffer

from ExpertAgent.DeepQExpert.trainingParam import TrainingParamCustom

try:
    import tensorflow as tf
    _CAN_USE_TENSORFLOW = True
except ImportError:
    _CAN_USE_TENSORFLOW = False

class LabelledReplayBuffer(ReplayBuffer):
    """The replay buffer of l2rpn_baselines, where each transition also keeps the label of the rules (the action
    the rules would take, -1 if none, see :mod:`ExpertAgent.DeepQExpert.rules`). The sampling is the same.

    With ``n_step`` > 1, a transition also keeps the number of rewards summed in ``r`` (its next state ``s2`` is
    reached that many steps later): sampling then returns 7 arrays instead of 6."""

    def __init__(self, buffer_size, n_step=1):
        super().__init__(buffer_size)
        self.n_step = int(n_step)

    def add(self, s, a, r, d, s2, label=-1, n=1):
        if np.any(~np.isfinite(s)) or np.any(~np.isfinite(s2)) or np.any(~np.isfinite(r)):
            raise RuntimeError("Infinite value somwhere in at least one of the state")
        if self.n_step > 1:
            experience = copy.deepcopy((s, a, r, d, s2, int(label), int(n)))
        else:
            experience = copy.deepcopy((s, a, r, d, s2, int(label)))
        if self.count < self.buffer_size:
            self.buffer.append(experience)
            self.count += 1
        else:
            self.buffer.popleft()
            self.buffer.append(experience)

    def sample(self, batch_size):
        batch = random.sample(self.buffer, min(self.count, batch_size))
        return tuple(map(np.array, zip(*batch)))


class DeepQAgentCustom(DeepQAgent):
    def __init__(self,
                 action_space,
                 nn_archi,
                 name="DeepQAgent",
                 store_action=True,
                 istraining=False,
                 filter_action_fun=None,
                 verbose=False,
                 observation_space=None,
                 **kwargs_converters):
        DeepQAgent.__init__(self, action_space, nn_archi, name, store_action, istraining, filter_action_fun, verbose, observation_space, **kwargs_converters)
    
    @staticmethod
    def get_all_actions(action_space, filter_fun, kwargs_converters):
        """
        This function allows to get the size of the action space if we were to built a :class:`DeepQAgent`
        with this parameters.

        Parameters
        ----------
        action_space: :class:`grid2op.ActionSpace`
            The grid2op action space used.

        filter_fun: ``callable``
            see :attr:`DeepQAgent.filter_fun` for more information

        kwargs_converters: ``dict``
            see the documentation of grid2op for more information:
            `here <https://grid2op.readthedocs.io/en/v0.9.3/converter.html?highlight=idToAct#grid2op.Converter.IdToAct.init_converter>`_


        See Also
        --------
            The official documentation of grid2Op, and especially its class "IdToAct" at this address
            `IdToAct <https://grid2op.readthedocs.io/en/v0.9.3/converter.html?highlight=idToAct#grid2op.Converter.IdToAct>`_

        """
        converter = IdToAct(action_space)
        converter.init_converter(**kwargs_converters)
        if filter_fun is not None:
            converter.filter_action(filter_fun)
        return converter.all_actions
    
    def load(self, path):
        """Same as :func:`DeepQAgent.load`, but the training parameters are read back as
        :class:`TrainingParamCustom` (the base class would drop the parameters of the expert exploration)."""
        tmp_me = os.path.join(path, self.name)
        if not os.path.exists(tmp_me):
            raise RuntimeError("The model should be stored in \"{}\". But this appears to be empty".format(tmp_me))
        self._load_action_space(tmp_me)
        self._training_param = TrainingParamCustom.from_json(os.path.join(tmp_me, "training_params.json"))
        self.deep_q = self._nn_archi.make_nn(self._training_param)
        try:
            self.deep_q.load_network(tmp_me, name=self.name)
        except Exception as e:
            raise RuntimeError("Impossible to load the model located at \"{}\" with error \n{}".format(path, e))
        for nm_attr in ["_time_step_lived", "_nb_chosen", "_proba"]:
            conv_path = os.path.join(tmp_me, "{}.npy".format(nm_attr))
            if os.path.exists(conv_path):
                setattr(self, nm_attr, np.load(file=conv_path))

    def _init_replay_buffer(self):
        """The buffer of l2rpn_baselines, or one that keeps the labels of the rules when they teach the network"""
        tp = self._training_param
        if isinstance(tp, TrainingParamCustom) and (tp.rule_weight > 0 or tp.n_step > 1):
            self.replay_buffer = LabelledReplayBuffer(tp.buffer_size, tp.n_step)
        else:
            super()._init_replay_buffer()
        self._n_step_queue = collections.deque()

    def _store_new_state(self, initial_state, predict_movement_int, reward, done, new_state):
        """Same as l2rpn_baselines, with the label of the rules (:attr:`_current_label`) if the buffer keeps them"""
        if not isinstance(self.replay_buffer, LabelledReplayBuffer):
            return super()._store_new_state(initial_state, predict_movement_int, reward, done, new_state)
        label = getattr(self, "_current_label", -1)
        if self.replay_buffer.n_step <= 1:
            for i_s, pm_i, rew, d, ns in zip(initial_state, predict_movement_int, reward, done, new_state):
                self.replay_buffer.add(i_s, pm_i, rew, d, ns, label)
            return
        # n-step returns (a single environment): the transition that starts n steps before is complete
        queue = self._n_step_queue
        queue.append((initial_state[0], predict_movement_int[0], float(reward[0]), done[0], new_state[0], label))
        if len(queue) >= self.replay_buffer.n_step:
            self._add_n_step(len(queue))
            queue.popleft()
        if getattr(self, "_episode_end", False) or bool(done[0]):
            # end of the episode: the transitions that are left sum the rewards up to it
            while queue:
                self._add_n_step(len(queue))
                queue.popleft()

    def _add_n_step(self, n):
        """Add to the buffer the transition that starts at the first one of :attr:`_n_step_queue`, with the
        discounted sum of its ``n`` rewards and the next state and end of the ``n``-th one"""
        queue = self._n_step_queue
        gamma = float(self._training_param.discount_factor)
        ret = sum(gamma ** k * queue[k][2] for k in range(n))
        s, a, _, _, _, label = queue[0]
        _, _, _, d, s2, _ = queue[n - 1]
        self.replay_buffer.add(s, a, np.float32(ret), d, s2, label, n)

    def _train_model(self, training_step):
        """Same as l2rpn_baselines, with the training step of :class:`DeepQ_NN` when it is customised (Huber loss,
        gradient clipping, rule teacher)"""
        tp = self._training_param
        if not (isinstance(tp, TrainingParamCustom) and tp.custom_training_step()):
            return super()._train_model(training_step)
        tp.tell_step(training_step)
        if training_step > max(tp.min_observation, tp.minibatch_size) and tp.do_train():
            batch = self.replay_buffer.sample(tp.minibatch_size)
            labels = batch[5] if len(batch) > 5 else None
            n_steps = batch[6] if len(batch) > 6 else None
            loss = self.deep_q.train(*batch[:5], labels=labels, n_steps=n_steps)
            optimizer = self.deep_q._optimizer_model
            self.train_lr = float(np.asarray(optimizer.learning_rate))
            if not np.isfinite(loss):
                return False
            self.deep_q.target_train()
            self._losses[training_step:] = loss
        return True

    def _fill_vectors(self, training_param):
        self._vector_size  = self.nb_ * training_param.update_tensorboard_freq
        self._actions_per_ksteps = np.zeros((self._vector_size, self.action_space.size()), dtype=int)
        self._illegal_actions_per_ksteps = np.zeros(self._vector_size, dtype=int)
        self._ambiguous_actions_per_ksteps = np.zeros(self._vector_size, dtype=int)
        
    def _init_global_train_loop(self):
        alive_frame = np.zeros(self._get_nb_env(), dtype=int)
        total_reward = np.zeros(self._get_nb_env(), dtype=np.float32)
        return alive_frame, total_reward
        
    def _save_tensorboard(self, step, epoch_num, UPDATE_FREQ, epoch_rewards, epoch_alive):
        """save all the informations needed in tensorboard."""
        if self._tf_writer is None:
            return

        # Log some useful metrics every even updates
        if step % UPDATE_FREQ == 0 and epoch_num > 0:
            if step % (10 * UPDATE_FREQ) == 0:
                # print the top k scenarios the "hardest" (ie chosen the most number of times
                if self.verbose:
                    top_k = 10
                    if self._nb_chosen is not None:
                        array_ = np.argsort(self._nb_chosen)[-top_k:][::-1]
                        print("hardest scenarios\n{}".format(array_))
                        print("They have been chosen respectively\n{}".format(self._nb_chosen[array_]))
                        # print("Associated proba are\n{}".format(self._proba[array_]))
                        print("The number of timesteps played is\n{}".format(self._time_step_lived[array_]))
                        print("avg (accross all scenarios) number of timsteps played {}"
                              "".format(np.mean(self._time_step_lived)))
                        print("Time alive: {}".format(self._time_step_lived[array_] / (self._nb_chosen[array_] + 1)))
                        print("Avg time alive: {}".format(np.mean(self._time_step_lived / (self._nb_chosen + 1 ))))

            with self._tf_writer.as_default():
                last_alive = epoch_alive[(epoch_num-1)]
                last_reward = epoch_rewards[(epoch_num-1)]

                mean_reward = np.nanmean(epoch_rewards[:epoch_num])
                mean_alive = np.nanmean(epoch_alive[:epoch_num])

                mean_reward_30 = mean_reward
                mean_alive_30 = mean_alive
                mean_reward_100 = mean_reward
                mean_alive_100 = mean_alive

                tmp = self._actions_per_ksteps > 0
                tmp = tmp.sum(axis=0)
                nb_action_taken_last_kstep = np.sum(tmp > 0)

                nb_illegal_act = np.sum(self._illegal_actions_per_ksteps)
                nb_ambiguous_act = np.sum(self._ambiguous_actions_per_ksteps)

                if epoch_num >= 100:
                    mean_reward_100 = np.nanmean(epoch_rewards[(epoch_num-100):epoch_num])
                    mean_alive_100 = np.nanmean(epoch_alive[(epoch_num-100):epoch_num])

                if epoch_num >= 30:
                    mean_reward_30 = np.nanmean(epoch_rewards[(epoch_num-30):epoch_num])
                    mean_alive_30 = np.nanmean(epoch_alive[(epoch_num-30):epoch_num])

                # to ensure "fair" comparison between single env and multi env
                step_tb = step  # * self.__nb_env
                # if multiply by the number of env we have "trouble" with random exploration at the beginning
                # because it lasts the same number of "real" steps

                # show first the Mean reward and mine time alive (hence the upper case)
                tf.summary.scalar("Mean_alive_30", mean_alive_30, step_tb,
                                  description="Average number of steps (per episode) made over the last 30 "
                                              "completed episodes")
                tf.summary.scalar("Mean_reward_30", mean_reward_30, step_tb,
                                  description="Average (final) reward obtained over the last 30 completed episodes")

                # then it's alpha numerical order, hence the "z_" in front of some information
                tf.summary.scalar("loss", self._losses[step], step_tb,
                                  description="Training loss (for the last training batch)")

                tf.summary.scalar("last_alive", last_alive, step_tb,
                                  description="Final number of steps for the last complete episode")
                tf.summary.scalar("last_reward", last_reward, step_tb,
                                  description="Final reward over the last complete episode")

                tf.summary.scalar("mean_reward", mean_reward, step_tb,
                                  description="Average reward over the whole episodes played")
                tf.summary.scalar("mean_alive", mean_alive, step_tb,
                                  description="Average time alive over the whole episodes played")

                tf.summary.scalar("mean_reward_100", mean_reward_100, step_tb,
                                  description="Average number of steps (per episode) made over the last 100 "
                                              "completed episodes")
                tf.summary.scalar("mean_alive_100", mean_alive_100, step_tb,
                                  description="Average (final) reward obtained over the last 100 completed episodes")

                tf.summary.scalar("nb_different_action_taken", nb_action_taken_last_kstep, step_tb,
                                  description="Number of different actions played the last "
                                              "{} steps".format(self.nb_ * UPDATE_FREQ))
                tf.summary.scalar("nb_illegal_act", nb_illegal_act, step_tb,
                                  description="Number of illegal actions played the last "
                                              "{} steps".format(self.nb_ * UPDATE_FREQ))
                tf.summary.scalar("nb_ambiguous_act", nb_ambiguous_act, step_tb,
                                  description="Number of ambiguous actions played the last "
                                              "{} steps".format(self.nb_ * UPDATE_FREQ))
                tf.summary.scalar("nb_total_success", self._total_sucesses, step_tb,
                                  description="Number of times the episode was completed entirely "
                                              "(no game over)")

                tf.summary.scalar("z_lr", self._train_lr, step_tb,
                                  description="Current learning rate")
                tf.summary.scalar("z_epsilon", self.epsilon, step_tb,
                                  description="Current epsilon (from the epsilon greedy)")
                # tf.summary.scalar("z_epsilon2", self.epsilon2, step_tb,
                #                   description="Current epsilon2 (from the epsilon greedy)")
                tf.summary.scalar("z_max_iter", self._max_iter_env_, step_tb,
                                  description="Maximum number of time steps before deciding a scenario "
                                              "is over (=win)")
                tf.summary.scalar("z_total_episode", epoch_num, step_tb,
                                  description="Total number of episode played (number of \"reset\")")
                
                tf.summary.scalar("z_num_exploit", self.deep_q._exploit_num, step_tb,
                                  description="Total number of exploitations")
                
                tf.summary.scalar("z_num_exploration", self.deep_q._explore_total_num, step_tb,
                                  description="Total number of explorations")
                
                tf.summary.scalar("z_num_exploration_expert", self.deep_q._explore_expert_num, step_tb,
                                  description="Total number of explorations using expert")

                self.deep_q.save_tensorboard(step_tb)

                if self.store_action:
                    self._store_frequency_action_type(UPDATE_FREQ, step_tb)
                    
    def _set_nb_env(self, nb_env):
        # self.__nb_env = nb_env
        self._DeepQAgent__nb_env = nb_env
        
    def _get_nb_env(self):
        return self._DeepQAgent__nb_env