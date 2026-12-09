import os
import time
import warnings
import logging
import numpy as np
from tqdm import tqdm
import tensorflow as tf
import configparser

try:
    from grid2op.Chronics import MultifolderWithCache
    _CACHE_AVAILABLE_DEEPQAGENT = True
except ImportError:
    _CACHE_AVAILABLE_DEEPQAGENT = False

from ExpertAgent.DeepQExpert.DeepQAgent import DeepQAgentCustom
from ExpertAgent.DeepQExpert.trainingParam import TrainingParamCustom
from ExpertAgent.DeepQExpert.DeepQ_NN import DeepQ_NN
from ExpertAgent.DeepQExpert.DeepQ_NNParam import DeepQ_NNParam

from ExpertAgent.DeepQExpert.heuristics import RecoPowerlineModule, RecoverInitTopoModule, TopoNNTopKModule
from ExpertAgent.DeepQExpert.rules import GridRules, NO_LABEL, future_injections, radial_action_ids


DEFAULT_NAME = "DeepQExpert"

logger = logging.getLogger(__name__)

class DeepQExpert(DeepQAgentCustom):
    """
    A simple deep q learning algorithm. It does nothing different thant its base class.
    """
    def __init__(self,
                 action_space,
                 nn_archi=None,
                 name="DeepQExprt",
                 store_action=True,
                 istraining=False,
                 filter_action_fun=None,
                 verbose=False,
                 observation_space=None,
                 load_path=None,
                 **kwargs_converters):
        
        if load_path is not None:
            path_model, path_target_model = DeepQ_NN.get_path_model(load_path, name)
            if not(os.path.exists(path_model)):
                raise Exception(f"the provided path to the model does not exist!")
            nn_archi = DeepQ_NNParam.from_json(os.path.join(path_model, "nn_architecture.json"))
        else:
            if nn_archi is None:
                raise Exception("You should provide the Neural Network architecture as `nn_archi` parameter to this class")
            
        super().__init__(action_space, nn_archi, name, store_action, istraining, filter_action_fun, verbose, observation_space, **kwargs_converters)
        
        self.kwargs_converters = kwargs_converters
        self.reconnect = RecoPowerlineModule(self.action_space)
        self.recover_topo = RecoverInitTopoModule(self.action_space)
        self.topo_search = TopoNNTopKModule(self.action_space, self, top_k=20)
        self.rho_danger = 0.99
        self.rho_safe = 0.9
        # fixed rules of the training (reconnection, teacher), see ExpertAgent.DeepQExpert.rules
        self.rules = None
        self.last_rules = {}
        
        if load_path is not None:
            self.load(load_path)
         
    def act(self, observation, reward, done=False):
        """
        Standard method of an :class:`BaseAgent`. There is no need to overload this function.

        Parameters
        ----------
        observation: :class:`grid2op.Observation.Observation`
            The current observation of the :class:`grid2op.Environment.Environment`

        reward: ``float``
            The current reward. This is the reward obtained by the previous action

        done: ``bool``
            Whether the episode has ended or not. Used to maintain gym compatibility

        Returns
        -------
        res: :class:`grid2op.Action.Action`
            The action chosen by the bot / controler / agent.

        """
        act = self.action_space({})
        # Try to perform reconnection if necessary
        reconnect_act = self.reconnect.get_act(observation, act, reward)
        
        if reconnect_act is not None:  
            _obs, _rew, _done, _info = observation.simulate(reconnect_act, time_step=1)
            if (reconnect_act is not None
                and not _done
                and reconnect_act != self.action_space({})
                and 0. < _obs.rho.max() < 2.
                and (len(_info["exception"]) == 0)
            ):
                # logger.info("calling reconnection module")
                act += reconnect_act
        
        if observation.rho.max() > self.rho_danger:
            recovery_act = self.recover_topo.get_act(observation, 
                                                     act, 
                                                     reward, 
                                                     rho_threshold=self.rho_danger)
            if recovery_act is not None:
                # logger.info("Calling recovery action")
                act += recovery_act
            else:
                # use DeepQExpert, greedy search over top 10 actions predicted by the agent
                topo_act = self.topo_search.get_act(observation, act, reward)
                if topo_act is not None:
                    act += topo_act
                
                # TODO: uncomment if want to consider the impact of topology action
                # _obs, _rew, _done, _info = observation.simulate(topo_act, time_step=1)
                # if (_obs.rho.max() <= self.rho_safe) and (not _done):
                #     act += topo_act
                
        elif _obs.rho.max() < self.rho_safe:
            # Try to find a recovery action when the grid is safe
            recovery_act = self.recover_topo.get_act(
                observation, act, reward, rho_threshold=0.8
            )
            if recovery_act is not None:
                # logger.info("Calling recovery action (grid is safe)")
                act += recovery_act
        
        if observation.rho.max() > self.rho_danger:
            logger.info(observation.rho.max())
            logger.info(observation.line_status)
            logger.info(act)
            
        return act
    
    def train(self,
              env,
              iterations,
              save_path,
              logdir,
              training_param=None,
              recorder=None):
        """
        Part of the public l2rpn-baselines interface, this function allows to train the baseline.

        If `save_path` is not None, the the model is saved regularly, and also at the end of training.

        TODO explain a bit more how you can train it.

        Parameters
        ----------
        env: :class:`grid2op.Environment.Environment` or :class:`grid2op.Environment.MultiEnvironment`
            The environment used to train your model.

        iterations: ``int``
            The number of training iteration. NB when reloading a model, this is **NOT** the training steps that will
            be used when re training. Indeed, if `iterations` is 1000 and the model was already trained for 750 time
            steps, then when reloaded, the training will occur on 250 (=1000 - 750) time steps only.

        save_path: ``str``
            Location at which to save the model

        logdir: ``str``
            Location at which tensorboard related information will be kept.

        training_param: :class:`l2rpn_baselines.utils.TrainingParam`
            The meta parameters for the training procedure. This is currently ignored if the model is reloaded (in that
            case the parameters used when first created will be used)

        recorder: :class:`ExpertAgent.DeepQExpert.training_recorder.TrainingRecorder`, optional
            Records the training (episodes, decisions, greedy evaluations) to replay it afterwards. Only with a
            single environment.

        """        
        if training_param is None:
            training_param = TrainingParamCustom()

        self._train_lr = training_param.lr

        if self._training_param is None:
            self._training_param = training_param
        else:
            training_param = self._training_param
        self._init_deep_q(self._training_param, env)
        # ExpertOp4Grid works on the grid of the environment, whatever the path written in config.ini
        self.deep_q.set_grid_path(env.get_path_env())
        self._fill_vectors(self._training_param)
        
        # create an index table to retreive the action ids for specific substations
        # action_size = self.get_action_size(env.action_space, self.filter_action_fun, self.kwargs_converters)
        all_actions = self.get_all_actions(env.action_space, self.filter_action_fun, self.kwargs_converters)
        if self.deep_q is not None:
            self.deep_q._set_all_actions(all_actions)
        tp_custom = self._training_param if isinstance(self._training_param, TrainingParamCustom) else None
        use_reconnect = tp_custom is not None and bool(tp_custom.reconnect)
        targeted = tp_custom is not None and tp_custom.targeted_exploration()
        unlabelled_teacher = tp_custom.unlabelled_teacher if tp_custom is not None else "none"
        if unlabelled_teacher != "none" and tp_custom.rule_weight <= 0:
            raise ValueError("unlabelled_teacher needs rule_weight > 0 (the labels are used by the rule loss)")
        # the label of the rules is needed by the teacher and by the exploration that depends on the state
        use_teacher = tp_custom is not None and (tp_custom.rule_weight > 0 or targeted)
        bootstrap_truncation = tp_custom is not None and bool(tp_custom.bootstrap_truncation)
        self.rules = None
        if use_reconnect or use_teacher:
            excluded = radial_action_ids(env.action_space, all_actions) if tp_custom.teacher_no_radial else ()
            self.rules = GridRules(env.action_space, all_actions, tp_custom.rule_rho_safe, tp_custom.rule_rho_danger,
                                   revert_danger=bool(tp_custom.rule_revert_danger), excluded_ids=excluded)
        self._current_label = NO_LABEL

        self._init_replay_buffer()

        # efficient reading of the data (read them by chunk of roughly 1 day
        nb_ts_one_day = 24 * 60 / 5  # number of time steps per day
        self._set_chunk(env, nb_ts_one_day)

        # Create file system related vars
        if save_path is not None:
            save_path = os.path.abspath(save_path)
            os.makedirs(save_path, exist_ok=True)

        if logdir is not None:
            logpath = os.path.join(logdir, self.name)
            self._tf_writer = tf.summary.create_file_writer(logpath, name=self.name)
        else:
            logpath = None
            self._tf_writer = None
        UPDATE_FREQ = training_param.update_tensorboard_freq  # update tensorboard every "UPDATE_FREQ" steps
        SAVING_NUM = training_param.save_model_each

    
        if hasattr(env, "nb_env"):
            nb_env = env.nb_env
            warnings.warn("Training using {} environments".format(nb_env))
            self.__nb_env = nb_env
            self._set_nb_env(nb_env)
        else:
            self.__nb_env = 1
            self._set_nb_env(1)
        if tp_custom is not None and tp_custom.n_step > 1 and self.__nb_env != 1:
            raise ValueError("n_step > 1 works with a single environment only")

        self.init_obs_extraction(env.observation_space)

        training_step = self._training_param.last_step

        self.epsilon = self._training_param.initial_epsilon
        self.epsilon2 = self._training_param.get_next_epsilon2(current_step=training_step)

        # now the number of alive frames and total reward depends on the "underlying environment". It is vector instead
        # of scalar
        alive_frame, total_reward = self._init_global_train_loop()
        reward, done = self._init_local_train_loop()
        epoch_num = 0
        self._losses = np.zeros(iterations)
        alive_frames = np.zeros(iterations)
        total_rewards = np.zeros(iterations)
        new_state = None
        self._reset_num = 0
        self._curr_iter_env = 0
        self._max_reward = env.reward_range[1]

        # action types
        # injection, voltage, topology, line, redispatching = action.get_types()
        self.nb_injection = 0
        self.nb_voltage = 0
        self.nb_topology = 0
        self.nb_line = 0
        self.nb_redispatching = 0
        self.nb_do_nothing = 0

        # for non uniform random sampling of the scenarios
        th_size = None
        self._prev_obs_num = 0
        if self.__nb_env == 1:
            # TODO make this available for multi env too
            if _CACHE_AVAILABLE_DEEPQAGENT:
                if isinstance(env.chronics_handler.real_data, MultifolderWithCache):
                    th_size = env.chronics_handler.real_data.cache_size
            if th_size is None:
                th_size = len(env.chronics_handler.real_data.subpaths)

            # number of time step lived per possible scenarios
            if self._time_step_lived is None or self._time_step_lived.shape[0] != th_size:
                self._time_step_lived = np.zeros(th_size, dtype=np.uint64)
            # number of time a given scenario has been played
            if self._nb_chosen is None or self._nb_chosen.shape[0] != th_size:
                self._nb_chosen = np.zeros(th_size, dtype=np.uint)
            # number of time a given scenario has been played
            if self._proba is None or self._proba.shape[0] != th_size:
                self._proba = np.ones(th_size, dtype=np.float64)

        self._prev_id = 0
        # this is for the "limit the episode length" depending on your previous success
        self._total_sucesses = 0

        if recorder is not None and self.__nb_env != 1:
            warnings.warn("The training recorder works with a single environment only, it is not used")
            recorder = None
        if recorder is not None:
            recorder.start(self)

        
        with tqdm(total=iterations - training_step, disable=not self.verbose) as pbar:
            while training_step < iterations:
                # reset or build the environment
                # TODO: Milad : source of the problem
                initial_state = self._need_reset(env, training_step, epoch_num, done, new_state) 
                initial_state_cpy = initial_state.copy()
                

                # code added to get the right observation format
                if self.__nb_env == 1:
                    obs = env.current_obs
                else:
                    obs = [env.current_obs]
                    
                # Slowly decay the exploration parameter epsilon
                # if self.epsilon > training_param.FINAL_EPSILON:
                self.epsilon = self._training_param.get_next_epsilon(current_step=training_step)
                self.epsilon2 = self._training_param.get_next_epsilon2(current_step=training_step)
                
                # label of the rules, from the current observation (it does not change the random draws). With
                # epsilon_unlabelled, the agent explores more where the rules give no label
                label, label_kind = NO_LABEL, None
                if self.rules is not None and self.__nb_env == 1 and use_teacher:
                    label, label_kind = self.rules.teacher(obs)
                rule_label = label
                teacher_info = None
                if label == NO_LABEL and unlabelled_teacher != "none" and self.rules is not None \
                        and self.__nb_env == 1:
                    label, label_kind, teacher_info = self._teach_unlabelled(env, obs, unlabelled_teacher)
                epsilon = self.epsilon
                if targeted and self.__nb_env == 1 and rule_label == NO_LABEL:
                    epsilon = max(self.epsilon, self._training_param.epsilon_unlabelled)

                # then we need to predict the next moves. Agents have been adapted to predict a batch of data
                pm_i, pq_v, act = self._next_move(initial_state, epsilon, env, obs, self.epsilon2)
                if self.deep_q is not None:
                    self.deep_q.set_pending_expert(None, None)
                if recorder is not None:
                    recorder.set_epsilons(self.epsilon, self.epsilon2)
                    recorder.before_step(self, training_step, obs, self.deep_q.last_decision,
                                         epsilon, self.epsilon2)

                # todo store the illegal / ambiguous / ... actions
                reward, done = self._init_local_train_loop()
                if self.__nb_env == 1:
                    # still the "hack" to have same interface between multi env and env...
                    # yeah it's a pain
                    act = act[0]

                # fixed rule: reconnection, from the current observation
                if self.rules is not None and self.__nb_env == 1:
                    reconnected = False
                    if use_reconnect:
                        act, reconnected = self.rules.with_reconnection(obs, act)
                    self._current_label = label
                    self.last_rules = {"label": int(label), "label_kind": label_kind, "reconnected": reconnected,
                                       "teacher": use_teacher, "epsilon": float(epsilon),
                                       "rule_label": int(rule_label), "unlabelled_teacher": teacher_info}

                temp_observation_obj, temp_reward, temp_done, info = env.step(act)
                # the curriculum of the training stops the episode after this step (see _update_loop)
                capped = (not temp_done) and self._curr_iter_env >= self._max_iter_env_
                env_reward = float(temp_reward)
                env_done = bool(temp_done)

                if self.__nb_env == 1:
                    # dirty hack to wrap them into list
                    temp_observation_obj = [temp_observation_obj]
                    temp_reward = np.array([temp_reward], dtype=np.float32)
                    temp_done = np.array([temp_done], dtype=bool)
                    info = [info]

                new_state = self._convert_obs_train(temp_observation_obj) # TODO: It overwrite the initial_state using the new_state values
                self._updage_illegal_ambiguous(training_step, info)
                done, reward, total_reward, alive_frame, epoch_num \
                    = self._update_loop(done, temp_reward, temp_done, alive_frame, total_reward, reward, epoch_num)

                # update the replay buffer. An episode stopped by the curriculum or the end of the scenario is not a
                # game over: with bootstrap_truncation, its last transition keeps its reward and its next state value
                store_reward, store_done = reward, done
                if bootstrap_truncation and self.__nb_env == 1 \
                        and (capped or (env_done and not info[0].get("exception"))):
                    store_reward = np.array([env_reward], dtype=np.float32)
                    store_done = np.array([False])
                self._episode_end = bool(done[0])  # the n-step returns stop at the end of the episode
                self._store_new_state(initial_state_cpy, pm_i, store_reward, store_done, new_state)

                # now train the model
                if not self._train_model(training_step):
                    # infinite loss in this case
                    raise RuntimeError("ERROR INFINITE LOSS")

                if recorder is not None:
                    recorder.after_step(self, training_step, pm_i[0], act, temp_observation_obj[0], env_reward,
                                        env_done, capped, info[0], float(self._losses[training_step]),
                                        getattr(self, "train_lr", None), int(self._max_iter_env_))

                # Save the network every 1000 iterations
                if training_step % SAVING_NUM == 0 or training_step == iterations - 1:
                    self.save(save_path)

                # save some information to tensorboard
                alive_frames[epoch_num] = np.mean(alive_frame)
                total_rewards[epoch_num] = np.mean(total_reward)
                self._store_action_played_train(training_step, pm_i)
                self._save_tensorboard(training_step, epoch_num, UPDATE_FREQ, total_rewards, alive_frames)
                training_step += 1
                pbar.update(1)

        self.save(save_path)
        if recorder is not None:
            recorder.maybe_eval(self, training_step)
            recorder.close(training_step)

    def _teach_unlabelled(self, env, obs, kind):
        """Label of a state where the rules give none (see ``unlabelled_teacher`` in :class:`TrainingParamCustom`):
        the candidate of lowest simulated maximum rho if it does better than do nothing, judged over
        ``teacher_horizon`` steps if > 0 (with the real next injections of the scenario). Returns (label, kind,
        info). The expert knowledge is kept for the exploration of the same step."""
        start = time.perf_counter()
        expert = None
        if kind == "oracle":
            candidates = range(len(self.rules.all_actions))
        else:
            expert = self.deep_q.get_expert_knowledge(env, obs)
            self.deep_q.set_pending_expert(obs, expert)
            # the actions of the expert, or of its zone for the zone variant (expert_exploration = "zone")
            candidates = self.deep_q._expert_explore_ids(expert)
        tp = self._training_param
        future = future_injections(env, obs, tp.teacher_horizon) if len(candidates) else None
        label, rho, n_sim, n_steps = self.rules.best_action(obs, candidates, future, tp.teacher_top)
        info = {"kind": kind, "candidates": len(candidates), "simulations": n_sim, "lookahead_steps": n_steps,
                "rho": None if label < 0 else round(float(rho), 4),
                "time": time.perf_counter() - start, "expert_time": 0. if expert is None else float(expert["time"])}
        return label, (kind if label >= 0 else None), info

    def _next_move(self, curr_state, epsilon, env, obs, epsilon2=None):
        if self.deep_q is not None:
            pm_i, pq_v = self.deep_q.predict_movement(curr_state, epsilon, env, obs, epsilon2=epsilon2)
        else:
            raise Exception("The model is not yet initialized")
        act = self._convert_all_act(pm_i)
        return pm_i, pq_v, act
    
    # def get_nb_env(self):
    #     return self._DeepQAgent__nb_env
    
    # def set_nb_env(self, val=1):
    #     self._DeepQAgent__nb_env = val
