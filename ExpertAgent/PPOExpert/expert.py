"""Online query of the expert system ExpertOp4Grid ("alphaDeesp") from an observation.

Same analysis as the extraction scripts (``ExpertAgent/utils/extractExpertActions.py``) and as
:meth:`ExpertAgent.DeepQExpert.DeepQ_NN.DeepQ_NN.get_expert_knowledge`, but the result is a list of grid2op actions
ranked by the expert, not limited to a fixed action space: the agent can reach topologies that the offline
extraction never kept.
"""
import os
import time
import contextlib
import configparser
import logging

import numpy as np
import pandas as pd

from alphaDeesp.core.grid2op.Grid2opSimulation import Grid2opSimulation
from alphaDeesp.core.graphsAndPaths import OverFlowGraph
from alphaDeesp.core.alphadeesp import AlphaDeesp

from ExpertAgent.utils.helper_functions import get_package_root

logger = logging.getLogger(__name__)


def expert_config(grid_path: str):
    """The parameters of ExpertOp4Grid (``ExpertAgent/utils/config.ini``) for the grid of ``grid_path``"""
    config = configparser.ConfigParser()
    config.read(os.path.join(get_package_root(), "utils", "config.ini"))
    config.set("DEFAULT", "gridPath", str(grid_path))
    return config["DEFAULT"]


class ExpertProposer:
    """Actions proposed by the expert for an observation, best first.

    - if a line is overloaded (``rho > 1``), the expert works on the lines loaded at 0.99 or more and its
      candidates of simulated score 3 or 4 are kept (score first, then efficacy);
    - else (``preventive``), it works on the most loaded line, and a candidate is kept if, simulated, it lowers the
      maximum rho by at least ``min_relief`` without game over nor new overload (lowest maximum rho first).

    The result of the last observation is cached: asking for the k-th proposal of the same state queries the
    expert once. The global numpy random state is kept unchanged.
    """

    def __init__(self, env, min_relief: float = 0.05):
        self.env = env
        self.min_relief = float(min_relief)
        self.config = expert_config(env.get_path_env())
        self._cache_key = None
        self._cache = None
        self.n_queries = 0
        self.n_errors = 0
        self.total_time = 0.

    def proposals(self, obs):
        """(list of grid2op actions, info) for ``obs``"""
        key = (obs.current_step, obs.rho.tobytes(), obs.topo_vect.tobytes())
        if key == self._cache_key:
            return self._cache
        result = self._query(obs)
        self._cache_key, self._cache = key, result
        return result

    def _query(self, obs):
        info = {"rule": None, "ltc": [], "zone": [], "n_candidates": 0, "time": 0., "error": None}
        rho = np.asarray(obs.rho, dtype=float)
        if rho.max() > 1.:
            info["rule"] = "overload"
            ltc = [int(l) for l in np.argsort(-rho) if rho[l] >= 0.99]
        else:
            info["rule"] = "preventive"
            ltc = [int(np.argmax(rho))]
        info["ltc"] = ltc
        rng_state = np.random.get_state()
        start = time.perf_counter()
        actions = []
        try:
            with open(os.devnull, "w") as devnull, \
                    contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
                sim = Grid2opSimulation(obs, self.env.action_space, self.env.observation_space,
                                        param_options=self.config, debug=False, ltc=ltc, plot=False)
                g_over = OverFlowGraph(sim.topo, ltc, sim.get_dataframe())
                simulator_data = {"substations_elements": sim.get_substation_elements(),
                                  "substation_to_node_mapping": sim.get_substation_to_node_mapping(),
                                  "internal_to_external_mapping": sim.get_internal_to_external_mapping()}
                alphadeesp = AlphaDeesp(g_over.get_graph(), sim.get_dataframe(), simulator_data,
                                        sim.substation_in_cooldown)
                alphadeesp.identify_routing_buses()
                ranked_combinations = alphadeesp.get_ranked_combinations()
                results, candidates = sim.compute_new_network_changes(ranked_combinations)
            info["n_candidates"] = int(results.shape[0])
            zone = pd.to_numeric(results["Substation ID"], errors="coerce").dropna()
            info["zone"] = list(dict.fromkeys(int(s) for s in zone if 0 <= s < obs.n_sub))
            kept = []
            if info["rule"] == "overload":
                scores = pd.to_numeric(results["Topology simulated score"], errors="coerce")
                efficacy = pd.to_numeric(results.get("Efficacity", pd.Series(0., index=results.index)),
                                         errors="coerce").fillna(0.)
                for idx in results.index[scores >= 3]:
                    kept.append(((-float(scores[idx]), -float(efficacy[idx])), idx))
            else:
                for idx in results.index:
                    sim_obs, _, done, sim_info = obs.simulate(candidates[idx], time_step=0)
                    if done or sim_info.get("exception"):
                        continue
                    new_max = float(np.max(sim_obs.rho))
                    if new_max < 1. and new_max <= rho.max() - self.min_relief:
                        kept.append(((new_max, 0.), idx))
            for _, idx in sorted(kept, key=lambda x: x[0]):
                if candidates[idx] not in actions:
                    actions.append(candidates[idx])
        except Exception as exc:  # the expert must not stop a long training
            info["error"] = f"{type(exc).__name__}: {exc}"
            actions = []
            self.n_errors += 1
            if self.n_errors <= 10:
                logger.warning("ExpertOp4Grid failed: %s", info["error"])
        finally:
            info["time"] = time.perf_counter() - start
            self.n_queries += 1
            self.total_time += info["time"]
            np.random.set_state(rng_state)
        return actions, info
