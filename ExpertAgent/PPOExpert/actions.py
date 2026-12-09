"""The discrete action space of the PPO agent: a list of grid2op actions, one output of the policy per action."""
import os
from typing import Optional

import numpy as np

from ExpertAgent import ASSETS
from ExpertAgent.DeepQExpert.rules import radial_action_ids

DEFAULT_ACTIONS = "whole_action_space.npz"


def load_actions(action_space, path: Optional[str] = None):
    """The actions saved in a ``.npz`` (array ``action_space`` of action vectors), by default the 603 actions of
    ``ExpertAgent/assets/whole_action_space.npz`` (expert actions of score 3 or 4 extracted offline)"""
    path = path or os.path.join(ASSETS, DEFAULT_ACTIONS)
    if not os.path.isabs(path) and not os.path.exists(path):
        path = os.path.join(ASSETS, path)
    data = np.load(path, allow_pickle=True)
    vectors = data["action_space"] if "action_space" in data.files else data[data.files[0]]
    actions = []
    for vector in vectors:
        action = action_space()
        action.from_vect(np.asarray(vector, dtype=np.float32))
        actions.append(action)
    return actions


def reference_actions(action_space, substations):
    """For each substation, the action that puts all its elements on bus 1 (its reference topology)"""
    actions = {}
    for sub in sorted(set(int(s) for s in substations)):
        n_elements = int(action_space.sub_info[sub])
        actions[sub] = action_space({"set_bus": {"substations_id": [(sub, np.ones(n_elements, dtype=int))]}})
    return actions


def changed_substations(action_space, action):
    topo_to_sub = np.asarray(action_space._topo_vect_to_sub, dtype=int)
    return sorted(set(topo_to_sub[np.asarray(action.set_bus) != 0].tolist()))


def build_action_list(action_space, path: Optional[str] = None, do_nothing: bool = True, references: bool = False,
                      no_radial: bool = False):
    """(actions, info): the list of actions of the agent and a description of it.

    - ``do_nothing``: do nothing is action 0 (the 603 actions do not contain it: an agent asked only in danger
      must be able to leave the grid as it is);
    - ``references``: one more action per substation changed by the list, that puts it back in its reference
      topology (what the "recovery" heuristic does), so that the agent can learn to do it;
    - ``no_radial``: remove the actions that leave a generator or a load on a bus fed by a single line (see
      :func:`ExpertAgent.DeepQExpert.rules.radial_action_ids`).

    ``info`` gives the ids of do nothing (or None), of the reference actions (by substation) and of the radial
    actions kept in the list.
    """
    base = load_actions(action_space, path)
    n_base = len(base)
    radial = set(radial_action_ids(action_space, base))
    if no_radial:
        base = [a for i, a in enumerate(base) if i not in radial]
    actions = ([action_space({})] if do_nothing else []) + base
    subs = sorted({s for a in base for s in changed_substations(action_space, a)})
    reference_ids = {}
    if references:
        for sub, action in reference_actions(action_space, subs).items():
            if action not in actions:
                actions.append(action)
            reference_ids[sub] = actions.index(action)
    radial_ids = radial_action_ids(action_space, actions)
    info = {"n_actions": len(actions), "n_loaded": n_base, "n_radial_loaded": len(radial),
            "radial_removed": bool(no_radial), "do_nothing_id": 0 if do_nothing else None,
            "reference_ids": reference_ids, "radial_ids": radial_ids, "substations": subs,
            "path": path or DEFAULT_ACTIONS}
    return actions, info
