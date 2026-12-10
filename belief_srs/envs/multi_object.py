"""Mix saved pick-place failures while retaining each dataset's task settings."""

from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import logging
import pickle

import gymnasium as gym
import numpy as np
from omegaconf import OmegaConf, open_dict


logger = logging.getLogger(__name__)
LEGACY_OBJECT_ID_OBJECTS = ("Bread", "Cereal", "Can")
PICK_PLACE_OBJECTS = (*LEGACY_OBJECT_ID_OBJECTS, "Sphere")
PICK_PLACE_TARGETS = {f"PickPlace{name}": name for name in PICK_PLACE_OBJECTS}
TASK_KEY = "recovery_task"


def preserve_policy_object_ids(cfg, policy_cfg):
    """Keep the identity vocabulary that a checkpoint was trained with."""
    if cfg.rl.get("include_object_id", False) and policy_cfg.rl.get("include_object_id", False):
        with open_dict(cfg.rl):
            cfg.rl.object_id_objects = list(policy_cfg.rl.get("object_id_objects", LEGACY_OBJECT_ID_OBJECTS))


def failure_state(record):
    return record.get("state", record)


def load_failure_datasets(directories, fail_filename="failures.pkl"):
    """Annotate copies in memory; never rewrite the source datasets."""
    failures, seen, paths = [], set(), set()
    for directory in directories:
        path = Path(directory).resolve()
        if path in paths:
            raise ValueError(f"Dataset listed more than once: {path}")
        paths.add(path)
        config_path = path / ".hydra/config.yaml"
        if not config_path.is_file():
            raise ValueError(f"{path} needs its collection's .hydra/config.yaml")
        env_cfg = OmegaConf.to_container(OmegaConf.load(config_path).env, resolve=True)
        target = PICK_PLACE_TARGETS.get(env_cfg.get("env_name"))
        if target is None:
            raise ValueError(f"Unsupported mixed-object environment in {path}")
        # Can datasets collected before the goal override used Robosuite's bin 3.
        if target == "Can":
            env_cfg.setdefault("target_bin_id", 3)
        with (path / fail_filename).open("rb") as handle:
            records = pickle.load(handle)
        if not isinstance(records, list) or not records:
            raise ValueError(f"No failure-state list in {path / fail_filename}")
        kept = 0
        for index, record in enumerate(records):
            state = failure_state(record)
            if not {"obs", "mj_xml", "mj_state"} <= state.keys():
                raise ValueError(f"Failure {index} in {path} lacks a simulator snapshot")
            active = [name for name in PICK_PLACE_OBJECTS if f"{name}_pos" in state["obs"]]
            if active != [target]:
                raise ValueError(f"Failure {index} in {path} does not describe {target}")
            # Exact duplicate snapshots must not occur in both train and test.
            fingerprint = (target, env_cfg.get("target_bin_id"), sha256(
                state["mj_xml"].encode() + np.asarray(state["mj_state"]).tobytes()
            ).digest())
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            task = {"dataset": str(path), "object": target, "env": env_cfg, "index": index}
            annotated = dict(state, **{TASK_KEY: task})
            failures.append(dict(record, state=annotated) if "state" in record else annotated)
            kept += 1
        if kept < 2:
            raise ValueError(f"{path} needs at least two distinct failures for train/test splitting")
        logger.info("  %s: %d %s failures (%d exact duplicates omitted)", path, kept, target, len(records) - kept)
    return failures


def close_recovery_env(env, viewer_only=False):
    """Reach the simulator/viewer through wrappers whose Gym close is a no-op."""
    from robosuite.wrappers import Wrapper
    from belief_srs.envs.interactive_viewer import InteractiveViewerWrapper

    while isinstance(env, Wrapper) and not isinstance(env, InteractiveViewerWrapper):
        env = env.env
    if viewer_only:
        if isinstance(env, InteractiveViewerWrapper):
            env._close_viewer()
    else:
        env.close()


class MultiObjectRecoveryEnv(gym.Env):
    """Select one saved task per episode and reuse its normal recovery pipeline.

    balanced_objects samples object, dataset, then failure uniformly. This also
    gives different pose datasets of the same object equal coverage.
    uniform_failures samples directly from the combined failure-state pool.
    """

    metadata = {}

    def __init__(self, start_states, build_env, sampling="balanced_objects"):
        if sampling not in ("balanced_objects", "uniform_failures"):
            raise ValueError("multi_object.sampling must be balanced_objects or uniform_failures")
        self.build_env = build_env
        self.sampling = sampling
        self.children = {}
        self.env = None
        self.active_task = None
        self.set_start_states(start_states)
        try:
            # Check every task's observation/action spaces before training starts.
            for records in self.groups.values():
                self._get_child(records[0])
        except BaseException:
            self.close()
            raise
        self.active_task = failure_state(start_states[0])[TASK_KEY]
        self.env = self.children[self.active_task["dataset"]]
        self.render_mode = self.env.render_mode

    def __getattr__(self, name):
        env = self.__dict__.get("env")
        if name.startswith("__") or env is None:
            raise AttributeError(name)
        return getattr(env, name)

    def set_start_states(self, states):
        if not states:
            raise ValueError("Mixed-object recovery needs nonempty start states")
        groups, objects = defaultdict(list), defaultdict(list)
        for record in states:
            task = failure_state(record).get(TASK_KEY)
            if task is None:
                raise ValueError("Mixed-object starts must retain recovery_task metadata")
            groups[task["dataset"]].append(record)
            if task["dataset"] not in objects[task["object"]]:
                objects[task["object"]].append(task["dataset"])
        self.start_states = list(states)
        self.groups, self.object_datasets = dict(groups), dict(objects)

    def _get_child(self, record):
        task = failure_state(record)[TASK_KEY]
        key = task["dataset"]
        if key not in self.children:
            child = self.build_env(task["env"], [failure_state(item) for item in self.groups[key]])
            if self.children:
                if child.observation_space != self.observation_space or child.action_space != self.action_space:
                    close_recovery_env(child)
                    raise ValueError("All mixed-object tasks must have matching observation and action spaces; use common observation keys")
            else:
                self.observation_space = child.observation_space
                self.action_space = child.action_space
            self.children[key] = child
        return self.children[key]

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)
        # Keep one visible window when the active object's environment changes.
        if self.env is not None:
            close_recovery_env(self.env, viewer_only=True)
        if self.sampling == "balanced_objects":
            names = list(self.object_datasets)
            name = names[np.random.randint(len(names))]
            datasets = self.object_datasets[name]
            records = self.groups[datasets[np.random.randint(len(datasets))]]
        else:
            records = self.start_states
        record = records[np.random.randint(len(records))]
        self.active_task = failure_state(record)[TASK_KEY]
        self.env = self._get_child(record)
        self.env.set_start_states([failure_state(record)])
        obs, info = self.env.reset(options=options)
        info.update(object_name=self.active_task["object"], source_dataset=self.active_task["dataset"])
        return obs, info

    def _tag_state(self, state):
        return dict(state, **{TASK_KEY: self.active_task})

    def observe_true_state(self, *args, **kwargs):
        return self._tag_state(self.env.observe_true_state(*args, **kwargs))

    def step(self, action, *args, **kwargs):
        obs, reward, terminated, truncated, info = self.env.step(action, *args, **kwargs)
        info.update(object_name=self.active_task["object"], source_dataset=self.active_task["dataset"])
        for key in ("state", "true_state"):
            if key in info:
                info[key] = self._tag_state(info[key])
        return obs, reward, terminated, truncated, info

    def render(self):
        return self.env.render()

    def close(self):
        for child in self.children.values():
            close_recovery_env(child)
        self.children.clear()

