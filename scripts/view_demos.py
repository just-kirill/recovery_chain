"""Visualize recorded robot/object poses from a collection's demos.pkl.

The recorded prefix reconstructs observations, not physics. With --policy-run or
--nominal-retry, restore each failure snapshot and continue with live controllers.
On macOS use mjpython for the native viewer. No training or files are generated.
"""

import argparse
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
import pickle
import time

import numpy as np
from omegaconf import OmegaConf, open_dict

from learn_recoveries import make_env, wrap_env
from belief_srs.envs.interactive_viewer import InteractiveViewerWrapper
from belief_srs.envs.multi_object import preserve_policy_object_ids


def snapshot_key(state):
    state = state.get("state", state)
    return sha256(state["mj_xml"].encode() + np.asarray(state["mj_state"]).tobytes()).digest()


def load_failure_demos(data_dir, demos):
    """Pair failures with their full recorded attempts without rewriting data."""
    aligned = data_dir / "failure_starts.pkl"
    if aligned.is_file():
        with aligned.open("rb") as handle:
            starts = pickle.load(handle)["starts"]
        if len(starts) != len(demos):
            raise ValueError("failure_starts.pkl must contain one matching snapshot per demo")
        pairs = list(zip(demos, starts))
    else:
        with (data_dir / "failures.pkl").open("rb") as handle:
            starts = [record.get("state", record) for record in pickle.load(handle)]

        def observation_key(obs):
            return tuple(np.asarray(obs[key]).tobytes()
                         for key in ("robot0_proprio-state", "object-state"))

        attempts = {}
        for demo in demos:
            attempts.setdefault(observation_key(demo["state"][-1]["obs"]), []).append(demo)
        pairs = []
        for index, state in enumerate(starts):
            matches = attempts.get(observation_key(state["obs"]), [])
            if len(matches) != 1:
                raise ValueError(f"Failure {index} has {len(matches)} matching recorded attempts; cannot choose a full trajectory safely")
            pairs.append((matches[0], state))
    for demo, state in pairs:
        for key in ("robot0_proprio-state", "object-state"):
            if not np.array_equal(demo["state"][-1]["obs"][key], state["obs"][key]):
                raise ValueError("Recorded trajectory and failure snapshot do not match")
    return [demo for demo, _ in pairs], [state for _, state in pairs]


def set_recorded_pose(env, obs):
    """Restore the arm, gripper, and active object's recorded kinematic pose."""
    robot = env.robots[0]
    prefix = robot.robot_model.naming_prefix
    joints = robot._ref_joint_pos_indexes
    angles = np.arctan2(obs[f"{prefix}joint_pos_sin"], obs[f"{prefix}joint_pos_cos"])
    # Choose equivalent angles closest to the previous frame's configuration.
    angles += 2 * np.pi * np.round((env.sim.data.qpos[joints] - angles) / (2 * np.pi))
    env.sim.data.qpos[joints] = angles
    env.sim.data.qpos[robot._ref_gripper_joint_pos_indexes] = obs[f"{prefix}gripper_qpos"]
    env.sim.data.qvel[:] = 0
    env.sim.data.qvel[robot._ref_joint_vel_indexes] = obs[f"{prefix}joint_vel"]
    env.sim.data.qvel[robot._ref_gripper_joint_vel_indexes] = obs[f"{prefix}gripper_qvel"]
    for obj in env.objects:
        if f"{obj.name}_pos" in obs:
            # Robosuite observations use xyzw, while MuJoCo free joints use wxyz.
            quat = np.asarray(obs[f"{obj.name}_quat"])
            pose = np.r_[obs[f"{obj.name}_pos"], quat[[3, 0, 1, 2]]]
            env.sim.data.set_joint_qpos(obj.joints[0], pose)
    env.sim.forward()


def get_native_viewer(env):
    native = env
    while not isinstance(native, InteractiveViewerWrapper):
        native = native.env
    return native


def restore_failure(env, state):
    """Restore dynamics without resetting the camera/model or starting a new scene."""
    native = get_native_viewer(env)
    lock = native.viewer.lock() if native.viewer is not None else nullcontext()
    with lock:
        env.sim.set_state_from_flattened(state["mj_state"])
        env.sim.forward()
        env.set_time(np.asarray(state["obs"].get("time", [0])).item())
        env.reset_option_time()
        obs = env._get_observations(force_update=True)
    return obs


def pause_at_handoff(env, label):
    print(f"Failure reached. Press Space/P to start {label}.", flush=True)
    native = get_native_viewer(env)
    native._paused = True
    native.render()


def continue_recovery(env, recovery, state, pause_at_failure=False):
    # Start with the full budget, independent of the recorded prefix duration.
    obs = restore_failure(env, state)
    if pause_at_failure:
        pause_at_handoff(env, "recovery")
    while True:
        normalized = recovery.vecnorm_env.normalize_obs(obs.reshape(1, -1))
        action, _ = recovery.model.predict(normalized, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(int(action[0]))
        if info.get("detector_interruption") and "detector_interruptions" in info:
            print(f"Detector interrupted action {int(action[0])} "
                  f"(interruption {info['detector_interruptions']}).", flush=True)
        if terminated or truncated:
            # Step the Gym environment directly: VecEnv's automatic reset would
            # replace the visible terminal scene before the user could inspect it.
            print(f"Recovery finished: success={info['is_success']}, reward={reward:g}, "
                  f"horizon_reached={bool(info.get('recovery_timeout', info.get('TimeLimit.truncated')))}", flush=True)
            return info


def continue_nominal(env, state, pause_at_failure=False):
    restore_failure(env, state)
    if pause_at_failure:
        pause_at_handoff(env, "the nominal retry")
    # wrap_env adds the full original chain as the first terminal action.
    action = env.get_term_action_ids()[0]
    _, reward, _, _, info = env.step(action)
    print(f"Nominal retry finished: success={info['is_success']}, reward={reward:g}", flush=True)
    return info


def play_demos(env, demos, start=0, count=5, recovery=None, failure_starts=None,
               pause_at_failure=False, pause_after_recovery=False, nominal_retry=False):
    native = get_native_viewer(env)
    live = recovery is not None or nominal_retry
    for index in range(start, min(start + count, len(demos))):
        demo = demos[index]
        frames = demo["state"]
        print(f"Demo {index}: {len(frames)} recorded poses, "
              f"recorded reward sum={sum(demo['reward']):g}", flush=True)
        if live:
            # Load this snapshot's XML/model once before displaying its prefix.
            # At the handoff only restore state, so the same camera stays open.
            env.set_start_states([failure_starts[index]])
        env.reset()
        for frame in frames:
            # Honor pause before advancing to the next recorded pose.
            if native.viewer is not None:
                native.render()
            lock = native.viewer.lock() if native.viewer is not None else nullcontext()
            with lock:
                set_recorded_pose(env, frame["obs"])
            native.render()
            started = time.monotonic()
            while time.monotonic() - started < env.control_timestep / native.speed:
                time.sleep(0.01)
                native.render()
        if live:
            if nominal_retry:
                continue_nominal(env, failure_starts[index], pause_at_failure)
            else:
                continue_recovery(env, recovery, failure_starts[index], pause_at_failure)
            if pause_after_recovery:
                print("Inspect the result. Press Space/P for the next demo (close window to exit).", flush=True)
                native._paused = True
                native.render()
        elif pause_at_failure and sum(demo["reward"]) == 0:
            print("Recorded failure reached. Press Space/P to continue (close window to exit).", flush=True)
            native._paused = True
            native.render()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path, help="Collection folder containing demos.pkl and its .hydra/config.yaml")
    parser.add_argument("--start", type=int, default=0, help="First index after failure/split filtering (zero-based)")
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--start-paused", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--policy-run", type=Path, help="Training run supplying the policy, normalization, input/horizon settings, and saved split")
    mode.add_argument("--nominal-retry", action="store_true", help="Restart the full original nominal chain from each recorded failure")
    parser.add_argument("--split", choices=("all", "train", "test"), default="all",
                        help="Filter this dataset using the policy run's saved split; test shows held-out failures")
    parser.add_argument("--checkpoint", choices=("best", "final"), default="best")
    parser.add_argument("--recovery-horizon", type=int,
                        help="Override the live recovery limit in the policy's saved units (controller steps or policy decisions)")
    parser.add_argument("--cereal-lift-height", type=float,
                        help="Override the saved cereal lift height in meters for live controllers")
    parser.add_argument("--failures-only", action="store_true", help="Show only failed attempts; automatic with live recovery/retry")
    parser.add_argument("--disable-failure-detection", action="store_true", help="Continue past force/empty-grasp heuristics; still stop on success")
    parser.add_argument("--retry-recovery", action="store_true",
                        help="After a detector interrupt or unsuccessful nominal action, let the policy choose again within its remaining horizon")
    parser.add_argument("--pause-at-failure", action="store_true",
                        help="Pause at the end of an unsuccessful recorded attempt or before live recovery/retry")
    parser.add_argument("--pause-after-recovery", "--pause-after-result", dest="pause_after_recovery", action="store_true")
    args = parser.parse_args()
    if args.retry_recovery and (not args.policy_run or args.disable_failure_detection):
        parser.error("--retry-recovery requires --policy-run and enabled failure detection")
    if args.start < 0 or args.count <= 0:
        parser.error("--start must be nonnegative and --count must be positive")
    if args.cereal_lift_height is not None and (not np.isfinite(args.cereal_lift_height) or args.cereal_lift_height <= 0):
        parser.error("--cereal-lift-height must be positive and finite")
    cfg = OmegaConf.load(args.data_dir / ".hydra/config.yaml")
    with (args.data_dir / "demos.pkl").open("rb") as handle:
        demos = pickle.load(handle)
    if not isinstance(demos, list):
        parser.error("Expected a collected demo list")
    failure_starts = None
    live = bool(args.policy_run or args.nominal_retry)
    if args.recovery_horizon is not None and (not live or args.recovery_horizon <= 0):
        parser.error("--recovery-horizon requires live recovery/retry and a positive integer")
    if args.split != "all" and not args.policy_run:
        parser.error("--split train/test requires --policy-run to select its saved split")
    if live or args.failures_only:
        try:
            demos, failure_starts = load_failure_demos(args.data_dir, demos)
        except (ValueError, FileNotFoundError) as error:
            parser.error(str(error))
    if args.split != "all":
        with (args.policy_run / "fail_clusters.pkl").open("rb") as handle:
            clusters = pickle.load(handle)
        selected = {snapshot_key(state) for group in clusters[args.split].values() for state in group}
        pairs = [(demo, state) for demo, state in zip(demos, failure_starts) if snapshot_key(state) in selected]
        demos = [demo for demo, _ in pairs]
        failure_starts = [state for _, state in pairs]
    if args.start >= len(demos):
        parser.error(f"Only {len(demos)} trajectories match this dataset/split; choose a smaller --start or another --split")
    print(f"Dataset: {args.data_dir}; split: {args.split}; {len(demos)} available trajectories", flush=True)
    if live:
        from hydra import compose, initialize_config_dir

        # Keep the checkpoint's observation/horizon settings, and fill newer
        # controller settings from the current defaults, as normal evaluation does.
        with initialize_config_dir(version_base=None, config_dir=str(Path(__file__).resolve().parents[1] / "cfg")):
            defaults = compose(config_name="learn_recoveries")
        policy_cfg = OmegaConf.load(args.policy_run / ".hydra/config.yaml") if args.policy_run else cfg
        dataset_env = cfg.env
        # Saved tasks can add fields absent from the default bread environment.
        with open_dict(defaults):
            cfg = OmegaConf.merge(defaults, policy_cfg)
        preserve_policy_object_ids(cfg, policy_cfg)
        cfg.env = dataset_env
        # Live controllers use today's lift height, including for older policies.
        cfg.rl.cereal_grasp.lift_height = defaults.rl.cereal_grasp.lift_height
    if args.recovery_horizon is not None:
        unit = cfg.rl.get("horizon_unit", "controller_steps")
        key = "hl_horizon" if unit == "policy_decisions" else "ll_horizon"
        cfg.rl[key] = args.recovery_horizon
        print(f"Recovery horizon: {args.recovery_horizon} {unit}", flush=True)
    if args.cereal_lift_height is not None:
        cfg.rl.cereal_grasp.lift_height = args.cereal_lift_height
    if args.retry_recovery:
        cfg.rl.retry_recovery = True
    if args.disable_failure_detection:
        with open_dict(cfg.rl):
            cfg.rl.failure_detection = False
    cfg.render = True
    cfg.failures.record = False
    cfg.evaluate.record_video = False
    cfg.visualization.viewer = "mujoco"
    cfg.visualization.speed = args.speed
    cfg.visualization.start_paused = args.start_paused
    description = "Recorded-pose reconstruction; no physics replay or new rollouts."
    if args.policy_run:
        description = "Recorded nominal poses, then live trained recovery."
    elif args.nominal_retry:
        description = "Recorded nominal poses, then a full nominal-plan retry without a learned policy."
    print(description, flush=True)
    if args.disable_failure_detection:
        print("Failure detection disabled for live execution; success still ends the attempt.", flush=True)
    env = make_env(cfg)
    try:
        recovery = None
        if live:
            env = wrap_env(env, cfg, failure_starts, cfg.recoveries.goal,
                           tuple(cfg.recoveries.clusters[0]), render_mode="human", test=True)
        if args.policy_run:
            from belief_srs.skills.recovery_skill import RecoverySkillDRL
            from stable_baselines3.common.vec_env import DummyVecEnv

            recovery = RecoverySkillDRL(cfg)
            policy_file, norm_file = (("best_eval_model.zip", "best_eval_vecnorm.pkl")
                                     if args.checkpoint == "best" else
                                     ("final_cluster_0.zip", "final_cluster_0_vecnorm.pkl"))
            print(f"Policy: {args.policy_run}; checkpoint: {args.checkpoint}", flush=True)
            recovery.load(str(args.policy_run / "policies" / policy_file),
                          str(args.policy_run / "policies" / norm_file),
                          DummyVecEnv([lambda: env]))
            recovery.vecnorm_env.training = False
            recovery.vecnorm_env.norm_reward = False
            recovery.vecnorm_env.norm_obs = True
        play_demos(env, demos, args.start, args.count, recovery, failure_starts,
                   args.pause_at_failure, args.pause_after_recovery, args.nominal_retry)
    except KeyboardInterrupt:
        pass
    finally:
        # The outer failure detector inherits Gym's no-op close method.
        get_native_viewer(env).close()


if __name__ == "__main__":
    main()
