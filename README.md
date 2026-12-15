# RecoveryChaining 1.1

RecoveryChaining is a method that allows a robot to recover from a failure by reusing its nominal controllers and a small set of action primitives. A learned recovery policy chooses which actions to take before the robot continues the task.

![Recovery across four objects](assets/recovery-generalization.gif)

This repository presents my project exploring and extending the original method. I trained and evaluated recovery policies across different objects and initial poses, and investigated how policy observations and retries after detected failures affect recovery. The code supports running these pick-and-place experiments on macOS.

- [Original paper](https://arxiv.org/abs/2410.13979)
- [Original code](https://github.com/shivamvats/recovery-chaining)
- [Project page](https://just-kirill.github.io/projects/recoverychaining/)

## Setup

The setup below uses an Apple Silicon Mac and Python 3.10. The package versions in `requirements-macos.txt` match the environment used for the experiments.

1. Clone the repository and enter its directory.

   ```bash
   git clone git@github.com:kirillk11/recovery_chain.git
   cd recovery_chain
   ```

2. Create and activate a virtual environment with Python 3.10.

   ```bash
   python3.10 -m venv .venv
   source .venv/bin/activate
   ```

   If `python3.10` is unavailable, install Python 3.10 first. For example, with Homebrew, run `brew install python@3.10`.

3. Install the libraries and the project package.

   ```bash
   python -m pip install -r requirements-macos.txt
   python -m pip install --no-deps -e .
   ```

4. Check that the experiment script loads its configuration.

   ```bash
   python scripts/learn_recoveries.py --cfg job
   ```

## Collect failure demonstrations

The nominal controllers run from randomized initial states. The script saves detected failure states in `failures.pkl` and recorded attempts in `demos.pkl`. It stops when it collects the requested number of failures or reaches `failures.max_evals`.

```bash
python scripts/learn_recoveries.py \
  env=pick_place \
  failures.learn=True \
  failures.nfails=50 \
  failures.max_evals=1000 \
  seed=37 \
  render=False \
  tag=bread_failures
```

Each run gets its own directory under `outputs/<date>/`. Collection also creates `fail_clusters.pkl` with a training and held-out split.

The available object configurations:
`env=pick_place_bread_up`, 
`env=pick_place_bread_side`, 
`env=pick_place_can_up`, 
`env=pick_place_can_side`, 
`env=pick_place_cereal`, 
`env=pick_place_sphere`. 
Cereal starts on its side by default. Add `env.initial_pose=upright` to collect upright cereal.

## Train a recovery policy

This example uses the included upright-bread failures. PPO starts episodes from saved failure states and collects new experience in simulation. The split is made at the start of this run, with 30% of the failures held out for validation.

```bash
python scripts/learn_recoveries.py \
  recoveries.learn=True \
  env=pick_place \
  rl=rc_pick_place_proprio \
  pick_place_data_dir=failures_dataset/pick_place_bread_up_150_20261129_233412 \
  clusters.learn=True \
  clusters.test_fraction=0.3 \
  rl.include_horizon=True \
  rl.horizon_unit=policy_decisions \
  rl.hl_horizon=20 \
  rl.learn.timestep_unit=policy_decisions \
  rl.learn.n_total_steps=30000 \
  rl.eval.eval_freq=2000 \
  rl.eval.n_eval_episodes=200 \
  seed=37 \
  device=cpu \
  num_cpus=1 \
  render=False \
  tag=bread_proprio_h20
```

To use simulator object-state observations, change `rl=rc_pick_place_proprio` to `rl=rc_pick_place`. Add `rl.include_object_id=True` to include a one-hot object label. Add `rl.retry_recovery=True` to let the policy choose another action after a detected failure, within the same horizon.

The run directory contains the saved configuration, split, TensorBoard logs, and a `policies/` folder. The best validation checkpoint uses `best_eval_model.zip` and `best_eval_vecnorm.pkl`. The final checkpoint uses `final_cluster_0.zip` and `final_cluster_0_vecnorm.pkl`. Use each policy with its matching normalization file.

## Train on multiple objects

Provide the collection directories in `multi_object.data_dirs`. Each must contain `failures.pkl` and `.hydra/config.yaml`; the latter identifies the object and environment used for collection. This example trains on the included bread, cereal, can, and sphere datasets.

```bash
python scripts/learn_recoveries.py \
  recoveries.learn=True \
  env=pick_place \
  rl=rc_pick_place_proprio \
  'multi_object.data_dirs=[failures_dataset/pick_place_bread_up_150_20261129_233412,failures_dataset/pick_place_bread_side_150_20261129_234517,failures_dataset/pick_place_cereal_up_150_20261129_233457,failures_dataset/pick_place_cereal_side_150_20261129_233706,failures_dataset/pick_place_can_side_150_20261129_234344,failures_dataset/pick_place_sphere_300_20261129_233506]' \
  clusters.learn=True \
  clusters.test_fraction=0.3 \
  rl.include_horizon=True \
  rl.include_object_id=True \
  rl.horizon_unit=policy_decisions \
  rl.hl_horizon=20 \
  rl.learn.timestep_unit=policy_decisions \
  rl.learn.n_total_steps=30000 \
  rl.eval.eval_freq=2000 \
  rl.eval.n_eval_episodes=200 \
  seed=37 \
  device=cpu \
  num_cpus=1 \
  render=False \
  tag=mixed_proprio_labels_h20
```

The code splits each dataset into training and held-out failures before combining them. The default `multi_object.sampling=balanced_objects` samples objects evenly during training. Changing the seed can also change the split.

## Evaluate a trained policy

Set `RUN` to the directory of a completed **single-object bread run**. Keep the quotes around the path, especially if its name contains a colon.

```bash
RUN="$PWD/outputs/DATE/RUN_DIRECTORY"
DATA="$PWD/failures_dataset/pick_place_bread_up_150_20261129_233412"

python scripts/learn_recoveries.py \
  --config-path "$RUN/.hydra" --config-name config \
  recoveries.learn=False \
  evaluate.evaluate_recovery=True \
  evaluate.evaluate_chain=False \
  clusters.learn=True \
  "pick_place_data_dir='$DATA'" \
  "evaluate.path_to_policy='$RUN/policies/best_eval_model.zip'" \
  "evaluate.path_to_vnorm='$RUN/policies/best_eval_vecnorm.pkl'" \
  nevals=100 \
  render=False \
  device=cpu \
  num_cpus=1 \
  tag=eval_bread
```

Replace `DATE/RUN_DIRECTORY` with the actual path. This recreates the split using the dataset, split fraction, and seed saved with the run. Keep those settings unchanged to evaluate its held-out failures. Evaluation samples from the held-out pool, so `nevals` is the number of attempts and states can repeat. Results are saved in a new output directory as `eval_info.pkl`.

To evaluate a **multi-object run**, use the same command with `RUN` set to that run, omit `DATA`, and replace the `clusters.learn=True` and `pick_place_data_dir` lines with these two lines:

```bash
  clusters.learn=False \
  "pick_place_data_dir='$RUN'" \
```

The saved run configuration must still point to the original dataset directories, and the run must contain `fail_clusters.pkl`. To compare evaluation with and without retries, run the command twice with `rl.retry_recovery=True` and `rl.retry_recovery=False`.

## Watch demonstrations and recovery

The viewer reconstructs recorded poses for the nominal attempt. With a policy selected, it then restores the failure state and runs recovery live. On macOS, launch the native MuJoCo viewer with `mjpython`.

```bash
DATA="$PWD/failures_dataset/pick_place_bread_up_150_20261129_233412"
RUN="$PWD/outputs/DATE/RUN_DIRECTORY"

export DYLD_FALLBACK_LIBRARY_PATH="/usr/lib${DYLD_FALLBACK_LIBRARY_PATH:+:$DYLD_FALLBACK_LIBRARY_PATH}"

MPLBACKEND=Agg .venv/bin/mjpython scripts/view_demos.py \
  --data-dir "$DATA" \
  --policy-run "$RUN" \
  --checkpoint best \
  --split test \
  --start 0 \
  --count 5 \
  --speed 1.0 \
  --start-paused \
  --pause-at-failure \
  --pause-after-recovery
```

Use a dataset included in the selected run's saved split. Press Space or P to play and pause, and use the mouse to move the camera. Add `--retry-recovery` to enable retries during playback. Remove `--policy-run "$RUN"` and `--split test` to watch the recorded attempts alone. For a nominal-controller retry, replace those options with `--nominal-retry`.

## Plot training

```bash
RUN="$PWD/outputs/DATE/RUN_DIRECTORY"
python scripts/plot_training.py "$RUN" --output-dir outputs/plots/my_run
```

The script writes success-rate and PPO-loss plots, along with CSV files, to the chosen directory. Pass multiple run directories before `--output-dir` to compare training curves with the same step unit.

You can also inspect TensorBoard logs with:

```bash
tensorboard --logdir outputs --host 127.0.0.1 --port 6006
```

Open `http://127.0.0.1:6006` in your browser. The `outputs/` directory is Git-ignored, so save or share the checkpoints and results you want to keep.
