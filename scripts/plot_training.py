"""Plot existing PPO logs; no simulation or training. Run from the project root."""

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
from omegaconf import OmegaConf
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--smooth-window", type=int, default=9)
    args = parser.parse_args()
    if args.smooth_window < 1:
        parser.error("--smooth-window must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12,
                         "figure.facecolor": "white", "pdf.fonttype": 42})
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#6B4C9A"]
    metrics = [("train/loss", "Combined PPO loss (last minibatch)"),
               ("train/policy_gradient_loss", "Actor loss (clipped PPO objective)"),
               ("train/value_loss", "Critic loss (mean squared error)")]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    object_fig, object_axes = plt.subplots(2, 2, figsize=(13, 8.5))
    objects = ["Bread", "Cereal", "Can", "Sphere"]
    validation_rows, loss_rows, manifest, units = [], [], [], set()
    max_step = 0
    for index, run in enumerate(args.runs):
        cfg = OmegaConf.load(run / ".hydra/config.yaml")
        unit = cfg.rl.learn.get("timestep_unit", "controller_steps")
        units.add(unit)
        if len(units) > 1:
            raise ValueError("Cannot compare runs whose step axes use different units")
        proprio = "object-state" not in cfg.rl.obs_keys
        label = "Proprio" if proprio else "Privileged"
        label += " + labels" if cfg.rl.get("include_object_id", False) else " / no labels"
        arch = list(cfg.rl.PPO.policy.net_arch.pi)
        if arch != [256, 256]:
            label += " / " + "–".join(map(str, arch))
        color = colors[index % len(colors)]
        with np.load(run / "policies/evaluations.npz", allow_pickle=False) as data:
            steps = data["timesteps"]
            outcomes = data["successes"].astype(bool)
            names = data["objects"] if "objects" in data else None
            if outcomes.shape[0] != len(steps) or np.any(np.diff(steps) <= 0):
                raise ValueError(f"Unexpected evaluation shape or steps in {run}")
            rates = 100 * outcomes.mean(axis=1)
            axes[0, 0].plot(steps, rates, "o-", color=color, ms=4, lw=1.8, label=label)
            for step_index, (step, success) in enumerate(zip(steps, outcomes)):
                validation_rows.append(dict(run=str(run), policy=label, step=int(step),
                                            object="All", episodes=len(success),
                                            successes=int(success.sum()), success_percent=float(success.mean()*100)))
                if names is not None:
                    for target in objects:
                        selected = success[names[step_index] == target]
                        if len(selected):
                            validation_rows.append(dict(run=str(run), policy=label, step=int(step),
                                                        object=target, episodes=len(selected),
                                                        successes=int(selected.sum()), success_percent=float(selected.mean()*100)))
            if names is not None:
                for target, axis in zip(objects, object_axes.flat):
                    per_object = [100 * row[labels == target].mean() if np.any(labels == target) else np.nan
                                  for row, labels in zip(outcomes, names)]
                    axis.plot(steps, per_object, "o-", color=color, ms=4, lw=1.8, label=label)
            max_step = max(max_step, int(steps[-1]))

        # Load every scalar event rather than TensorBoard's default subsample.
        events = EventAccumulator(str(run / "PPO_0"), size_guidance={"scalars": 0}).Reload()
        for axis, (tag, title) in zip([axes[0, 1], axes[1, 0], axes[1, 1]], metrics):
            samples = events.Scalars(tag)
            x = np.array([sample.step for sample in samples])
            y = np.array([sample.value for sample in samples])
            if not len(x) or not np.isfinite(y).all():
                raise ValueError(f"Missing or nonfinite {tag} in {run}")
            window = min(args.smooth_window, len(y))
            averages = np.convolve(y, np.ones(window)/window, mode="valid")
            axis.plot(x, y, color=color, alpha=0.13, lw=0.7)
            axis.plot(x[window-1:], averages, color=color, lw=1.7, label=label)
            axis.set(title=title, ylabel="Loss")
            loss_rows.extend(dict(run=str(run), policy=label, step=int(step), metric=tag, value=float(value))
                             for step, value in zip(x, y))
        manifest.append(dict(run=str(run.resolve()), label=label, step_unit=unit,
                             evaluation_points=len(steps), final_validation_success_percent=float(rates[-1]),
                             actor_architecture=arch, critic_architecture=list(cfg.rl.PPO.policy.net_arch.vf)))

    unit_label = "Policy decisions" if units == {"policy_decisions"} else "Controller steps"
    axes[0, 0].set(title="Validation success during training", ylabel="Success (%)", ylim=(0, 100))
    for axis, target in zip(object_axes.flat, objects):
        axis.set(title=target, ylabel="Validation success (%)", ylim=(0, 100))
    for axis in [*axes.flat, *object_axes.flat]:
        axis.set_xlabel(unit_label)
        axis.set_xlim(0, max_step)
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value/1000:g}k"))
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(alpha=0.18)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    for figure, title, stem, note in [
        (fig, "Mixed-object recovery training", "training_progress",
         f"Success: raw validation rates. Loss: trailing {args.smooth_window}-update mean; faint lines are raw values.\n"
         "Losses use recorded logging steps; actor/critic losses are minibatch averages, combined loss is the last minibatch."),
        (object_fig, "Validation success by object", "success_by_object",
         "Raw validation rates; episode counts per object vary at each checkpoint.\n"
         "One training seed per configuration; curves do not measure variability across training seeds."),
    ]:
        figure.suptitle(title, fontsize=17, y=0.995)
        figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=3, frameon=False, fontsize=9)
        figure.text(0.5, 0.01, note, ha="center", fontsize=8, color="#555555")
        figure.tight_layout(rect=(0, 0.07, 1, 0.88))
        for suffix in ("png", "pdf"):
            figure.savefig(args.output_dir / f"{stem}.{suffix}", dpi=200)
        plt.close(figure)
    write_csv(args.output_dir / "validation.csv", validation_rows)
    write_csv(args.output_dir / "losses.csv", loss_rows)
    (args.output_dir / "sources.json").write_text(json.dumps(dict(runs=manifest, loss_smoothing_window=args.smooth_window), indent=2)+"\n")
    print("Plots and raw CSV data saved to", args.output_dir.resolve())
    for item in manifest:
        print(f"{item['label']}: last recorded validation {item['final_validation_success_percent']:.1f}%")


if __name__ == "__main__":
    main()
