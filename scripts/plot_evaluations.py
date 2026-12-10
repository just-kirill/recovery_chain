"""Plot the saved, paired mixed-object evaluations with retries off and on."""

import argparse
import csv
import hashlib
import json
import os
import pickle
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter
from omegaconf import OmegaConf


POLICIES = [
    ("mixed_proprio_no_labels_h20_30k", "Proprio\nNo labels"),
    ("mixed_proprio_labels_h20_30k", "Proprio\nWith labels"),
    ("mixed_privileged_labels_h20_30k", "Privileged\nWith labels"),
    ("mixed_privileged_no_labels_h20_30k", "Privileged\nNo labels"),
    ("mixed_privileged_labels_big_h20_30k", "Privileged + labels\n256–512–256 network"),
]
OBJECTS = ["Bread", "Cereal", "Can", "Sphere"]
OFF_COLOR, ON_COLOR = "#8493A5", "#0072B2"
SUCCESS_COLOR, FAILURE_COLOR = "#009E73", "#D55E00"
LABELS = [label for _, label in POLICIES]


def snapshot_key(state):
    task = state["recovery_task"]
    # Saved XML text can differ in serialization after simulator restoration.
    return (task["dataset"], task["object"], task["index"],
            hashlib.sha256(np.asarray(state["mj_state"]).tobytes()).hexdigest())


def load_results(root):
    results, sources, reference = [], [], None
    for policy, _ in POLICIES:
        candidates = sorted(root.glob(f"*mixed_retry_comparison/{policy}"))
        completed = [folder for folder in candidates
                     if all((folder / mode / "eval_info.pkl").is_file()
                            for mode in ("False", "True"))]
        if not completed:
            raise ValueError(f"No completed retry pair found for {policy}")
        folder = completed[-1]
        pair, settings = {}, []
        for mode in ("False", "True"):
            path = folder / mode / "eval_info.pkl"
            data = pickle.loads(path.read_bytes())
            cfg = OmegaConf.load(path.parent / ".hydra/config.yaml")
            keys = [snapshot_key(state) for state in data["starts"]]
            if reference is None:
                reference = keys
            if keys != reference or len(keys) != 315:
                raise ValueError(f"Evaluation starts differ in {path}")
            objects = np.asarray(data["objects"])
            if objects.tolist() != [state["recovery_task"]["object"] for state in data["starts"]]:
                raise ValueError(f"Object labels differ from saved tasks in {path}")
            successes = np.asarray(data["succs"], dtype=bool)
            if successes.shape != objects.shape or successes.shape != (315,):
                raise ValueError(f"Unexpected outcome shape in {path}")
            if cfg.rl.get("retry_recovery", False) != (mode == "True"):
                raise ValueError(f"Retry setting differs from folder name in {path}")
            settings.append((cfg.rl.horizon_unit, cfg.rl.hl_horizon,
                             cfg.rl.cereal_grasp.lift_height, cfg.evaluate.path_to_policy,
                             cfg.evaluate.path_to_vnorm, cfg.seed))
            pair[mode] = dict(successes=successes, objects=objects, starts=data["starts"])
            if mode == "True":
                interruptions = np.asarray(data["detector_interruptions"])
                if (interruptions.shape != successes.shape or np.any(interruptions < 0)
                        or np.any(interruptions > 20) or np.any(interruptions != interruptions.astype(int))):
                    raise ValueError(f"Unexpected detector interruption counts in {path}")
                pair[mode]["interruptions"] = interruptions
            sources.append(dict(policy=policy, retries=(mode == "True"),
                                path=str(path.resolve())))
        if settings[0] != settings[1] or settings[0][:3] != ("policy_decisions", 20, 0.3):
            raise ValueError(f"The paired evaluation settings differ for {policy}")
        results.append(pair)
    return results, sources


def success_rates(results, group):
    rates, counts = [], []
    for pair in results:
        policy_rates, policy_counts = [], []
        for mode in ("False", "True"):
            data = pair[mode]
            selected = np.ones(315, dtype=bool) if group == "All" else data["objects"] == group
            outcomes = data["successes"][selected]
            policy_rates.append(100 * outcomes.mean())
            policy_counts.append((int(outcomes.sum()), len(outcomes)))
        rates.append(policy_rates)
        counts.append(policy_counts)
    return np.asarray(rates), counts


def plot_bars(axis, rates, counts, show_counts=False):
    positions = np.arange(len(POLICIES))
    for column, (offset, color) in enumerate(((-0.18, OFF_COLOR), (0.18, ON_COLOR))):
        axis.barh(positions + offset, rates[:, column], height=0.31, color=color)
        for index, rate in enumerate(rates[:, column]):
            successes, episodes = counts[index][column]
            text = f"{rate:.1f}%"
            if show_counts:
                text += f"  ({successes}/{episodes})"
            axis.text(rate + 1, index + offset, text, va="center", fontsize=9)
    axis.set_yticks(positions, LABELS)
    axis.invert_yaxis()
    axis.set_xlim(0, 110 if show_counts else 102)
    axis.set_xticks(np.arange(0, 101, 20))
    axis.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    axis.set_xlabel("Recovery success")
    axis.grid(axis="x", alpha=0.18)
    axis.set_axisbelow(True)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(axis="y", length=0, pad=9)


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluations-dir", type=Path, default=Path("outputs/evaluations"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    results, sources = load_results(args.evaluations_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.titlesize": 13, "figure.facecolor": "white", "pdf.fonttype": 42})
    legend = [Patch(color=OFF_COLOR, label="Retries off"), Patch(color=ON_COLOR, label="Retries on")]
    note = "Same 315 saved starts · 20-decision recovery limit · 30 cm transfer setting · One training seed per policy"
    rows, paired_rows = [], []
    for group in ["All", *OBJECTS]:
        rates, counts = success_rates(results, group)
        for index, (policy, _) in enumerate(POLICIES):
            for column, mode in enumerate(("False", "True")):
                rows.append(dict(policy=policy, object=group, retries=(mode == "True"),
                                 successes=counts[index][column][0], episodes=counts[index][column][1],
                                 success_percent=rates[index, column],
                                 retry_gain_percentage_points=rates[index, 1] - rates[index, 0]))
    for (policy, _), pair in zip(POLICIES, results):
        off, on = pair["False"], pair["True"]
        for index, state in enumerate(on["starts"]):
            task = state["recovery_task"]
            paired_rows.append(dict(policy=policy, evaluation_index=index, object=task["object"],
                                    dataset=task["dataset"], source_failure_index=task["index"],
                                    success_retries_off=bool(off["successes"][index]),
                                    success_retries_on=bool(on["successes"][index]),
                                    detector_interruptions=int(on["interruptions"][index])))

    with PdfPages(args.output_dir / "comparison_report.pdf") as report:
        def save(figure, stem):
            figure.savefig(args.output_dir / f"{stem}.png", dpi=200, facecolor="white")
            figure.savefig(args.output_dir / f"{stem}.pdf", facecolor="white")
            report.savefig(figure, facecolor="white")
            plt.close(figure)

        rates, counts = success_rates(results, "All")
        figure, axis = plt.subplots(figsize=(11, 6.6))
        plot_bars(axis, rates, counts, show_counts=True)
        axis.set_title("Overall success across objects", loc="left", fontsize=18, pad=36)
        axis.legend(handles=legend, loc="lower left", bbox_to_anchor=(0, 1.005),
                    ncol=2, frameon=False)
        figure.text(0.5, 0.025, note, ha="center", fontsize=8, color="#555555")
        figure.subplots_adjust(left=0.25, right=0.96, top=0.83, bottom=0.14)
        save(figure, "overall_success")

        figure, axes = plt.subplots(2, 2, figsize=(15, 11))
        for target, axis in zip(OBJECTS, axes.flat):
            rates, counts = success_rates(results, target)
            plot_bars(axis, rates, counts)
            episodes = counts[0][0][1]
            pose = "45 upright + 45 side starts" if target in ("Bread", "Cereal") else (
                "45 side starts" if target == "Can" else "90 starts")
            axis.set_title(f"{target} · {episodes} cases\n{pose}", loc="left", pad=14)
        figure.suptitle("Policy comparison for each object", fontsize=20, y=0.98)
        figure.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, 0.95),
                      ncol=2, frameon=False)
        figure.text(0.5, 0.018, note, ha="center", fontsize=8, color="#555555")
        figure.tight_layout(rect=(0.01, 0.05, 1, 0.9), h_pad=2.5, w_pad=3)
        save(figure, "success_by_object")

        groups = ["All", *OBJECTS]
        gains = np.column_stack([np.diff(success_rates(results, group)[0], axis=1).ravel()
                                 for group in groups])
        figure, axis = plt.subplots(figsize=(10.5, 6.7))
        image = axis.imshow(gains, cmap="BrBG", vmin=-45, vmax=45, aspect="auto")
        axis.set_xticks(np.arange(5), ["Overall", *OBJECTS])
        axis.set_yticks(np.arange(5), LABELS)
        axis.tick_params(length=0, pad=10)
        for row, column in np.ndindex(gains.shape):
            gain = gains[row, column]
            axis.text(column, row, f"{gain:+.1f} pp", ha="center", va="center",
                      fontsize=12, color="white" if abs(gain) >= 30 else "#17212B")
        axis.set_title("Change in success when retries are enabled", fontsize=17, pad=22)
        figure.colorbar(image, ax=axis, shrink=0.8, label="Percentage points")
        figure.text(0.5, 0.025, "Gain = success with retries on − success with retries off.\n" + note,
                    ha="center", fontsize=8, color="#555555")
        figure.subplots_adjust(left=0.27, right=0.94, top=0.86, bottom=0.17)
        save(figure, "retry_gains")

        figure, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True)
        bins = np.arange(-0.5, 21.5, 1)
        for (_, label), pair, axis in zip(POLICIES, results, axes.flat):
            data = pair["True"]
            success, interruptions = data["successes"], data["interruptions"]
            axis.hist([interruptions[success], interruptions[~success]], bins=bins, stacked=True,
                      color=[SUCCESS_COLOR, FAILURE_COLOR], rwidth=0.88)
            axis.set_title(label.replace("\n", " · "), fontsize=11, pad=10)
            axis.set_xlim(-0.8, 20.8)
            axis.set_xticks([0, 5, 10, 15, 20])
            axis.tick_params(axis="x", labelbottom=True)
            axis.yaxis.set_major_locator(MaxNLocator(integer=True))
            axis.set_xlabel("Detector interruptions in one recovery")
            axis.set_ylabel("Number of episodes")
            axis.spines[["top", "right"]].set_visible(False)
            axis.grid(axis="y", alpha=0.18)
            axis.set_axisbelow(True)
        axes.flat[-1].axis("off")
        figure.suptitle("Detector interruptions during retry-enabled evaluation", fontsize=19, y=0.98)
        figure.legend(handles=[Patch(color=SUCCESS_COLOR, label="Successful recovery"),
                               Patch(color=FAILURE_COLOR, label="Unsuccessful recovery")],
                      loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=2, frameon=False)
        figure.text(0.5, 0.018, "Each histogram contains 315 episodes. Repeated threshold detections count as separate interruptions.\n"
                    "The interruption count does not count unsuccessful nominal actions that finished without a detector event.",
                    ha="center", fontsize=8, color="#555555")
        figure.tight_layout(rect=(0, 0.07, 1, 0.88), h_pad=2)
        save(figure, "interruption_histograms")

    write_csv(args.output_dir / "success_rates.csv", rows)
    write_csv(args.output_dir / "paired_outcomes.csv", paired_rows)
    (args.output_dir / "sources.json").write_text(json.dumps(dict(sources=sources,
        horizon_policy_decisions=20, transfer_setting_meters=0.3,
        note="Descriptive results from one trained seed per configuration."), indent=2) + "\n")
    print("Saved figures, report and CSV data to", args.output_dir.resolve())
    for policy, pair in zip(LABELS, results):
        off, on = (100 * pair[mode]["successes"].mean() for mode in ("False", "True"))
        print(f"{policy.replace(chr(10), ' / ')}: {off:.1f}% → {on:.1f}% ({on-off:+.1f} pp)")


if __name__ == "__main__":
    main()
