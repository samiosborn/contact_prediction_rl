"""Export historical benchmark data and figures, and assemble the simulator montage."""

import argparse
import csv
import json
import re
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from provenance import capture_provenance, sha256

LIFT = "logs_exp/lorenzo/task_lift_cube"
REPORT = f"{LIFT}/franka_hx5d20_report1.md"
ACTION = f"{LIFT}/franka_hx5d20_report3.md"
STEP3 = "logs_exp/lorenzo/tactile_lift/step3_evals_current_task.txt"
REPORT_REV = "84703a3324494aa59056ca03227d900bb3a7565a"
ACTION_REV = "ce7f8346c3c95cf90c4a7319255cceaec22827be"
STEP3_REV = "02d719d00b33196d8819c2191f53fcf938b5b29c"

ACTION_LABELS = {"one": "One control (thumb closed)", "three": "Three synergies"}
AUX_LABELS = {
    "prop": "History-only",
    "tactile": "Tactile input",
    "TR": "Tactile reconstruction",
    "FR": "Full reconstruction",
}


def snapshot(raw, revision, path):
    commit = subprocess.check_output(["git", "rev-parse", revision], text=True).strip()
    content = subprocess.check_output(["git", "show", f"{commit}:{path}"], encoding="utf-8")
    (raw / Path(path).name).write_text(content, encoding="utf-8")
    return {"source_revision": commit, "source_path": path}, content


def historical_rows(raw):
    report, content = snapshot(raw, REPORT_REV, REPORT)
    reach = re.search(r"([\d.]+) % of targets reached", content)[1]
    lift = re.search(r"650 \(best\).*?([\d.]+) %", content)[1]
    rows = [
        dict(report, experiment="reported baseline", condition="reaching", success_percent=reach, task="Isaac-Reach-Franka-HX5D20", metric="Reported pose success within 0.05 m and 0.2 rad"),
        dict(
            report,
            experiment="reported baseline",
            condition="one-control lifting",
            success_percent=lift,
            task="Isaac-Lift-Cube-Franka-HX5D20",
            metric="Held at goal at end",
            episodes=512,
            run="2026-10-06_12-15-08",
            checkpoint="model_650.pt",
            selected=1,
        ),
    ]
    source, content = snapshot(raw, ACTION_REV, ACTION)
    matches = re.findall(r"^\| (\d+) \| .*? / ([\d.]+) \| .*? / ([\d.]+)\*{0,2} \|$", content, re.M)
    if len(matches) != 5:
        raise ValueError("Expected the five action-space training rows from report 3")
    for seed, one, three in matches:
        for condition, held, suffix in (("one", one, ""), ("three", three, "-Synergy")):
            rows.append(
                dict(
                    source,
                    experiment="action space",
                    condition=condition,
                    seed=int(seed),
                    success_percent=round(float(held) * 100, 2),
                    successful=int(float(held) > 0),
                    task=f"ContactPredictionRl-Lift-Block-Franka-HX5-D20{suffix}-Right",
                    metric="Final 20 training iterations: episodes held within 0.05 m of goal",
                )
            )
    source, content = snapshot(raw, STEP3_REV, STEP3)
    matches = re.findall(
        r"^#+ (\w+) (\S+_seed(\d+))\n=== (\S+): (\d+) deterministic episodes, seed (\d+) ==="
        r"\nheld at goal at end +([\d.]+) %",
        content,
        re.M,
    )
    if len(matches) != 12:
        raise ValueError("Expected twelve recorded reconstruction evaluations")
    for condition, run, seed, task, episodes, eval_seed, held in matches:
        successful = int(float(held) > 0)
        rows.append(
            dict(
                source,
                experiment="auxiliary reconstruction",
                condition=condition,
                seed=int(seed),
                run=run,
                task=task,
                episodes=int(episodes),
                eval_seed=int(eval_seed),
                success_percent=held,
                successful=successful,
                selected=successful,
                metric="Held at goal at end: lift > 0.080 m, hand distance < 0.08 m, goal distance < 0.05 m",
            )
        )
    return rows


def seed_matrix(rows, labels, output, subtitle, note, show_selected=False):
    seeds = sorted({row["seed"] for row in rows})
    fig, ax = plt.subplots(figsize=(7 if show_selected else 5.8, 2.8 if show_selected else 2.0))
    fig.subplots_adjust(left=0.37 if show_selected else 0.36, right=0.97, bottom=0.27, top=0.73)
    for y, condition in enumerate(labels):
        group = {row["seed"]: row for row in rows if row["condition"] == condition}
        for x, seed in enumerate(seeds):
            success = group[seed]["successful"]
            ax.scatter(x, y, s=104, marker="s", edgecolor="#2b6d67", facecolor="#2b6d67" if success else "white", linewidth=1.15)
        count = sum(row["successful"] for row in group.values())
        ax.text(len(seeds) + 0.05, y, f"{count}/{len(group)}", va="center", ha="center")
        if show_selected:
            selected = [row for row in group.values() if row["selected"]]
            if selected:
                ax.text(len(seeds) + 1.75, y, f"{selected[0]['success_percent']}%", va="center", ha="center")
    ax.set(xlim=(-0.45, len(seeds) + (2.65 if show_selected else 0.55)), ylim=(len(labels) - 0.5, -0.55))
    ax.set_xticks(range(len(seeds)), labels=[str(seed) for seed in seeds])
    ax.set_yticks(range(len(labels)), labels=list(labels.values()))
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.text(len(seeds) + 0.05, 1.04, "Seeds\nheld", ha="center", va="bottom", transform=ax.get_xaxis_transform())
    if show_selected:
        ax.text(len(seeds) + 1.75, 1.04, "Selected policy\nheld at goal (%)", ha="center", va="bottom", transform=ax.get_xaxis_transform())
    fig.text(0.025, 0.96, subtitle, va="top", weight="bold")
    fig.text(0.025, 0.15, note, va="center", fontsize=9)
    fig.text(0.025, 0.065, "Filled square = held at goal   ·   Open square = did not hold at goal", fontsize=9)
    fig.savefig(output, metadata={"CreationDate": None})
    plt.close(fig)


def task_montage(output, hand_summary=None):
    names = ["reaching", "lifting", "reorientation"]
    labels = ["Reach · task reset", "Block lift · task reset", "Palm-up reorientation · validated grasp reset"]
    imgs = [Image.open(output / f"contact_{name}_task.png") for name in names]
    fig = plt.figure(figsize=(10.8, 3.14 if hand_summary else 2.97))
    axes = fig.subplots(1, 3, gridspec_kw={"wspace": 0.025})
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.15 if hand_summary else 0.08)
    for ax, label, img in zip(axes, labels, imgs, strict=True):
        ax.imshow(img)
        ax.axis("off")
        ax.text(0.5, -0.015, label, transform=ax.transAxes, ha="center", va="top", weight="medium")
        img.close()
    if hand_summary:
        fig.text(0.5, 0.027, hand_summary, ha="center", color="#264e49")
        fig.savefig(output / "contact_benchmarks.pdf", dpi=450, metadata={"CreationDate": None})
    else:
        fig.savefig(output / "contact_task_montage.png", dpi=400)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figures", choices=["quantitative", "montage", "all"])
    parser.add_argument("--output", type=Path, default=Path("outputs/contact_benchmarks"))
    args = parser.parse_args()
    matplotlib.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    provenance = capture_provenance(Path(__file__), ("matplotlib", "Pillow", "numpy"))
    raw = args.output / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    rows = historical_rows(raw)
    hand_rows = [row for row in rows if row["experiment"] == "action space"]
    inputs = [raw / Path(path).name for path in (REPORT, ACTION, STEP3)]
    if args.figures in {"quantitative", "all"}:
        columns = ["experiment", "condition", "task", "seed", "run", "checkpoint", "episodes", "eval_seed", "metric", "success_percent", "successful", "selected", "source_revision", "source_path"]
        with (args.output / "contact_benchmark_results.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        seed_matrix(
            hand_rows,
            ACTION_LABELS,
            args.output / "action_space_seed_comparison.pdf",
            "Hand control · training seed",
            "End of training (300 iterations). Held within 5 cm of goal in final 20 iterations.",
        )
        seed_matrix(
            [r for r in rows if r["experiment"] == "auxiliary reconstruction"],
            AUX_LABELS,
            args.output / "auxiliary_reconstruction_comparison.pdf",
            "Shared encoder · training seed",
            "256 deterministic episodes per run. Held-at-goal status measured at episode end.\nThe matched PPO versus PPO-plus-contact-BCE experiment remains unresolved.",
            True,
        )
    if args.figures in {"montage", "all"}:
        counts = []
        for condition in ACTION_LABELS:
            outcomes = [row["successful"] for row in hand_rows if row["condition"] == condition]
            counts.append(f"{sum(outcomes)}/{len(outcomes)}")
        task_montage(args.output)
        task_montage(args.output, f"Historical block lifting · successful seeds: one control {counts[0]}, three synergies {counts[1]}")
        inputs.extend(sorted(args.output.glob("contact_*_task.png")))
    provenance["inputs"] = {str(path): sha256(path) for path in inputs}
    (raw / f"plot_{args.figures}.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
