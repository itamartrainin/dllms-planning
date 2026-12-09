"""Per-position training dynamics (paper Fig. 15).

For each graph (rows) and model (AR, NAR; columns), the test accuracy of every
path position over training, averaged over seeds with a 95% confidence band.
Reads `training_dynamics.json` of each forward full-path run. With --table, also
prints a LaTeX table of the optimizer step at which each position first reaches
--threshold accuracy (mean +- std over seeds).

    python -m analysis.plot_training_dynamics --runs-root outputs --graphs 2,4 2,5 5,5 10,5 2,10 --table
"""

import argparse
import json
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from analysis.common import find_runs, model_label, save_or_show


def collect(runs_root, graphs, hinted):
    runs = defaultdict(list)  # (d, l, label) -> [(steps, accuracy [evals, positions])]
    for run_dir, cfg in find_runs(runs_root):
        g = cfg.graph
        key = (g.num_arms, g.arm_length)
        path = run_dir / "training_dynamics.json"
        if (g.type != "star_path" or g.reverse or g.path_length != g.arm_length or cfg.model.arch != "transformer"
                or not cfg.training.grad_on_prefix or (graphs and key not in graphs) or not path.exists()):
            continue
        dynamics = json.loads(path.read_text())
        acc = np.array(dynamics["hinted" if hinted else "full"])
        if len(acc):
            steps = np.array(dynamics["samples"][:len(acc)]) / cfg.training.batch_size
            runs[(*key, model_label(cfg))].append((steps, acc))
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-root", nargs="+", default=["outputs"], help="one or more output folders")
    parser.add_argument("--graphs", nargs="*", default=None, help="num_arms,arm_length pairs, e.g. 2,5 5,5")
    parser.add_argument("--hinted", action="store_true")
    parser.add_argument("--table", action="store_true")
    parser.add_argument("--threshold", type=float, default=0.85)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    graphs = [tuple(int(v) for v in g.split(",")) for g in args.graphs] if args.graphs else None
    runs = collect(args.runs_root, graphs, args.hinted)
    keys = graphs or sorted({(d, l) for d, l, _ in runs}, key=lambda k: k[0] ** k[1])
    keys = [k for k in keys if any((*k, m) in runs for m in ("AR", "NAR"))]
    if not keys:
        raise SystemExit(f"No matching runs under {args.runs_root}.")

    fig, axes = plt.subplots(len(keys), 2, figsize=(8, 2.5 * len(keys)), squeeze=False)
    table = []
    for row, (d, l) in enumerate(keys):
        for col, label in enumerate(("AR", "NAR")):
            ax = axes[row, col]
            ax.set_title(f"G({d}, {l}) - {label}", fontsize=10)
            seeds = runs.get((d, l, label), [])
            if not seeds:
                ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
                continue
            n = min(len(s) for s, _ in seeds)  # runs stop at different times
            steps = seeds[0][0][:n] / 1000
            stacked = np.stack([acc[:n] for _, acc in seeds])  # [seeds, evals, positions]
            mean = stacked.mean(axis=0)
            sem = stacked.std(axis=0) / np.sqrt(len(seeds))
            positions = stacked.shape[2]
            for pos in range(positions):
                color = plt.cm.tab10(pos / max(positions - 1, 1))
                ax.plot(steps, mean[:, pos], color=color, linewidth=1, label=f"{pos}")
                ax.fill_between(steps, mean[:, pos] - 1.96 * sem[:, pos], mean[:, pos] + 1.96 * sem[:, pos],
                                color=color, alpha=0.15)
            ax.set_ylim(-0.05, 1.05)
            ax.set_xlabel("Training Step (x$10^3$)", fontsize=9)
            ax.set_ylabel("Accuracy", fontsize=9)
            ax.legend(title="Pos", fontsize=6, title_fontsize=7, loc="lower right", ncol=2)

            # first step at which each position reaches the threshold, per seed
            reached = [[s[np.argmax(a[:, p] >= args.threshold)] if (a[:, p] >= args.threshold).any() else None
                        for p in range(a.shape[1])] for s, a in seeds]
            cells = []
            for p in range(positions):
                valid = [r[p] for r in reached if r[p] is not None]
                cells.append(f"{np.mean(valid):.0f} $\\pm$ {np.std(valid):.0f}" if valid else "-")
            table.append(f"$G({d}, {l})$ & {label} & " + " & ".join(cells) + r" \\")
    fig.tight_layout()

    if args.table:
        print(f"% Training step at which each position first reaches {args.threshold} accuracy (mean +- std over seeds)")
        print("Graph & Model & Positions... \\\\")
        print("\n".join(table))
    save_or_show(fig, args.out)


if __name__ == "__main__":
    main()
