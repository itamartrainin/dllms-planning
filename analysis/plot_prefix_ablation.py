"""AR models trained with vs. without loss on the graph prefix (paper Fig. 8).

For every forward full-path AR run under --runs-root, takes the exact match at
its last evaluation and plots the mean over seeds per graph, with 95%
confidence intervals, for `training.grad_on_prefix` true and false.

    python -m analysis.plot_prefix_ablation --runs-root outputs --out prefix_ablation.png
"""

import argparse
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from analysis.common import eval_curve, find_runs, mean_ci, save_or_show


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-root", nargs="+", default=["outputs"], help="one or more output folders")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    final = defaultdict(list)  # (grad_on_prefix, d, l) -> [final exact match]
    for run_dir, cfg in find_runs(args.runs_root):
        g = cfg.graph
        if (cfg.training.model_type != "ar" or cfg.model.arch != "transformer" or g.type != "star_path"
                or g.reverse or g.path_length != g.arm_length):
            continue
        _, values = eval_curve(run_dir)
        if len(values):
            final[(bool(cfg.training.grad_on_prefix), g.num_arms, g.arm_length)].append(values[-1])
    if not final:
        raise SystemExit(f"No AR runs found under {args.runs_root}.")

    graphs = sorted({(d, l) for _, d, l in final}, key=lambda g: g[0] ** g[1])
    x = np.arange(len(graphs))
    width = 0.35
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, (with_prefix, label, color) in enumerate([(False, "W/O Gradient on Prefix", "#C8AAAA"),
                                                     (True, "With Gradient on Prefix", "#FAB95B")]):
        stats = [mean_ci(final[(with_prefix, d, l)]) if final[(with_prefix, d, l)] else (0.0, 0.0)
                 for d, l in graphs]
        bars = ax.bar(x - width / 2 + i * width, [m for m, _ in stats], width,
                      yerr=[c for _, c in stats], capsize=4, label=label, color=color)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)

    ax.set_ylim(0, 1.1)
    ax.set_xlabel("Graph Setting")
    ax.set_ylabel("Exact Match")
    ax.set_xticks(x)
    ax.set_xticklabels([f"G({d}, {l})" for d, l in graphs], rotation=45, ha="right")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save_or_show(fig, args.out)


if __name__ == "__main__":
    main()
