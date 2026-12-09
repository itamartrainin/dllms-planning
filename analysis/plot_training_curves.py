"""Test exact match over training (paper Fig. 6, Fig. 16 and Fig. 18).

One panel per graph; one curve per model (AR, NAR, Mamba), averaged over seeds
with a 95% confidence band. Runs are forward full-path Star-Path runs with
loss on the whole sequence.

    python -m analysis.plot_training_curves --runs-root outputs --graphs 2,5 5,5 10,5 2,20
    python -m analysis.plot_training_curves --graphs 2,5 5,5 10,5 --by-size --smooth 5 --flops   # model sizes
    python -m analysis.plot_training_curves --graphs 2,5 5,5 10,5 --flops                        # with Mamba runs

--by-size splits each model into one curve per (hidden size x blocks);
--flops adds a top axis with training FLOPs, 6 * N * seq_length per example,
where N = 12 * hidden^2 * blocks for the smallest transformer in the panel.
"""

import argparse
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from analysis.common import COLORS, eval_curve, find_runs, mean_ci, model_label, num_parameters, save_or_show


def collect(runs_root, graphs, by_size, metric):
    curves = defaultdict(lambda: defaultdict(list))  # (d, l) -> label -> [(samples, values)]
    reference = {}  # (d, l) -> (non-embedding params, seq_length) of the smallest transformer
    for run_dir, cfg in find_runs(runs_root):
        g = cfg.graph
        key = (g.num_arms, g.arm_length)
        if (g.type != "star_path" or g.reverse or g.path_length != g.arm_length
                or not cfg.training.grad_on_prefix or (graphs and key not in graphs)):
            continue
        label = model_label(cfg)
        if by_size and cfg.model.arch == "transformer":
            label += f" ({cfg.model.hidden_size}x{cfg.model.n_blocks})"
        samples, values = eval_curve(run_dir, metric)
        if len(samples):
            curves[key][label].append((samples, values))
        if cfg.model.arch == "transformer":
            n = num_parameters(cfg)
            if key not in reference or n < reference[key][0]:
                reference[key] = (n, cfg.data.seq_length)
    return curves, reference


def aggregate(runs):
    """Mean and 95% CI over seeds at every evaluation point."""
    by_samples = defaultdict(list)
    for samples, values in runs:
        for s, v in zip(samples, values):
            by_samples[s].append(v)
    xs = np.array(sorted(by_samples))
    stats = [mean_ci(by_samples[s]) for s in xs]
    return xs, np.array([m for m, _ in stats]), np.array([c for _, c in stats])


def smooth(y, window):
    if window <= 1:
        return y
    half = window // 2
    return np.array([y[max(0, i - half):i + half + 1].mean() for i in range(len(y))])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-root", nargs="+", default=["outputs"], help="one or more output folders")
    parser.add_argument("--graphs", nargs="*", default=None, help="num_arms,arm_length pairs, e.g. 2,5 5,5")
    parser.add_argument("--hinted", action="store_true", help="plot the hinted exact match")
    parser.add_argument("--by-size", action="store_true", help="one curve per model size")
    parser.add_argument("--smooth", type=int, default=1, help="centered moving-average window (in evaluations)")
    parser.add_argument("--flops", action="store_true", help="add a training-FLOPs axis on top")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    graphs = [tuple(int(v) for v in g.split(",")) for g in args.graphs] if args.graphs else None
    metric = "exact_match_hinted" if args.hinted else "exact_match"
    curves, reference = collect(args.runs_root, graphs, args.by_size, metric)
    keys = graphs or sorted(curves, key=lambda k: k[0] ** k[1])
    keys = [k for k in keys if k in curves]
    if not keys:
        raise SystemExit(f"No matching runs under {args.runs_root}.")

    cols = min(len(keys), 3)
    rows = (len(keys) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 3.8 * rows), squeeze=False)
    for ax, key in zip(axes.flat, keys):
        labels = sorted(curves[key], key=lambda s: (["AR", "NAR", "Mamba"].index(s.split()[0]), s))
        shades = defaultdict(int)
        for label in labels:
            base = label.split()[0]
            x, mean, ci = aggregate(curves[key][label])
            mean, ci = smooth(mean, args.smooth), smooth(ci, args.smooth)
            alpha = 1.0 - 0.3 * shades[base]
            shades[base] += 1
            ax.plot(x, mean, color=COLORS[base], alpha=alpha, linewidth=1.5,
                    label=f"{label} (n={len(curves[key][label])})")
            ax.fill_between(x, mean - ci, mean + ci, color=COLORS[base], alpha=0.2 * alpha)
        ax.set_title(f"G({key[0]}, {key[1]})")
        ax.set_xlabel("Training Examples")
        ax.set_ylabel("Exact Match" + (" (hinted)" if args.hinted else ""))
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
        if args.flops and key in reference:
            per_example = 6.0 * reference[key][0] * reference[key][1]
            top = ax.secondary_xaxis("top", functions=(lambda e, k=per_example: e * k,
                                                       lambda f, k=per_example: f / k))
            top.set_xlabel("Training FLOPs", fontsize=8)
            top.tick_params(labelsize=7)
    for ax in list(axes.flat)[len(keys):]:
        ax.axis("off")
    fig.tight_layout()
    save_or_show(fig, args.out)


if __name__ == "__main__":
    main()
