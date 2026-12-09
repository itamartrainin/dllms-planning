"""Samples to convergence, AR vs. NAR, for the four Star-Path tasks (paper Fig. 2 and Fig. 5).

Reads every run under --runs-root. A run's samples-to-convergence is the first
evaluation at which exact match exceeds --threshold; a run that never gets
there counts at its last evaluation. Per graph and model, runs whose value is
an IQR outlier (groups of 3 or more) are dropped; points show the mean over
seeds and the band a 95% confidence interval. Both axes are log2.

Panels:
  (a) full path      forward path, path_length = arm_length
  (b) 1st-order      reversed path, path_length = arm_length
  (c) l-th order     forward path, path_length = 2 (only the vertex after the center)
  (d) hinted         the (a) runs, scored with the first `eval.hint_tokens` path tokens given

    python -m analysis.plot_convergence --runs-root outputs --out convergence.png
"""

import argparse
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from analysis.common import COLORS, eval_curve, find_runs, mean_ci, model_label, save_or_show

PANELS = [
    ("(a) Full Path Prediction", False, "exact_match", lambda g: g.path_length == g.arm_length),
    (r"(b) $1^{st}$-Order Lookahead", True, "exact_match", lambda g: g.path_length == g.arm_length),
    (r"(c) $\ell^{th}$-Order Lookahead", False, "exact_match", lambda g: g.path_length == 2),
    ("(d) Hinted Path", False, "exact_match_hinted", lambda g: g.path_length == g.arm_length),
]


def samples_to_convergence(run_dir, metric, threshold):
    samples, values = eval_curve(run_dir, metric)
    if len(samples) == 0:
        return None
    above = np.where(values > threshold)[0]
    return samples[above[0]] if len(above) else samples[-1]


def drop_outliers(values):
    if len(values) < 3:
        return values
    q1, q3 = np.quantile(values, [0.25, 0.75])
    lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    return [v for v in values if lo <= v <= hi]


def collect(runs_root, threshold):
    """panel index -> {(label, d, l): [log2 samples]}"""
    data = [defaultdict(list) for _ in PANELS]
    for run_dir, cfg in find_runs(runs_root):
        g = cfg.graph
        if g.type != "star_path" or cfg.model.arch != "transformer" or not cfg.training.grad_on_prefix:
            continue
        for panel, (_, reverse, metric, keep) in zip(data, PANELS):
            if bool(g.reverse) != reverse or not keep(g):
                continue
            samples = samples_to_convergence(run_dir, metric, threshold)
            if samples:
                panel[(model_label(cfg), g.num_arms, g.arm_length)].append(np.log2(samples))
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-root", nargs="+", default=["outputs"], help="one or more output folders")
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument("--table", default=None, help="also write the numbers as a Markdown table")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    data = collect(args.runs_root, args.threshold)
    all_values = [v for panel in data for values in panel.values() for v in drop_outliers(values)]
    if not all_values:
        raise SystemExit(f"No runs found under {args.runs_root}.")
    budget = max(all_values)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey=True)
    table = ["| Panel | Graph | log2(d^l) | Model | mean log2(samples) | 95% CI | runs |", "|---|---|---|---|---|---|---|"]
    for ax, panel, (title, *_rest) in zip(axes.flat, data, PANELS):
        ax.set_title(title, fontsize=12)
        if not panel:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
            continue
        xs = []
        for label in ("AR", "NAR"):
            keys = sorted((k for k in panel if k[0] == label), key=lambda k: k[1] ** k[2])
            if not keys:
                continue
            x = np.array([np.log2(d ** l) for _, d, l in keys])
            stats = [mean_ci(drop_outliers(panel[k])) for k in keys]
            counts = [len(drop_outliers(panel[k])) for k in keys]
            mean = np.array([m for m, _ in stats])
            ci = np.array([c for _, c in stats])
            ax.plot(x, mean, marker="o", markersize=8, linewidth=2, color=COLORS[label], label=label)
            ax.fill_between(x, mean - ci, mean + ci, alpha=0.2, color=COLORS[label])
            for xi, yi, n in zip(x, mean, counts):
                ax.annotate(f"n={n}", (xi, yi), textcoords="offset points", xytext=(0, 10), ha="center",
                            fontsize=7, color=COLORS[label])
            for (_, d, l), xi, (m, c), n in zip(keys, x, stats, counts):
                table.append(f"| {title} | G({d},{l}) | {xi:.1f} | {label} | {m:.2f} | [{m - c:.2f}, {m + c:.2f}] | {n} |")
            xs.extend(x)
        ax.hlines(budget, min(xs), max(xs), colors="red", linestyles="dashed", linewidth=2,
                  label="Max Training Samples")
        ax.set_xlabel(r"# of Associative Connections ($\log_2$)")
        ax.set_ylabel(r"# Training Samples ($\log_2$)")
        ax.grid(True, alpha=0.3)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=12, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    if args.table:
        with open(args.table, "w") as f:
            f.write("\n".join(table) + "\n")
    save_or_show(fig, args.out)


if __name__ == "__main__":
    main()
