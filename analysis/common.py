"""Shared helpers for the analysis scripts: finding runs, labels, colors, confidence intervals."""

from pathlib import Path

import numpy as np

from starpath.utils import load_run_config, read_metrics

COLORS = {"AR": "#FAB95B", "NAR": "#92487A", "Mamba": "#1BAF7A"}


def find_runs(runs_roots):
    """Yields (run_dir, cfg) for every run (with metrics) under the given folder(s)."""
    for root in [runs_roots] if isinstance(runs_roots, (str, Path)) else runs_roots:
        for cfg_path in sorted(Path(root).rglob("config.yaml")):
            run_dir = cfg_path.parent
            if (run_dir / "metrics.jsonl").exists():
                yield run_dir, load_run_config(run_dir)


def model_label(cfg):
    if cfg.model.arch == "mamba":
        return "Mamba"
    return "AR" if cfg.training.model_type == "ar" else "NAR"


def num_parameters(cfg):
    """Approximate non-embedding parameter count of the transformer: 12 d^2 per block."""
    return 12 * cfg.model.hidden_size ** 2 * cfg.model.n_blocks


def graph_label(cfg, path_length=False):
    g = cfg.graph
    name = f"G({g.num_arms},{g.arm_length}" + (f",{g.path_length})" if path_length else ")")
    return ("Two-sided " if g.type == "two_sided_star" else "") + name


def mean_ci(values):
    """Mean and the half-width of a 95% confidence interval (1.96 standard errors)."""
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return values.mean(), 0.0
    return values.mean(), 1.96 * values.std(ddof=1) / np.sqrt(len(values))


def eval_curve(run_dir, metric="exact_match"):
    """(training samples, metric) at every evaluation of a run."""
    evals = [m for m in read_metrics(run_dir) if metric in m]
    return np.array([m["samples"] for m in evals]), np.array([m[metric] for m in evals])


def save_or_show(fig, out):
    import matplotlib.pyplot as plt

    if out:
        fig.savefig(out, dpi=200, bbox_inches="tight")
        print(f"Saved {out}")
    else:
        plt.show()
    plt.close(fig)
