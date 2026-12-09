"""Latent space of vertex representations (paper Fig. 7, 17, 20, 21).

Feeds the prefix of each test problem (edge list, source, target) to trained
models at t = 0 and represents each vertex, at every layer, by the mean hidden
state over the positions where it appears in the edge list. Then:

  vmeasure.png               V-measure of k-means clusters (k = number of classes,
                             full-dimensional vectors) against each vertex's
                             distance from the center, per layer (Fig. 7b, 17).
                             --labels can add `arm` (which arm the vertex is on)
                             and `target_arm` (whether it is on the target's arm).
  pca_last_layer.png         2-D PCA of the last layer, colored by distance from center.
  pca_layer0_vertex_id.png   2-D PCA of the first layer, colored by vertex id,
  pca_layer0_zoom.png        and zoomed onto six vertex ids (Fig. 7a).
  pca_all_layers_*.png       with --all-layers: every layer, by distance and by vertex id (Fig. 20, 21).

Works for transformer (AR / NAR) and Mamba runs on the star graph.

    python -m analysis.plot_latent_space --run-dirs <ar_run> <nar_run> [<mamba_run>] --out-dir latent_figs
"""

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import v_measure_score

from analysis.common import COLORS, model_label
from starpath.graph import get_edges, load_test_set
from starpath.utils import get_device, load_model, load_run_config

LABEL_TITLES = {"dist": "distance from center", "arm": "arm", "target_arm": "target arm"}


def vertex_labels(sample, num_edges):
    """For every vertex: (positions in the edge list, distance from center, arm, on the target's arm).

    An arm is identified by its leaf; the center has arm -1.
    """
    graph_tokens = sample[:2 * num_edges]
    center, target = sample[2 * num_edges], sample[2 * num_edges + 1]

    graph = nx.Graph()
    graph.add_edges_from(get_edges(graph_tokens, num_edges))
    dist = nx.single_source_shortest_path_length(graph, center)
    arm = {v: -1 for v in dist}
    for leaf in (v for v, degree in graph.degree() if degree == 1):
        for v in nx.shortest_path(graph, center, leaf):
            if v != center:
                arm[v] = leaf
    positions = defaultdict(list)
    for pos, v in enumerate(graph_tokens):
        positions[v].append(pos)

    return {v: (positions[v], dist[v], arm[v], int(arm[v] == target)) for v in dist}


@torch.no_grad()
def extract(run_dir, num_samples, batch_size):
    device = get_device()
    cfg = load_run_config(run_dir)
    assert cfg.graph.type == "star_path", "The latent-space analysis is defined for the star graph."
    model = load_model(run_dir, cfg, device)
    num_edges = cfg.graph.num_edges
    test_set = load_test_set(cfg.data.test_dir)[:num_samples]

    rows = defaultdict(list)
    for sample_ix, x_1 in enumerate(torch.split(test_set, batch_size)):
        prefix = x_1[:, :2 * num_edges + 2].to(device)
        _, hidden = model(x_t=prefix, time=torch.zeros(len(x_1), device=device), return_hidden=True)
        hidden = torch.stack(hidden, dim=1)  # [B, layers, L, hidden]
        for i, sample in enumerate(x_1.tolist()):
            for v, (positions, dist, arm, target_arm) in vertex_labels(sample, num_edges).items():
                rows["embeds"].append(hidden[i, :, positions].mean(dim=1).float())  # [layers, hidden]
                rows["node"].append(v)
                rows["dist"].append(dist)
                rows["arm"].append(arm)
                rows["target_arm"].append(target_arm)
                rows["sample"].append(sample_ix * batch_size + i)

    data = {k: np.array(v) for k, v in rows.items() if k != "embeds"}
    data["embeds"] = torch.stack(rows["embeds"], dim=1).numpy()  # [layers, vertices, hidden]
    return cfg, data


def vmeasure_per_layer(data, label):
    keep = data[label] != -1 if label == "arm" else np.ones(len(data[label]), dtype=bool)
    true = data[label][keep]
    k = len(np.unique(true))
    if k < 2:
        return [0.0] * data["embeds"].shape[0]
    return [v_measure_score(true, KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(layer[keep]))
            for layer in data["embeds"]]


def pca_2d(x):
    return PCA(n_components=2, random_state=0).fit_transform(x)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.grid(color="#e6e6e6", lw=0.6, zorder=0)


def save(fig, out_dir, name):
    path = Path(out_dir) / name
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dirs", nargs="+", required=True)
    parser.add_argument("--names", nargs="*", default=None, help="legend names (default: AR / NAR / Mamba)")
    parser.add_argument("--labels", nargs="+", default=["dist"], choices=list(LABEL_TITLES))
    parser.add_argument("--num-samples", type=int, default=512, help="test problems to use")
    parser.add_argument("--plot-samples", type=int, default=128, help="test problems shown in the scatter plots")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--all-layers", action="store_true")
    parser.add_argument("--out-dir", default="latent_figs")
    args = parser.parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    models = {}
    for i, run_dir in enumerate(args.run_dirs):
        cfg, data = extract(run_dir, args.num_samples, args.batch_size)
        name = args.names[i] if args.names else model_label(cfg)
        models[name] = data

    # V-measure per layer; the x-axis is relative depth since models can differ in depth
    fig, axes = plt.subplots(1, len(args.labels), figsize=(6.4 * len(args.labels), 4), squeeze=False)
    for ax, label in zip(axes[0], args.labels):
        for name, data in models.items():
            scores = vmeasure_per_layer(data, label)
            depth = np.arange(len(scores)) / max(len(scores) - 1, 1)
            ax.plot(depth, scores, marker="o", ms=4, lw=2, label=name, color=COLORS.get(name.split()[0]))
            print(f"V-measure ({LABEL_TITLES[label]}), {name}: " + " ".join(f"{s:.3f}" for s in scores))
        ax.set_xlabel("Relative layer depth")
        ax.set_ylabel(f"V-measure ({LABEL_TITLES[label]})")
        ax.set_ylim(-0.03, 1.03)
        style(ax)
        ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    save(fig, args.out_dir, "vmeasure.png")

    shown = {name: data["sample"] < args.plot_samples for name, data in models.items()}

    # last layer, colored by distance from the center
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.8), squeeze=False)
    for ax, (name, data) in zip(axes[0], models.items()):
        last = data["embeds"].shape[0] - 1
        reduced = pca_2d(data["embeds"][last][shown[name]])
        sc = ax.scatter(reduced[:, 0], reduced[:, 1], c=data["dist"][shown[name]], cmap="viridis", s=4,
                        rasterized=True, zorder=3)
        ax.set_title(f"{name} (layer {last})", fontsize=11)
        style(ax)
    fig.colorbar(sc, ax=axes[0].tolist(), fraction=0.025, pad=0.02, label="Distance from center")
    save(fig, args.out_dir, "pca_last_layer.png")

    # first layer, colored by vertex id, plus a zoom onto six vertex ids
    reduced = {name: pca_2d(data["embeds"][0][shown[name]]) for name, data in models.items()}
    nodes = {name: data["node"][shown[name]] for name, data in models.items()}
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.8), squeeze=False)
    for ax, name in zip(axes[0], models):
        ax.scatter(reduced[name][:, 0], reduced[name][:, 1], c=nodes[name], cmap="tab20", s=3, rasterized=True)
        ax.set_title(f"{name} (layer 0, colored by vertex id)", fontsize=11)
        style(ax)
    fig.tight_layout()
    save(fig, args.out_dir, "pca_layer0_vertex_id.png")

    common = sorted(set.intersection(*[set(n.tolist()) for n in nodes.values()]))
    picked = np.random.RandomState(0).choice(common, size=min(6, len(common)), replace=False)
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.8), squeeze=False)
    for ax, name in zip(axes[0], models):
        r, n = reduced[name], nodes[name]
        on = np.isin(n, picked)
        ax.scatter(r[~on, 0], r[~on, 1], color="#cccccc", s=2, rasterized=True)
        for j, node in enumerate(picked):
            ax.scatter(r[n == node, 0], r[n == node, 1], color=plt.cm.tab10(j), s=8, label=f"vertex {node}")
        pad_x, pad_y = 0.15 * (np.ptp(r[on, 0]) + 1e-6), 0.15 * (np.ptp(r[on, 1]) + 1e-6)
        ax.set_xlim(r[on, 0].min() - pad_x, r[on, 0].max() + pad_x)
        ax.set_ylim(r[on, 1].min() - pad_y, r[on, 1].max() + pad_y)
        ax.set_title(f"{name} (layer 0, zoom-in)", fontsize=11)
        style(ax)
    axes[0, -1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, args.out_dir, "pca_layer0_zoom.png")

    if args.all_layers:
        for color_by in ("dist", "node"):
            for name, data in models.items():
                n_layers = data["embeds"].shape[0]
                cols = 6
                fig, axes = plt.subplots((n_layers + cols - 1) // cols, cols, figsize=(3 * cols, 2.6 * ((n_layers + cols - 1) // cols)),
                                         squeeze=False)
                for layer, ax in enumerate(axes.flat):
                    if layer >= n_layers:
                        ax.axis("off")
                        continue
                    reduced = pca_2d(data["embeds"][layer])
                    sc = ax.scatter(reduced[:, 0], reduced[:, 1], c=data[color_by], cmap="viridis", s=1, rasterized=True)
                    ax.set_title(f"Layer: {layer}", fontsize=11)
                    ax.tick_params(labelsize=6)
                    fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
                fig.suptitle(f"{name}, colored by {'distance from center' if color_by == 'dist' else 'vertex id'}")
                fig.tight_layout()
                save(fig, args.out_dir, f"pca_all_layers_{color_by}_{name.replace(' ', '_')}.png")


if __name__ == "__main__":
    main()
