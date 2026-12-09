"""NAR decoding order: which path position is filled at each decoding step.

Decodes the test set with trained NAR runs and plots, for each decoding step,
the fraction of test problems in which each path position was unmasked.

    # default decoding, one token per step (paper Fig. 3; two-sided star: Fig. 4b, Fig. 10)
    python -m analysis.plot_decoding_order --run-dirs <nar_run> [<nar_run> ...]
    # top-k parallel unmasking (Fig. 4a, 11, 12) and per-position accuracy per k (Fig. 13)
    python -m analysis.plot_decoding_order --run-dirs <G(2,20) nar_run> --tokens-per-step 1 2 4 8 --accuracy
    # block-wise decoding with 2 blocks (Fig. 14)
    python -m analysis.plot_decoding_order --run-dirs <G(2,10) nar_run> --blocks 2
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from analysis.common import graph_label, save_or_show
from evaluate import evaluate_run


def to_markdown(order, title):
    header = "| Step | " + " | ".join(str(p) for p in range(order.shape[1])) + " |"
    lines = [f"### {title}", "", header, "|" + "---|" * (order.shape[1] + 1)]
    lines += [f"| {i} | " + " | ".join(f"{v:.2f}" for v in row) + " |" for i, row in enumerate(order)]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dirs", nargs="+", required=True)
    parser.add_argument("--tokens-per-step", type=int, nargs="*", default=None, help="top-k decoding, one panel per k")
    parser.add_argument("--blocks", type=int, default=None, help="block-wise decoding with this many blocks")
    parser.add_argument("--accuracy", action="store_true", help="also plot per-position accuracy for each setting")
    parser.add_argument("--num-samples", type=int, default=None, help="test problems to use (default: all)")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--table", default=None, help="also write the matrices to this Markdown file")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    settings = [(k, None) for k in args.tokens_per_step] if args.tokens_per_step else [(None, args.blocks)]
    panels = []
    for run_dir in args.run_dirs:
        for k, blocks in settings:
            cfg, results = evaluate_run(run_dir, tokens_per_step=k, num_blocks=blocks, batch_size=args.batch_size,
                                        num_samples=args.num_samples, return_order=True)
            if "unmasking_order" not in results:
                raise SystemExit(f"{run_dir} is not a NAR run.")
            order = np.array(results["unmasking_order"])
            order = order[:np.flatnonzero(order.any(axis=1)).max() + 1]  # drop empty trailing steps
            setting = f"k={k}" if k else (f"{blocks} blocks" if blocks else "k=1")
            title = f"{graph_label(cfg)}{' reversed' if cfg.graph.reverse else ''} | {setting}"
            panels.append((title, order, np.array(results["per_position_accuracy"]), results["exact_match"], blocks))

    rows = 2 if args.accuracy else 1
    fig, axes = plt.subplots(rows, len(panels), figsize=(6 * len(panels), 5 * rows), squeeze=False)
    for col, (title, order, accuracy, exact, blocks) in enumerate(panels):
        ax = axes[0, col]
        im = ax.imshow(order, aspect="auto", origin="lower", cmap="viridis", vmin=0, vmax=1,
                       extent=(-0.5, order.shape[1] - 0.5, -0.5, order.shape[0] - 0.5))
        if blocks:
            block_len = (order.shape[1] + blocks - 1) // blocks
            for b in range(1, blocks):
                ax.axvline(b * block_len - 0.5, color="white", linestyle="--", linewidth=1.5)
                ax.axhline(b * block_len - 0.5, color="white", linestyle="--", linewidth=1.5)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("Position in Path")
        ax.set_ylabel("Inference Step")
        ax.set_title(f"{title} | exact match {exact:.3f}")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="fraction of test problems")
        if args.accuracy:
            ax = axes[1, col]
            ax.bar(np.arange(len(accuracy)), accuracy, color="steelblue", edgecolor="black")
            ax.set_ylim(0, 1)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.set_xlabel("Position in Path")
            ax.set_ylabel("Token Accuracy")
            ax.set_title(f"{title} | mean {accuracy.mean():.4f}")
            ax.grid(axis="y", alpha=0.3)

    if args.table:
        with open(args.table, "w") as f:
            f.write("\n".join(to_markdown(order, title) for title, order, *_ in panels))
    fig.tight_layout()
    save_or_show(fig, args.out)


if __name__ == "__main__":
    main()
