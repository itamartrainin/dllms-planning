"""Generates the held-out test set for one Star-Path setting.

Training data is generated online by train.py, so only the test set is stored:
`<out_root>/<graph_type>/ARMS_<d>_ARMLEN_<l>_PATHLEN_<p>_REV_<reverse>_N_<N>/test.data`.

    python generate_data.py --num-arms 2 --arm-length 5 --path-length 5
    python generate_data.py --num-arms 2 --arm-length 5 --path-length 5 --reverse
    python generate_data.py --graph-type two_sided_star --num-arms 2 --arm-length 10 --path-length 10
"""

import argparse
import random
from pathlib import Path

import torch

from starpath.graph import GRAPH_TYPES, dataset_name, make_generator, to_string


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--graph-type", choices=GRAPH_TYPES, default="star_path")
    parser.add_argument("--num-arms", type=int, required=True)
    parser.add_argument("--arm-length", type=int, required=True)
    parser.add_argument("--path-length", type=int, required=True)
    parser.add_argument("--reverse", action="store_true", help="write the path target -> center")
    parser.add_argument("--num-node-names", type=int, default=100)
    parser.add_argument("--num-test", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-root", default="data")
    args = parser.parse_args()

    random.seed(args.seed)
    generator = make_generator(args.graph_type, args.num_arms, args.arm_length, args.path_length,
                               args.num_node_names, reverse=args.reverse)
    test = generator.generate_batch(args.num_test, verbose=True)

    out_dir = Path(args.out_root) / args.graph_type / dataset_name(
        args.num_arms, args.arm_length, args.path_length, args.reverse, args.num_node_names)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(test, out_dir / "test.data")

    print(f"Saved {len(test)} test problems to {out_dir / 'test.data'}. Examples:")
    for sequence in test[:5]:
        print("  " + to_string(sequence, generator.num_edges, args.path_length))


if __name__ == "__main__":
    main()
