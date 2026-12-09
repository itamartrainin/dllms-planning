"""Evaluates a trained run on its test set.

    python evaluate.py --run-dir outputs/<graph type>/<dataset>/nar_transformer/<run>
    python evaluate.py --run-dir <run> --tokens-per-step 4      # NAR: top-k parallel unmasking
    python evaluate.py --run-dir <run> --blocks 2               # NAR: block-wise decoding
    python evaluate.py --run-dir <run> --hint 3                 # first 3 path tokens are given

Reports exact match (the whole path is correct), token accuracy and accuracy
per path position. The default decoding is the one used during training
(no hint; NAR: one token unmasked per step over path_length time steps).
"""

import argparse
import json

import torch
from tqdm import tqdm

from starpath.diffusion import decode_path
from starpath.graph import load_test_set
from starpath.utils import get_device, load_model, load_run_config


@torch.no_grad()
def evaluate_run(run_dir, checkpoint="checkpoint.pth", test_dir=None, hint=0, tokens_per_step=None,
                 num_blocks=None, batch_size=1024, seed=42, num_samples=None, return_order=False):
    torch.manual_seed(seed)
    device = get_device()
    cfg = load_run_config(run_dir)
    model = load_model(run_dir, cfg, device, checkpoint)
    model_type = cfg.training.model_type

    test_set = load_test_set(test_dir or cfg.data.test_dir)[:num_samples]
    prefix_length = cfg.data.prefix_length
    return_order = return_order and model_type == "nar"

    correct, orders = [], []
    for x_1 in tqdm(torch.split(test_set, batch_size), desc="Decoding"):
        x_1 = x_1.to(device)
        out = decode_path(model, x_1, model_type, prefix_length, cfg.graph.num_node_names,
                          steps=cfg.graph.path_length, hint=hint, tokens_per_step=tokens_per_step,
                          num_blocks=num_blocks, return_order=return_order)
        if return_order:
            out, order = out
            orders.append(order[:, :, prefix_length:])
        correct.append((out[:, prefix_length:] == x_1[:, prefix_length:]).cpu())

    correct = torch.cat(correct)
    results = {
        "run_dir": str(run_dir),
        "model_type": model_type,
        "hint": hint,
        "tokens_per_step": tokens_per_step,
        "num_blocks": num_blocks,
        "exact_match": correct.all(dim=1).float().mean().item(),
        "token_accuracy": correct.float().mean().item(),
        "per_position_accuracy": correct.float().mean(dim=0).tolist(),
    }
    if return_order:
        # [steps, path_length]: fraction of test problems that unmask each path position at each step
        results["unmasking_order"] = torch.cat(orders).float().mean(dim=0).tolist()
    return cfg, results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--checkpoint", default="checkpoint.pth", help="file name inside <run-dir>/checkpoints")
    parser.add_argument("--test-dir", default=None, help="defaults to the run's own test set")
    parser.add_argument("--hint", type=int, default=0, help="number of path tokens given to the model")
    parser.add_argument("--tokens-per-step", type=int, default=None,
                        help="NAR only: top-k decoding, unmask this many tokens per step")
    parser.add_argument("--blocks", type=int, default=None, help="NAR only: block-wise decoding with this many blocks")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=None, help="optional JSON file for the results")
    args = parser.parse_args()

    _, results = evaluate_run(args.run_dir, args.checkpoint, args.test_dir, args.hint,
                              args.tokens_per_step, args.blocks, args.batch_size, args.seed)
    print(f"Exact match:    {results['exact_match']:.4f}")
    print(f"Token accuracy: {results['token_accuracy']:.4f}")
    print("Per position:   " + " ".join(f"{a:.3f}" for a in results["per_position_accuracy"]))
    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
