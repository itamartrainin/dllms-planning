# Discrete Diffusion Models Exploit Asymmetry to Solve Lookahead Planning Tasks

Code and data used in the experiments of
**"Discrete Diffusion Models Exploit Asymmetry to Solve Lookahead Planning Tasks"**
([arXiv:2602.19980](https://arxiv.org/abs/2602.19980)).

## Installation

```bash
pip install -r requirements.txt
```

You need Python 3.9 or newer and PyTorch 2.3 or newer. `transformers` is only
needed for the Mamba baseline.

## Quick start

```bash
# 1. Test set: data/star_path/ARMS_2_ARMLEN_5_PATHLEN_5_REV_False_N_100/test.data
python generate_data.py --num-arms 2 --arm-length 5 --path-length 5

# 2. Train both models (stops at 95% exact match for 10 evaluations in a row, or after 50M examples)
python train.py training.model_type=nar graph.num_arms=2 graph.arm_length=5 graph.path_length=5
python train.py training.model_type=ar  graph.num_arms=2 graph.arm_length=5 graph.path_length=5

# 3. Evaluate a trained run
python evaluate.py --run-dir outputs/star_path/ARMS_2_ARMLEN_5_PATHLEN_5_REV_False_N_100/nar_transformer/<run>
```

The same graph settings must be passed to `generate_data.py` and `train.py`.
`train.py` finds its test set at `data/<graph type>/<dataset name>`. Run every
command from the repository root.

## Outputs

Each run writes to
`outputs/<graph type>/<dataset>/<model type>_<arch>/seed_<seed>_<timestamp>/`:

| File | Contents |
|---|---|
| `config.yaml` | the full resolved configuration |
| `metrics.jsonl` | one line per log or evaluation (see below), keyed by `samples`, the number of training examples seen so far |
| `training_dynamics.json` | test accuracy of every path position at every evaluation |
| `train.log` | the training log |
| `checkpoints/checkpoint.pth` | latest model and optimizer |
| `checkpoints/checkpoint_<step>.pth` | snapshots saved at every evaluation |

The metrics in `metrics.jsonl` are:

- `loss_train`
- `loss_eval_t<t>` (NAR) or `loss_eval` (AR)
- `exact_match` and `token_accuracy`
- `exact_match_hinted` and `token_accuracy_hinted`

## Repository structure

```
generate_data.py           build a test set
train.py                   train an AR or NAR model (online data, periodic evaluation, early stopping)
evaluate.py                decode a test set with a trained model
configs/config.yaml        all hyperparameters
starpath/
  graph.py                 star and two-sided star generators, sequence format
  model.py                 DDiT transformer (causal for AR, bidirectional for NAR) and the Mamba baseline
  diffusion.py             masking, losses, NAR decoders (default, top-k, block-wise), AR sampler
  utils.py                 configs, checkpoints, logging
analysis/                  the scripts behind the paper's figures
```

## Acknowledgements

The model and parts of the training code are adapted from:

- [facebookresearch/flow_matching](https://github.com/facebookresearch/flow_matching) (CC BY-NC 4.0)
- [Score-Entropy Discrete Diffusion](https://github.com/louaaron/Score-Entropy-Discrete-Diffusion) (MIT)
- [DiT](https://github.com/facebookresearch/DiT) (CC BY-NC 4.0)
- [glide-text2im](https://github.com/openai/glide-text2im) (MIT)
- [flash-attention](https://github.com/Dao-AILab/flash-attention) (BSD-3)

The Mamba baseline uses the HuggingFace `transformers` implementation. File
headers name the original source of each adapted part.

## License

This code is released under the CC BY-NC 4.0 license; see [LICENSE](LICENSE).

## Citation

```bibtex
@inproceedings{trainin2026discrete,
  title     = {Discrete Diffusion Models Exploit Asymmetry to Solve Lookahead Planning Tasks},
  author    = {Trainin, Itamar and Ravfogel, Shauli and Abend, Omri and Feder, Amir},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```
