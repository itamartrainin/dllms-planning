"""Training losses and decoding for the AR and NAR (masked discrete diffusion) models.

NAR: at time t ~ U[0, 1] each token is independently replaced by [MASK] with
probability 1 - t**exponent (a polynomial mixture path from the all-[MASK]
source to the data). The model predicts the clean sequence with cross-entropy.

AR: standard next-token prediction (causal attention, t = 0).

The loss is computed over the whole sequence (prefix included) unless
`grad_on_prefix` is False, in which case only path tokens are scored.

The NAR loss and the default decoder reimplement the parts of
facebookresearch/flow_matching (MixtureDiscreteProbPath + PolynomialConvexScheduler,
and our confidence-based variant of MixtureDiscreteEulerSolver) used in the paper.
"""

from math import ceil

import torch
import torch.nn.functional as F
from torch import Tensor, nn


# ------------------------------------------------------------------- training
def nar_corrupt(x_1: Tensor, t: Tensor, mask_id: int, exponent: float = 1.0) -> Tensor:
    """Replaces each token by [MASK] with probability 1 - t**exponent."""
    sigma_t = (1 - t ** exponent).reshape(-1, *([1] * (x_1.ndim - 1))).expand_as(x_1)
    to_mask = torch.rand(size=x_1.shape, device=x_1.device) < sigma_t
    return torch.where(to_mask, torch.full_like(x_1, mask_id), x_1)


def nar_loss(model: nn.Module, x_1: Tensor, mask_id: int, exponent: float = 1.0, t: float = None,
             prefix_length: int = 0) -> Tensor:
    """Cross-entropy of the denoiser at a random time (or a fixed time `t`) on tokens from `prefix_length` on."""
    with torch.no_grad():
        if t is None:
            time = torch.rand(x_1.shape[0], device=x_1.device)
        else:
            time = torch.full((x_1.shape[0],), float(t), device=x_1.device)
        x_t = nar_corrupt(x_1, time, mask_id, exponent)

    logits = model(x_t=x_t, time=time)
    return F.cross_entropy(logits[:, prefix_length:].flatten(0, 1), x_1[:, prefix_length:].flatten(0, 1))


def ar_loss(model: nn.Module, x_1: Tensor, prefix_length: int = 0) -> Tensor:
    """Next-token cross-entropy over the predictions made at positions >= `prefix_length`."""
    inputs, targets = x_1[:, :-1], x_1[:, 1:]
    logits = model(x_t=inputs, time=torch.zeros(x_1.shape[0], device=x_1.device))
    return F.cross_entropy(logits[:, prefix_length:].flatten(0, 1), targets[:, prefix_length:].flatten(0, 1))


# ------------------------------------------------------------------- decoding
def _predict(model, x_t, t):
    """Greedy prediction for every position and its probability."""
    probs = torch.softmax(model(x_t=x_t, time=t).float(), -1)
    x_1 = probs.to(dtype=torch.float64).argmax(-1)
    x_1_prob = torch.gather(probs, dim=-1, index=x_1.unsqueeze(-1)).squeeze(-1)
    return x_1, x_1_prob


def _unmask_top(x_t, x_1, x_1_prob, mask_id, counts):
    """Fills the `counts[j]` most confident masked positions of each row j. Returns the bool mask of filled positions."""
    masked = x_t == mask_id
    confidence = torch.where(masked, x_1_prob, -torch.inf)
    unmask = torch.zeros_like(x_t, dtype=torch.bool)
    for j in range(x_t.shape[0]):
        _, index = torch.topk(confidence[j], k=int(counts[j]))
        unmask[j, index] = True
    x_t[unmask] = x_1[unmask]
    return unmask


def _num_transfer_tokens(masked: Tensor, steps: int) -> Tensor:
    """Splits each row's masked-token count as evenly as possible over `steps` (earlier steps get the remainder)."""
    mask_num = masked.sum(dim=1, keepdim=True)
    base = mask_num // steps
    remainder = mask_num % steps

    num_transfer = torch.zeros(mask_num.size(0), steps, device=masked.device, dtype=torch.int64) + base
    for i in range(mask_num.size(0)):
        num_transfer[i, :remainder[i]] += 1
    return num_transfer


@torch.no_grad()
def nar_decode(model: nn.Module, x_init: Tensor, mask_id: int, steps: int, return_order: bool = False):
    """Confidence-based iterative unmasking (the paper's default NAR decoding).

    Time goes from 0 to 1 in `steps` uniform steps. At each step the model
    predicts every position greedily and the most confident masked positions
    are filled; the number filled per step is #masked / steps, spread evenly,
    so steps = #masked fills one token per step.

    With return_order=True also returns a bool tensor [B, steps, L] marking the
    positions filled at each step.
    """
    batch_size, seq_len = x_init.shape
    step_size = 1 / steps
    n_steps = ceil(1.0 / step_size)
    times = torch.tensor([step_size * i for i in range(n_steps)] + [1.0], device=x_init.device)
    num_transfer = _num_transfer_tokens(x_init == mask_id, n_steps)

    x_t = x_init.clone()
    order = torch.zeros(batch_size, n_steps, seq_len, dtype=torch.bool) if return_order else None
    for i in range(n_steps):
        x_1, x_1_prob = _predict(model, x_t, times[i:i + 1].repeat(batch_size))
        x_1 = torch.where(x_t == mask_id, x_1, x_t)
        unmask = _unmask_top(x_t, x_1, x_1_prob, mask_id, num_transfer[:, i])
        if return_order:
            order[:, i] = unmask.cpu()
    return (x_t, order) if return_order else x_t


@torch.no_grad()
def nar_decode_topk(model: nn.Module, x_init: Tensor, mask_id: int, k: int, return_order: bool = False):
    """Top-k parallel unmasking: fills the k most confident masked positions per step.

    Runs ceil(#masked / k) uniform time steps; the last step fills what is left.
    """
    batch_size, seq_len = x_init.shape
    masked = x_init == mask_id
    n_steps = ceil(masked.sum(dim=1).max().item() / k)
    step_size = 1.0 / n_steps
    times = torch.tensor([step_size * i for i in range(n_steps)] + [1.0], device=x_init.device)

    x_t = x_init.clone()
    order = torch.zeros(batch_size, n_steps, seq_len, dtype=torch.bool) if return_order else None
    for i in range(n_steps):
        x_1, x_1_prob = _predict(model, x_t, times[i:i + 1].repeat(batch_size))
        x_1 = torch.where(x_t == mask_id, x_1, x_t)
        counts = (x_t == mask_id).sum(dim=1).clamp(max=k)
        unmask = _unmask_top(x_t, x_1, x_1_prob, mask_id, counts)
        if return_order:
            order[:, i] = unmask.cpu()
    return (x_t, order) if return_order else x_t


@torch.no_grad()
def nar_decode_blockwise(model: nn.Module, x_init: Tensor, mask_id: int, start: int, num_blocks: int,
                         return_order: bool = False):
    """Semi-autoregressive decoding: positions start..L are split into `num_blocks`
    contiguous blocks decoded left to right; inside a block, the most confident
    masked position is filled at each step (one token per step)."""
    batch_size, seq_len = x_init.shape
    positions = torch.arange(start, seq_len, device=x_init.device)
    total_steps = positions.shape[0]
    rows = torch.arange(batch_size, device=x_init.device)

    x_t = x_init.clone()
    order = torch.zeros(batch_size, total_steps, seq_len, dtype=torch.bool) if return_order else None
    step = 0
    for block in torch.chunk(positions, num_blocks):
        in_block = torch.zeros(seq_len, dtype=torch.bool, device=x_t.device)
        in_block[block] = True
        for _ in range(block.shape[0]):
            t = torch.tensor([step / total_steps], device=x_t.device)
            x_1, x_1_prob = _predict(model, x_t, t.repeat(batch_size))
            eligible = (x_t == mask_id) & in_block.unsqueeze(0)
            index = torch.where(eligible, x_1_prob, -torch.inf).argmax(dim=-1)
            x_t[rows, index] = x_1[rows, index]
            if return_order:
                order[rows.cpu(), step, index.cpu()] = True
            step += 1
    return (x_t, order) if return_order else x_t


@torch.no_grad()
def ar_decode(model: nn.Module, prefix: Tensor, seq_length: int) -> Tensor:
    """Left-to-right decoding until `seq_length` tokens."""
    x = prefix
    for _ in range(seq_length - prefix.shape[1]):
        probs = torch.softmax(model(x_t=x, time=torch.zeros(x.shape[0], device=x.device)).float(), -1)
        next_token = torch.multinomial(probs[:, -1, :], num_samples=1)
        x = torch.cat((x, next_token), dim=1)
    return x


def decode_path(model: nn.Module, x_1: Tensor, model_type: str, prefix_length: int, mask_id: int,
                steps: int, hint: int = 0, tokens_per_step: int = None, num_blocks: int = None,
                return_order: bool = False):
    """Keeps the prefix (+ the first `hint` path tokens) of the true sequences and decodes the rest.

    NAR decoding: `num_blocks` -> block-wise, `tokens_per_step` -> top-k,
    otherwise `steps` uniform steps (the default used during training).
    """
    keep = prefix_length + hint
    if model_type == "ar":
        return ar_decode(model, x_1[:, :keep], x_1.shape[1])

    x_init = x_1.clone()
    x_init[:, keep:] = mask_id
    if num_blocks:
        return nar_decode_blockwise(model, x_init, mask_id, keep, num_blocks, return_order=return_order)
    if tokens_per_step:
        return nar_decode_topk(model, x_init, mask_id, tokens_per_step, return_order=return_order)
    return nar_decode(model, x_init, mask_id, steps, return_order=return_order)
