"""Trains an AR or NAR (masked diffusion) model on a Star-Path task.

Training data is generated online (never repeated, never in the test set).
Every `eval_freq` steps the model decodes the path for every test problem and
training stops once the exact-match accuracy stays above `pass_threshold` for
`pass_history` consecutive evaluations, or when `max_samples` is reached.

    python train.py training.model_type=nar graph.num_arms=2 graph.arm_length=5 graph.path_length=5
    python train.py training.model_type=ar model.arch=mamba ...        # Mamba AR baseline
    python train.py training.model_type=ar training.grad_on_prefix=false ...   # prefix ablation
"""

import json
import math
import random
from pathlib import Path

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf

from starpath.diffusion import ar_loss, decode_path, nar_loss
from starpath.graph import load_test_set, make_generator
from starpath.model import build_model
from starpath.utils import (MetricLogger, add_derived_fields, get_device, get_logger, load_run_config,
                            read_metrics)


def get_lr(cfg, step: int) -> float:
    """Linear warmup, then a cosine schedule towards eta_min_ratio * lr with horizon `max_samples`."""
    lr, warmup, total = cfg.optim.lr, cfg.optim.warmup, cfg.training.max_samples
    if step < warmup:
        return lr * (step / warmup)
    eta_min = cfg.optim.eta_min_ratio * lr
    return eta_min + (lr - eta_min) * 0.5 * (1 + math.cos(math.pi * (step - warmup) / (total - warmup)))


class Trainer:
    def __init__(self, cfg, run_dir: Path):
        self.cfg = cfg
        self.run_dir = run_dir
        self.ckpt_dir = run_dir / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        self.logger = get_logger(run_dir / "train.log")
        self.metrics = MetricLogger(run_dir, cfg, self.logger)
        self.device = get_device()
        self.logger.info(f"Run directory: {run_dir} | device: {self.device}")

        torch.manual_seed(cfg.training.seed)
        random.seed(cfg.training.seed)

        self.model_type = cfg.training.model_type
        assert self.model_type in ("ar", "nar"), f"Unknown model type: {self.model_type}"
        self.mask_id = cfg.graph.num_node_names
        self.prefix_length = cfg.data.prefix_length
        self.loss_start = 0 if cfg.training.grad_on_prefix else self.prefix_length

        self.model = build_model(cfg, vocab_size=cfg.graph.num_node_names).to(self.device)
        self.logger.info(f"Parameters: {sum(p.numel() for p in self.model.parameters()):,}")

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=cfg.optim.lr, betas=(cfg.optim.beta1, cfg.optim.beta2),
            eps=cfg.optim.eps, weight_decay=cfg.optim.weight_decay, fused=cfg.optim.fused,
        )
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=self.device.type == "cuda")

        self.test_set = load_test_set(to_absolute_path(cfg.data.test_dir))
        self.generator = make_generator(
            cfg.graph.type, cfg.graph.num_arms, cfg.graph.arm_length, cfg.graph.path_length, cfg.graph.num_node_names,
            reverse=cfg.graph.reverse, exclude=self.test_set.tolist(),
        )
        self.logger.info(f"Test set: {len(self.test_set)} problems from {cfg.data.test_dir}")

        self.num_train_steps = cfg.training.max_samples // cfg.training.batch_size
        self.step = 1
        self.dynamics = {"samples": [], "full": [], "hinted": []}
        self._restore()

    # ------------------------------------------------------------------ state
    def _restore(self):
        path = self.ckpt_dir / "checkpoint.pth"
        if not path.exists():
            return
        state = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.step = state["step"] + 1  # the checkpoint is written once its step is complete
        dynamics_path = self.run_dir / "training_dynamics.json"
        if dynamics_path.exists():
            self.dynamics = json.loads(dynamics_path.read_text())
        self.logger.info(f"Resumed from {path} at step {self.step}")

    def _save(self, snapshot=True):
        state = {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(), "step": self.step}
        torch.save(state, self.ckpt_dir / "checkpoint.pth")
        if not snapshot:
            return
        torch.save(state, self.ckpt_dir / f"checkpoint_{self.step}.pth")

        keep = self.cfg.training.keep_snapshots
        if keep:
            old = self.ckpt_dir / f"checkpoint_{self.step - keep * self.cfg.training.snapshot_freq}.pth"
            old.unlink(missing_ok=True)

    # --------------------------------------------------------------- training
    def _loss(self, x_1, t=None):
        if self.model_type == "ar":
            return ar_loss(self.model, x_1, prefix_length=self.loss_start)
        return nar_loss(self.model, x_1, self.mask_id, self.cfg.noise.exponent, t=t, prefix_length=self.loss_start)

    def train_step(self):
        self.model.train()
        x_1 = torch.tensor(self.generator.generate_batch(self.cfg.training.batch_size)).to(self.device)

        accumulation = self.cfg.optim.accumulation_steps
        loss = self._loss(x_1)
        self.scaler.scale(loss / accumulation).backward()

        if self.step % accumulation == 0:
            self.scaler.unscale_(self.optimizer)
            for group in self.optimizer.param_groups:
                group["lr"] = get_lr(self.cfg, self.step)
            if self.cfg.optim.grad_clip >= 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.cfg.optim.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad()

        return loss.detach()

    def run(self):
        cfg = self.cfg.training
        train_losses = []
        # evaluations of an interrupted run still count towards the stopping rule
        exact_matches = [m["exact_match"] for m in read_metrics(self.run_dir) if "exact_match" in m] \
            if (self.run_dir / "metrics.jsonl").exists() else []

        while self.step <= self.num_train_steps:
            train_losses.append(self.train_step())
            samples = self.step * cfg.batch_size

            if self.step % cfg.log_freq == 0:
                self.metrics.log({"loss_train": torch.stack(train_losses).mean()}, samples)
                train_losses = []

            converged = False
            if self.step % cfg.eval_freq == 0:
                results = self.evaluate()
                self.metrics.log(results, samples)
                exact_matches.append(results["exact_match"])
                recent = exact_matches[-cfg.pass_history:]
                converged = len(recent) == cfg.pass_history and all(v >= cfg.pass_threshold for v in recent)

            # saved after the evaluation, so a resumed run never repeats a logged step
            if self.step % cfg.snapshot_freq == 0:
                self._save()

            if converged:
                self.logger.info(f"Converged after {samples} training examples.")
                break

            self.step += 1

        self._save(snapshot=False)
        self.metrics.finish()

    # ------------------------------------------------------------- evaluation
    def _test_batches(self):
        return torch.split(self.test_set, self.cfg.eval.batch_size)

    @torch.no_grad()
    def evaluate(self):
        self.model.eval()
        results = {}

        times = [0.0] if self.model_type == "ar" else self.cfg.eval.loss_times
        for t in times:
            losses = [self._loss(x.to(self.device), t=t) for x in self._test_batches()]
            name = "loss_eval" if self.model_type == "ar" else f"loss_eval_t{t}"
            results[name] = torch.stack(losses).mean()

        samples = self.step * self.cfg.training.batch_size
        self.dynamics["samples"].append(samples)

        hint = self.cfg.eval.hint_tokens
        for name, n_given in (("full", 0), ("hinted", hint)):
            if n_given >= self.cfg.graph.path_length:
                continue
            exact, tokens, per_position = self.path_accuracy(n_given)
            suffix = "" if name == "full" else "_hinted"
            results[f"exact_match{suffix}"] = exact
            results[f"token_accuracy{suffix}"] = tokens
            self.dynamics[name].append(per_position)

        (self.run_dir / "training_dynamics.json").write_text(json.dumps(self.dynamics))
        return results

    def path_accuracy(self, hint=0):
        """Decodes the path for every test problem. Returns exact match, token accuracy, per-position accuracy."""
        correct = []
        for x_1 in self._test_batches():
            x_1 = x_1.to(self.device)
            pred = decode_path(self.model, x_1, self.model_type, self.prefix_length, self.mask_id,
                               steps=self.cfg.graph.path_length, hint=hint)
            correct.append((pred[:, self.prefix_length:] == x_1[:, self.prefix_length:]).cpu())
        correct = torch.cat(correct)
        return (correct.all(dim=1).float().mean().item(),
                correct.float().mean().item(),
                correct.float().mean(dim=0).tolist())


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig):
    if cfg.resume_dir:
        run_dir = Path(to_absolute_path(cfg.resume_dir))
        cfg = load_run_config(run_dir)
    else:
        run_dir = Path(HydraConfig.get().runtime.output_dir)
        OmegaConf.set_struct(cfg, False)
        cfg = add_derived_fields(cfg)
        OmegaConf.save(cfg, run_dir / "config.yaml", resolve=True)

    print(OmegaConf.to_yaml(cfg, resolve=True))
    Trainer(cfg, run_dir).run()


if __name__ == "__main__":
    main()
