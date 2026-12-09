"""Run directories, checkpoints, configs and logging."""

import json
import logging
from pathlib import Path

import torch
from omegaconf import OmegaConf

from .graph import sequence_dims
from .model import build_model


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def add_derived_fields(cfg):
    """Fills in the sequence dimensions that follow from the graph settings."""
    g = cfg.graph
    num_edges, prefix_length, seq_length = sequence_dims(g.type, g.num_arms, g.arm_length, g.path_length)
    cfg.graph.num_edges = num_edges
    cfg.data.prefix_length = prefix_length
    cfg.data.seq_length = seq_length
    return cfg


def load_run_config(run_dir):
    """Loads a run's config, filling in defaults for fields it does not have."""
    run_dir = Path(run_dir)
    path = run_dir / "config.yaml"
    if not path.exists():
        path = run_dir / ".hydra" / "config.yaml"
    cfg = OmegaConf.load(path)
    OmegaConf.set_struct(cfg, False)

    # Accepted aliases and defaults for configs in the alternative layout.
    if "arch" not in cfg.model:
        cfg.model.arch = "mamba" if cfg.training.model_type == "mamba_ar" else "transformer"
        if cfg.model.arch == "mamba":
            cfg.model.mamba = {k: cfg.model[k] for k in ("n_layers", "state_size", "expand", "conv_kernel")}
    cfg.training.model_type = {"fm": "nar", "mamba_ar": "ar"}.get(cfg.training.model_type, cfg.training.model_type)
    cfg.graph.setdefault("type", "star_path")
    cfg.training.setdefault("grad_on_prefix", True)
    if "reverse" not in cfg.graph:
        cfg.graph.reverse = bool(cfg.data.reverse)
    if "test_dir" not in cfg.data:
        cfg.data.test_dir = cfg.data.valid

    return add_derived_fields(cfg)


def load_model(run_dir, cfg, device, checkpoint="checkpoint.pth"):
    model = build_model(cfg, vocab_size=cfg.graph.num_node_names).to(device)
    state = torch.load(Path(run_dir) / "checkpoints" / checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state["model"])
    return model.eval()


def get_logger(log_path) -> logging.Logger:
    logger = logging.getLogger("starpath")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    logger.propagate = False
    formatter = logging.Formatter("%(levelname)s | %(asctime)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for handler in (logging.FileHandler(log_path, mode="a"), logging.StreamHandler()):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


class MetricLogger:
    """Writes metrics to `metrics.jsonl` (and optionally to Weights & Biases)."""

    def __init__(self, run_dir: Path, cfg, logger: logging.Logger):
        self.path = run_dir / "metrics.jsonl"
        self.logger = logger
        self.wandb = None
        if cfg.logging.wandb:
            import wandb

            id_path = run_dir / "wandb_run.id"
            run_id = id_path.read_text() if id_path.exists() else wandb.util.generate_id()
            id_path.write_text(run_id)
            self.wandb = wandb.init(
                id=run_id, name=run_dir.name, project=cfg.logging.project, group=cfg.logging.group,
                dir=str(run_dir), resume="allow", config=OmegaConf.to_container(cfg, resolve=True),
            )

    def log(self, metrics: dict, samples: int) -> None:
        metrics = {k: float(v) for k, v in metrics.items()}
        self.logger.info(f"[{samples}] " + " | ".join(f"{k}: {v:.4f}" for k, v in metrics.items()))
        with open(self.path, "a") as f:
            f.write(json.dumps({"samples": samples, **metrics}) + "\n")
        if self.wandb is not None:
            self.wandb.log(metrics, step=samples)

    def finish(self) -> None:
        if self.wandb is not None:
            self.wandb.finish()


def read_metrics(run_dir):
    with open(Path(run_dir) / "metrics.jsonl") as f:
        return [json.loads(line) for line in f if line.strip()]
