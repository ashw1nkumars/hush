"""Training loop with a wall-clock budget, periodic checkpoints and resume."""

import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from hush import SAMPLE_RATE, data, dsp
from hush.losses import LossConfig, training_loss
from hush.model import HushNet, ModelConfig

STAGE1_WEIGHT = 0.5


@dataclass
class TrainConfig:
    name: str = "run"
    hours: float = 4.0
    batch_size: int = 16
    lr: float = 1e-3
    min_lr: float = 1e-5
    warmup_steps: int = 300
    weight_decay: float = 1e-2
    clip: float = 1.0
    seed: int = 0
    ckpt_minutes: float = 10.0
    val_minutes: float = 5.0
    val_clips: int = 64
    crop_seconds: float = 3.0
    workers: int = 4
    limit: int | None = None
    device: str | None = None
    runs_dir: str = "runs"


def pick_device(name: str | None) -> torch.device:
    if name:
        return torch.device(name)
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def lr_at(step: int, progress: float, cfg: TrainConfig) -> float:
    """Linear warmup by steps, then cosine decay over the wall-clock budget."""
    warm = min(1.0, (step + 1) / cfg.warmup_steps)
    cos = 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return warm * (cfg.min_lr + (cfg.lr - cfg.min_lr) * cos)


def batch_loss(
    model: HushNet, noisy: torch.Tensor, clean: torch.Tensor, loss_cfg: LossConfig
) -> torch.Tensor:
    """Both stages are supervised so stage 1 alone is a trained output, not a leftover."""
    spec_n, spec_c = dsp.stft(noisy), dsp.stft(clean)
    s1, s2 = model(spec_n)
    full = training_loss(s2, clean, spec_c, loss_cfg)
    return full + STAGE1_WEIGHT * training_loss(s1, clean, spec_c, loss_cfg)


@torch.no_grad()
def validate(
    model: HushNet, loader: DataLoader, device: torch.device, loss_cfg: LossConfig
) -> float:
    model.eval()
    total, n = 0.0, 0
    for noisy, clean in loader:
        noisy, clean = noisy.to(device), clean.to(device)
        s1, s2 = model(dsp.stft(noisy))
        total += training_loss(s2, clean, dsp.stft(clean), loss_cfg).item() * noisy.shape[0]
        n += noisy.shape[0]
    model.train()
    return total / max(n, 1)


def save_atomic(obj: dict, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _log(path: Path, record: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def train(
    cfg: TrainConfig,
    model_cfg: ModelConfig | None = None,
    loss_cfg: LossConfig | None = None,
    data_dir: Path | None = None,
) -> Path:
    """Train until the budget is spent. Returns the run directory."""
    model_cfg = model_cfg or ModelConfig()
    loss_cfg = loss_cfg or LossConfig()
    run = Path(cfg.runs_dir) / cfg.name
    run.mkdir(parents=True, exist_ok=True)
    device = pick_device(cfg.device)
    torch.manual_seed(cfg.seed)

    manifest = data.load_manifest(data_dir, cfg.limit)
    root = Path(manifest["root"])
    crop = int(cfg.crop_seconds * SAMPLE_RATE)
    train_ds = data.TrainDataset(root, manifest["train"], crop=crop, seed=cfg.seed)
    val_entries = data.subset(manifest["val"], cfg.val_clips)
    val_loader = DataLoader(
        data.ValDataset(root, val_entries, crop=crop), batch_size=cfg.batch_size
    )

    model = HushNet(model_cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    step, elapsed, best = 0, 0.0, float("inf")
    last = run / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, elapsed, best = ck["step"], ck["elapsed"], ck["best"]
        print(f"resumed at step {step}, {elapsed / 3600:.2f} h of {cfg.hours} h")
    budget = cfg.hours * 3600
    (run / "config.json").write_text(
        json.dumps(
            {"train": asdict(cfg), "model": model_cfg.to_dict(), "loss": asdict(loss_cfg)}, indent=1
        )
    )

    def checkpoint(path: Path, val: float | None = None) -> None:
        save_atomic(
            {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "model_cfg": model_cfg.to_dict(),
                "step": step,
                "elapsed": elapsed,
                "best": best,
                "val": val,
            },
            path,
        )

    print(f"device {device}, {model.n_params():,} parameters, {len(train_ds)} utterances")
    model.train()
    mark = time.monotonic()
    last_ckpt = last_val = elapsed
    window_t, window_n = time.monotonic(), 0
    done = elapsed >= budget
    loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        sampler=data.EpochStream(len(train_ds), cfg.seed, step * cfg.batch_size),
        drop_last=True,
        num_workers=cfg.workers,
        persistent_workers=cfg.workers > 0,
    )
    for noisy, clean in () if done else loader:
        now = time.monotonic()
        elapsed += now - mark
        mark = now
        lr = lr_at(step, elapsed / budget, cfg)
        for g in opt.param_groups:
            g["lr"] = lr
        noisy, clean = noisy.to(device), clean.to(device)
        loss = batch_loss(model, noisy, clean, loss_cfg)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
        opt.step()
        step += 1
        window_n += 1
        if step % 20 == 0:
            t = time.monotonic()
            _log(
                run / "train.jsonl",
                {
                    "step": step,
                    "loss": round(loss.item(), 5),
                    "lr": lr,
                    "steps_per_s": round(window_n / (t - window_t), 3),
                },
            )
            window_t, window_n = t, 0
        if elapsed - last_val >= cfg.val_minutes * 60:
            last_val = elapsed
            v = validate(model, val_loader, device, loss_cfg)
            _log(run / "train.jsonl", {"step": step, "val_loss": round(v, 5)})
            if v < best:
                best = v
                checkpoint(run / "best.pt", v)
        if elapsed - last_ckpt >= cfg.ckpt_minutes * 60:
            last_ckpt = elapsed
            checkpoint(last)
        if elapsed >= budget:
            break
    v = validate(model, val_loader, device, loss_cfg)
    _log(run / "train.jsonl", {"step": step, "val_loss": round(v, 5), "final": True})
    if v < best:
        best = v
        checkpoint(run / "best.pt", v)
    checkpoint(last, v)
    (run / "done.json").write_text(
        json.dumps({"step": step, "elapsed_s": elapsed, "val_loss": v, "best_val_loss": best})
    )
    print(f"finished: {step} steps, final val {v:.4f}, best val {best:.4f}")
    return run
