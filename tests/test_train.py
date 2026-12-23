import json

from hush.model import ModelConfig
from hush.train import TrainConfig, train

SMALL = ModelConfig(hidden=16, layers=2, gain_hidden=8, df_hidden=8)


def cfg(tmp_path, hours):
    return TrainConfig(
        name="t",
        hours=hours,
        batch_size=2,
        workers=0,
        device="cpu",
        runs_dir=str(tmp_path / "runs"),
        crop_seconds=0.5,
        warmup_steps=2,
        val_minutes=0.01,
        val_clips=4,
        ckpt_minutes=0.01,
    )


def read_log(run):
    return [json.loads(line) for line in (run / "train.jsonl").read_text().splitlines()]


def test_train_checkpoints_and_resumes(root, tmp_path):
    run = train(cfg(tmp_path, 0.0008), SMALL, data_dir=root)
    assert (run / "last.pt").exists() and (run / "best.pt").exists()
    first = [r for r in read_log(run) if "val_loss" in r]
    assert first and first[-1].get("final")

    import torch

    steps_before = torch.load(run / "last.pt", weights_only=False)["step"]
    train(cfg(tmp_path, 0.0016), SMALL, data_dir=root)
    ck = torch.load(run / "last.pt", weights_only=False)
    assert ck["step"] > steps_before
    assert ck["elapsed"] > 0.0008 * 3600
    steps = [r["step"] for r in read_log(run) if "loss" in r]
    assert steps == sorted(steps)
