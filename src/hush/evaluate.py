"""Test-set evaluation: PESQ wideband, STOI and SI-SDR for the noisy input, stage 1 alone and
both stages, plus the real-time factor of PyTorch CPU inference."""

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from hush import SAMPLE_RATE, data, dsp
from hush.metrics import si_sdr
from hush.model import HushNet, ModelConfig, enhance_stream

METRIC_RATE = 16_000
SYSTEMS = ("noisy", "stage1", "full")
RTF_STREAM_CLIPS = 10


def to_16k(x: np.ndarray) -> np.ndarray:
    return resample_poly(x, 1, SAMPLE_RATE // METRIC_RATE).astype(np.float32)


def load_model(path: Path) -> tuple[HushNet, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = HushNet(ModelConfig(**ck["model_cfg"]))
    model.load_state_dict(ck["model"])
    return model.eval(), ck


def _pesq_stoi(args: tuple[np.ndarray, np.ndarray]) -> tuple[float, float]:
    from pesq import NoUtterancesError, pesq
    from pystoi import stoi

    clean, est = args
    try:
        p = pesq(METRIC_RATE, clean, est, "wb")
    except NoUtterancesError:
        p = float("nan")
    return p, float(stoi(clean, est, METRIC_RATE, extended=False))


def enhance_batch(model: HushNet, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        s1, s2 = model(dsp.stft(x[None]))
        n = x.shape[-1]
        return dsp.istft(s1, n)[0], dsp.istft(s2, n)[0]


def evaluate(
    ckpt: Path, data_dir: Path | None = None, limit: int | None = None, workers: int = 4
) -> dict:
    model, ck = load_model(ckpt)
    manifest = data.load_manifest(data_dir, limit)
    root = Path(manifest["root"])
    entries = manifest["test"]

    refs, systems = [], {s: [] for s in SYSTEMS}
    sisdr = {s: [] for s in SYSTEMS}
    audio_s, infer_s = 0.0, 0.0
    stream_clips = []
    for e in entries:
        clean, _ = sf.read(root / e["clean"], dtype="float32")
        noisy, _ = sf.read(root / e["noisy"], dtype="float32")
        x = torch.from_numpy(noisy)
        t0 = time.perf_counter()
        s1, s2 = enhance_batch(model, x)
        infer_s += time.perf_counter() - t0
        audio_s += len(noisy) / SAMPLE_RATE
        if len(stream_clips) < RTF_STREAM_CLIPS:
            stream_clips.append(x)
        c = torch.from_numpy(clean)
        outs = {"noisy": x, "stage1": s1, "full": s2}
        for name, y in outs.items():
            sisdr[name].append(si_sdr(y, c).item())
            systems[name].append(to_16k(y.numpy()))
        refs.append(to_16k(clean))

    metrics = {}
    with ProcessPoolExecutor(workers) as pool:
        for name in SYSTEMS:
            scores = np.array(list(pool.map(_pesq_stoi, zip(refs, systems[name], strict=True))))
            metrics[name] = {
                "pesq_wb": float(np.nanmean(scores[:, 0])),
                "stoi": float(scores[:, 1].mean()),
                "si_sdr": float(np.mean(sisdr[name])),
                "pesq_failed": int(np.isnan(scores[:, 0]).sum()),
            }

    stream_audio, stream_time = 0.0, 0.0
    for x in stream_clips:
        t0 = time.perf_counter()
        with torch.no_grad():
            enhance_stream(model, x)
        stream_time += time.perf_counter() - t0
        stream_audio += len(x) / SAMPLE_RATE

    return {
        "checkpoint": str(ckpt),
        "smoke": limit is not None,
        "limit": limit,
        "n_utterances": len(entries),
        "parameters": model.n_params(),
        "train_steps": ck["step"],
        "train_hours": ck["elapsed"] / 3600,
        "metrics": metrics,
        "rtf_pytorch_cpu": {
            "batch": infer_s / audio_s,
            "streaming_reference": stream_time / stream_audio,
            "threads": torch.get_num_threads(),
        },
    }


def write_results(result: dict, path: Path) -> None:
    path.write_text(json.dumps(result, indent=1) + "\n")
