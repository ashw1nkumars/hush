"""Writes the small JSON fixtures that the Rust tests compare against."""

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from hush import HOP, SAMPLE_RATE, dsp
from hush.export import write_weights
from hush.model import HushNet, ModelConfig, enhance_stream

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "fixtures"
N_HOPS = 64


def _clean(values: torch.Tensor) -> list[float]:
    return [float(f"{v:.7g}") for v in values.reshape(-1).tolist()]


def test_signal(n_hops: int = N_HOPS) -> torch.Tensor:
    """Deterministic chirp, tone and a seeded noise floor, rounded to float32 precision."""
    n = n_hops * HOP
    g = torch.Generator().manual_seed(0)
    t = torch.arange(n, dtype=torch.float64) / 48000
    chirp = torch.sin(6.283185307179586 * (200 * t + 1500 * t * t))
    tone = torch.sin(6.283185307179586 * 1000 * t)
    noise = torch.randn(n, generator=g, dtype=torch.float64)
    x = 0.3 * chirp + 0.2 * tone + 0.05 * noise
    return torch.tensor(_clean(x), dtype=torch.float64)


def dsp_fixture() -> dict:
    x = test_signal()
    spec = dsp.stft(x)
    erb, df = dsp.features(spec)
    bands = torch.linspace(-1, 1, dsp.N_ERB, dtype=torch.float64) ** 3
    interp = bands @ dsp.erb_interp_matrix(torch.float64)
    return {
        "signal": _clean(x),
        "spec_frames": 3,
        "spec_re": _clean(spec[:3].real),
        "spec_im": _clean(spec[:3].imag),
        "erb_edges": dsp.erb_edges(),
        "erb_db": _clean(dsp.erb_db(spec)),
        "erb_feat": _clean(erb),
        "df_feat_re": _clean(df.real),
        "df_feat_im": _clean(df.imag),
        "interp_in": _clean(bands),
        "interp_out": _clean(interp),
    }


PARITY_CFG = ModelConfig(hidden=32, layers=2, gain_hidden=16, df_hidden=16)


def parity_model() -> HushNet:
    """A small model with fixed random weights, so streaming outputs are non-trivial."""
    torch.manual_seed(7)
    model = HushNet(PARITY_CFG)
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.1)
    return model.eval()


def parity_clip() -> np.ndarray:
    """One second of int16 noisy audio: chirp bursts over white noise."""
    g = np.random.default_rng(3)
    t = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    burst = (np.sin(2 * np.pi * 5 * t) > 0).astype(np.float64)
    speechlike = 0.3 * burst * np.sin(2 * np.pi * (250 * t + 1800 * t * t))
    return np.round((speechlike + 0.08 * g.standard_normal(len(t))) * 32768).astype(np.int16)


def parity_outputs(model: HushNet, clip: np.ndarray) -> dict[str, np.ndarray]:
    x = torch.from_numpy(clip.astype(np.float32) / 32768)
    return {
        "full": enhance_stream(model, x, stage2=True).numpy(),
        "stage1": enhance_stream(model, x, stage2=False).numpy(),
    }


def write_parity(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    model, clip = parity_model(), parity_clip()
    write_weights(dict(model.state_dict()), directory / "weights.bin")
    sf.write(directory / "input.wav", clip, SAMPLE_RATE, subtype="PCM_16")
    for name, y in parity_outputs(model, clip).items():
        y.astype("<f4").tofile(directory / f"expected_{name}.f32")


def write(directory: Path = FIXTURE_DIR) -> None:
    directory.mkdir(exist_ok=True)
    (directory / "dsp.json").write_text(json.dumps(dsp_fixture(), separators=(",", ":")))
    write_parity(directory / "parity")


if __name__ == "__main__":
    write(Path(sys.argv[1]) if len(sys.argv) > 1 else FIXTURE_DIR)
