"""Writes the small JSON fixtures that the Rust tests compare against."""

import json
import sys
from pathlib import Path

import torch

from hush import HOP, dsp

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


def write(directory: Path = FIXTURE_DIR) -> None:
    directory.mkdir(exist_ok=True)
    (directory / "dsp.json").write_text(json.dumps(dsp_fixture(), separators=(",", ":")))


if __name__ == "__main__":
    write(Path(sys.argv[1]) if len(sys.argv) > 1 else FIXTURE_DIR)
