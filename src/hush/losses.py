"""Training losses.

Final choice: multi-resolution STFT loss on magnitudes compressed with power 0.3, plus a complex
spectral term on compressed complex spectra in the network's own STFT domain. An SI-SDR term is
available but weighted zero by default.
"""

from dataclasses import dataclass

import torch

from hush import dsp
from hush.metrics import si_sdr

POWER = 0.3
RESOLUTIONS = (256, 512, 1024)
EPS = 1e-10


def _frames_spec(x: torch.Tensor, n_fft: int) -> torch.Tensor:
    hop = n_fft // 4
    n = torch.arange(n_fft, dtype=torch.float32)
    win = (0.5 - 0.5 * torch.cos(2 * torch.pi * n / n_fft)).to(x.device)
    frames = x.unfold(-1, n_fft, hop)
    return torch.fft.rfft(frames * win, dim=-1)


def _power(spec: torch.Tensor, p: float) -> torch.Tensor:
    # eps inside the root keeps the gradient finite for empty bins
    return (spec.real.pow(2) + spec.imag.pow(2) + EPS).pow(p / 2)


def compress(spec: torch.Tensor) -> torch.Tensor:
    return spec * _power(spec, POWER - 1)


def mrstft_loss(est: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    total = est.new_zeros(())
    for n_fft in RESOLUTIONS:
        a = _power(_frames_spec(est, n_fft), POWER)
        b = _power(_frames_spec(ref, n_fft), POWER)
        total = total + (a - b).abs().mean()
    return total / len(RESOLUTIONS)


def complex_loss(est: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    diff = compress(est) - compress(ref)
    return (diff.real.pow(2) + diff.imag.pow(2)).mean()


@dataclass(frozen=True)
class LossConfig:
    mrstft: float = 1.0
    complex: float = 1.0
    si_sdr: float = 0.0


def training_loss(
    est_spec: torch.Tensor,
    clean: torch.Tensor,
    clean_spec: torch.Tensor,
    cfg: LossConfig = LossConfig(),
) -> torch.Tensor:
    """est_spec and clean_spec are (B, T, N_BINS) STFTs; clean is the (B, L) waveform."""
    est = dsp.istft(est_spec, clean.shape[-1])
    loss = cfg.mrstft * mrstft_loss(est, clean) + cfg.complex * complex_loss(est_spec, clean_spec)
    if cfg.si_sdr:
        loss = loss - cfg.si_sdr * si_sdr(est, clean).mean() / 100
    return loss
