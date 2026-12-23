"""Signal front end shared with the Rust engine (crates/hush-dsp).

Frame t of a signal covers padded[t*HOP : t*HOP + WIN] where padded is the signal with HOP
zeros prepended. The synthesized hop t is complete once frame t has been overlap-added, so a
streaming system that feeds one hop per call returns the input delayed by one hop.
"""

import functools
import math

import torch

from hush import HOP, N_BINS, WIN

N_ERB = 32
N_DF = 96
ERB_ALPHA = 0.02
NORM_ALPHA = 0.02
ERB_SCALE = 20.0
POWER_EPS = 1e-10
MAG_EPS = 1e-8


@functools.lru_cache(maxsize=8)
def _window64() -> torch.Tensor:
    n = torch.arange(WIN, dtype=torch.float64)
    return torch.sqrt(0.5 - 0.5 * torch.cos(2 * math.pi * n / WIN))


def window(dtype: torch.dtype = torch.float32, device: torch.device | str = "cpu") -> torch.Tensor:
    return _window64().to(device=device, dtype=dtype)


def n_frames(length: int) -> int:
    return -(-length // HOP) + 1


def stft(x: torch.Tensor) -> torch.Tensor:
    """(..., L) real -> (..., T, N_BINS) complex."""
    length = x.shape[-1]
    t = n_frames(length)
    padded = torch.nn.functional.pad(x, (HOP, t * HOP - length))
    frames = padded.unfold(-1, WIN, HOP)
    return torch.fft.rfft(frames * window(x.dtype, x.device), dim=-1)


def istft(spec: torch.Tensor, length: int) -> torch.Tensor:
    """(..., T, N_BINS) complex -> (..., length) real."""
    frames = torch.fft.irfft(spec, n=WIN, dim=-1) * window(frames_dtype(spec), spec.device)
    t = frames.shape[-2]
    first = frames[..., :HOP]
    second = frames[..., HOP:]
    zeros = torch.zeros_like(first[..., :1, :])
    hops = torch.cat([first, zeros], dim=-2) + torch.cat([zeros, second], dim=-2)
    out = hops.reshape(*hops.shape[:-2], (t + 1) * HOP)
    return out[..., HOP : HOP + length]


def complex_of(dtype: torch.dtype) -> torch.dtype:
    return torch.complex128 if dtype == torch.float64 else torch.complex64


def frames_dtype(spec: torch.Tensor) -> torch.dtype:
    return torch.float64 if spec.dtype == torch.complex128 else torch.float32


def erb_edges() -> list[int]:
    """33 band edges in bins; every band has at least two bins."""

    def erb(f: float) -> float:
        return 21.4 * math.log10(1 + 0.00437 * f)

    top = erb(24000.0)
    edges = [0]
    for i in range(1, N_ERB):
        target = top * i / N_ERB
        f = (10 ** (target / 21.4) - 1) / 0.00437
        edges.append(math.floor(f / 50.0 + 0.5))
    edges.append(N_BINS)
    for i in range(1, N_ERB + 1):
        edges[i] = max(edges[i], edges[i - 1] + 2)
    for i in range(N_ERB - 1, 0, -1):
        edges[i] = min(edges[i], edges[i + 1] - 2)
    return edges


@functools.lru_cache(maxsize=4)
def erb_pool_matrix(dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """(N_BINS, N_ERB) averaging matrix: mean power over the bins of each band."""
    edges = erb_edges()
    m = torch.zeros(N_BINS, N_ERB, dtype=torch.float64)
    for b in range(N_ERB):
        m[edges[b] : edges[b + 1], b] = 1.0 / (edges[b + 1] - edges[b])
    return m.to(dtype)


@functools.lru_cache(maxsize=4)
def erb_interp_matrix(dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """(N_ERB, N_BINS): linear interpolation of band values between band centres."""
    edges = erb_edges()
    centres = [(edges[b] + edges[b + 1] - 1) / 2 for b in range(N_ERB)]
    m = torch.zeros(N_ERB, N_BINS, dtype=torch.float64)
    for k in range(N_BINS):
        if k <= centres[0]:
            m[0, k] = 1.0
        elif k >= centres[-1]:
            m[-1, k] = 1.0
        else:
            hi = next(b for b in range(1, N_ERB) if centres[b] >= k)
            w = (k - centres[hi - 1]) / (centres[hi] - centres[hi - 1])
            m[hi - 1, k] = 1 - w
            m[hi, k] = w
    return m.to(dtype)


def erb_db(spec: torch.Tensor) -> torch.Tensor:
    """(..., T, N_BINS) complex -> (..., T, N_ERB) band energies in dB."""
    power = spec.real**2 + spec.imag**2
    pooled = power @ erb_pool_matrix(power.dtype).to(power.device)
    return 10 * torch.log10(pooled + POWER_EPS)


def ema_alphas(t: int, alpha: float) -> list[float]:
    return [max(alpha, 1.0 / (i + 1)) for i in range(t)]


@functools.lru_cache(maxsize=16)
def ema_matrix(t: int, alpha: float, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """(T, T) lower-triangular matrix W so that W @ v is the causal running mean of v.

    The running mean is a plain average for the first 1/alpha frames, then an exponential
    average, so no state initialisation constant is needed.
    """
    a = ema_alphas(t, alpha)
    w = torch.zeros(t, t, dtype=torch.float64)
    for i in range(t):
        if i:
            w[i, :i] = w[i - 1, :i] * (1 - a[i])
        w[i, i] = a[i]
    return w.to(dtype)


def features(spec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Network inputs from a batched spectrum.

    Returns (erb, df): erb is (..., T, N_ERB) real, df is (..., T, N_DF) complex.
    """
    t = spec.shape[-2]
    real_dtype = frames_dtype(spec)
    db = erb_db(spec)
    mean = ema_matrix(t, ERB_ALPHA, real_dtype).to(spec.device) @ db
    erb = (db - mean) / ERB_SCALE
    low = spec[..., :N_DF]
    level = ema_matrix(t, NORM_ALPHA, real_dtype).to(spec.device) @ low.abs()
    return erb, low / (level + MAG_EPS)


class StreamingFeatures:
    """Frame-by-frame version of `features`; state is carried between calls."""

    def __init__(self, dtype: torch.dtype = torch.float32):
        self.dtype = dtype
        self.count = 0
        self.mean = torch.zeros(N_ERB, dtype=dtype)
        self.level = torch.zeros(N_DF, dtype=dtype)

    def step(self, spec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """spec: (N_BINS,) complex -> (erb (N_ERB,), df (N_DF,) complex)."""
        a_erb = max(ERB_ALPHA, 1.0 / (self.count + 1))
        a_norm = max(NORM_ALPHA, 1.0 / (self.count + 1))
        db = erb_db(spec[None])[0]
        self.mean = (1 - a_erb) * self.mean + a_erb * db
        low = spec[:N_DF]
        self.level = (1 - a_norm) * self.level + a_norm * low.abs()
        self.count += 1
        return (db - self.mean) / ERB_SCALE, low / (self.level + MAG_EPS)


class StreamingStft:
    """One hop in, one hop out; the output is the input delayed by one hop."""

    def __init__(self, dtype: torch.dtype = torch.float32):
        self.dtype = dtype
        self.prev = torch.zeros(HOP, dtype=dtype)
        self.tail = torch.zeros(HOP, dtype=dtype)

    def analyze(self, hop: torch.Tensor) -> torch.Tensor:
        frame = torch.cat([self.prev, hop]) * window(self.dtype)
        self.prev = hop.clone()
        return torch.fft.rfft(frame)

    def synthesize(self, spec: torch.Tensor) -> torch.Tensor:
        frame = torch.fft.irfft(spec, n=WIN) * window(self.dtype)
        out = self.tail + frame[:HOP]
        self.tail = frame[HOP:].clone()
        return out
