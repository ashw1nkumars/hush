"""Two-stage causal denoiser.

Stage 1 predicts 32 ERB band gains. Stage 2 predicts a complex deep filter (order 5, current
and four previous frames) for the lowest 96 bins, applied to the noisy spectrum; its output
replaces those bins. The filter's current-frame tap starts from the stage 1 gain, so stage 2
refines stage 1 instead of competing with it. `step` is the frame-by-frame reference that the
Rust engine reproduces.
"""

from dataclasses import asdict, dataclass

import torch
from torch import nn

from hush import HOP, dsp
from hush.dsp import N_DF, N_ERB

DF_ORDER = 5
IN_DIM = N_ERB + 2 * N_DF


@dataclass(frozen=True)
class ModelConfig:
    hidden: int = 256
    layers: int = 2
    gain_hidden: int = 128
    df_hidden: int = 256

    def to_dict(self) -> dict:
        return asdict(self)


class HushNet(nn.Module):
    def __init__(self, cfg: ModelConfig = ModelConfig()):
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden
        self.enc = nn.Sequential(nn.Linear(IN_DIM, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        self.gru = nn.GRU(h, h, cfg.layers, batch_first=True)
        self.gain_head = nn.Sequential(
            nn.Linear(h, cfg.gain_hidden), nn.ReLU(), nn.Linear(cfg.gain_hidden, N_ERB)
        )
        self.df_head = nn.Sequential(
            nn.Linear(h, cfg.df_hidden), nn.ReLU(), nn.Linear(cfg.df_hidden, N_DF * DF_ORDER * 2)
        )
        nn.init.zeros_(self.df_head[2].weight)
        nn.init.zeros_(self.df_head[2].bias)
        self.register_buffer("interp", dsp.erb_interp_matrix(), persistent=False)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _heads(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(..., H) -> band gains (..., N_ERB) and filter taps (..., N_DF, DF_ORDER) complex."""
        gains = torch.sigmoid(self.gain_head(h))
        raw = self.df_head(h).reshape(*h.shape[:-1], N_DF, DF_ORDER, 2)
        return gains, torch.view_as_complex(raw.contiguous())

    def _combine(
        self, spec: torch.Tensor, gains: torch.Tensor, taps: torch.Tensor, history: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stage 1 and stage 2 outputs. history is (..., T + DF_ORDER - 1, N_DF) noisy low bins."""
        bin_gain = gains @ self.interp
        stage1 = spec * bin_gain
        t = spec.shape[-2]
        base = bin_gain[..., :N_DF]
        first = taps[..., 0] + base.to(taps.dtype)
        out = first * history[..., DF_ORDER - 1 : DF_ORDER - 1 + t, :]
        for k in range(1, DF_ORDER):
            out = out + taps[..., k] * history[..., DF_ORDER - 1 - k : DF_ORDER - 1 - k + t, :]
        stage2 = torch.cat([out, stage1[..., N_DF:]], dim=-1)
        return stage1, stage2

    def forward(self, spec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, T, N_BINS) complex noisy spectrum -> (stage 1, stage 2) enhanced spectra."""
        erb, df = dsp.features(spec)
        x = torch.cat([erb, df.real, df.imag], dim=-1)
        h, _ = self.gru(self.enc(x))
        gains, taps = self._heads(h)
        low = spec[..., :N_DF]
        history = torch.nn.functional.pad(low, (0, 0, DF_ORDER - 1, 0))
        return self._combine(spec, gains, taps, history)

    def new_state(self, dtype: torch.dtype = torch.float32) -> "StreamState":
        return StreamState(
            feats=dsp.StreamingFeatures(dtype),
            h=torch.zeros(self.cfg.layers, 1, self.cfg.hidden, dtype=dtype),
            history=torch.zeros(
                DF_ORDER - 1,
                N_DF,
                dtype=torch.complex64 if dtype == torch.float32 else torch.complex128,
            ),
        )

    @torch.no_grad()
    def step(self, frame: torch.Tensor, state: "StreamState", stage2: bool = True) -> torch.Tensor:
        """One noisy spectrum frame (N_BINS,) complex -> enhanced frame; state is updated."""
        erb, df = state.feats.step(frame)
        x = torch.cat([erb, df.real, df.imag])[None, None]
        h, state.h = self.gru(self.enc(x), state.h)
        gains, taps = self._heads(h[0, 0])
        bin_gain = gains @ self.interp
        out = frame * bin_gain
        if stage2:
            low = frame[:N_DF]
            past = torch.cat([low[None], state.history.flip(0)])  # newest first: t, t-1, ...
            coef = taps.clone()
            coef[:, 0] = coef[:, 0] + bin_gain[:N_DF].to(coef.dtype)
            out = torch.cat([(coef * past.T).sum(-1), out[N_DF:]])
        state.history = torch.cat([state.history[1:], frame[:N_DF][None]])
        return out


@dataclass
class StreamState:
    feats: dsp.StreamingFeatures
    h: torch.Tensor
    history: torch.Tensor  # oldest first, DF_ORDER - 1 noisy low-bin frames


def enhance_stream(model: HushNet, x: torch.Tensor, stage2: bool = True) -> torch.Tensor:
    """Denoise a 1-D waveform hop by hop with the streaming reference; same length as x."""
    length = x.shape[-1]
    n_hops = -(-length // HOP)
    padded = torch.nn.functional.pad(x, (0, n_hops * HOP - length))
    stft = dsp.StreamingStft(x.dtype)
    state = model.new_state(x.dtype)
    outs = []
    for hop in list(padded.reshape(n_hops, HOP)) + [torch.zeros(HOP, dtype=x.dtype)]:
        outs.append(stft.synthesize(model.step(stft.analyze(hop), state, stage2)))
    return torch.cat(outs)[HOP : HOP + length]
