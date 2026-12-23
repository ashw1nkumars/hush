import math

import torch

from hush import HOP, dsp
from hush.losses import LossConfig, mrstft_loss, training_loss
from hush.metrics import si_sdr
from hush.model import HushNet, ModelConfig, enhance_stream
from hush.train import TrainConfig, batch_loss, lr_at

SMALL = ModelConfig(hidden=32, layers=2, gain_hidden=16, df_hidden=16)


def noisy_clip(n=9600, seed=0):
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(n, dtype=torch.float32) / 48000
    clean = 0.3 * torch.sin(2 * math.pi * (300 * t + 2000 * t * t))
    return clean, clean + 0.1 * torch.randn(n, generator=g)


def randomized(model: HushNet) -> HushNet:
    torch.manual_seed(1)
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.1)
    return model


def test_default_model_is_under_budget():
    assert HushNet().n_params() < 1_500_000


def test_output_shapes():
    model = HushNet(SMALL)
    spec = dsp.stft(torch.randn(2, 4800))
    s1, s2 = model(spec)
    assert s1.shape == s2.shape == spec.shape


def test_stage2_starts_as_stage1():
    model = HushNet(SMALL)
    s1, s2 = model(dsp.stft(noisy_clip()[1][None]))
    assert torch.allclose(s1, s2, atol=1e-5)


def test_streaming_step_matches_batch_frame_for_frame():
    model = randomized(HushNet(SMALL)).eval()
    spec = dsp.stft(noisy_clip()[1])
    with torch.no_grad():
        s1, s2 = model(spec[None])
    for stage2, want in ((True, s2), (False, s1)):
        state = model.new_state()
        got = torch.stack([model.step(spec[t], state, stage2) for t in range(spec.shape[0])])
        assert torch.allclose(got, want[0], atol=1e-4), stage2


def test_streaming_waveform_matches_batch():
    model = randomized(HushNet(SMALL)).eval()
    x = noisy_clip(4800)[1]
    with torch.no_grad():
        _, s2 = model(dsp.stft(x)[None])
        want = dsp.istft(s2, 4800)[0]
    assert torch.allclose(enhance_stream(model, x), want, atol=1e-4)


def test_model_is_causal():
    model = randomized(HushNet(SMALL)).eval()
    x = noisy_clip(9600)[1]
    y = x.clone()
    y[6000:] += 0.5
    with torch.no_grad():
        a = model(dsp.stft(x)[None])[1][0]
        b = model(dsp.stft(y)[None])[1][0]
    first_changed = 6000 // HOP
    assert torch.allclose(a[:first_changed], b[:first_changed], atol=1e-5)
    assert not torch.allclose(a[first_changed + 2 :], b[first_changed + 2 :], atol=1e-5)


def test_si_sdr_known_values():
    ref = torch.sin(torch.arange(4800) * 0.1)
    assert si_sdr(ref * 3, ref) > 60
    noise = torch.randn(4800, generator=torch.Generator().manual_seed(0))
    est = ref + noise * ref.std() / noise.std() * 0.1
    assert abs(si_sdr(est, ref).item() - 20) < 1.5


def test_losses_vanish_on_identical_input_and_grow_with_error():
    clean, noisy = noisy_clip()
    spec_c = dsp.stft(clean[None])
    zero = training_loss(spec_c, clean[None], spec_c, LossConfig())
    assert zero.item() < 1e-3
    assert mrstft_loss(noisy[None], clean[None]) > 0.01


def test_lr_schedule():
    cfg = TrainConfig(warmup_steps=10)
    assert lr_at(0, 0.0, cfg) < lr_at(9, 0.0, cfg)
    assert abs(lr_at(100, 0.0, cfg) - cfg.lr) < 1e-9
    assert abs(lr_at(100, 1.0, cfg) - cfg.min_lr) < 1e-9


def test_overfit_four_clips():
    torch.manual_seed(0)
    clips = [noisy_clip(7200, seed=i) for i in range(4)]
    clean = torch.stack([c for c, _ in clips])
    noisy = torch.stack([n for _, n in clips])
    model = HushNet(SMALL)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(120):
        loss = batch_loss(model, noisy, clean, LossConfig())
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.5 * losses[0], (losses[0], losses[-1])
