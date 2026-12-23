import math

import pytest
import torch

from hush import HOP, N_BINS, WIN, dsp


def synth(n: int = 9600, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(n, dtype=torch.float64) / 48000
    chirp = torch.sin(2 * math.pi * (200 * t + 3000 * t * t))
    tone = 0.5 * torch.sin(2 * math.pi * 1000 * t)
    noise = 0.05 * torch.randn(n, generator=g, dtype=torch.float64)
    return 0.3 * chirp + 0.2 * tone + noise


def test_window_is_power_complementary():
    w = dsp.window(torch.float64)
    assert torch.allclose(w[:HOP] ** 2 + w[HOP:] ** 2, torch.ones(HOP, dtype=torch.float64))


@pytest.mark.parametrize("length", [4800, 4801, 9599, 480])
def test_perfect_reconstruction(length):
    x = synth(length)
    spec = dsp.stft(x)
    assert spec.shape == (dsp.n_frames(length), N_BINS)
    assert torch.allclose(dsp.istft(spec, length), x, atol=1e-5)


def test_batched_shapes():
    x = torch.stack([synth(2400, 1), synth(2400, 2)])
    spec = dsp.stft(x)
    assert spec.shape[0] == 2
    assert torch.allclose(dsp.istft(spec, 2400), x, atol=1e-5)


def test_streaming_stft_matches_batch():
    x = synth(4800)
    spec = dsp.stft(x)
    st = dsp.StreamingStft(torch.float64)
    hops = list(x.reshape(-1, HOP)) + [torch.zeros(HOP, dtype=torch.float64)]
    outs = []
    for i, h in enumerate(hops):
        s = st.analyze(h)
        assert torch.allclose(s, spec[i], atol=1e-9)
        outs.append(st.synthesize(s))
    y = torch.cat(outs)[HOP:]
    assert torch.allclose(y, x, atol=1e-5)


def test_erb_bands():
    e = dsp.erb_edges()
    assert len(e) == dsp.N_ERB + 1
    assert e[0] == 0 and e[-1] == N_BINS
    assert all(b - a >= 2 for a, b in zip(e, e[1:], strict=False))
    pool = dsp.erb_pool_matrix(torch.float64)
    assert torch.allclose(pool.sum(0), torch.ones(dsp.N_ERB, dtype=torch.float64))
    interp = dsp.erb_interp_matrix(torch.float64)
    assert torch.allclose(interp.sum(0), torch.ones(N_BINS, dtype=torch.float64))


def test_erb_db_of_sine_peaks_in_right_band():
    n = 4800
    t = torch.arange(n, dtype=torch.float64) / 48000
    spec = dsp.stft(torch.sin(2 * math.pi * 3000 * t))
    db = dsp.erb_db(spec)[3]
    edges = dsp.erb_edges()
    band = next(b for b in range(dsp.N_ERB) if edges[b + 1] > 60)
    assert db.argmax().item() == band


def test_ema_matrix_is_running_mean_then_exponential():
    w = dsp.ema_matrix(200, 0.02, torch.float64)
    v = torch.randn(200, dtype=torch.float64)
    assert torch.allclose(w.sum(1), torch.ones(200, dtype=torch.float64))
    assert abs((w @ v)[9].item() - v[:10].mean().item()) < 1e-12
    m = v[0].clone()
    for i in range(1, 200):
        a = max(0.02, 1 / (i + 1))
        m = (1 - a) * m + a * v[i]
    assert abs((w @ v)[-1].item() - m.item()) < 1e-12


def test_streaming_features_match_batch():
    spec = dsp.stft(synth(9600))
    erb, df = dsp.features(spec)
    sf = dsp.StreamingFeatures(torch.float64)
    for t in range(spec.shape[0]):
        e, d = sf.step(spec[t])
        assert torch.allclose(e, erb[t], atol=1e-9)
        assert torch.allclose(d, df[t], atol=1e-9)


def test_features_are_level_invariant_in_erb():
    spec = dsp.stft(synth(9600))
    a, _ = dsp.features(spec)
    b, _ = dsp.features(spec * 10)
    assert torch.allclose(a, b, atol=1e-3)


def test_window_length_constant():
    assert dsp.window().numel() == WIN


def test_committed_fixture_is_current():
    import json

    from hush import fixtures

    fresh = fixtures.dsp_fixture()
    stored = json.loads((fixtures.FIXTURE_DIR / "dsp.json").read_text())
    assert fresh.keys() == stored.keys()
    for key, value in fresh.items():
        a = torch.tensor(value, dtype=torch.float64)
        b = torch.tensor(stored[key], dtype=torch.float64)
        assert a.shape == b.shape
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-4), key


def test_committed_parity_fixture_is_current(tmp_path):
    import numpy as np

    from hush import fixtures
    from hush.export import read_weights

    fixtures.write_parity(tmp_path)
    stored = fixtures.FIXTURE_DIR / "parity"
    for name in ("full", "stage1"):
        a = np.fromfile(tmp_path / f"expected_{name}.f32", "<f4")
        b = np.fromfile(stored / f"expected_{name}.f32", "<f4")
        assert a.shape == b.shape and np.allclose(a, b, atol=1e-5), name
    new, old = read_weights(tmp_path / "weights.bin"), read_weights(stored / "weights.bin")
    assert all(np.allclose(new[k], old[k], atol=1e-6) for k in old)
    assert (tmp_path / "input.wav").read_bytes() == (stored / "input.wav").read_bytes()
