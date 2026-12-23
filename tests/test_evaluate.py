import numpy as np
import torch

from hush import evaluate
from hush.metrics import si_sdr
from hush.model import HushNet, ModelConfig
from hush.train import save_atomic


def test_to_16k_keeps_length_ratio_and_tone():
    t = np.arange(48000) / 48000
    x = np.sin(2 * np.pi * 1000 * t).astype(np.float32)
    y = evaluate.to_16k(x)
    assert len(y) == 16000
    assert abs(np.abs(np.fft.rfft(y)).argmax() - 1000) <= 1


def test_si_sdr_is_scale_invariant_and_penalises_noise():
    g = torch.Generator().manual_seed(0)
    ref = torch.randn(16000, generator=g)
    assert abs(si_sdr(ref * 0.01, ref).item()) > 50
    noisy = ref + 0.1 * torch.randn(16000, generator=g)
    assert 15 < si_sdr(noisy, ref).item() < 25
    assert abs(si_sdr(noisy, ref).item() - si_sdr(noisy * 5, ref).item()) < 1e-4


def test_evaluate_end_to_end_on_synthetic_data(root, tmp_path):
    cfg = ModelConfig(hidden=16, layers=1, gain_hidden=8, df_hidden=8)
    model = HushNet(cfg)
    ckpt = tmp_path / "m.pt"
    save_atomic(
        {"model": model.state_dict(), "model_cfg": cfg.to_dict(), "step": 3, "elapsed": 7.0}, ckpt
    )
    res = evaluate.evaluate(ckpt, root, limit=None, workers=1)
    assert res["n_utterances"] == 2 and res["parameters"] == model.n_params()
    for system in evaluate.SYSTEMS:
        m = res["metrics"][system]
        assert np.isfinite(m["stoi"]) and np.isfinite(m["si_sdr"])
    assert res["rtf_pytorch_cpu"]["batch"] > 0
