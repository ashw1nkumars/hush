import json

import numpy as np
import pytest
import soundfile as sf

from hush import SAMPLE_RATE, data

RNG = np.random.default_rng(0)


def snr_db(clean, noisy):
    noise = noisy - clean
    return 10 * np.log10(np.sum(clean**2) / np.sum(noise**2))


def pair(n=SAMPLE_RATE, speech=0.1, noise=0.05):
    t = np.arange(n) / SAMPLE_RATE
    clean = (speech * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    return clean, (clean + noise * RNG.standard_normal(n)).astype(np.float32)


def fixed_cfg(**kw):
    base = dict(snr_offset_db=(3.0, 3.0), gain_db=(0.0, 0.0), clean_prob=0.0)
    return data.AugmentConfig(**{**base, **kw})


def test_remix_shifts_snr_by_offset():
    clean, noisy = pair()
    before = snr_db(clean, noisy)
    n2, c2 = data.augment(clean, noisy, np.random.default_rng(1), fixed_cfg())
    assert snr_db(c2, n2) == pytest.approx(before + 3.0, abs=0.01)


def test_gain_applies_to_both_and_keeps_snr():
    clean, noisy = pair()
    cfg = fixed_cfg(snr_offset_db=(0.0, 0.0), gain_db=(-6.0, -6.0))
    n2, c2 = data.augment(clean, noisy, np.random.default_rng(1), cfg)
    assert np.abs(c2).max() == pytest.approx(np.abs(clean).max() * 10 ** (-6 / 20), rel=1e-4)
    assert snr_db(c2, n2) == pytest.approx(snr_db(clean, noisy), abs=0.01)


def test_clean_only_crops_leave_input_equal_to_target():
    clean, noisy = pair()
    n2, c2 = data.augment(clean, noisy, np.random.default_rng(1), fixed_cfg(clean_prob=1.0))
    assert np.array_equal(n2, c2)


def test_peak_is_limited():
    clean, noisy = pair(speech=0.9)
    cfg = fixed_cfg(gain_db=(6.0, 6.0))
    n2, c2 = data.augment(clean, noisy, np.random.default_rng(1), cfg)
    assert max(np.abs(n2).max(), np.abs(c2).max()) <= 0.99 + 1e-6


@pytest.fixture
def root(tmp_path):
    """A synthetic dataset laid out like the extracted archives."""
    for split, speakers, length in [
        ("trainset_28spk_wav", ["p226", "p287", "p230", "p231"], 2.0),
        ("testset_wav", ["p232"], 1.0),
    ]:
        (tmp_path / "extracted" / f"clean_{split}").mkdir(parents=True)
        (tmp_path / "extracted" / f"noisy_{split}").mkdir(parents=True)
        for spk in speakers:
            for k in range(2):
                n = int(SAMPLE_RATE * (length + k * 2.5))
                clean, noisy = pair(n)
                name = f"{spk}_00{k}.wav"
                sf.write(tmp_path / "extracted" / f"clean_{split}" / name, clean, SAMPLE_RATE)
                sf.write(tmp_path / "extracted" / f"noisy_{split}" / name, noisy, SAMPLE_RATE)
    (tmp_path / "manifest.json").write_text(json.dumps(data.build_manifest(tmp_path)))
    return tmp_path


def test_speaker_split_is_disjoint(root):
    m = data.load_manifest(root)
    train = {e["speaker"] for e in m["train"]}
    val = {e["speaker"] for e in m["val"]}
    assert val == set(data.VAL_SPEAKERS)
    assert not train & val
    assert {e["speaker"] for e in m["test"]} == {"p232"}


def test_limit_subsets_every_split(root):
    m = data.load_manifest(root, limit=2)
    assert len(m["train"]) == 2 and len(m["test"]) == 2


def test_crops_have_fixed_shape_for_short_and_long_files(root):
    m = data.load_manifest(root)
    ds = data.TrainDataset(root, m["train"], crop=SAMPLE_RATE * 3)
    shapes = {tuple(ds[i][0].shape) for i in range(len(ds))}
    assert shapes == {(SAMPLE_RATE * 3,)}
    val = data.ValDataset(root, m["val"], crop=SAMPLE_RATE * 3)
    assert all(val[i][1].shape == (SAMPLE_RATE * 3,) for i in range(len(val)))


def test_examples_depend_only_on_seed_epoch_index(root):
    m = data.load_manifest(root)
    a = data.TrainDataset(root, m["train"], seed=5)
    b = data.TrainDataset(root, m["train"], seed=5)
    assert np.array_equal(a[1][0].numpy(), b[1][0].numpy())
    b.epoch = 1
    assert not np.array_equal(a[1][0].numpy(), b[1][0].numpy())


def test_checksum_mismatch_is_detected(tmp_path):
    (tmp_path / "raw").mkdir()
    bad = data.Archive("x.zip", "id", "0" * 64, 3)
    (tmp_path / "raw" / "x.zip").write_bytes(b"abc")
    with pytest.raises(ValueError, match="checksum mismatch"):
        data.verify(tmp_path, (bad,))
    good = data.Archive("x.zip", "id", data.sha256_file(tmp_path / "raw" / "x.zip"), 3)
    data.verify(tmp_path, (good,))
    assert (tmp_path / "CHECKSUMS").read_text().endswith("x.zip\n")
