import json

import numpy as np
import torch

from hush import export
from hush.model import HushNet, ModelConfig

SMALL = ModelConfig(hidden=16, layers=2, gain_hidden=8, df_hidden=8)


def test_weight_file_round_trips(tmp_path):
    model = HushNet(SMALL)
    out = export.export_model(model, tmp_path, label="smoke-test model")
    got = export.read_weights(out / "weights.bin")
    state = model.state_dict()
    assert list(got) == list(state)
    for name, arr in got.items():
        assert np.array_equal(arr, state[name].numpy()), name
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["parameters"] == model.n_params()
    assert manifest["tensors"][0]["name"] == "enc.0.weight"
    assert sum(int(np.prod(t["shape"])) for t in manifest["tensors"]) == model.n_params()


def test_bad_magic_is_rejected(tmp_path):
    (tmp_path / "w.bin").write_bytes(b"NOTHUSH!" + bytes(16))
    try:
        export.read_weights(tmp_path / "w.bin")
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_odd_sized_header_still_reads_back(tmp_path):
    tensors = {"a": torch.arange(3.0), "bbb": torch.arange(4.0).reshape(2, 2)}
    export.write_weights(tensors, tmp_path / "w.bin")
    got = export.read_weights(tmp_path / "w.bin")
    assert np.array_equal(got["a"], [0, 1, 2]) and np.array_equal(got["bbb"], [[0, 1], [2, 3]])
