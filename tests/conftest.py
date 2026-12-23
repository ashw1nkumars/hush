import json

import pytest
import soundfile as sf

from hush import SAMPLE_RATE, data
from tests.helpers import pair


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
