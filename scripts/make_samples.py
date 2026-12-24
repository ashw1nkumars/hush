"""Pick three test utterances by a fixed rule and write noisy and cleaned WAVs.

Rule: among test utterances shorter than MAX_SECONDS, rank by input SNR (clean energy over
noisy-minus-clean energy, in dB) and take the lowest, the median and the highest. Cleaning is done
by the Rust engine (hush-rt clean) so the samples show the shipped engine.
"""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from hush import data

MAX_SECONDS = 4.0
NAMES = ("lowest-snr", "median-snr", "highest-snr")


def input_snr_db(clean: np.ndarray, noisy: np.ndarray) -> float:
    noise = noisy - clean
    return float(10 * np.log10(np.sum(clean**2) / np.sum(noise**2)))


def pick(root: Path, entries: list[dict]) -> list[tuple[str, dict, float]]:
    scored = []
    for e in entries:
        if e["frames"] / data.SAMPLE_RATE >= MAX_SECONDS:
            continue
        clean, _ = sf.read(root / e["clean"], dtype="float64")
        noisy, _ = sf.read(root / e["noisy"], dtype="float64")
        scored.append((input_snr_db(clean, noisy), e["id"], e))
    scored.sort(key=lambda t: (t[0], t[1]))
    idx = (0, len(scored) // 2, len(scored) - 1)
    return [(n, scored[i][2], scored[i][0]) for n, i in zip(NAMES, idx, strict=True)]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--weights", type=Path, default=Path("web/public/model/weights.bin"))
    p.add_argument("--hush-rt", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("docs/samples"))
    p.add_argument("--web-out", type=Path, default=Path("web/public/samples"))
    args = p.parse_args()
    root = args.data_dir or data.default_data_dir()
    manifest = data.load_manifest(root)
    args.out.mkdir(parents=True, exist_ok=True)
    args.web_out.mkdir(parents=True, exist_ok=True)
    info = []
    for name, e, snr in pick(root, manifest["test"]):
        noisy = args.out / f"{name}-noisy.wav"
        cleaned = args.out / f"{name}-cleaned.wav"
        audio, sr = sf.read(root / e["noisy"], dtype="float32")
        assert sr == data.SAMPLE_RATE and audio.ndim == 1
        sf.write(noisy, audio, sr, subtype="PCM_16")
        subprocess.run(
            [args.hush_rt, "clean", noisy, cleaned, "--weights", args.weights], check=True
        )
        shutil.copy(noisy, args.web_out / f"{name}.wav")
        seconds = round(e["frames"] / sr, 2)
        snr = round(snr, 2)
        info.append({"name": name, "utterance": e["id"], "seconds": seconds, "input_snr_db": snr})
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
