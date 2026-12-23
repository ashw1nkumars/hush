"""Noisy VCTK (Valentini-Botinhao et al., University of Edinburgh DataShare, CC BY 4.0).

Download with checksum verification, a manifest with the speaker split, and the training and
validation datasets with their remix augmentation.
"""

import hashlib
import json
import os
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset, Sampler

from hush import SAMPLE_RATE

BASE_URL = "https://datashare.ed.ac.uk/bitstreams"
VAL_SPEAKERS = ("p226", "p287")
CROP = 3 * SAMPLE_RATE


@dataclass(frozen=True)
class Archive:
    name: str
    bitstream: str
    sha256: str
    size: int

    @property
    def url(self) -> str:
        return f"{BASE_URL}/{self.bitstream}/download"

    @property
    def folder(self) -> str:
        return self.name.removesuffix(".zip")


ARCHIVES = (
    Archive(
        "clean_trainset_28spk_wav.zip",
        "245452b6-6235-44b6-a6f9-e7eb19797769",
        "dbb13b9ffe752c58764d75de272706a2b467744f33455cec6deb2b12ca01df66",
        2486057279,
    ),
    Archive(
        "noisy_trainset_28spk_wav.zip",
        "ecb5a102-bb00-46d3-8af5-40c79823b837",
        "a656af041f5a8931b02077331281c2b82ebc35b38dc83ff92935015bcd7920b4",
        2830205201,
    ),
    Archive(
        "clean_testset_wav.zip",
        "dec213d3-bf57-4777-9663-c24bdce92d5e",
        "b60bfc2b9df38466d8eb45057c087c6e5dee196c67a0ed7bca628ae2a8611c4e",
        154332064,
    ),
    Archive(
        "noisy_testset_wav.zip",
        "13c1bfbf-14a6-41db-9b41-8f7310f01ad5",
        "ba4a893f45b627f15209ba30ab584dd495b3680cd6f216dd08d143a257611993",
        170578854,
    ),
)


def default_data_dir() -> Path:
    return Path(os.environ.get("DATA_DIR", "~/projects/hush/data")).expanduser()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def download(data_dir: Path, archives: tuple[Archive, ...] = ARCHIVES) -> None:
    """Fetch missing archives into data_dir/raw. Existing complete files are kept."""
    raw = data_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for a in archives:
        target = raw / a.name
        if target.exists() and target.stat().st_size == a.size:
            continue
        part = target.with_suffix(".part")
        print(f"downloading {a.name} ({a.size / 1e6:.0f} MB)")
        with urllib.request.urlopen(a.url) as resp, open(part, "wb") as out:
            shutil.copyfileobj(resp, out, 1 << 20)
        part.rename(target)


def verify(data_dir: Path, archives: tuple[Archive, ...] = ARCHIVES) -> None:
    """Check every archive against the pinned SHA-256 and write data_dir/CHECKSUMS."""
    lines = []
    for a in archives:
        path = data_dir / "raw" / a.name
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; run `hush prep` to download it")
        digest = sha256_file(path)
        if digest != a.sha256:
            raise ValueError(f"checksum mismatch for {a.name}: got {digest}, want {a.sha256}")
        lines.append(f"{digest}  {a.name}")
    (data_dir / "CHECKSUMS").write_text("\n".join(lines) + "\n")


def extract(data_dir: Path, archives: tuple[Archive, ...] = ARCHIVES) -> None:
    out = data_dir / "extracted"
    for a in archives:
        marker = out / f".{a.folder}.done"
        if marker.exists():
            continue
        with zipfile.ZipFile(data_dir / "raw" / a.name) as z:
            for info in z.infolist():
                parts = Path(info.filename).parts
                if ".." in parts or Path(info.filename).is_absolute():
                    raise ValueError(f"unsafe path in {a.name}: {info.filename}")
            z.extractall(out)
        marker.touch()


def speaker_of(name: str) -> str:
    return name.split("_")[0]


def build_manifest(data_dir: Path) -> dict:
    """Pair clean and noisy files and assign the train, val and test splits."""
    ext = data_dir / "extracted"
    manifest: dict = {"sample_rate": SAMPLE_RATE, "val_speakers": list(VAL_SPEAKERS)}
    sets = {"train": "trainset_28spk_wav", "test": "testset_wav"}
    for split, suffix in sets.items():
        clean_dir, noisy_dir = ext / f"clean_{suffix}", ext / f"noisy_{suffix}"
        entries = []
        for clean in sorted(clean_dir.glob("*.wav")):
            noisy = noisy_dir / clean.name
            ci, ni = sf.info(clean), sf.info(noisy)
            if ci.samplerate != SAMPLE_RATE or ni.samplerate != SAMPLE_RATE:
                raise ValueError(f"{clean.name} is not {SAMPLE_RATE} Hz")
            if ci.frames != ni.frames:
                raise ValueError(f"{clean.name}: clean and noisy lengths differ")
            entries.append(
                {
                    "id": clean.stem,
                    "speaker": speaker_of(clean.name),
                    "clean": str(clean.relative_to(data_dir)),
                    "noisy": str(noisy.relative_to(data_dir)),
                    "frames": ci.frames,
                }
            )
        manifest[split] = entries
    val = [e for e in manifest["train"] if e["speaker"] in VAL_SPEAKERS]
    manifest["train"] = [e for e in manifest["train"] if e["speaker"] not in VAL_SPEAKERS]
    manifest["val"] = val
    return manifest


def prep(data_dir: Path | None = None) -> Path:
    """Download (once), verify, extract and index the dataset. Returns the manifest path."""
    data_dir = data_dir or default_data_dir()
    download(data_dir)
    verify(data_dir)
    extract(data_dir)
    path = data_dir / "manifest.json"
    if not path.exists():
        path.write_text(json.dumps(build_manifest(data_dir)))
    return path


def subset(entries: list[dict], limit: int | None) -> list[dict]:
    """Evenly spaced subset, so a small limit still spans many speakers."""
    if limit is None or limit >= len(entries):
        return entries
    idx = np.linspace(0, len(entries) - 1, limit).round().astype(int)
    return [entries[i] for i in idx]


def load_manifest(data_dir: Path | None = None, limit: int | None = None) -> dict:
    data_dir = data_dir or default_data_dir()
    m = json.loads((data_dir / "manifest.json").read_text())
    m["root"] = str(data_dir)
    if limit is not None:
        m["train"] = subset(m["train"], limit)
        m["val"] = subset(m["val"], max(8, limit // 10))
        m["test"] = subset(m["test"], limit)
    return m


@dataclass(frozen=True)
class AugmentConfig:
    snr_offset_db: tuple[float, float] = (-5.0, 5.0)
    gain_db: tuple[float, float] = (-10.0, 6.0)
    clean_prob: float = 0.1
    peak: float = 0.99


def augment(
    clean: np.ndarray, noisy: np.ndarray, rng: np.random.Generator, cfg: AugmentConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Remix the recorded noise at a shifted SNR, then apply one random gain to both signals.

    Returns (noisy, clean). With probability clean_prob the input is clean speech, which the
    model has to leave alone.
    """
    if rng.random() < cfg.clean_prob:
        noisy = clean.copy()
    else:
        offset = rng.uniform(*cfg.snr_offset_db)
        noisy = clean + (noisy - clean) * 10 ** (-offset / 20)
    gain = 10 ** (rng.uniform(*cfg.gain_db) / 20)
    clean, noisy = clean * gain, noisy * gain
    peak = max(np.abs(noisy).max(), np.abs(clean).max())
    if peak > cfg.peak:
        clean, noisy = clean * (cfg.peak / peak), noisy * (cfg.peak / peak)
    return noisy.astype(np.float32), clean.astype(np.float32)


def read_crop(
    path_clean: Path, path_noisy: Path, frames: int, crop: int, rng: np.random.Generator | None
) -> tuple[np.ndarray, np.ndarray]:
    """Aligned fixed-length crops. Short files are tiled; rng=None takes the start of the file."""
    if frames >= crop:
        start = int(rng.integers(0, frames - crop + 1)) if rng is not None else 0
        n = crop
    else:
        start, n = 0, frames
    clean, _ = sf.read(path_clean, start=start, frames=n, dtype="float32")
    noisy, _ = sf.read(path_noisy, start=start, frames=n, dtype="float32")
    if n < crop:
        off = int(rng.integers(0, n)) if rng is not None else 0
        reps = -(-(crop + off) // n)
        clean = np.tile(clean, reps)[off : off + crop]
        noisy = np.tile(noisy, reps)[off : off + crop]
    return clean, noisy


class TrainDataset(Dataset):
    """Random 3 s crops with remix augmentation.

    Index n_entries * epoch + i is utterance i in that epoch, so an example depends only on
    (seed, index) and data loader workers can stay alive across epochs.
    """

    def __init__(
        self,
        root: Path,
        entries: list[dict],
        crop: int = CROP,
        seed: int = 0,
        cfg: AugmentConfig = AugmentConfig(),
    ):
        self.root, self.entries, self.crop, self.seed, self.cfg = root, entries, crop, seed, cfg

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        epoch, i = divmod(idx, len(self.entries))
        e = self.entries[i]
        rng = np.random.default_rng([self.seed, epoch, i])
        clean, noisy = read_crop(
            self.root / e["clean"], self.root / e["noisy"], e["frames"], self.crop, rng
        )
        noisy, clean = augment(clean, noisy, rng, self.cfg)
        return torch.from_numpy(noisy), torch.from_numpy(clean)


class EpochStream(Sampler):
    """Endless shuffled indices, epoch after epoch, starting at start_sample for resume."""

    def __init__(self, n: int, seed: int = 0, start_sample: int = 0):
        self.n, self.seed, self.start = n, seed, start_sample

    def __iter__(self):
        epoch, skip = divmod(self.start, self.n)
        while True:
            perm = np.random.default_rng([self.seed, 1_000_003, epoch]).permutation(self.n)
            for i in perm[skip:]:
                yield epoch * self.n + int(i)
            epoch, skip = epoch + 1, 0


class ValDataset(Dataset):
    """Fixed crops from the start of each held-out utterance, no augmentation."""

    def __init__(self, root: Path, entries: list[dict], crop: int = CROP):
        self.root, self.entries, self.crop = root, entries, crop

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        e = self.entries[i]
        clean, noisy = read_crop(
            self.root / e["clean"], self.root / e["noisy"], e["frames"], self.crop, None
        )
        return torch.from_numpy(noisy), torch.from_numpy(clean)
