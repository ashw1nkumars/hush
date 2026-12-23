"""Weight export for the Rust engine. The binary layout is documented in docs/weights-format.md."""

import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import torch

from hush import HOP, WIN, dsp
from hush.model import DF_ORDER

MAGIC = b"HUSHW001"


def write_weights(tensors: dict[str, torch.Tensor], path: Path) -> list[dict]:
    """Write tensors in dict order. Returns the layout (name, shape, element offset)."""
    header = bytearray(MAGIC + struct.pack("<I", len(tensors)))
    layout, offset = [], 0
    for name, t in tensors.items():
        raw = name.encode()
        header += struct.pack("<H", len(raw)) + raw + struct.pack("<B", t.ndim)
        header += b"".join(struct.pack("<I", d) for d in t.shape)
        layout.append({"name": name, "shape": list(t.shape), "offset": offset})
        offset += t.numel()
    header += b"\0" * (-len(header) % 4)
    body = b"".join(
        t.detach().cpu().contiguous().numpy().astype("<f4").tobytes() for t in tensors.values()
    )
    path.write_bytes(bytes(header) + body)
    return layout


def read_weights(path: Path) -> dict[str, np.ndarray]:
    buf = path.read_bytes()
    if buf[:8] != MAGIC:
        raise ValueError("not a hush weight file")
    (n,) = struct.unpack_from("<I", buf, 8)
    pos, meta = 12, []
    for _ in range(n):
        (name_len,) = struct.unpack_from("<H", buf, pos)
        name = buf[pos + 2 : pos + 2 + name_len].decode()
        pos += 2 + name_len
        ndim = buf[pos]
        shape = struct.unpack_from(f"<{ndim}I", buf, pos + 1)
        pos += 1 + 4 * ndim
        meta.append((name, shape))
    pos += -pos % 4
    out = {}
    for name, shape in meta:
        count = int(np.prod(shape))
        out[name] = np.frombuffer(buf, "<f4", count, pos).reshape(shape)
        pos += 4 * count
    return out


def export_model(model, out_dir: Path, label: str = "", train: dict | None = None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    layout = write_weights(dict(model.state_dict()), out_dir / "weights.bin")
    manifest = {
        "format": "hushw1",
        "file": "weights.bin",
        "sha256": hashlib.sha256((out_dir / "weights.bin").read_bytes()).hexdigest(),
        "parameters": model.n_params(),
        "model": model.cfg.to_dict(),
        "dsp": {
            "window": WIN,
            "hop": HOP,
            "erb_bands": dsp.N_ERB,
            "df_bins": dsp.N_DF,
            "df_order": DF_ORDER,
        },
        "label": label,
        "train": train or {},
        "tensors": layout,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return out_dir
