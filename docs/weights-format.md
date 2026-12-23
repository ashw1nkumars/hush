# Weight file format (hushw1)

`weights.bin` is little endian and has three parts.

1. Magic: the 8 bytes `HUSHW001`.
2. Header: `u32 n_tensors`, then for each tensor `u16 name_len`, the UTF-8 name, `u8 ndim` and
   `ndim` times `u32 dim`.
3. Padding with zero bytes to a multiple of 4, then the data: every tensor as row-major `f32`,
   one after the other in header order.

Tensor names are the PyTorch state dict names (`enc.0.weight`, `gru.weight_ih_l0`, ...). The
loader derives the model size from the shapes, so the file needs no separate config.
`manifest.json` repeats the layout (names, shapes, element offsets), the model config, a SHA-256
of `weights.bin` and a human readable label (for example that the model is a smoke-test model).
