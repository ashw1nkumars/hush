# hush

Real-time speech noise suppression trained from scratch on a laptop, running live on your
microphone in the browser.

Status: under construction. A small causal network works on 10 ms frames of 48 kHz audio and
runs through a hand-written Rust inference engine (native CLI and WebAssembly).

Data: the noisy speech database of Valentini-Botinhao et al., University of Edinburgh
DataShare, licensed CC BY 4.0.

License: MIT.

## Web app

![hush in the browser](docs/img/mic-desktop.png)

```
cd web
npm ci
npm run dev        # http://localhost:5183, builds the wasm engine first (needs the wasm32 target)
```

The microphone tab runs the denoiser in an AudioWorklet on your live input with a before and after
spectrogram. The file tab cleans a WAV, MP3 or M4A in a Worker and lets you switch between the
original and the cleaned version. The model in `web/public/model/` is a smoke-test model, not fully
trained.
