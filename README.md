# hush

Real-time speech noise suppression, trained from scratch on a laptop and running live on your
microphone in the browser.

<p align="center"><img src="docs/identity/reel.svg" alt="hush identity reel" width="100%"></p>

Identity reel, also as MP4 at [1920x1080](docs/identity/reel.mp4) and [2560x1440](docs/identity/reel-2560.mp4).

A small causal network cleans 10 ms frames of 48 kHz audio. It is trained and evaluated on the
public noisy-VCTK benchmark with PESQ, STOI and SI-SDR, and it runs through an inference engine
written from scratch in Rust: as a native command line tool and as WebAssembly inside an
AudioWorklet, next to a before and after spectrogram you can watch.

![Microphone mode: input spectrogram above, hush output below](docs/img/mic-desktop.png)

![File mode: clean a recording and switch between original and cleaned](docs/img/file-desktop.png)

Status: complete. The model in this repository is the result of the full 4 hour training run on
the laptop (26,372 steps, 1,262,432 parameters). On the 824-utterance noisy-VCTK test set it raises
PESQ-wb from 1.967 to 2.554 and SI-SDR from 8.39 dB to 15.53 dB, with STOI up from 0.921 to 0.928
(see [Results](#results)). Listen to the [before and after samples](#samples).

## The problem

Noise suppression has to be causal and cheap. A call or a live monitor cannot wait for the whole
sentence, and it has to leave room on the CPU for everything else. Offline denoisers can look at
the entire clip, so their numbers say little about a live microphone. hush is built under the
live constraint from the start: no lookahead beyond one window, a fixed per-frame cost, and no
memory allocation in the audio path.

## How it works

### Signal chain

- 48 kHz audio, 960-sample window (20 ms), 480-sample hop (10 ms), periodic sqrt-Hann analysis and
  synthesis windows, so overlap-add reconstructs the input exactly (tested to 1e-5).
- 481 frequency bins, grouped into 32 ERB-spaced bands (at least two bins each).
- Features per frame: the 32 band energies in dB minus a running mean, and the 96 lowest complex
  bins (0 to 4.8 kHz) divided by a running mean magnitude. Both running means are plain averages
  for the first 50 frames and exponential afterwards, so there is no initial value to tune and the
  state is carried from frame to frame.
- The Rust engine has its own FFT (mixed radix 2, 3, 4 and 5, for 960 = 2^6 x 3 x 5); training
  uses PyTorch's FFT. A shared JSON fixture checks that both front ends agree.

### The two stages

```
noisy audio (48 kHz) --480 samples--> STFT (960, sqrt-Hann) --> X, 481 complex bins
                                                                 |
   32 ERB dB - running mean -----------+                         |
   X[0:96] / running magnitude --------+--> 2 linear + ReLU --> GRU x2 (256) --> h
                                                                 |
 stage 1:  h -> 32 gains in [0, 1] -> interpolate to 481 bins -> Y1 = g * X
 stage 2:  h -> 96 x 5 complex taps; the current-frame tap starts from g
                Y2[k] = sum over four past frames and now of c[k][i] * X[t-i][k],  k < 96
 output:   Y2 for bins 0..95, Y1 for bins 96..480 --> inverse STFT --> overlap-add
```

Stage 1 is a band-gain mask, which is cheap and robust but cannot fix phase. Stage 2 is a deep
filter: a complex FIR over the current and four previous noisy frames for every one of the lowest
96 bins, which is where speech harmonics live and where a real-valued gain does the most damage.
Because the filter's current-frame tap starts from the stage 1 gain, stage 2 begins identical to
stage 1 and refines it. Stage 2 can be switched off in the Python model, in `hush-rt` and in the
web page. The two-stage idea (band gains, then multi-frame complex filtering) follows
DeepFilterNet (Schroeter et al., ICASSP 2022).

The network has 1,262,432 parameters (hidden size 256, two GRU layers). Both stages are
supervised during training, stage 1 with weight 0.5, so "stage 1 alone" in the ablation is an
output the network was actually trained for.

### Loss

A multi-resolution STFT loss on magnitudes compressed with power 0.3 (FFT sizes 256, 512, 1024)
plus a mean squared error on the compressed complex spectra. An SI-SDR term is implemented and
weighted zero. The choice is documented in `src/hush/losses.py`.

### Latency budget

| part | time |
|---|---|
| wait for a full 10 ms hop | up to 10 ms |
| window overlap, the output hop is one hop late | 10 ms |
| algorithmic latency, worst case | 20 ms |
| AudioWorklet prefill (448 samples, so the 128-sample quanta never starve the 480-sample hops) | 9.3 ms |
| browser and device buffers (`baseLatency`, `outputLatency`) | device dependent |
| compute per frame, measured | 0.12 to 0.18 ms (see below) |

The page shows the algorithmic latency and an estimate of the total (it cannot see the input
device). Compute is 1 to 2 percent of the 10 ms frame budget.

### Training

- Data: the 28-speaker noisy VCTK training set and the 824-utterance test set (Valentini-Botinhao
  et al., University of Edinburgh DataShare, licence CC BY 4.0, 48 kHz). Speakers p226 and p287
  are held out for validation (a common convention); the other 26 speakers train. Measured on the
  downloaded files: 10,802 training utterances (8.76 h), 770 validation (0.63 h), 824 test (0.58 h).
  Archives are pinned by SHA-256 and verified on every `hush prep`.
- Examples are fixed-length 3 s random crops (fixed shapes keep MPS from recompiling kernels). The
  recorded noise (noisy minus clean) is remixed at a random SNR offset of -5 to +5 dB, a random gain
  of -10 to +6 dB is applied, and 10 percent of crops are clean speech that the model must leave
  alone.
- AdamW, 300-step warmup, cosine decay over the wall-clock budget, gradient clipping, fixed seed.
  Checkpoints every N minutes, best checkpoint by validation loss, resume after interruption.

### The Rust engine

`hush-dsp` (FFT, STFT, ERB, features), `hush-model` (weight loader, GRU and linear layers, the
streaming `Denoiser`), `hush-cli` (`hush-rt`) and `hush-wasm`. `Denoiser::process_frame(&[f32; 480])
-> [f32; 480]` allocates nothing. Weights are a small documented binary format
([docs/weights-format.md](docs/weights-format.md)). The engine reads the model size from the
tensor shapes.

Parity is tested, not assumed: Python generates a fixed random-weight model and a 1 s noisy clip,
and the native Rust engine and both wasm builds must match the Python streaming reference within
1e-4 per sample, for both stages.

## Run it

### In the browser

```
cd web
npm ci
npm run dev        # http://localhost:5183, builds the wasm engine first
```

Needs Node 20 and the `wasm32-unknown-unknown` Rust target. Microphone mode turns the browser's
own echo cancellation, noise suppression and gain control off, so use headphones. File mode cleans
a WAV, MP3 or M4A in a Worker, lets you switch between original and cleaned during playback, and
downloads the result. `web/public/model/` holds the trained model the page loads; the page
describes it from `manifest.json`. In file mode three noisy test recordings load with one click.

### From the command line

```
cargo build --release -p hush-cli
target/release/hush-rt clean in.wav out.wav --weights web/public/model/weights.bin
target/release/hush-rt clean in.wav out.wav --weights ... --bypass-stage2
target/release/hush-rt bench --weights web/public/model/weights.bin
```

Input must be 48 kHz mono; other rates get a clear error.

### Train it yourself

```
uv sync --extra eval
scripts/run_full.sh                  # prep, train 4 h, evaluate, export; safe to rerun
NAME=try HOURS=0.1 LIMIT=200 scripts/run_full.sh      # a smoke run
```

Environment: `NAME` (default `full`), `HOURS` (default 4), `DATA_DIR` (default
`~/projects/hush/data`), `LIMIT` (use only N utterances), `DEVICE` (`mps` or `cpu`). Finished
stages are skipped and an interrupted training run resumes from `runs/$NAME/last.pt`. Output:
`runs/$NAME/results.json` and `runs/$NAME/export/`. To use a trained model in the page, copy
`export/weights.bin` and `export/manifest.json` into `web/public/model/`.

Measured on the MacBook Air M4 (24 GB): the first `hush prep` downloaded 5.3 GB in about 6 minutes
and extracted it in under a minute; a repeat `hush prep` (checksum verification only) takes 3 s;
evaluating all 824 test utterances takes about 36 s. The full run did 26,372 steps in the 4.0 hour
training budget (batch 16 of 3 s crops, MPS), about 1.8 steps per second averaged over the budget,
validation and checkpoints included. The pipeline took 7 h 06 min of wall-clock time because the
laptop slept for about 3 h 08 min (lid closed on battery, 20:27 to 23:35). The training clock only
counts time the machine was awake, so the model got its full 4 hours of training.

## Results

The model was trained once for 4.0 hours on 10,802 training utterances, and the best checkpoint by
validation loss, which was the final step, was evaluated. Validation loss fell from 0.166 at the
first check (step 768) to 0.1421 at the final step. The training loss is logged on augmented
random crops, so it is noisier and not directly comparable to the validation loss; the plot clips
the first few hundred steps above 0.3.

![Training and validation loss against step](docs/img/training-curve.png)

Test set, all 824 utterances. PESQ is wideband on 16 kHz audio, STOI on 16 kHz, SI-SDR at 48 kHz.
The raw numbers and the training configuration are in [results/full.json](results/full.json).

| system | PESQ-wb | STOI | SI-SDR (dB) |
|---|---|---|---|
| noisy input | 1.967 | 0.921 | 8.39 |
| stage 1 only | 2.537 | 0.928 | 15.00 |
| both stages | 2.554 | 0.928 | 15.53 |

Stage 1 (band gains) does most of the work. Adding the deep filter gives a further 0.017 PESQ and
0.53 dB SI-SDR and leaves STOI unchanged to three decimals. This is one training run with one seed,
so the size of the stage 2 gain is not a tested significance claim.

### Samples

Three test-set utterances, chosen by a fixed rule so they are not cherry-picked: among test
utterances shorter than 4 s, rank by input SNR (clean energy over noisy-minus-clean energy) and take
the lowest, the median and the highest. The cleaned files are made with the shipped Rust engine
(`hush-rt clean`, both stages) by `scripts/make_samples.py`. 16-bit mono WAV at 48 kHz.

| input SNR | utterance | noisy | cleaned |
|---|---|---|---|
| -1.35 dB (lowest) | p257_291, 1.7 s | [noisy](docs/samples/lowest-snr-noisy.wav) | [cleaned](docs/samples/lowest-snr-cleaned.wav) |
| 9.28 dB (median) | p257_309, 1.7 s | [noisy](docs/samples/median-snr-noisy.wav) | [cleaned](docs/samples/median-snr-cleaned.wav) |
| 17.09 dB (highest) | p257_364, 3.2 s | [noisy](docs/samples/highest-snr-noisy.wav) | [cleaned](docs/samples/highest-snr-cleaned.wav) |

All three are speaker p257, because the rule picks by SNR alone among the short test utterances.
The noisy recordings are from the noisy VCTK database by Valentini-Botinhao et al., University of
Edinburgh DataShare, CC BY 4.0 (see [Licence and data](#licence-and-data)); the cleaned files are
derived from them.

### Speed and size

Measured on the M4:

| what | measurement |
|---|---|
| native Rust, `hush-rt bench`, full model | mean 119 us per frame, p99 192 us, real-time factor 0.012 |
| native Rust, stage 2 off | mean 100 us per frame, real-time factor 0.010 |
| wasm with SIMD, Node 20, `scripts/bench-wasm.mjs` | mean 178 us per frame, p99 476 us |
| wasm without SIMD, same script | mean 343 us per frame, p99 966 us |
| page benchmark, headless Chromium, main thread | about 120 us per frame |
| PyTorch CPU, batched graph, full run | real-time factor 0.0032 (4 threads) |
| PyTorch CPU, frame-by-frame reference, full run | real-time factor 0.0165 (4 threads) |
| weights file | 5,050,212 bytes |
| wasm binary | 83,351 bytes (SIMD), 82,455 bytes (scalar) |

Timing inside an AudioWorklet is not available (no `performance.now` there), which is why the
page's frame-time readout is a benchmark run on the main thread with the same module.

Published numbers from other systems on this benchmark are in their papers and are not repeated
here, so that nothing in this table mixes measured and cited values.

## Repository layout

```
src/hush/          dsp, data, model, losses, training, evaluation, export, CLI
crates/hush-dsp    FFT, STFT, ERB bands, feature normalization
crates/hush-model  weights, layers, streaming Denoiser
crates/hush-cli    hush-rt: clean and bench
crates/hush-wasm   C-ABI wrapper for WebAssembly
web/               Vite and TypeScript app: worklet, worker, waterfall
fixtures/          small cross-language test fixtures (1.1 MB)
scripts/run_full.sh
```

Checks: `uv run ruff check && uv run ruff format --check && uv run pytest`,
`cargo fmt --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace`,
and in `web/`: `npm run lint && npm run typecheck && npm test && npm run build`. CI runs all three
on every pull request.

## Limitations

- Trained on one benchmark: 26 speakers, English only, a limited set of noise recordings. Expect it to
  generalize worse to other noise types, languages and microphones than to the test set.
- 48 kHz mono only. The page needs an AudioContext at 48 kHz.
- Only the lowest 96 bins (4.8 kHz) get the deep filter; above that stage 1 gains apply.
- The web app was exercised in headless Chromium with a fake microphone. Real-microphone latency,
  Safari and Firefox behaviour are not verified. Passing a compiled WebAssembly module into an
  AudioWorklet works in Chromium; other browsers may differ.
- With speakers instead of headphones the output feeds back into the microphone.
- One training run, one seed. The loss weights, model size and learning rate were chosen once and
  not tuned.
- STOI barely moves (0.921 to 0.928); the gains are mostly in PESQ and SI-SDR.
- PESQ and STOI are proxies. They do not replace listening tests.

## Licence and data

Code: MIT. Data: Valentini-Botinhao, C. et al., "Noisy speech database for training speech
enhancement algorithms and TTS models", University of Edinburgh DataShare, 2017,
https://doi.org/10.7488/ds/2117, CC BY 4.0. The 28-speaker set is described in Valentini-Botinhao
et al., Interspeech 2016. Fonts: Geist and Geist Mono (SIL OFL 1.1) via
`@fontsource-variable`.
