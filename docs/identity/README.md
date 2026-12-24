# Identity reel

`reel.svg` is the motion identity of hush: 11 scenes in 27.2 seconds, looping. It is drawn in code
(SVG and CSS, no video, no script), so GitHub plays it inline. `reel.mp4` is the same reel at
1920x1080 and 30 fps for sharing, `reel-2560.mp4` the same again at 2560x1440 for large and Retina
screens, and `poster.png` is its closing frame. With reduced motion turned on, the SVG shows the
closing frame as a still.

Scenes:
1. The `shh` mark types on, with the name `hush`.
2. The mark on paper and on ink.
3. Before and after: a noisy spectrogram above, a clean one below (illustrative texture, not real audio).
4. A waveform cut into 10 ms frames (480 samples), cleaned one at a time with no lookahead.
5. The signal path: microphone, AudioWorklet, WASM engine, speaker.
6. The command line: `cargo build`, `hush-rt clean`, `hush-rt bench`.
7. PESQ, STOI and SI-SDR of the smoke-test model on the 824-utterance test set.
8. Mean compute per frame (119 us) against the 10 ms frame budget.
9. Four principles in big type.
10. Spec sheet.
11. Closing lockup.

Every figure in the reel comes from this repository: `README.md` (signal chain, results table,
speed table, parameter count, weights size, commands), `web/src/tokens.css` (palette and
spectrogram ramp), `web/src/mic.ts` and `web/src/worklet.ts` (the signal path), and
`crates/hush-wasm/src/lib.rs`. The metrics are from the smoke-test model, not the full run.
The bar in scene 8 is 119 us of 10 ms, computed from those two numbers.

Type is Geist Mono (SIL Open Font License 1.1), converted to outlines.
