import "@fontsource-variable/geist-mono";
import "@fontsource-variable/geist";
import "./tokens.css";
import "./style.css";

import { benchmarkEngine, type FrameCost } from "./benchmark";
import { HOP, HushEngine, SAMPLE_RATE, compileEngine } from "./engine";
import { MicSession } from "./mic";
import { paletteFromTokens } from "./palette";
import { describeModel, type Manifest } from "./modelinfo";
import { Player } from "./player";
import { Waterfall, axisTicks } from "./waterfall";
import { encodeWav, mixToMono } from "./wav";

const MAX_FILE_SECONDS = 600;
const COLUMNS = 480;
const FRAMES_PER_SECOND = SAMPLE_RATE / HOP;

function $<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`missing element #${id}`);
  return el as T;
}

const els = {
  status: $("status"),
  model: $("model-label"),
  engine: $("foot-engine"),
  tabMic: $<HTMLButtonElement>("tab-mic"),
  tabFile: $<HTMLButtonElement>("tab-file"),
  panelMic: $("panel-mic"),
  panelFile: $("panel-file"),
  micToggle: $<HTMLButtonElement>("mic-toggle"),
  wetToggle: $<HTMLButtonElement>("wet-toggle"),
  wetState: $("wet-state"),
  stage2: $<HTMLButtonElement>("stage2-toggle"),
  refresh: $<HTMLButtonElement>("refresh"),
  span: $("span-label"),
  drop: $("drop"),
  dropMain: $("drop-main"),
  fileInput: $<HTMLInputElement>("file-input"),
  player: $("player"),
  play: $<HTMLButtonElement>("play"),
  sideA: $<HTMLButtonElement>("side-a"),
  sideB: $<HTMLButtonElement>("side-b"),
  download: $<HTMLButtonElement>("download"),
  scrub: $<HTMLInputElement>("scrub"),
  fileInfo: $("file-info"),
  rAlgo: $("r-algo"),
  rTotal: $("r-total"),
  rFrame: $("r-frame"),
  rCpu: $("r-cpu"),
  emptyIn: $("empty-in"),
  emptyOut: $("empty-out"),
};

const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
const lut = paletteFromTokens(getComputedStyle(document.documentElement));
const wfIn = new Waterfall($<HTMLCanvasElement>("wf-in"), lut, 128, COLUMNS);
const wfOut = new Waterfall($<HTMLCanvasElement>("wf-out"), lut, 128, COLUMNS);
els.span.textContent = `last ${(COLUMNS / FRAMES_PER_SECOND).toFixed(1)} s`;

type Mode = "mic" | "file";
const state = {
  mode: "mic" as Mode,
  wet: true,
  stage2: true,
  simd: false,
  module: null as WebAssembly.Module | null,
  weights: null as ArrayBuffer | null,
  mic: null as MicSession | null,
  micStarting: false,
  player: null as Player | null,
  fileCtx: null as AudioContext | null,
  rowsIn: null as Uint8Array | null,
  rowsOut: null as Uint8Array | null,
  rows: 128,
  lastFrame: -1,
  fileName: "",
  cleaned: null as Float32Array<ArrayBuffer> | null,
  scrubbing: false,
};

function say(text: string, kind: "info" | "error" = "info"): void {
  els.status.textContent = text;
  els.status.dataset.kind = kind;
}

function setCost(cost: FrameCost | null): void {
  els.rFrame.textContent = cost ? `${cost.meanUs.toFixed(0)} \u00b5s` : "-";
  els.rFrame.title = cost ? `mean of ${cost.frames} frames, p99 ${cost.p99Us.toFixed(0)} \u00b5s, measured on the main thread` : "";
  els.rCpu.textContent = cost ? `${((cost.meanUs / 10000) * 100).toFixed(1)} %` : "-";
}

function setTotalLatency(ms: number | null): void {
  els.rTotal.textContent = ms === null ? "-" : `${ms.toFixed(0)} ms`;
}

function showEmpty(hidden: boolean): void {
  els.emptyIn.dataset.hidden = String(hidden);
  els.emptyOut.dataset.hidden = String(hidden);
}

function setEmptyText(): void {
  const text = state.mode === "mic" ? "start the microphone to see live spectra" : "choose a file to see its spectrogram";
  els.emptyIn.textContent = text;
  els.emptyOut.textContent = text;
}

function clearWaterfalls(): void {
  wfIn.clear();
  wfOut.clear();
  showEmpty(false);
}

function flushWaterfalls(): void {
  if (wfIn.pending() + wfOut.pending() === 0) return;
  wfIn.flush();
  wfOut.flush();
  showEmpty(true);
}

// ---- animation loop: capped at the display rate, paused while the tab is hidden ----

let raf = 0;
function frame(): void {
  raf = 0;
  if (document.hidden) return;
  if (state.mode === "file") syncFile();
  if (!reducedMotion.matches) flushWaterfalls();
  if (state.mode === "file" && state.player) updateScrub();
  if (loopWanted()) raf = requestAnimationFrame(frame);
}

function loopWanted(): boolean {
  return (state.mode === "mic" && state.mic?.running === true) || (state.mode === "file" && state.player?.playing === true);
}

function kick(): void {
  if (!raf && !document.hidden) raf = requestAnimationFrame(frame);
}

document.addEventListener("visibilitychange", () => {
  if (document.hidden && raf) {
    cancelAnimationFrame(raf);
    raf = 0;
  } else kick();
});

function applyMotionPreference(): void {
  els.refresh.hidden = !reducedMotion.matches;
}
reducedMotion.addEventListener("change", applyMotionPreference);
applyMotionPreference();
els.refresh.addEventListener("click", () => {
  if (state.mode === "file") syncFile();
  flushWaterfalls();
});

// ---- boot: model, engine, axis ----

function renderAxis(edges: Uint32Array): void {
  const ticks = axisTicks(edges, [1000, 2000, 4000, 8000, 16000]);
  for (const id of ["axis-in", "axis-out"]) {
    const host = $(id);
    host.replaceChildren(
      ...ticks.map((t) => {
        const span = document.createElement("span");
        span.className = "wf-tick";
        span.textContent = t.label;
        span.style.bottom = `${(t.fromBottom * 100).toFixed(2)}%`;
        return span;
      }),
    );
  }
}

async function boot(): Promise<void> {
  const base = import.meta.env.BASE_URL;
  try {
    const [engine, weightsRes, manifestRes] = await Promise.all([
      compileEngine(base),
      fetch(`${base}model/weights.bin`),
      fetch(`${base}model/manifest.json`),
    ]);
    if (!weightsRes.ok) throw new Error(`model weights not found (${weightsRes.status})`);
    state.module = engine.module;
    state.simd = engine.simd;
    state.weights = await weightsRes.arrayBuffer();
    const manifest = manifestRes.ok ? ((await manifestRes.json()) as Manifest) : {};
    els.model.textContent = describeModel(manifest);
    const probe = new HushEngine(state.module, state.weights);
    renderAxis(probe.edges);
    probe.destroy();
    els.engine.textContent = `engine: wasm ${state.simd ? "simd" : "scalar"}${manifest.parameters ? `, ${(manifest.parameters / 1e6).toFixed(2)} M parameters` : ""}`;
    els.micToggle.disabled = false;
    say("ready. start the microphone or open the file tab.");
    setTimeout(() => {
      if (state.module && state.weights) setCost(benchmarkEngine(state.module, state.weights));
    }, 50);
  } catch (e) {
    els.model.textContent = "model failed to load";
    els.engine.textContent = "engine: unavailable";
    say(`could not load the engine or model: ${String(e)}`, "error");
  }
}

// ---- mode switching ----

function setMode(mode: Mode): void {
  if (mode === state.mode) return;
  stopMic();
  state.player?.pause();
  state.mode = mode;
  const mic = mode === "mic";
  els.tabMic.setAttribute("aria-selected", String(mic));
  els.tabFile.setAttribute("aria-selected", String(!mic));
  els.tabMic.tabIndex = mic ? 0 : -1;
  els.tabFile.tabIndex = mic ? -1 : 0;
  els.panelMic.hidden = !mic;
  els.panelFile.hidden = mic;
  clearWaterfalls();
  setEmptyText();
  setTotalLatency(null);
  state.lastFrame = -1;
  if (!mic && state.player) {
    if (state.player.position() > 0) {
      syncFile(true);
      flushWaterfalls();
    } else {
      els.emptyIn.textContent = els.emptyOut.textContent = "press play to scroll the spectrograms";
    }
  }
  say(mic ? "ready. start the microphone." : state.player ? "file loaded." : "choose or drop an audio file.");
}

els.tabMic.addEventListener("click", () => setMode("mic"));
els.tabFile.addEventListener("click", () => setMode("file"));
for (const tab of [els.tabMic, els.tabFile]) {
  tab.addEventListener("keydown", (ev) => {
    if (ev.key === "ArrowRight" || ev.key === "ArrowLeft") {
      const next = tab === els.tabMic ? els.tabFile : els.tabMic;
      next.focus();
      next.click();
    }
  });
}

// ---- microphone ----

function stopMic(): void {
  state.mic?.stop();
  state.mic = null;
  els.micToggle.textContent = "start microphone";
  els.micToggle.dataset.busy = "false";
  els.wetToggle.disabled = true;
  els.stage2.disabled = true;
  flushWaterfalls();
}

function setWet(on: boolean): void {
  state.wet = on;
  els.wetToggle.setAttribute("aria-pressed", String(on));
  els.wetState.textContent = on ? "hush on" : "hush off";
  state.mic?.setWet(on);
}

function setStage2(on: boolean): void {
  state.stage2 = on;
  els.stage2.setAttribute("aria-pressed", String(on));
  els.stage2.textContent = on ? "stage 2 on" : "stage 2 off";
  state.mic?.setStage2(on);
}

async function startMic(): Promise<void> {
  if (!state.module || !state.weights || state.micStarting) return;
  state.micStarting = true;
  els.micToggle.dataset.busy = "true";
  els.micToggle.textContent = "starting";
  say("asking for the microphone");
  const session = new MicSession(state.module, state.weights, {
    onRows(rows, hops) {
      const per = 2 * state.rows;
      for (let h = 0; h < hops; h++) {
        wfIn.push(rows, h * per);
        wfOut.push(rows, h * per + state.rows);
      }
    },
    onStats(stats, totalMs) {
      setTotalLatency(totalMs);
      if (stats.underruns > 0) say(`audio underruns so far: ${stats.underruns}`, "error");
    },
  });
  try {
    const info = await session.start(state.stage2);
    state.mic = session;
    session.setWet(state.wet);
    els.micToggle.textContent = "stop microphone";
    els.wetToggle.disabled = false;
    els.stage2.disabled = false;
    clearWaterfalls();
    say(
      info.browserProcessingOff
        ? "microphone on at 48 kHz."
        : "microphone on at 48 kHz, but the browser may still apply its own processing.",
    );
    kick();
  } catch (e) {
    session.stop();
    const name = e instanceof DOMException ? e.name : "";
    const reasons: Record<string, string> = {
      NotAllowedError: "microphone access was denied. allow it in the browser settings and try again.",
      NotFoundError: "no microphone found.",
      NotReadableError: "the microphone is busy or blocked by another app.",
      NotSupportedError: "this browser cannot open an audio input here. use a recent Chrome, Edge or Firefox over https or localhost.",
    };
    say(reasons[name] ?? `could not start the microphone: ${e instanceof Error ? e.message : String(e)}`, "error");
    els.micToggle.textContent = "start microphone";
  } finally {
    state.micStarting = false;
    els.micToggle.dataset.busy = "false";
  }
}

els.micToggle.addEventListener("click", () => {
  if (state.mic) {
    stopMic();
    setTotalLatency(null);
    say("microphone off.");
  } else void startMic();
});
els.wetToggle.addEventListener("click", () => setWet(!state.wet));
els.stage2.addEventListener("click", () => setStage2(!state.stage2));
document.addEventListener("keydown", (ev) => {
  const t = ev.target as HTMLElement;
  const interactive = t.closest("button, input, a, [role=tab], label");
  if (ev.key === " " && !interactive && state.mode === "mic" && state.mic) {
    ev.preventDefault();
    setWet(!state.wet);
  }
});

// ---- file mode ----

function fileWorkerRun(samples: Float32Array<ArrayBuffer>): Promise<{
  output: Float32Array<ArrayBuffer>;
  rowsIn: Uint8Array;
  rowsOut: Uint8Array;
  rows: number;
  seconds: number;
}> {
  return new Promise((resolve, reject) => {
    const worker = new Worker(new URL("./fileworker.ts", import.meta.url), { type: "module" });
    worker.onmessage = (ev: MessageEvent) => {
      const m = ev.data as Record<string, unknown>;
      if (m.type === "progress") {
        const pct = Math.round((m.fraction as number) * 100);
        els.dropMain.textContent = `cleaning ${pct} %`;
      } else if (m.type === "done") {
        worker.terminate();
        resolve(m as never);
      } else if (m.type === "error") {
        worker.terminate();
        reject(new Error(m.message as string));
      }
    };
    worker.onerror = (e) => {
      worker.terminate();
      reject(new Error(e.message));
    };
    const weights = (state.weights as ArrayBuffer).slice(0);
    worker.postMessage({ module: state.module, weights, samples, stage2: true }, [samples.buffer, weights]);
  });
}

async function loadFile(file: File): Promise<void> {
  if (!state.module || !state.weights) return;
  state.player?.dispose();
  state.player = null;
  els.player.hidden = true;
  els.drop.hidden = false;
  els.dropMain.textContent = "reading file";
  say(`decoding ${file.name}`);
  try {
    state.fileCtx ??= new AudioContext({ sampleRate: SAMPLE_RATE });
    const ctx = state.fileCtx;
    const decoded = await ctx.decodeAudioData(await file.arrayBuffer());
    if (decoded.duration > MAX_FILE_SECONDS) throw new Error(`the file is ${Math.round(decoded.duration)} s long; the limit is ${MAX_FILE_SECONDS} s`);
    const channels = Array.from({ length: decoded.numberOfChannels }, (_, i) => decoded.getChannelData(i));
    const mono = mixToMono(channels);
    const original = ctx.createBuffer(1, mono.length, SAMPLE_RATE);
    original.copyToChannel(mono, 0);
    say(`cleaning ${file.name}`);
    els.dropMain.textContent = "cleaning 0 %";
    const res = await fileWorkerRun(mono.slice());
    const cleanedBuf = ctx.createBuffer(1, res.output.length, SAMPLE_RATE);
    cleanedBuf.copyToChannel(res.output, 0);
    state.cleaned = res.output;
    state.rowsIn = res.rowsIn;
    state.rowsOut = res.rowsOut;
    state.rows = res.rows;
    state.fileName = file.name.replace(/\.[^.]+$/, "");
    state.player = new Player(ctx, original, cleanedBuf);
    state.player.onEnded = () => {
      els.play.textContent = "play";
      els.play.setAttribute("aria-label", "Play");
    };
    els.drop.hidden = true;
    els.player.hidden = false;
    els.dropMain.textContent = "drop a wav, mp3 or m4a here";
    const dur = original.duration;
    els.fileInfo.textContent = `${file.name}: ${dur.toFixed(1)} s cleaned in ${res.seconds.toFixed(2)} s (${(dur / res.seconds).toFixed(0)}x real time, ${state.simd ? "simd" : "scalar"} engine, in a worker)`;
    setSide("b");
    state.lastFrame = -1;
    clearWaterfalls();
    els.emptyIn.textContent = els.emptyOut.textContent = "press play to scroll the spectrograms";
    setTotalLatency(null);
    say("file cleaned. press play and switch between original and cleaned.");
  } catch (e) {
    els.dropMain.textContent = "drop a wav, mp3 or m4a here";
    say(
      e instanceof DOMException && e.name === "EncodingError"
        ? "this browser could not decode that file. try a wav or mp3."
        : `could not process the file: ${e instanceof Error ? e.message : String(e)}`,
      "error",
    );
  }
}

function syncFile(force = false): void {
  const p = state.player;
  if (!p || !state.rowsIn || !state.rowsOut) return;
  const rows = state.rows;
  const total = state.rowsIn.length / rows;
  const now = Math.min(total - 1, Math.floor(p.position() * FRAMES_PER_SECOND));
  if (now === state.lastFrame && !force) return;
  let from = state.lastFrame + 1;
  if (force || now < state.lastFrame || now - from >= COLUMNS) {
    wfIn.clear();
    wfOut.clear();
    from = Math.max(0, now - COLUMNS + 1);
  }
  for (let k = from; k <= now; k++) {
    wfIn.push(state.rowsIn, k * rows);
    wfOut.push(state.rowsOut, k * rows);
  }
  state.lastFrame = now;
}

function updateScrub(): void {
  const p = state.player;
  if (p && !state.scrubbing) setScrub(p.position() / p.duration);
}

function setScrub(fraction: number): void {
  els.scrub.value = String(Math.round(fraction * 1000));
  els.scrub.style.setProperty("--p", `${(fraction * 100).toFixed(2)}%`);
}

function setSide(side: "a" | "b"): void {
  els.sideA.setAttribute("aria-pressed", String(side === "a"));
  els.sideB.setAttribute("aria-pressed", String(side === "b"));
  state.player?.setSide(side);
}

els.sideA.addEventListener("click", () => setSide("a"));
els.sideB.addEventListener("click", () => setSide("b"));
els.play.addEventListener("click", () => {
  const p = state.player;
  if (!p) return;
  if (p.playing) {
    p.pause();
    els.play.textContent = "play";
    els.play.setAttribute("aria-label", "Play");
  } else {
    void p.play().then(() => {
      els.play.textContent = "pause";
      els.play.setAttribute("aria-label", "Pause");
      kick();
    });
  }
});
els.scrub.addEventListener("pointerdown", () => (state.scrubbing = true));
els.scrub.addEventListener("input", () => {
  const p = state.player;
  if (!p) return;
  setScrub(Number(els.scrub.value) / 1000);
  p.seek((Number(els.scrub.value) / 1000) * p.duration);
  syncFile(true);
  flushWaterfalls();
  kick();
});
els.scrub.addEventListener("change", () => (state.scrubbing = false));
els.download.addEventListener("click", () => {
  if (!state.cleaned) return;
  const url = URL.createObjectURL(new Blob([encodeWav(state.cleaned, SAMPLE_RATE)], { type: "audio/wav" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = `${state.fileName || "audio"}-hush.wav`;
  a.click();
  URL.revokeObjectURL(url);
});

els.fileInput.addEventListener("change", () => {
  const f = els.fileInput.files?.[0];
  if (f) void loadFile(f);
  els.fileInput.value = "";
});
for (const btn of document.querySelectorAll<HTMLButtonElement>("[data-sample]")) {
  btn.addEventListener("click", async () => {
    try {
      const res = await fetch(`${import.meta.env.BASE_URL}samples/${btn.dataset.sample}.wav`);
      if (!res.ok) throw new Error(`sample not found (${res.status})`);
      await loadFile(new File([await res.blob()], `${btn.dataset.sample}.wav`, { type: "audio/wav" }));
    } catch (e) {
      say(`could not load the sample: ${e instanceof Error ? e.message : String(e)}`, "error");
    }
  });
}
els.drop.addEventListener("keydown", (ev) => {
  if (ev.key === "Enter" || ev.key === " ") {
    ev.preventDefault();
    els.fileInput.click();
  }
});
for (const type of ["dragenter", "dragover"]) {
  els.drop.addEventListener(type, (ev) => {
    ev.preventDefault();
    els.drop.dataset.over = "true";
  });
}
for (const type of ["dragleave", "drop"]) els.drop.addEventListener(type, () => (els.drop.dataset.over = "false"));
els.drop.addEventListener("drop", (ev) => {
  ev.preventDefault();
  const f = ev.dataTransfer?.files[0];
  if (f) void loadFile(f);
});

setEmptyText();
void boot();
