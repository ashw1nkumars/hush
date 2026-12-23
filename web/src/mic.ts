import { SAMPLE_RATE } from "./engine";
import type { StreamStats } from "./streamer";
import workletUrl from "./worklet.ts?worker&url";

export interface MicHandlers {
  onRows(rows: Uint8Array, hops: number): void;
  onStats(stats: StreamStats, totalLatencyMs: number): void;
}

export interface MicInfo {
  browserProcessingOff: boolean;
}

export class MicSession {
  private ctx: AudioContext | null = null;
  private node: AudioWorkletNode | null = null;
  private stream: MediaStream | null = null;
  private prefillMs = 0;

  constructor(
    private module: WebAssembly.Module,
    private weights: ArrayBuffer,
    private handlers: MicHandlers,
  ) {}

  get running(): boolean {
    return this.ctx !== null;
  }

  async start(stage2: boolean): Promise<MicInfo> {
    const ctx = new AudioContext({ sampleRate: SAMPLE_RATE, latencyHint: "interactive" });
    this.ctx = ctx;
    try {
      if (ctx.sampleRate !== SAMPLE_RATE) {
        throw new Error(`this browser runs audio at ${ctx.sampleRate} Hz; hush needs ${SAMPLE_RATE} Hz`);
      }
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 },
      });
      await ctx.audioWorklet.addModule(workletUrl);
      const node = new AudioWorkletNode(ctx, "hush", {
        numberOfInputs: 1,
        numberOfOutputs: 1,
        outputChannelCount: [1],
        processorOptions: { module: this.module, weights: this.weights.slice(0), stage2 },
      });
      this.node = node;
      await new Promise<void>((resolve, reject) => {
        node.port.onmessage = (ev: MessageEvent) => {
          const m = ev.data as { type: string; message?: string };
          if (m.type === "ready") resolve();
          else if (m.type === "error") reject(new Error(m.message ?? "worklet failed"));
        };
      });
      node.port.onmessage = (ev: MessageEvent) => this.onMessage(ev.data as Record<string, unknown>);
      this.prefillMs = (448 / SAMPLE_RATE) * 1000;
      ctx.createMediaStreamSource(this.stream).connect(node);
      node.connect(ctx.destination);
      await ctx.resume();
      const s = this.stream.getAudioTracks()[0]?.getSettings();
      return {
        browserProcessingOff: s?.echoCancellation === false && s?.noiseSuppression === false && s?.autoGainControl === false,
      };
    } catch (e) {
      this.stop();
      throw e;
    }
  }

  private onMessage(m: Record<string, unknown>): void {
    if (m.type === "rows") {
      const buf = m.buf as ArrayBuffer;
      this.handlers.onRows(new Uint8Array(buf), m.hops as number);
      this.node?.port.postMessage({ type: "recycle", buf }, [buf]);
    } else if (m.type === "stats") {
      const ctx = this.ctx;
      const device = ctx ? (ctx.baseLatency || 0) + (ctx.outputLatency || 0) : 0;
      const total = 20 + this.prefillMs + device * 1000;
      this.handlers.onStats(m as unknown as StreamStats, total);
    }
  }

  setWet(on: boolean): void {
    this.node?.port.postMessage({ type: "wet", wet: on });
  }

  setStage2(on: boolean): void {
    this.node?.port.postMessage({ type: "stage2", on });
  }

  stop(): void {
    this.node?.disconnect();
    this.stream?.getTracks().forEach((t) => t.stop());
    void this.ctx?.close();
    this.node = null;
    this.stream = null;
    this.ctx = null;
  }
}
