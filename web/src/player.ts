// A/B playback of the original and the cleaned file, started together so a switch is seamless.

export type Side = "a" | "b";

export class Player {
  private sources: AudioBufferSourceNode[] = [];
  private gains: GainNode[] = [];
  private startedAt = 0;
  private offset = 0;
  playing = false;
  side: Side = "b";
  onEnded: (() => void) | null = null;

  constructor(
    private ctx: AudioContext,
    private original: AudioBuffer,
    private cleaned: AudioBuffer,
  ) {}

  get duration(): number {
    return this.original.duration;
  }

  position(): number {
    if (!this.playing) return this.offset;
    return Math.min(this.duration, this.offset + this.ctx.currentTime - this.startedAt);
  }

  async play(): Promise<void> {
    if (this.playing) return;
    await this.ctx.resume();
    if (this.offset >= this.duration) this.offset = 0;
    const when = this.ctx.currentTime + 0.02;
    this.gains = [this.original, this.cleaned].map((buf, i) => {
      const gain = this.ctx.createGain();
      gain.gain.value = (i === 0) === (this.side === "a") ? 1 : 0;
      gain.connect(this.ctx.destination);
      const src = this.ctx.createBufferSource();
      src.buffer = buf;
      src.connect(gain);
      src.start(when, this.offset);
      this.sources.push(src);
      return gain;
    });
    this.sources[0]?.addEventListener("ended", () => {
      if (this.playing && this.position() >= this.duration - 0.05) {
        this.stopSources();
        this.playing = false;
        this.offset = this.duration;
        this.onEnded?.();
      }
    });
    this.startedAt = when;
    this.playing = true;
  }

  pause(): void {
    if (!this.playing) return;
    this.offset = this.position();
    this.stopSources();
    this.playing = false;
  }

  seek(seconds: number): void {
    const wasPlaying = this.playing;
    this.pause();
    this.offset = Math.max(0, Math.min(this.duration, seconds));
    if (wasPlaying) void this.play();
  }

  setSide(side: Side): void {
    this.side = side;
    const t = this.ctx.currentTime;
    this.gains.forEach((g, i) => {
      g.gain.cancelScheduledValues(t);
      g.gain.setTargetAtTime((i === 0) === (side === "a") ? 1 : 0, t, 0.004);
    });
  }

  private stopSources(): void {
    for (const s of this.sources) {
      try {
        s.stop();
      } catch {
        // already stopped
      }
      s.disconnect();
    }
    this.gains.forEach((g) => g.disconnect());
    this.sources = [];
    this.gains = [];
  }

  dispose(): void {
    this.pause();
  }
}
