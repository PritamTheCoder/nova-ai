// NOVA's 24 kHz PCM16 chunks → speakers. Reports the RMS of exactly what is being output,
// so lip sync follows the audible sound, plus "drained" when the queue runs dry.
// Levels are aggregated over 384 samples (16 ms, ≈ 60 per second) instead of every 128-sample
// block, so the main thread is not woken 188 times a second; start/drain/flush stay immediate.
const LEVEL_SAMPLES = 384;

class PlaybackProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.queue = [];
    this.offset = 0;
    this.isPlaying = false;
    this.levelSumOfSquares = 0;
    this.levelSamples = 0;
    this.port.onmessage = (event) => {
      if (event.data === "flush") {
        this.queue = [];
        this.offset = 0;
        this.levelSumOfSquares = 0;
        this.levelSamples = 0;
        this.port.postMessage({ type: "level", rms: 0 });
        if (this.isPlaying) {
          this.isPlaying = false;
          this.port.postMessage({ type: "drained" });
        }
        return;
      }
      this.queue.push(new Int16Array(event.data));
    };
  }

  process(_inputs, outputs) {
    const output = outputs[0][0];
    let written = 0;
    let sumOfSquares = 0;
    while (written < output.length && this.queue.length > 0) {
      const chunk = this.queue[0];
      const count = Math.min(output.length - written, chunk.length - this.offset);
      for (let i = 0; i < count; i++) {
        const sample = chunk[this.offset + i] / 0x8000;
        output[written + i] = sample;
        sumOfSquares += sample * sample;
      }
      written += count;
      this.offset += count;
      if (this.offset >= chunk.length) {
        this.queue.shift();
        this.offset = 0;
      }
    }
    output.fill(0, written);
    if (written > 0 && !this.isPlaying) {
      this.isPlaying = true;
      this.port.postMessage({ type: "started" });
    }
    if (this.isPlaying) {
      this.levelSumOfSquares += sumOfSquares;
      this.levelSamples += output.length;
      if (this.levelSamples >= LEVEL_SAMPLES) {
        this.port.postMessage({ type: "level", rms: Math.sqrt(this.levelSumOfSquares / this.levelSamples) });
        this.levelSumOfSquares = 0;
        this.levelSamples = 0;
      }
      if (this.queue.length === 0) {
        this.isPlaying = false;
        this.levelSumOfSquares = 0;
        this.levelSamples = 0;
        this.port.postMessage({ type: "level", rms: 0 });
        this.port.postMessage({ type: "drained" });
      }
    }
    return true;
  }
}

registerProcessor("playback-processor", PlaybackProcessor);
