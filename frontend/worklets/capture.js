// Microphone → 20 ms PCM16 frames at the context rate (16 kHz) plus their RMS level.
const FRAME_SAMPLES = 320;

class CaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buffer = new Float32Array(FRAME_SAMPLES);
    this.filled = 0;
  }

  process(inputs) {
    const channel = inputs[0] && inputs[0][0];
    if (!channel) return true;
    for (let i = 0; i < channel.length; i++) {
      this.buffer[this.filled++] = channel[i];
      if (this.filled === FRAME_SAMPLES) this.emit();
    }
    return true;
  }

  emit() {
    const pcm = new Int16Array(FRAME_SAMPLES);
    let sumOfSquares = 0;
    for (let i = 0; i < FRAME_SAMPLES; i++) {
      const sample = Math.max(-1, Math.min(1, this.buffer[i]));
      sumOfSquares += sample * sample;
      pcm[i] = sample < 0 ? sample * 0x8000 : sample * 0x7fff;
    }
    this.port.postMessage({ pcm: pcm.buffer, rms: Math.sqrt(sumOfSquares / FRAME_SAMPLES) }, [pcm.buffer]);
    this.filled = 0;
  }
}

registerProcessor("capture-processor", CaptureProcessor);
