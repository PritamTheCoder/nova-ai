// Shared lip-sync timing and loudness handling for every avatar.
//
// Timing: the browser analyses audio when it leaves the audio graph, but the room hears it
// `baseLatency + outputLatency` later (Bluetooth ≈ 150–300 ms, HDMI/projectors vary). Mouth values
// are therefore queued and shown after that delay, re-read every frame so a device change is
// picked up. `lipOffsetMs` (Diagnostics) corrects devices that misreport their latency.
//
// Loudness: a fixed gain pins the mouth open on loud voices. Openness is measured against the
// recent peak instead, so syllables stay visible at any volume.

const OFFSET_STORAGE_KEY = "nova.lipOffsetMs";
const PEAK_DECAY_SECONDS = 1.5;
const MIN_PEAK = 0.05;
const SILENCE_FLOOR = 0.012;
const MAX_QUEUE = 2000;

// A slightly late mouth goes unnoticed; an early one does not. Bluetooth often adds more delay than
// the browser reports, so until the presenter calibrates, show the mouth 30 ms later.
const DEFAULT_OFFSET_MS = 30;

export function lipOffsetMs() {
  const stored = localStorage.getItem(OFFSET_STORAGE_KEY);
  const value = stored === null ? DEFAULT_OFFSET_MS : Number(stored);
  return Number.isFinite(value) ? value : DEFAULT_OFFSET_MS;
}

export function setLipOffsetMs(value) {
  localStorage.setItem(OFFSET_STORAGE_KEY, String(Math.round(value)));
}

export function audioOutputDelayMs(context) {
  if (!context) return 0;
  return ((context.baseLatency ?? 0) + (context.outputLatency ?? 0)) * 1000;
}

export function visualDelayMs(context) {
  return Math.max(0, audioOutputDelayMs(context) + lipOffsetMs());
}

// Values pushed now are released after the current visual delay.
export function createDelayLine() {
  const queue = [];
  let released = 0;
  return {
    push(value) {
      queue.push([performance.now(), value]);
      if (queue.length > MAX_QUEUE) queue.shift();
    },
    read(delayMs) {
      const due = performance.now() - delayMs;
      while (queue.length > 0 && queue[0][0] <= due) released = queue.shift()[1];
      return released;
    },
    clear() {
      queue.length = 0;
      released = 0;
    },
  };
}

// rms → openness in [0, 1] relative to the loudest recent speech.
export function createLoudnessNormalizer() {
  let peak = MIN_PEAK;
  let last = performance.now();
  return (rms) => {
    const now = performance.now();
    peak = Math.max(rms, MIN_PEAK, peak * Math.exp(-(now - last) / 1000 / PEAK_DECAY_SECONDS));
    last = now;
    return Math.min(1, Math.max(0, (rms - SILENCE_FLOOR) / (peak * 0.9 - SILENCE_FLOOR)));
  };
}
