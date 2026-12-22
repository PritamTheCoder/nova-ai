// Microphone capture with energy VAD + echo guard, and the streaming player.

// shortcut: energy VAD, not a neural one; upgrade to Silero VAD if rehearsal shows false triggers.
export const VAD = Object.freeze({
  speechRms: 0.02,
  startFrames: 3, // 60 ms above threshold starts speech
  endSilenceMs: 700,
  echoGuardMultiplier: 2.5, // while NOVA talks, only clearly louder speech reaches the server
});
const FRAME_MS = 20;

export async function startMicrophone({ onFrame, onVad, onLevel, isPlaybackActive }) {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
  });
  const context = new AudioContext({ sampleRate: 16000 });
  await context.audioWorklet.addModule("/worklets/capture.js");
  const source = context.createMediaStreamSource(stream);
  const node = new AudioWorkletNode(context, "capture-processor");
  source.connect(node);

  let isMuted = false;
  let isEchoGuardOn = true;
  let isSpeaking = false;
  let loudFrames = 0;
  let silentMs = 0;

  node.port.onmessage = ({ data }) => {
    if (isMuted) return;
    onLevel(data.rms);
    const isGuarded = isEchoGuardOn && isPlaybackActive();
    const threshold = isGuarded ? VAD.speechRms * VAD.echoGuardMultiplier : VAD.speechRms;
    const isLoud = data.rms > threshold;
    if (isLoud) {
      loudFrames += 1;
      silentMs = 0;
      if (!isSpeaking && loudFrames >= VAD.startFrames) {
        isSpeaking = true;
        onVad(true);
      }
    } else {
      loudFrames = 0;
      silentMs += FRAME_MS;
      if (isSpeaking && silentMs >= VAD.endSilenceMs) {
        isSpeaking = false;
        onVad(false);
      }
    }
    if (!isGuarded || isSpeaking) onFrame(data.pcm);
  };

  return {
    setMuted(value) {
      isMuted = value;
      stream.getAudioTracks().forEach((track) => (track.enabled = !value));
      if (value && isSpeaking) {
        isSpeaking = false;
        onVad(false);
      }
      if (value) onLevel(0);
    },
    setEchoGuard(value) {
      isEchoGuardOn = value;
    },
    stop() {
      stream.getTracks().forEach((track) => track.stop());
      context.close();
    },
  };
}

export async function createPlayer({ onLevel, onDrained }) {
  const context = new AudioContext({ sampleRate: 24000 });
  await context.audioWorklet.addModule("/worklets/playback.js");
  const node = new AudioWorkletNode(context, "playback-processor", { outputChannelCount: [1] });
  node.connect(context.destination);
  let isPlaying = false;
  node.port.onmessage = ({ data }) => {
    if (data.type === "level") onLevel(data.rms);
    else if (data.type === "started") isPlaying = true;
    else if (data.type === "drained") {
      isPlaying = false;
      onDrained();
    }
  };
  return {
    push(buffer) {
      isPlaying = true;
      node.port.postMessage(buffer, [buffer]);
    },
    flush() {
      node.port.postMessage("flush");
    },
    isPlaying: () => isPlaying,
    resume: () => context.resume(),
    context,
    output: node,
  };
}
