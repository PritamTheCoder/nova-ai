// NOVA's face, one of two looks the presenter picks:
//  - "human": a Ready Player Me avatar (CC BY-NC 4.0, from the TalkingHead repo) rendered by
//    TalkingHead/three.js. HeadAudio finds visemes in the audio being played, and the jaw also
//    follows its loudness so the mouth always moves visibly at stage distance.
//  - "capybara": the illustrated capybara animated by a WebGL shader (avatar-capybara.js).
// Either falls back to the original SVG character if WebGL or an asset fails.
// Expressions reflect NOVA's own state only.

import { mountCapybaraAvatar } from "./avatar-capybara.js";
import { mountSvgAvatar } from "./avatar-svg.js";
import { createDelayLine, createLoudnessNormalizer, visualDelayMs } from "./lipsync.js";

export const AVATAR_KINDS = Object.freeze(["human", "capybara"]);
const HUMAN_MODEL_URL = "/avatar/brunette.glb";
const LOAD_TIMEOUT_MS = 20000;
const LIP_SYNC_DELAY_SECONDS = 0.08; // HeadAudio analysis lags the audio by 50–100 ms
const JAW_FROM_LEVEL = 0.6; // jawOpen at full loudness, added under the detected visemes
const VISEME_MAX = 0.5; // shapes stay under the jaw: at 0.9 they held the mouth open
const VISEME_FULL_AT = 0.25; // shapes reach full strength at this share of peak loudness
const DIMMED_STATES = new Set(["ERROR", "RECONNECTING"]);
const MOOD_HOLD_MS = 6000;
// NOVA's expression vocabulary (backend/providers/base.py) → TalkingHead moods and animations.
// face: an animated facial expression; gesture: a hand pose or a head move ("yes", "no", "👋").
const HUMAN_EMOTIONS = Object.freeze({
  neutral: { mood: "neutral" },
  happy: { mood: "happy", face: "😊" },
  laughing: { mood: "happy", face: "😂" },
  thinking: { mood: "neutral", face: "🤔" },
  surprised: { mood: "neutral", face: "😳" },
  concerned: { mood: "sad", face: "😔" },
  excited: { mood: "happy", face: "🤩" },
});
const HUMAN_GESTURES = Object.freeze({
  nod: "yes",
  shake_head: "no",
  wave: "👋",
  thumbs_up: "thumbup",
  shrug: "shrug",
  namaste: "namaste",
  point: "index",
  open_hands: "side",
});

function withTimeout(promise, ms, what) {
  return Promise.race([
    promise,
    new Promise((_, reject) => setTimeout(() => reject(new Error(`${what} timed out`)), ms)),
  ]);
}

async function mountHumanAvatar(container) {
  const [{ TalkingHead }, { HeadAudio }] = await Promise.all([
    import("talkinghead"),
    import("/vendor/headaudio/headaudio.min.mjs"),
  ]);
  container.classList.add("is-3d");
  const head = new TalkingHead(container, {
    lipsyncModules: [],
    cameraView: "upper",
    cameraDistance: -0.6,
    cameraY: 0.1,
    cameraRotateEnable: false,
    modelFPS: 60,
    modelPixelRatio: Math.min(window.devicePixelRatio, 2),
    lightAmbientIntensity: 1.2,
    lightDirectIntensity: 18,
    lightDirectColor: 0xffe8d6,
    lightSpotIntensity: 8,
    lightSpotColor: 0x6f8cff,
    avatarIdleEyeContact: 0.4,
    avatarSpeakingEyeContact: 0.7,
  });
  try {
    await withTimeout(
      head.showAvatar({ url: HUMAN_MODEL_URL, body: "F", avatarMood: "neutral", lipsyncLang: "en" }),
      LOAD_TIMEOUT_MS,
      "Avatar model",
    );
  } catch (error) {
    head.dispose();
    throw error;
  }
  const isReducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (isReducedMotion) head.opt.modelMovementFactor = 0.3;

  let headaudio = null;
  let moodTimer = 0;
  let lastSpeechEndedAt = 0;
  let jaw = 0;
  let audioContext = null;

  return {
    kind: "human",
    head,
    setState(state) {
      container.dataset.state = state;
      container.classList.toggle("is-dimmed", DIMMED_STATES.has(state));
      head.isSpeaking = state === "SPEAKING";
      if (state === "LISTENING" || state === "INTERRUPTED") head.lookAtCamera(800);
      if (state === "SPEAKING") head.lookAtCamera(500); // not still looking up from PROCESSING
      if (state === "PROCESSING") head.lookAt(window.innerWidth * 0.38, window.innerHeight * 0.22, 900);
    },
    setMouthLevel() {}, // the jaw follows the delayed (heard) signal in attachAudio instead
    express(emotion, gesture) {
      const look = HUMAN_EMOTIONS[emotion] ?? HUMAN_EMOTIONS.neutral;
      const move = HUMAN_GESTURES[gesture];
      head.setMood(look.mood);
      clearTimeout(moodTimer);
      if (look.mood !== "neutral") moodTimer = setTimeout(() => head.setMood("neutral"), MOOD_HOLD_MS);
      // a head move is itself a face animation and would replace the face, so it wins
      const isHeadMove = Boolean(move && head.animEmojis[move]);
      if (look.face && !isHeadMove) head.playGesture(look.face, 2.5);
      if (move && !isReducedMotion) head.playGesture(move, 2.5, false, 800);
    },
    lookAt(x, y) {
      head.lookAt(x, y, 600);
    },
    // Called once the player exists: analyse exactly what is being played.
    async attachAudio(context, source) {
      await context.audioWorklet.addModule("/vendor/headaudio/headworklet.min.mjs");
      headaudio = new HeadAudio(context, {
        visemeMaxs: Array(15).fill(VISEME_MAX),
        parameterData: { vadGateActiveDb: -40, vadGateInactiveDb: -60 },
      });
      await headaudio.loadModel("/vendor/headaudio/model-en-mixed.bin");
      // Visemes and jaw are queued and shown when the room actually hears the audio.
      const visemes = {};
      headaudio.onvalue = (key, value) => {
        visemes[key] = value;
      };
      headaudio.onended = () => {
        lastSpeechEndedAt = performance.now();
      };
      headaudio.onstarted = () => {
        if (performance.now() - lastSpeechEndedAt > 400 && !isReducedMotion) {
          head.lookAtCamera(500);
          head.speakWithHands();
        }
      };
      // The audio itself is delayed so HeadAudio's 50–100 ms analysis lag is hidden; the jaw
      // reads the signal after that delay, then both wait out the device's output latency.
      const delay = new DelayNode(context, { delayTime: LIP_SYNC_DELAY_SECONDS });
      const heard = new AnalyserNode(context, { fftSize: 512 });
      const samples = new Float32Array(heard.fftSize);
      source.disconnect();
      source.connect(delay).connect(context.destination);
      delay.connect(heard);
      source.connect(headaudio);
      audioContext = context;
      const loudness = createLoudnessNormalizer();
      const pending = createDelayLine();
      head.opt.update = (dt) => {
        headaudio.update(dt);
        heard.getFloatTimeDomainData(samples);
        const rms = Math.sqrt(samples.reduce((sum, value) => sum + value * value, 0) / samples.length);
        pending.push({ open: loudness(rms), visemes: { ...visemes } });
        const due = pending.read(visualDelayMs(context));
        if (!due) return;
        const target = due.open * JAW_FROM_LEVEL;
        jaw += (target - jaw) * (target > jaw ? 0.6 : 0.5); // quick open, quick close between syllables
        Object.assign(head.mtAvatar.jawOpen, { realtime: jaw, needsUpdate: true });
        // shapes only where there is sound: HeadAudio's shapes linger into pauses on their own
        const gate = Math.min(1, due.open / VISEME_FULL_AT);
        for (const [key, value] of Object.entries(due.visemes)) {
          Object.assign(head.mtAvatar[key], { realtime: value * gate, needsUpdate: true });
        }
      };
    },
    mouthOpen: () => head.mtAvatar.jawOpen.value ?? 0, // for diagnostics and tests
    outputDelayMs: () => visualDelayMs(audioContext),
    dispose() {
      clearTimeout(moodTimer);
      headaudio?.disconnect();
      head.dispose();
      container.classList.remove("is-3d");
      container.replaceChildren();
    },
  };
}

async function mountFallback(container) {
  container.classList.remove("is-3d", "is-capybara");
  container.replaceChildren();
  const avatar = await mountSvgAvatar(container);
  return {
    ...avatar,
    kind: "svg",
    async attachAudio(context, source) {
      source.disconnect();
      source.connect(context.destination);
    },
    dispose() {
      container.replaceChildren();
    },
  };
}

export async function mountAvatar(container, kind) {
  try {
    return kind === "capybara"
      ? await mountCapybaraAvatar(container)
      : await mountHumanAvatar(container);
  } catch (error) {
    console.warn(`${kind} avatar unavailable, using the SVG character`, error);
    return mountFallback(container);
  }
}
