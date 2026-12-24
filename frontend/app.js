// NOVA browser controller: socket, audio, presenter controls, diagnostics.
import { createPlayer, startMicrophone } from "./audio.js";
import { AVATAR_KINDS, mountAvatar } from "./avatar.js";
import { audioOutputDelayMs, lipOffsetMs, setLipOffsetMs } from "./lipsync.js";
import { startCamera } from "./camera.js";

const $ = (id) => document.getElementById(id);
const STATE_LABELS = {
  IDLE: "Ready",
  LISTENING: "Listening",
  PROCESSING: "Thinking",
  SPEAKING: "Speaking",
  INTERRUPTED: "Listening",
  ERROR: "Disconnected",
  RECONNECTING: "Reconnecting",
};
const RECONNECT_DELAYS_MS = [500, 1000, 2000, 4000];
const SUBTITLE_FADE_MS = 4000;
const SUBTITLE_MAX_CHARS = 150;

const app = {
  socket: null,
  socketAttempts: 0,
  receivedChunks: 0,
  microphone: null,
  player: null,
  isStarted: false,
  isMuted: false,
  mode: "realtime",
  health: null,
  camera: null,
  metricsHistory: [],
};

function emit(name, detail) {
  window.dispatchEvent(new CustomEvent(name, { detail }));
}

function send(message) {
  if (app.socket && app.socket.readyState === WebSocket.OPEN) app.socket.send(JSON.stringify(message));
}

// ----- socket --------------------------------------------------------------------------------

function connectSocket() {
  const scheme = location.protocol === "https:" ? "wss" : "ws";
  const socket = new WebSocket(`${scheme}://${location.host}/ws`);
  socket.binaryType = "arraybuffer";
  app.socket = socket;
  app.receivedChunks = 0;
  setSocketStatus("connecting");

  socket.onopen = () => {
    app.socketAttempts = 0;
    setSocketStatus("open");
    send({ type: "camera", enabled: Boolean(app.camera) });
    send({ type: "avatar", kind: $("avatar-select").value }); // each avatar has its own voice
    if (app.mode !== app.health?.default_mode) send({ type: "mode", mode: app.mode });
    if (app.isStarted) send({ type: "start" });
  };
  socket.onmessage = (event) => {
    if (event.data instanceof ArrayBuffer) {
      app.receivedChunks += 1;
      app.player?.push(event.data);
      return;
    }
    handleServerMessage(JSON.parse(event.data));
  };
  socket.onclose = () => {
    setSocketStatus("closed");
    showState("ERROR");
    app.player?.flush();
    const delay = RECONNECT_DELAYS_MS[Math.min(app.socketAttempts, RECONNECT_DELAYS_MS.length - 1)];
    app.socketAttempts += 1;
    setTimeout(connectSocket, delay);
  };
}

function handleServerMessage(message) {
  switch (message.type) {
    case "state":
      showState(message.state);
      break;
    case "transcript":
      showSubtitle(message);
      break;
    case "interrupted":
      app.player?.flush();
      break;
    case "participants":
      showParticipants(message.items, message.current);
      break;
    case "metrics":
      showMetrics(message);
      break;
    case "provider":
      $("dbg-provider").textContent = `${message.name || "none"} · ${message.status}`;
      if (message.name) setMode(message.name);
      break;
    case "notice":
      if (message.level === "error") {
        $("dbg-provider").textContent = message.message;
        showNotice("error", "Conversation paused. Check Setup.");
      } else {
        showNotice(message.level, message.message);
      }
      break;
    case "request_frame":
      replyWithFrame(message.request_id);
      break;
    case "expression":
      app.avatar?.express?.(message.emotion, message.gesture);
      break;
  }
}

// ----- conversation start ----------------------------------------------------------------

// Runs once both the avatar and the player exist, in whichever order they arrive.
function attachLipSync() {
  if (!app.avatar || !app.player || app.isLipSyncAttached) return;
  app.isLipSyncAttached = true;
  app.avatar
    .attachAudio(app.player.context, app.player.output)
    .catch((error) => console.warn("lip sync unavailable", error));
}

async function ensurePlayer() {
  if (app.player) return;
  app.player = await createPlayer({
    onLevel: (rms) => emit("nova:level", rms),
    onDrained: () => {
      if (app.isVoiceTest) {
        app.isVoiceTest = false;
        app.avatar?.setState($("state-pill").dataset.state);
        return;
      }
      send({ type: "playback_done", received_chunks: app.receivedChunks });
    },
  });
  await app.player.resume();
  attachLipSync();
}

async function startConversation() {
  $("start-button").disabled = true;
  try {
    await ensurePlayer();
  } catch (error) {
    showStartProblem("Audio output could not start. Check the speakers, then try again.");
    $("start-button").disabled = false;
    return;
  }
  try {
    app.microphone = await startMicrophone({
      onFrame: (pcm) => app.socket?.readyState === WebSocket.OPEN && app.socket.send(pcm),
      onVad: (speaking) => send({ type: "vad", speaking }),
      onLevel: drawMicLevel,
      isPlaybackActive: () => app.player?.isPlaying() ?? false,
    });
    app.microphone.setMuted(app.isMuted); // Mute may have been pressed before the mic opened
  } catch (error) {
    showNotice("warning", "Microphone unavailable — type to talk.");
    $("stage").classList.add("is-text-mode");
    $("text-input").focus();
  }
  enterStage();
}

// The start screen owns the keyboard until Start: stage shortcuts and controls wait for it.
function enterStage() {
  app.isStarted = true;
  $("start-overlay").hidden = true;
  $("controls").inert = false;
  send({ type: "start" });
}

function showStartProblem(reason) {
  $("start-hint").textContent = reason;
  $("start-hint").classList.add("is-problem");
}

// ----- view updates ------------------------------------------------------------------------

function showState(state) {
  const pill = $("state-pill");
  const label = app.socket?.readyState === WebSocket.OPEN ? STATE_LABELS[state] : "Disconnected";
  const finishedTurn = ["SPEAKING", "PROCESSING"].includes(pill.dataset.state);
  pill.textContent = finishedTurn && state === "LISTENING" && label === "Listening"
    ? "Ready for your turn"
    : (label ?? state);
  pill.dataset.state = state;
  $("dbg-state").textContent = state;
  emit("nova:state", state);
}

function setSocketStatus(status) {
  $("dbg-socket").textContent = status;
}

const subtitleTimers = {};
function showSubtitle({ role, speaker, text }) {
  const line = $(role === "user" ? "subtitle-user" : "subtitle-nova");
  line.querySelector(".who").textContent = role === "user" ? (speaker ?? "Participant") : "NOVA";
  // Two lines fit on screen; keep the newest words, not the oldest.
  const tail = text.length > SUBTITLE_MAX_CHARS ? `…${text.slice(-SUBTITLE_MAX_CHARS).replace(/^\S*\s/, "")}` : text;
  line.querySelector(".said").textContent = tail;
  line.classList.add("visible");
  clearTimeout(subtitleTimers[role]);
  subtitleTimers[role] = setTimeout(() => line.classList.remove("visible"), SUBTITLE_FADE_MS);
  emit("nova:transcript", { role, speaker, text });
}

function showParticipants(items, current) {
  const select = $("participant-select");
  const options = [
    ...items.map((label) => new Option(label, label, false, label === current)),
    new Option("+ New participant…", "__new__"),
  ];
  if (!current) options.unshift(new Option("Who is speaking?", "", true, true));
  select.replaceChildren(...options);
  $("speaker").textContent = current ? `Speaking with ${current}` : "";
}

function median(values) {
  const sorted = values.filter((value) => value !== null).sort((a, b) => a - b);
  return sorted.length ? sorted[Math.floor(sorted.length / 2)] : null;
}

function showMetrics(metrics) {
  app.metricsHistory = [...app.metricsHistory, metrics].slice(-10);
  const fields = {
    "dbg-asr": "asr_ms",
    "dbg-response": "response_ms",
    "dbg-first-audio": "first_audio_ms",
    "dbg-turn": "turn_ms",
    "dbg-vision": "vision_ms",
  };
  for (const [id, key] of Object.entries(fields)) {
    const latest = metrics[key];
    const typical = median(app.metricsHistory.map((entry) => entry[key]));
    $(id).textContent = latest === null ? "—" : `${latest} ms · ${typical} ms`;
  }
}

function showNotice(level, text) {
  const item = document.createElement("li");
  item.className = `notice notice-${level}`;
  item.textContent = text;
  $("notices").append(item);
  setTimeout(() => item.remove(), level === "error" ? 12000 : 6000);
}

function drawMicLevel(rms) {
  const canvas = $("mic-level");
  const context = canvas.getContext("2d");
  context.clearRect(0, 0, canvas.width, canvas.height);
  context.fillStyle = "rgba(255,255,255,0.55)";
  context.fillRect(0, 0, Math.min(1, rms * 12) * canvas.width, canvas.height);
}

const MODES = ["realtime", "groq", "pipeline"];
const MODE_LABELS = { realtime: "Realtime", groq: "Groq", pipeline: "Offline" };

function setMode(mode) {
  app.mode = mode;
  $("btn-mode").textContent = MODE_LABELS[mode] ?? mode;
}

// ----- camera (wired by camera.js when present) -------------------------------------------

async function toggleCamera() {
  if (app.camera) {
    app.camera.stop();
    app.camera = null;
  } else {
    try {
      app.camera = await startCamera($("camera-video"), onCameraEnded);
      showNotice("info", "Camera on — NOVA can look when asked.");
    } catch (error) {
      const denied = error?.name === "NotAllowedError";
      showNotice("warning", denied ? "Camera blocked: allow it in the browser's site settings." : "Camera unavailable.");
    }
  }
  showCameraState();
}

function onCameraEnded() {
  app.camera?.stop();
  app.camera = null;
  showNotice("warning", "Camera stopped. Turn it on again to let NOVA look.");
  showCameraState();
}

function showCameraState() {
  const button = $("btn-camera");
  const isOn = Boolean(app.camera);
  $("camera-card").classList.toggle("on", isOn);
  button.setAttribute("aria-pressed", String(isOn));
  button.setAttribute("aria-label", isOn ? "Turn camera off" : "Turn camera on");
  send({ type: "camera", enabled: isOn });
}

async function replyWithFrame(requestId) {
  const jpeg = app.camera ? await app.camera.captureJpeg() : null;
  send({ type: "frame", request_id: requestId, jpeg_b64: jpeg });
}

// ----- controls --------------------------------------------------------------------------

function bindControls() {
  $("start-button").addEventListener("click", startConversation);
  $("text-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const input = $("text-input");
    const text = input.value.trim();
    if (!text) return;
    if (!app.isStarted) enterStage();
    send({ type: "text", text });
    input.value = "";
  });
  $("btn-mute").addEventListener("click", () => {
    app.isMuted = !app.isMuted;
    app.microphone?.setMuted(app.isMuted);
    $("btn-mute").setAttribute("aria-pressed", String(app.isMuted));
    $("btn-mute").textContent = app.isMuted ? "Unmute" : "Mute";
  });
  $("participant-select").addEventListener("change", (event) => {
    const value = event.target.value;
    if (value === "__new__") {
      const name = prompt("Participant name (leave empty for an unnamed participant)");
      if (name === null) return;
      send({ type: "set_participant", name: name.trim() || null });
    } else if (value) {
      send({ type: "set_participant", name: value });
    }
  });
  $("btn-mode").addEventListener("click", () => {
    // Cycle through the modes this server offers: Realtime -> Groq -> Offline.
    const offered = MODES.filter((mode) => !app.health || app.health.capabilities[mode]);
    const next = offered[(offered.indexOf(app.mode) + 1) % offered.length];
    if (!next || next === app.mode) {
      showNotice("warning", "No other mode is available.");
      return;
    }
    setMode(next);
    send({ type: "mode", mode: next });
  });
  $("btn-reset").addEventListener("click", () => {
    if (confirm("Reset the conversation? NOVA will forget this session.")) send({ type: "reset" });
  });
  $("btn-camera").addEventListener("click", toggleCamera);
  $("avatar-select").addEventListener("change", (event) => {
    localStorage.setItem(AVATAR_STORAGE_KEY, event.target.value);
    showAvatar(event.target.value);
    send({ type: "avatar", kind: event.target.value });
  });
  $("btn-voice-test").addEventListener("click", playVoiceTest);
  $("start-voice-test").addEventListener("click", playVoiceTest);
  showLipOffset(lipOffsetMs());
  $("lip-offset").addEventListener("input", (event) => {
    const value = Number(event.target.value);
    setLipOffsetMs(value);
    showLipOffset(value);
  });
  $("btn-fullscreen").addEventListener("click", toggleFullscreen);
  $("btn-debug").addEventListener("click", toggleDebug);
  document.addEventListener("mousemove", revealControls);
  document.addEventListener("keydown", (event) => {
    if (!app.isStarted) return; // Space on the focused Start button must press Start, not Mute
    if (event.target instanceof HTMLInputElement || event.target instanceof HTMLSelectElement) return;
    if (event.key === " " && event.target instanceof HTMLButtonElement) return;
    const actions = { " ": "btn-mute", f: "btn-fullscreen", d: "btn-debug" };
    if (event.key === "t") {
      event.preventDefault();
      $("text-input").focus();
    } else if (actions[event.key]) {
      event.preventDefault();
      $(actions[event.key]).click();
    }
  });
}

const CONTROLS_IDLE_MS = 3000;
let controlsTimer = null;
function revealControls() {
  $("stage").classList.add("show-controls");
  clearTimeout(controlsTimer);
  controlsTimer = setTimeout(() => $("stage").classList.remove("show-controls"), CONTROLS_IDLE_MS);
}

function toggleFullscreen() {
  if (document.fullscreenElement) document.exitFullscreen();
  else document.documentElement.requestFullscreen();
}

function toggleDebug() {
  const panel = $("debug");
  panel.hidden = !panel.hidden;
  $("btn-debug").setAttribute("aria-pressed", String(!panel.hidden));
  if (!panel.hidden) showOutputDelay();
}

// The browser's own estimate of how late the speakers are (Bluetooth ≈ 150–300 ms).
function showOutputDelay() {
  const reported = app.player ? `${Math.round(audioOutputDelayMs(app.player.context))} ms` : "start audio first";
  $("dbg-output-delay").textContent = reported;
  if (!$("debug").hidden) setTimeout(showOutputDelay, 1000);
}

function showLipOffset(value) {
  $("lip-offset").value = String(value);
  $("lip-offset-value").textContent = `${value > 0 ? "+" : ""}${value} ms`;
}

// Start must not open the mic and hide the overlay when the conversation cannot work.
function blockStart(reason) {
  $("start-button").disabled = true;
  showStartProblem(reason);
}

async function loadHealth() {
  try {
    app.health = await (await fetch("/api/health")).json();
    setMode(app.health.default_mode);
    if (!MODES.some((mode) => app.health.capabilities[mode])) {
      blockStart("No conversation provider is configured: add a Gemini key to .env and restart the server.");
    }
  } catch {
    showNotice("error", "NOVA's server is not reachable.");
    blockStart("Start the server with make demo, then reload.");
  }
}

bindControls();
showParticipants([], null);
// ----- avatar ---------------------------------------------------------------------------------

const AVATAR_STORAGE_KEY = "nova.avatar";

// The models take seconds to load: never block the socket or Start on them.
async function showAvatar(kind) {
  $("avatar-loading").hidden = false;
  $("avatar-credit").hidden = true;
  const previous = app.avatar;
  app.avatar = null;
  app.isLipSyncAttached = false;
  previous?.dispose();
  let avatar;
  try {
    avatar = await mountAvatar($("avatar"), kind);
    $("avatar-credit").hidden = avatar.kind !== "human";
  } finally {
    $("avatar-loading").hidden = true;
  }
  avatar.setState($("state-pill").dataset.state);
  app.avatar = avatar;
  if (avatar.kind === "svg") showNotice("warning", "The avatar could not load; showing the simple face.");
  attachLipSync();
}

async function playVoiceTest() {
  try {
    await ensurePlayer();
    const response = await fetch("/media/voice-test.pcm");
    if (!response.ok) throw new Error(`voice test ${response.status}`);
    const bytes = await response.arrayBuffer();
    app.isVoiceTest = true;
    app.avatar?.setState("SPEAKING");
    const chunkBytes = 9600; // 200 ms of 24 kHz PCM16
    for (let offset = 0; offset < bytes.byteLength; offset += chunkBytes) {
      app.player.push(bytes.slice(offset, offset + chunkBytes));
    }
  } catch (error) {
    showNotice("error", "The voice test could not play. Check the speakers.");
  }
}

window.addEventListener("nova:state", (event) => app.avatar?.setState(event.detail));
window.addEventListener("nova:level", (event) => app.avatar?.setMouthLevel(event.detail));
const storedAvatar = localStorage.getItem(AVATAR_STORAGE_KEY);
const initialAvatar = AVATAR_KINDS.includes(storedAvatar) ? storedAvatar : "human";
$("avatar-select").value = initialAvatar;
showAvatar(initialAvatar);
await loadHealth();
connectSocket();

export { app, emit, send, showNotice };
