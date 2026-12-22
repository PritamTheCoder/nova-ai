// The capybara: the illustrated portrait (frontend/avatar/capybara.jpg) brought to life by one
// WebGL fragment shader. The jaw drops with the loudness of the audio actually playing, revealing
// a mouth with incisors; the body breathes. The eyes are 3D eyeballs drawn over the portrait
// by three.js (avatar-capybara-eyes.js): they blink, squint and glance.
// All coordinates are pixels of the source image (1696×2528, y down).

import { createCapybaraEyes } from "./avatar-capybara-eyes.js";
import { createDelayLine, createLoudnessNormalizer, visualDelayMs } from "./lipsync.js";

const IMAGE_URL = "/avatar/capybara.jpg";
const CROP = Object.freeze({ x: 0, y: 300, width: 1696, height: 1600 });
const ATTACK_SECONDS = 0.04;
const RELEASE_SECONDS = 0.09;
const BLINK_SECONDS = 0.16;
const EXPRESSION_HOLD_MS = 4000;

// How each emotion sets the eyes (squint 0…1, glance in eyeball radii with y up, tilt in radians)
// and which body move it plays. A painting has no hands: gestures become head and body moves.
const EMOTION_LOOKS = Object.freeze({
  neutral: { squint: 0, lookX: 0, lookY: 0, tilt: 0 },
  happy: { squint: 0.22, lookX: 0, lookY: 0, tilt: 0 },
  laughing: { squint: 0.5, lookX: 0, lookY: 0, tilt: 0, move: "laugh" },
  thinking: { squint: 0.28, lookX: -0.16, lookY: 0.12, tilt: 0.012 },
  surprised: { squint: 0, lookX: 0, lookY: 0.04, tilt: 0, move: "hop" },
  concerned: { squint: 0.38, lookX: 0, lookY: -0.08, tilt: -0.012 },
  excited: { squint: 0.15, lookX: 0, lookY: 0, tilt: 0, move: "hop" },
});
const GESTURE_MOVES = Object.freeze({
  nod: "nod",
  shake_head: "shake",
  namaste: "bow",
  shrug: "shrug",
  wave: "nod",
  thumbs_up: "nod",
  point: "nod",
  open_hands: "nod",
});
// u runs 0 → 1 over the move; returns a body shift in image pixels and a tilt in radians.
const MOVES = Object.freeze({
  nod: { seconds: 1.0, at: (u) => ({ dx: 0, dy: 6 * Math.sin(4 * Math.PI * u) * (1 - u), tilt: 0 }) },
  shake: { seconds: 1.2, at: (u) => ({ dx: 0, dy: 0, tilt: 0.014 * Math.sin(5 * Math.PI * u) * (1 - u) }) },
  bow: { seconds: 1.6, at: (u) => ({ dx: 0, dy: 11 * Math.sin(Math.PI * u), tilt: 0 }) },
  laugh: { seconds: 1.4, at: (u) => ({ dx: 0, dy: 3.5 * Math.abs(Math.sin(7 * Math.PI * u)) * (1 - u), tilt: 0 }) },
  hop: { seconds: 0.5, at: (u) => ({ dx: 0, dy: -6 * Math.sin(Math.PI * u), tilt: 0 }) },
  shrug: { seconds: 0.9, at: (u) => ({ dx: 0, dy: -5 * Math.sin(Math.PI * u), tilt: 0 }) },
});

const VERTEX_SHADER = `
attribute vec2 a_corner;
uniform vec4 u_crop;
varying vec2 v_pixel;
void main() {
  v_pixel = u_crop.xy + vec2(a_corner.x, 1.0 - a_corner.y) * u_crop.zw;
  gl_Position = vec4(a_corner * 2.0 - 1.0, 0.0, 1.0);
}`;

const FRAGMENT_SHADER = `
precision highp float;
uniform sampler2D u_image;
uniform vec2 u_size;
uniform float u_open;
uniform float u_breath;
uniform vec3 u_pose;                       // body shift (pixels) and tilt (radians), around ANCHOR
varying vec2 v_pixel;

const vec2 MOUTH = vec2(1015.0, 1137.0);   // lowest point of the smile line
const float CURVE = 0.00136;               // smile line rises towards the corners
const vec2 SPAN = vec2(990.0, 112.0);      // opening: centre x, half width
const float JAW_DROP = 56.0;
const float CHIN_END = 1225.0;
const float FADE_END = 1380.0;

vec3 sampleAt(vec2 p) { return texture2D(u_image, p / u_size).rgb; }
float smileY(float x) { float d = x - MOUTH.x; return MOUTH.y - CURVE * d * d; }

void main() {
  vec2 anchor = vec2(848.0, 1900.0);
  vec2 q = (v_pixel - anchor - u_pose.xy) / (1.0 + u_breath);
  float c = cos(u_pose.z), s = sin(u_pose.z);
  vec2 p = anchor + vec2(c * q.x + s * q.y, -s * q.x + c * q.y);   // undo the tilt

  float line = smileY(p.x);
  float hx = (p.x - SPAN.x) / SPAN.y;
  float opening = clamp(1.0 - hx * hx, 0.0, 1.0);          // where the lips part
  float wx = (p.x - SPAN.x) / (SPAN.y * 1.9);
  float jawWidth = clamp(1.0 - wx * wx, 0.0, 1.0);          // the jaw moves wider than the gap
  float drop = u_open * JAW_DROP;
  float gap = drop * opening;

  vec3 colour;
  if (p.y > line) {
    float fy = p.y < CHIN_END ? 1.0 : 1.0 - smoothstep(CHIN_END, FADE_END, p.y);
    // At the lips the jaw moves exactly as far as the gap opens; lower down the whole chin moves.
    float spread = mix(opening, jawWidth, smoothstep(line, line + 80.0, p.y));
    float offset = drop * spread * fy;
    vec3 jaw = sampleAt(vec2(p.x, max(p.y - offset, line + 0.5)));
    if (gap > 0.5 && p.y < line + gap + 1.0) {
      float t = (p.y - line) / max(gap, 1.0);
      vec3 inner = mix(vec3(0.11, 0.05, 0.04), vec3(0.50, 0.22, 0.21), smoothstep(0.55, 1.0, t));
      inner *= mix(0.55, 1.0, opening);
      // two big upper incisors with rounded tips and a dark centre split
      float toothDx = abs(p.x - 1012.0);
      float toothLength = min(26.0, gap * 0.8);
      float tipRound = 6.0 * pow(clamp(toothDx / 27.0, 0.0, 1.0), 2.0);
      float tooth = (1.0 - smoothstep(26.0, 27.5, toothDx))
                  * (1.0 - smoothstep(toothLength - tipRound - 1.0, toothLength - tipRound, p.y - line));
      float split = 1.0 - 0.7 * (1.0 - smoothstep(0.8, 2.0, toothDx));
      inner = mix(inner, vec3(0.93, 0.89, 0.80) * split * (0.85 + 0.15 * t), tooth);
      float lowerEdge = smoothstep(line + gap - 1.5, line + gap + 0.5, p.y);
      float upperEdge = smoothstep(line - 0.5, line + 1.2, p.y);
      colour = mix(sampleAt(p), mix(inner, jaw, lowerEdge), upperEdge);
    } else {
      colour = jaw;
    }
  } else {
    colour = sampleAt(p);
  }
  gl_FragColor = vec4(colour, 1.0);
}`;

const clamp = (value, low, high) => Math.min(high, Math.max(low, value));
const approach = (current, target, dt, seconds) =>
  current + (target - current) * clamp(dt / seconds, 0, 1);

function compile(gl, type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    throw new Error(`capybara shader: ${gl.getShaderInfoLog(shader)}`);
  }
  return shader;
}

function loadImage(url) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error(`could not load ${url}`));
    image.src = url;
  });
}

export async function mountCapybaraAvatar(container) {
  const image = await loadImage(IMAGE_URL);
  const canvas = document.createElement("canvas");
  canvas.className = "capybara";
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", "NOVA as an illustrated capybara with round glasses and an orange scarf");
  const gl = canvas.getContext("webgl", { antialias: true, premultipliedAlpha: false });
  if (!gl) throw new Error("WebGL unavailable");

  const program = gl.createProgram();
  gl.attachShader(program, compile(gl, gl.VERTEX_SHADER, VERTEX_SHADER));
  gl.attachShader(program, compile(gl, gl.FRAGMENT_SHADER, FRAGMENT_SHADER));
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    throw new Error(`capybara program: ${gl.getProgramInfoLog(program)}`);
  }
  gl.useProgram(program);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), gl.STATIC_DRAW);
  const corner = gl.getAttribLocation(program, "a_corner");
  gl.enableVertexAttribArray(corner);
  gl.vertexAttribPointer(corner, 2, gl.FLOAT, false, 0, 0);

  gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, image);

  const uniform = (name) => gl.getUniformLocation(program, name);
  gl.uniform2f(uniform("u_size"), image.naturalWidth, image.naturalHeight);
  gl.uniform4f(uniform("u_crop"), CROP.x, CROP.y, CROP.width, CROP.height);
  const openLocation = uniform("u_open");
  const breathLocation = uniform("u_breath");
  const poseLocation = uniform("u_pose");

  const eyesCanvas = document.createElement("canvas");
  eyesCanvas.className = "capybara-eyes";
  eyesCanvas.setAttribute("aria-hidden", "true");
  const stage = document.createElement("div");
  stage.className = "capybara-stage";
  stage.append(canvas, eyesCanvas);
  container.replaceChildren(stage);
  container.classList.add("is-capybara");
  const eyes = createCapybaraEyes(eyesCanvas, image, CROP);

  const isReducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const target = { open: 0, squint: 0, lookX: 0, lookY: 0 };
  const loudness = createLoudnessNormalizer();
  const pendingOpen = createDelayLine(); // shown when the room hears it (Bluetooth ≈ 170 ms)
  let audioContext = null;
  const current = { open: 0, squint: 0, lookX: 0, lookY: 0 };
  let state = "IDLE";
  let emotion = EMOTION_LOOKS.neutral;
  let emotionUntil = 0;
  let moves = []; // { move, startedAt }
  let nextGlanceAt = performance.now() + 1500;
  let nextBlinkAt = performance.now() + 2500;
  let blinkStartedAt = null;
  let lastFrame = performance.now();
  let frameRequest = 0;

  function resize() {
    const ratio = Math.min(window.devicePixelRatio, 2);
    const width = Math.round(canvas.clientWidth * ratio);
    const height = Math.round(canvas.clientHeight * ratio);
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
      gl.viewport(0, 0, width, height);
    }
  }

  function blinkAmount(now) {
    if (blinkStartedAt === null) {
      if (now < nextBlinkAt) return 0;
      blinkStartedAt = now;
    }
    const phase = (now - blinkStartedAt) / 1000 / BLINK_SECONDS;
    if (phase >= 1) {
      blinkStartedAt = null;
      nextBlinkAt = now + 2500 + Math.random() * 3500;
      return 0;
    }
    return Math.sin(Math.PI * phase);
  }

  // small saccades around the audience; while thinking, a glance up and to the side
  function updateGaze(now, dt) {
    if (state === "PROCESSING") {
      target.lookX = -0.16;
      target.lookY = 0.12;
    } else if (now < emotionUntil) {
      target.lookX = emotion.lookX;
      target.lookY = emotion.lookY;
    } else if (now >= nextGlanceAt) {
      nextGlanceAt = now + 1200 + Math.random() * 2300;
      target.lookX = isReducedMotion ? 0 : (Math.random() - 0.5) * 0.12;
      target.lookY = isReducedMotion ? 0 : (Math.random() - 0.5) * 0.06;
    }
    current.lookX = approach(current.lookX, target.lookX, dt, 0.035);
    current.lookY = approach(current.lookY, target.lookY, dt, 0.035);
  }

  function poseAt(now) {
    const pose = { dx: 0, dy: 0, tilt: now < emotionUntil ? emotion.tilt : 0 };
    moves = moves.filter(({ move, startedAt }) => now - startedAt < move.seconds * 1000);
    for (const { move, startedAt } of moves) {
      const step = move.at((now - startedAt) / 1000 / move.seconds);
      pose.dx += step.dx;
      pose.dy += step.dy;
      pose.tilt += step.tilt;
    }
    return pose;
  }

  function frame(now) {
    const dt = Math.min(0.1, (now - lastFrame) / 1000);
    lastFrame = now;
    target.open = pendingOpen.read(visualDelayMs(audioContext));
    current.open = approach(current.open, target.open, dt, target.open > current.open ? ATTACK_SECONDS : RELEASE_SECONDS);
    const squint = Math.max(target.squint, now < emotionUntil ? emotion.squint : 0);
    current.squint = approach(current.squint, squint, dt, 0.25);
    resize();
    gl.uniform1f(openLocation, current.open);
    const breath = isReducedMotion ? 0 : 0.004 * Math.sin(now / 1000 * 1.7);
    const pose = poseAt(now);
    gl.uniform1f(breathLocation, breath);
    gl.uniform3f(poseLocation, pose.dx, pose.dy, pose.tilt);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    updateGaze(now, dt);
    eyes.render({ breath, ...pose }, Math.max(blinkAmount(now), current.squint), { x: current.lookX, y: current.lookY });
    frameRequest = requestAnimationFrame(frame);
  }
  frameRequest = requestAnimationFrame(frame);

  return {
    kind: "capybara",
    setState(nextState) {
      state = nextState;
      if (state !== "PROCESSING") nextGlanceAt = 0; // look back at the audience
      container.dataset.state = state;
      container.classList.toggle("is-dimmed", state === "ERROR" || state === "RECONNECTING");
      target.squint = state === "PROCESSING" ? 0.3 : 0;
      // INTERRUPTED keeps the queue: audio already in the speaker still moves the mouth
      if (state === "IDLE") {
        pendingOpen.clear();
        target.open = 0;
        current.open = 0;
      }
    },
    // rms of the samples being played right now; speech sits roughly between 0.02 and 0.2
    setMouthLevel(rms) {
      pendingOpen.push(loudness(rms));
    },
    express(emotionName, gesture) {
      const now = performance.now();
      emotion = EMOTION_LOOKS[emotionName] ?? EMOTION_LOOKS.neutral;
      emotionUntil = now + EXPRESSION_HOLD_MS;
      if (isReducedMotion) return;
      const names = [GESTURE_MOVES[gesture], emotion.move].filter(Boolean);
      moves = [...moves, ...new Set(names)].map((entry) =>
        typeof entry === "string" ? { move: MOVES[entry], startedAt: now } : entry,
      );
    },
    mouthOpen: () => current.open, // for diagnostics and tests
    outputDelayMs: () => visualDelayMs(audioContext),
    lookAt() {},
    async attachAudio(context, source) {
      audioContext = context;
      source.disconnect();
      source.connect(context.destination); // level-driven: no analysis delay needed
    },
    dispose() {
      cancelAnimationFrame(frameRequest);
      eyes.dispose();
      gl.getExtension("WEBGL_lose_context")?.loseContext();
      container.classList.remove("is-capybara");
      container.replaceChildren();
    },
  };
}
