// NOVA's face: lip sync from the audio actually playing, blinking, idle motion and
// state-driven expressions. Expressions reflect NOVA's own state, never the participant's face.

const MOUTH = Object.freeze({ left: 270, right: 330, y: 364, maxOpen: 24 });
const ATTACK_SECONDS = 0.03;
const RELEASE_SECONDS = 0.08;
const BLINK_SECONDS = 0.12;
const PUPIL_RANGE = Object.freeze({ x: 7, y: 4 });
const LID_CLOSED_OFFSET = 30;

const EXPRESSIONS = Object.freeze({
  IDLE: { brow: 0, tilt: 0, gaze: [0, 0], opacity: 1 },
  LISTENING: { brow: -3, tilt: 2, gaze: [0, 0], opacity: 1 },
  PROCESSING: { brow: -1.5, tilt: -1, gaze: [-0.55, -0.6], opacity: 1 },
  SPEAKING: { brow: -1, tilt: 0, gaze: [0, 0], opacity: 1 },
  INTERRUPTED: { brow: -3.5, tilt: 2.5, gaze: [0, 0], opacity: 1 },
  ERROR: { brow: 0, tilt: 0, gaze: [0, 0.2], opacity: 0.6 },
  RECONNECTING: { brow: 0, tilt: 0, gaze: [0, 0.2], opacity: 0.6 },
});

const clamp = (value, low, high) => Math.min(high, Math.max(low, value));
const approach = (current, target, dt, seconds) =>
  current + (target - current) * clamp(dt / seconds, 0, 1);

export async function mountSvgAvatar(container) {
  const response = await fetch("/avatar/nova.svg");
  container.innerHTML = await response.text();
  const svg = container.querySelector("svg");
  const part = (id) => svg.getElementById(id);
  const parts = {
    head: part("head"),
    torso: part("torso"),
    mouth: part("mouth"),
    browL: part("brow-l"),
    browR: part("brow-r"),
    pupilL: part("pupil-l"),
    pupilR: part("pupil-r"),
    lidL: part("lid-l"),
    lidR: part("lid-r"),
  };
  const isReducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const target = { level: 0, state: "IDLE", gaze: [0, 0], lookOverride: null };
  const current = { open: 0, brow: 0, tilt: 0, gaze: [0, 0], opacity: 1, blink: 0, nod: 0 };
  let nextBlinkAt = performance.now() + 2500;
  let blinkStartedAt = null;
  let isDoubleBlink = false;
  let nextSaccadeAt = performance.now() + 1500;
  let saccade = [0, 0];
  let lastFrame = performance.now();

  function scheduleBlink(now) {
    nextBlinkAt = now + 2500 + Math.random() * 3500;
    isDoubleBlink = Math.random() < 0.15;
  }

  function blinkAmount(now) {
    if (blinkStartedAt === null) {
      if (now < nextBlinkAt) return 0;
      blinkStartedAt = now;
    }
    const elapsed = (now - blinkStartedAt) / 1000;
    const total = isDoubleBlink ? BLINK_SECONDS * 2.4 : BLINK_SECONDS;
    if (elapsed >= total) {
      blinkStartedAt = null;
      scheduleBlink(now);
      return 0;
    }
    const phase = (elapsed % (BLINK_SECONDS * 1.2)) / BLINK_SECONDS;
    return phase > 1 ? 0 : Math.sin(Math.PI * phase);
  }

  function drawMouth(open, time) {
    // A little width variation keeps speech from looking like a single hinge.
    const squeeze = open * (0.12 + 0.06 * Math.sin(time * 17));
    const left = MOUTH.left + (MOUTH.right - MOUTH.left) * squeeze * 0.5;
    const right = MOUTH.right - (MOUTH.right - MOUTH.left) * squeeze * 0.5;
    const upper = MOUTH.y - 4 - open * 4;
    const lower = MOUTH.y + 4 + open * MOUTH.maxOpen;
    parts.mouth.setAttribute(
      "d",
      `M${left} ${MOUTH.y} Q300 ${upper} ${right} ${MOUTH.y} Q300 ${lower} ${left} ${MOUTH.y} Z`,
    );
  }

  function frame(now) {
    const dt = Math.min(0.1, (now - lastFrame) / 1000);
    lastFrame = now;
    const time = now / 1000;
    const expression = EXPRESSIONS[target.state] ?? EXPRESSIONS.IDLE;

    const mouthTarget = clamp((target.level - 0.008) * 9, 0, 1);
    current.open = approach(
      current.open,
      mouthTarget,
      dt,
      mouthTarget > current.open ? ATTACK_SECONDS : RELEASE_SECONDS,
    );
    drawMouth(current.open, time);

    current.brow = approach(current.brow, expression.brow, dt, 0.25);
    parts.browL.setAttribute("transform", `translate(0 ${current.brow})`);
    parts.browR.setAttribute("transform", `translate(0 ${current.brow})`);

    if (now > nextSaccadeAt) {
      saccade = [(Math.random() - 0.5) * 0.1, (Math.random() - 0.5) * 0.1];
      nextSaccadeAt = now + 1000 + Math.random() * 2000;
    }
    const gazeGoal = target.lookOverride ?? expression.gaze;
    current.gaze = current.gaze.map((value, axis) =>
      approach(value, gazeGoal[axis] + saccade[axis], dt, 0.12),
    );
    const pupil = `translate(${current.gaze[0] * PUPIL_RANGE.x} ${current.gaze[1] * PUPIL_RANGE.y})`;
    parts.pupilL.setAttribute("transform", pupil);
    parts.pupilR.setAttribute("transform", pupil);

    const lid = `translate(0 ${blinkAmount(now) * LID_CLOSED_OFFSET})`;
    parts.lidL.setAttribute("transform", lid);
    parts.lidR.setAttribute("transform", lid);

    current.tilt = approach(current.tilt, expression.tilt, dt, 0.4);
    current.nod = approach(current.nod, target.state === "SPEAKING" ? current.open * 2.2 : 0, dt, 0.15);
    const sway = isReducedMotion ? 0 : Math.sin(time * 0.5) * 1.5;
    const breathe = isReducedMotion ? 1 : 1 + Math.sin(time * 1.2) * 0.006;
    parts.head.setAttribute(
      "transform",
      `rotate(${sway + current.tilt} 300 430) translate(0 ${current.nod})`,
    );
    parts.torso.setAttribute("transform", `translate(300 760) scale(${breathe}) translate(-300 -760)`);

    current.opacity = approach(current.opacity, expression.opacity, dt, 0.4);
    svg.style.opacity = current.opacity.toFixed(3);
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);

  return {
    setState(state) {
      target.state = state;
      if (state === "INTERRUPTED") {
        target.level = 0;
        current.open = 0; // close the mouth on the same frame as the flush
      }
    },
    setMouthLevel(rms) {
      target.level = rms;
    },
    lookAt(x, y) {
      target.lookOverride = x === null ? null : [clamp(x, -1, 1), clamp(y, -1, 1)];
    },
  };
}
