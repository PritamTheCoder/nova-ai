// The capybara's eyes as real 3D eyeballs (three.js), drawn on a transparent canvas laid exactly
// over the portrait. Each eye is a lit sphere with an iris and pupil, clipped to the opening traced
// from the painted lids. Its upper lid is skin taken from just above the eye: it slides down along
// the true lid curve to blink and squint. The eyeballs turn to glance (gaze, saccades) while the
// highlight stays fixed, as on a real wet eye.
// All coordinates are pixels of the source image (y down); the scene uses (x, -y).

import * as THREE from "three";

const KNOTS = 33;
const ANCHOR = Object.freeze([848, 1900]); // breathing scales around this point, as in the portrait shader

// Traced on the 1696×2528 source image (inner corner → outer corner). Iris and highlight positions
// and the colours (sRGB, sampled from the painting) are the painted ones, so the eyes at rest look
// like the painting: the left eye sits in the lens's shadow and is much darker than the right.
const EYES = Object.freeze([
  {
    centre: [759, 771], radius: 56,
    upper: [[712, 778], [720, 770], [730, 763], [745, 757], [760, 753], [775, 751], [790, 751], [800, 754], [806, 760]],
    lower: [[712, 778], [720, 785], [732, 791], [745, 794], [760, 794], [772, 792], [785, 786], [796, 778], [803, 769], [806, 760]],
    iris: [771, 761], irisRadius: 30, pupil: 0.68, highlight: [790, 759],
    colours: { sclera: [120, 85, 66], iris: [71, 30, 15], pupil: [12, 10, 7] },
  },
  {
    centre: [1114, 767], radius: 40,
    upper: [[1081, 758], [1088, 751], [1097, 747], [1108, 745.5], [1120, 746], [1132, 749], [1140, 755], [1144, 762], [1146, 772]],
    lower: [[1081, 758], [1088, 767], [1097, 775], [1108, 781], [1120, 785], [1130, 786], [1138, 784], [1143, 779], [1146, 772]],
    iris: [1109, 763.5], irisRadius: 19.5, pupil: 0.66, highlight: [1111, 752],
    colours: { sclera: [197, 164, 140], iris: [139, 80, 40], pupil: [32, 23, 18] },
  },
]);

const SHARED_GLSL = `
#define KNOTS ${KNOTS}
uniform vec2 u_anchor;
uniform float u_breath;
uniform vec3 u_pose;                 // body shift (pixels) and tilt (radians), as in the portrait
uniform vec2 u_span;                 // x of the inner and outer corner
uniform float u_upper[KNOTS];        // painted upper lid line, evenly spaced across u_span
uniform float u_lower[KNOTS];        // painted lower lid line
uniform float u_blink;               // 0 open … 1 closed
varying vec3 v_world;

// Uniform arrays are indexed directly and fragments are made transparent rather than dropped:
// arrays passed to a function plus dropped fragments erased every pixel in Brave on macOS.
float knotPosition(float x) {
  return clamp((x - u_span.x) / (u_span.y - u_span.x), 0.0, 1.0) * float(KNOTS - 1);
}
float upperAt(float x) {
  float t = knotPosition(x);
  int i = int(min(floor(t), float(KNOTS - 2)));
  return mix(u_upper[i], u_upper[i + 1], t - float(i));
}
float lowerAt(float x) {
  float t = knotPosition(x);
  int i = int(min(floor(t), float(KNOTS - 2)));
  return mix(u_lower[i], u_lower[i + 1], t - float(i));
}
vec2 imagePixel() {
  vec2 shown = vec2(v_world.x, -v_world.y);
  vec2 q = (shown - u_anchor - u_pose.xy) / (1.0 + u_breath);
  float c = cos(u_pose.z), s = sin(u_pose.z);
  return u_anchor + vec2(c * q.x + s * q.y, -s * q.x + c * q.y);
}
// where the moving upper lid's edge is: from the painted upper line down to the lower one
float lidEdge(float x) { return mix(upperAt(x), lowerAt(x) + 1.5, u_blink); }
float sides(float x) {
  return smoothstep(u_span.x, u_span.x + 2.5, x) * (1.0 - smoothstep(u_span.y - 2.5, u_span.y, x));
}
`;

const VERTEX_SHADER = `
varying vec3 v_world;
varying vec3 v_normal;
void main() {
  vec4 world = modelMatrix * vec4(position, 1.0);
  v_world = world.xyz;
  v_normal = normalize(mat3(modelMatrix) * normal);
  gl_Position = projectionMatrix * viewMatrix * world;
}`;

const EYEBALL_SHADER = `${SHARED_GLSL}
uniform vec3 u_axis;          // where the eye looks (world, unit)
uniform vec3 u_light;         // towards the window light (world, unit)
uniform float u_irisAngle;    // angular radius of the iris, radians
uniform float u_pupil;        // pupil radius as a fraction of the iris
uniform vec3 u_scleraColour;
uniform vec3 u_irisColour;
uniform vec3 u_pupilColour;
varying vec3 v_normal;

void main() {
  vec2 p = imagePixel();
  float top = upperAt(p.x);
  float bottom = lowerAt(p.x);
  float edge = lidEdge(p.x);
  float cover = sides(p.x) * smoothstep(top - 0.5, top + 1.0, p.y) * (1.0 - smoothstep(bottom - 1.0, bottom + 0.5, p.y));
  cover *= smoothstep(edge - 1.0, edge, p.y); // above the lid edge the lid is drawn instead
  if (cover <= 0.0) { gl_FragColor = vec4(0.0); return; }

  vec3 n = normalize(v_normal);
  float along = clamp(dot(n, u_axis), -1.0, 1.0);
  float r = acos(along) / u_irisAngle;                        // 0 iris centre … 1 limbus
  vec3 across = n - u_axis * along;
  vec3 lightAcross = u_light - u_axis * dot(u_light, u_axis);
  // light through the cornea brightens the iris on the side away from the light
  float glowSide = dot(normalize(across + 1e-5), -normalize(lightAcross + 1e-5));
  vec3 side1 = normalize(cross(u_axis, vec3(0.0, 1.0, 0.0)));
  vec3 side2 = cross(u_axis, side1);
  float angle = atan(dot(across, side2), dot(across, side1));
  float fibres = 0.82 + 0.18 * sin(angle * 41.0 + 2.0 * sin(angle * 13.0)) * smoothstep(u_pupil, 1.0, r);

  vec3 iris = u_irisColour * mix(1.4, 0.75, smoothstep(u_pupil, 0.95, r));
  iris *= fibres * mix(0.5, 1.3, smoothstep(-0.2, 0.9, glowSide));
  iris = mix(iris, u_irisColour * 0.3, smoothstep(0.9, 1.0, r));                  // dark limbal ring
  iris = mix(u_pupilColour, iris, smoothstep(u_pupil - 0.03, u_pupil + 0.02, r));
  vec3 sclera = u_scleraColour * (0.8 + 0.35 * max(dot(n, u_light), 0.0)) * (0.8 + 0.2 * n.z);
  vec3 colour = mix(iris, sclera, smoothstep(0.98, 1.05, r));

  // shadow of the upper lid on the eyeball, and a softer one along the lower lid
  colour *= mix(0.28, 1.0, smoothstep(0.0, 9.0, p.y - edge));
  colour *= mix(0.7, 1.0, smoothstep(0.0, 4.0, bottom - p.y));

  vec3 halfway = normalize(u_light + vec3(0.0, 0.0, 1.0));
  float facing = dot(n, halfway);
  colour += vec3(1.0, 0.98, 0.95) * smoothstep(0.9968, 0.9984, facing);          // window highlight
  colour += vec3(0.10) * pow(max(facing, 0.0), 30.0);                             // wet sheen

  gl_FragColor = vec4(colour, cover);
}`;

const LID_SHADER = `${SHARED_GLSL}
uniform sampler2D u_image;
uniform vec2 u_size;

void main() {
  vec2 p = imagePixel();
  float edge = lidEdge(p.x);
  float travel = edge - upperAt(p.x);
  // as the lid comes down it also covers the painted lid line, which becomes a soft crease
  float lidTop = upperAt(p.x) - 3.0 * smoothstep(0.0, 6.0, travel);
  if (travel < 0.4 || p.y < lidTop - 0.5 || p.y > edge + 1.6) { gl_FragColor = vec4(0.0); return; }
  float down = clamp((p.y - lidTop) / (edge - lidTop), 0.0, 1.0);
  // skin from above the eye, slid down at half speed so the fur keeps near its own scale
  vec3 colour = texture2D(u_image, vec2(p.x, lidTop - 3.0 - (edge - p.y) * 0.5) / u_size).rgb;
  colour *= mix(1.06, 0.8, down * down);                                       // rounded over the eyeball
  colour *= 1.0 - 0.12 * (1.0 - smoothstep(0.0, 2.5, p.y - lidTop));           // crease
  float lash = 1.0 - smoothstep(0.0, 2.4, abs(edge - p.y + 0.2));
  colour = mix(colour, vec3(0.08, 0.05, 0.04), 0.85 * lash * smoothstep(0.5, 3.0, travel));
  float cover = sides(p.x) * smoothstep(lidTop - 0.5, lidTop + 1.5, p.y) * (1.0 - smoothstep(edge + 0.4, edge + 1.6, p.y));
  gl_FragColor = vec4(colour, cover);
}`;

// y of a traced line at evenly spaced x, interpolated linearly then smoothed once
function knotsFrom(points, x0, x1) {
  const at = (x) => {
    const index = points.findIndex(([px]) => px >= x);
    if (index <= 0) return points[Math.max(index, 0)][1];
    const [ax, ay] = points[index - 1];
    const [bx, by] = points[index];
    return ay + (by - ay) * ((x - ax) / (bx - ax));
  };
  const raw = Array.from({ length: KNOTS }, (_, i) => at(x0 + ((x1 - x0) * i) / (KNOTS - 1)));
  return raw.map((y, i) => (i === 0 || i === KNOTS - 1 ? y : (raw[i - 1] + 2 * y + raw[i + 1]) / 4));
}

// a unit vector on the sphere whose projection sits at `pixel` (image space, y down)
function directionTo(eye, pixel) {
  const x = (pixel[0] - eye.centre[0]) / eye.radius;
  const y = -(pixel[1] - eye.centre[1]) / eye.radius;
  return new THREE.Vector3(x, y, Math.sqrt(Math.max(0, 1 - x * x - y * y)));
}

export function createCapybaraEyes(canvas, image, crop) {
  const renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true });
  renderer.setClearColor(0x000000, 0);
  const camera = new THREE.OrthographicCamera(crop.x, crop.x + crop.width, -crop.y, -(crop.y + crop.height), 1, 2000);
  camera.position.z = 1000;
  const scene = new THREE.Scene();
  const breathing = new THREE.Group(); // the portrait breathes; the eyes must breathe with it
  scene.add(breathing);

  const texture = new THREE.Texture(image);
  texture.flipY = false; // sampled in image pixels, y down
  texture.needsUpdate = true;
  texture.minFilter = THREE.LinearFilter;
  texture.generateMipmaps = false;

  const eyes = EYES.map((eye) => {
    const x0 = eye.upper[0][0];
    const x1 = eye.upper.at(-1)[0];
    const shared = {
      u_anchor: { value: new THREE.Vector2(...ANCHOR) },
      u_breath: { value: 0 },
      u_pose: { value: new THREE.Vector3() },
      u_span: { value: new THREE.Vector2(x0, x1) },
      u_upper: { value: knotsFrom(eye.upper, x0, x1) },
      u_lower: { value: knotsFrom(eye.lower, x0, x1) },
      u_blink: { value: 0 },
    };
    // reflection of the light lands on the painted highlight: light = 2(n·v)n − v
    const shine = directionTo(eye, eye.highlight);
    const light = shine.clone().multiplyScalar(2 * shine.z).sub(new THREE.Vector3(0, 0, 1)).normalize();
    const rest = directionTo(eye, eye.iris);

    const ballMaterial = new THREE.ShaderMaterial({
      uniforms: {
        ...shared,
        u_axis: { value: rest.clone() },
        u_light: { value: light },
        u_irisAngle: { value: Math.asin(Math.min(0.95, eye.irisRadius / eye.radius)) },
        u_pupil: { value: eye.pupil },
        u_scleraColour: { value: new THREE.Vector3(...eye.colours.sclera).divideScalar(255) },
        u_irisColour: { value: new THREE.Vector3(...eye.colours.iris).divideScalar(255) },
        u_pupilColour: { value: new THREE.Vector3(...eye.colours.pupil).divideScalar(255) },
      },
      vertexShader: VERTEX_SHADER,
      fragmentShader: EYEBALL_SHADER,
      transparent: true,
      depthTest: false,
    });
    const ball = new THREE.Mesh(new THREE.SphereGeometry(eye.radius, 64, 48), ballMaterial);
    ball.position.set(eye.centre[0], -eye.centre[1], 0);
    ball.renderOrder = 1;

    const top = Math.min(...eye.upper.map(([, y]) => y)) - 2;
    const bottom = Math.max(...eye.lower.map(([, y]) => y)) + 3;
    const lidMaterial = new THREE.ShaderMaterial({
      uniforms: {
        ...shared,
        u_image: { value: texture },
        u_size: { value: new THREE.Vector2(image.naturalWidth, image.naturalHeight) },
      },
      vertexShader: VERTEX_SHADER,
      fragmentShader: LID_SHADER,
      transparent: true,
      depthTest: false,
    });
    const lid = new THREE.Mesh(new THREE.PlaneGeometry(x1 - x0 + 4, bottom - top), lidMaterial);
    lid.position.set((x0 + x1) / 2, -(top + bottom) / 2, eye.radius + 10);
    lid.renderOrder = 2;

    breathing.add(ball, lid);
    return { eye, rest, shared, ballMaterial };
  });

  function resize() {
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(canvas.clientWidth, canvas.clientHeight, false);
  }
  const resizeObserver = new ResizeObserver(resize);
  resizeObserver.observe(canvas);
  resize();

  const gaze = new THREE.Vector3();
  return {
    // pose: {breath, dx, dy, tilt} as the portrait uses it; blink: 0…1;
    // look: {x, y} glance in eyeball radii (y up)
    render({ breath, dx, dy, tilt }, blink, look) {
      // shown = anchor + (1 + breath)·R(tilt)·(p − anchor) + shift, in scene coordinates (y up)
      const scale = 1 + breath;
      const [ax, ay] = [ANCHOR[0], -ANCHOR[1]];
      const cos = Math.cos(tilt);
      const sin = Math.sin(tilt);
      breathing.scale.set(scale, scale, 1);
      breathing.rotation.z = -tilt;
      breathing.position.set(
        ax + dx - scale * (ax * cos + ay * sin),
        ay - dy - scale * (-ax * sin + ay * cos),
        0,
      );
      for (const { rest, shared, ballMaterial } of eyes) {
        shared.u_breath.value = breath;
        shared.u_pose.value.set(dx, dy, tilt);
        shared.u_blink.value = blink;
        gaze.set(rest.x + look.x, rest.y + look.y, rest.z).normalize();
        ballMaterial.uniforms.u_axis.value.copy(gaze);
      }
      renderer.render(scene, camera);
    },
    dispose() {
      resizeObserver.disconnect();
      texture.dispose();
      scene.traverse((node) => {
        node.geometry?.dispose();
        node.material?.dispose();
      });
      renderer.dispose();
      renderer.forceContextLoss();
    },
  };
}
