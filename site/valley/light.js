// The light of the valley. The stage draws two small pictures with the pens of pen.js: the colours, and the relief, which says where each pixel looks at.
// Here each pixel is lit again by the sun, the moon and the lamps, and only then it is made as large as the screen.
import { remember, setting } from "./keep.js";
import { create as pens } from "./pen.js";

// Relief: red and green are the normal to the right and to the top of the screen. Blue is what the pixel is:
export const PLAIN = 0;
export const UNLIT = 64;
export const WATER = 128;
export const GLOWS = 255;

const hex = (text) => [1, 3, 5].map((i) => Number.parseInt(text.slice(i, i + 2), 16) / 255);
// The hours of a day: when, the light from everywhere, the light of the sun or the moon, the sky from top to bottom, its clouds,
// and how much of a night it is.
const HOURS = [
  [0.0, [0.72, 0.6, 0.8], [0.5, 0.3, 0.2], "#f7a6c8", "#ffd9b8", "#fff0dc", 0.25],
  [0.1, [0.75, 0.74, 0.83], [0.42, 0.34, 0.24], "#ffaff3", "#ffd6ee", "#fff2fb", 0],
  [0.35, [0.77, 0.77, 0.83], [0.34, 0.33, 0.28], "#ff9fee", "#ffc6f5", "#ffe9fb", 0],
  [0.58, [0.74, 0.71, 0.77], [0.42, 0.33, 0.2], "#ffa4e0", "#ffd0cf", "#fff0e2", 0],
  [0.68, [0.68, 0.58, 0.7], [0.46, 0.27, 0.15], "#e06fb0", "#ffb27d", "#ffd9a0", 0.3],
  [0.76, [0.42, 0.37, 0.64], [0.16, 0.14, 0.26], "#54348c", "#a95aa8", "#c883bb", 0.85],
  [0.82, [0.35, 0.35, 0.64], [0.15, 0.18, 0.32], "#241b57", "#4a3486", "#6a50a6", 1],
  [0.94, [0.36, 0.36, 0.64], [0.15, 0.18, 0.3], "#2a1f60", "#57398c", "#7757a8", 1],
  [1.0, [0.72, 0.6, 0.8], [0.5, 0.3, 0.2], "#f7a6c8", "#ffd9b8", "#fff0dc", 0.25],
].map(([at, all, sun, top, low, cloud, night]) => ({
  at,
  all,
  sun,
  top: hex(top),
  low: hex(low),
  cloud: hex(cloud),
  night,
}));

/** The light at a part of the day, from 0 at dawn to 1 at the next one. */
export function hour(day) {
  const i = HOURS.findIndex((h) => h.at > day);
  const [a, b] = [HOURS[i - 1], HOURS[i]];
  const k = (day - a.at) / (b.at - a.at);
  const mix = (key) => a[key].map((v, j) => v + (b[key][j] - v) * k);
  // The sun goes from the left to the right of the screen, and then the moon does the same.
  const moon = day > 0.74 && day < 0.985;
  const way = moon ? (day - 0.74) / 0.245 : ((day + 0.015) % 1) / 0.755;
  const turn = Math.PI * (0.9 - way * 0.8);
  const from = [Math.cos(turn), 0.25 + Math.sin(turn) * 0.45, 0.45];
  const long = Math.hypot(...from);
  return {
    all: mix("all"),
    sun: mix("sun"),
    top: mix("top"),
    low: mix("low"),
    cloud: mix("cloud"),
    night: a.night + (b.night - a.night) * k,
    from: from.map((v) => v / long),
    moon,
  };
}

export const LAMPS = 64;
const NONE = [0, 0, 0, 0];
const HEAD = "#version 300 es\nprecision highp float;\n";
const CORNERS = `${HEAD}void main() { gl_Position = vec4(vec2(gl_VertexID & 1, gl_VertexID >> 1) * 4. - 1., 0., 1.); }`;
const LIT = `${HEAD}
uniform sampler2D scene, relief;
uniform vec2 size, view;
uniform float time, night, flash, density;
uniform vec3 all, sun, from, top, low, cloud;
uniform vec4 lamp[${LAMPS}];
uniform vec3 tint[${LAMPS}];
uniform int lamps;
uniform vec4 veil, ember;
layout(location = 0) out vec4 lit;
layout(location = 1) out vec4 glow;
const vec3 UP = vec3(0., .866, .5);
float hash(vec2 p) { p = fract(p * vec2(.1031, .1030)); p += dot(p, p.yx + 33.33); return fract((p.x + p.y) * p.x * 7.13); }
float soft(vec2 p) {
  vec2 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f);
  return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + 1.), f.x), f.y);
}
float cloudy(vec2 p) { return soft(p) * .5 + soft(p * 2.1 + 7.) * .28 + soft(p * 4.3 + 3.) * .15 + soft(p * 8.9) * .07; }
float grid(ivec2 p) { // an ordered pattern from 0 to 1, for bands of colour that melt into each other
  int v = 0; ivec2 q = ivec2(p.x ^ p.y, p.y);
  for (int i = 0; i < 3; i++) v |= (((q.x >> i) & 1) << (5 - 2 * i)) | (((q.y >> i) & 1) << (4 - 2 * i));
  return (float(v) + .5) / 64.;
}
vec3 sky(ivec2 p, out float star) {
  float y = float(p.y) / size.y;
  float band = floor(y * 14. + grid(p)) / 14.;
  vec3 c = mix(top, low, band);
  // Under the island there is a sea of clouds, which moves less than the island.
  vec2 s = (vec2(p) / density + floor(view * .22)) * vec2(.011, .026) + vec2(time * .012, 0.);
  float d = cloudy(s) + (y - .55) * .34;
  float e = cloudy(s + vec2(.05, .16)) + (y - .55) * .34;
  if (d > .53) c = mix(c, cloud, .38);
  if (d > .6) c = mix(c, cloud, .5);
  if (d > .66 && e < d + .015) c = mix(c, cloud, .7);
  vec2 stars = vec2(p) / density + floor(view * .08);
  vec2 cell = floor(stars / 23.);
  vec2 at = floor(stars - cell * 23.);
  vec2 here = floor(vec2(hash(cell), hash(cell + 9.)) * 22.);
  float big = step(.82, hash(cell + 4.));
  bool on = at == here || (big > .5 && abs(at.x - here.x) + abs(at.y - here.y) <= 1.);
  star = on && d < .53 ? night * (.55 + .45 * sin(time * 1.7 + hash(cell + 2.) * 40.)) * step(.35, hash(cell + 1.)) : 0.;
  return c + star * vec3(.9, .85, 1.);
}
// Where a pixel looks at and what it is. What is drawn half transparent over nothing has its own numbers back first.
vec4 shape(ivec2 p) {
  vec4 r = texelFetch(relief, p, 0);
  if (r.a > 0. && r.a < 1.) r.rgb = floor(min(r.rgb / r.a, 1.) * 255. + .5) / 255.;
  return r;
}
void surface() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec2 world = vec2(p) / density + floor(view);
  vec4 r = shape(p);
  int kind = r.a < .5 ? 1 : int(r.b * 255. + .5) / 64;
  bool water = kind == 2;
  ivec2 q = p;
  if (water) {
    q.x += int(round(sin(world.y * .8 + time * 2.1 + sin(world.x * .11) * 2.) * .7 * density));
    vec4 o = shape(q);
    if (int(o.b * 255. + .5) / 64 != 2) q = p;
  }
  vec4 c = texelFetch(scene, q, 0);
  float star = 0.;
  vec3 behind = c.a < .999 ? sky(p, star) : vec3(0.);
  glow = vec4(star * vec3(.5, .5, .7), 1.);
  lit = vec4(behind, 1.);
  if (c.a < .004) return;
  if (kind == 1) { lit.rgb = c.rgb + behind * (1. - c.a); return; }
  vec3 n = vec3(r.rg * 2. - 1., 0.);
  n.z = sqrt(max(.02, 1. - dot(n.xy, n.xy)));
  float flatly = max(dot(UP, from), .3);
  vec3 light = all + sun * min(max(dot(n, from), 0.) / flatly, 1.8);
  // The shade of clouds that are out of the screen goes over the land.
  float over = smoothstep(.5, .6, cloudy(world * vec2(.0042, .0084) + vec2(time * .016, time * .005)));
  light *= 1. - over * .17 * (1. - night);
  vec3 shine = vec3(0.);
  for (int i = 0; i < lamps; i++) {
    vec2 d = lamp[i].xy - vec2(p) / density;
    vec2 g = vec2(d.x, d.y * 1.75);
    float far = length(g) / lamp[i].z;
    if (far >= 1.) continue;
    float fade = (1. - far * far); fade *= fade;
    fade = floor(fade * 9. + grid(density > 1. ? p + ivec2(view * density) : p)) / 9.;
    vec3 to = normalize(vec3(d.x, -d.y + lamp[i].w * .5, lamp[i].w));
    shine += tint[i] * fade * (.3 + .9 * max(dot(n, to), 0.));
  }
  // Many lamps together do not become white.
  shine = shine * 1.15 / (1. + max(shine.r, max(shine.g, shine.b)) * .75);
  light += shine + flash * vec3(.55, .6, .9) * (.5 + max(dot(n, normalize(vec3(-.3, .8, .4))), 0.));
  // A lamp also shows its own colour, so violet ground does not turn it into pink.
  float pale = dot(c.rgb, vec3(.3, .55, .15));
  vec3 colour = c.rgb * (light - shine * .45) + shine * pale * .5;
  if (water) {
    // What stands on the bank is seen again in the water, upside down.
    for (int i = 1; i < 30 * int(density); i++) {
      vec4 o = shape(q - ivec2(0, i));
      int k = int(o.b * 255. + .5) / 64;
      if (o.a < .5 || k == 2) continue;
      if (k == 1) break;
      vec4 m = texelFetch(scene, q - ivec2(0, i * 2), 0);
      vec3 seen = m.rgb * (all + sun) * vec3(.72, .86, 1.);
      if (int(shape(q - ivec2(0, i * 2)).b * 255. + .5) / 64 == 3) { seen = m.rgb * (1. + night * .5); glow.rgb += m.rgb * night * .2; }
      if (m.a > .9) colour = mix(colour, seen, .5 * (1. - float(i) / (30. * density)));
      break;
    }
    float ripple = soft(world * vec2(.16, .42) + vec2(time * .7, -time * .4)) * soft(world * vec2(.31, .7) - vec2(time * .5, time * .2));
    vec3 bright = sun * 1.9 + top * .1;
    if (ripple > .6) { colour += bright * .6; glow.rgb += bright * .3; }
    else if (ripple > .5) colour += bright * .14;
    colour = mix(colour, mix(low, top, .5), .1);
  }
  if (kind == 3) { colour = c.rgb * mix(min(light, vec3(1.1)), vec3(1.), night); glow.rgb += c.rgb * c.rgb * night * .55; }
  glow.rgb += max(colour - .96, 0.) * .5;
  lit.rgb = colour + behind * (1. - c.a);
}
// Only in the film. veil: the middle of a clearing in the mist, how wide it is, and how thick the mist. ember: a light in the
// air, how far it goes and how strong it is. Both in pixels of the picture.
void main() {
  surface();
  if (veil.w + ember.w <= 0.) return;
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec2 world = vec2(p) / density + floor(view);
  float star;
  vec3 behind = sky(p, star);
  float m = cloudy(world * vec2(.012, .026) + vec2(time * .03, -time * .012));
  float far = (length((world - veil.xy) * vec2(1., 1.75)) - veil.z) / 110. + (m - .5) * 3.;
  float thick = floor(clamp(far, 0., 1.) * 7. + grid(p)) / 7. * veil.w;
  vec2 to = (world - ember.xy) * vec2(1., 1.25);
  float warm = ember.w / (1. + dot(to, to) / (ember.z * ember.z));
  warm = floor(warm * 14. + grid(p)) / 14.;
  vec3 mist = mix(low, cloud, floor(m * 6. + grid(p + 3)) / 6.);
  float hides = smoothstep(.5, 1., thick);
  lit.rgb = mix(mix(lit.rgb, mist, smoothstep(0., .5, thick) * .9), behind, hides);
  glow.rgb = mix(glow.rgb, star * vec3(.5, .5, .7), smoothstep(0., .6, thick));
  // In the mist it is a light in the air. Over clear ground it only makes the colours warmer.
  lit.rgb += warm * mix(lit.rgb * vec3(1.5, 1.1, .5) + .05, vec3(1., .66, .3) * (.35 + .65 * m), veil.w);
  glow.rgb += warm * warm * vec3(.5, .3, .1);
}`;
const BLUR = `${HEAD}
uniform sampler2D from; uniform vec2 way; uniform vec2 size; out vec4 colour;
void main() {
  vec2 uv = gl_FragCoord.xy / size; vec3 sum = texture(from, uv).rgb * .2;
  for (int i = 1; i < 6; i++) { float w = .16 * exp(-float(i * i) * .09); sum += (texture(from, uv + way * float(i) * 1.5).rgb + texture(from, uv - way * float(i) * 1.5).rgb) * w; }
  colour = vec4(sum, 1.);
}`;
const SCREEN = `${HEAD}
uniform sampler2D lit, bloom; uniform vec2 size, screen, shift; uniform float zoom, time, night, rays, focus; uniform vec3 sun, from; out vec4 colour;
uniform float density;
float hash(float n) { return fract(sin(n * 12.9898) * 43758.5453); }
float soft(float x) { float i = floor(x), f = fract(x); f = f * f * (3. - 2. * f); return mix(hash(i), hash(i + 1.), f); }
// A screen pixel covers at most four texels on either axis. Combine neighbours in pairs
// with the linear sampler, weighting them by the length of the overlap.
vec3 average(vec2 p) {
  float span = 1. / zoom;
  vec2 start = p - .5 * span, first = floor(start);
  vec2 a = 1. - fract(start);
  vec2 b = min(vec2(1.), span - a);
  vec2 rest = max(vec2(0.), span - a - b);
  vec2 u = (first + .5 + b / (a + b)) / size;
  vec2 v = (first + 2.5 + max(vec2(0.), rest - 1.) / max(vec2(1.), rest)) / size;
  vec2 t = rest / span;
  return mix(mix(texture(lit, u).rgb, texture(lit, vec2(v.x, u.y)).rgb, t.x),
             mix(texture(lit, vec2(u.x, v.y)).rgb, texture(lit, v).rgb, t.x), t.y);
}
void main() {
  vec2 at = vec2(gl_FragCoord.x, screen.y - gl_FragCoord.y);
  vec2 p = at / zoom + shift;
  // Large pixels with a clean border, also while the zoom is between two whole numbers.
  if (zoom < 1.) colour = vec4(average(p), 1.);
  else colour = vec4(texture(lit, (floor(p - .5) + .5 + clamp((fract(p - .5) - .5) * zoom + .5, 0., 1.)) / size).rgb, 1.);
  vec2 o = at / screen;
  if (focus > 0.) { // like a photograph of something small: only the middle is sharp
    float away = smoothstep(.24, .5, abs(o.y - .5)) * focus;
    if (away > .01) {
      vec3 sum = vec3(0.); float many = 0.;
      for (int a = 0; a < 20; a++) { float t = float(a) * 2.4, l = sqrt(float(a) / 20.) * 3.2 * away * density; sum += texture(lit, (p + vec2(cos(t), sin(t)) * l) / size).rgb; many += 1.; }
      colour.rgb = mix(colour.rgb, sum / many, min(1., away * 2.));
    }
  }
  colour.rgb += texture(bloom, p / size).rgb * 1.15;
  // Rays of the sun when it is low.
  float a = o.x * screen.x / screen.y * (from.x < 0. ? 1. : -1.) + o.y * .55;
  float ray = soft(a * 7. + time * .03) * soft(a * 17. - time * .05);
  colour.rgb += sun * ray * rays * (1. - o.y * .8) * .55;
  vec2 v = o - .5;
  colour.rgb *= 1. - dot(v, v) * (.22 + night * .35);
}`;

/** Without a graphics card this would be slow, and then the plain picture is better. It asks with another canvas, because one
 * that was used for WebGL once cannot be used for anything else. */
function hasCard() {
  if (away()) return false;
  const gl = document.createElement("canvas").getContext("webgl2");
  if (!gl) return false;
  const info = gl.getExtension("WEBGL_debug_renderer_info");
  const name = String(gl.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : gl.RENDERER));
  gl.getExtension("WEBGL_lose_context")?.loseContext();
  return !/swiftshader|llvmpipe|software|basic render/i.test(name);
}

/** The pens of pen.js are only for computers with a mouse, where they were tried. The driver of a phone (Samsung Xclipse 550)
 * falls when it links their shader, and then the browser takes the card away from every page for some minutes. So all the others
 * draw on two canvases and send them. Where the pens fell once ("trying" was never taken back) they are never used again. */
const PENS = "valley-pens";
let trying = null;
/** Only asked by the page: the workers that paint the ground read this file too, and they have no screen. */
function fits() {
  if (!matchMedia("(hover: hover) and (pointer: fine)").matches || matchMedia("(any-pointer: coarse)").matches)
    return false;
  if (setting(PENS) === "trying" && !trying) remember(PENS, "no");
  return setting(PENS) !== "no";
}
/** Who closes the page while it opens did not see it fall. */
const left = () => trying && !trying.isContextLost() && remember(PENS, "");

/** When the card went away and did not come back. For some minutes the page does not ask for it, and uses the plain picture. */
const AWAY = "valley-card-away";
const away = () => Date.now() - Number(setting(AWAY)) < 600_000;
function without() {
  remember(AWAY, String(Date.now()));
  // A browser that keeps nothing would open the page again and again.
  if (away()) location.reload();
}

/** The pen of a flat canvas that the stage draws with, or draws from. Chrome on a phone gives them to the process of the card,
 * and there the thousands of small orders of one frame take 28 ms, more than all the rest. So they stay in the memory of the
 * processor. It was measured in Chrome on Android only, and the others keep their own way. */
const HOME = /android.*chrome/i.test(navigator.userAgent) ? { willReadFrequently: true } : undefined;
export const pencil = (canvas) => canvas.getContext("2d", HOME);

/** What to wait for before the page opens again. The page says it: to keep the valley as it is now. */
let keep = async () => {};
export const beforeReload = (wait) => {
  keep = wait;
};

/** The light on a canvas, or null where there is no WebGL 2 or no graphics card. */
let card;
export function create(canvas, density = 1) {
  card ??= hasCard();
  const gl =
    card &&
    canvas.getContext("webgl2", {
      alpha: false,
      antialias: false,
      depth: false,
    });
  if (!gl) return null;
  // A computer can take the graphics away, for example when it sleeps, and the sheets of pictures can go with them. So the
  // page opens again, but only when the valley is stored.
  let gone = 0;
  const lost = (e) => {
    e.preventDefault();
    gone = setTimeout(never, 4000);
  };
  const never = () => {
    if (document.hidden) gone = setTimeout(never, 4000);
    else keep().finally(without);
  };
  const restored = () => {
    clearTimeout(gone);
    keep().finally(() => location.reload());
  };
  canvas.addEventListener("webglcontextlost", lost);
  canvas.addEventListener("webglcontextrestored", restored);
  /** A program that the card does not take. When the card itself is gone, the page goes on without it. */
  const refused = (why) => {
    if (gl.isContextLost()) keep().finally(without);
    return new Error(why || "The graphics card is gone.");
  };
  const programs = [];
  const linked = (vertex, fragment) => {
    const made = gl.createProgram();
    programs.push(made);
    for (const [kind, code] of [
      [gl.VERTEX_SHADER, vertex],
      [gl.FRAGMENT_SHADER, fragment],
    ]) {
      const shader = gl.createShader(kind);
      gl.shaderSource(shader, code);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw refused(gl.getShaderInfoLog(shader));
      gl.attachShader(made, shader);
      gl.deleteShader(shader);
    }
    gl.linkProgram(made);
    if (!gl.getProgramParameter(made, gl.LINK_STATUS)) throw refused(gl.getProgramInfoLog(made));
    return made;
  };
  const program = (text) => {
    const made = linked(CORNERS, text);
    const places = new Map();
    const place = (name) => {
      if (!places.has(name)) places.set(name, gl.getUniformLocation(made, name));
      return places.get(name);
    };
    return {
      use(values) {
        gl.useProgram(made);
        let unit = 0;
        for (const [name, value] of Object.entries(values)) {
          if (value instanceof WebGLTexture) {
            gl.activeTexture(gl.TEXTURE0 + unit);
            gl.bindTexture(gl.TEXTURE_2D, value);
            gl.uniform1i(place(name), unit++);
          } else if (name === "lamps") gl.uniform1i(place(name), value);
          else if (typeof value === "number") gl.uniform1f(place(name), value);
          else if (name === "lamp") gl.uniform4fv(place(name), value);
          else gl[`uniform${name === "tint" ? 3 : value.length}fv`](place(name), value);
        }
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      },
    };
  };
  const [light, blur, screen] = [LIT, BLUR, SCREEN].map(program);
  const texture = (smooth) => {
    const made = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, made);
    for (const key of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, key, gl.CLAMP_TO_EDGE);
    for (const key of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER])
      gl.texParameteri(gl.TEXTURE_2D, key, smooth ? gl.LINEAR : gl.NEAREST);
    return made;
  };
  const [lit, bright, half, bloom] = [1, 1, 1, 1].map(texture);
  /** The two pictures that the stage draws: in colours and in relief. */
  const safe = fits();
  if (safe) {
    remember(PENS, "trying");
    trying = gl;
    addEventListener("pagehide", left, { once: true });
  }
  const drawn = safe ? pens(gl, linked, density) : null;
  const surfaces = drawn && [drawn.surface(), drawn.surface()];
  let frames = 0;
  const sent = drawn ? [] : [texture(0), texture(0)];
  const send = (t, picture) => {
    gl.bindTexture(gl.TEXTURE_2D, t);
    // As the canvas has it. `shape` in the shader gives the relief its own numbers back.
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, picture);
    return t;
  };
  const target = (...textures) => {
    const made = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, made);
    const points = textures.map((t, i) => {
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, t, 0);
      return gl.COLOR_ATTACHMENT0 + i;
    });
    gl.drawBuffers(points);
    return made;
  };
  const [onLit, onHalf, onBloom] = [target(lit, bright), target(half), target(bloom)];
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  let [w, h] = [0, 0];
  function resize(wide, high) {
    [w, h] = [wide, high];
    for (const [t, x, y] of [
      [lit, w, h],
      [bright, w, h],
      [half, (w / density) >> 1, (h / density) >> 1],
      [bloom, (w / density) >> 1, (h / density) >> 1],
    ]) {
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, x, y, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    }
  }
  /** `now` is what `hour` gives, and `lamp` and `tint` have four and three numbers for each lamp. */
  /** To draw over all of it. The card of a phone is told so, or it would read the old picture back first. */
  function over(frame, many = 1) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, frame);
    gl.invalidateFramebuffer(
      gl.FRAMEBUFFER,
      Array.from({ length: many }, (_, i) => gl.COLOR_ATTACHMENT0 + i),
    );
  }
  /** `pictures` are the two canvases of who has no `surfaces`. */
  function shine({
    pictures,
    view,
    shift,
    zoom,
    time,
    now,
    lamp,
    tint,
    lamps,
    flash,
    focus,
    veil = NONE,
    ember = NONE,
  }) {
    const [colours, heights] = surfaces ?? pictures;
    if (colours.width !== w || colours.height !== h) resize(colours.width, colours.height);
    for (const surface of surfaces ?? []) surface.flush();
    if (trying === gl && ++frames > 3 && !gl.isContextLost()) {
      trying = null;
      remember(PENS, "yes");
    }
    const scene = surfaces ? colours.texture : send(sent[0], colours);
    const relief = surfaces ? heights.texture : send(sent[1], heights);
    over(onLit, 2);
    gl.viewport(0, 0, w, h);
    const { all, sun, from, top, low, cloud, night } = now;
    light.use({
      scene,
      relief,
      size: [w, h],
      density,
      view,
      time,
      night,
      flash,
      all,
      sun,
      from,
      top,
      low,
      cloud,
      lamp,
      tint,
      lamps,
      veil,
      ember,
    });
    const small = [(w / density) >> 1, (h / density) >> 1];
    gl.viewport(0, 0, ...small);
    over(onHalf);
    blur.use({ from: bright, way: [1 / small[0], 0], size: small });
    over(onBloom);
    blur.use({ from: half, way: [0, 1 / small[1]], size: small });
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, canvas.width, canvas.height);
    const rays = now.moon ? 0 : Math.max(0, 1 - now.from[1] * 1.55);
    screen.use({
      lit,
      bloom,
      size: [w, h],
      screen: [canvas.width, canvas.height],
      shift: shift.map((v) => v * density),
      zoom: zoom / density,
      density,
      time,
      night,
      rays,
      focus,
      sun,
      from,
    });
  }
  function free() {
    clearTimeout(gone);
    canvas.removeEventListener("webglcontextlost", lost);
    canvas.removeEventListener("webglcontextrestored", restored);
    gl.useProgram(null);
    for (const buffer of [onLit, onHalf, onBloom]) gl.deleteFramebuffer(buffer);
    drawn?.free();
    for (const texture of [...sent, lit, bright, half, bloom]) gl.deleteTexture(texture);
    for (const program of programs) gl.deleteProgram(program);
  }
  return { shine, surfaces, free };
}
