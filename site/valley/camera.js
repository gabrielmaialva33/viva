// The camera: what part of the picture is on the screen. `zoom` is a whole number of screen pixels for each pixel of the
// drawing, except while it goes from one to another.
const dpr = () => window.devicePixelRatio || 1;

/** `opening` is the first window. While it is open, the whole island is seen beside it. */
export function create(canvas, { bounds, still, opening }) {
  const cam = { x: 0, y: 0, zoom: 2, to: null, at: null };
  let way = null; // what is left of a move that the page asked for
  /** The size of the picture, in its own pixels. Two more than what fits, because its corner moves less than a pixel. */
  let size = { w: 1, h: 1 };
  function resize() {
    const [w, h] = [Math.round(innerWidth * dpr()), Math.round(innerHeight * dpr())];
    if (canvas.width !== w || canvas.height !== h) Object.assign(canvas, { width: w, height: h });
    size = { w: Math.ceil(w / cam.zoom) + 2, h: Math.ceil(h / cam.zoom) + 2 };
  }
  function fit() {
    if (!opening.hidden) return show();
    const [w, h] = [innerWidth * dpr(), (innerHeight - 110) * dpr()];
    const whole = Math.floor(Math.min(w / (bounds.right - bounds.left), h / (bounds.bottom - bounds.top + 60)));
    cam.to = null;
    // Near enough to see who is who, and a grown village still fits: on a small screen that is from farther away.
    const near = Math.min(2.2, innerWidth / 180, innerHeight / 175);
    cam.zoom = Math.max(whole, Math.ceil(near * dpr()), 1);
    resize();
  }
  /** The whole island, in the part of the screen that the first window leaves free. */
  function show() {
    const box = opening.getBoundingClientRect();
    // The window leaves room above it or beside it: a phone on its side has nothing above.
    const tall = innerWidth * box.top > (innerWidth - box.right) * innerHeight;
    const [w, h] = tall ? [innerWidth, box.top] : [innerWidth - box.right, innerHeight];
    const [wide, high] = [bounds.right - bounds.left + 20, bounds.bottom - bounds.top + 130];
    cam.zoom = Math.max(1, Math.floor(Math.min(w / wide, h / high) * dpr()));
    const k = dpr() / cam.zoom;
    cam.x = (bounds.left + bounds.right) / 2 - (tall ? 0 : (box.right / 2) * k);
    cam.y = bounds.top - 45 + high / 2 + (tall ? ((innerHeight - box.top) / 2) * k : 0);
    resize();
  }
  const corner = () => ({
    x: cam.x - canvas.width / cam.zoom / 2,
    y: cam.y - canvas.height / cam.zoom / 2,
  });
  function keep() {
    cam.x = Math.min(bounds.right, Math.max(bounds.left, cam.x));
    cam.y = Math.min(bounds.bottom, Math.max(bounds.top, cam.y));
  }
  function zoom(by, at = { clientX: innerWidth / 2, clientY: innerHeight / 2 }) {
    const to = Math.min(Math.ceil(6 * dpr()), Math.max(1, Math.round(cam.to ?? cam.zoom) + by));
    if (still) return scale(to, at);
    cam.to = to;
    cam.at = at;
  }
  /** Change the zoom with a point of the screen in its place. */
  function scale(to, at) {
    const before = point(at);
    cam.zoom = to;
    resize();
    const after = point(at);
    cam.x += before.x - after.x;
    cam.y += before.y - after.y;
    keep();
  }
  /** The zoom goes to its whole number little by little. */
  function glide(passed) {
    if (way) {
      const k = still ? 1 : Math.min(1, passed * 12);
      cam.x += way.x * k;
      cam.y += way.y * k;
      way = Math.hypot(way.x, way.y) < 0.5 ? null : { x: way.x * (1 - k), y: way.y * (1 - k) };
      keep();
    }
    if (!cam.to) return;
    const left = cam.to - cam.zoom;
    const done = Math.abs(left) < 0.02;
    scale(done ? cam.to : cam.zoom + left * Math.min(1, passed * 14), cam.at);
    if (done) cam.to = null;
  }
  /** From the screen to the picture. */
  function point({ clientX, clientY }) {
    const c = corner();
    const k = dpr() / cam.zoom;
    return { x: c.x + clientX * k, y: c.y + clientY * k };
  }
  return {
    cam,
    point,
    corner,
    keep,
    zoom,
    glide,
    fit,
    /** The window has another size. Who plays keeps the zoom. */
    resized() {
      if (!opening.hidden) return show();
      resize();
      keep();
    },
    /** Move by some pixels of the page, little by little. */
    shift(x, y) {
      way = { x: (x * dpr()) / cam.zoom, y: (y * dpr()) / cam.zoom };
    },
    /** A finger on the valley stops what was moving. */
    rest() {
      way = null;
    },
    /** Pixels of the drawing in a pixel of the page. */
    get grain() {
      return dpr() / cam.zoom;
    },
    get size() {
      return size;
    },
    /** From the picture to the screen. */
    onScreen(p) {
      const c = corner();
      const k = cam.zoom / dpr();
      return { x: (p.x - c.x) * k, y: (p.y - c.y) * k };
    },
  };
}
