// A pen that draws on a texture of the graphics card. It has the part of the 2D canvas that the stage uses, with the same
// names and the same result, but the card gets the whole picture in a few orders instead of one for each thing: a village
// has thousands of them, and on a phone that was most of the time of a frame.
// A picture is read when it is drawn for the first time. Who changes it later has to make another one.

const HEAD = "#version 300 es\nprecision highp float;\nprecision highp int;\n";
/** How many pictures one order can use. Number 0 is a colour without a picture. */
const BOOKS = 7;
const VERTEX = `${HEAD}
layout(location = 0) in vec4 place;
layout(location = 1) in vec4 from;
layout(location = 2) in vec4 tint;
layout(location = 3) in vec2 how;
uniform vec2 size;
flat out vec4 box, part, colour;
flat out float alpha;
flat out int book;
out vec2 at;
void main() {
  vec2 p = mix(floor(place.xy), ceil(place.zw), vec2(gl_VertexID & 1, gl_VertexID >> 1));
  at = from.xy + (p - place.xy) / (place.zw - place.xy) * (from.zw - from.xy);
  box = place;
  part = vec4(min(from.xy, from.zw), max(from.xy, from.zw) - .001);
  // A canvas keeps these in eight bits, and here they are the same.
  colour = floor(vec4(tint.rgb * tint.a, tint.a) * how.x * 255. + .5) / 255.;
  alpha = floor(how.x * 255. + .5) / 255.;
  book = int(how.y);
  gl_Position = vec4(p / size * 2. - 1., 0., 1.);
}`;
const FRAGMENT = `${HEAD}
uniform sampler2D books[${BOOKS}];
flat in vec4 box, part, colour;
flat in float alpha;
flat in int book;
in vec2 at;
out vec4 paint;
void main() {
  // The part of this pixel that the rectangle covers.
  vec2 over = clamp(min(box.zw, gl_FragCoord.xy + .5) - max(box.xy, gl_FragCoord.xy - .5), 0., 1.);
  ivec2 p = ivec2(floor(clamp(at - .001, part.xy, part.zw)));
  vec4 c = vec4(0.);
  ${Array.from({ length: BOOKS }, (_, i) => `if (book == ${i + 1}) c = texelFetch(books[${i}], p, 0);`).join("\n  else ")}
  paint = (book == 0 ? colour : c * alpha) * (over.x * over.y);
}`;

/** Numbers of each rectangle: where it goes, the part of the picture, its colour, its alpha and its book. */
const WORDS = 11;
const MOST = 8192;
/** Pictures with sides up to this share one texture. */
const SMALL = 300;

const parser = () => Object.assign(document.createElement("canvas"), { width: 1, height: 1 }).getContext("2d");
let reader = null;
const numbers = new Map();
/** A colour of CSS as red, green, blue and alpha in one number. */
function number(text) {
  let found = numbers.get(text);
  if (found === undefined) {
    reader ??= parser();
    reader.fillStyle = "#000";
    reader.fillStyle = text;
    const hex = reader.fillStyle;
    const channels = hex.startsWith("#")
      ? [1, 3, 5].map((i) => Number.parseInt(hex.slice(i, i + 2), 16))
      : hex.match(/[\d.]+/g).map(Number);
    const [r, g, b, a = 1] = channels;
    found = (r | (g << 8) | (b << 16) | (Math.round(a * 255) << 24)) >>> 0;
    if (numbers.size > 500) numbers.clear();
    numbers.set(text, found);
  }
  return found;
}

/** `program(vertex, fragment)` makes one. Gives `surface()`, something like a canvas whose picture is `surface().texture`. */
export function create(gl, program, density) {
  const made = program(VERTEX, FRAGMENT);
  const uniform = (name) => gl.getUniformLocation(made, name);
  const sized = uniform("size");
  gl.useProgram(made);
  gl.uniform1iv(
    uniform("books"),
    Array.from({ length: BOOKS }, (_, i) => i),
  );
  const shape = gl.createVertexArray();
  const buffer = gl.createBuffer();
  gl.bindVertexArray(shape);
  gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
  for (const [i, [many, kind, whole, from]] of [
    [4, gl.FLOAT, false, 0],
    [4, gl.FLOAT, false, 16],
    [4, gl.UNSIGNED_BYTE, true, 32],
    [2, gl.FLOAT, false, 36],
  ].entries()) {
    gl.enableVertexAttribArray(i);
    gl.vertexAttribPointer(i, many, kind, whole, WORDS * 4, from);
    gl.vertexAttribDivisor(i, 1);
  }
  gl.bindVertexArray(null);

  const textures = new Set();
  const texture = (wide, high) => {
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    for (const key of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, key, gl.CLAMP_TO_EDGE);
    for (const key of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, key, gl.NEAREST);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, wide, high, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    textures.add(t);
    return t;
  };
  // Small pictures are put side by side in rows. When there is no more room, all of them are read again.
  const side = density > 1 ? 2048 : 1024;
  let shelf = null;
  let known = new WeakMap();
  const surfaces = [];
  function read(picture) {
    const { width, height } = picture;
    const small = width <= SMALL && height <= SMALL;
    if (small) {
      shelf ??= { texture: texture(side, side), x: 0, y: 0, high: 0 };
      if (shelf.x + width > side) Object.assign(shelf, { x: 0, y: shelf.y + shelf.high, high: 0 });
      if (shelf.y + height > side) {
        for (const s of surfaces) s.flush();
        Object.assign(shelf, { x: 0, y: 0, high: 0 });
        const large = known;
        known = new WeakMap();
        for (const own of owners) if (large.has(own)) known.set(own, large.get(own));
      }
    }
    const spot = small
      ? { texture: shelf.texture, x: shelf.x, y: shelf.y, width, height }
      : { texture: texture(width, height), x: 0, y: 0, width, height };
    if (small) Object.assign(shelf, { x: shelf.x + width, high: Math.max(shelf.high, height) });
    else owners.push(picture);
    gl.bindTexture(gl.TEXTURE_2D, spot.texture);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, spot.x, spot.y, gl.RGBA, gl.UNSIGNED_BYTE, picture);
    known.set(picture, spot);
    return spot;
  }
  /** The large pictures. They are few: the sheet and the ground of each season. */
  const owners = [];

  function surface() {
    const floats = new Float32Array(MOST * WORDS);
    const words = new Uint32Array(floats.buffer);
    const frame = gl.createFramebuffer();
    const books = [];
    let [width, height, picture, count, empty, stale] = [0, 0, null, 0, false, true];
    // Where the pen is: a scale and a place, as nothing here is ever turned. `box` is what it may paint, or null.
    let [a, d, e, f] = [1, 1, 0, 0];
    let [alpha, style, colour, box, wish] = [1, "#000000", 0xff000000, null, null];
    const stack = [];

    function flush() {
      if (!count && !empty) return;
      gl.bindFramebuffer(gl.FRAMEBUFFER, frame);
      if (stale) {
        // Another size. Like a canvas, it is empty after that.
        gl.deleteTexture(picture);
        textures.delete(picture);
        picture = texture(width, height);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, picture, 0);
        [stale, empty] = [false, true];
      }
      gl.viewport(0, 0, width, height);
      if (empty) {
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        empty = false;
      }
      if (count) {
        gl.useProgram(made);
        gl.uniform2f(sized, width, height);
        // Also the places without a book: what is drawn on now may still be there.
        for (let i = 0; i < BOOKS; i++) {
          gl.activeTexture(gl.TEXTURE0 + i);
          gl.bindTexture(gl.TEXTURE_2D, books[i] ?? null);
        }
        gl.activeTexture(gl.TEXTURE0);
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
        gl.bindVertexArray(shape);
        gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
        gl.bufferData(gl.ARRAY_BUFFER, floats.subarray(0, count * WORDS), gl.STREAM_DRAW);
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, count);
        gl.bindVertexArray(null);
        gl.disable(gl.BLEND);
        count = 0;
      }
      books.length = 0;
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    }
    // Numbers go straight to the list, and never through an array or a call: there are thousands of them in each frame.
    /** Ends the rectangle that was just written: `book` is 0 for a colour. */
    function put(book) {
      const i = count * WORDS;
      // From left to right and from top to bottom: a negative scale turns the picture to the other side.
      for (let k = i; k < i + 2; k++)
        if (floats[k] > floats[k + 2]) {
          for (let n = k; n < k + 8; n += 4) {
            const other = floats[n];
            floats[n] = floats[n + 2];
            floats[n + 2] = other;
          }
        }
      if (box)
        for (let k = 0; k < 2; k++) {
          const from = floats[i + k];
          const to = floats[i + k + 2];
          const part = (floats[i + k + 6] - floats[i + k + 4]) / (to - from);
          if (from < box[k]) {
            floats[i + k] = box[k];
            floats[i + k + 4] += (box[k] - from) * part;
          }
          if (to > box[k + 2]) {
            floats[i + k + 2] = box[k + 2];
            floats[i + k + 6] += (box[k + 2] - to) * part;
          }
        }
      // What is out of the picture costs nothing.
      if (!(floats[i + 2] > floats[i] && floats[i + 3] > floats[i + 1])) return;
      if (floats[i + 2] <= 0 || floats[i + 3] <= 0 || floats[i] >= width || floats[i + 1] >= height) return;
      words[i + 8] = colour;
      floats[i + 9] = alpha;
      floats[i + 10] = book;
      if (++count === MOST) flush();
    }
    const pen = {
      imageSmoothingEnabled: false,
      get fillStyle() {
        return style;
      },
      set fillStyle(to) {
        if (to === style) return;
        style = to;
        colour = number(to);
      },
      get globalAlpha() {
        return alpha;
      },
      set globalAlpha(to) {
        if (to >= 0 && to <= 1) alpha = to;
      },
      setTransform(...to) {
        [a, , , d, e, f] = to;
      },
      translate(x, y) {
        e += a * x;
        f += d * y;
      },
      scale(x, y) {
        a *= x;
        d *= y;
      },
      save() {
        stack.push([a, d, e, f, alpha, style, colour, box, pen.imageSmoothingEnabled]);
      },
      restore() {
        if (stack.length) [a, d, e, f, alpha, style, colour, box, pen.imageSmoothingEnabled] = stack.pop();
      },
      beginPath() {
        wish = null;
      },
      rect(x, y, w, h) {
        const [x0, x1, y0, y1] = [a * x + e, a * (x + w) + e, d * y + f, d * (y + h) + f];
        wish = [Math.min(x0, x1), Math.min(y0, y1), Math.max(x0, x1), Math.max(y0, y1)];
      },
      clip() {
        if (!wish) return;
        const [l, t, r, b] = box ?? wish;
        box = [Math.max(l, wish[0]), Math.max(t, wish[1]), Math.min(r, wish[2]), Math.min(b, wish[3])];
      },
      /** Always everything: nobody asks for less. */
      clearRect() {
        count = 0;
        books.length = 0;
        empty = true;
      },
      fillRect(x, y, w, h) {
        const i = count * WORDS;
        floats[i] = a * x + e;
        floats[i + 1] = d * y + f;
        floats[i + 2] = a * (x + w) + e;
        floats[i + 3] = d * (y + h) + f;
        put(0);
      },
      /** As in a canvas: where, or where and how large, or also the part of the picture before them. */
      drawImage(image, sx, sy, sw = image.width, sh = image.height, x, y, w, h) {
        if (h === undefined) return pen.drawImage(image, 0, 0, image.width, image.height, sx, sy, sw, sh);
        // The part that is out of the picture is not drawn.
        if (sx < 0 || sy < 0 || sx + sw > image.width || sy + sh > image.height) {
          const [l, t] = [Math.max(0, sx), Math.max(0, sy)];
          const [r, b] = [Math.min(image.width, sx + sw), Math.min(image.height, sy + sh)];
          if (!(r > l && b > t)) return;
          const [wide, high] = [w / sw, h / sh];
          return pen.drawImage(
            image,
            l,
            t,
            r - l,
            b - t,
            x + (l - sx) * wide,
            y + (t - sy) * high,
            (r - l) * wide,
            (b - t) * high,
          );
        }
        if (!(sw > 0 && sh > 0)) return;
        const spot = known.get(image) ?? read(image);
        let book = books.indexOf(spot.texture) + 1;
        if (!book) {
          if (books.length === BOOKS) flush();
          book = books.push(spot.texture);
        }
        const i = count * WORDS;
        floats[i] = a * x + e;
        floats[i + 1] = d * y + f;
        floats[i + 2] = a * (x + w) + e;
        floats[i + 3] = d * (y + h) + f;
        floats[i + 4] = spot.x + sx;
        floats[i + 5] = spot.y + sy;
        floats[i + 6] = spot.x + sx + sw;
        floats[i + 7] = spot.y + sy + sh;
        put(book);
      },
    };
    const own = {
      flush,
      getContext: () => pen,
      get texture() {
        return picture;
      },
      get width() {
        return width;
      },
      set width(to) {
        [width, stale] = [to, true];
      },
      get height() {
        return height;
      },
      set height(to) {
        [height, stale] = [to, true];
      },
      free() {
        gl.deleteFramebuffer(frame);
      },
    };
    surfaces.push(own);
    return own;
  }

  return {
    surface,
    free() {
      for (const s of surfaces) s.free();
      for (const t of textures) gl.deleteTexture(t);
      gl.deleteBuffer(buffer);
      gl.deleteVertexArray(shape);
    },
  };
}
