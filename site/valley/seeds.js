// Each pair is the left edge and the width of one row, starting just below the shoot.
const portraits = {
  2: {
    shoot: [
      ".............gggg",
      "...........gggllg",
      "....gggg..ggllgg",
      ".....gllggglggg",
      "......ggglgg",
      "........gggg",
      "..........gg",
      "..........gg",
    ],
    rows: [
      [7, 14],
      [5, 18],
      [4, 20],
      [3, 22],
      [3, 22],
      [2, 24],
      [2, 24],
      [2, 24],
      [2, 24],
      [2, 24],
      [2, 24],
      [2, 24],
      [2, 24],
      [2, 24],
      [3, 22],
      [3, 22],
      [4, 20],
      [5, 18],
      [6, 16],
      [7, 14],
    ],
    face: [
      [8, 16, "kk........kk"],
      [8, 17, "kk........kk"],
      [8, 18, "kk........kk"],
      [8, 19, "kk........kk"],
      [6, 20, "ppp...kkkk...ppp"],
      [7, 21, "pp..........pp"],
    ],
    blink: [8, 18, "kk........kk"],
    feet: [
      [11, 17],
      [10, 18],
    ],
  },
  3: {
    shoot: [
      "....................gggg",
      "..................gggllg",
      ".................ggllllg",
      "......gggg......ggllllgg",
      "......gllggg...gglllggg",
      ".......glllggggglgggg",
      "........ggllggglgg",
      ".........gggllgg",
      "............gggg",
      "..............ggg",
      "...............gg",
      "...............gg",
    ],
    rows: [
      [11, 20],
      [9, 24],
      [7, 28],
      [6, 30],
      [5, 32],
      [5, 32],
      [4, 34],
      [4, 34],
      [3, 36],
      [3, 36],
      [3, 36],
      [3, 36],
      [3, 36],
      [3, 36],
      [3, 36],
      [3, 36],
      [3, 36],
      [3, 36],
      [3, 36],
      [3, 36],
      [3, 36],
      [4, 34],
      [4, 34],
      [5, 32],
      [5, 32],
      [6, 30],
      [7, 28],
      [8, 26],
      [9, 24],
      [11, 20],
    ],
    face: [
      [13, 24, "k..............k"],
      [12, 25, "kkk............kkk"],
      [12, 26, "kkk............kkk"],
      [12, 27, "kkk............kkk"],
      [12, 28, "kkk............kkk"],
      [13, 29, "k..............k"],
      [9, 30, "pppp.....kkkkkk.....pppp"],
      [8, 31, "pppppp....kkkk....pppppp"],
      [9, 32, "pppp................pppp"],
    ],
    blink: [12, 28, "kkk............kkk"],
    feet: [
      [18, 24],
      [17, 25],
      [16, 26],
    ],
  },
};

function portrait(scale, mood) {
  const { shoot, rows, face, blink, feet } = portraits[scale];
  const size = 14 * scale;
  const ghost = mood === "GHOST";
  const hurt = mood === "HURT";
  const offset = ghost ? 4 * scale : 0;
  const grid = Array.from({ length: size }, () => Array(size).fill("."));
  const line = (x, y, marks) =>
    [...marks].forEach((mark, i) => {
      if (mark !== ".") grid[y - offset][x + i] = mark;
    });
  if (hurt) {
    const wilted =
      scale === 2
        ? ["gggg", ".glggg", "...ggggg", "......gg"]
        : ["ggggg", ".gllggg", "..ggllgg", "....ggllggg", "......gggggg", ".........ggg"];
    wilted.forEach((row, i) => line(2 * scale, 2 * scale + i, row));
  } else if (!ghost) shoot.forEach((marks, y) => line(0, y, marks));
  rows.forEach(([start, width], i) => {
    const y = i + shoot.length - offset;
    const inset = scale === 3 ? 2 : 1;
    grid[y].fill("o", start, start + width);
    if (i < inset || i >= rows.length - inset) return;
    const left = Math.max(start + inset, rows[i - inset][0], rows[i + inset][0]);
    grid[y].fill(ghost ? "s" : "b", left, size - left);
    const shade = i > rows.length - 6 ? 2 : 1;
    grid[y].fill("s", size - left - shade, size - left);
    if (i === inset + 1) grid[y].fill("w", left + 1, left + 2 * scale);
  });
  if (ghost) {
    for (let x = scale; x < size - scale; x++) {
      const hem = Math.round(scale * (12.3 + 0.58 * Math.cos(((x - scale) * Math.PI) / (2 * scale))));
      for (let y = 7 * scale; y < hem; y++)
        grid[y][x] = y >= hem - 2 || x < scale + 2 || x >= size - scale - 2 ? "o" : "s";
    }
  } else {
    feet.forEach(([left, right], i) => grid[size - feet.length + i].fill(".", left, right));
    grid[size - feet.length - 1].fill("o", feet[0][0], feet[0][1]);
  }
  for (const [x, y, marks] of face) {
    if (y < scale * 10 && (mood === "BLINK" || hurt)) continue;
    if (y >= scale * 10 && (mood === "SAD" || hurt)) continue;
    line(x, y, ghost ? marks.replaceAll("p", ".") : marks);
  }
  if (mood === "BLINK") line(...blink);
  const detail = (x, y, small, large) =>
    (scale === 2 ? small : large).forEach((row, i) => line(scale * x, scale * y + i, row));
  if (hurt || mood === "SAD")
    detail(
      5,
      10,
      ["..kkkk..", ".kk..kk.", "kk....kk"],
      ["...kkkkkk...", "..kkkkkkkk..", ".kkk....kkk.", "kkk......kkk"],
    );
  if (hurt) {
    detail(8, 5, ["rr.r", ".rr.", "rrrr", "r.r."], ["rr..rr", "rr.rrr", ".rrrr.", ".prrr.", "rrr.rr", "rr..rr"]);
    detail(
      3,
      7,
      ["kk............kk", ".kk..........kk.", "..kk........kk..", ".kk..........kk.", "kk............kk"],
      [
        "kk....................kk",
        "kkk..................kkk",
        ".kkk................kkk.",
        "..kkk..............kkk..",
        "...kkk............kkk...",
        "..kkk..............kkk..",
        ".kkk................kkk.",
        "kkk..................kkk",
        "kk....................kk",
      ],
    );
  }
  return grid.map((row) => row.join(""));
}

export function drawings(scale) {
  const faces = {};
  for (const mood of ["AWAKE", "BLINK", "HURT", "SAD", "GHOST"]) faces[mood] = portrait(scale, mood);
  const grid = (width, height, paint) =>
    Array.from({ length: height * scale }, (_, j) =>
      Array.from({ length: width * scale }, (_, i) => paint((i + 0.5) / scale, (j + 0.5) / scale)).join(""),
    );
  const roof = (colour) =>
    grid(9, 9, (x, y) => {
      const u = Math.abs(x - 4.5);
      if (y < 4.6) return u > y ? "." : y - u < 0.8 ? "o" : x < 4 ? "p" : colour;
      if (y < 5.2) return "o";
      return u > 3.2 || u < 1.7 ? "." : u > 2.6 ? "o" : colour;
    });
  const signs = {
    purple: roof("u"),
    red: roof("a"),
    sleep: grid(4, 4, (x, y) => (y < 0.8 || y > 3.2 || Math.abs(x + y - 4) < 0.6 ? "b" : ".")),
    point: grid(8, 5, (x, y) => (Math.abs(x - 4) > 5 - y ? "." : y < 1 || Math.abs(x - 4) > 3.5 - y ? "o" : "y")),
    hurt: grid(3, 9, (x, y) => {
      if (y > 6) return Math.hypot(x - 1.5, y - 7.5) < 1.4 ? "r" : ".";
      return Math.abs(x - 1.5) < 1.55 - 0.18 * y ? (x < 1 ? "p" : "r") : ".";
    }),
    apple: grid(7, 9, (x, y) => {
      if (y < 2.6 && Math.abs(x - 5) + Math.abs(y - 1) * 1.6 < 1.95) return y < 1 ? "l" : "g";
      if (y < 2.7 && Math.abs(x - 3.2) < 0.4) return "n";
      const r = Math.hypot(Math.abs(x - 3.5) - 0.75, (y - 5.35) * 0.83);
      if (r > 2.65) return ".";
      if (r > 2.1) return "o";
      if (Math.hypot(x - 2.3, y - 4.2) < 0.72) return "w";
      return y < 4 ? "p" : "r";
    }),
    heart: grid(7, 6, (x, y) => {
      const r = y < 2 ? Math.hypot(Math.abs(x - 3.5) - 1.63, y - 1.9) : Math.abs(x - 3.5) + 0.88 * y - 3.3;
      if (r > 1.92) return ".";
      if (Math.hypot(x - 1.7, y - 1.36) < 0.54) return "w";
      return y < 1.25 ? "p" : "r";
    }),
    arrow: grid(14, 10, (x, y) => {
      const u = Math.abs(x - 7);
      if (u > (y < 3 ? 3 : 10 - y)) return ".";
      if (y < 0.75 || u > (y < 3.7 ? 2.25 : 9 - y)) return "o";
      return x < 5.5 ? "b" : x > 8.5 ? "t" : "y";
    }),
    bubble: grid(13, 15, (x, y) => {
      if (y > 12 && Math.abs(x - 6.5) < 15 - y) return Math.abs(x - 6.5) < 14 - y ? "b" : "o";
      const r = Math.hypot(Math.max(0, Math.abs(x - 6.5) - 3.5), Math.max(0, Math.abs(y - 6.5) - 3.5));
      return r > 3 ? "." : r > 2.2 ? "o" : "b";
    }),
  };
  return { faces, signs };
}
