// The picture and its frames: where she stands, her face, what flashes by and where the camera looks. What happens to her
// is decided in the game; this shows it and keeps the time.
import { hurtHere } from "../game/journal.js";
import { clock as ticker } from "../game/pace.js";
import { hasFood } from "../places.js";
import { compact, playing, still } from "../screen.js";
import { draw, HORIZON, PLACE_X, WORLD_WIDTH } from "../world.js";
import { $ } from "./dom.js";

const TRACE = 300; // simulated seconds
const STEP = 1 / 60; // seconds between two positions of what moves on the picture
const WALK = 60; // pixels of the picture a second: one a step, so every frame shows her in a new place
const HATCH = 1.9; // real seconds until she is out of the egg

/** `painted` is called after every drawing, with its time. */
export function createScene(game, painted) {
  const canvas = $("world");
  const graph = $("graph");
  const her = { x: PLACE_X[game.view.place], target: PLACE_X[game.view.place], flip: false };
  const flash = { hurt: 0, bolt: 0, kind: 0, apple: 0, drop: 0 }; // real seconds left of each
  let trace = [];
  let moments = 0; // changes in the graph
  let hatching = still.matches ? 0 : HATCH;
  let died = 0; // real seconds since
  let camera = 0;
  let clock = 0; // drives the animation, stops with the pause
  let moved = 0; // seconds of motion not drawn yet
  let drawn = ""; // what the picture shows, to draw it again only when that changes
  let redraw = true;
  let tick = ticker();
  let coming = false; // a frame
  let shown = true;

  const cameraAt = (x) => {
    const room = WORLD_WIDTH - canvas.width;
    return room > 0 ? Math.max(0, Math.min(room, x - canvas.width / 2)) : room / 2;
  };

  /** One step of her life, as the game tells it. */
  function show({ before, after, by, lines }) {
    const storm = lines.some((line) => line.kind === "storm");
    const went = after.place !== before.place;
    if (storm || by === "hurt") flash.hurt = 1.1;
    if (storm) flash.bolt = 0.3;
    if (by === "world" && after.event === "kind") flash.kind = 1.1;
    if (by === "feed") flash.apple = 1.8;
    if (went) her.target = PLACE_X[after.place] + Math.round(Math.random() * 8 - 4);
    // Taken by hand, she is there already: she can eat or be hurt in the next second, so the picture can't lag behind.
    if (by === "carry") {
      her.x = her.target;
      camera = cameraAt(her.x);
      flash.drop = 0.2;
    }
    // One point per second she lived.
    if (by === "world") {
      trace.push({ v: after.pleasure, hurt: storm, moved: went });
      if (trace.length > TRACE) trace.shift();
      moments++;
    }
    if (by === "hurt" && trace.length) {
      Object.assign(trace.at(-1), { v: after.pleasure, hurt: true });
      moments++;
    }
  }

  function face(beat) {
    const { view } = game;
    if (hatching > 0) return hatching > 0.7 ? "EGG" : "CRACK";
    if (view.dead) return "GHOST";
    if (flash.hurt > 0) return "HURT";
    if (flash.apple > 0) return beat % 2 ? "CHEW" : "EAT";
    if (view.activity === "sleeping") return "BLINK";
    if (view.activity === "foraging" && hasFood(view.place)) return beat % 2 ? "CHEW" : "EAT";
    if (view.pleasure < -0.25) return "SAD";
    if (hurtHere(view) > 0 && view.trust > 0.5) return "HEALED";
    return beat % 13 === 0 ? "BLINK" : "AWAKE";
  }

  // Frames are asked for only while time goes by on a picture somebody can see. In a pause, one draws what the visitor did.
  function wake() {
    if (coming || !shown || document.hidden) return;
    coming = true;
    requestAnimationFrame(frame);
  }
  function rest() {
    tick = ticker(); // the time nobody saw is not owed
  }
  function frame(now) {
    coming = false;
    if (!shown || document.hidden) return rest();
    const passed = tick(now, redraw);
    if (passed !== null) paint(passed, now);
    if (game.pace > 0) wake();
    else rest();
  }

  function paint(passed, now) {
    redraw = false;

    // Paused, nothing moves by itself; what the visitor does shows as stills.
    const running = game.pace;
    const frozen = still.matches || running === 0;
    if (running > 0) {
      clock += passed * 1000;
      if (hatching > 0) hatching -= passed;
      else game.pass(passed);
      for (const key in flash) flash[key] = Math.max(0, flash[key] - passed);
    }
    const { view } = game;

    // Motion goes in steps of one size, however many frames the screen shows.
    moved += passed;
    const steps = Math.round(moved / STEP);
    moved -= steps * STEP;
    const beat = frozen ? 1 : Math.floor(clock / 260);
    let lift = 0;
    if (her.x !== her.target) {
      const distance = her.target - her.x;
      const way = frozen ? Infinity : steps * STEP * WALK * Math.max(1, running / 8);
      her.x = Math.abs(distance) <= way + 0.5 ? her.target : her.x + Math.sign(distance) * way;
      her.flip = distance > 0;
      if (!frozen) lift = Math.floor(clock / 130) % 2 ? 2 : 0;
    }
    if (flash.drop > 0 && !frozen) lift = flash.drop * 40;
    if (view.dead) {
      if (!frozen) died += passed;
      lift = frozen ? 14 : Math.min(18, died * 7) + Math.round(Math.sin(clock / 500) * 1.5);
    }
    const wanted = cameraAt(her.x);
    camera = Math.abs(wanted - camera) < 0.5 || frozen ? wanted : wanted + (camera - wanted) * 0.011 ** (steps * STEP);

    const picture = {
      camera: Math.round(camera),
      trace,
      calm: game.calm,
      beat,
      traceLength: TRACE,
      her: { x: Math.round(her.x), face: face(beat), lift: Math.round(lift), flip: her.flip },
      bolt: flash.bolt > 0,
      heart: flash.kind > 0 ? (frozen ? 2 : Math.round((1.1 - flash.kind) * 5)) : null,
      apple: flash.apple > 1 ? 0 : null,
      sleep: !view.dead && hatching <= 0 && view.activity === "sleeping",
    };
    const { trace: _, beat: at, ...shape } = picture;
    const key = JSON.stringify([shape, moments, shape.sleep && at % 4]);
    if (key !== drawn) {
      draw(canvas, picture);
      if (compact() && !playing()) {
        const pen = graph.getContext("2d");
        pen.clearRect(0, 0, graph.width, graph.height);
        pen.drawImage(canvas, 0, -HORIZON.small); // the same drawing, from the ground down
      }
    }
    drawn = key;
    painted(now);
  }

  const settle = () => Object.keys(flash).forEach((key) => (flash[key] = 0));

  new IntersectionObserver(([entry]) => {
    shown = entry.isIntersecting;
    wake();
  }).observe(document.querySelector(".place"));
  document.addEventListener("visibilitychange", () => (document.hidden ? rest() : wake()));

  return {
    get hatching() {
      return hatching > 0;
    },
    show,
    wake,
    /** End what flashes by, or a pause would hold a bolt in the air. */
    settle,
    /** Draw now, even in a pause. */
    refresh() {
      redraw = true;
      wake();
    },
    /** The canvas changed size, which clears it. */
    resized() {
      redraw = true;
      drawn = "";
      camera = cameraAt(her.x);
      wake();
    },
    reborn() {
      settle();
      died = 0;
      her.x = her.target = PLACE_X[game.view.place];
      trace = [];
      hatching = still.matches ? 0 : HATCH;
    },
  };
}
