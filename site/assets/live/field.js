// Figure "field": crowds that differ in one thing, in the same four places. It needs the WebAssembly kernel.
import { ORDER } from "../places.js";
import { phone } from "../screen.js";
import { Crowd } from "./crowd.js";
import { button, calm, fit, make, whileSeen } from "./figure.js";
import { herd } from "./herd.js";
import { risky, VALUE } from "./view.js";

const SOULS = 160;
const PACE = 40; // simulated seconds per second
const HEIGHT = 108;
const HORIZON = 41;

export function field(stage, plan, say) {
  return new Promise((ready, fail) => {
    let time = 0;
    let owed = 0;
    let playing = !calm.matches;
    let swapped = plan.world === "swapped";
    let fresh = true; // the next answer is about new crowds

    const arms = plan.arms.map((arm) => {
      const canvas = make("canvas", { role: "img" });
      const name = make("strong");
      const share = make("b");
      const second = make("b");
      const modules = { ...arm.modules };
      const label = () =>
        (canvas.ariaLabel = name.textContent =
          say(arm.name, { n: arm.switches?.filter((key) => modules[key]).length }));
      label();
      stage.append(
        make(
          "div",
          { className: "arm" },
          make(
            "p",
            { className: "arm-name" },
            name,
            " ",
            make("span", {}, share, ` ${say("danger")}`),
            " ",
            make("span", {}, second, ` ${say(plan.before ? "deaths" : "alive")}`),
          ),
          ...(arm.switches
            ? [
                make(
                  "p",
                  { className: "controls" },
                  ...arm.switches.map((key) =>
                    button(
                      say(key),
                      (event) => {
                        event.currentTarget.ariaPressed = modules[key] = !modules[key];
                        label();
                        restart();
                      },
                      { ariaPressed: modules[key] },
                    ),
                  ),
                ),
              ]
            : []),
          make("div", { className: "picture" }, canvas),
        ),
      );
      return { ...arm, modules, canvas, share, second, crowd: new Crowd(canvas, SOULS, HORIZON), now: null };
    });

    const places = make("p", { className: "places" }, ...ORDER.map(() => make("span")));
    const play = button(
      say("pause"),
      () => {
        playing = !playing;
        if (time >= plan.seconds) {
          playing = true;
          restart();
        }
        refresh();
        wake();
      },
      { className: "button strong" },
    );
    const clock = make("p", { className: "status" });
    const controls = make("p", { className: "controls" }, play);
    const world = make("p", { className: "world" });
    if (plan.world) {
      controls.append(
        button(
          say("world"),
          (event) => {
            event.currentTarget.ariaPressed = swapped = !swapped;
            restart();
          },
          { ariaPressed: swapped },
        ),
      );
      stage.append(world);
    }
    stage.append(places, controls, clock);
    calm.addEventListener("change", () => calm.matches && playing && play.click());

    const { plant, live } = herd(({ seconds, crowds }) => {
      time += seconds;
      arms.forEach((arm, i) => (arm.now = crowds[i]));
      if (time >= plan.seconds) playing = false;
      if (fresh) tell();
      refresh(0, fresh);
      fresh = false;
      wake();
      ready();
    }, fail);

    /** Everybody again from the first second. Whether they are playing does not change. */
    function restart() {
      time = owed = 0;
      fresh = true;
      stage.ariaBusy = "true";
      plant({
        before: plan.before,
        swapped,
        arms: arms.map(({ modules, legacy = 0 }) => ({
          seed: plan.seed,
          souls: SOULS,
          legacy,
          memory: false,
          body: false,
          resonance: false,
          cusp: false,
          ...modules,
        })),
      });
    }

    /** Which places are dangerous. It changes together with the pictures. */
    function tell() {
      stage.ariaBusy = "false";
      ORDER.forEach((place, i) => {
        const danger = risky(place, swapped);
        places.children[i].replaceChildren(
          say(`place${place}`),
          ...(danger ? [make("small", { textContent: say("dangerous") })] : []),
        );
      });
      world.textContent = say(swapped ? "swapped" : "unswapped");
    }

    function refresh(passed = 0, jump = false) {
      for (const { now, crowd, share, second } of arms) {
        if (!now) return;
        const { view, stride, lived, risky, deaths } = now;
        crowd.draw(view, stride, passed, jump);
        share.textContent = `${lived ? ((100 * risky) / lived).toFixed(1) : 0}%`;
        let dead = 0;
        for (let at = 0; at < view.length; at += stride) {
          dead += view[at + VALUE.dead];
          view[at + VALUE.event] = 0; // An event lasts one answer, even when the next one is late.
        }
        second.textContent = plan.before ? deaths : SOULS - dead;
      }
      play.textContent = say(playing ? "pause" : time >= plan.seconds ? "again" : "play");
      clock.textContent = `${say("time", { m: Math.floor(time / 60) })}. ${say("souls", { n: SOULS })}.`;
    }

    const wake = whileSeen(
      stage,
      () => playing && !fresh,
      (passed) => {
        owed = Math.min(owed + passed * PACE, 10);
        const seconds = Math.min(Math.floor(owed), plan.seconds - time);
        if (seconds > 0 && live(seconds)) owed -= seconds;
        refresh(passed);
      },
    );
    for (const arm of arms) fit(arm.canvas, phone.matches ? 180 : 240, HEIGHT, () => refresh(0, true));
    restart();
  });
}
