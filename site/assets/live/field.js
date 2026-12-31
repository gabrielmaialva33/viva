// Figure "field": crowds that differ in one thing, in the same four places. It needs the WebAssembly kernel.
import { Crowd, ORDER, VALUE } from "./crowd.js";
import { button, calm, fit, make, whileSeen } from "./figure.js";

const SOULS = 160;
const PACE = 40; // simulated seconds per second
const HEIGHT = 108;
const HORIZON = 41;

export async function field(stage, plan, say) {
  const { load } = await import("../kernel.mjs");
  const kernel = await load(new URL("../kernel.wasm", import.meta.url));
  let time = 0;
  let owed = 0;
  let playing = !calm.matches;
  let swapped = plan.world === "swapped";

  const arms = plan.arms.map((arm) => {
    const canvas = make("canvas", { role: "img", ariaLabel: say(arm.name) });
    const share = make("b");
    const second = make("b");
    const box = make("div", { className: "arm" },
      make("p", { className: "arm-name" }, make("strong", { textContent: say(arm.name) }), " ", make("span", {}, share, ` ${say("danger")}`), " ", make("span", {}, second, ` ${say(plan.before ? "deaths" : "alive")}`)),
      make("div", { className: "picture" }, canvas));
    stage.append(box);
    const modules = { ...arm.modules };
    if (arm.switches) {
      box.firstChild.after(make("p", { className: "controls" }, ...arm.switches.map((name) => button(say(name), (event) => {
        modules[name] = !modules[name];
        event.currentTarget.ariaPressed = modules[name];
        restart();
      }, { ariaPressed: modules[name] }))));
    }
    return { ...arm, modules, canvas, share, second, crowd: new Crowd(canvas, SOULS, HORIZON), field: null };
  });

  const places = make("p", { className: "places" }, ...ORDER.map(() => make("span")));
  const play = button(say("pause"), () => {
    if (time >= plan.seconds) restart();
    else playing = !playing;
    refresh(0);
    wake();
  }, { className: "button strong" });
  const clock = make("p", { className: "status" });
  const controls = make("p", { className: "controls" }, play);
  if (plan.world) {
    controls.append(button(say("world"), (event) => {
      swapped = !swapped;
      event.currentTarget.ariaPressed = swapped;
      restart();
    }, { ariaPressed: swapped }));
  }
  stage.append(places, controls, clock);

  const risky = (place) => place >= 2 !== (swapped && Boolean(plan.before));

  function restart() {
    ORDER.forEach((place, i) => {
      const danger = risky(place);
      places.children[i].className = danger ? "danger" : "";
      places.children[i].replaceChildren(say(`place${place}`), ...(danger ? [make("small", { textContent: say("dangerous") })] : []));
    });
    time = owed = 0;
    playing = !calm.matches || playing;
    for (const arm of arms) {
      arm.field?.free();
      arm.field = kernel.field({ seed: plan.seed, souls: SOULS, harmChance: 0.05, legacy: arm.legacy ?? 0, swapped: false, rebirth: false, ...(arm.modules && { memory: false, body: false, resonance: false, cusp: false, ...arm.modules }) });
      if (plan.before) {
        arm.field.advance(plan.before);
        arm.field.nextLife({ swapped, legacy: arm.legacy });
      }
      arm.lived = arm.risky = arm.deaths = 0;
    }
    refresh(0, true);
    wake();
  }

  function live(seconds) {
    for (let i = 0; i < seconds && time < plan.seconds; i++) {
      time++;
      for (const arm of arms) {
        arm.field.advance(1);
        const { view, stride } = arm.field;
        for (let at = 0; at < view.length; at += stride) {
          const event = view[at + VALUE.event];
          if (event === 4 || event === 5) arm.deaths++;
          if (view[at + VALUE.dead]) continue;
          arm.lived++;
          arm.risky += risky(view[at + VALUE.place]);
        }
      }
    }
    if (time >= plan.seconds) playing = false;
  }

  function refresh(passed, jump = false) {
    for (const arm of arms) {
      if (!arm.field) return;
      const { view, stride } = arm.field;
      arm.crowd.draw(view, stride, passed, jump);
      arm.share.textContent = arm.lived ? `${((100 * arm.risky) / arm.lived).toFixed(1)}%` : "0%";
      let dead = 0;
      for (let at = VALUE.dead; at < view.length; at += stride) dead += view[at];
      arm.second.textContent = plan.before ? arm.deaths : SOULS - dead;
    }
    play.textContent = say(playing ? "pause" : time >= plan.seconds ? "again" : "play");
    clock.textContent = `${say("time", { m: Math.floor(time / 60) })}. ${say("souls", { n: SOULS })}.`;
  }

  const wake = whileSeen(stage, () => playing, (passed) => {
    owed += passed * PACE;
    const seconds = Math.floor(owed);
    owed -= seconds;
    live(seconds);
    refresh(passed);
  });
  for (const arm of arms) fit(arm.canvas, innerWidth < 720 ? 180 : 240, HEIGHT, () => refresh(0, true));
  restart();
}
