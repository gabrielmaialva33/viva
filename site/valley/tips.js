// A tip that is said again and again is not read any more. Each one stays for a while, rests, and after some times it is not
// said again in this browser. What is urgent never comes here.

/** Milliseconds that a tip stays on the screen, and that it rests after that. */
export const STAYS = 16_000;
export const RESTS = 90_000;
/** How many times a general tip is given. What is still missing in the valley has no end, and only rests. */
export const MOST = 3;

/** `read()` and `write(text)`: where the counts are kept. Returns tip(key, text, most): the text, or null when it is quiet. */
export function tips({ read, write, now = () => performance.now() }) {
  const times = new Map();
  try {
    for (const [key, n] of Object.entries(JSON.parse(read() ?? "{}"))) if (Number.isInteger(n)) times.set(key, n);
  } catch {
    // What was kept is not ours: the counts begin again.
  }
  const since = new Map(); // when each one was last begun
  return (key, text, most = MOST) => {
    const from = since.get(key) ?? Number.NEGATIVE_INFINITY;
    if (now() - from < STAYS) return text;
    if (now() - from < STAYS + RESTS || (times.get(key) ?? 0) >= most) return null;
    since.set(key, now());
    if (most === Number.POSITIVE_INFINITY) return text;
    times.set(key, (times.get(key) ?? 0) + 1);
    write(JSON.stringify(Object.fromEntries(times)));
    return text;
  };
}
