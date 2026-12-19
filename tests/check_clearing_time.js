// node tests/check_clearing_time.js
// The fast critical clearing time must sit on the edge between stable and unstable
// in the full swing simulation, and must be quick enough for a slider.
const assert = require("node:assert"), P = require("../lab-physics.js");
let cases = 0, searched = 0;
for (const H of [1, 2.5, 5, 10]) for (const Xfault of [0.5, 0.8, 1.2, 2, 5, Infinity]) for (const Pm of [0.3, 0.6, 0.8, 1]) {
  const g = { H, f: 50, Pm, E: 1.17, V: 1, Xpre: 0.65, Xpost: 0.85, Xfault }, t = P.criticalClearingTime(g);
  cases++;
  if (t >= 1.5) { assert(P.swing(g, 1.5).stable, "reported as never unstable: " + JSON.stringify(g)); continue; }
  searched++;
  assert(P.swing(g, t - 2e-4).stable, "unstable just before the limit: " + JSON.stringify(g));
  assert(!P.swing(g, t + 2e-4).stable, "stable just after the limit: " + JSON.stringify(g));
}
assert(searched > 40, "too few cases reach the limit: " + searched);
const g = { H: 5, f: 50, Pm: 0.8, E: 1.17, V: 1, Xpre: 0.65, Xpost: 0.85, Xfault: Infinity };
assert(Math.abs(P.criticalClearingTime(g) - P.criticalClearingTimeBolted(g)) < 1e-6, "differs from the closed form");
const runs = Array.from({ length: 21 }, () => { const s = performance.now(); P.criticalClearingTime(g); return performance.now() - s; }).sort((a, b) => a - b);
assert(runs[10] < 16, "median " + runs[10].toFixed(1) + " ms is longer than one frame");
console.log(`ok: ${cases} cases, ${searched} with a limit, median ${runs[10].toFixed(2)} ms`);
