// node tests/check_faults.js : the faults a reviewer found, without a browser (the layout ones are in browser/faults.js)
const fs = require("node:fs"), path = require("node:path"), vm = require("node:vm"), assert = require("node:assert");
const code = fs.readFileSync(path.join(__dirname, "../lab.js"), "utf8"), P = require("../lab-physics.js");
const el = () => new Proxy(function () {}, { get: (t, k) => k === Symbol.toPrimitive ? () => 0 : k === "clientWidth" ? 800 : k === "clientHeight" ? 300 : el(), set: () => true, apply: () => el() });
function load(hash, reduce) {
  const frames = [], w = { LabPhysics: P };
  vm.runInNewContext(code, { window: w, document: el(), location: { hash }, history: { replaceState() {} }, URLSearchParams, matchMedia: () => ({ matches: reduce }), requestAnimationFrame: (f) => frames.push(f), cancelAnimationFrame() {}, performance: { now: () => 1000 }, addEventListener() {}, scrollTo() {}, ResizeObserver: class { observe() {} }, devicePixelRatio: 1, console });
  return { Lab: w.Lab, frames };
}
const { MODS, defaults } = load("", true).Lab, mod = (id) => MODS.find((m) => m.id === id);
const run = (id, set) => { const m = mod(id), v = { ...defaults(m), ...set }, r = m.run(v); return { r, v, done: m.goal[1](r, v) }; };

// 1. a direct link: the first frame can be stamped before the clock was read, which must not ask for a negative moment
for (const m of MODS) { const { frames } = load("#" + m.id, false); assert(frames.length, m.id + " does not animate"); assert.doesNotThrow(() => frames.shift()(0), m.id); }
// 2. no battery: the grid-tied inverter is off for the whole cut, so no sun and no power
const s = run("solar", { kwp: 10, kwh: 0, start: 11, len: 2 }).r;
assert.strictEqual(s.s.darkMin, 120); assert(s.s.day.every((d) => !d.cut || d.pv === 0)); assert(s.answer.startsWith("No. Without a battery"), s.answer);
// 6. tasks say Done only for the right answer
assert.strictEqual(run("solar", { keep: true, kwh: 5.5 }).done, true); assert.strictEqual(run("solar", { keep: true, kwh: 19.5 }).done, "near"); assert(!run("solar", { keep: true, kwh: 2 }).done);
assert.strictEqual(run("motor", { vpct: 70 }).done, true); assert.strictEqual(run("motor", { vpct: 83 }).done, "near"); assert.strictEqual(run("motor", {}).done, false);  // untouched: still "Try this"
 assert(run("motor", { vpct: 64, deep: 3 }).done !== true);
assert.strictEqual(run("converter", { topo: "boost", L: 500, fsw: 100 }).done, true);
const inverted = run("converter", { topo: "buck-boost", D: .67, L: 500, fsw: 100 }); assert(inverted.r.answer.startsWith("Minus 2") && inverted.done !== true, "minus 24 V is not 24 V: " + inverted.r.answer);
// 7. pressing the graph at x puts the marker at x
for (const m of MODS) { const r = m.run(defaults(m)), end = Math.max(...r.plot.series[0].pts.map((p) => p[0])); for (const f of [.15, .4]) { const x = (r.plot.xmin || 0) + f * (end - (r.plot.xmin || 0)), got = r.mark(Math.max(0, Math.min(1, r.seek(x))))[0]; assert(Math.abs(got - x) < .01 * end, `${m.id}: pressed ${x}, marker ${got}`); } }
// 8. near a damping ratio of 1 the headline and the curve agree
for (let R = 150; R <= 260; R++) { const { r } = run("rlc", { R }), over = Math.max(...r.plot.series[0].pts.map((p) => p[1])) / 12 - 1; assert(r.answer.startsWith("Yes") ? over > .004 : over < .006, `R=${R}: ${r.answer} peak ${over}`); }
// 9. wording
assert(!/load sheds/i.test(code));
console.log("ok: faults stay fixed");
