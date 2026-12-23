// node tests/check_modules.js : every experiment gives finite numbers over its slider range,
// and every "Try this" goal starts unsolved and can be solved.
const fs = require("node:fs"), path = require("node:path"), vm = require("node:vm"), assert = require("node:assert");
const el = () => new Proxy(function () {}, { get: (t, k) => k === Symbol.toPrimitive ? () => 0 : k === "clientWidth" ? 800 : k === "clientHeight" ? 300 : el(), set: () => true, apply: () => el() });
const w = { LabPhysics: require("../lab-physics.js") };
vm.runInNewContext(fs.readFileSync(path.join(__dirname, "../lab.js"), "utf8"), { window: w, document: el(), location: { hash: "" }, history: { replaceState() {} }, URLSearchParams, matchMedia: () => ({ matches: true }), requestAnimationFrame: () => 0, addEventListener() {}, ResizeObserver: class { observe() {} }, devicePixelRatio: 1, console });
const { MODS, defaults } = w.Lab;
let runs = 0;
for (const m of MODS) {
  const base = defaults(m), options = m.sel ? m.sel[2].map((o) => ({ [m.sel[0]]: o[0] })) : m.chk ? [{ [m.chk[0]]: true }, { [m.chk[0]]: false }] : [{}];
  for (const opt of options) for (const [k, , a, b] of m.ctl) for (const x of [a, (a + b) / 2, b]) {
    const v = { ...base, ...opt, [k]: x }, r = m.run(v); runs++;
    for (const u of [0, .33, 1]) assert(r.mark(u).every(Number.isFinite), `${m.id} ${JSON.stringify(v)} at ${u}: ${r.mark(u)}`);
    assert(r.plot.series[0].pts.flat().every(Number.isFinite), m.id + " plot"); assert(!/NaN|Infinity|undefined/.test(r.answer + r.figs.flat().join()), m.id + " " + r.answer + r.figs);
  }
  assert(m.goal[1](m.run(base), base) !== true, m.id + ": goal is solved before you start");
}
const solve = { rlc: { R: 200 }, converter: { L: 500, fsw: 100 }, frequency: { dP: 10, H: 10, R: 2, Tg: 1, D: 3 }, swing: { tc: 245 }, motor: null, harmonics: { f5: 100, f7: 90 }, line: { P: 90, len: 150, Qc: 60 }, solar: { keep: true, kwh: 5.5 } };
for (const m of MODS) {
  const b = defaults(m); let ok = false, how;
  if (solve[m.id]) { how = { ...b, ...solve[m.id] }; ok = m.goal[1](m.run(how), how) === true; }
  else for (let p = 40; p <= 110 && !ok; p++) { how = { ...b, vpct: p }; ok = m.goal[1](m.run(how), how) === true; }
  assert(ok, m.id + ": goal cannot be solved this way"); console.log("goal ok", m.id, JSON.stringify(how), "|", m.run(how).answer);
}
for (const m of MODS) { assert(m.eqs.length >= 3 && m.limits.length >= 3 && m.proof, m.id + ": theory is missing"); for (const [n, e] of m.eqs) { const out = w.Lab.tex(e), open = out.match(/<m\w+/g).length, shut = out.match(/<\/m\w+/g).length; assert(open === shut && !/undefined|\\|[{}]/.test(out), m.id + " " + n + ": " + out); } }
assert.equal(w.Lab.tex("a_1^2+\\frac{b}{\\sqrt{c}}"), "<mrow><msubsup><mi>a</mi><mn>1</mn><mn>2</mn></msubsup><mo>+</mo><mfrac><mrow><mi>b</mi></mrow><mrow><msqrt><mrow><mi>c</mi></mrow></msqrt></mrow></mfrac></mrow>");
console.log("ok:", runs, "settings");
