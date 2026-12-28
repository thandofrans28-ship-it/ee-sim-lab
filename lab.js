/* EE Sim Lab: each experiment draws the real device at one moment, and the plot marks the same moment.
   Physics lives in lab-physics.js. Everything here is drawing and controls. */
"use strict";
(() => {
const P = window.LabPhysics, $ = (id) => document.getElementById(id), TAU = 2 * Math.PI;
const fmt = (x, d = 2) => x === null || !isFinite(x) ? "–" : Number(x).toLocaleString("en-GB", { maximumFractionDigits: d, minimumFractionDigits: d, signDisplay: "negative" }).replace("-", "−");
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const C = { silk: "#f2f7f3", soft: "#b4d2c5", dim: "#2c7c63", gold: "#f0c04a", red: "#ff7a66", blue: "#7cc4ff", deep: "#06332a" };

// ---------- drawing helpers. Every scene is drawn in a 640 x 300 space.
let g, F = 15, K = 1;  // K: screen pixels for each scene unit
const line = (pts, colour = C.silk, w = 3) => { g.beginPath(); pts.forEach((p, i) => g[i ? "lineTo" : "moveTo"](p[0], p[1])); g.strokeStyle = colour; g.lineWidth = w; g.lineJoin = g.lineCap = "round"; g.stroke(); };
const disc = (x, y, r, fill, stroke, w = 3) => { g.beginPath(); g.arc(x, y, r, 0, TAU); if (fill) { g.fillStyle = fill; g.fill(); } if (stroke) { g.strokeStyle = stroke; g.lineWidth = w; g.stroke(); } };
const text = (s, x, y, colour = C.silk, align = "center", weight = 600, size = 1) => { g.font = `${weight} ${Math.max(F * size, 12 / K)}px "Libre Franklin",sans-serif`; g.fillStyle = colour; g.textAlign = align; g.textBaseline = "middle"; g.fillText(s, x, y); };
const rot = (x, y, a, fn) => { g.save(); g.translate(x, y); g.rotate(a); fn(); g.restore(); };
const gap = (x, y, w, h) => { g.fillStyle = C.deep; g.fillRect(x - w / 2, y - h / 2, w, h); };

// components sit on a wire along x; rotate for a vertical wire
const part = {
  R: (x, y, a) => rot(x, y, a, () => { gap(0, 0, 72, 12); line([[-36, 0], [-30, -13], [-18, 13], [-6, -13], [6, 13], [18, -13], [30, 13], [36, 0]]); }),
  L: (x, y, a) => rot(x, y, a, () => { gap(0, 0, 80, 12); g.beginPath(); for (let k = 0; k < 4; k++) g.arc(-30 + 20 * k, 0, 10, Math.PI, 0); g.strokeStyle = C.silk; g.lineWidth = 3; g.stroke(); }),
  C: (x, y, a, q = 0) => rot(x, y, a, () => { gap(0, 0, 16, 12); const n = clamp(Math.abs(q), 0, 1.6) * 24; g.fillStyle = C.gold; g.fillRect(-9 - 9, -n, 9, 2 * n); line([[-8, -28], [-8, 28]], C.silk, 4); line([[8, -28], [8, 28]], C.silk, 4); }),
  V: (x, y) => { disc(x, y, 23, C.deep, C.silk); text("+", x, y - 9, C.silk, "center", 700, 1.1); text("–", x, y + 10, C.silk, "center", 700, 1.1); },
  D: (x, y, a, on) => rot(x, y, a, () => { gap(0, 0, 26, 12); g.beginPath(); g.moveTo(-12, -13); g.lineTo(12, 0); g.lineTo(-12, 13); g.closePath(); g.fillStyle = on ? C.gold : C.deep; g.fill(); g.strokeStyle = C.silk; g.lineWidth = 3; g.stroke(); line([[12, -13], [12, 13]]); }),
  S: (x, y, a, on) => rot(x, y, a, () => { gap(0, 0, 56, 12); disc(-28, 0, 4, C.silk); disc(28, 0, 4, C.silk); line(on ? [[-28, 0], [28, 0]] : [[-28, 0], [20, -26]], on ? C.gold : C.silk, 5); })
};
// charge moving round a closed path: `shift` is how far it has travelled, in px
function charge(path, shift, spacing = 26) {
  const seg = path.slice(1).map((p, i) => Math.hypot(p[0] - path[i][0], p[1] - path[i][1])), total = seg.reduce((a, b) => a + b, 0);
  const n = Math.round(total / spacing);
  for (let k = 0; k < n; k++) {
    let s = (((k * total / n + shift) % total) + total) % total, i = 0;
    while (i < seg.length - 1 && s > seg[i]) s -= seg[i++];
    const f = s / seg[i], a = path[i], b = path[i + 1];
    disc(a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), 4.5, C.gold);
  }
}
// the same along an open wire: dots enter at one end and leave at the other
function open(path, shift, colour = C.gold, spacing = 30, r = 4.5) {
  const seg = path.slice(1).map((p, i) => Math.hypot(p[0] - path[i][0], p[1] - path[i][1])), total = seg.reduce((a, b) => a + b, 0);
  for (let s0 = ((shift % spacing) + spacing) % spacing; s0 < total; s0 += spacing) { let s = s0, i = 0; while (i < seg.length - 1 && s > seg[i]) s -= seg[i++]; const f = s / seg[i], a = path[i], b = path[i + 1]; disc(a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), r, colour); }
}
// upright bar with a name and value under it
const bar = (x, y, h, w, frac, colour, name, val) => { g.fillStyle = "#12604a"; g.fillRect(x - w / 2, y - h, w, h); g.fillStyle = colour; const f = clamp(frac, 0, 1) * h; g.fillRect(x - w / 2, y - f, w, f); text(name, x, y + 17, C.soft, "center", 500, .9); text(val, x, y + 37, C.silk, "center", 700); };

// ---------- experiments. run(v) returns what the page says, plots and draws.
const MODS = [
 { id: "rlc", name: "RLC circuit", q: "Will the voltage overshoot?",
   hint: { R: "Every resistance in the loop, added together", L: "How hard the coil resists a change in current", C: "Charge stored for each volt" },
   ctl: [["R", "R1 Resistance", 1, 500, 1, 40, "Ω"], ["L", "L1 Inductance", 1, 50, 1, 10, "mH"], ["C", "C1 Capacitance", .1, 10, .1, 1, "µF"], ["V", "V1 Step voltage", 1, 24, 1, 12, "V"]],
   goal: ["Stop the ringing using R1 alone. Aim for a damping ratio of 1.", (r, v) => Math.abs(r.s.zeta - 1) < .02 && v.L === 10 && v.C === 1],
   run(v) {
     const p = { R: v.R, L: v.L / 1e3, C: v.C / 1e6, V: v.V }, s = P.rlcSummary(p), w0 = TAU * s.f0;
     const full = Math.min(8 * Math.max(1 / (s.zeta * w0), 2 * s.zeta / w0), .05), cut = s.zeta < 1 && full * s.f0 > 12, tEnd = cut ? 12 / s.f0 : full;  // never more than 12 cycles, or the curve turns into a solid block
     const at = (t) => P.rlcStep(p, t), times = Array.from({ length: 500 }, (_, k) => k / 499 * tEnd), pts = times.map((t) => [t * 1e3, at(t).vc]);
     const vr = times.map((t) => [t * 1e3, at(t).i * p.R]), vl = times.map((t, k) => [t * 1e3, v.V - vr[k][1] - pts[k][1]]);
     const loop = [[90, 60], [550, 60], [550, 250], [90, 250], [90, 60]];
     return { s, dur: 8, pace: `slowed ${fmt(8 / tEnd, 0)} times`, seek: (x) => x / (tEnd * 1e3),
       answer: s.zeta >= 1 ? `No. It climbs to ${v.V} V and stops there.` : s.overshootPct < .5 ? "Barely. You cannot see it." : `Yes. It shoots ${fmt(s.overshootPct, s.overshootPct < 1 ? 1 : 0)} % past ${v.V} V, then rings.`,
       figs: [["Damping ratio ζ", fmt(s.zeta, 3), "Below 1 it rings, above 1 it creeps up"], ["Natural frequency", fmt(s.f0, 0) + " Hz", "How fast it would ring with no resistance"], ["Peak voltage", fmt(v.V * (1 + s.overshootPct / 100), 1) + " V", "The most the capacitor has to stand"]],
       why: "The inductor keeps current flowing after the capacitor is full, so the voltage sails past the supply. Resistance burns off that energy. More of it means less ringing.",
       plot: { series: [{ pts, label: "C1", at: .2 }], under: [{ pts: vr, colour: "#ff9d5c", label: "R1", at: .06 }, { pts: vl, colour: C.blue, label: "L1", at: .025 }], hlines: [{ y: v.V, label: "supply" }], xlabel: cut ? "Time (ms), first 12 cycles" : "Time (ms)", ylabel: "Voltage across each part (V)", ymin: Math.min(0, ...vl.map((q) => q[1])) * 1.05 },
       mark: (u) => [u * tEnd * 1e3, at(u * tEnd).vc],
       alt: "A voltage source, resistor, inductor and capacitor in one loop, with charge moving round it.",
       draw(u) {
         const { vc, i } = at(u * tEnd), vr = i * p.R;
         line(loop, C.dim, 4); charge(loop, vc / v.V * 170);  // series loop: charge moved is proportional to the capacitor voltage
         part.V(90, 155); part.R(215, 60, 0); part.L(420, 60, 0); part.C(550, 155, Math.PI / 2, vc / v.V);
         text(`${v.R} Ω`, 215, 26, C.soft); text(`${v.L} mH`, 420, 26, C.soft); text(`${v.C} µF`, 505, 184, C.soft, "right");
         text(`V1  ${v.V} V`, 124, 155, C.silk, "left"); text(`R1  ${fmt(vr, 1)} V`, 215, 94); text(`L1  ${fmt(v.V - vr - vc, 1)} V`, 420, 94);
         text(`C1  ${fmt(vc, 1)} V`, 505, 155, C.gold, "right", 750, 1.15); const fwd = i >= 0; text(`${fwd ? "←" : "→"} ${fmt(Math.abs(i) * 1e3, 0)} mA`, 320, 226, C.soft);  // current in the return wire below
       } };
   } },
 { id: "converter", name: "DC-DC converter", q: "What voltage comes out?",
   hint: { D: "Share of each cycle that switch Q1 is closed", fsw: "How often Q1 closes each second" },
   sel: ["topo", "Circuit", [["buck", "Buck"], ["boost", "Boost"], ["buck-boost", "Buck-boost"]], "boost"],
   ctl: [["D", "Q1 Duty cycle", .05, .85, .01, .5, ""], ["vin", "V1 Input voltage", 5, 48, 1, 12, "V"], ["R", "R1 Load", 2, 400, 1, 10, "Ω"], ["L", "L1 Inductance", 10, 500, 5, 100, "µH"], ["fsw", "Q1 Switching frequency", 10, 200, 5, 50, "kHz"], ["C", "C1 Capacitance", 22, 1000, 2, 220, "µF"]],
   goal: ["Make 24 V from a 12 V input, with inductor ripple under 0.5 A.", (r, v) => v.topo === "boost" && v.vin === 12 && Math.abs(r.c.vout - 24) < .5 && r.c.dI < .5],
   run(v) {
     const c = P.converter({ topo: v.topo, vin: v.vin, D: v.D, R: v.R, L: v.L / 1e6, C: v.C / 1e6, fsw: v.fsw * 1e3 }), T = 1e3 / v.fsw, pts = [];
     for (let k = 0; k < 3; k++) for (const [f, i] of c.wave) pts.push([(k + f) * T, i]);
     const cur = (f) => { const w = c.wave; let k = 1; while (k < w.length - 1 && f > w[k][0]) k++; const [a, ia] = w[k - 1], [b, ib] = w[k]; return b === a ? ib : ia + (ib - ia) * (f - a) / (b - a); };
     const parts = { buck: "SDL", boost: "LSD", "buck-boost": "SLD" }[v.topo], inv = v.topo === "buck-boost";
     const X = [70, 290, 560], Y = [70, 245], left = [[X[0], Y[1]], [X[0], Y[0]], [X[1], Y[0]], [X[1], Y[1]], [X[0], Y[1]]], outer = [[X[0], Y[1]], [X[0], Y[0]], [X[2], Y[0]], [X[2], Y[1]], [X[0], Y[1]]], right = [[X[1], Y[1]], [X[1], Y[0]], [X[2], Y[0]], [X[2], Y[1]], [X[1], Y[1]]];
     return { c, dur: 9, pace: `slowed ${fmt(9 / (3 * T * 1e-6), 0)} times`, seek: (x) => x / (3 * T),
       answer: `${inv ? "Minus " : ""}${fmt(c.vout, 1)} V. ` + (c.ccm ? "The inductor current never stops." : "The load is so light that the inductor current stops every cycle."),
       figs: [["Conduction", c.ccm ? "continuous" : "discontinuous", "Whether the coil current ever stops"], ["Inductor ripple", fmt(c.dI, 2) + " A", "Swing of the coil current in one cycle"], ["Output ripple", c.dV === null ? "–" : fmt(c.dV * 1e3, 0) + " mV", "Wobble on the output voltage"], ["Control limit", v.topo === "buck" ? "none" : !c.ccm ? "–" : fmt(c.rhpZeroHz / 1e3, 1) + " kHz", "Right-half-plane zero: after a change the output first moves the wrong way, so a controller must act well below this rate"]],
       why: c.ccm ? "Closing the switch stores energy in the inductor. Opening it sends that energy on through the diode. The share of time spent closed, the duty cycle, sets the output. Losses are ignored here." : "With a light load the inductor empties before the cycle ends. The textbook duty-cycle formula no longer holds, and the output rises above it.",
       plot: { series: [{ pts }], hlines: [{ y: c.iavg, label: "average" }], xlabel: "Time (µs), three switching cycles", ylabel: "Inductor current (A)", ymin: 0 },
       mark: (u) => { const x = Math.min(u * 3, 2.9999); return [x * T, cur(x % 1)]; },
       alt: `A ${v.topo} converter: the switch opens and closes and the current changes path.`,
       draw(u) {
         const x = Math.min(u * 3, 2.9999), f = x % 1, on = f < v.D, idle = !c.ccm && f > v.D + c.d2, i = cur(f);
         line(outer, C.dim, 4); line([[X[1], Y[0]], [X[1], Y[1]]], C.dim, 4); line([[470, Y[0]], [470, Y[1]]], C.dim, 4);
         const path = on ? (v.topo === "buck" ? outer : left) : v.topo === "boost" ? outer : right;
         if (!idle) charge(path, (inv && !on ? -1 : 1) * x * 420);
         part.V(X[0], 158); text(`V1  ${v.vin} V`, X[0] + 34, 158, C.silk, "left");
         const label = { S: "Q1", L: "L1", D: "D1" }, place = [[180, Y[0], 0], [X[1], 158, Math.PI / 2], [385, Y[0], 0]];
         [...parts].forEach((k, n) => {
           const [px, py, a] = place[n], turn = k === "D" ? (v.topo === "buck" ? -Math.PI / 2 : inv ? Math.PI : 0) : a;
           part[k](px, py, turn, k === "S" ? on : !on && !idle);
           text(label[k] + (k === "S" ? (on ? " closed" : " open") : ""), n === 1 ? px + 24 : px, n === 1 ? py : py - 34, C.silk, n === 1 ? "left" : "center");
         });
         part.C(470, 158, Math.PI / 2, .6); part.R(X[2], 158, Math.PI / 2); text("C1", 436, 158, C.silk, "right"); text("R1", X[2] + 24, 158, C.silk, "left");
         text(`${fmt(i, 2)} A in L1`, 180, 275, C.gold, "center", 750); text(`${inv ? "–" : ""}${fmt(c.vout, 1)} V out`, 500, 275, C.gold, "center", 750);
       } };
   } },
 { id: "frequency", name: "Grid frequency", q: "A power station trips. How far does the grid sag?",
   hint: { H: "Seconds the spinning machines could supply full power from stored energy alone", R: "Droop: the fall in frequency that takes a governor from no power to full power", Tg: "How slowly the later turbine stages catch up", D: "How many % the load falls for each 1 % fall in frequency" },
   ctl: [["H", "Inertia H", .5, 10, .5, 4, "s"], ["dP", "Generation lost", 1, 15, .5, 5, "%"], ["R", "Governor droop", 2, 10, .5, 5, "%"], ["Tg", "Reheat time constant", 1, 15, .5, 8, "s"], ["D", "Load damping", 0, 3, .1, 1, ""]],
   goal: ["Lose 10 % of generation and keep the grid above 49.5 Hz.", (r, v) => v.dP === 10 && 50 + r.s.nadir >= 49.5],
   run(v) {
     const p = { H: v.H, dP: v.dP / 100, R: v.R / 100, Tg: v.Tg, F: .3, D: v.D, f0: 50 }, s = P.frequencySummary(p), df = (t) => P.frequency(p, t);
     const pts = Array.from({ length: 401 }, (_, k) => [k * .075, 50 + df(k * .075)]), turn = [0];
     for (let k = 1; k <= 600; k++) turn.push(turn[k - 1] + .025 * (df((k - 1) * .05) + df(k * .05)));  // turns gained against 50 Hz
     return { s, dur: 12, pace: "30 s shown in 12 s", seek: (x) => x / 30,
       answer: `It falls to ${fmt(50 + s.nadir, 2)} Hz in ${fmt(s.tNadir, 1)} s, then settles at ${fmt(50 + s.settled, 2)} Hz.`,
       figs: [["First fall rate", fmt(s.rocof, 2) + " Hz/s", "Speed of the drop in the first instant"], ["Lowest point", fmt(50 + s.nadir, 2) + " Hz", "The bottom of the dip"], ["Settles at", fmt(50 + s.settled, 2) + " Hz", "Where the governors hold it"]],
       why: "Every turning generator slows down and gives up stored energy to fill the gap. More inertia buys time. The governors then open the valves, but droop means they stop short of 50 Hz." + (50 + s.nadir < 49.2 ? " Here it passes 49.2 Hz, where a South African grid is expected to start switching off customers automatically." : ""),
       plot: { series: [{ pts }], hlines: [{ y: 50, label: "50 Hz" }, { y: 49.2, label: "load shedding starts, 49.2 Hz", colour: C.red }], xlabel: "Time after the trip (s)", ylabel: "Frequency (Hz)" },
       mark: (u) => [u * 30, 50 + df(u * 30)],
       alt: "A generator rotor seen under a 50 hertz strobe drifts backwards as it slows, beside a bar showing how the lost power is replaced.",
       draw(u) {
         const t = u * 30, f = df(t), slope = (df(t + .01) - f) / .01 / 50, gov = 2 * p.H * slope + p.dP + p.D * f / 50, relief = -p.D * f / 50;
         const n = Math.min(t / .05, 600), k = Math.floor(n), a = TAU * (turn[k] + (n - k) * ((turn[k + 1] ?? turn[k]) - turn[k]));
         disc(150, 138, 108, null, C.dim, 10);
         for (let m = 0; m < 12; m++) rot(150, 138, m * TAU / 12, () => line([[0, -114], [0, -102]], C.soft, 3));
         rot(150, 138, a, () => { disc(0, 0, 84, "#12604a", C.silk); g.fillStyle = C.gold; g.beginPath(); g.moveTo(-11, -20); g.lineTo(0, -80); g.lineTo(11, -20); g.closePath(); g.fill(); g.fillStyle = C.soft; g.beginPath(); g.moveTo(-11, 20); g.lineTo(0, 80); g.lineTo(11, 20); g.closePath(); g.fill(); });
         disc(150, 138, 15, C.deep, C.silk);
         text("Rotor under a 50 Hz strobe", 150, 270, C.soft, "center", 500, .9);
         text(`${fmt(50 + f, 2)} Hz`, 300, 70, C.gold, "left", 800, 2.1);
         text(`${fmt(Math.abs(turn[k]), 1)} turns behind`, 300, 104, C.soft, "left", 500);
         const x0 = 300, w = 310, y = 160, h = 34, total = p.dP, part1 = clamp(gov / total, 0, 1), part2 = clamp(relief / total, 0, 1 - part1);
         text(`Lost: ${v.dP} % of generation`, x0, y - 16, C.silk, "left");
         g.fillStyle = C.red; g.fillRect(x0, y, w, h); g.fillStyle = C.gold; g.fillRect(x0, y, w * part1, h); g.fillStyle = C.blue; g.fillRect(x0 + w * part1, y, w * part2, h);
         [[C.gold, "governors", x0, 56], [C.blue, "load draws less", x0 + 150, 56], [C.red, "taken from spinning rotors", x0, 86]].forEach(([c, s, lx, dy]) => { disc(lx + 5, y + dy, 5, c); text(s, lx + 15, y + dy, C.soft, "left", 500, .95); });
       } };
   } },
 { id: "swing", name: "Generator stability", q: "Will it stay in step after the fault?",
   ctl: [["tc", "Fault cleared after", 20, 600, 5, 200, "ms"], ["H", "Inertia H", 1, 10, .5, 5, "s"], ["Pm", "Mechanical power", .3, 1, .05, .8, "pu"], ["Xf", "Reactance during fault", .5, 5, .1, 2, "pu"]],
   chk: ["bolted", "Dead short at the generator", true], off: (v) => v.bolted ? ["Xf"] : [],
   hint: { H: "Seconds the rotor could give full power from stored energy alone", Pm: "pu means per unit: 1 pu is the generator's full rating", Xf: "In pu. A larger value is a weaker, more distant fault" },
   goal: ["Clear the fault as late as you dare: stay in step with under 10 ms to spare.", (r) => r.ok && r.spare < 10],
   run(v) {
     const p = { H: v.H, f: 50, Pm: v.Pm, E: 1.17, V: 1, Xpre: .65, Xpost: .8, Xfault: v.bolted ? Infinity : v.Xf }, tc = v.tc / 1e3;
     const r = P.swing(p, tc, 2), cct = P.criticalClearingTime(p), never = cct >= 1.5, ok = never || tc < cct, spare = never ? Infinity : Math.abs(cct - tc) * 1e3;
     const gone = r.trace.findIndex(([, d]) => d > 200 / 180 * Math.PI), out = gone < 0 ? Infinity : r.trace[gone][0];  // the moment the curve leaves the graph
     const pts = r.trace.slice(0, gone < 0 ? undefined : gone + 1).map(([t, d]) => [t, d * 180 / Math.PI]), last = r.trace[r.trace.length - 1];
     const at = (t) => { const tr = r.trace; let a = 0, b = tr.length - 1; if (t >= last[0]) return last[1]; while (b - a > 1) { const m = (a + b) >> 1; tr[m][0] <= t ? a = m : b = m; } const k = (t - tr[a][0]) / (tr[b][0] - tr[a][0]); return tr[a][1] + k * (tr[b][1] - tr[a][1]); };
     const margin = spare < 1 ? "less than 1" : fmt(ok ? Math.floor(spare) : Math.ceil(spare), 0);
     return { ok, spare, bad: !ok, dur: 9, pace: "slowed 4.5 times", seek: (x) => x / 2,
       answer: never ? "Yes. This fault is too weak to throw it out of step." : ok ? `Yes, with ${margin} ms to spare.` : `No. It slips. Clear the fault ${margin} ms sooner.`,
       figs: [["Time limit to clear", never ? "none" : fmt(cct * 1e3, 0) + " ms", "The latest the fault may be cleared"], ["Starting angle", fmt(r.delta0 * 180 / Math.PI, 0) + "°", "Rotor lead over the grid before the fault"], ["Point of no return", fmt(r.deltaMaxAllowed * 180 / Math.PI, 0) + "°", "Past this the grid cannot pull it back"]],
       why: "The fault blocks power from leaving, but the turbine keeps pushing, so the rotor runs ahead. When the fault clears, the grid pulls it back like a spring. Past the point of no return, the spring lets go.",
       plot: { series: [{ pts }], bad: !ok, hlines: [{ y: r.deltaMaxAllowed * 180 / Math.PI, label: "point of no return" }], band: [0, tc, "fault"], xlabel: "Time (s)", ylabel: "Rotor angle (degrees)", ymin: Math.min(0, ...pts.map((p) => p[1])) * 1.1, ymax: 200, xmin: 0, xmax: 2 },
       mark: (u) => { const t = Math.min(u * 2, out); return [t, at(t) * 180 / Math.PI]; },
       alt: "A generator rotor held to the grid by a spring. It swings ahead during the fault.",
       draw(u) {
         const t = u * 2, d = at(t), fault = t < tc, lost = d > r.deltaMaxAllowed, Pe = fault ? (v.bolted ? 0 : p.E / p.Xfault * Math.sin(d)) : p.E / p.Xpost * Math.sin(d), cx = 185, cy = 162;
         disc(cx, cy, 118, null, fault ? C.red : C.dim, 10);
         g.beginPath(); g.moveTo(cx, cy); g.arc(cx, cy, 104, -Math.PI / 2, -Math.PI / 2 + Math.min(d, TAU), d < 0); g.closePath(); g.fillStyle = lost ? "#7a3a30" : "#12604a"; g.fill();
         line([[cx, cy], [cx, cy - 106]], C.blue, 6); text("grid", cx, cy - 134, C.blue, "center", 700);
         if (!lost) { const r0 = 74, pts = []; for (let k = 0; k <= 40; k++) { const a = -Math.PI / 2 + d * k / 40, rr = r0 + (k > 2 && k < 38 ? (k % 2 ? 8 : -8) : 0); pts.push([cx + rr * Math.cos(a), cy + rr * Math.sin(a)]); } line(pts, C.soft, 2.5); }
         rot(cx, cy, d, () => { g.fillStyle = lost ? C.red : C.gold; g.fillRect(-9, -104, 18, 122); }); disc(cx, cy, 17, C.deep, C.silk);
         text(fault ? "FAULT" : lost ? "Out of step" : "Fault cleared", 360, 52, fault || lost ? C.red : C.gold, "left", 800, 1.7);
         text(`Rotor ${fmt(Math.abs(d) * 180 / Math.PI, 0)}° ${d < 0 ? "behind" : "ahead"}`, 360, 86, C.silk, "left");
         bar(410, 240, 118, 46, v.Pm / 1.4, C.gold, "turbine in", fmt(v.Pm, 2) + " pu"); bar(530, 240, 118, 46, Math.max(Pe, 0) / 1.4, C.blue, "power out", fmt(Pe, 2) + " pu");
       } };
   } },
 { id: "motor", name: "Motor starting", q: "Will the motor start its load?",
   ctl: [["vpct", "Supply voltage", 40, 110, 1, 100, "% of 400 V"], ["load", "Load torque", 0, 450, 5, 160, "N·m"], ["deep", "Deep-bar effect", 0, 4, .1, 2, ""]],
   hint: { load: "Turning force the machine on the shaft needs", deep: "Rotor bars resist more while starting. 2 means three times the resistance at standstill" },
   goal: ["With the deep-bar effect at 2, start a 160 N·m load on the lowest voltage that still works.", (r, v) => v.load === 160 && v.deep === 2 && r.ok && (r.runs(v.vpct - 1) ? "near" : true), "It works, but a lower voltage does too"],
   run(v) {
     const sweep = (vpct, N = 300) => { const m = { Vline: 4 * vpct, f: 50, poles: 4, R1: .3, X1: 1.1, R2: .28, X2: 1.4, Xm: 32, Rc: 600, deepBar: v.deep }; return Array.from({ length: N + 1 }, (_, k) => P.motorPoint(m, Math.max(1 - k / N, .0005))); };
     // speed climbs while torque beats the load; it stops where the curves cross
     const stop = (T) => { const k = T.findIndex((o) => o.torque <= v.load); if (k === 0) return 0; if (k < 0) return T[T.length - 1].speedRpm; const a = T[k - 1], b = T[k]; return a.speedRpm + (a.torque - v.load) / (a.torque - b.torque) * (b.speedRpm - a.speedRpm); };
     const runsAt = (T, n) => { let best = 0; T.forEach((o, k) => { if (o.torque > T[best].torque) best = k; }); return n >= T[best].speedRpm; };
     const T = sweep(v.vpct), n = stop(T), ok = runsAt(T, n), at = (rpm) => { const x = rpm / 1500 * 300, k = Math.min(Math.floor(x), 299), q = x - k; return { torque: T[k].torque + q * (T[k + 1].torque - T[k].torque), I: T[k].Iline + q * (T[k + 1].Iline - T[k].Iline) }; };
     const pts = T.map((o) => [o.speedRpm, o.torque]), rise = .78, speed = (u) => n * Math.min(u / rise, 1);
     return { ok, bad: !ok, runs: (pct) => { const t = sweep(pct); return runsAt(t, stop(t)); }, dur: 10, pace: "speed sweep", seek: (x) => n ? clamp(x / n, 0, 1) * rise : 0,
       answer: ok ? `Yes. It runs at ${fmt(n, 0)} rpm.` : n < 1 ? "No. It cannot move the load at all." : `No. It sticks at ${fmt(n, 0)} rpm and overheats.`,
       figs: [["Starting torque", fmt(T[0].torque, 0) + " N·m", "Turning force at standstill"], ["Starting current", fmt(T[0].Iline, 0) + " A", "Drawn from the line at standstill"], ["Highest torque", fmt(Math.max(...pts.map((p) => p[1])), 0) + " N·m", "The most it gives at this voltage"]],
       why: "Torque falls with the square of the voltage. At 58 % voltage, which is what star-delta starting gives, the motor makes about a third of its torque. Starting current stays far above running current until it speeds up.",
       plot: { series: [{ pts, label: "motor", at: .3 }, { pts: [[0, v.load], [1500, v.load]], colour: C.blue, w: 2.5, label: "load", at: .02 }], bad: !ok, xlabel: "Speed (rpm)", ylabel: "Torque (N·m)", ymin: 0, xmin: 0, xmax: 1500 },
       mark: (u) => [speed(u), at(speed(u)).torque],
       alt: "A four-pole motor seen end-on. Twelve stator coils light by phase, a field with four poles turns, and the rotor chases it.",
       draw(u) {
         const cx = 170, cy = 150, now = speed(u), field = u * 10 * .45 * TAU, done = Math.min(u, rise), turned = 10 * .45 * TAU * (n / 1500) * (done * done / (2 * rise) + Math.max(u - rise, 0)), { torque, I } = at(now);
         disc(cx, cy, 122, "#12604a", C.silk);
         // four poles: twelve coils, so each phase has four, half a field turn apart electrically
         for (let m = 0; m < 12; m++) { const k = [0, 2, 1][m % 3], a = m * TAU / 12; g.globalAlpha = .16 + .84 * Math.abs(Math.cos(2 * field - k * TAU / 3)); disc(cx + 101 * Math.sin(a), cy - 101 * Math.cos(a), 14, ["#ff7a66", "#ffd86b", "#7cc4ff"][k]); g.globalAlpha = 1; }
         disc(cx, cy, 82, C.deep, C.dim, 4);
         for (let m = 0; m < 4; m++) rot(cx, cy, field + m * TAU / 4, () => { const out = m % 2 === 0, tip = out ? -78 : -58, back = out ? 11 : -11; line([[0, -58], [0, -78]], out ? C.silk : C.blue, 4); line([[-8, tip + back], [0, tip], [8, tip + back]], out ? C.silk : C.blue, 4); });
         rot(cx, cy, turned, () => { disc(0, 0, 52, "#1a745a", C.silk); for (let k = 0; k < 12; k++) rot(0, 0, k * TAU / 12, () => disc(0, -40, 5.5, k ? C.silk : C.gold)); }); disc(cx, cy, 12, C.deep, C.silk);
         text(`${fmt(now, 0)} rpm`, 345, 40, C.gold, "left", 800, 2); text(`4-pole field, ${fmt(1500, 0)} rpm`, 345, 76, C.soft, "left", 500); text(`drawing ${fmt(I, 0)} A`, 345, 103, C.soft, "left", 500);
         const top = Math.max(v.load, ...pts.map((p) => p[1])); bar(395, 240, 118, 46, torque / top, ok ? C.gold : C.red, "motor", fmt(torque, 0) + " N·m"); bar(520, 240, 118, 46, v.load / top, C.blue, "load", v.load + " N·m");
       } };
   } },
 { id: "harmonics", name: "Harmonics", q: "What does a rectifier do to the current?",
   sel: ["kind", "Rectifier", [["4", "Single-phase"], ["6", "Six-pulse"], ["12", "Twelve-pulse"]], "6"],
   ctl: [["N", "Harmonics added up to", 1, 49, 2, 25, ""], ["f5", "5th harmonic filter", 0, 100, 5, 0, "%"], ["f7", "7th harmonic filter", 0, 100, 5, 0, "%"], ["Id", "DC current", 10, 500, 10, 100, "A"]],
   off: (v) => v.kind === "12" ? ["f5", "f7"] : [],
   hint: { N: "Highest harmonic in the drawing and the curve", Id: "Current on the smooth DC side of the rectifier" },
   goal: ["Keep the six-pulse rectifier and bring its distortion under 20 %.", (r, v) => v.kind === "6" && r.s.thd < .2],
   run(v) {
     const pulses = +v.kind, s = P.harmonics({ pulses, f5: v.f5 / 100, f7: v.f7 / 100 }), keep = (h) => h === 5 ? 1 - v.f5 / 100 : h === 7 ? 1 - v.f7 / 100 : 1;
     const parts = []; for (let h = 1; h <= v.N; h += 2) { const a = P.harmonicAmp(pulses, h) * keep(h); if (Math.abs(a) > 1e-9) parts.push([h, a]); }
     const wave = (x) => parts.reduce((y, [h, a]) => y + a * Math.cos(h * TAU * x), 0), a1 = P.harmonicAmp(pulses, 1), start = -.25;  // begin on a zero crossing
     const pts = Array.from({ length: 801 }, (_, k) => [k / 40, v.Id * wave(k / 800 + start)]), pure = Array.from({ length: 201 }, (_, k) => [k / 10, v.Id * a1 * Math.cos(TAU * (k / 200 + start))]);
     const tint = (h) => h === 1 ? C.blue : { 3: "#6fe3d4", 5: "#ff9d5c", 7: "#ff8fc0", 11: "#b9a6ff", 13: "#a8e85c" }[h] || C.silk;
     const thin = parts.filter(([h]) => h > 1 && h <= 13 && tint(h) !== C.silk).map(([h, a]) => ({ colour: tint(h), w: 1.5, pts: Array.from({ length: 401 }, (_, k) => [k / 20, v.Id * a * Math.cos(h * TAU * (k / 400 + start))]) }));
     return { s, dur: 9, pace: "slowed 450 times", seek: (x) => x / 20,
       answer: `It chops it into blocks. Distortion is ${fmt(s.thd * 100, 0)} %.`,
       figs: [["Total distortion (THD)", fmt(s.thd * 100, 1) + " %", "Everything that is not 50 Hz, compared with the 50 Hz part"], ["Current drawn", fmt(s.rms * v.Id, 1) + " A rms", "What the cable really carries"], ["Useful 50 Hz part", fmt(s.rms1 * v.Id, 1) + " A rms", "The part that delivers power"], ["Distortion power factor", fmt(s.factor, 3), "Useful current divided by total current"]],
       why: "A rectifier takes current in blocks, not in a smooth wave. Every block is a 50 Hz sine plus faster ones. The faster ones do no work, but they heat cables and transformers. More pulses cancel the lowest and largest of them.",
       plot: { series: [{ pts }, { pts: pure, colour: C.blue, w: 2, label: "50 Hz part", at: .5 }], under: thin, xlabel: "Time (ms), one cycle", ylabel: "Line current (A)" },
       mark: (u) => [u * 20, v.Id * wave(u + start)],
       alt: "Spinning arrows joined tip to tail, one colour for each harmonic, with the tip shown again enlarged. The height of the last tip is the current. Bars show the size of each harmonic as a share of the 50 Hz part.",
       draw(u) {
         const cx = 112, cy = 150, R = 74, zx = 290, zy = 150, zr = 80, Z = 2.5; let x = cx, y = cy;
         const chain = []; parts.forEach(([h, a]) => { const q = h * TAU * (u + start), nx = x + a * R * Math.sin(q), ny = y - a * R * Math.cos(q); chain.push([h, x, y, nx, ny, Math.abs(a) * R]); x = nx; y = ny; });
         line([[cx - 100, cy], [cx + 100, cy]], "#12604a", 2);
         chain.forEach(([h, ax, ay, bx, by, r], k) => { if (k < 2) disc(ax, ay, r, null, k ? "#1f7a60" : C.dim, k ? 1.5 : 3); line([[ax, ay], [bx, by]], tint(h), h === 1 ? 6 : 2.5); });
         disc(cx, cy, 5, C.blue); disc(x, y, 4, C.gold);
         // the same tip again, enlarged, so the small arrows can be told apart
         const tipX = chain.length ? chain[0][3] : cx, tipY = chain.length ? chain[0][4] : cy, big = (px, py) => [zx + (px - tipX) * Z, zy + (py - tipY) * Z];
         disc(tipX, tipY, zr / Z, null, C.soft, 1.5); g.setLineDash([2, 6]); line([[tipX, tipY - zr / Z], [zx, zy - zr]], C.soft, 1.5); line([[tipX, tipY + zr / Z], [zx, zy + zr]], C.soft, 1.5); g.setLineDash([]);
         disc(zx, zy, zr, "#0b4334", C.soft, 1.5); g.save(); g.beginPath(); g.arc(zx, zy, zr - 2, 0, TAU); g.clip();
         chain.slice(1).forEach(([h, ax, ay, bx, by], k) => { const p0 = big(ax, ay), p1 = big(bx, by), len = Math.hypot(p1[0] - p0[0], p1[1] - p0[1]), ux = (p1[0] - p0[0]) / (len || 1), uy = (p1[1] - p0[1]) / (len || 1), head = Math.min(10, len * .5), w = Math.max(5 - k * .7, 1.5);
           line([p0, p1], tint(h), w); line([[p1[0] - head * (ux - uy * .6), p1[1] - head * (uy + ux * .6)], p1, [p1[0] - head * (ux + uy * .6), p1[1] - head * (uy - ux * .6)]], tint(h), Math.min(w, 3)); });
         disc(zx, zy, 6, C.blue); const end = big(x, y); disc(end[0], end[1], 6, C.gold); g.restore();
         text("one arrow each", cx, 282, C.soft, "center", 500, .9); text("the tip, enlarged", zx, 282, C.soft, "center", 500, .9);
         text(`${fmt(v.Id * wave(u + start), 0)} A now`, 628, 24, C.gold, "right", 800, 1.5);
         const x0 = 390, w = 242, base = 230, H = 140, orders = [];
         for (let h = 1; orders.length < 7; h += 2) if (P.harmonicAmp(pulses, h)) orders.push(h);
         const step = w / orders.length;
         orders.forEach((h, k) => {
           const whole = Math.abs(P.harmonicAmp(pulses, h) / a1), px = x0 + k * step, mid = px + (step - 5) / 2, now = whole * keep(h), shown = h <= v.N;
           g.fillStyle = "#12604a"; g.fillRect(px, base - whole * H, step - 5, whole * H); g.fillStyle = shown ? tint(h) : "#1a745a"; g.fillRect(px, base - Math.max(now * H, 2), step - 5, Math.max(now * H, 2));
           text(fmt(now * 100, 0), mid, base - whole * H - 13, tint(h), "center", 700, .8);
           text(h, mid, base + 15, shown ? C.silk : "#8dbcab", "center", 700, .8);
         });
         text("size, % of 50 Hz", x0 + w / 2 - 2, 56, C.soft, "center", 500, .9);
         text("harmonic number", x0 + w / 2 - 2, 282, C.soft, "center", 500, .9);
       } };
   } },
 { id: "line", name: "Power line", q: "How much power can the line carry?", rest: .8,
   hint: { pf: "1 means all the current does useful work", Qc: "Reactive power fed in at the town, in Mvar" },
   ctl: [["P", "Town demand", 10, 200, 1, 80, "MW"], ["len", "Line length", 20, 240, 5, 100, "km"], ["pf", "Load power factor", .8, 1, .01, .95, ""], ["Qc", "Capacitors at the town", 0, 60, 2, 0, "Mvar"]],
   goal: ["Send 90 MW over 150 km and keep the town within 5 % of 132 kV.", (r, v) => v.P === 90 && v.len === 150 && r.now && Math.abs(r.now.V / 132 - 1) <= .05],
   run(v) {
     const p = { E: 132, r: .1, x: .4, b: 2.8e-6, len: v.len, pf: v.pf, Qc: v.Qc, P: v.P }, { Pmax, now } = P.lineSummary(p), rise = .8, at = (P1, low) => P.line({ ...p, P: Math.min(P1, Pmax * (1 - 1e-9)) }, low);
     const curve = (low) => Array.from({ length: 201 }, (_, k) => { const q = Pmax * (1 - (1 - k / 200) ** 2); return [q, at(q, low).V]; });
     // demand grows from nothing. Past the nose there is no answer: the voltage slides down the lower half of the curve
     const state = (u) => { const want = v.P * Math.min(u / rise, 1); if (want <= Pmax) return { want, P: want, ...at(want), fell: false }; const gone = clamp((want - Pmax) / (v.P - Pmax) * .6 + Math.max(0, u - rise) / (1 - rise) * .4, 0, 1), q = Pmax * (1 - .85 * gone); return { want, P: q, ...at(q, true), fell: true }; };
     const pct = now ? now.V / 132 * 100 : 0, ok = !!now && Math.abs(pct - 100) <= 5;
     return { now, Pmax, bad: !now, dur: 9, pace: "demand growing", seek: (x) => clamp(x / v.P, 0, 1) * rise,
       answer: !now ? `At most ${fmt(Pmax, 0)} MW. Ask for ${v.P} and the voltage collapses.` : `Up to ${fmt(Pmax, 0)} MW. At ${v.P} MW the town gets ${fmt(pct, 0)} % voltage${ok ? "." : pct < 95 ? ", which is too low." : ", which is too high."}`,
       figs: [["Voltage at the town", now ? fmt(now.V, 1) + " kV" : "collapsed", "Line to line. 132 kV is sent"], ["Most it can carry", fmt(Pmax, 0) + " MW", "The nose of the curve"], ["Lost as heat", now ? fmt(now.loss, 1) + " MW" : "–", "Warms the wires"], ["Line current", now ? fmt(now.I, 0) + " A" : "–", "In each of the three wires"]],
       why: "The line's own reactance uses up voltage as current flows. More demand means more current, which means still less voltage. At the nose of the curve the two effects run away. Capacitors at the town feed that reactance from close by and lift the curve.",
       plot: { series: [{ pts: [...curve(false), ...curve(true).reverse()] }], bad: !now, vline: { x: v.P, label: "demand" }, hlines: [{ y: 132 * .95, label: "5 % low", left: true }], xlabel: "Power reaching the town (MW)", ylabel: "Voltage at the town (kV)", ymin: 0, xmin: 0, xmax: Math.max(Pmax * 1.12, v.P * 1.05) },
       mark: (u) => { const s = state(u); return [s.P, s.V]; },
       alt: "A power station feeds a town over a line of pylons. The town's windows dim as the voltage falls.",
       draw(u) {
         const s = state(u), lit = clamp((s.V / 132 - .45) / .5, .06, 1), ground = 232, n = Math.round(clamp(v.len / 48, 1, 5)), xa = 138, xb = 452, px = Array.from({ length: n }, (_, k) => xa + (xb - xa) * (k + 1) / (n + 1));
         g.fillStyle = "#0b4334"; g.fillRect(-400, ground, 1440, 4);
         // power station: two cooling towers and a hall
         [[34, 1], [74, 1]].forEach(([x, k]) => { g.beginPath(); g.moveTo(x - 24, ground); g.quadraticCurveTo(x - 8, ground - 55, x - 16, ground - 96 * k); g.lineTo(x + 16, ground - 96 * k); g.quadraticCurveTo(x + 8, ground - 55, x + 24, ground); g.closePath(); g.fillStyle = "#1a745a"; g.fill(); g.fillStyle = C.soft; g.fillRect(x - 16, ground - 96 * k, 32, 4); });
         g.fillStyle = C.dim; g.fillRect(94, ground - 40, 36, 40); g.fillStyle = C.gold; for (let k = 0; k < 3; k++) g.fillRect(99 + k * 10, ground - 31, 6, 9);
         // conductors hang between the pylons and carry the charge
         const stops = [[112, ground - 44], ...px.map((x) => [x, 112]), [478, ground - 58]], hang = [];
         stops.slice(1).forEach(([x2, y2], k) => { const [x1, y1] = stops[k]; for (let j = k ? 1 : 0; j <= 12; j++) { const f = j / 12; hang.push([x1 + f * (x2 - x1), y1 + f * (y2 - y1) + 4 * 13 * f * (1 - f)]); } });
         line(hang.map(([x, y], k) => [x, y - 14 * Math.min(1, k / 12, (hang.length - 1 - k) / 12)]), C.dim, 2.5); line(hang, C.soft, 3);
         const travel = v.P * u * u / rise * 9;
         open(hang, travel, s.fell ? C.red : C.gold);
         px.forEach((x) => { line([[x - 15, ground], [x - 4, 92], [x, 78], [x + 4, 92], [x + 15, ground]], C.silk, 2.5); line([[x - 11, 200], [x + 7, 150], [x - 6, 115]], C.silk, 1.5); line([[x + 11, 200], [x - 7, 150], [x + 6, 115]], C.silk, 1.5); line([[x - 17, 98], [x + 17, 98]], C.silk, 3); line([[x - 21, 112], [x + 21, 112]], C.silk, 3); });
         // the town: windows as bright as the voltage allows
         [[482, 58, 3, 4], [520, 104, 3, 7], [560, 78, 4, 5], [606, 48, 2, 3]].forEach(([x, h, cols, rows], b) => { const w = cols * 10 + 4; g.fillStyle = "#1a745a"; g.fillRect(x, ground - h, w, h); for (let i = 0; i < cols; i++) for (let j = 0; j < rows; j++) { g.globalAlpha = (i * 7 + j * 5 + b * 3) % 11 === 0 ? .15 : lit; g.fillStyle = s.fell ? C.red : C.gold; g.fillRect(x + 4 + i * 10, ground - h + 7 + j * 13, 6, 8); g.globalAlpha = 1; } });
         if (v.Qc) { const cx = 466, y = ground - 16; line([[cx, ground - 50], [cx, y - 5]], C.blue, 3); line([[cx - 10, y - 5], [cx + 10, y - 5]], C.blue, 4); line([[cx - 10, y + 3], [cx + 10, y + 3]], C.blue, 4); line([[cx, y + 3], [cx, ground]], C.blue, 3); }
         text("132 kV", 14, 24, C.silk, "left", 800, 1.5); text("sent", 14, 48, C.soft, "left", 500, .95);
         text(`${fmt(s.V, 0)} kV`, 626, 26, s.fell || s.V < 125.4 ? C.red : C.gold, "right", 800, 2); text(s.fell ? "voltage collapse" : `arrives, ${fmt(s.V / 1.32, 0)} %`, 626, 56, C.soft, "right", 500, .95);
         text(`${v.len} km`, (xa + xb) / 2, 262, C.soft, "center", 600); text(s.fell ? `asks for ${fmt(s.want, 0)} MW` : `${fmt(s.P, 0)} MW`, 556, 262, C.silk, "center", 700); if (v.Qc) text(`${v.Qc} Mvar`, 466, 284, C.blue, "center", 600, .9);
       } };
   } },
 { id: "solar", name: "Solar and battery", q: "Will the lights stay on through the power cut?", rest: .52,
   ctl: [["kwp", "Solar panels", 0, 10, .5, 4, "kWp"], ["kwh", "Battery size", 0, 20, .5, 5, "kWh"], ["use", "House uses in a day", 5, 40, 1, 15, "kWh"], ["start", "Power cut starts", 6, 22, 1, 18, "h"], ["len", "Power cut lasts", 0, 8, .5, 4, "h"]],
   chk: ["keep", "Keep the battery for power cuts", false], out: { start: (x) => String(x).padStart(2, "0") + ":00" },
   hint: { kwp: "Output of the panels in full noon sun", kwh: "Energy it can hold. 0 means no battery" },
   goal: ["Ride out a 4 hour cut at 18:00 in a 15 kWh house. Use the smallest battery that works.", (r, v) => v.use === 15 && v.start === 18 && v.len === 4 && !r.s.darkMin && v.kwh > 0 && (r.dark(v.kwh - .5) > 0 || "near"), "It works, but a smaller battery does too"],
   run(v) {
     const p = { kwp: v.kwp, kwh: v.kwh, use: v.use, start: v.start, len: v.len, keep: v.keep }, s = P.solarDay(p), day = s.day, at = (u) => day[Math.min(Math.floor(u * 1440), 1439)], first = day.find((d) => d.dark);
     const clock = (h) => { const m = Math.round(h * 60) % 1440; return String(Math.floor(m / 60)).padStart(2, "0") + ":" + String(m % 60).padStart(2, "0"); };
     const pts = day.filter((_, k) => k % 5 === 0).map((d) => [d.hour, d.soc * 100]);
     return { s, bad: s.darkMin > 0, dark: (kwh) => P.solarDay({ ...p, kwh, keep: true }).darkMin, dur: 14, pace: "a day in 14 s", seek: (x) => (x - 6) / 24,  // smallest battery: judged with it kept full
       answer: !v.len ? "There is no cut to ride out." : !v.kwh && v.kwp ? "No. Without a battery the inverter switches off with the grid." : s.darkMin ? `No. The lights go out at ${clock(first.hour)}, for ${s.darkMin >= 60 ? fmt(s.darkMin / 60, 1) + " hours" : s.darkMin + " minutes"}.` : "Yes. Nobody notices the cut.",
       figs: [["Time in the dark", s.darkMin >= 60 ? fmt(s.darkMin / 60, 1) + " h" : s.darkMin + " min", "While the cut lasts"], ["Bought from the grid", fmt(s.grid, 1) + " kWh", "Over the whole day"], ["Made by the panels", fmt(s.solar, 1) + " kWh", "On a clear day"], ["Solar with no use for it", fmt(s.spill, 1) + " kWh", "Made, but the house and battery were full"]],
       why: "The panels peak at noon and the house peaks at supper, so the battery has to carry energy from one to the other. If it feeds the house every evening you buy less power, but it is half empty when a cut comes. Keeping it full does the opposite.",
       plot: { series: [{ pts }], bad: s.darkMin > 0, band: v.len ? [v.start, v.start + v.len, "power cut"] : null, hlines: v.kwh ? [{ y: 10, label: "battery stops here" }] : [], xlabel: "Time of day", ylabel: "Battery charge (%)", ymin: 0, ymax: 105, xmin: 6, xmax: 30, xticks: [6, 9, 12, 15, 18, 21, 24, 27, 30], xname: (h) => String(h % 24).padStart(2, "0") + ":00" },
       mark: (u) => { const d = at(u); return [6 + u * 24, d.soc * 100]; },
       alt: "A house with solar panels, a battery and a grid connection. Dots show where the power flows as the sun crosses the sky.",
       draw(u) {
         const d = at(u), ground = 226, sun = (d.hour - 6) / 12, wire = (path, kw, colour) => { line(path, "#12604a", 5); if (Math.abs(kw) > .01) open(path, Math.sign(kw) * u * 2600, colour, 22, 3 + Math.min(Math.abs(kw), 5) * .5); };
         const kw = (x) => fmt(Math.abs(x), 1) + " kW";
         if (sun < 1) { const a = Math.PI * (1 - sun), sx = 330 + 240 * Math.cos(a), sy = 214 - 178 * Math.sin(a); for (let k = 0; k < 10; k++) rot(sx, sy, k * TAU / 10 + u * 6, () => line([[0, -23], [0, -30]], C.gold, 3)); disc(sx, sy, 17, C.gold); }
         else { const a = Math.PI * (1 - (sun - 1)), sx = 330 + 240 * Math.cos(a), sy = 214 - 178 * Math.sin(a); disc(sx, sy, 14, C.soft); disc(sx + 7, sy - 4, 12, C.deep); [[190, 60], [262, 28], [420, 44], [500, 24], [590, 70], [230, 100]].forEach(([x, y]) => disc(x, y, 1.8, C.soft)); }
         g.fillStyle = "#0b4334"; g.fillRect(-400, ground, 1440, 4);
         wire([[100, 196], [262, 196]], d.grid, C.blue); wire([[498, 196], [398, 196]], d.bat, C.gold);
         // pylon, house, battery
         const live = !d.cut; line([[52, ground], [66, 112], [72, 98], [78, 112], [92, ground]], live ? C.silk : C.red, 3); line([[56, 194], [83, 152], [68, 118]], live ? C.silk : C.red, 1.5); line([[88, 194], [61, 152], [76, 118]], live ? C.silk : C.red, 1.5); line([[46, 118], [98, 118]], live ? C.silk : C.red, 3); line([[52, 134], [92, 134]], live ? C.silk : C.red, 3);
         g.fillStyle = "#1a745a"; g.fillRect(264, 146, 132, ground - 146); g.beginPath(); g.moveTo(248, 148); g.lineTo(330, 90); g.lineTo(412, 148); g.closePath(); g.fillStyle = C.dim; g.fill();
         const on = d.dark ? "#0b3a2e" : C.gold; [[282, 164], [352, 164]].forEach(([x, y]) => { g.fillStyle = on; g.fillRect(x, y, 28, 26); line([[x + 14, y], [x + 14, y + 26]], "#1a745a", 2.5); line([[x, y + 13], [x + 28, y + 13]], "#1a745a", 2.5); }); g.fillStyle = C.deep; g.fillRect(319, 178, 22, ground - 178); disc(336, 204, 1.8, C.silk);
         if (v.kwp) { const n = Math.ceil(v.kwp / 2), glow = d.pv / Math.max(v.kwp * .65, .01); rot(330, 90, Math.atan2(58, 82), () => { for (let k = 0; k < n; k++) { g.fillStyle = "#2f78b0"; g.fillRect(7 + k * 18, -8, 16, 9); g.globalAlpha = glow; g.fillStyle = "#c5e6ff"; g.fillRect(7 + k * 18, -8, 16, 9); g.globalAlpha = 1; } }); }
         if (v.kwh) { const h = 44 + v.kwh * 3.4, y = ground - h; g.fillStyle = C.silk; g.fillRect(514, y - 7, 18, 7); g.fillRect(498, y, 50, h); g.fillStyle = C.deep; g.fillRect(502, y + 4, 42, h - 8); g.fillStyle = d.soc < .101 ? C.red : C.gold; const f = (h - 14) * d.soc; g.fillRect(505, ground - 7 - f, 36, f); text(`${fmt(d.soc * 100, 0)} %`, 560, ground - h / 2, C.silk, "left", 800, 1.15); }
         text(clock(d.hour), 16, 30, C.silk, "left", 800, 2); text(d.dark ? "lights out" : d.cut ? "power cut" : "grid on", 16, 58, d.cut ? C.red : C.soft, "left", 600);
         text(d.cut ? "grid off" : `grid ${kw(d.grid)}`, 72, 254, d.cut ? C.red : C.soft, "center", 600); text(`house ${kw(d.dark ? 0 : d.load)}`, 330, 254, C.silk, "center", 700); text(`sun ${kw(d.pv)}`, 330, 280, C.gold, "center", 600);
         text(!v.kwh ? (d.cut && v.kwp ? "inverter off" : "no battery") : d.bat > .01 ? `giving ${kw(d.bat)}` : d.bat < -.01 ? `taking ${kw(d.bat)}` : "resting", 523, 254, C.soft, "center", 600);
       } };
   } }
];
// equations, limits and proof for each experiment, in the order the tabs show them
const THEORY = {
 rlc: { eqs: [["Loop", "V = R i + L \\frac{d i}{d t} + v_C", "V supply, R resistance, i current, L inductance, v_C capacitor voltage, t time"], ["Damping ratio", "ζ = \\frac{R}{2} \\sqrt{\\frac{C}{L}}", "ζ (zeta) says how quickly ringing dies. C capacitance"], ["Natural frequency", "f_0 = \\frac{1}{2 π \\sqrt{L C}}", "f_0 rings per second with no resistance"]],
   limits: ["The parts are ideal: a real coil has resistance and stray capacitance of its own.", "The supply steps in no time and never sags.", "R1 stands for every resistance in the loop."],
   proof: "At a damping ratio of 0.5 control textbooks give 16.3 % overshoot. This model gives 16.3 %. It also agrees with a separate step-by-step solution to a tenth of a millivolt." },
 converter: { eqs: [["Buck", "V_o = D V_i", "V_o output, V_i input, D duty cycle (0 to 1)"], ["Boost", "V_o = \\frac{V_i}{1 - D}", "Steps the voltage up"], ["Buck-boost", "V_o = -\\frac{D}{1 - D} V_i", "Up or down, with the sign turned over"], ["Current never stops while", "\\frac{2 L f}{R} > K_{\\text{crit}}", "L inductance, f switching frequency, R load. K_crit is the boundary: 1 − D for buck, D(1 − D)² for boost, (1 − D)² for buck-boost"]],
   limits: ["Switch, diode and coil lose nothing. A real boost circuit cannot reach the highest ratios shown here.", "It shows the settled state, not the start.", "The output capacitor is taken as large, so the output is nearly flat."],
   proof: "A separate simulation opens and closes the switch and follows the circuit 20 ns at a time until it settles. All five cases, heavy and light load, land within half a percent of the formulas." },
 harmonics: { eqs: [["Orders present", "h = k p ± 1", "h harmonic number (h × 50 Hz), p pulses of the rectifier, k = 1, 2, 3 and so on"], ["Size of each", "\\frac{I_h}{I_1} = \\frac{1}{h}", "I_h size of harmonic h, I_1 size of the 50 Hz part"], ["Distortion", "\\text{THD} = \\frac{\\sqrt{I_3^2 + I_5^2 + I_7^2 + …}}{I_1}", "THD, total harmonic distortion"]],
   limits: ["The DC side is perfectly smooth. A small drive with a capacitor and no choke is far worse.", "The current switches at once. Real grid reactance rounds the corners and shrinks the high orders.", "A filter here only removes current. A real one can also resonate with the grid.", "The slider for harmonics changes the drawing and the curve. The THD figure always counts every order."],
   proof: "A square wave is published at 48.3 % THD. This model gives 48.34 %, and adding 100,000 harmonics one by one gives the same." },
 motor: { eqs: [["Torque", "T = \\frac{3 I_2^2 R_2}{s ω_s}", "T torque, I_2 rotor current, R_2 rotor resistance, s slip, ω_s field speed in radians per second"], ["Slip", "s = \\frac{n_s - n}{n_s}", "How far the shaft lags: n_s field speed, n shaft speed, in rpm"], ["Field speed", "n_s = \\frac{120 f}{p}", "f supply frequency (50 Hz), p number of poles (4 here)"]],
   limits: ["It is the steady-state circuit at each speed. The first few cycles of a real start carry higher peaks.", "Iron does not saturate, so real starting current is somewhat higher.", "The deep-bar slider raises rotor resistance in a straight line with slip, which is a simplification.", "No friction, and no heating of the windings over time."],
   proof: "The University of Utah's ECE 3600 worked example gives 59.91 A and 332 N·m at 4 % slip, and 1,605 N·m at most. This model gives the same three numbers." },
 line: { eqs: [["Voltage drop", "ΔV ≈ \\frac{R P + X Q}{V}", "R and X the line's resistance and reactance, P real power, Q reactive power, V voltage"], ["Most power, no losses", "P_{\\text{max}} = \\frac{E^2 \\cos φ}{2 X (1 + \\sin φ)}", "E sending voltage, cos φ the load's power factor"], ["Capacitors", "Q_C = \\frac{V^2}{X_C}", "Q_C reactive power they give, X_C their reactance"]],
   limits: ["Typical 132 kV values: 0.1 Ω and 0.4 Ω per km, 2.8 µS per km. A real line has its own.", "The sending end holds 132 kV whatever happens. A real station runs out of reactive power.", "The town always takes its full power. Real lamps and heaters take less when the voltage falls.", "The line's heat limit is not included. Short lines reach it long before the voltage collapses.", "Steady state only, and all three phases are equal."],
   proof: "Without losses and at unity power factor the most a line can carry is half its short-circuit power. This model gives exactly that, and matches a separate load-flow iteration to a hundredth of a volt." },
 swing: { eqs: [["Swing equation", "\\frac{2 H}{ω_s} \\frac{d^2 δ}{d t^2} = P_m - P_e", "H inertia, ω_s grid speed in radians per second, δ rotor angle ahead of the grid, P_m turbine power, P_e electrical power"], ["Power sent", "P_e = \\frac{E V}{X} \\sin δ", "E voltage behind the machine, V grid voltage, X reactance between them, all in pu"], ["Dead short, time limit", "t_c = \\sqrt{\\frac{4 H (δ_c - δ_0)}{ω_s P_m}}", "t_c latest clearing time, δ_c critical angle, δ_0 starting angle"]],
   limits: ["One machine against a grid that never moves.", "The turbine pushes equally hard all the time, and nothing damps the swing.", "The voltage behind the machine stays constant, which holds for about the first second."],
   proof: "The worked example in the Indian NPTEL course, chapter 9 (50 Hz, H = 4 s), finds a limit of 0.253 s. This model gives 0.2529 s." },
 frequency: { eqs: [["Balance", "2 H \\frac{d Δf}{d t} = ΔP_m - ΔP - D Δf", "Δf change in frequency, ΔP_m extra turbine power, ΔP power lost, D load damping, all as shares of the grid"], ["Governor and turbine", "ΔP_m = -\\frac{Δf}{R} * \\frac{1 + 0.3 T s}{1 + T s}", "R droop, T reheat time constant, s the Laplace variable (rate of change)"], ["Settles at", "Δf = \\frac{-ΔP}{D + 1 / R}", "Where it rests once the governors have answered"]],
   limits: ["The whole grid is one machine with reheat steam turbines. 30 % of their answer is immediate.", "No load shedding and no batteries. The dashed line marks 49.2 Hz, taken here as the start of automatic load shedding in South Africa. That figure was not checked against the grid code itself. The model draws the line but sheds nothing.", "The control centre's slower action, which brings back 50 Hz, is left out.", "Governors have no upper limit here."],
   proof: "The lowest point agrees with a separate step-by-step solution to 0.00001 Hz, and the settled value with the closed formula." },
 solar: { eqs: [["Battery", "\\frac{d E}{d t} = η P_{\\text{in}} - \\frac{P_{\\text{out}}}{η}", "E energy stored, η efficiency each way (0.95), P_in charging power, P_out power given"], ["Panels on a clear day", "P = 0.65 P_{\\text{peak}} \\sin \\frac{π (t - 6)}{12}", "t hour of the day, P_peak the panels' rating"], ["How long it lasts", "t = \\frac{0.9 * 0.95 E}{P_{\\text{house}}}", "E battery size, P_house what the house draws"]],
   limits: ["In a cut the panels only work through a hybrid inverter that can run without the grid. With no battery this model shuts them off.", "Every day is clear. The panels make 5 kWh a day from each kWp, about the yearly average at the best South African sites. Cloud and winter give less.", "The house pattern is a typical shape with peaks at breakfast and supper, not a measurement.", "90 % of the battery is usable and 95 % survives each way.", "The inverter has no power limit. A real one may trip when a kettle and an oven run together."],
   proof: "By hand, a 5 kWh battery runs a steady 1 kW for 4 h 16 min. The model gives 4 h 16 min, and the day's energy adds up to the last watt-hour." }
};
MODS.sort((a, b) => Object.keys(THEORY).indexOf(a.id) - Object.keys(THEORY).indexOf(b.id)).forEach((m) => Object.assign(m, THEORY[m.id]));

// ---------- plot
let scale = null;
function plot(o, pinned) {
  const svg = $("plot"), W = svg.clientWidth || 600, H = svg.clientHeight || 270, m = { l: 60, r: o.xname ? 28 : 22, t: 22, b: 44 };
  const all = [...(o.under || []).map((s) => ({ w: 1.8, ...s })), ...(pinned ? [{ ...pinned, pinned: true }] : []), ...o.series], xs = all.flatMap((s) => s.pts.map((p) => p[0])), ys = all.flatMap((s) => s.pts.map((p) => p[1])).concat((o.hlines || []).map((h) => h.y));
  let x0 = o.xmin ?? Math.min(...xs), x1 = o.xmax ?? Math.max(...xs), y0 = o.ymin ?? Math.min(...ys), y1 = o.ymax ?? Math.max(...ys);
  if (pinned) x1 = Math.max(x1, ...pinned.pts.map((p) => p[0]));
  if (y1 - y0 < 1e-12) { y0 -= 1; y1 += 1; }
  const pad = (y1 - y0) * .08; if (o.ymin === undefined) y0 -= pad; if (o.ymax === undefined) y1 += pad;
  const X = (x) => m.l + (x - x0) / (x1 - x0) * (W - m.l - m.r), Y = (y) => H - m.b - (clamp(y, y0, y1) - y0) / (y1 - y0) * (H - m.t - m.b);
  const ticks = (a, b, n) => { const s = 10 ** Math.floor(Math.log10((b - a) / n)), st = [1, 2, 5, 10].map((k) => k * s).find((k) => (b - a) / k <= n) || s * 10, out = []; for (let v = Math.ceil(a / st) * st; v <= b + 1e-9; v += st) out.push(+v.toPrecision(10)); return out; };
  let h = "";
  if (o.band) h += `<rect x="${X(o.band[0])}" y="${m.t}" width="${X(o.band[1]) - X(o.band[0])}" height="${H - m.t - m.b}" fill="${C.red}" opacity=".22"/><text x="${(X(o.band[0]) + X(o.band[1])) / 2}" y="${m.t - 7}" text-anchor="middle" style="fill:${C.red};font-weight:650">${o.band[2]}</text>`;
  for (const t of ticks(y0, y1, Math.max(3, Math.floor(H / 55)))) h += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(t)}" y2="${Y(t)}" stroke="#145a47"/><text x="${m.l - 9}" y="${Y(t) + 4}" text-anchor="end">${fmt(t, 6).replace(/\.?0+$/, "")}</text>`;
  for (const t of o.xticks?.filter((_, k) => W > 560 || k % 2 === 0) || ticks(x0, x1, Math.max(3, Math.floor(W / 90)))) h += `<text x="${X(t)}" y="${H - m.b + 18}" text-anchor="middle">${o.xname ? o.xname(t) : t.toLocaleString("en-GB")}</text>`;
  for (const l of o.hlines || []) h += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(l.y)}" y2="${Y(l.y)}" stroke="${l.colour || C.soft}" stroke-dasharray="3 6"/>`;
  if (o.vline) h += `<line x1="${X(o.vline.x)}" x2="${X(o.vline.x)}" y1="${m.t}" y2="${H - m.b}" stroke="${C.blue}" stroke-width="2.5"/><text x="${X(o.vline.x) - 7}" y="${(m.t + H - m.b) / 2 + 5}" text-anchor="end" style="fill:${C.blue};font-weight:700">${o.vline.label}</text>`;
  for (const s of all) {
    const colour = s.pinned ? C.soft : s.colour || (o.bad ? C.red : C.gold);
    h += `<path d="${s.pts.map((p, i) => `${i ? "L" : "M"}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join("")}" fill="none" stroke="${colour}" stroke-width="${s.pinned ? 2 : s.w || 3.5}" ${s.pinned ? 'stroke-dasharray="7 6"' : ""} stroke-linejoin="round"/>`;
    if (s.label) { const p = s.pts[Math.floor((s.pts.length - 1) * s.at)]; h += `<text x="${X(p[0]) + 6}" y="${Y(p[1]) - 10}" style="fill:${colour};font-weight:700">${s.label}</text>`; }
  }
  for (const l of o.hlines || []) h += `<text x="${l.left ? m.l + 6 : W - m.r}" y="${Y(l.y) + (l.left ? 17 : -7)}" text-anchor="${l.left ? "start" : "end"}"${l.colour ? ` style="fill:${l.colour}"` : ""}>${l.label}</text>`;
  h += `<text x="${(m.l + W - m.r) / 2}" y="${H - 8}" text-anchor="middle">${o.xlabel}</text><text transform="translate(15 ${(m.t + H - m.b) / 2}) rotate(-90)" text-anchor="middle">${o.ylabel}</text>`;
  h += `<line id="ph" y1="${m.t}" y2="${H - m.b}" stroke="#fff" stroke-width="1.5" opacity=".55"/><circle id="pd" r="7.5" fill="#fff" stroke="${C.deep}" stroke-width="3"/>`;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.innerHTML = h; svg.setAttribute("aria-label", `${o.ylabel} against ${o.xlabel}`);
  scale = { X, Y, at: (px) => x0 + clamp((px - m.l) / (W - m.l - m.r), 0, 1) * (x1 - x0), head: $("ph"), dot: $("pd") };
}

// ---------- equations: a small part of TeX, turned into MathML, which browsers draw themselves
function tex(s) {
  let i = 0;
  const skip = () => { while (s[i] === " ") i++; };
  const atom = () => {
    skip();
    if (s[i] === "{") { i++; const r = row("}"); i++; return r; }
    if (s[i] === "\\") {
      const name = /^[a-z]+/i.exec(s.slice(++i))[0]; i += name.length;
      if (name === "frac") { const a = atom(); return `<mfrac>${a}${atom()}</mfrac>`; }
      if (name === "sqrt") return `<msqrt>${atom()}</msqrt>`;
      if (name === "text") { const j = s.indexOf("}", i), r = `<mtext>${s.slice(i + 1, j)}</mtext>`; i = j + 1; return r; }
      return `<mspace width=".17em"></mspace><mi>${name}</mi><mspace width=".17em"></mspace>`;  // sin, cos and so on
    }
    const n = /^[\d.]+/.exec(s.slice(i)); if (n) { i += n[0].length; return `<mn>${n[0]}</mn>`; }
    const c = s[i++]; return /\p{L}/u.test(c) ? `<mi>${c}</mi>` : /[()]/.test(c) ? `<mo stretchy="false" lspace="0" rspace="0">${c}</mo>` : `<mo>${{ "-": "−", "<": "&lt;", ">": "&gt;", "*": "·" }[c] || c}</mo>`;
  };
  const row = (end) => { let out = ""; for (skip(); i < s.length && s[i] !== end; skip()) { let a = atom(), lo, hi; while (s[i] === "_" || s[i] === "^") s[i++] === "_" ? lo = atom() : hi = atom(); out += lo && hi ? `<msubsup>${a}${lo}${hi}</msubsup>` : lo ? `<msub>${a}${lo}</msub>` : hi ? `<msup>${a}${hi}</msup>` : a; } return `<mrow>${out}</mrow>`; };
  return row();
}

// ---------- page state
let mod, res, u = 0, playing = !matchMedia("(prefers-reduced-motion: reduce)").matches, pins = {}, lastT = 0, queued = 0;
const vals = Object.fromEntries(MODS.map((m) => [m.id, defaults(m)]));
function defaults(m) { const v = Object.fromEntries(m.ctl.map((c) => [c[0], c[5]])); if (m.sel) v[m.sel[0]] = m.sel[3]; if (m.chk) v[m.chk[0]] = m.chk[2]; return v; }

function frame() {  // draw the device and the playhead at moment u
  u = clamp(u || 0, 0, 1);  // no model may be asked for a moment outside the experiment
  const moment = Math.round(1000 * u), percent = Math.round(moment / 10) + "%";
  $("moment").value = moment;
  if ($("moment").getAttribute("aria-valuetext") !== percent) $("moment").setAttribute("aria-valuetext", percent);
  $("moment").style.setProperty("--p", percent);
  const cv = $("stage"), W = cv.clientWidth, H = cv.clientHeight, dpr = Math.min(devicePixelRatio || 1, 2);
  if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
  const k = Math.min(W / 640, H / 300); F = clamp(12.5 / k, 15, 19); K = k || 1;
  g = cv.getContext("2d"); g.setTransform(1, 0, 0, 1, 0, 0); g.clearRect(0, 0, cv.width, cv.height);
  g.setTransform(dpr * k, 0, 0, dpr * k, dpr * (W - 640 * k) / 2, dpr * (H - 300 * k) / 2);
  res.draw(u);
  const [x, y] = res.mark(u); scale.head.setAttribute("x1", scale.X(x)); scale.head.setAttribute("x2", scale.X(x)); scale.dot.setAttribute("cx", scale.X(x)); scale.dot.setAttribute("cy", scale.Y(y));
}
function update() {  // a control moved
  const v = vals[mod.id]; res = mod.run(v);
  for (const c of mod.ctl) { const e = $("c-" + c[0]); e.style.setProperty("--p", `${(v[c[0]] - c[2]) / (c[3] - c[2]) * 100}%`); const said = mod.out?.[c[0]]?.(v[c[0]]) ?? `${v[c[0]].toLocaleString("en-GB")} ${c[6]}`.trim(); $("o-" + c[0]).textContent = said; e.setAttribute("aria-valuetext", said); e.closest(".row").hidden = !!mod.off && mod.off(v).includes(c[0]); }
  $("answer").textContent = res.answer; $("answer").classList.toggle("bad", !!res.bad); $("why").textContent = res.why; $("pace").textContent = res.pace; $("stage").setAttribute("aria-label", res.alt);
  $("figs").innerHTML = res.figs.map(([a, b, c]) => `<div><dt>${a}</dt><dd>${b}</dd><dd class="what">${c}</dd></div>`).join("");
  const done = mod.goal[1](res, v); $("try").classList.toggle("done", done === true); $("try").firstChild.textContent = done === true ? "Done. " : done === "near" ? mod.goal[2] : "Try this";
  plot(res.plot, pins[mod.id]); frame();
}
const label = () => { const on = !!pins[mod.id]; $("pin").setAttribute("aria-pressed", on); $("pin").textContent = on ? "Unpin curve" : "Pin curve"; };
const later = () => { queued ||= requestAnimationFrame(() => { queued = 0; update(); link(); }); };
let animation = 0, hold = 0;
function setPlay(on) {
  playing = on;
  hold = 0;
  $("play").textContent = on ? "Pause" : "Play";
  if (!on) { if (animation) cancelAnimationFrame(animation); animation = 0; }
  else if (!animation) { lastT = performance.now(); animation = requestAnimationFrame(tick); }
}
$("moment").oninput = e => { setPlay(false); u = +e.target.value / 1000; frame(); };

// the address holds the experiment and every setting that was changed, so a link reopens the same bench
function link() {
  const v = vals[mod.id], d = defaults(mod), q = Object.keys(v).filter((k) => v[k] !== d[k]).map((k) => k + "=" + (v[k] === true ? 1 : v[k] === false ? 0 : v[k])).join("&");
  history.replaceState(null, "", "#" + mod.id + (q ? "?" + q : ""));
}
function read(m, query) {  // only known names, and only values the controls allow
  const v = vals[m.id];
  for (const [k, x] of new URLSearchParams(query)) {
    const c = m.ctl.find((c) => c[0] === k);
    if (c && x !== "" && isFinite(x)) v[k] = +(c[2] + Math.round((clamp(+x, c[2], c[3]) - c[2]) / c[4]) * c[4]).toFixed(6);
    else if (m.chk?.[0] === k) v[k] = x === "1";
    else if (m.sel?.[0] === k && m.sel[2].some((o) => o[0] === x)) v[k] = x;
  }
}
let toHeading = false;
function show() {
  hold = 0;
  const [id, query] = location.hash.slice(1).split("?"), was = mod;
  mod = MODS.find((m) => m.id === id) || MODS[0]; u = playing ? 0 : mod.rest ?? 1;
  if (query) read(mod, query);
  const v = vals[mod.id];
  for (const a of $("tabs").children) a.getAttribute("href") === "#" + mod.id ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current");  // the tabs are built once, so focus stays on them
  $("question").textContent = mod.q; document.title = `${mod.name} | EE Sim Lab`;
  $("ctl").innerHTML = (mod.sel ? `<fieldset class="pick"><legend>${mod.sel[1]}</legend>${mod.sel[2].map(([k, t]) => `<label><input type="radio" name="${mod.sel[0]}" value="${k}" ${k === v[mod.sel[0]] ? "checked" : ""}><span>${t}</span></label>`).join("")}</fieldset>` : "")
    + (mod.chk ? `<label class="chk"><input type="checkbox" name="${mod.chk[0]}" ${v[mod.chk[0]] ? "checked" : ""}>${mod.chk[1]}</label>` : "")
    + mod.ctl.map(([k, t, a, b, s]) => `<div class="row"><label for="c-${k}">${t}</label><output id="o-${k}" for="c-${k}"></output>${mod.hint?.[k] ? `<small id="h-${k}">${mod.hint[k]}</small>` : ""}<input type="range" id="c-${k}" name="${k}" min="${a}" max="${b}" step="${s}" value="${v[k]}"${mod.hint?.[k] ? ` aria-describedby="h-${k}"` : ""}></div>`).join("")
    + `<p class="try" id="try"><b>Try this</b>${mod.goal[0]}</p>`;
  $("eqs").innerHTML = mod.eqs.map(([name, e, sym]) => `<div><dt>${name}</dt><dd><math display="block">${tex(e)}</math></dd><dd class="sym">${sym.replace(/([A-Za-zηδωΔP])_(\w+)/g, "$1<sub>$2</sub>")}</dd></div>`).join("");
  $("limits").innerHTML = mod.limits.map((t) => `<li>${t}</li>`).join(""); $("proof").textContent = mod.proof;
  const next = MODS[(MODS.indexOf(mod) + 1) % MODS.length]; $("next").href = "#" + next.id; $("next").textContent = "Next: " + next.name;
  label();
  const cur = $("tabs").querySelector("[aria-current]"); $("tabs").scrollLeft = cur.offsetLeft - $("tabs").offsetLeft - 60;
  update();
  if (was && was !== mod) { scrollTo(0, 0); if (toHeading) $("question").focus({ preventScroll: true }); }  // a new experiment starts at its question
  toHeading = false;
}
$("next").onclick = () => { toHeading = true; };
// on a narrow screen the pictures stick to the top: a control reached by keyboard must never sit behind them
addEventListener("focusin", (e) => {
  const view = document.querySelector(".view"), el = e.target;
  if (!el.matches(":focus-visible") || view.contains(el) || !el.closest("main") || el.id === "question" || getComputedStyle(view).position !== "sticky") return;
  requestAnimationFrame(() => { const r = (el.closest(".row, label") || el).getBoundingClientRect(), v = view.getBoundingClientRect(); if (r.left < v.right - 1 && r.top < v.bottom + 8) scrollBy(0, r.top - v.bottom - 8); });
});
$("ctl").addEventListener("input", (e) => { const t = e.target; vals[mod.id][t.name] = t.type === "range" ? +t.value : t.type === "checkbox" ? t.checked : t.value; later(); });
$("reset").onclick = () => { vals[mod.id] = defaults(mod); link(); show(); };
$("save").onclick = () => {  // the curve and its settings, for a spreadsheet or a lab report
  const v = vals[mod.id], cell = (x) => /[",]/.test(x) ? `"${x}"` : x, rows = [["EE Sim Lab", mod.name], ...mod.ctl.filter((c) => !mod.off?.(v).includes(c[0])).map((c) => [`${c[1]}${c[6] ? ` (${c[6]})` : ""}`, v[c[0]]]), ...(mod.sel ? [[mod.sel[1], v[mod.sel[0]]]] : []), ...(mod.chk ? [[mod.chk[1], v[mod.chk[0]] ? "yes" : "no"]] : []), ...res.figs, [], [res.plot.xlabel, res.plot.ylabel], ...res.plot.series[0].pts];
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob(["\ufeff" + rows.map((r) => r.map((x) => cell(String(x))).join(",")).join("\n")], { type: "text/csv" })); a.download = `ee-sim-lab-${mod.id}.csv`; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1e3);
};
$("play").onclick = () => { if (!playing && u >= 1) u = 0; setPlay(!playing); };
$("pin").onclick = () => { pins[mod.id] = pins[mod.id] ? null : { pts: res.plot.series[0].pts }; label(); update(); };
// drag along the plot to move through time
const scrub = (e) => { if (e.type === "pointerdown") { $("plot").setPointerCapture(e.pointerId); setPlay(false); } else if (!e.buttons) return; u = res.seek(scale.at(e.clientX - $("plot").getBoundingClientRect().left)); frame(); };  // the moment on this curve, not on the axis: a pinned curve may be longer
$("plot").addEventListener("pointerdown", scrub); $("plot").addEventListener("pointermove", scrub);
addEventListener("hashchange", show);
new ResizeObserver(() => { if (res) later(); }).observe($("plot"));
document.fonts?.ready.then(() => res && frame());

function tick(now) {
  const dt = clamp((now - lastT) / 1000, 0, .05); lastT = now;  // the first frame's time can be earlier than the clock read in setPlay
  if (u >= 1) { hold += dt; if (hold > 1.2) { hold = 0; u = 0; frame(); } }
  else { u = Math.min(1, u + dt / res.dur); frame(); }
  animation = requestAnimationFrame(tick);
}
$("tabs").innerHTML = MODS.map((m) => `<a href="#${m.id}">${m.name}</a>`).join("");
setPlay(playing); show();
window.Lab = { MODS, defaults, tex };
})();
