/* EE Sim Lab: each experiment draws the real device at one moment, and the plot marks the same moment.
   Physics lives in lab-physics.js. Everything here is drawing and controls. */
"use strict";
(() => {
const P = window.LabPhysics, $ = (id) => document.getElementById(id), TAU = 2 * Math.PI;
const fmt = (x, d = 2) => x === null || !isFinite(x) ? "–" : Number(x).toLocaleString("en-GB", { maximumFractionDigits: d, minimumFractionDigits: d });
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const C = { silk: "#f2f7f3", soft: "#b4d2c5", dim: "#2c7c63", gold: "#f0c04a", red: "#ff7a66", blue: "#7cc4ff", deep: "#06332a" };

// ---------- drawing helpers. Every scene is drawn in a 640 x 300 space.
let g, F = 15;
const line = (pts, colour = C.silk, w = 3) => { g.beginPath(); pts.forEach((p, i) => g[i ? "lineTo" : "moveTo"](p[0], p[1])); g.strokeStyle = colour; g.lineWidth = w; g.lineJoin = g.lineCap = "round"; g.stroke(); };
const disc = (x, y, r, fill, stroke, w = 3) => { g.beginPath(); g.arc(x, y, r, 0, TAU); if (fill) { g.fillStyle = fill; g.fill(); } if (stroke) { g.strokeStyle = stroke; g.lineWidth = w; g.stroke(); } };
const text = (s, x, y, colour = C.silk, align = "center", weight = 600, size = 1) => { g.font = `${weight} ${F * size}px "Libre Franklin",sans-serif`; g.fillStyle = colour; g.textAlign = align; g.textBaseline = "middle"; g.fillText(s, x, y); };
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
// upright bar with a name and value under it
const bar = (x, y, h, w, frac, colour, name, val) => { g.fillStyle = "#12604a"; g.fillRect(x - w / 2, y - h, w, h); g.fillStyle = colour; const f = clamp(frac, 0, 1) * h; g.fillRect(x - w / 2, y - f, w, f); text(name, x, y + 17, C.soft, "center", 500, .9); text(val, x, y + 37, C.silk, "center", 700); };

// ---------- experiments. run(v) returns what the page says, plots and draws.
const MODS = [
 { id: "rlc", name: "RLC circuit", q: "Will the voltage overshoot?",
   ctl: [["R", "R1 Resistance", 1, 500, 1, 40, "Ω"], ["L", "L1 Inductance", 1, 50, 1, 10, "mH"], ["C", "C1 Capacitance", .1, 10, .1, 1, "µF"], ["V", "V1 Step voltage", 1, 24, 1, 12, "V"]],
   goal: ["Stop the ringing using R1 alone. Aim for a damping ratio of 1.", (r, v) => Math.abs(r.s.zeta - 1) < .02 && v.L === 10 && v.C === 1],
   run(v) {
     const p = { R: v.R, L: v.L / 1e3, C: v.C / 1e6, V: v.V }, s = P.rlcSummary(p), w0 = TAU * s.f0;
     const tEnd = Math.min(8 * Math.max(1 / (s.zeta * w0), 2 * s.zeta / w0), .05);
     const at = (t) => P.rlcStep(p, t), pts = Array.from({ length: 500 }, (_, k) => [k / 499 * tEnd * 1e3, at(k / 499 * tEnd).vc]);
     const loop = [[90, 60], [550, 60], [550, 250], [90, 250], [90, 60]];
     return { s, dur: 8, pace: `slowed ${fmt(8 / tEnd, 0)} times`,
       answer: s.zeta < 1 ? `Yes. It shoots ${fmt(s.overshootPct, s.overshootPct < 1 ? 2 : 0)} % past ${v.V} V, then rings.` : `No. It climbs to ${v.V} V and stops there.`,
       figs: [["Damping ratio ζ", fmt(s.zeta, 3)], ["Natural frequency", fmt(s.f0, 0) + " Hz"], ["Peak voltage", fmt(v.V * (1 + s.overshootPct / 100), 1) + " V"]],
       why: "The inductor keeps current flowing after the capacitor is full, so the voltage sails past the supply. Resistance burns off that energy. More of it means less ringing.",
       plot: { series: [{ pts }], hlines: [{ y: v.V, label: "supply" }], xlabel: "Time (ms)", ylabel: "Capacitor voltage (V)", ymin: 0 },
       mark: (u) => [u * tEnd * 1e3, at(u * tEnd).vc],
       alt: "A voltage source, resistor, inductor and capacitor in one loop, with charge moving round it.",
       draw(u) {
         const { vc, i } = at(u * tEnd), vr = i * p.R;
         line(loop, C.dim, 4); charge(loop, vc / v.V * 170);  // series loop: charge moved is proportional to the capacitor voltage
         part.V(90, 155); part.R(215, 60, 0); part.L(420, 60, 0); part.C(550, 155, Math.PI / 2, vc / v.V);
         text(`V1  ${v.V} V`, 124, 155, C.silk, "left"); text(`R1  ${fmt(vr, 1)} V`, 215, 94); text(`L1  ${fmt(v.V - vr - vc, 1)} V`, 420, 94);
         text(`C1  ${fmt(vc, 1)} V`, 505, 155, C.gold, "right", 750, 1.15); const fwd = i >= 0; text(`${fwd ? "←" : "→"} ${fmt(Math.abs(i) * 1e3, 0)} mA`, 320, 226, C.soft);  // current in the return wire below
       } };
   } },
 { id: "converter", name: "DC-DC converter", q: "What voltage comes out?",
   sel: ["topo", "Circuit", [["buck", "Buck"], ["boost", "Boost"], ["buck-boost", "Buck-boost"]], "boost"],
   ctl: [["D", "Q1 Duty cycle", .05, .85, .01, .5, ""], ["vin", "V1 Input voltage", 5, 48, 1, 12, "V"], ["R", "R1 Load", 2, 400, 1, 10, "Ω"], ["L", "L1 Inductance", 10, 500, 5, 100, "µH"], ["fsw", "Q1 Switching frequency", 10, 200, 5, 50, "kHz"], ["C", "C1 Capacitance", 22, 1000, 2, 220, "µF"]],
   goal: ["Make 24 V from a 12 V input, with inductor ripple under 0.5 A.", (r, v) => v.vin === 12 && Math.abs(r.c.vout - 24) < .5 && r.c.dI < .5],
   run(v) {
     const c = P.converter({ topo: v.topo, vin: v.vin, D: v.D, R: v.R, L: v.L / 1e6, C: v.C / 1e6, fsw: v.fsw * 1e3 }), T = 1e3 / v.fsw, pts = [];
     for (let k = 0; k < 3; k++) for (const [f, i] of c.wave) pts.push([(k + f) * T, i]);
     const cur = (f) => { const w = c.wave; let k = 1; while (k < w.length - 1 && f > w[k][0]) k++; const [a, ia] = w[k - 1], [b, ib] = w[k]; return b === a ? ib : ia + (ib - ia) * (f - a) / (b - a); };
     const parts = { buck: "SDL", boost: "LSD", "buck-boost": "SLD" }[v.topo], inv = v.topo === "buck-boost";
     const X = [70, 290, 560], Y = [70, 245], left = [[X[0], Y[1]], [X[0], Y[0]], [X[1], Y[0]], [X[1], Y[1]], [X[0], Y[1]]], outer = [[X[0], Y[1]], [X[0], Y[0]], [X[2], Y[0]], [X[2], Y[1]], [X[0], Y[1]]], right = [[X[1], Y[1]], [X[1], Y[0]], [X[2], Y[0]], [X[2], Y[1]], [X[1], Y[1]]];
     return { c, dur: 9, pace: `slowed ${fmt(9 / (3 * T * 1e-6), 0)} times`,
       answer: `${inv ? "Minus " : ""}${fmt(c.vout, 1)} V. ` + (c.ccm ? "The inductor current never stops." : "The load is so light that the inductor current stops every cycle."),
       figs: [["Conduction", c.ccm ? "continuous" : "discontinuous"], ["Inductor ripple", fmt(c.dI, 2) + " A"], ["Output ripple", c.dV === null ? "–" : fmt(c.dV * 1e3, 0) + " mV"], ["Right-half-plane zero", v.topo === "buck" ? "none" : !c.ccm ? "–" : fmt(c.rhpZeroHz / 1e3, 1) + " kHz"]],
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
   ctl: [["H", "Inertia H", .5, 10, .5, 4, "s"], ["dP", "Generation lost", 1, 15, .5, 5, "%"], ["R", "Governor droop", 2, 10, .5, 5, "%"], ["Tg", "Governor time constant", 1, 15, .5, 6, "s"], ["D", "Load damping", 0, 3, .1, 1, ""]],
   goal: ["Lose 10 % of generation and keep the grid above 49.5 Hz.", (r, v) => v.dP === 10 && 50 + r.s.nadir >= 49.5],
   run(v) {
     const p = { H: v.H, dP: v.dP / 100, R: v.R / 100, Tg: v.Tg, D: v.D, f0: 50 }, s = P.frequencySummary(p), df = (t) => P.frequency(p, t);
     const pts = Array.from({ length: 401 }, (_, k) => [k * .075, 50 + df(k * .075)]), turn = [0];
     for (let k = 1; k <= 600; k++) turn.push(turn[k - 1] + .025 * (df((k - 1) * .05) + df(k * .05)));  // turns gained against 50 Hz
     return { s, dur: 12, pace: "30 seconds in 12",
       answer: `It falls to ${fmt(50 + s.nadir, 2)} Hz in ${fmt(s.tNadir, 1)} s, then settles at ${fmt(50 + s.settled, 2)} Hz.`,
       figs: [["First fall rate", fmt(s.rocof, 2) + " Hz/s"], ["Lowest point", fmt(50 + s.nadir, 2) + " Hz"], ["Settles at", fmt(50 + s.settled, 2) + " Hz"]],
       why: "Every turning generator slows down and gives up stored energy to fill the gap. More inertia buys time. The governors then open the valves, but droop means they stop short of 50 Hz.",
       plot: { series: [{ pts }], hlines: [{ y: 50, label: "50 Hz" }], xlabel: "Time after the trip (s)", ylabel: "Frequency (Hz)" },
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
         let lx = x0; [[C.gold, "governors"], [C.blue, "load sheds"], [C.red, "missing"]].forEach(([c, s]) => { disc(lx + 5, y + 58, 5, c); text(s, lx + 15, y + 58, C.soft, "left", 500, .95); lx += g.measureText(s).width + 28; });
       } };
   } },
 { id: "swing", name: "Generator stability", q: "Will it stay in step after the fault?",
   ctl: [["tc", "Fault cleared after", 20, 600, 5, 200, "ms"], ["H", "Inertia H", 1, 10, .5, 5, "s"], ["Pm", "Mechanical power", .3, 1, .05, .8, "pu"], ["Xf", "Reactance during fault", .5, 5, .1, 2, "pu"]],
   chk: ["bolted", "Dead short at the generator", true], off: (v) => v.bolted ? ["Xf"] : [],
   goal: ["Clear the fault as late as you dare: stay in step with under 10 ms to spare.", (r) => r.ok && r.spare < 10],
   run(v) {
     const p = { H: v.H, f: 50, Pm: v.Pm, E: 1.17, V: 1, Xpre: .65, Xpost: .85, Xfault: v.bolted ? Infinity : v.Xf }, tc = v.tc / 1e3;
     const r = P.swing(p, tc, 2), cct = P.criticalClearingTime(p), never = cct >= 1.5, ok = never || tc < cct, spare = never ? Infinity : Math.abs(cct - tc) * 1e3;
     const pts = r.trace.map(([t, d]) => [t, d * 180 / Math.PI]), last = r.trace[r.trace.length - 1];
     const at = (t) => { const tr = r.trace; let a = 0, b = tr.length - 1; if (t >= last[0]) return last[1]; while (b - a > 1) { const m = (a + b) >> 1; tr[m][0] <= t ? a = m : b = m; } const k = (t - tr[a][0]) / (tr[b][0] - tr[a][0]); return tr[a][1] + k * (tr[b][1] - tr[a][1]); };
     return { ok, spare, bad: !ok, dur: 9, pace: "slowed 4.5 times",
       answer: never ? "Yes. This fault is too weak to throw it out of step." : ok ? `Yes, with ${fmt(spare, 0)} ms to spare.` : `No. It slips. Clear the fault ${fmt(spare, 0)} ms sooner.`,
       figs: [["Time limit to clear", never ? "none" : fmt(cct * 1e3, 0) + " ms"], ["Starting angle", fmt(r.delta0 * 180 / Math.PI, 0) + "°"], ["Point of no return", fmt(r.deltaMaxAllowed * 180 / Math.PI, 0) + "°"]],
       why: "The fault blocks power from leaving, but the turbine keeps pushing, so the rotor runs ahead. When the fault clears, the grid pulls it back like a spring. Past the point of no return, the spring lets go.",
       plot: { series: [{ pts }], bad: !ok, hlines: [{ y: r.deltaMaxAllowed * 180 / Math.PI, label: "point of no return" }], band: [0, tc, "fault"], xlabel: "Time (s)", ylabel: "Rotor angle (degrees)", ymin: Math.min(0, ...pts.map((p) => p[1])) * 1.1, ymax: 200, xmin: 0, xmax: 2 },
       mark: (u) => [u * 2, at(u * 2) * 180 / Math.PI],
       alt: "A generator rotor held to the grid by a spring. It swings ahead during the fault.",
       draw(u) {
         const t = u * 2, d = at(t), fault = t < tc, lost = d > r.deltaMaxAllowed, Pe = fault ? (v.bolted ? 0 : p.E / p.Xfault * Math.sin(d)) : p.E / p.Xpost * Math.sin(d), cx = 185, cy = 150;
         disc(cx, cy, 118, null, fault ? C.red : C.dim, 10);
         g.beginPath(); g.moveTo(cx, cy); g.arc(cx, cy, 104, -Math.PI / 2, -Math.PI / 2 + Math.min(d, TAU)); g.closePath(); g.fillStyle = lost ? "#7a3a30" : "#12604a"; g.fill();
         line([[cx, cy], [cx, cy - 106]], C.blue, 6); text("grid", cx - 12, cy - 88, C.blue, "right", 700);
         if (!lost) { const r0 = 74, pts = []; for (let k = 0; k <= 40; k++) { const a = -Math.PI / 2 + d * k / 40, rr = r0 + (k > 2 && k < 38 ? (k % 2 ? 8 : -8) : 0); pts.push([cx + rr * Math.cos(a), cy + rr * Math.sin(a)]); } line(pts, C.soft, 2.5); }
         rot(cx, cy, d, () => { g.fillStyle = lost ? C.red : C.gold; g.fillRect(-9, -104, 18, 122); }); disc(cx, cy, 17, C.deep, C.silk);
         text(fault ? "FAULT" : lost ? "Out of step" : "Fault cleared", 360, 52, fault || lost ? C.red : C.gold, "left", 800, 1.7);
         text(`Rotor ${fmt(d * 180 / Math.PI, 0)}° ahead`, 360, 86, C.silk, "left");
         bar(410, 240, 118, 46, v.Pm / 1.4, C.gold, "turbine in", fmt(v.Pm, 2) + " pu"); bar(530, 240, 118, 46, Math.max(Pe, 0) / 1.4, C.blue, "power out", fmt(Pe, 2) + " pu");
       } };
   } },
 { id: "motor", name: "Motor starting", q: "Will the motor start its load?",
   ctl: [["vpct", "Supply voltage", 40, 110, 1, 100, "% of 400 V"], ["load", "Load torque", 0, 450, 5, 160, "N·m"], ["deep", "Deep-bar effect", 0, 4, .1, 2, ""]],
   goal: ["Start a 160 N·m load on the lowest voltage that still works.", (r, v) => v.load === 160 && r.ok && !r.runs(v.vpct - 1)],
   run(v) {
     const sweep = (vpct, N = 300) => { const m = { Vline: 4 * vpct, f: 50, poles: 4, R1: .3, X1: 1.1, R2: .28, X2: 1.4, Xm: 32, Rc: 600, deepBar: v.deep }; return Array.from({ length: N + 1 }, (_, k) => P.motorPoint(m, Math.max(1 - k / N, .0005))); };
     // speed climbs while torque beats the load; it stops where the curves cross
     const stop = (T) => { const k = T.findIndex((o) => o.torque <= v.load); if (k === 0) return 0; if (k < 0) return T[T.length - 1].speedRpm; const a = T[k - 1], b = T[k]; return a.speedRpm + (a.torque - v.load) / (a.torque - b.torque) * (b.speedRpm - a.speedRpm); };
     const runsAt = (T, n) => { let best = 0; T.forEach((o, k) => { if (o.torque > T[best].torque) best = k; }); return n >= T[best].speedRpm; };
     const T = sweep(v.vpct), n = stop(T), ok = runsAt(T, n), at = (rpm) => { const x = rpm / 1500 * 300, k = Math.min(Math.floor(x), 299), q = x - k; return { torque: T[k].torque + q * (T[k + 1].torque - T[k].torque), I: T[k].Iline + q * (T[k + 1].Iline - T[k].Iline) }; };
     const pts = T.map((o) => [o.speedRpm, o.torque]), rise = .78, speed = (u) => n * Math.min(u / rise, 1);
     return { ok, bad: !ok, runs: (pct) => { const t = sweep(pct); return runsAt(t, stop(t)); }, dur: 10, pace: "speed sweep",
       answer: ok ? `Yes. It runs at ${fmt(n, 0)} rpm.` : n < 1 ? "No. It cannot move the load at all." : `No. It sticks at ${fmt(n, 0)} rpm and overheats.`,
       figs: [["Starting torque", fmt(T[0].torque, 0) + " N·m"], ["Starting current", fmt(T[0].Iline, 0) + " A"], ["Highest torque", fmt(Math.max(...pts.map((p) => p[1])), 0) + " N·m"]],
       why: "Torque falls with the square of the voltage. At 58 % voltage, which is what star-delta starting gives, the motor makes about a third of its torque. Starting current stays far above running current until it speeds up.",
       plot: { series: [{ pts, label: "motor", at: .3 }, { pts: [[0, v.load], [1500, v.load]], colour: C.blue, w: 2.5, label: "load", at: .02 }], bad: !ok, xlabel: "Speed (rpm)", ylabel: "Torque (N·m)", ymin: 0, xmin: 0, xmax: 1500 },
       mark: (u) => [speed(u), at(speed(u)).torque],
       alt: "A motor seen end-on. The three stator phases light in turn and the rotor chases the field.",
       draw(u) {
         const cx = 170, cy = 150, now = speed(u), field = u * 10 * .45 * TAU, done = Math.min(u, rise), turned = 10 * .45 * TAU * (n / 1500) * (done * done / (2 * rise) + Math.max(u - rise, 0)), { torque, I } = at(now);
         disc(cx, cy, 122, "#12604a", C.silk);
         ["#ff7a66", "#ffd86b", "#7cc4ff"].forEach((colour, k) => { const a = k * TAU / 3, i = Math.cos(field - a); [0, Math.PI].forEach((o) => { g.globalAlpha = .18 + .82 * Math.abs(i); disc(cx + 101 * Math.sin(a + o), cy - 101 * Math.cos(a + o), 15, colour); g.globalAlpha = 1; }); });
         disc(cx, cy, 80, C.deep, C.dim, 4);
         rot(cx, cy, field, () => { line([[0, 0], [0, -78]], C.soft, 3); line([[-8, -66], [0, -78], [8, -66]], C.soft, 3); });
         rot(cx, cy, turned, () => { disc(0, 0, 60, "#1a745a", C.silk); for (let k = 0; k < 12; k++) rot(0, 0, k * TAU / 12, () => disc(0, -48, 6, k ? C.silk : C.gold)); }); disc(cx, cy, 12, C.deep, C.silk);
         text(`${fmt(now, 0)} rpm`, 345, 46, C.gold, "left", 800, 2); text(`field ${fmt(1500, 0)} rpm, drawing ${fmt(I, 0)} A`, 345, 80, C.soft, "left", 500);
         const top = Math.max(v.load, ...pts.map((p) => p[1])); bar(395, 240, 118, 46, torque / top, ok ? C.gold : C.red, "motor", fmt(torque, 0) + " N·m"); bar(520, 240, 118, 46, v.load / top, C.blue, "load", v.load + " N·m");
       } };
   } }
];

// ---------- plot
let scale = null;
function plot(o, pinned) {
  const svg = $("plot"), W = svg.clientWidth || 600, H = svg.clientHeight || 270, m = { l: 60, r: 18, t: 22, b: 44 };
  const all = pinned ? [{ ...pinned, pinned: true }, ...o.series] : o.series, xs = all.flatMap((s) => s.pts.map((p) => p[0])), ys = all.flatMap((s) => s.pts.map((p) => p[1])).concat((o.hlines || []).map((h) => h.y));
  let x0 = o.xmin ?? Math.min(...xs), x1 = o.xmax ?? Math.max(...xs), y0 = o.ymin ?? Math.min(...ys), y1 = o.ymax ?? Math.max(...ys);
  if (y1 - y0 < 1e-12) { y0 -= 1; y1 += 1; }
  const pad = (y1 - y0) * .08; if (o.ymin === undefined) y0 -= pad; if (o.ymax === undefined) y1 += pad;
  const X = (x) => m.l + (x - x0) / (x1 - x0) * (W - m.l - m.r), Y = (y) => H - m.b - (clamp(y, y0, y1) - y0) / (y1 - y0) * (H - m.t - m.b);
  const ticks = (a, b, n) => { const s = 10 ** Math.floor(Math.log10((b - a) / n)), st = [1, 2, 5, 10].map((k) => k * s).find((k) => (b - a) / k <= n) || s * 10, out = []; for (let v = Math.ceil(a / st) * st; v <= b + 1e-9; v += st) out.push(+v.toPrecision(10)); return out; };
  let h = "";
  if (o.band) h += `<rect x="${X(o.band[0])}" y="${m.t}" width="${X(o.band[1]) - X(o.band[0])}" height="${H - m.t - m.b}" fill="${C.red}" opacity=".22"/><text x="${X(o.band[0]) + 8}" y="${m.t + 18}" style="fill:${C.red};font-weight:650">${o.band[2]}</text>`;
  for (const t of ticks(y0, y1, Math.max(3, Math.floor(H / 55)))) h += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(t)}" y2="${Y(t)}" stroke="#145a47"/><text x="${m.l - 9}" y="${Y(t) + 4}" text-anchor="end">${t.toLocaleString("en-GB")}</text>`;
  for (const t of ticks(x0, x1, Math.max(3, Math.floor(W / 90)))) h += `<text x="${X(t)}" y="${H - m.b + 18}" text-anchor="middle">${t.toLocaleString("en-GB")}</text>`;
  for (const l of o.hlines || []) h += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(l.y)}" y2="${Y(l.y)}" stroke="${C.soft}" stroke-dasharray="3 6"/><text x="${W - m.r}" y="${Y(l.y) - 7}" text-anchor="end">${l.label}</text>`;
  for (const s of all) {
    const colour = s.pinned ? C.soft : s.colour || (o.bad ? C.red : C.gold);
    h += `<path d="${s.pts.map((p, i) => `${i ? "L" : "M"}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join("")}" fill="none" stroke="${colour}" stroke-width="${s.pinned ? 2 : s.w || 3.5}" ${s.pinned ? 'stroke-dasharray="7 6"' : ""} stroke-linejoin="round"/>`;
    if (s.label) { const p = s.pts[Math.floor((s.pts.length - 1) * s.at)]; h += `<text x="${X(p[0]) + 6}" y="${Y(p[1]) - 10}" style="fill:${colour};font-weight:700">${s.label}</text>`; }
  }
  h += `<text x="${(m.l + W - m.r) / 2}" y="${H - 8}" text-anchor="middle">${o.xlabel}</text><text transform="translate(15 ${(m.t + H - m.b) / 2}) rotate(-90)" text-anchor="middle">${o.ylabel}</text>`;
  h += `<line id="ph" y1="${m.t}" y2="${H - m.b}" stroke="#fff" stroke-width="1.5" opacity=".55"/><circle id="pd" r="7.5" fill="#fff" stroke="${C.deep}" stroke-width="3"/>`;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.innerHTML = h; svg.setAttribute("aria-label", `${o.ylabel} against ${o.xlabel}`);
  scale = { X, Y, frac: (px) => clamp((px - m.l) / (W - m.l - m.r), 0, 1), head: $("ph"), dot: $("pd") };
}

// ---------- page state
let mod, res, u = 0, playing = !matchMedia("(prefers-reduced-motion: reduce)").matches, pins = {}, lastT = 0, queued = 0;
const vals = Object.fromEntries(MODS.map((m) => [m.id, defaults(m)]));
function defaults(m) { const v = Object.fromEntries(m.ctl.map((c) => [c[0], c[5]])); if (m.sel) v[m.sel[0]] = m.sel[3]; if (m.chk) v[m.chk[0]] = m.chk[2]; return v; }

function frame() {  // draw the device and the playhead at moment u
  const moment = Math.round(1000 * u), percent = Math.round(moment / 10) + "%";
  $("moment").value = moment;
  if ($("percent").textContent !== percent) {
    $("percent").textContent = percent;
    $("moment").setAttribute("aria-valuetext", percent);
  }
  $("moment").style.setProperty("--p", percent);
  const cv = $("stage"), W = cv.clientWidth, H = cv.clientHeight, dpr = Math.min(devicePixelRatio || 1, 2);
  if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
  const k = Math.min(W / 640, H / 300); F = clamp(12.5 / k, 15, 19);
  g = cv.getContext("2d"); g.setTransform(1, 0, 0, 1, 0, 0); g.clearRect(0, 0, cv.width, cv.height);
  g.setTransform(dpr * k, 0, 0, dpr * k, dpr * (W - 640 * k) / 2, dpr * (H - 300 * k) / 2);
  res.draw(u);
  const [x, y] = res.mark(u); scale.head.setAttribute("x1", scale.X(x)); scale.head.setAttribute("x2", scale.X(x)); scale.dot.setAttribute("cx", scale.X(x)); scale.dot.setAttribute("cy", scale.Y(y));
}
function update() {  // a control moved
  const v = vals[mod.id]; res = mod.run(v);
  for (const c of mod.ctl) { const e = $("c-" + c[0]); e.style.setProperty("--p", `${(v[c[0]] - c[2]) / (c[3] - c[2]) * 100}%`); $("o-" + c[0]).textContent = `${v[c[0]].toLocaleString("en-GB")} ${c[6]}`.trim(); e.closest(".row").hidden = !!mod.off && mod.off(v).includes(c[0]); }
  $("answer").textContent = res.answer; $("answer").classList.toggle("bad", !!res.bad); $("why").textContent = res.why; $("pace").textContent = res.pace; $("stage").setAttribute("aria-label", res.alt);
  $("figs").innerHTML = res.figs.map(([a, b]) => `<div><dt>${a}</dt><dd>${b}</dd></div>`).join("");
  const done = mod.goal[1](res, v); $("try").classList.toggle("done", done); $("try").firstChild.textContent = done ? "Done. " : "Try this";
  plot(res.plot, pins[mod.id]); frame();
}
const later = () => { queued ||= requestAnimationFrame(() => { queued = 0; update(); }); };
let animation = 0, hold = 0;
function setPlay(on) {
  playing = on;
  hold = 0;
  $("play").textContent = on ? "Pause" : "Play";
  if (!on) { if (animation) cancelAnimationFrame(animation); animation = 0; }
  else if (!animation) { lastT = performance.now(); animation = requestAnimationFrame(tick); }
}
$("moment").oninput = e => { setPlay(false); u = +e.target.value / 1000; frame(); };

function show() {
  hold = 0;
  mod = MODS.find((m) => "#" + m.id === location.hash) || MODS[0]; u = playing ? 0 : 1;
  const v = vals[mod.id];
  $("tabs").innerHTML = MODS.map((m) => `<a href="#${m.id}" ${m === mod ? 'aria-current="page"' : ""}>${m.name}</a>`).join("");
  $("question").textContent = mod.q; document.title = `${mod.name} | EE Sim Lab`;
  $("ctl").innerHTML = (mod.sel ? `<fieldset class="pick"><legend>${mod.sel[1]}</legend>${mod.sel[2].map(([k, t]) => `<label><input type="radio" name="${mod.sel[0]}" value="${k}" ${k === v[mod.sel[0]] ? "checked" : ""}><span>${t}</span></label>`).join("")}</fieldset>` : "")
    + (mod.chk ? `<label class="chk"><input type="checkbox" name="${mod.chk[0]}" ${v[mod.chk[0]] ? "checked" : ""}>${mod.chk[1]}</label>` : "")
    + mod.ctl.map(([k, t, a, b, s]) => `<div class="row"><label for="c-${k}">${t}</label><output id="o-${k}" for="c-${k}"></output><input type="range" id="c-${k}" name="${k}" min="${a}" max="${b}" step="${s}" value="${v[k]}"></div>`).join("")
    + `<p class="try" id="try"><b>Try this</b>${mod.goal[0]}</p><button type="button" id="reset">Reset</button>`;
  $("reset").onclick = () => { vals[mod.id] = defaults(mod); show(); };
  $("pin").setAttribute("aria-pressed", !!pins[mod.id]); $("pin").textContent = pins[mod.id] ? "Unpin curve" : "Pin curve";
  const cur = $("tabs").querySelector("[aria-current]"); $("tabs").scrollLeft = cur.offsetLeft - $("tabs").offsetLeft - 60;
  update();
}
$("ctl").addEventListener("input", (e) => { const t = e.target; vals[mod.id][t.name] = t.type === "range" ? +t.value : t.type === "checkbox" ? t.checked : t.value; later(); });
$("play").onclick = () => { if (!playing && u >= 1) u = 0; setPlay(!playing); };
$("pin").onclick = () => { pins[mod.id] = pins[mod.id] ? null : { pts: res.plot.series[0].pts }; $("pin").setAttribute("aria-pressed", !!pins[mod.id]); $("pin").textContent = pins[mod.id] ? "Unpin curve" : "Pin curve"; update(); };
// drag along the plot to move through time
const scrub = (e) => { if (e.type === "pointerdown") { $("plot").setPointerCapture(e.pointerId); setPlay(false); } else if (!e.buttons) return; const want = scale.frac(e.clientX - $("plot").getBoundingClientRect().left); if (mod.id === "motor") { const end = res.mark(1)[0] / 1500; u = end ? clamp(want / end, 0, 1) * .78 : 0; } else u = want; frame(); };
$("plot").addEventListener("pointerdown", scrub); $("plot").addEventListener("pointermove", scrub);
addEventListener("hashchange", show);
new ResizeObserver(() => { if (res) later(); }).observe($("plot"));
document.fonts?.ready.then(() => res && frame());

function tick(now) {
  const dt = Math.min((now - lastT) / 1000, .05); lastT = now;
  if (u >= 1) { hold += dt; if (hold > 1.2) { hold = 0; u = 0; frame(); } }
  else { u = Math.min(1, u + dt / res.dur); frame(); }
  animation = requestAnimationFrame(tick);
}
setPlay(playing); show();
window.Lab = { MODS, defaults };
})();
