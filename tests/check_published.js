// node tests/check_published.js : every model against a published number or a separate way of getting the answer.
// "source opened" = read on 23 December 2026. "textbook, not opened" = the well-known figure, not re-read in the book.
const P = require("../lab-physics.js"), rows = [];
let bad = 0;
const is = (what, got, want, tol, src) => { const ok = Math.abs(got - want) <= tol; if (!ok) bad++; rows.push([ok ? "ok  " : "FAIL", what.padEnd(58), String(+got.toPrecision(6)).padStart(9), String(want).padStart(9), src]); };
const deg = 180 / Math.PI, near = (z) => P.rlcSummary({ R: 2 * z, L: 1, C: 1, V: 1 }).overshootPct;

// 1 RLC: second-order overshoot tables
is("RLC overshoot at damping 0.5, %", near(.5), 16.3, .05, "textbook, not opened"); is("RLC overshoot at damping 0.2, %", near(.2), 52.7, .05, "textbook, not opened");
{ const p = { R: 40, L: .01, C: 1e-6, V: 12 }; let v = 0, i = 0, h = 1e-8; for (let k = 0; k < 1e5; k++) { const vm = v + h / 2 * i / p.C, im = i + h / 2 * (p.V - i * p.R - v) / p.L; v += h * im / p.C; i += h * (p.V - im * p.R - vm) / p.L; } is("RLC voltage at 1 ms, V", P.rlcStep(p, 1e-3).vc, +v.toFixed(5), 1e-4, "separate step-by-step solution"); }

// 2 converters: Hart, Power Electronics, chapter 6 examples
const H = "Hart ch. 6, not opened";
{ const c = P.converter({ topo: "buck", vin: 50, D: .4, L: 400e-6, C: 100e-6, R: 20, fsw: 20e3 }); is("Buck output, V", c.vout, 20, 1e-9, H); is("Buck highest inductor current, A", c.imax, 1.75, 1e-9, H); is("Buck lowest inductor current, A", c.imin, .25, 1e-9, H); is("Buck output ripple, %", c.dV / c.vout * 100, .469, .001, H); }
{ const c = P.converter({ topo: "boost", vin: 12, D: .6, L: 120e-6, C: 48e-6, R: 50, fsw: 25e3 }); is("Boost output, V", c.vout, 30, 1e-9, H); is("Boost highest inductor current, A", c.imax, 2.7, 1e-9, H); is("Boost output ripple, %", c.dV / c.vout * 100, 1, 1e-9, H); }
is("Boost at light load, V", P.converter({ topo: "boost", vin: 20, D: .6, L: 100e-6, C: 1e-3, R: 50, fsw: 15e3 }).vout, 60, 1e-9, H);
is("Buck at light load, V", P.converter({ topo: "buck", vin: 24, D: .4, L: 200e-6, C: 1e-3, R: 20, fsw: 10e3 }).vout, 13.9, .05, H);
{ const c = P.converter({ topo: "buck-boost", vin: 24, D: .4, L: 20e-6, C: 80e-6, R: 5, fsw: 100e3 }); is("Buck-boost output, V", c.vout, 16, 1e-9, H); is("Buck-boost highest inductor current, A", c.imax, 7.73, .005, H); }

// the switched circuit itself, 20 ns at a time, until it settles
for (const [name, topo, R] of [["Boost", "boost", 10], ["Boost at light load", "boost", 200], ["Buck", "buck", 10], ["Buck at light load", "buck", 200], ["Buck-boost", "buck-boost", 10]]) {
  const p = { topo, vin: 12, D: .5, L: 100e-6, C: 100e-6, R, fsw: 50e3 }, h = 2e-8, n = Math.round(1 / p.fsw / h); let i = 0, v = P.converter(p).vout * .97, sum = 0; const cycles = Math.round(12 * R * p.C * p.fsw);
  for (let c = 0; c < cycles; c++) for (let k = 0; k < n; k++) { const on = k < p.D * n, conduct = on || i > 0, vl = on ? (topo === "buck" ? p.vin - v : p.vin) : !conduct ? 0 : topo === "boost" ? p.vin - v : -v; const io = topo === "buck" ? i : on ? 0 : i; i = Math.max(0, i + h * vl / p.L); v += h * (io - v / R) / p.C; if (c >= cycles - 5) sum += v / (5 * n); }
  is(name + ", output, V", P.converter(p).vout, +sum.toFixed(3), P.converter(p).vout * .005, "separate switched simulation");
}

// 3 grid frequency
{ const p = { H: 4, D: 1, R: .05, F: .3, Tg: 8, dP: .1, f0: 50 }; is("Settled frequency change, Hz", P.frequencySummary(p).settled, -.1 / 21 * 50, 1e-9, "closed form");
  let w = 0, x = 0, h = 1e-4, low = 0; for (let k = 0; k < 3e5; k++) { const pm = (w, x) => -p.F * w / p.R + x, dw = (w, x) => (pm(w, x) - p.dP - p.D * w) / (2 * p.H), dx = (w, x) => (-(1 - p.F) * w / p.R - x) / p.Tg; const wm = w + h / 2 * dw(w, x), xm = x + h / 2 * dx(w, x); w += h * dw(wm, xm); x += h * dx(wm, xm); low = Math.min(low, w); }
  is("Lowest frequency, reheat turbine, Hz below 50", P.frequencySummary(p).nadir, +(low * 50).toFixed(6), 1e-5, "separate step-by-step solution"); }

// 4 stability: NPTEL IIT Kanpur, chapter 9, examples 9.3 and 9.4 (50 Hz)
{ const X = Math.sin(.4182) / .9, g = { H: 4, f: 50, Pm: .9, E: 1, V: 1, Xpre: X, Xpost: X, Xfault: Infinity }, s = "NPTEL ch. 9, source opened"; is("Critical clearing angle, rad", P.criticalAngle(g), 1.5486, 2e-4, s); is("Critical clearing time, s", P.criticalClearingTime(g), .253, 5e-4, s); }
{ const g = { H: 5, f: 60, Pm: .8, E: 1.17, V: 1, Xpre: .65, Xpost: .8, Xfault: 1.8 }; is("Critical angle, fault in the middle of one line, deg", P.criticalAngle(g) * deg, 98.83, .02, "Saadat ex. 11.5, not opened"); }

// 5 motor: A. Stolp, University of Utah, ECE 3600, examples 1 and 2
{ const m = { Vline: 480, f: 60, poles: 6, R1: .48, X1: .5, R2: .6, X2: .6, Xm: 30, Rc: Infinity, deepBar: 0 }, s = "Utah ECE 3600, source opened", o = P.motorPoint(m, .04); is("Motor line current at 4 % slip, A", o.Iline, 59.91, .005, s); is("Motor torque at 4 % slip, N.m", o.torque, 332, .5, s); is("Motor speed at 4 % slip, rpm", o.speedRpm, 1152, 1e-6, s);
  let best = { torque: 0 }, at = 0; for (let k = 1; k <= 1e4; k++) { const q = P.motorPoint(m, k / 1e4); if (q.torque > best.torque) { best = q; at = k / 100; } } is("Motor highest torque, N.m", best.torque, 1605, .5, s); is("Slip at the highest torque, %", at, 50.287, .02, s); }

// 6 power line
if (P.line) { const q = { E: 132, len: 100, r: 0, x: .4, b: 0, Qc: 0, pf: 1 }, s = P.lineSummary({ ...q, P: 50 }); is("Lossless line, most power, MW (half the short-circuit power)", s.Pmax, 132 ** 2 / 40 / 2, 1e-9, "NPTEL module 6, search extract"); is("Voltage at that point / E", P.line({ ...q, P: s.Pmax * (1 - 1e-12) }).V / 132, Math.SQRT1_2, 1e-5, "closed form");
  is("Same line at 0.9 lagging, MW", P.lineSummary({ ...q, pf: .9, P: 50 }).Pmax, 132 ** 2 * .9 / (80 * (1 + Math.sqrt(.19))), 1e-9, "closed form");
  const f = { E: 132, len: 180, r: .1, x: .4, b: 2.8e-6, Qc: 20, pf: .95, P: 60 }, o = P.line(f); let vr = 132, vi = 0; const R = 18, X = 72, B = f.b * f.len / 2 + f.Qc / 132 ** 2, t = Math.tan(Math.acos(.95)); for (let k = 0; k < 400; k++) { const w = vr * vr + vi * vi, Pn = 60, Qn = 60 * t - B * w, ir = (Pn * vr + Qn * vi) / w, ii = (Pn * vi - Qn * vr) / w; vr = 132 - (R * ir - X * ii); vi = -(R * ii + X * ir); } is("Real line with capacitors, kV", o.V, +Math.hypot(vr, vi).toFixed(6), 1e-5, "separate load-flow iteration"); is("Power sent = power used + loss, MW", o.sent, 60 + o.loss, 1e-9, "energy balance"); }

// 7 harmonics
if (P.harmonics) for (const [k, want, n] of [[4, 48.34, "square wave"], [6, 31.08, "six-pulse"], [12, 15.22, "twelve-pulse"]]) { const q = P.harmonics({ pulses: k, f5: 0, f7: 0 }); is(`Distortion, ${n}, %`, q.thd * 100, want, .01, k === 4 ? "Wikipedia THD article, source opened" : "textbook, not opened"); let sum = 0; for (let h = 3; h < 2e5; h += 2) sum += P.harmonicAmp(k, h) ** 2; is(`  same from 100,000 harmonics, %`, Math.sqrt(sum) / P.harmonicAmp(k, 1) * 100, +(q.thd * 100).toFixed(4), .01, "separate sum"); }

// 8 solar and battery
if (P.solarDay) { const flat = Array(24).fill(1), day = P.solarDay({ kwp: 0, kwh: 5, use: 24, start: 18, len: 8, keep: true, shape: flat }); is("5 kWh battery feeding 1 kW: lasts, minutes", 480 - day.darkMin, 5 * .9 * .95 * 60, 1, "by hand");
  for (const kwp of [2, 5]) { const d = P.solarDay({ kwp, kwh: 8, use: 15, start: 18, len: 3, keep: false }); is(`${kwp} kWp solar energy, kWh`, d.solar, kwp * 12 * 2 / Math.PI * .65, .01, "by hand"); is("  all energy accounted for, kWh", d.solar + d.grid - d.spill - d.served - d.loss - d.stored, 0, 1e-6, "energy balance"); } 
  is("A year of clear days per kWp, kWh (published 1437 to 1821)", P.solarDay({ kwp: 1, kwh: 0, use: 15, start: 18, len: 0, keep: false }).solar * 365, 1821, 15, "nine-province study, search extract"); }

for (const r of rows) console.log(r[0], r[1], r[2], r[3], " ", r[4]);
console.log(bad ? `${bad} of ${rows.length} disagree` : `ok: all ${rows.length} agree`); process.exitCode = bad ? 1 : 0;
