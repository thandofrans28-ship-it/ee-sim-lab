/* EE Sim Lab, web edition: the physics behind each module.
   Plain functions, no DOM. Runs in the browser (window.LabPhysics) and in
   Node (module.exports), so tests/web/check_physics.js can compare every
   function with the Python package's results. Simulation only. */
(function (root) {
  "use strict";

  // ---------- complex numbers (just what the motor model needs)
  const C = (re, im = 0) => ({ re, im });
  const add = (a, b) => C(a.re + b.re, a.im + b.im);
  const sub = (a, b) => C(a.re - b.re, a.im - b.im);
  const mul = (a, b) => C(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
  const div = (a, b) => { const d = b.re * b.re + b.im * b.im; return C((a.re * b.re + a.im * b.im) / d, (a.im * b.re - a.re * b.im) / d); };
  const abs = (a) => Math.hypot(a.re, a.im);

  // ---------- 1. series RLC driven by a voltage step: capacitor voltage and current
  function rlcStep(p, t) {
    const { R, L, C: Cap, V } = p;
    const a = R / (2 * L), w0 = 1 / Math.sqrt(L * Cap), zeta = a / w0;
    let vc, i;
    if (zeta < 1 - 1e-9) {
      const wd = w0 * Math.sqrt(1 - zeta * zeta);
      vc = V * (1 - Math.exp(-a * t) * (Math.cos(wd * t) + (a / wd) * Math.sin(wd * t)));
      i = (V / (L * wd)) * Math.exp(-a * t) * Math.sin(wd * t);
    } else if (zeta > 1 + 1e-9) {
      const s1 = -a + Math.sqrt(a * a - w0 * w0), s2 = -a - Math.sqrt(a * a - w0 * w0);
      vc = V * (1 - (s2 * Math.exp(s1 * t) - s1 * Math.exp(s2 * t)) / (s2 - s1));
      i = (V / (L * (s1 - s2))) * (Math.exp(s1 * t) - Math.exp(s2 * t));
    } else {
      vc = V * (1 - Math.exp(-a * t) * (1 + a * t));
      i = (V / L) * t * Math.exp(-a * t);
    }
    return { vc, i };
  }
  function rlcSummary(p) {
    const a = p.R / (2 * p.L), w0 = 1 / Math.sqrt(p.L * p.C), zeta = a / w0;
    const overshoot = zeta < 1 ? 100 * Math.exp(-Math.PI * zeta / Math.sqrt(1 - zeta * zeta)) : 0;
    return { zeta, f0: w0 / (2 * Math.PI), overshootPct: overshoot, tau: 1 / a };
  }

  // ---------- 2. DC-DC converters (ideal switch, steady state)
  function converter(p) {
    const { topo, vin, D, L, C: Cap, R, fsw } = p, T = 1 / fsw;
    const K = 2 * L / (R * T);
    const kcrit = topo === "buck" ? 1 - D : topo === "boost" ? D * (1 - D) ** 2 : (1 - D) ** 2;
    const ccm = K > kcrit;
    let M;
    if (ccm) M = topo === "buck" ? D : topo === "boost" ? 1 / (1 - D) : D / (1 - D);
    else if (topo === "buck") M = 2 / (1 + Math.sqrt(1 + 4 * K / (D * D)));
    else if (topo === "boost") M = (1 + Math.sqrt(1 + 4 * D * D / K)) / 2;
    else M = D / Math.sqrt(K);
    const vout = vin * M;
    const vL_on = topo === "buck" ? vin - vout : vin;            // inductor voltage, switch on
    const dI = vL_on * D * T / L;                                // ripple (peak to peak)
    const iout = vout / R;
    let iavg, d2;                                                // d2: fraction of T the diode conducts
    if (ccm) { iavg = topo === "buck" ? iout : iout / (1 - D); d2 = 1 - D; }
    else {
      const vL_off = topo === "buck" ? vout : topo === "boost" ? vout - vin : vout;
      d2 = dI * L / (vL_off * T);
      iavg = dI * (D + d2) / 2;
    }
    let dV;
    // textbook ripple formulas hold in continuous conduction only
    if (!ccm) dV = null;
    else if (topo === "buck") dV = dI * T / (8 * Cap);
    else dV = vout * D * T / (R * Cap);
    // one period of inductor current, piecewise linear
    const imin = ccm ? iavg - dI / 2 : 0, imax = imin + dI;
    const wave = ccm ? [[0, imin], [D, imax], [1, imin]] : [[0, 0], [D, imax], [D + d2, 0], [1, 0]];
    return { ccm, K, kcrit, M, vout, dI, dV, iavg, imin, imax, wave, d2,
             rhpZeroHz: topo === "buck" || !ccm ? null : (topo === "boost" ? R * (1 - D) ** 2 / (2 * Math.PI * L) : R * (1 - D) ** 2 / (2 * Math.PI * D * L)) };
  }

  // ---------- 3. one-area frequency response (exact second-order solution)
  function frequency(p, t) {
    const { H, D, R, Tg, dP, f0 } = p;
    const a2 = 2 * H * Tg, a1 = 2 * H + D * Tg, a0 = D + 1 / R;
    const dss = -dP / a0, x0 = -dss, v0 = -dP / (2 * H);   // y = df - dss: y(0) = -dss, y'(0) = -dP/2H
    const disc = a1 * a1 - 4 * a2 * a0;
    let y;
    if (disc < 0) {
      const s = -a1 / (2 * a2), wd = Math.sqrt(-disc) / (2 * a2);
      y = Math.exp(s * t) * (x0 * Math.cos(wd * t) + ((v0 - s * x0) / wd) * Math.sin(wd * t));
    } else {
      const r1 = (-a1 + Math.sqrt(disc)) / (2 * a2), r2 = (-a1 - Math.sqrt(disc)) / (2 * a2);
      const c2 = (v0 - r1 * x0) / (r2 - r1), c1 = x0 - c2;
      y = c1 * Math.exp(r1 * t) + c2 * Math.exp(r2 * t);
    }
    return (dss + y) * f0;   // Hz deviation
  }
  function frequencySummary(p) {
    const a0 = p.D + 1 / p.R;
    let tmin = 0, fmin = 0;
    for (let k = 1; k <= 6000; k++) { const t = k * 0.005, f = frequency(p, t); if (f < fmin) { fmin = f; tmin = t; } }
    // refine the lowest point
    let lo = Math.max(0, tmin - 0.005), hi = tmin + 0.005;
    for (let k = 0; k < 60; k++) {
      const m1 = lo + (hi - lo) / 3, m2 = hi - (hi - lo) / 3;
      if (frequency(p, m1) < frequency(p, m2)) hi = m2; else lo = m1;
    }
    const tn = (lo + hi) / 2;
    return { rocof: -p.dP / (2 * p.H) * p.f0, nadir: frequency(p, tn), tNadir: tn, settled: -p.dP / a0 * p.f0 };
  }

  // ---------- 4. single machine, infinite bus: swing equation (RK4)
  function swing(p, tClear, tEnd = 3, dt = 2e-4) {
    const ws = 2 * Math.PI * p.f;
    const pmax = (X) => (isFinite(X) ? p.E * p.V / X : 0);
    const P1 = pmax(p.Xpre), P2 = pmax(p.Xfault), P3 = pmax(p.Xpost);
    const d0 = Math.asin(p.Pm / P1);
    const f = (t, d, w) => {
      const Pe = (t < tClear ? P2 : P3) * Math.sin(d);
      return [w, (ws / (2 * p.H)) * (p.Pm - Pe)];
    };
    let d = d0, w = 0, t = 0;
    const out = [[0, d0]];
    let maxD = d0;
    const n = Math.round(tEnd / dt);
    for (let k = 0; k < n; k++) {
      // land exactly on the clearing time
      const h = (t < tClear && t + dt > tClear) ? tClear - t : dt;
      const k1 = f(t, d, w), k2 = f(t + h / 2, d + h / 2 * k1[0], w + h / 2 * k1[1]);
      const k3 = f(t + h / 2, d + h / 2 * k2[0], w + h / 2 * k2[1]), k4 = f(t + h, d + h * k3[0], w + h * k3[1]);
      d += h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]);
      w += h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]);
      t += h;
      if (h < dt) { k--; }
      maxD = Math.max(maxD, d);
      if (k % 10 === 0) out.push([t, d]);
      if (d > Math.PI * 1.5) break;
    }
    const dmax = Math.PI - Math.asin(p.Pm / P3);
    return { trace: out, stable: maxD < dmax, delta0: d0, deltaMaxAllowed: dmax };
  }
  function criticalAngle(p) {
    const P1 = p.E * p.V / p.Xpre, P2 = isFinite(p.Xfault) ? p.E * p.V / p.Xfault : 0, P3 = p.E * p.V / p.Xpost;
    const d0 = Math.asin(p.Pm / P1), dm = Math.PI - Math.asin(p.Pm / P3);
    const c = (p.Pm * (dm - d0) + P3 * Math.cos(dm) - P2 * Math.cos(d0)) / (P3 - P2);
    return Math.acos(Math.max(-1, Math.min(1, c)));
  }
  function criticalClearingTimeBolted(p) {
    // bolted fault (no transfer): delta(t) = d0 + ws Pm t^2 / (4H)
    const P1 = p.E * p.V / p.Xpre, d0 = Math.asin(p.Pm / P1), dc = criticalAngle({ ...p, Xfault: Infinity });
    return Math.sqrt(4 * p.H * (dc - d0) / (2 * Math.PI * p.f * p.Pm));
  }
  function criticalClearingTime(p) {
    // Follow the faulted swing once and stop at the critical angle (equal-area criterion).
    // Searching with full simulations instead cost about 90 ms per slider move.
    const hi = 1.5, dt = 2e-4, P2 = isFinite(p.Xfault) ? p.E * p.V / p.Xfault : 0;
    if (swing(p, hi).stable) return hi;
    const k = 2 * Math.PI * p.f / (2 * p.H), acc = (d) => k * (p.Pm - P2 * Math.sin(d));
    const dc = criticalAngle(p);
    let d = Math.asin(p.Pm * p.Xpre / (p.E * p.V)), w = 0;
    for (let t = 0; t < hi; t += dt) {
      const a1 = acc(d), a2 = acc(d + dt / 2 * w), a3 = acc(d + dt / 2 * (w + dt / 2 * a1)), a4 = acc(d + dt * (w + dt / 2 * a2));
      const next = d + dt * w + dt * dt / 6 * (a1 + a2 + a3);
      if (next >= dc) return t + dt * (dc - d) / (next - d);
      d = next; w += dt / 6 * (a1 + 2 * a2 + 2 * a3 + a4);
    }
    return hi;
  }

  // ---------- 5. induction motor equivalent circuit (same model as eesim.motor.induction)
  function motorPoint(m, s, vPhase) {
    const V = C(vPhase === undefined ? m.Vline : vPhase);
    const r2 = m.R2 * (1 + m.deepBar * s);
    const Z2 = C(r2 / s, m.X2);
    const Zm = div(C(1), add(C(1 / m.Rc), div(C(1), C(0, m.Xm))));
    const Zin = add(C(m.R1, m.X1), div(mul(Zm, Z2), add(Zm, Z2)));
    const I1 = div(V, Zin);
    const E = sub(V, mul(I1, C(m.R1, m.X1)));
    const I2 = div(E, Z2);
    const ws = 4 * Math.PI * m.f / m.poles;
    const pag = 3 * abs(I2) ** 2 * r2 / s;
    return { torque: pag / ws, Iline: Math.sqrt(3) * abs(I1), speedRpm: (1 - s) * 120 * m.f / m.poles };
  }

  const api = { rlcStep, rlcSummary, converter, frequency, frequencySummary, swing, criticalAngle,
                criticalClearingTimeBolted, criticalClearingTime, motorPoint };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.LabPhysics = api;
})(typeof window !== "undefined" ? window : globalThis);
