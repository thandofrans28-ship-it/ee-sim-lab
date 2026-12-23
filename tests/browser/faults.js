// node tests/browser/faults.js : faults that slipped past controls.js once, so they cannot come back
const { chromium } = require(process.env.PLAYWRIGHT || "C:/Users/thand/AppData/Local/npm-cache/_npx/9833c18b2d85bc59/node_modules/playwright-core"), path = require("node:path"), url = require("node:url");
const home = url.pathToFileURL(path.join(__dirname, "../../index.html")).href, LOADS = +(process.env.LOADS || 20); let n = 0, bad = 0;
const ok = (yes, what) => { n++; if (!yes) { bad++; console.log("FAIL", what); } };
(async () => {
  const b = await chromium.launch({ channel: "msedge" });
  try {
    const open = async (w, h, hash, motion = "reduce") => { const p = await b.newPage({ viewport: { width: w, height: h }, reducedMotion: motion }); p.errors = []; p.on("pageerror", (e) => p.errors.push(e.message)); await p.goto(home + hash, { timeout: 15000 }); return p; };
    const set = (p, key, value) => p.evaluate(([k, v]) => { const e = document.getElementById("c-" + k); e.value = v; e.dispatchEvent(new Event("input", { bubbles: true })); }, [key, value]);
    const inked = (p) => p.evaluate(() => { const c = document.getElementById("stage"), d = c.getContext("2d").getImageData(0, 0, c.width, c.height).data; for (let i = 3; i < d.length; i += 4000) if (d[i]) return true; return false; });

    // 1. a direct link draws and runs, every time, with animation on
    for (const id of ["rlc", "converter", "harmonics", "motor", "line", "swing", "frequency", "solar"]) {
      let broken = 0; const seen = new Set();
      for (let k = 0; k < LOADS; k++) {
        const p = await open(k % 4 ? 1440 : 390, k % 4 ? 900 : 844, "#" + id, "no-preference");
        const a = +await p.inputValue("#moment"); await p.waitForTimeout(180); const z = +await p.inputValue("#moment");
        if (p.errors.length || !await inked(p) || z <= a) { broken++; p.errors.forEach((e) => seen.add(e)); }
        await p.close();
      }
      ok(!broken, `${id}: ${broken} of ${LOADS} direct loads broke ${[...seen].join(" | ")}`);
    }

    // 2. no battery, no power in a cut
    let p = await open(390, 844, "#solar?kwp=10&kwh=0&start=11&len=2");
    ok((await p.textContent("#answer")).startsWith("No. Without a battery"), "solar with no battery: " + await p.textContent("#answer")); await p.close();

    // 3. Next starts the new experiment at its question
    for (const [w, h] of [[390, 844], [1440, 900]]) {
      p = await open(w, h, "#motor"); await p.click("#next"); await p.waitForTimeout(120);
      const r = await p.evaluate(() => { const q = document.getElementById("question").getBoundingClientRect(); return { top: q.top, bottom: q.bottom, h: innerHeight, focus: document.activeElement.id }; });
      ok(r.top >= 0 && r.bottom <= r.h && r.focus === "question", `next at ${w}: ${JSON.stringify(r)}`); await p.close();
    }

    // 4. short screens keep the picture and the graph in sight beside the slider
    for (const [w, h] of [[390, 664], [360, 640], [360, 660], [412, 785], [844, 390], [568, 320]]) {
      p = await open(w, h, "#frequency"); await p.evaluate(() => document.getElementById("c-H").scrollIntoView({ block: "end" })); await p.waitForTimeout(80);
      const r = await p.evaluate(() => { const s = document.getElementById("stage").getBoundingClientRect(), g = document.getElementById("plot").getBoundingClientRect(), c = document.getElementById("c-H").getBoundingClientRect(); return { stageTop: s.top, plotBottom: g.bottom, slider: c.top, under: c.left < g.right - 1 && c.top < g.bottom - 1, h: innerHeight, wide: document.documentElement.scrollWidth - document.documentElement.clientWidth }; });
      ok(r.stageTop >= -1 && r.plotBottom <= r.h && !r.under && r.wide <= 0, `${w}x${h}: ${JSON.stringify(r)}`); await p.close();
    }

    // 5. keyboard: a tab keeps focus, and no focused control hides behind the sticky picture
    p = await open(1440, 900, "#rlc"); await p.focus('#tabs a[href="#motor"]'); await p.keyboard.press("Enter"); await p.waitForTimeout(100);
    ok(await p.evaluate(() => document.activeElement.getAttribute("href") === "#motor" && location.hash === "#motor"), "tab chosen with Enter keeps focus"); await p.close();
    for (const [w, h] of [[390, 844], [390, 664]]) {
      p = await open(w, h, "#converter"); await p.focus("#save"); const hidden = [];
      for (const key of ["Shift+Tab", "Tab"]) for (let k = 0; k < 10; k++) {
        await p.keyboard.press(key); await p.waitForTimeout(40);
        const r = await p.evaluate(() => { const e = document.activeElement, view = document.querySelector(".view"); if (view.contains(e) || !e.closest("main")) return null; const c = (e.closest(".row, label") || e).getBoundingClientRect(), v = view.getBoundingClientRect(); return c.top < v.bottom - 1 || c.bottom > innerHeight + 1 ? (e.id || e.value || e.textContent) + " at " + Math.round(c.top) : null; });
        if (r) hidden.push(key + " " + r);
      }
      ok(!hidden.length, `${w}x${h} focus hidden: ${hidden.slice(0, 4).join("; ")}`); await p.close();
    }

    // 6. with a longer curve pinned, the marker still follows the finger, and the pinned curve stays on the chart
    for (const [id, key, first, then] of [["rlc", "R", 10, 200], ["converter", "fsw", 20, 100], ["line", "len", 40, 200], ["swing", "tc", 600, 100]]) {
      p = await open(1440, 900, `#${id}?${key}=${first}`); await p.click("#pin"); await set(p, key, then); await p.waitForTimeout(80);
      const box = await p.locator("#plot").boundingBox(), end = () => p.evaluate(() => ({ cur: Math.max(...document.querySelector('#plot path[stroke-width="3.5"]').getAttribute("d").match(/[ML][\d.]+/g).map((x) => +x.slice(1))), pin: Math.max(...document.querySelector('#plot path[stroke-dasharray]').getAttribute("d").match(/[ML][\d.]+/g).map((x) => +x.slice(1))), w: document.getElementById("plot").clientWidth }));
      const { cur, pin, w } = await end(); ok(pin <= w - 20, `${id}: pinned curve ends at ${pin} of ${w}`);
      const reach = id === "line" ? 60 + .9 * (cur - 60) : cur;  // past the nose the line marker comes back along the lower half
      for (const f of [.15, .45, .75]) {
        const x = 60 + f * (w - 82); if (id === "line" && x > reach) continue;
        await p.mouse.move(box.x + x, box.y + 100); await p.mouse.down(); await p.mouse.up(); await p.waitForTimeout(40);
        const dot = await p.evaluate(() => +document.getElementById("pd").getAttribute("cx"));
        ok(Math.abs(dot - Math.min(x, cur)) < 5, `${id}: pressed at ${x.toFixed(0)}, marker at ${dot.toFixed(0)}, curve ends ${cur.toFixed(0)}`);
      }
      await p.close();
    }

    // 7. what the page says at the edges
    p = await open(1440, 900, "#rlc?R=198"); ok((await p.textContent("#answer")).startsWith("Barely"), "rlc near critical: " + await p.textContent("#answer"));
    await set(p, "R", 1); await set(p, "L", 1); await set(p, "C", .1); await p.waitForTimeout(80);
    const turns = await p.evaluate(() => { const y = document.querySelector('#plot path[stroke-width="3.5"]').getAttribute("d").split(/[ML]/).filter(Boolean).map((q) => +q.split(",")[1]); return y.filter((v, k) => k && k < y.length - 1 && (v - y[k - 1]) * (y[k + 1] - v) < 0).length; });
    ok(turns <= 26, "rlc small values draws " + turns / 2 + " cycles"); await p.close();
    for (const [hash, want, task] of [["#solar?kwh=19.5&kwp=2", "Yes", "It works, but"], ["#solar?kwh=5.5&keep=1", "Yes", "Done."], ["#motor?vpct=83", "Yes", "It works, but"], ["#motor?vpct=70", "Yes", "Done."], ["#motor?vpct=64&deep=3", "Yes", "Try this"]]) {
      p = await open(1440, 900, hash); const a = await p.textContent("#answer"), t = await p.textContent("#try b"); ok(a.startsWith(want) && t.startsWith(task), `${hash}: ${a} / ${t}`); await p.close();
    }
    let less = "";
    p = await open(1440, 900, "#swing"); const texts = await p.evaluate(() => { const out = [], put = (k, v) => { const e = document.getElementById("c-" + k); e.value = v; e.dispatchEvent(new Event("input", { bubbles: true })); }; const m = Lab.MODS.find((m) => m.id === "swing"); for (let H = 1; H <= 10; H += .5) for (let Pm = .3; Pm <= 1.001; Pm += .05) for (let tc = 20; tc <= 600; tc += 5) { const r = m.run({ ...Lab.defaults(m), H, Pm: +Pm.toFixed(2), tc }); if (/ 0 ms/.test(r.answer)) out.push(r.answer); else if (/less than 1 ms/.test(r.answer)) out.less = r.answer; } return [out.length, out.less || ""]; });
    less = texts[1]; ok(texts[0] === 0 && less, `generator margin: ${texts[0]} answers say 0 ms, example of a tiny margin: ${less}`); await p.close();
  } finally { await b.close(); }
  console.log(bad ? `${bad} of ${n} failed` : `ok: all ${n} checks`); process.exitCode = bad ? 1 : 0;
})();
