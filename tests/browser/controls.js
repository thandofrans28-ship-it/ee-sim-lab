// node tests/browser/controls.js : every control, the keyboard, shared links, reduced motion and narrow screens
const { chromium } = require(process.env.PLAYWRIGHT || "C:/Users/thand/AppData/Local/npm-cache/_npx/9833c18b2d85bc59/node_modules/playwright-core"), path = require("node:path"), url = require("node:url"), fs = require("node:fs");
const home = url.pathToFileURL(path.join(__dirname, "../../index.html")).href; let n = 0, bad = 0;
const ok = (yes, what) => { n++; if (!yes) { bad++; console.log("FAIL", what); } };
(async () => {
  const b = await chromium.launch({ channel: "msedge" });
  try {
    const p = await b.newPage({ viewport: { width: 1440, height: 900 } }), errors = []; p.on("pageerror", (e) => errors.push(e.message)); p.on("console", (m) => m.type() === "error" && errors.push(m.text()));
    const T = (s) => p.textContent(s), settle = () => p.waitForTimeout(60), curve = () => p.evaluate(() => document.querySelector("#plot path").getAttribute("d") + document.querySelector("#figs").textContent + document.querySelector("#answer").textContent), picture = () => p.evaluate(() => document.getElementById("stage").toDataURL());
    await p.goto(home); const ids = await p.evaluate(() => Lab.MODS.map((m) => m.id)); ok(ids.length === 8, "eight experiments");
    // it plays by itself, pauses and plays again
    ok(await T("#play") === "Pause", "starts playing"); const m0 = +await p.inputValue("#moment"); await p.waitForTimeout(400); ok(+await p.inputValue("#moment") > m0, "time moves"); await p.click("#play"); const m1 = await p.inputValue("#moment"); await p.waitForTimeout(250); ok(await p.inputValue("#moment") === m1, "pause holds still"); 
    for (const id of ids) {
      await p.click(`#tabs a[href="#${id}"]`); await settle(); ok(await p.getAttribute(`#tabs a[href="#${id}"]`, "aria-current") === "page", id + " tab opens"); ok(await p.locator("#eqs math").count() >= 3, id + " equations"); ok((await p.evaluate(() => [...document.querySelectorAll("#eqs math")].every((m) => m.getBoundingClientRect().height > 12))), id + " equations are drawn");
      for (const key of await p.evaluate((id) => Lab.MODS.find((m) => m.id === id).ctl.map((c) => c[0]), id)) {
        const c = p.locator("#c-" + key); if (id === "swing" && key === "Xf") { await p.locator(".chk").click(); await settle(); }
        if (!await c.isVisible()) { ok(false, `${id} ${key} hidden`); continue; }
        const start = await c.inputValue(), before = await curve(), pic = await picture(); await c.focus(); await p.keyboard.press("End"); await settle(); let moved = await curve() !== before || await picture() !== pic; await p.keyboard.press("Home"); await settle(); moved ||= await curve() !== before || await picture() !== pic;
        ok(moved, `${id} ${key} changes the experiment`); const low = await c.inputValue(); await p.keyboard.press("ArrowRight"); await settle(); ok(await c.inputValue() !== low, `${id} ${key} arrow key`); ok(!/NaN|undefined|Infinity/.test(await T("main")), `${id} ${key} text at the low end`); 
        await p.evaluate(([k, v]) => { const e = document.getElementById("c-" + k); e.value = v; e.dispatchEvent(new Event("input", { bubbles: true })); }, [key, start]); await settle();
      }
      for (const r of await p.locator(".pick label").all()) { const before = await curve(); await r.click(); await settle(); const same = await curve() === before; ok(!same || await r.locator("input").isChecked(), id + " choice"); }
      if (await p.locator(".chk input").count()) { const before = await curve(); await p.locator(".chk input").focus(); await p.keyboard.press("Space"); await settle(); ok(await curve() !== before, id + " tick box by keyboard"); }
      await p.click("#pin"); await settle(); ok(await p.locator('#plot path[stroke-dasharray]').count() === 1 && await T("#pin") === "Unpin curve", id + " pin"); await p.click("#pin"); await settle(); ok(await p.locator('#plot path[stroke-dasharray]').count() === 0, id + " unpin");
      const [down] = await Promise.all([p.waitForEvent("download"), p.click("#save")]), csv = fs.readFileSync(await down.path(), "utf8"); ok(csv.split("\n").length > 15 && !/NaN|undefined/.test(csv), id + " saves its data");
      await p.click("#reset"); await settle(); ok(await p.evaluate((id) => location.hash === "#" + id, id), id + " reset clears the link");
      const box = await p.locator("#plot").boundingBox(); await p.mouse.move(box.x + 120, box.y + 100); await p.mouse.down(); await settle(); const a = +await p.inputValue("#moment"); await p.mouse.move(box.x + 300, box.y + 100, { steps: 4 }); await p.mouse.up(); await settle(); ok(+await p.inputValue("#moment") > a, id + " drag along the graph");
      const dot = await p.evaluate(() => +document.getElementById("pd").getAttribute("cx")); if (id !== "motor") ok(Math.abs(dot - 300) < 8, `${id} dot follows the finger (${dot.toFixed(0)} against 300)`);
      await p.locator("#moment").focus(); await p.keyboard.press("Home"); await settle(); const f0 = await picture(); await p.keyboard.press("PageUp"); await settle(); ok(await picture() !== f0, id + " moment slider by keyboard");
    }
    await p.click("#next"); await settle(); ok(await p.getAttribute('#tabs a[href="#rlc"]', "aria-current") === "page", "next goes round");
    // the goal box turns to done, and a link brings the settings back
    await p.goto(home + "#line?P=90&len=150&Qc=60"); await p.reload(); await settle(); ok((await T("#try")).startsWith("Done"), "shared link: goal done"); ok((await T("#o-Qc")) === "60 Mvar", "shared link: value");
    await p.goto(home + "#line?P=9e99&len=<b>&pf=&nope=1&Qc=-5&__proto__=1"); await p.reload(); await settle(); ok((await T("#o-P")) === "200 MW" && (await T("#o-len")) === "100 km" && (await T("#o-pf")) === "0.95" && (await T("#o-Qc")) === "0 Mvar", "bad link is cleaned"); ok((await T("#answer")).includes("collapses"), "overload collapses");
    // keyboard order and visible focus
    await p.goto(home); await p.reload(); await p.keyboard.press("Tab"); const seen = []; for (let k = 0; k < 24; k++) { const f = await p.evaluate(() => { const e = document.activeElement, s = getComputedStyle(e); return [e.id || e.textContent.trim().slice(0, 14), s.outlineStyle]; }); seen.push(f[0]); if (k < 22 && f[0]) ok(f[1] !== "none" || f[0].startsWith("EE Sim"), "focus shows on " + f[0]); await p.keyboard.press("Tab"); } ok(["play", "moment", "c-R", "reset", "pin", "save", "next"].every((x) => seen.includes(x)), "tab reaches everything: " + seen.join(" "));
    await p.close();
    const q = await b.newPage({ viewport: { width: 1440, height: 900 }, reducedMotion: "reduce" }); await q.goto(home); await q.waitForTimeout(300); ok(await q.textContent("#play") === "Play", "reduced motion starts still"); const s0 = await q.inputValue("#moment"); await q.waitForTimeout(300); ok(await q.inputValue("#moment") === s0, "reduced motion stays still"); await q.click("#play"); await q.waitForTimeout(300); ok(await q.textContent("#play") === "Pause", "reduced motion can still play"); await q.close();
    for (const width of [320, 390, 768, 1024, 1440]) { const q = await b.newPage({ viewport: { width, height: 800 }, reducedMotion: "reduce" }); await q.goto(home); for (const id of ids) { await q.evaluate((h) => { location.hash = h; }, id); await q.waitForTimeout(50); const o = await q.evaluate(() => { const w = document.documentElement.clientWidth, inside = (e) => e.closest("nav,#eqs dd") ; return { page: document.documentElement.scrollWidth - w, out: [...document.querySelectorAll("main *,footer")].filter((e) => !inside(e) && !e.closest("svg") && e.getBoundingClientRect().right > w + 1 && e.getBoundingClientRect().width).map((e) => e.tagName + "#" + e.id).slice(0, 3), math: [...document.querySelectorAll("#eqs dd")].filter((e) => e.scrollWidth > e.clientWidth + 1).length, small: [...document.querySelectorAll("button,nav a,.pick span,.chk,input[type=range],.on a")].filter((e) => { const r = e.getBoundingClientRect(); return r.width && r.height < 43.5; }).length, cut: [...document.querySelectorAll("button,.pick span,.chk,dd")].filter((e) => !e.closest("#eqs") && e.scrollWidth > e.clientWidth + 1).map((e) => e.textContent.slice(0, 16)) }; }); ok(o.page <= 0 && !o.out.length && !o.math && !o.small && !o.cut.length, `${id} at ${width}: ${JSON.stringify(o)}`); } await q.close(); }
    ok(!errors.length, "page errors: " + errors.join(" | "));
  } finally { await b.close(); }
  console.log(bad ? `${bad} of ${n} failed` : `ok: all ${n} checks`); process.exitCode = bad ? 1 : 0;
})();
