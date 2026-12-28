// node tests/browser/shots.js <out folder> [id,id] [WxH,WxH] : pictures of the experiments, joined into one sheet per size
const { chromium } = require(process.env.PLAYWRIGHT || "C:/Users/thand/AppData/Local/npm-cache/_npx/9833c18b2d85bc59/node_modules/playwright-core"), fs = require("node:fs"), path = require("node:path"), url = require("node:url");
(async () => {
  const [out, ids, sizes = "1440x900,390x844", at = ".62", full] = process.argv.slice(2), page0 = url.pathToFileURL(path.join(__dirname, "../../index.html")).href;
  const b = await chromium.launch({ channel: "msedge" });
  try {
    for (const size of sizes.split(",")) {
      const [width, height] = size.split("x").map(Number), p = await b.newPage({ viewport: { width, height }, reducedMotion: "reduce" }), shots = [];
      p.on("pageerror", (e) => console.log("ERROR", e.message)); p.on("console", (m) => m.type() === "error" && console.log("CONSOLE", m.text()));
      await p.goto(page0); const list = ids && ids !== "all" ? ids.split(",") : await p.evaluate(() => Lab.MODS.map((m) => m.id));
      for (const id of list) {
        await p.evaluate((h) => { location.hash = h; }, id); await p.waitForTimeout(80);
        await p.evaluate((x) => { scrollTo(0, 0); const m = document.getElementById("moment"); m.value = x * 1000; m.dispatchEvent(new Event("input", { bubbles: true })); }, +at); await p.waitForTimeout(80);
        shots.push((await p.screenshot({ type: "jpeg", quality: 88, fullPage: !!full })).toString("base64"));
      }
      const cols = Math.min(shots.length, width > 800 ? 2 : 4), w = Math.min(width, Math.floor(1900 / cols)), s = await b.newPage({ viewport: { width: cols * (w + 8), height: 400 } });
      await s.setContent(`<body style="margin:0;background:#777;display:flex;flex-wrap:wrap;gap:8px;align-items:flex-start">${shots.map((x) => `<img width="${w}" src="data:image/jpeg;base64,${x}">`).join("")}`);
      await s.screenshot({ path: path.join(out, `sheet-${size}.jpg`), type: "jpeg", quality: 86, fullPage: true }); await p.close(); await s.close();
    }
  } finally { await b.close(); }
})();
