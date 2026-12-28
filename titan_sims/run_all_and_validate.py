"""Runs all 10 TITAN Electrical Engineering simulations, validates them, and builds index.html."""

from __future__ import annotations

import html
import importlib.util
import json
from pathlib import Path

SIM_DIR = Path(__file__).resolve().parent


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _is_valid(res: dict) -> bool:
    if "validated" in res:
        return bool(res["validated"])
    for key in ("verification", "validation"):
        if isinstance(res.get(key), dict):
            v = res[key]
            return v.get("passed", v.get("all_passed")) is True
    return False  # a model that reports no check of its own has not passed one


def _failed_checks(res: dict) -> list[str]:
    checks = (res.get("verification") or {}).get("checks") or {}
    return [name for name, ok in checks.items() if not ok]


def run_all() -> dict:
    sim_files = sorted(SIM_DIR.glob("[0-1][0-9]_*.py"))
    results = []
    for f in sim_files:
        mod = load_module(f)
        out = mod.run_simulation()
        ok = _is_valid(out)
        results.append({
            "file": f.name,
            "id": out.get("id", f.stem),
            "title": out.get("title", f.stem),
            "validated": ok,
            "result": out,
        })

    summary = {
        "total_simulations": len(results),
        "passed_validations": sum(1 for r in results if r["validated"]),
        "all_passed": all(r["validated"] for r in results) and len(results) == 10,
        "simulations": results,
    }
    (SIM_DIR / "titan_sims_results.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )

    cards = []
    for r in results:
        badge = "OWN CHECK PASSED" if r["validated"] else "OWN CHECK FAILED"
        failed = ", ".join(_failed_checks(r["result"]))
        note = f'<p class="fail">Fails: {html.escape(failed)}</p>' if failed else ""
        snippet = html.escape(json.dumps(r["result"], indent=2, default=str)[:480])
        cards.append(
            f'<article class="card"><div class="top"><span class="id">{html.escape(r["id"])}</span>'
            f'<span class="badge{"" if r["validated"] else " bad"}">{badge}</span></div><h2>{html.escape(r["title"])}</h2>{note}'
            f'<pre>{snippet}</pre></article>'
        )

    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline';">
<title>EE Sim Lab — 10 TITAN South African Electrical Engineering Simulations</title>
<style>
body{{margin:0;padding:32px;background:#0b0f14;color:#e6edf3;font-family:system-ui,sans-serif}}
header{{max-width:1160px;margin:0 auto 28px}}h1{{margin:0 0 8px;font-size:28px}}
.sub{{color:#8b949e;margin:0}}.grid{{max-width:1160px;margin:0 auto;display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:16px}}
.card{{background:#161b22;border:1px solid #30363d;border-radius:12px;padding:18px}}
.top{{display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;font-size:12px}}
.id{{color:#58a6ff;font-family:monospace}}.badge{{background:#1f6feb;color:#fff;padding:2px 8px;border-radius:999px;font-weight:700}}
.badge.bad{{background:#b62324}}.fail{{color:#ff9492;font-size:13px;margin:0 0 10px}}
h2{{font-size:16px;margin:0 0 10px}}pre{{background:#0d1117;padding:10px;border-radius:8px;overflow:auto;font-size:11px;max-height:190px;margin:0}}
</style></head><body>
<header><h1>EE Sim Lab — TITAN 10-Simulation Portfolio</h1>
<p class="sub">Simulation-based only · {summary['passed_validations']} of {summary['total_simulations']} pass their own built-in checks, not checked by anyone else · Reproducible Python 3.12 models</p></header>
<main class="grid">{''.join(cards)}</main></body></html>"""
    (SIM_DIR / "index.html").write_text(page, encoding="utf-8")
    return summary


if __name__ == "__main__":
    s = run_all()
    print(f"EE TITAN Sims: {s['passed_validations']}/{s['total_simulations']} PASS (all_passed={s['all_passed']})")
