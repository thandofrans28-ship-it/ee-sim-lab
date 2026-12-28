"""Discovery and execution helpers for the 10 TITAN electrical engineering simulations."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any


def _find_sims_dir() -> Path:
    """Locate the titan_sims directory relative to the repository or installed package."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "titan_sims"
        if candidate.is_dir() and any(candidate.glob("[0-1][0-9]_*.py")):
            return candidate
    cwd_candidate = Path.cwd() / "titan_sims"
    if cwd_candidate.is_dir():
        return cwd_candidate
    raise FileNotFoundError(
        "Could not locate 'titan_sims' directory. Run from the repository root or install in editable mode."
    )


def _load_module(path: Path):
    spec = importlib.util.spec_from_file_location(f"ee_sim_lab._sim_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load simulation module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _is_valid(res: dict[str, Any]) -> bool:
    if "validated" in res:
        return bool(res["validated"])
    if "validation" in res and isinstance(res["validation"], dict):
        v = res["validation"]
        if "all_passed" in v:
            return bool(v["all_passed"])
        if "passed" in v:
            return bool(v["passed"])
        bools = [bool(x) for x in v.values() if isinstance(x, bool)]
        return all(bools) if bools else True
    return True


def list_simulations(sims_dir: Path | None = None) -> list[dict[str, str]]:
    """Return metadata for all available numbered TITAN simulations."""
    root = sims_dir or _find_sims_dir()
    items: list[dict[str, str]] = []
    for path in sorted(root.glob("[0-1][0-9]_*.py")):
        items.append({"id": path.stem, "file": path.name, "path": str(path)})
    return items


def run_simulation(sim_id: str, sims_dir: Path | None = None) -> dict[str, Any]:
    """Run a single simulation by full id (e.g. '01_solar_bess_microgrid') or numeric prefix (e.g. '01')."""
    root = sims_dir or _find_sims_dir()
    matches = [
        p for p in sorted(root.glob("[0-1][0-9]_*.py"))
        if p.stem == sim_id or p.stem.startswith(f"{sim_id}_") or p.name == sim_id
    ]
    if not matches:
        available = [p.stem for p in sorted(root.glob("[0-1][0-9]_*.py"))]
        raise KeyError(f"Unknown simulation '{sim_id}'. Available: {', '.join(available)}")
    path = matches[0]
    mod = _load_module(path)
    out = mod.run_simulation()
    return {
        "file": path.name,
        "id": out.get("id", path.stem),
        "title": out.get("title", path.stem),
        "validated": _is_valid(out),
        "result": out,
    }


def run_all_simulations(sims_dir: Path | None = None) -> dict[str, Any]:
    """Run all numbered simulations and return a structured validation summary."""
    root = sims_dir or _find_sims_dir()
    sim_files = sorted(root.glob("[0-1][0-9]_*.py"))
    results = []
    for path in sim_files:
        mod = _load_module(path)
        out = mod.run_simulation()
        results.append({
            "file": path.name,
            "id": out.get("id", path.stem),
            "title": out.get("title", path.stem),
            "validated": _is_valid(out),
            "result": out,
        })
    passed = sum(1 for r in results if r["validated"])
    return {
        "total_simulations": len(results),
        "passed_validations": passed,
        "all_passed": passed == len(results) and len(results) > 0,
        "simulations": results,
    }
