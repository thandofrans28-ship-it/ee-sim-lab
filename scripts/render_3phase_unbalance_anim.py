"""Render an original educational GIF comparing Balanced 3-Phase vs Unbalanced Phase-A PV Voltage Rise (NRS 048-2).

Uses pure Pillow (zero heavy RAM) and verified pandapower 3.5.6 benchmark values from Operation Apotheosis.
"""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw


def render_animation(out_path: Path) -> Path:
    w, h = 760, 420
    frames = []
    # Sweep total feeder PV from 0 kW to 220 kW in 24 smooth frames
    for step in range(25):
        pv_kw = step * 9.0  # 0 to 216 kW
        # Verified linearised trajectories anchored to pandapower 3.5.6 runpp_3ph (slack = 1.03 pu):
        # Balanced reaches 1.10 pu at 211.5 kW; Single-phase A reaches 1.10 pu at 40.5 kW (1.368 pu at 120 kW)
        v_bal = 1.03 + (0.07 * pv_kw / 211.5)
        v_unbal = 1.03 + (0.07 * pv_kw / 40.5)

        img = Image.new("RGB", (w, h), (13, 17, 23))
        draw = ImageDraw.Draw(img)

        # Header
        draw.text((24, 16), "EE Sim Lab — Balanced 3-Phase vs. Single-Phase Unbalanced LV Voltage Rise", fill=(230, 237, 243))
        draw.text((24, 38), f"SA 400 V 70mm2 Al Feeder (R/X = 5.40) | Feeder PV = {pv_kw:5.1f} kW | NRS 048-2 Limit = 1.10 p.u.", fill=(139, 148, 158))

        # Plot area
        x0, y0, x1, y1 = 80, 80, 710, 340
        draw.rectangle([x0, y0, x1, y1], outline=(48, 54, 61), width=2)

        # Y-axis range: 1.00 to 1.40 p.u.
        def y_of(v_pu: float) -> int:
            clamped = max(1.00, min(1.40, v_pu))
            return int(y1 - (clamped - 1.00) / 0.40 * (y1 - y0))

        # NRS 048-2 1.10 p.u. statutory red line
        y_lim = y_of(1.10)
        draw.line([(x0, y_lim), (x1, y_lim)], fill=(248, 81, 73), width=2)
        draw.text((x0 + 8, y_lim - 16), "NRS 048-2 Upper Limit (1.10 p.u.)", fill=(248, 81, 73))

        # Bars for Balanced vs Unbalanced Phase A
        bx1, bx2 = 200, 310
        ux1, ux2 = 450, 560
        y_base = y_of(1.00)
        y_b = y_of(v_bal)
        y_u = y_of(v_unbal)

        bal_col = (63, 185, 80) if v_bal <= 1.10 else (248, 81, 73)
        unb_col = (88, 166, 255) if v_unbal <= 1.10 else (248, 81, 73)
        draw.rectangle([bx1, y_b, bx2, y_base], fill=bal_col)
        draw.rectangle([ux1, y_u, ux2, y_base], fill=unb_col)

        draw.text((bx1 - 10, y_b - 18), f"{v_bal:.3f} p.u.", fill=bal_col)
        draw.text((ux1 - 10, y_u - 18), f"{min(v_unbal, 1.40):.3f} p.u.", fill=unb_col)
        draw.text((bx1 - 18, y1 + 12), "Balanced 3-Phase PV", fill=(230, 237, 243))
        draw.text((ux1 - 24, y1 + 12), "Single-Phase A PV", fill=(230, 237, 243))

        status = "BOTH COMPLIANT" if (v_bal <= 1.10 and v_unbal <= 1.10) else ("PHASE A BREACHES NRS 048-2!" if v_bal <= 1.10 else "BOTH BREACH NRS 048-2!")
        st_col = (63, 185, 80) if v_unbal <= 1.10 else (248, 81, 73)
        draw.text((24, 382), f"Status: {status}   (Balanced HC = 211.5 kW | Unbalanced HC = 40.5 kW, -80.9%)", fill=st_col)
        frames.append(img)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out_path, save_all=True, append_images=frames[1:], duration=180, loop=0)
    return out_path


if __name__ == "__main__":
    p = render_animation(Path("docs/3phase_unbalance_nrs048.gif"))
    print(f"Rendered {p} ({p.stat().st_size} bytes)")
