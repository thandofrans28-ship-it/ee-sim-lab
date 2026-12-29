"""Render original mathematical animation: Volt-VAr vs Volt-Watt Feeder Voltage & Curtailment Illusion.

Generates `docs/volt_var_vs_volt_watt_curtailment.gif` directly from verified `solve_radial_power_flow`
on `LV_70mm2_Al_Resistive` (R/X = 5.40, NRS 048 1.10 p.u. statutory upper limit).
"""

from __future__ import annotations

import pathlib

from PIL import Image, ImageDraw, ImageFont

from ee_sim_lab.hosting_capacity import BENCHMARK_FEEDERS, solve_radial_power_flow


def render_gif(out_path: pathlib.Path) -> pathlib.Path:
    cfg = BENCHMARK_FEEDERS[0]  # LV_70mm2_Al_Resistive (R/X = 5.40)
    w, h = 760, 440
    frames: list[Image.Image] = []
    pv_steps = [50, 100, 150, 200, 211.5, 238.0, 300, 400, 500, 600, 700]

    for pv_kw in pv_steps:
        img = Image.new("RGB", (w, h), (15, 23, 42))
        draw = ImageDraw.Draw(img)
        font = ImageFont.load_default()

        draw.text((20, 14), f"EE Sim Lab | LV_70mm2_Al (R/X=5.40) | Installed PV = {pv_kw:.1f} kW", fill=(248, 250, 252), font=font)
        draw.text((20, 32), "Red: Unity PF | Cyan: Volt-VAr (Q=-0.44 pu) | Amber: Volt-Watt Droop (Curtails Power!)", fill=(148, 163, 184), font=font)

        # Plot box
        x0, y0, x1, y1 = 70, 65, 720, 310
        draw.rectangle([x0, y0, x1, y1], outline=(51, 65, 85), width=2)

        # 1.10 p.u. NRS 048 upper limit line (y range 0.98 -> 1.18 p.u.)
        def y_of(v_pu: float) -> int:
            v_clamped = max(0.98, min(1.18, v_pu))
            return int(y1 - (v_clamped - 0.98) / 0.20 * (y1 - y0))

        y_lim = y_of(1.10)
        draw.line([(x0, y_lim), (x1, y_lim)], fill=(239, 68, 68), width=2)
        draw.text((x0 + 8, y_lim - 14), "NRS 048 Statutory Limit (1.10 p.u.)", fill=(248, 113, 113), font=font)

        y_nom = y_of(1.00)
        draw.line([(x0, y_nom), (x1, y_nom)], fill=(71, 85, 105), width=1)
        draw.text((14, y_nom - 6), "1.00 pu", fill=(148, 163, 184), font=font)
        draw.text((14, y_lim - 6), "1.10 pu", fill=(248, 113, 113), font=font)
        draw.text((14, y0 - 4), "1.18 pu", fill=(148, 163, 184), font=font)

        modes = [
            ("unity_pf", (248, 113, 113), False, False),
            ("volt_var", (56, 189, 248), True, False),
            ("volt_watt", (251, 191, 36), False, True),
        ]
        summary_y = 330
        pv_per_bus = pv_kw / cfg.n_buses
        for mode, color, vv, vw in modes:
            res = solve_radial_power_flow(cfg, pv_per_bus, enable_volt_var=vv, enable_volt_watt=vw)
            voltages = res["bus_voltages_pu"]
            pts = []
            for idx, v in enumerate(voltages):
                px = int(x0 + (idx / (len(voltages) - 1)) * (x1 - x0))
                py = y_of(v)
                pts.append((px, py))
            draw.line(pts, fill=color, width=3)
            for px, py in pts:
                draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=color)

            usable = float(res["injected_pv_kw"])
            curt = max(0.0, float(res["total_pv_kw"]) - usable)
            vmax = float(res["v_max_pu"])
            status = "PASS" if vmax <= 1.10 else "OVER-V"
            draw.text(
                (24, summary_y),
                f"{mode:10s} | Vmax={vmax:.4f} pu [{status:6s}] | Usable={usable:5.1f} kW | Curtailed={curt:5.1f} kW",
                fill=color,
                font=font,
            )
            summary_y += 22

        draw.text((24, 412), "Generated from ee_sim_lab.hosting_capacity.solve_radial_power_flow (verified vs pandapower 3.5.6)", fill=(100, 116, 139), font=font)
        frames.append(img)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=700,
        loop=0,
        optimize=True,
    )
    return out_path


if __name__ == "__main__":
    p = render_gif(pathlib.Path("docs/volt_var_vs_volt_watt_curtailment.gif"))
    print("RENDERED_GIF:", p, p.stat().st_size, "bytes")
