# DESIGN.md, REFERENCES.md & VISUAL_AUDIT.md — EE Sim Lab

## 1. Art Direction: Printed Circuit Board Instrument Workbench
- **Palette:** Solder-mask green (`#0a4636`), recessed deep board (`#06332a`), copper trace (`#12604a`), white silkscreen ink (`#f2f7f3`), gold pad accent (`#f0c04a`), fault alert coral (`#ff7a66`).
- **Typography:** `Libre Franklin` (self-hosted) with `font-variant-numeric: tabular-nums` on every live SI readout (`40 Ω`, `10 mH`, `1 μF`, `12 V`, `41 mA`) and MathML equations in `#f0c04a`.
- **Distinctiveness:** Tabs are styled as PCB gold edge-connector fingers; sliders are plated-hole copper traces; canvas + SVG oscilloscope stack cleanly above the fold on desktop and stay sticky on mobile.

## 2. References Analyzed (`REFERENCE_LIBRARY.md`)
1. **Keysight / Tektronix Instruments:** Unmistakable high-contrast waveform readability and strict SI unit labeling.
2. **Desmos (`desmos.com`):** Instant slider-to-plot visual feedback with zero modal friction.
3. **Observable (`observablehq.com`):** Clean separation between interactive bench, live telemetry, and underlying equations/model limits.

## 3. Visual Audit & Wave 4 Polish (2027-01-02)
- **Baseline:** Already high-craft (`overflow=0px`, `smallTargets=0`, `errs=0` on both `390x844` and `1440x900`).
- **Improvement:** Added accessible keyboard skip-link (`Skip to experiment` -> `#main`) with high-contrast gold focus surface (`min-height: 44px`), preserving 100% of PCB styling and simulation physics.
