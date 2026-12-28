# EE Sim Lab

Eight electrical experiments in the browser: RLC circuit, DC-DC converter, harmonics, motor starting, power line, generator stability, grid frequency, and a solar house in a power cut. The drawing of the device and the graph always show the same moment.

Open `index.html`. No build step and no network needed. Simulation only: it gives no instructions for work on real circuits.

- `lab-physics.js`: the models, no drawing. `lab.js`: drawing, controls, equations and limits. `lab.css`: look.
- The address keeps your settings, for example `index.html#line?P=90&len=150&Qc=60`. "Save data" gives a CSV file.
- Tests: `node tests/check_published.js` (published values), `node tests/check_modules.js`, `node tests/check_clearing_time.js`, `node tests/check_faults.js`, and in a real browser `node tests/browser/controls.js`. `node tests/browser/shots.js <folder>` makes picture sheets. The browser scripts need Playwright; set `PLAYWRIGHT` to its folder.
- Font: Libre Franklin, SIL Open Font License (`fonts/OFL-LibreFranklin.txt`).

## Where the numbers come from

Checked on 23 December 2026. `tests/check_published.js` marks each line as opened or not opened.

| Experiment | Checked against | Source read? |
|---|---|---|
| Generator stability | NPTEL, IIT Kanpur, chapter 9, examples 9.3 and 9.4: 1.5486 rad, 0.253 s | yes, [page](https://archive.nptel.ac.in/content/storage2/courses/108104051/chapter_9/9_4a.html) |
| Motor starting | A. Stolp, University of Utah, ECE 3600: 59.91 A, 332 N·m, 1,605 N·m | yes, [notes](https://my.ece.utah.edu/~ece3600/Notes_Ind_mot_Ex.pdf) |
| Harmonics | Square wave 48.3 % THD; six- and twelve-pulse 31.08 % and 15.22 % | first [yes](https://en.wikipedia.org/wiki/Total_harmonic_distortion), others from memory |
| Power line | Most power is half the short-circuit power; separate load-flow iteration | search extract of [NPTEL module 6](https://archive.nptel.ac.in/content/storage2/courses/108107028/module6/lecture10/lecture10.pdf) |
| Solar and battery | Hand calculation; 1,437 to 1,821 kWh a year from each kWp at South African sites | yearly figure seen only as a search extract of a study of nine provinces; the paper was not opened |
| Converter | Separate switched simulation; Hart, Power Electronics, chapter 6 | book not opened |
| Grid frequency | Separate step-by-step solution; model form of Anderson and Mirheydar, IEEE 1990 | paper not opened |
| RLC | Separate step-by-step solution; 16.3 % overshoot at damping 0.5 | textbook value from memory |

Two numbers disagreed and were corrected:

- **Grid frequency.** The old model had no fast part in the steam turbine and used 6 s. With 30 % immediate and an 8 s reheat time, losing 5 % of generation now sags to 49.74 Hz, not 49.56 Hz.
- **Generator stability.** The reactance after the fault was 0.85 while the other values follow a textbook system that has 0.80. The time limit moves from 239 to 251 ms.
