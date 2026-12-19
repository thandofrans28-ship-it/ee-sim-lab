# EE Sim Lab

Five electrical experiments in the browser: RLC circuit, DC-DC converter, grid frequency, generator stability and motor starting. The drawing of the device and the graph always show the same moment.

Open `index.html`. No build step and no network needed.

- `lab-physics.js`: the models, no drawing. `lab.js`: drawing and controls. `lab.css`: look.
- Tests: `node tests/check_modules.js` and `node tests/check_clearing_time.js`.
- Font: Libre Franklin, SIL Open Font License (`fonts/OFL-LibreFranklin.txt`).
- The models came from a larger Python package that is not in this repo. Values are typical textbook figures.
