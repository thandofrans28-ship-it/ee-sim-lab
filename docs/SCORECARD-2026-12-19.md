# EE Sim Lab scorecard (19 December 2026, commit d741725 for every result)

Each line is a pass or fail check. A category's score is the share of its checks that pass.
The target was 85 % or more in every category. Section G lists what is **under** 85 %, and why.

How to reproduce the numbers: `python scripts/run_all.py`, `python -m pytest`,
`coverage run -m pytest && coverage report`, `ruff check . && ruff format --check .`,
`python tools/check_docs.py`, `node tests/web/check_physics.js`.

## Summary

| Category | Checks passed | Score |
|---|---|---|
| A. Correctness against known references | 49 / 49 | 100 % |
| B. Tests and code quality | 8 / 8 | 100 % |
| C. Visual polish of the 40 figures | 40 / 40 | 100 % |
| D. Web lab (accessibility and physics) | 8 / 8 | 100 % |
| E. Learning pack clarity and accuracy | 6 / 6 | 100 % |
| F. Project documentation | 5 / 5 | 100 % |
| G. Real-world evidence (not simulation) | 0 / 4 | **0 %** |

Categories A to F score 100 % after this round's fixes. Category G is 0 % and cannot reach
85 % from inside a simulation lab: it needs measured data, a hardware build or a public
repository, which are outside what this lab is allowed to do (see G).

## A. Correctness against known references (49 checks)

* All 226 recorded validation checks pass (`LAB_REPORT.md`). 1 check.
* Every one of the 16 projects has at least 3 recorded checks. 16 checks.
* Every project has at least one check against an outside reference (analytic, software or
  published), not only an internal consistency check. 16 checks.
* Every project's run writes a manifest from a clean commit (d741725), so results trace to code. 16 checks.

Fixed this round: project 04 had only internal checks (now two hand-worked days, exact to
1e-6 L for both dispatchers) and project 07 had two checks (now five: energy conservation,
small-signal swing frequency within 0.001 %, and critical clearing time scaling with √H).

Check counts by kind: analytic 135, software 62, internal 26, published 3 (total 226). The exact
list, with values and tolerances, is in `LAB_REPORT.md`. Empirical: none (section G).

## B. Tests and code quality (8 checks)

| Check | Result | Pass |
|---|---|---|
| Unit tests pass | 106 / 106 | yes |
| Total line coverage ≥ 85 % | 95 % (was 83 % at the start of this round) | yes |
| Every module ≥ 85 % coverage | 40 / 40 modules; lowest is `converters/dcdc.py` at 88 % | yes |
| Lint clean (ruff, rules E F W I B UP) | 0 findings | yes |
| Formatting consistent (ruff format) | all files formatted | yes |
| Notebooks execute top to bottom | 4 / 4 | yes |
| Package builds and installs | `eesim-0.3.0` wheel installs in a fresh environment | yes |
| Whole lab reruns from scratch | 16 / 16 scripts exit 0 | yes |

Fixed this round: the shared core (units, validation records, manifests, plot style) had no
tests at all; 29 new tests cover it and the untested branches of six modules.

## C. Visual polish (40 figures, one check each)

Each figure must have a plain-language title, labelled axes with units, no text or legend over
the data, the shared colour order, and nothing clipped. All 40 were checked by eye on contact
sheets; 13 failed before fixes and all 40 pass now. Fixed: legends over the data (rectifier,
PWM waveform, cycle-depth histogram), an annotation over the curve (outage table), a label over
the tick labels (frequency nadir), the stable swing curve cut off below 0°, offset notation on
the buck ripple (now in mV), fractional run counts, missing bus numbers, an unlabelled
tolerance band, "dol" and "Inductor A" labels, and an efficiency curve running off the axis.

This review was done by the same AI that made the figures, not by an independent person.

## D. Web lab (8 checks)

| Check | Result | Pass |
|---|---|---|
| Physics matches the Python package | 59 / 59 reference values | yes |
| Page builds every module with no script errors (jsdom) | 0 errors | yes |
| Every slider, select and checkbox has a label | yes | yes |
| Touch targets at least 44 px | sliders, buttons, tabs, selects | yes |
| Body text contrast ≥ 4.5:1, light and dark | lowest 6.3:1 | yes |
| Pass/fail text contrast ≥ 4.5:1 | 5.2 to 6.8:1 (was 3.6:1, fixed) | yes |
| Keyboard focus visible; reduced motion respected | yes | yes |
| Page language set (en-GB); charts have text labels for screen readers | yes | yes |

Not measured: the page has not been opened on a real phone or in a real desktop browser at
different widths (the cloud browser cannot open the published page). That is listed under G.

## E. Learning pack (6 checks)

* All 16 LEARN guides have the seven sections (before you start, key idea, worked example,
  practice, common mistakes, oral questions, independent exercise) and a memo. Fixed: one
  guide's section name.
* All 48 memo answers recomputed by hand this round: 48 / 48 correct.
* All 16 worked examples recomputed: 16 / 16 correct.
* Diagnostic test and mastery tracker present (`learn/`).
* Curriculum map links each project to first- to third-year courses (`docs/CURRICULUM_MAP.md`).
* Memos show marks per step, in the IEB style the guides follow.

Clarity itself is a judgement; no student has used the guides yet.

## F. Project documentation (5 checks)

* Every README states its question, how to run it, results, validation, figures, limits and
  what it could become: 16 / 16 (`tools/check_docs.py`). Fixed: 13 READMEs were missing at
  least one of Validation, Figures, Limits or Could become.
* Every README's validation counts are generated from its results file, not typed by hand.
* Every project says "simulation only" and names its assumed data.
* `VALIDATION.md` states plainly that no project has empirical validation.
* Out-of-date text removed (project 03 still said "add a boost converter", which project 11 now does).

## G. Real-world evidence (0 of 4: under 85 %)

| Check | Status | Why it fails | What would fix it |
|---|---|---|---|
| Any project compared with measured data | 0 / 16 | PVGIS, NASA POWER and Eskom portals are blocked from this environment | Download a PVGIS file on your laptop; `solar/measured.py` already reads it |
| Any design built and measured on hardware | 0 | Out of scope: the lab is computational only, by your own rule | A supervised university lab, later |
| Tests run on GitHub's CI | not yet | The private repository does not exist yet | Create the empty private repo `ee-sim-lab`; the workflow is ready |
| Web lab checked on a real phone and desktop browser | not yet | The cloud browser cannot open claude.ai pages | Open the page on your phone and laptop and look at each module |

These are honest gaps, not polish problems. The lab's numbers are correct for the models it
states; nothing here shows how closely those models match real equipment.

## What this scorecard does not claim

This is educational software, not a certified engineering tool. No result here is a
professional engineering assessment, and simulated savings are not guaranteed real-world
savings.
