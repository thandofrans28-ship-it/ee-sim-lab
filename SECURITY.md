# Security & Safety Policy

## Engineering Safety Disclaimer

**EE Sim Lab is strictly an educational and research simulation toolkit.**
It does not provide installation instructions, protection relay settings, or safety clearances for energized electrical equipment, grid-tied inverters, or high-voltage circuits. Never use simulation outputs alone to commission or modify real electrical hardware without qualified engineering sign-off and applicable local standards (e.g., SANS 10142-1, NRS 048, NRS 097-2-1).

## Security Scope

EE Sim Lab runs entirely locally in the browser (no external network requests, no telemetry, no analytics) and in zero-dependency Python 3.10+.

## Reporting a Vulnerability

If you discover a security issue (for example, DOM injection via URL hash parameters in `lab.js` or unsafe file handling in Python tooling):

1. **Do not** open a public issue with exploit details.
2. Report privately via GitHub Security Advisories on this repository, including:
   - Affected file(s) and commit hash
   - Minimal reproduction steps
   - Expected vs. actual behaviour
3. We aim to acknowledge reports within 7 days and publish a verified fix with a regression test.
