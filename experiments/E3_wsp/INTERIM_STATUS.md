# E3 interim status (2026-11-04) -- SUPERSEDED by docs/E3_report.md

The holdout evaluation was stopped by Claude Code because system memory was low. This was not a code failure.

**Complete:** parent + PT-001..PT-012 on all 26 preregistered cells (200 holdout episodes each).

**Incomplete:** random controls PT-101..PT-120. 4 of 20 are fully evaluated (target Δpp: -4.5, -1.4, +1.9, -3.0).

G2 (beats all 20 random controls) therefore cannot be decided yet. No registry status has been changed.

**Interim gate** (G1 / G3 / G4 only). Only **PT-011** (unit 48, forward row only, 1 parameter) passes all three:
- target pooled: 36.4% → 40.1% (+3.7 pp, p = 5.7e-4)
- train pooled: -1.0 pp
- no significant regressions

**Pattern:**
- Whole-column edits (both rows) give the largest target gains (+7 to +11 pp; single +20 to +32 pp). They also regress orbit-prone layouts (offset1/2, up to -24 pp) and/or train cluster (up to -20 pp).
- Yaw-row-only edits drive most of the single-pillar gain, but worsen goal orbiting.
- Forward-row-only edits are smaller (+3.4 to +4.8 pp, mainly slalom and level 3/4) and cleaner.
- gap_narrow stays at 0% for every candidate.

**To finish:** rerun `python -m wsp.orchestration.e3_run --workers 2`. It resumes and only evaluates the missing random-control cells (~79 cells).
