# E3 Report: First Gradient-Free Weight Edits

**Result: negative under the pre-registered gate. 0 of 12 candidates passed, so none went to AirSim.**
Pre-registration: `experiments/E3_wsp/preregistration.json` (written before any candidate existed). Raw data: `experiments/E3_wsp/holdout_outcomes.csv`. Gate output: `experiments/E3_wsp/e3_gate_results.json`. Registry: `experiments/E3_wsp/registry.json`.

## Setup

- **Parent:** `runs/ppo_avoid_dr/final.zip` (sha256 `844eb30a…`, unchanged).
- **12 candidates:** layer-2 units 59, 31, 83 and 48 were selected from the Phase 2 dev-seed screen. Each was edited by zeroing (a) both `action_net` weights of its column, (b) the forward-row weight only, or (c) the yaw-row weight only. That's 1–2 parameters per candidate, 0.005–0.009% of the actor.
- **20 random controls:** the same edit type as (a), on random other layer-2 units.
- **Evaluation:** 200 **holdout** episodes per cell (seeds 10000–10199), paired with the parent seed by seed, tested with exact McNemar tests.
  - Target cells: `airsim_dyn` single, slalom, gap_narrow, level 3 and level 4.
  - Regression cells: 8 other `airsim_dyn` cells and 13 training-dynamics cells.

## Results (target = pooled `airsim_dyn` target cells, parent 36.4%)

| ID | Edit | Target | Δ pp | G1 improves | G2 beats all random | G3 no train regression | G4 no other-dyn regression |
|---|---|---|---|---|---|---|---|
| PT-007 | u83 both rows | 47.4% | +11.0 | Y | Y | – (train cluster -19) | – (offset2 -16) |
| PT-004 | u31 both rows | 45.7% | +9.3 | Y | Y | Y | – (offset1 -8, offset2 -16) |
| PT-001 | u59 both rows | 44.7% | +8.3 | Y | Y | – (train cluster -20) | – (offset2 -9) |
| PT-010 | u48 both rows | 43.3% | +6.9 | Y | Y | Y | – (offset2 -10, level0 -5) |
| PT-002 | u59 forward | 41.2% | +4.8 | Y | – | – | Y |
| PT-008 | u83 forward | 40.4% | +4.0 | Y | – | – | Y |
| PT-011 | u48 forward | 40.1% | +3.7 | Y | – | Y | Y |
| PT-005 | u31 forward | 39.8% | +3.4 | – | – | Y | Y |
| PT-003, 006, 009, 012 | yaw only | 37.9–40.0% | +1.5 to +3.6 | – | – | Y | – (offset1/2 down 10–24) |

**Random 2-weight controls:** Δ target from **-14.0 to +5.7 pp** (mean -2.2).

## Findings

1. **A 2-parameter gradient-free edit can shift behaviour substantially and reproducibly on held-out seeds.**
   - The four hypothesis-driven whole-column edits gave +6.9 to +11.0 pp, all above every random control (max +5.7).
   - On single, the gain was +20 to +32 pp.
   - So the Phase 2 unit selection carries real signal beyond chance.
2. **Each of those edits also caused a significant regression elsewhere.**
   - Goal orbiting got worse on offset1 and offset2 (down to -24 pp), and/or synthetic cluster under training dynamics got worse (down to -20 pp).
   - The edits trade one failure mode for another.
3. **The effect splits by output row.**
   - **Forward row:** earlier braking. Small and mostly clean gains (+3.4 to +4.8), but **not distinguishable from random edits** (G2 fails). PT-011 passed G1, G3 and G4 and failed only G2.
   - **Yaw row:** carries most of the single-pillar gain, but it's also what drives the goal-orbit regressions.
4. **gap_narrow stayed at 0%** for every candidate, and no edit helped cluster under AirSim-like dynamics. This is consistent with DX-001 H3: these need more than single-unit speed modulation.
5. **A random 2-weight edit can be quite harmful** (-14 pp). Editing without evidence is risky, which supports the gate design.

## What this does NOT show

- Nothing about real AirSim: no candidate reached E3c.
- The `airsim_dyn` tier underestimates goal orbiting (Phase 2). The orbit regressions seen here may be **larger** in AirSim.

## Suggested next experiments (each needs its own pre-registration)

- **E4, combined forward-row edits:** forward-only edits are clean but small, and combining them (for example u59 + u83 + u48 forward rows, 3 parameters) may add up past the random-edit envelope. Also try graded scaling (0.5, 0.25) instead of zeroing.
- **E4b, yaw-row edits gated on goal distance:** not possible as a pure weight edit at the output layer. It needs units that encode goal proximity (DX-002), and therefore AirSim traces with the new observation logging.
- **Controls still missing from the plan:** a short PPO fine-tune under `airsim_dyn`, and the Hybrid V2.2 controller, on the same holdout cells.
