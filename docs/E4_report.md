# E4 Report: Combined and Graded Gradient-Free Edits of `action_net`

**Result: negative under the pre-registered gate. 0 of 6 candidates passed, so none went to AirSim.**
All six fail **G3** (no regression under training dynamics), mainly on `cluster` / `cluster_rand`.
Pre-registration: `experiments/E4_wsp/preregistration.json` (written before any E4 candidate existed). Raw data: `experiments/E4_wsp/test2_outcomes.csv` (382 cells × 200 seeds). Gate output: `experiments/E4_wsp/e4_gate_results.json`. Registry: `experiments/E4_wsp/registry.json`. Patches: `experiments/E4_wsp/patches/`. Log: `experiments/E4_wsp/e4_run.log`.

## Setup

- **Parent:** `runs/ppo_avoid_dr/final.zip`. Its sha256 `844eb30a…` was verified unchanged after the run.
- **Split:** **test2** (seeds 20000–20199), never used before. The E4 design was chosen after seeing the E3 holdout results, so the holdout split could not be reused.
- **Candidates:** layer-2 units {59, 83, 48, 31}, which came from the Phase 2 dev-seed screen. The edit is to the `action_net` weights only, 3–8 parameters, at most 0.04% of the actor.
- **Random controls:** 20 per family, evaluated on the target cells only.
  - Family A: 4 random units, forward row ×0.
  - Family B: 4 random units, both rows ×0.5.
- **Statistics:** paired exact McNemar tests against the parent on identical seeds. G1 uses a Bonferroni threshold of 0.01/6.

## Results

Target = pooled `airsim_dyn` single, slalom, gap_narrow, level3 and level4 (n = 1000). The parent scores **35.7%** on it.

| ID | Edit | Params | Target | Δ pp | p | Train Δ pooled | G1 | G2 | G3 | G4 | Significant regressions (p < 0.05) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PT-201 | fwd ×0, 4 units | 4 | 65.7% | **+30.0** | 1e-66 | -9.6 | Y | Y | – | – | train cluster -70, train cluster_rand -50, dyn cluster_rand -6 |
| PT-203 | fwd ×(-0.5), 4 units | 4 | 66.1% | +30.4 | 1e-50 | -15.8 | Y | Y | – | – | train cluster -70, cluster_rand -85, level4 -18, slalom -18, level2 -6, level3 -4; dyn cluster_rand -8 |
| PT-204 | fwd ×0, 3 units | 3 | 61.9% | +26.2 | 1e-55 | -8.3 | Y | Y | – | Y | train cluster -68, cluster_rand -36 |
| PT-205 | both ×0.5, 4 units | 8 | 52.9% | +17.2 | 3e-24 | -5.4 | Y | Y | – | – | train cluster -61, cluster_rand -8; dyn offset2 -19, level0 -10, level1 -10, cluster_rand -4 |
| PT-202 | fwd ×0.5, 4 units | 4 | 49.3% | +13.6 | 9e-22 | -4.0 | Y | Y | – | Y | train cluster -44, cluster_rand -8 |
| PT-206 | both ×0.5, u83+u31 | 4 | 43.9% | +8.2 | 3e-9 | -1.6 | Y | – | – | – | train cluster -19; dyn offset2 -8, level0 -6 |

**Random controls (Δ target pp):**
- **Family A (fwd ×0):** min -2.2, mean +0.4, max **+3.7**.
- **Family B (both ×0.5):** min -11.5, mean +0.5, max **+12.5**. The maximum is PT-325, units [100, 119, 89, 103], with p = 5e-14.

## Findings

1. **The diagnosed units carry a real, specific speed pathway.**
   - Zeroing 4 forward-row weights (PT-201) raises pooled target success by +30 pp on a fresh split. That's 8× the best of 20 size-matched random edits (+3.7).
   - On `single`, success goes from 4% to 93%.
   - Five of six candidates pass both G1 and G2.
2. **The same weights are needed for clutter under the training dynamics.**
   - Every candidate regresses train-dynamics `cluster`, by -19 to -70 pp.
   - Graded scaling moves the trade-off along a line and does not remove it. Going from ×0.5 to ×0 roughly doubles both the gain and the damage.
   - The sign flip (PT-203) gives no extra target gain and causes the widest damage.
3. **Yaw-row edits again drive goal-orbit regressions** (PT-205: offset2 -19), as in E3. Forward-row-only edits leave the other `airsim_dyn` cells mostly intact; PT-202 and PT-204 pass G4.
4. **Random edits are not harmless, and not always useless.**
   - One random family-B edit gained +12.5 pp, and another lost -11.5 pp.
   - Whole-column 4-unit edits have a wide null distribution. This is why G2 compares against size-matched random edits rather than against zero.
   - PT-206 (+8.2) is not distinguishable from random.
5. **`gap_narrow` stays essentially unsolved**, consistent with DX-001 H3.

## Interpretation

Units 59, 83, 48 and 31 do two jobs:
- they push forward speed up at medium obstacle range, which is what fails under AirSim-like momentum;
- they enable the fast, tight manoeuvring that `cluster` needs under the dynamics the policy was trained on.

An output-layer edit can't separate these, because it applies in every state. Any fix that keeps clutter performance must make the change depend on the situation. That means editing upstream weights (layer 1, or the inputs to these units) so they respond differently in single-obstacle and clutter states, or using a non-WSP method.

The gate was not relaxed after seeing these results. Accepting PT-201 would require deciding, after the fact, that train-dynamics clutter performance doesn't matter.

## What this does NOT show

- Nothing about real AirSim: no candidate reached the AirSim confirmation stage.
- `airsim_dyn` underestimates goal orbiting (Phase 2), so the orbit regressions could be larger in AirSim.

## Suggested next experiments (each needs its own pre-registration)

- **E5a (analysis, read-only):** characterise what drives units 59, 83, 48 and 31 in `single` states versus `cluster` states. Use input attribution over layer-1 and the observation groups (ray sectors, speed, previous action). The goal is a context-dependent edit upstream.
- **E5b (control):** a short PPO fine-tune under `airsim_dyn`, evaluated on the same test2 cells. This shows whether conventional training escapes the same trade-off.
- **Still open:** the Hybrid V2.2 control, and AirSim observation traces for DX-002 (goal orbit).
