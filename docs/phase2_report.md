# Phase 2 Report: Behaviour Diagnosis

**Date:** 2026-11-04 · **Checkpoint:** `runs/ppo_avoid_dr/final.zip` (sha256 `844eb30a…`, unchanged) · **No weights edited.**

Interventions in this phase are runtime forward hooks on an in-memory model, evaluated on **dev seeds only**. Nothing here is a final performance claim.

---

## 1. What was built

| Module | Purpose |
|---|---|
| `wsp/evaluation/airsim_like_env.py` | AirSim-fitted vehicle dynamics for the fast tier (`--conditions airsim_dyn`) |
| `wsp/diagnostics/trajectory_analyzer.py` | loads synthetic `.npz` recordings and AirSim experiment directories into one per-step format |
| `wsp/diagnostics/failure_classifier.py` | rule-based classes: success, collision_late_turn, collision_slow, goal_orbit, timeout_other, sim_fault |
| `wsp/diagnostics/policy_diagnostics.py` | speed profile, matched-clearance activations, per-unit ablation screen, ablation rollouts |
| `ppo_flight_recorder.py` + `airsim_transfer_eval.py` | **logging-only change:** `obs_00..obs_38` (the exact policy input) are now recorded every step. Backups are in `experiments/backups/*.pre_phase2` |
| `wsp/evaluation/airsim_eval.py` | lock file (single simulator driver), timeouts, sim-fault exclusion |
| `tests/test_wsp_phase2.py` | 7 integrity tests, all passing |

## 2. AirSim dynamics, measured

The model was fitted to 9,812 clean closed-loop steps from the E0 AirSim flight logs (`flight_20261104*`), plus the existing open-loop `sysid_results/sysid.csv`.

| Quantity | Training model | AirSim | Evidence |
|---|---|---|---|
| Control period | 0.1 s | 0.31 s median (0.22–0.37) | flight-log timestamps |
| Yaw response | τ 0.3 s, no delay | τ 0.3 s **plus a 1-control-step delay** | yaw RMSE 0.181 → 0.048 rad/step |
| Velocity | always along heading, τ 0.3 s | **world-frame vector lag, τ ≈ 1.1 s** (momentum, sideslip) | velocity RMSE 0.958 → 0.152 m/s. Sysid speed step: 63% after 1.2 s |
| Collision envelope | 0.3 m (DR 0.5 m) | **0.76–0.81 m** from the pillar surface | trajectory position at the collision step |

Caveat: the `airsim_dyn` parameters were fitted on E0 telemetry. Its agreement with the E0 outcomes is therefore partly in-sample.

## 3. Does the synthetic `airsim_dyn` reproduce AirSim?

Dev seeds, 200 episodes per cell, compared with the AirSim E0 results (20 episodes per scenario):

| Layout | AirSim success / main failure | `airsim_dyn` | `train` |
|---|---|---|---|
| single | 0% / late-turn collision | 6% / late-turn collision (124), orbit (50) | 100% |
| gap_narrow | 20% / late-turn collision (right pillar) | 0% / late-turn collision | 100% |
| cluster | 0% / collision | 0% / collision | 56.5% |
| slalom | 10% / late-turn collision | 61.5% / late-turn collision | 100% |
| gap_wide | 90% / orbit | 97% / orbit | 100% |
| offset1 | 0% / goal orbit | 82.5% / goal orbit (17.5%) | 100% |
| offset2 | 5% / goal orbit | 88% / goal orbit (12%) | 100% |
| arena level 4 (random) | — | **47.5%** | 97.5% |
| cluster_rand (unseen) | — | **6.5%** | 88% |

**Verdict:**
- `airsim_dyn` reproduces the **collision** failure mode and its ranking across layouts.
- It reproduces the goal-orbit **mechanism** (same commands near the goal: a0 ≈ +1.0, a1 ≈ -0.7) but **underestimates how often it happens**. The model circles at 2.1 m/s against 2.4 m/s in AirSim, so its circle is tighter and sometimes falls inside the 0.8 m success radius.
- `airsim_dyn` is a valid fast screen for collision repairs. Orbit repairs still need AirSim confirmation.
- The policy is broadly brittle to the vehicle dynamics: level-4 success falls from 97.5% to 47.5%. This is a deployment gap that WSP may compensate for; it is not a defect learned in the training environment.

## 4. Failure classes (`experiments/E2_diagnostics/failure_classes.csv`)

- **collision_late_turn** dominates everywhere. In AirSim it accounts for all collisions in single, gap_narrow and slalom, and 14/20 in cluster. It's also the main failure under `airsim_dyn`, and 70/87 cluster collisions even under training dynamics.
- **goal_orbit:** AirSim offset1 17/17 valid, offset2 19/20, gap_wide 2/20, and the same layouts under `airsim_dyn`.

## 5. Mechanism (`experiments/E2_diagnostics/policy_diagnostics.json`)

**Speed profile.** Mean commanded a0 by minimum depth, under training dynamics:

| Depth (m) | 6–8 | 4–6 | 3–4 | 2.5–3 | 2–2.5 | 1.5–2 | 1–1.5 | 0–1 |
|---|---|---|---|---|---|---|---|---|
| a0 | +0.91 | +0.83 | +0.75 | +0.56 | +0.28 | +0.33 | +0.04 | -0.31 |

- The policy *does* slow down near obstacles. Its schedule suits a vehicle that stops in about 0.3 s.
- With AirSim's τ ≈ 1.1 s, stopping from 2.5 m/s takes about 2.7 m, so braking that begins at about 2 m is too late. *(Measured fact plus a simple kinematic argument.)*
- **Near the goal the policy does not slow at all** (a0 ≈ +1.0 within 3 m). That is the orbit mechanism.

**Matched clearance (1.0–2.5 m).**
- Under `airsim_dyn`, crash and success episodes command almost the same speed (a0 +0.14 vs +0.01). The crash comes from carried momentum, not a different decision.
- Under training dynamics, crash episodes are already braking hard (-0.84 vs +0.75). Those are "boxed-in" situations, a different failure (relevant for the synthetic cluster target).

**Single-unit ablations.** Dev seeds, 100 episodes per cell, success rate:

| Intervention | dyn single | dyn level 4 | dyn cluster | dyn cluster_rand | train level 4 | train cluster |
|---|---|---|---|---|---|---|
| baseline | 6% | 47% | 0% | 8% | 97% | 52% |
| L2 unit 59 = 0 | 33% | 50% | 0% | 10% | 97% | 54% |
| L2 unit 83 = 0 | 33% | 52% | 0% | 10% | 97% | 44% |
| L2 unit 48 = 0 | 28% | 50% | 0% | 7% | 97% | 59% |
| L2 unit 31 = 0 | 37% | 50% | 0% | 11% | 97% | 60% |
| L2 unit 72 = 0 | 6% | 51% | 0% | 5% | 98% | 67% |
| L1 unit 5 = 0 | 7% | 50% | 0% | 9% | 96% | 47% |

- Silencing one of four layer-2 units raises `airsim_dyn` single from 6% to 28–37%. That's outside the 95% intervals (about 3–13% against 19–47%), with **no regression on train level 4**.
- Zeroing a layer-2 unit is mathematically identical to zeroing its **2 outgoing `action_net` weights** (verified in `tests/test_wsp_phase2.py`).
- No single unit fixes cluster or the broad level-4 dynamics gap (+3–5 points, within noise at n = 100).
- Train cluster varies from 44% to 67% across interventions. With n = 100, the 95% interval is about ±10 points, so only unit 72 (67%) is suggestive.

**Interpretation (hypotheses, not findings):**
- **H2:** a small set of layer-2 units drives forward speed in the 1–2.5 m clearance band. Reducing their contribution makes the policy brake earlier, which helps under slow dynamics, and its effect on fast-dynamics behaviour is small. *Would falsify:* no improvement on holdout seeds or in AirSim single.
- **H3:** cluster failures need more than speed modulation (route choice, being boxed in). A single-unit change won't fix them. Multi-unit or direction-level edits would be needed.

## 6. Limits of this phase

- All interventions were selected **and** evaluated on dev seeds, so effect sizes are optimistic.
- `airsim_dyn` underestimates goal orbiting.
- The AirSim observation logging is implemented and unit-tested at the CSV level, but **not yet exercised in a live AirSim run**.
- The existing E0 AirSim data has no observation vectors.
- Hidden units are probably polysemantic. "Unit 59 = speed-near-obstacle" is a shorthand, not a claim about the unit's full function.

## 7. Recommended next step (Phase 3/4, needs approval)

1. **Phase 3, read-only:** Claude Code writes `DX-001` (late-turn collision under AirSim dynamics) and `DX-002` (goal orbit) against `diagnostic_schema.py`, citing this evidence.
2. **Phase 4, E3:** implement `patch_validator` and `weight_editor`. The first candidate is the 2-parameter edit (scale or zero `action_net.weight[:, u]` for u ∈ {59, 31, 83}). Evaluate it on **holdout** seeds in `airsim_dyn` and `train`, then in AirSim (20 episodes × 7 scenarios, held to the same acceptance rule).

   Include the controls from the plan:
   - random 2-weight edits of the same magnitude;
   - the existing Hybrid V2.2 controller;
   - a short PPO fine-tune under `airsim_dyn`.
