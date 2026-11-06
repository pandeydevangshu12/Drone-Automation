# E7 Status: Goal-Orbit Fix (DX-002). Dev-Seed Design Phase, Nothing Confirmatory Yet

Plan: `C:\Users\DEVANGSHU\.claude\plans\pasted-content-id-0b1d-master-compressed-hippo.md` (approved).
All numbers below come from **dev seeds** and are not evidence for any claim. test3 is still untouched.

## Step 1: DX-002 quantified
Code: `wsp/diagnostics/goal_orbit.py`. Output: `experiments/E7_goal/dx002_quant.json`, `experiments/E7_goal/DX-002.json`.
- **AirSim near the goal:** the parent's raw a0 has a median of 2.9 (p10 2.5), far above the +1 clip, so the policy never slows down.
- **Yaw:** AirSim achieves about 1.0–1.1 rad/s of yaw near the goal.
- **Result:** the orbit radius is 1.5–1.7 m, larger than the 0.8 m capture radius.

## Step 2: airsim_dyn v2
See `docs/airsim_dyn_v2.md`.
- **Change:** a yaw ceiling of 0.9 rad/s.
- **Fit to E0 AirSim:** mismatch 5.42 → 1.96.
- **Out-of-sample check on PT-601's AirSim run:** mismatch 7.56 → 3.28. For single, v2 predicts 0/10/90 against AirSim's 0/20/80; v1 predicted 68% success.

## Step 3: goal-brake circuits (LLM proposals in `experiments/E7_goal/llm_proposal_PT-60x.json`)

| ID | Construction (on top of) | Dev result | Status |
|---|---|---|---|
| PT-602 | goal-proximity brake, c 3.4, d0 3.5 m (PT-601), 424 edits | dyn2 orbits fixed (single 67%, offset1 88%, offset2 100%), but **stalls under training dynamics** (single 100% timeout: stops 0.95 m from goal) | rejected on dev |
| PT-603 | AND with PT-601's soft speed unit (PT-602), 2 edits | stall gone, **orbit fix lost**. The truth table wrongly assumed saturated inputs; the real gate was only ~0.15 during orbits | rejected on dev |
| **PT-604** | sharp AND(d < ~3.3 m, v > 0.5 m/s): steeper u42 + new speed unit u73 (PT-602), 297 edits | see below | **lead candidate** |

**PT-604 structure** (`experiments/E7_goal/structure_validation_PT-604.json`):
- 888 unique actor entries changed vs the original, 4.06% of the actor.
- Changes match the union of the chain PT-601 → PT-602 → PT-604 exactly.
- Critic and log_std are bit-identical, and the round-trip is exact.
- a1 drift: p99 0.008.

**PT-604 dev rollouts** (60 episodes; success / collision / timeout; parent row from `experiments/E7_goal/circuit_validation_PT-602.json` runs):

| Cell | Parent | PT-601 | PT-604 |
|---|---|---|---|
| dyn2 single | 0/70/30 | 0/8/92 | 92/8/0 |
| dyn2 offset1 | 0/0/100 | 0/0/100 | 100/0/0 |
| dyn2 offset2 | 37/0/63 | 37/0/63 | 100/0/0 |
| dyn2 slalom | 23/77/0 | 88/12/0 | 93/7/0 |
| dyn2 gap_wide | 90/8/2 | 90/5/5 | 95/5/0 |
| dyn2 level4 | 40/60/0 | 48/52/0 | 63/37/0 |
| dyn2 cluster | 0/100/0 | 0/100/0 | 0/100/0 |
| train single | 100 | 100 | 100 |
| train offset1 | 100 | 100 | 100 |
| train cluster | 47/53/0 | 62/25/13 | **38/35/27** |
| train cluster_rand | 88/10/2 | 78/13/8 | 83/8/8 |
| train level4 | 97/2/2 | 92/7/2 | 95/2/3 |

## Honest caveats
- **Three design iterations happened on dev seeds** (PT-602 → PT-603 → PT-604). Selection bias is likely, so only test3 and fresh AirSim episodes can confirm anything.
- **Training-dynamics cluster** drops 47 → 38% (-9 pp, n = 60), so a G3 failure on test3 is plausible.
- **cluster under AirSim-like dynamics** is unsolved (0% for every arm). It needs its own diagnosis.
- **airsim_dyn2** was fitted on E0. Its out-of-sample check rests on an n = 5 exploratory AirSim run.

## Next (needs user approval)
- Freeze a pre-registration for test3 (seeds 30000+) with candidates PT-601 and PT-604, Bonferroni over 2.
  - Target tier: airsim_dyn2, with target cells single, slalom, gap_narrow, offset1, offset2, level3 and level4.
  - G1–G4 as before.
  - Random-feature and random-neuron controls built for the goal circuit as well.
- Only after a PASS: AirSim confirmation with 20 new episodes × 7 scenarios.
