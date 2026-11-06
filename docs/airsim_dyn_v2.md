# airsim_dyn v2: Yaw-Rate Ceiling for the Synthetic Screening Tier

**Why:** v1 predicted that PT-601 would succeed on `single` 68% of the time. AirSim gave 0/5, because the drone circled the goal. v1 turns faster than AirSim, so its circles sometimes land inside the 0.8 m success radius.

**Evidence** (`wsp/diagnostics/goal_orbit.py` → `experiments/E7_goal/dx002_quant.json`):
- The achieved yaw rate follows the *previous* command (coefficient 0.97–1.00). This was fitted independently on the E0 and PT-601 logs, and confirms v1's one-step delay.
- **Near the goal**, AirSim achieves 1.01–1.09 rad/s against 1.41–1.50 rad/s commanded.
  - Orbit radius: 1.5–1.7 m in AirSim vs 1.3–1.5 m in v1.
- **For maximum commands** (≥ 1.25 rad/s), AirSim achieves 1.17 rad/s, and 1.02 rad/s above 2 m/s.

**Change** (`wsp/evaluation/airsim_like_env.py`): an optional `yaw_cap` clips the commanded yaw rate. `AIRSIM_DYN` (v1) has no cap, and a replay of 30 E4 test2 episodes was bit-identical. The new condition is `airsim_dyn2` in `wsp/evaluation/synthetic_eval.py`.

## Calibration (in-sample: E0 AirSim, parent only, 100 dev episodes per layout)
Rule, fixed before running: argmin over the grid {none, 1.3, 1.2, 1.1, 1.0, 0.9} of Σ |Δsuccess| + |Δcollision| + |Δtimeout| over the 7 layouts. Code: `wsp/evaluation/calibrate_dyn2.py`. Output: `experiments/E7_goal/dyn2_calibration.json`.

| cap (rad/s) | none (v1) | 1.3 | 1.2 | 1.1 | 1.0 | **0.9** |
|---|---|---|---|---|---|---|
| mismatch | 5.42 | 2.60 | 2.16 | 2.28 | 2.06 | **1.96** |

**Chosen: 0.9 rad/s.** It sits at the edge of the grid. Mismatch is almost flat between 0.9 and 1.2, and the direct telemetry shows about 1.0–1.17. So treat the cap as "about 1 rad/s", not a precise value.

Per-layout outcomes, written as success / collision / timeout:

| Layout | E0 AirSim | v1 | v2 (cap 0.9) |
|---|---|---|---|
| single | 0 / 100 / 0 | 6 / 70 / 24 | 0 / 76 / 24 |
| offset1 | 0 / 0 / 100 | 82 / 0 / 18 | 0 / 0 / 100 |
| offset2 | 5 / 0 / 95 | 87 / 0 / 13 | 39 / 0 / 61 |
| gap_wide | 90 / 0 / 10 | 98 / 0 / 2 | 93 / 5 / 2 |
| gap_narrow | 20 / 80 / 0 | 0 / 100 / 0 | 0 / 100 / 0 |
| slalom | 10 / 90 / 0 | 59 / 41 / 0 | 22 / 78 / 0 |
| cluster | 0 / 100 / 0 | 0 / 100 / 0 | 0 / 100 / 0 |

## Out-of-sample check: PT-601 (AirSim side is the unregistered n = 5 run)

| Layout | AirSim | v1 | v2 |
|---|---|---|---|
| single | 0 / 20 / 80 | **68** / 4 / 28 | 0 / 10 / 90 |
| offset1 | 0 / 0 / 100 | 100 / 0 / 0 | 0 / 0 / 100 |
| offset2 | 0 / 0 / 100 | 100 / 0 / 0 | 40 / 0 / 60 |
| slalom | 60 / 40 / 0 | 92 / 8 / 0 | 87 / 13 / 0 |
| cluster | 0 / 40 / 60 (freeze) | 0 / 95 / 5 | 0 / 100 / 0 |

Total mismatch: v1 7.56, v2 3.28.

## Known remaining gaps
- offset2 orbiting is still under-predicted (39–40% success vs 0–5%).
- The cluster freeze is not reproduced.
- gap_narrow is slightly pessimistic.
- slalom is optimistic for PT-601.

**Conclusion:** v2 is a much better screen for goal orbits. It is still a screen; AirSim remains the confirmation tier.
