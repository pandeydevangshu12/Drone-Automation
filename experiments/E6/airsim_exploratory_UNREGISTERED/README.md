# UNREGISTERED exploratory AirSim run: PT-601 (not confirmation evidence)

- **When and why:** 2026-11-04, at the user's explicit request, before the E6 pre-registration was frozen and before the synthetic gate (which the protocol requires first).
- **What:** Blocks 1.8.1, `wsp.evaluation.airsim_eval --model checkpoints/candidates/PT-601.zip --episodes 5`, one process (lock checked), no sim faults.
- **Do not pool** these episodes with any later AirSim confirmation. Do not cite them as evidence of improvement.

| Scenario | PT-601 (n = 5) | E0 parent (n = 20) | PT-601 failure pattern |
|---|---|---|---|
| single | 0% (1 collision, 4 timeouts) | 0% (100% collision) | gets past the pillar, then circles the goal (path 110–125 m on a 12 m course, ends 2–4 m from goal) |
| gap_narrow | 20% | 20% | collisions |
| slalom | 60% | 10% | 2 collisions |
| gap_wide | 100% | 90% | – |
| offset1 | 0% (all timeouts) | 0% (orbit) | goal orbit |
| offset2 | 0% (all timeouts) | 5% | goal orbit |
| cluster | 0% (2 collisions, 3 timeouts) | 0% | the timeouts **froze** about 3 m from start (path 3.3–3.5 m, 11.6 m from goal) |

- **Pooled targets** (single + gap_narrow + slalom): 4/15 (27%) vs E0 6/60 (10%). One-sided Fisher p = 0.105, so not significant at n = 5, and exploratory anyway.
