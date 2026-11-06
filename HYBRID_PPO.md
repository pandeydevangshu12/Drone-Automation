# Hybrid PPO Autonomous Navigation

## Implementation

`hybrid_controller.py` is a stateful, command-free V2 controller. It accepts the
PPO action, 32 depth rays, and a vehicle-state dictionary, and returns a
proposed action plus mode/timing diagnostics. It never owns an AirSim client
and cannot send commands by itself.

The evaluator supports:

- `NORMAL`: the PPO action is preserved.
- `CAUTION`: forward speed is limited linearly as the closest forward-corridor
  depth approaches the emergency distance.
- `AVOIDANCE`: forward speed is reduced and a committed yaw adjustment is
  applied toward a safe side.
- `EMERGENCY`: forward speed is stopped; a safe committed turn is retained
  when one exists.
- `RECOVERY`: goal-directed PPO control resumes after clearance recovery.

`HybridV22Controller` adds collision-driven adaptive probing. It stops (or
nearly stops), probes one small left/right yaw, compares the next forward
clearance with the pre-probe frame, and commits only when clearance improves.
It tries the opposite side at most once by default; if both sides fail it
remains stopped in bounded recovery. Collision feedback resets probe state,
records context, blocks the failed direction, and requires fresh depth before
another maneuver.

V2.2 also applies a configurable terminal approach controller: it begins
slowing before the goal, caps speed by heading alignment, slews yaw toward the
goal, and stops inside the existing `GOAL_R` tolerance. Recovery timeout causes
a fresh depth-based reassessment rather than indefinite hovering.

The yaw action is changed only in AVOIDANCE/EMERGENCY when a safe side is
available. Forward speed is never increased above the PPO command, and reverse
flight is not commanded.

## Modes and defaults

| Setting | Default |
|---|---:|
| Safety distance | 2.0 m |
| Emergency distance | 0.8 m |
| Emergency recovery distance | 1.2 m |
| Normal recovery distance | 2.5 m |
| Front obstacle threshold | 2.0 m |
| Caution speed limit | 1.5 m/s |
| Avoidance speed | 0.8 m/s |
| Minimum side clearance | 1.2 m |
| Avoidance yaw magnitude | 0.55 normalized action |
| Direction commitment | 1.0 s |
| Stuck window | 8 steps |
| Recovery timeout | 4.0 s |
| Probe trigger distance | 4.0 m in the AirSim evaluator |
| Goal slowdown distance | 5.0 m |
| Goal stop distance | 0.85 m |
| Emergency forward speed | 0 m/s |
| Depth corridor | rays 0 through 31 |

Ray 0 is treated as the right side and ray 31 as the left side, matching the
existing AirSim depth convention. The corridor deliberately includes the
right-side rays because the observed collision involved an obstacle on that
side.

Hysteresis keeps EMERGENCY active until the minimum depth exceeds 1.2 m, and
keeps hazard modes active until the recovery distance is exceeded. Direction
commitment prevents rapid left/right oscillation. Stuck detection reassesses
direction with a maximum of three recovery attempts and then records a bounded
recovery timeout.

## Running evaluation

Default behavior is unchanged: no hybrid controller is created.

Shadow mode calculates and records the proposal while sending the original
PPO action to AirSim:

```powershell
.\venv\Scripts\python.exe .\airsim_transfer_eval.py `
  --model runs\ppo_avoid_dr\final.zip `
  --record-flight --hybrid-shadow
```

`--hybrid-control` is a separate explicit simulation-only opt-in. It sends the
hybrid proposal to the AirSim simulator, not to physical hardware. The two
flags are mutually exclusive. Do not use `--hybrid-control` with a hardware
vehicle or a hardware-connected API endpoint.

V2.2 is selected explicitly for simulation evaluation:

```powershell
.\venv\Scripts\python.exe .\airsim_transfer_eval.py `
  --model runs\ppo_avoid_dr\final.zip `
  --hybrid-control --hybrid-version v2.2
```

## Logging

Flight recordings remain unique under
`airsim_results/ppo_flight_logs/flight_<timestamp>_<id>/`. The CSV includes PPO
action, proposed action, actual command action, controller mode, intervention
reason, minimum depth, mode elapsed time, and cumulative time in each mode.
`safety_events.csv` contains one row per hybrid/safety evaluation step,
including every intervention.
V2.2 rows additionally include probe direction/yaw, before/after clearance,
improvement, attempts, accepted/rejected probe event, collision event,
recovery event, and final controller mode.

## Scenario benchmark

`hybrid_scenario_eval.py` provides deterministic controller-level scenarios:

```powershell
.\venv\Scripts\python.exe .\hybrid_scenario_eval.py
```

It compares Original PPO, the frozen speed-only Hybrid V1 behavior, directional
Hybrid V2, and adaptive Hybrid V2.2 for open space, single pillar, multiple
pillars, narrow corridor, and wall obstacle. It reports success, collision,
timeout, completion time, path length, minimum clearance, intervention count,
probe attempts, recovery events, and stuck events in `benchmark.csv` and
`summary.json`.

This benchmark uses fixed PPO-like actions and synthetic geometric depth rays;
it is a deterministic safety-controller regression test, not a substitute for
an AirSim scene benchmark or a measure of PPO policy quality.

AirSim matched-scenario outputs are written under
`airsim_results/benchmark_air_sim/`, with separate `*_original` and `*_v22`
directories plus per-step diagnostics and logs. The final one-episode
`single_v22_goalcap` rerun completed successfully with no collision; the
earlier two-episode batch remains available for comparison and exposed
scenario-dependent failures.

## Preserved components

The PPO checkpoint, model inference, observation space, action space, action
semantics, reward functions, and training code were not modified. No PPO
retraining was performed.
