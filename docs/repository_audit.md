# Repository Audit: PPO UAV Policy (Phase 0)

**Date:** 2026-11-04 · **Root:** `C:\drone_test` · **Auditor:** Claude Code (read-only audit; no existing file or checkpoint modified)

Everything here was verified by inspecting code, loading the checkpoint, or reading logs. Items marked
*hypothesis* are not yet verified.

---

## 1. Project structure

- **No git repository.** There's no version control, so the experiment history depends entirely on the files on disk. *Recommendation:* `git init` with `runs/`, `airsim_results/` and `venv/` in `.gitignore`.
- Flat layout: about 30 Python scripts at the root, no package structure, and no tests directory. The validators live in `validation/`.
- **Environment:** `venv/` with Python 3.11.9, stable-baselines3 2.9.2, torch 2.15.0, gymnasium 1.4.0, airsim 1.8.1 and numpy 2.4.6. There was no requirements file, so `requirements.txt` is now frozen from the venv.
- **Simulator:** AirSim 1.8.1 Blocks binary, `SimpleFlight`, vehicle `Drone1`, RPC on port 41451. The front_center depth camera is 256×144 with a 66° FOV.

### Mapping to the target structure (no files moved)

| Target role | Existing file(s) |
|---|---|
| training | `train_dr.py` (synthetic DR PPO), `airsim_train.py` / `train_airsim.py` (AirSim fine-tune) |
| environments | `avoid_env.py` (2D base), `avoid_env_dr.py` (domain-randomised), `airsim_env.py` (AirSim Gym env), `fake_airsim.py`, `my_env.py` |
| perception | `depth_adapter.py`, `synth_depth.py`, `profile_depth.py` |
| rewards | inline in `avoid_env.py::step`, `avoid_env_dr.py::step`, `airsim_env.py::step` |
| scenarios | `airsim_scenarios.py` (7 layouts, spawns Cylinders), `scenarios/*.json` (5 built layouts) |
| evaluation | `stress_test.py`, `test_model.py`, `plot_paths.py` (synthetic); `airsim_transfer_eval.py`, `evaluate_airsim.py`, `airsim_test.py` (AirSim) |
| telemetry | `ppo_flight_recorder.py`, `airsim_diagnose.py`, `analyze_movement_data.py` |
| safety / hybrid | `safety_supervisor.py`, `hybrid_controller.py` (V1/V2/V2.2), `hybrid_scenario_eval.py` |
| validation | `validation/*.py` (depth, observation, action, reward, hybrid, safety) |
| misc / one-off | `airsim_sysid.py`, `airsim_scene_probe.py`, `adapter_in_loop_test.py`, `inspect_checkpoint.py`, `scripted_policy.py` |
| **new (this audit)** | `wsp/`, `checkpoints/`, `experiments/`, `docs/`, `requirements.txt` |

## 2. Checkpoints

| Path | sha256 / md5 | What it is |
|---|---|---|
| `runs/ppo_avoid_dr/final.zip` | sha256 `844eb30a…df9b9` | **Reference model.** DR-trained, 5,001,216 steps |
| `baselines/v2.2/ppo_final.zip` | same md5 as above | identical copy |
| `checkpoints/original/ppo_avoid_dr_final.zip` | same sha256 | immutable copy made by this audit (read-only, with MANIFEST) |
| `final.zip`, `final_model.zip` (root) | md5 `83bf3d…` | **a different, older model** (non-DR, from `stress_test.py`'s default). Easy to confuse |
| `runs/ppo_avoid_dr2/final.zip` | md5 `e86cec…` | DR continuation to ~9M steps. Never evaluated in AirSim |
| `runs/ppo_airsim_finetuned/final.zip` | md5 `31b2cf…` | 1,024-step AirSim fine-tune of the reference |

Natural weight drift for scale (`experiments/E1_weights/compare_*.json`, relative L2 per actor tensor):
- **dr → dr2 (+4M PPO steps):** 0.27–0.50. Every parameter changed.
- **dr → airsim_finetuned (1,024 steps):** 0.001–0.005.

A WSP patch should be judged against these reference magnitudes.

## 3. Policy architecture (verified by loading the checkpoint)

- **Framework:** SB3 `PPO` with `ActorCriticPolicy` (MlpPolicy) and `net_arch=dict(pi=[128,128], vf=[128,128])`.
- **Feature extractor:** `FlattenExtractor`, which has **no parameters**. The flag `share_features_extractor=True` is set, but there are **no shared learned layers**: the actor and critic trunks are fully separate.
- **Actor:** Linear 39→128 → Tanh → Linear 128→128 → Tanh → `action_net` Linear 128→2.
- **Critic:** the same trunk shape, kept separate → `value_net` Linear 128→1.
- **Distribution:** `DiagGaussianDistribution` with state-independent `log_std` = [-0.586, -0.958] (std 0.556, 0.384). No gSDE, no tanh squashing, `ortho_init=True`.
- **Parameters:** 43,653 total. **Actor 21,892** (policy_net 21,632 + action_net 258 + log_std 2), critic 21,761.
- **Evaluation mode:** every AirSim and synthetic evaluator calls `predict(deterministic=True)`, so the action is the Gaussian mean. The critic and `log_std` therefore have **no effect on evaluated behaviour**. WSP should target the actor trunk and `action_net`.
- **Hyperparameters:** n_steps 512, batch 512, 10 epochs, lr 3e-4, γ 0.99, λ 0.95, clip 0.2, ent 0.005 (`train_dr.py`, confirmed in the checkpoint).
- **Observation normalisation:** none in the model (no VecNormalize, no `.pkl` anywhere). The scaling is hard-coded in the env `_obs()`.

## 4. Observation and action contract

The 39-dim observation, `Box(-2, 2)`, matches the working reference:

| idx | feature | scaling |
|---|---|---|
| 0–31 | depth rays, **0 = right-most, 31 = left-most**, 66° FOV | metres / 8, clipped [0, 8 m] |
| 32, 33 | goal direction, body forward / left unit components | unit vector |
| 34 | goal distance | /20 m, capped 1.5 |
| 35 | forward speed (ground speed in DR/stress) | /3 m/s |
| 36 | yaw rate, left + | /1.5 rad/s |
| 37, 38 | previous action | raw |

The 2-dim action is `Box(-1, 1)` and the env clips it:
- **a0:** forward speed v = (a0+1)/2 · 3 m/s. **There's no reverse**; a0 = -1 means stop.
- **a1:** yaw rate = a1 · 1.5 rad/s, left/CCW positive.
- **AirSim mapping:** `moveByVelocityZBodyFrameAsync` at fixed z = -2 m, with yaw sent as `-a1·WMAX` deg/s (clockwise positive). Altitude isn't controlled by the policy.

## 5. Training environment, reward and termination

- **Arena:** synthetic 2D 20×20 m with circular pillars (r 0.5–1.2 m). The curriculum has levels 0–4 with 0, 1–2, 3–5, 6–9 and 10–14 obstacles. DT = 0.1 s (10 Hz), first-order lag τ = 0.3 s, 400-step limit.
- **Domain randomisation** (`avoid_env_dr.py`): lag, action delay, wind and gusts, depth noise and dropout, sensor range, camera frame rate and latency. The collision radius is 0.5 m, compared with 0.3 m in the base env.
- **Reward:**
  - progress Δd
  - -0.01 per step
  - -0.05·|Δa|₁
  - proximity penalty -0.2·(1 - clearance/zone)
  - ±10 for collision or success

  `airsim_env.py` reproduces this shaping. Its reward is only used for fine-tuning.
- **Termination:** success when distance < 0.8 m with no collision; collision with the obstacle radius or the arena wall; truncation at the step limit. In AirSim, collisions come from `simGetCollisionInfo` (stamped at reset), plus a stale-frame failsafe, and the evaluator caps episodes at 120–200 steps.

## 6. Scenarios

All seven scenarios are defined in `airsim_scenarios.SCENARIOS`:

| Scenario | Layout |
|---|---|
| single | pillar at (6, 0) |
| offset1 | pillar at (6, 1) |
| offset2 | pillar at (6, 2) |
| gap_wide | two pillars with a 3.4 m opening |
| gap_narrow | two pillars with a 1.4 m opening |
| slalom | 3 pillars, goal 15 m |
| cluster | 9 pillars from `cluster_pillars(seed=0)` |

How the layouts are built:
- Positions are fixed relative to the post-reset pose, and the goal is fixed too.
- The pillar radius is calibrated from depth at build time. Nothing is randomised except cluster, and cluster is seeded.
- **Only 5 have been built** (`scenarios/*.json`). **slalom and cluster have never been run in AirSim.**
- Note: `airsim_scenarios.py --scenario X` writes `scenarios/scenario_X.json` by default. The new wrapper redirects it with `--out`.

AirSim episodes are deterministic given the scenario: the start pose is the same after `client.reset()`, the seed is passed but doesn't vary the layout, and the policy is deterministic. Variation between repeated episodes therefore comes only from simulator timing and physics. That is visible in `empty_original`, where identical settings gave one success and one timeout.

## 7. Verified experiment history

These sets are **not comparable with each other**. Each row states its own conditions.

| Source | Tier | Model | Conditions | n | Result |
|---|---|---|---|---|---|
| `stress_old.csv` / `stress_dr1.csv` / `stress_dr2.csv` | synthetic | not recorded in CSV (per file names: old / dr / dr2) | level 4, training sensor model + 28 stress rows | 200 per row | baseline 97.5–98.5% |
| `airsim_results/baseline_ppo` | AirSim | reference | obstacle scene (pre-scenario-builder), deterministic | 5 | **0/5, 5 collisions** (source of the "5/5" figure) |
| `airsim_results/original_pilot20`, `comparison20` | AirSim | reference & finetuned | open map, goal (10, 0) | 20 each | 20/20 both; Wilson CI [0.84, 1.0] |
| `airsim_results/benchmark_air_sim/*_original` | AirSim | reference | scenario builder, goal (12, 0), max 120–200 steps | **2 per scenario** | empty 1/2, single 0/2, offset1 0/2, offset2 0/2, gap_wide 2/2, gap_narrow 1/2 |
| `benchmark_air_sim/*_v22` | AirSim | reference + Hybrid V2.2 controller | same | 1–2 | empty 1/2, single 0–1/1–2, offset1 1/2, offset2 0/2, gap_wide 1/2, gap_narrow 0/2 |
| `hybrid_synthetic_benchmark`, `hybrid_scenario_benchmark*` | **scripted geometric** | fixed PPO-like actions (not the network) | 5 hand-made scenes | 1 each | source of the "80%" V2 figure. **Not a measure of PPO quality** and not AirSim |
| `experiments/E0_baseline/synthetic` (this audit) | synthetic | reference | see §9 | 200 per cell | see §9 |

With n = 2, no AirSim scenario result separates from 0% or 100% at 95% confidence (Wilson CI for 1/2 is [0.09, 0.91]).

### E0 AirSim baseline (this audit, 2026-11-04)

Run with `wsp.evaluation.airsim_eval`: the original model, deterministic, 20 episodes per scenario, max 200 steps, control rate 3.0–4.8 Hz. Files are in `experiments/E0_baseline/airsim/`.

| Scenario | Valid n | Success [95% CI] | Collision | Timeout | Synthetic (10 Hz dev) |
|---|---|---|---|---|---|
| single | 20 | **0%** [0–16] | 100% | 0% | 100% |
| offset1 | 17* | **0%** [0–18] | 0% | 100% | 100% |
| offset2 | 20 | **5%** [1–24] | 0% | 95% | 100% |
| gap_wide | 20 | **90%** [70–97] | 0% | 10% | 100% |
| gap_narrow | 20 | **20%** [8–42] | 80% | 0% | 100% |
| slalom | 20 | **10%** [3–30] | 90% | 0% | 100% |
| cluster | 20 | **0%** [0–16] | 100% | 0% | 56.5% |

\*Three offset1 episodes were contaminated because a second eval process was driving the same simulator at the same time; they are excluded. The first offset2 run was contaminated the same way and was discarded (it's kept in `airsim_offset2_contaminated_concurrent_runs/`). offset2 was then rerun on its own. The wrapper now uses a lock file so this can't happen again.

**Failure modes**, from the trajectories:
- **Late-turn collision.** single 20/20, cluster 20/20, and gap_narrow 16/20, always on the right (east) pillar. The policy holds `a0 = 1.0` (full speed) and only turns hard at about 1.6 m clearance.
- **Goal orbit.** offset1 17/17, offset2 19/20 and gap_wide 2/20. The drone gets within 1–3 m of the goal, then circles until the step limit.
- **Orbit into a nearby pillar.** In slalom 18/20 hit the last pillar, which is about 3 m from the goal.

**Measured AirSim dynamics** (flight recorder):
- step period about 0.25 s
- achieved yaw rate about **0.37×** the commanded rate within a step
- velocity–heading slip of 5° mean, 22° max
- collisions register when the drone is **0.76–0.81 m** from a pillar surface, against a trained collision radius of 0.3 m (0.5 m with domain randomisation)

The synthetic `rate5hz` condition doesn't reproduce any of this. So the AirSim gap comes from **vehicle dynamics and size (momentum, yaw response, collision envelope)**, not from the control rate alone. *Hypothesis H1 is revised accordingly.*

## 8. Failure evidence in existing AirSim logs

The analysis below is from `benchmark_air_sim/*_original/trajectories.csv`.

- **Goal orbiting (dominant).** Every timeout episode reaches within 1.0–2.4 m of the goal, then spends 43–107 steps within 3 m without entering the 0.8 m radius. Path lengths are 57–96 m against a 12 m straight line. This happens **on the empty map too** (`empty_original` ep 0: min 1.00 m at step 25, timeout at 200).
- **Early collisions:** single ep 1 collided at step 13, and gap_narrow ep 1 at step 15.
- The closed loop runs at **3.7–5.4 Hz** in AirSim because the depth RPC takes 200–270 ms, against the **10 Hz** the policy was trained at.
- **Gap in telemetry:** the flight logs (`ppo_flight_logs/*.csv`, 95 columns) record actions, poses and depth summaries, but **not the 39-dim observation vector**. Activation analysis of AirSim failures needs that vector (Phase 2 change: log the observation in the recorder).

*Hypothesis H1 (not verified):* goal orbiting comes from a dynamics and timing mismatch. The policy runs at a lower control rate with different yaw and speed response in SimpleFlight, near the goal, where the turning radius at speed (v/ω ≈ 2 m at full command) exceeds the 0.8 m success radius. The synthetic `rate5hz` condition (§9) tests the control-rate part cheaply.

## 9. Tier-1 synthetic baseline (E0, this audit)

Setup:
- `python -m wsp.evaluation.synthetic_eval`
- 200 episodes per cell, deterministic
- Training sensor model (2% noise and dropout, τ 0.3 s, collision radius 0.3 m)
- dev = seeds 0–199, holdout = seeds 10000–10199

Files: `experiments/E0_baseline/`.

Success rate (collision rate):

| Cell | 10 Hz dev | 10 Hz holdout | 5 Hz dev | 5 Hz holdout |
|---|---|---|---|---|
| arena level 0–2 | 99.5–100% | 100% | 99.5–100% | 100% |
| arena level 3 | 98.0% (1.5%) | 98.0% (1.0%) | 98.5% (1.0%) | 97.5% (1.5%) |
| arena level 4 | 97.5% (1.5%) | 97.0% (1.5%) | 97.0% (2.5%) | 96.0% (2.5%) |
| single, offset1, offset2, gap_wide, gap_narrow, slalom | 100% | 100% | 100% | 100% |
| **cluster** (same layout as AirSim) | **56.5% (43.5%)** | **66.0% (33.0%)** | **42.5% (54.0%)** | **47.0% (44.0%)** |
| cluster_rand (unseen layouts) | 88.0% (9.0%) | 86.5% (10.5%) | 74.0% (21.0%) | 77.0% (18.0%) |

Findings:
- **Reproduction:** level-4 dev gives 97.5%, 1.5% collisions, 1.0% timeouts and 51.1 mean steps. That is exactly `stress_dr1.csv`, so that file was produced by this model.
- **Real policy weakness:** dense clutter. The cluster layout fails 34–57% of the time even under training conditions. This failure belongs to the policy itself, not to AirSim, and can be measured with hundreds of episodes, which makes it the best first WSP target.
- **Control rate:** halving the control rate (`rate5hz`) costs 10–15 points in clutter and nothing on the simple layouts. It **does not** reproduce the AirSim failures on single/offset or the goal orbiting. So H1's control-rate part alone is *not* sufficient. Remaining suspects are SimpleFlight dynamics (yaw and speed response), depth geometry and calibration, and the different goal distance and start pose. Next step: Phase 2 AirSim observation logging.

Activation analysis smoke run (`experiments/E2_activations/cluster_train_dev.json`, cluster, last 10 steps per episode):
- About **54% of layer-2 units are saturated** (|h| > 0.95), compared with 6% in layer 1.
- Failing episodes have a mean forward-action pre-clip of -0.66 against +2.56 for successes. *Caveat:* the "last 10 steps" window compares pre-collision states with near-goal states, so the difference is confounded by context. A matched-context comparison (same clearance band) is a Phase 2 task.

## 10. WSP integration points

| Need | Integration point |
|---|---|
| read actor parameters | `model.policy.state_dict()` keys `mlp_extractor.policy_net.{0,2}.*`, `action_net.*` → `wsp/inspection/extract_weights.py` |
| keep the critic intact | the critic doesn't affect deterministic actions; patches are restricted to actor tensors by `PATCH_SCHEMA` |
| layer metadata | `experiments/E1_weights/original/architecture_report.json` |
| activations | forward through `policy_net[0..3]` → `wsp/inspection/activation_analyzer.py` |
| trajectories (synthetic) | `wsp/evaluation/synthetic_eval.py --record` (obs, action, outcome per step) |
| trajectories (AirSim) | `airsim_transfer_eval.py --record-flight`. Needs the observation vector added (Phase 2) |
| checkpoint comparison | `wsp/inspection/checkpoint_comparator.py` |
| load an edited checkpoint | `PPO.load(orig)` → `policy.load_state_dict(patched)` → `model.save(candidates/…)`. The zip format, spaces and hyperparameters stay identical, so every existing evaluator works unchanged (round-trip verified bit-exact) |
