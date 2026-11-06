# WSP Implementation Plan: LLM-Guided Weight-Space Programming for the PPO UAV Policy

Status: **Phase 0 (audit) and Phase 1 (read-only inspection) are implemented. No weights have been edited.**
Evidence for every statement here is in `docs/repository_audit.md`.

## 1. Existing architecture

- **Model:** SB3 PPO with an MLP actor (39→128 tanh→128 tanh→2), a Gaussian mean and fixed `log_std`, and a separate critic. That's 21,892 actor parameters.
- **Training:** in a fast 2D synthetic environment with domain randomisation (`avoid_env_dr.py`).
- **Deployment:** into AirSim Blocks through `airsim_env.py` + `depth_adapter.py`. 32 depth rays are taken from a 256×144 depth image; actions are body-frame forward velocity and yaw rate at a fixed altitude.
- **Evaluation:** deterministic (Gaussian mean) everywhere. Only the actor trunk and `action_net` shape the evaluated behaviour.

## 2. Actual project structure

The project is a flat, non-git directory (see the mapping table in audit §1). The WSP code is added **alongside** it, without moving anything:

```
wsp/common.py                         obs/action semantics, checkpoint loading, sha256
wsp/inspection/extract_weights.py     architecture_report.json + weights.npz (+ bit-exact round-trip check)
wsp/inspection/weight_statistics.py   per-tensor/per-neuron stats, input-group norms, linear-path proxy
wsp/inspection/checkpoint_comparator.py
wsp/inspection/activation_analyzer.py hidden activations, saturation, fail-vs-success unit diffs, input Jacobian
wsp/evaluation/synthetic_eval.py      tier 1: arena levels 0-4 + 2D replicas of the 7 AirSim layouts
wsp/evaluation/airsim_eval.py         tier 2: wraps airsim_scenarios.py + airsim_transfer_eval.py unchanged
wsp/llm/diagnostic_schema.py          JSON schemas for diagnostic reports and patch proposals + validator
checkpoints/original/                 immutable copy + MANIFEST (sha256)
experiments/E0_baseline, E1_weights   baseline + inspection artefacts
```

## 3. Existing baseline results

- **Synthetic tier:** the policy is strong on random arenas and on the simple AirSim-layout replicas. Its weak spot is dense clutter (`cluster`). Figures are in audit §9.
- **AirSim tier:** the evidence is thin. There are 2 episodes per scenario, with failures dominated by **goal orbiting** (reaching 1–2 m from the goal, then circling) and a few early collisions. This happens even on an empty map.
- **The "80%" figure** is from a scripted geometric controller benchmark and must not be quoted as AirSim or PPO performance.

## 4. Current technical limitations

1. **Sim-to-sim confound.** AirSim runs the loop at about 4–5 Hz against the 10 Hz used in training, with different vehicle dynamics and depth geometry. A WSP edit that "fixes" an AirSim failure may be compensating for the deployment gap rather than repairing a representational defect. Both interpretations are legitimate, but they must be reported as different claims.
2. **AirSim throughput.** About 1 minute per episode, so a 20-episode × 7-scenario evaluation takes about 2–3 hours. Every candidate therefore goes through the synthetic screen first.
3. **AirSim determinism.** The layout and start are fixed, so variance comes only from simulator timing. There's no layout randomisation in AirSim yet.
4. **No observation vectors in the AirSim flight logs**, so AirSim activations can't be analysed yet.
5. **No version control.**
6. **Small network (21.9k actor parameters).** Edits are cheap to evaluate but can easily have global effects. Each unit is likely to be polysemantic.

## 5. WSP integration architecture

```
synthetic_eval --record ──► trajectories (obs, action, outcome) ──► activation_analyzer ─┐
extract_weights / weight_statistics / checkpoint_comparator ───────────────────────────┤
                                                                                         ▼
                                        context bundle (JSON/MD, read-only for the LLM)
                                                                                         ▼
                         Claude Code (this session) writes DX-xxx.json  ─► schema validation
                                                         (Phase 4) PT-xxx.json ─► patch_validator
                                                                                         ▼
                                     weight_editor → checkpoints/candidates/<id>.zip (+ patch log)
                                                                                         ▼
                 Tier 1 synthetic screen (dev seeds) ─► Tier 1 holdout seeds ─► Tier 2 AirSim (20 eps × 7)
                                                                                         ▼
                        acceptance rule (code, not the LLM) ─► checkpoints/accepted/ or rejected
```

The reasoning engine is **file-based** (user decision): Claude Code reads reports and writes schema-checked JSON. No API loop for now. The LLM never applies patches or approves candidates; separate code does both.

## 6. Proposed modules (not yet implemented)

| Phase | Module | Purpose |
|---|---|---|
| 2 | `ppo_flight_recorder.py` change: add `obs_0..obs_38` columns | enables AirSim activation analysis (logging only, no behaviour change) |
| 2 | `wsp/diagnostics/trajectory_analyzer.py`, `failure_classifier.py` | classify episodes: collision-front / collision-side / goal-orbit / stall / gap-refusal, from both tiers |
| 2 | `wsp/diagnostics/policy_diagnostics.py` | controlled interventions: clamp/ablate one unit or input group, measure the action change and the outcome change (causal evidence, not just correlation) |
| 3 | `wsp/llm/context_builder.py` | assemble a bounded, structured bundle per failure mode |
| 4 | `wsp/editing/patch_validator.py` | schema check; tensor and index bounds; `old_value` must match the parent; actor-only; edit budget; dtype preserved |
| 4 | `wsp/editing/weight_editor.py`, `checkpoint_manager.py` | apply to a copy, save the candidate with the patch log and sha256, and refuse to write into `checkpoints/original` |
| 4 | `wsp/evaluation/candidate_eval.py`, `regression_test.py` | baseline vs candidate on identical seeds; paired comparison; per-scenario regression gate |
| 5 | `wsp/orchestration/wsp_pipeline.py` | budgeted loop that logs every iteration |

## 7. Implementation sequence

1. **E0/E1 (done):** baseline, inspection tools and immutable checkpoint.
2. **E0-AirSim:** 20 episodes × 7 scenarios with the original model (needs Blocks running). This replaces the n = 2 numbers.
3. **Phase 2:** add observation logging, a failure classifier and intervention tools. `rate5hz` (synthetic) was checked in E0 and **does not** reproduce goal orbiting or the single/offset failures. The next step is therefore to collect AirSim observation traces near the goal and obstacles, and compare them with the synthetic observations at the same geometry.
4. **Phase 3:** read-only diagnosis reports (`DX-*`) for (a) synthetic `cluster` collisions and (b) AirSim goal orbiting.
5. **Phase 4:** the first patch (E3), targeting the **synthetic cluster failure**. It's fully measurable at tier 1 with hundreds of episodes, so it's the cleanest test of whether WSP can repair anything at all. AirSim goal orbiting comes after, as a separately reported deployment-gap experiment.
6. **Phase 5:** closed loop with a budget (for example ≤ 10 candidates per failure mode).
7. **Phase 6:** hybrid. Resume PPO from accepted candidates and compare against PPO given the same extra steps, starting from the original.

## 8. Dependencies

The existing venv is enough (`requirements.txt` is frozen). The new code uses only numpy, torch, stable-baselines3 and gymnasium. The schema validator is built in, with no `jsonschema` dependency. Nothing new is needed until Phase 5. Matplotlib is optional and already used by the evaluators.

## 9. Testing strategy

- **Integrity:**
  - The sha256 of the original checkpoint is asserted before and after every tool run.
  - The extract → npz → reload round trip is bit-exact on 1,000 observations (verified).
  - The comparator reports zero changes for a checkpoint against itself (verified).
- **Existing validators:** `python -m validation.<name>` must keep passing.
- **Patch validator unit tests (Phase 4):**
  - a wrong `old_value`, an out-of-range index or a critic tensor is rejected;
  - a no-op patch gives an identical checkpoint;
  - a single edited weight changes exactly one parameter.
- **Statistics and acceptance:**
  - Wilson 95% CIs on all rates.
  - Candidate versus baseline uses **paired** seeds, with a McNemar test on per-seed success.
  - The candidate must improve the target scenario (CI-separated) **and** show no scenario with a significant regression on the holdout seeds before it goes to AirSim.
  - The AirSim acceptance threshold is pre-registered before each run.
- **Splits:** dev seeds 0–N are for diagnosis and patch design, holdout seeds 10000+ are for claims, and `cluster_rand` covers unseen layouts. AirSim scenarios are never used to design a patch they are later scored on, unless that is explicitly reported.

## 10. Risks and unresolved questions

- **Confound (§4.1).** The most important risk. It's mitigated by stating each claim's tier and by the `rate5hz` control.
- **Polysemantic units.** A 128-wide tanh MLP is unlikely to have clean "obstacle-left" neurons. Edits may need to be low-rank (along directions) rather than per-unit. That is allowed, but it raises the parameter count.
- **Is WSP better than the trivial baselines?** Every WSP result is compared against:
  - random sparse perturbations of the same size;
  - a few PPO steps (dr → airsim_finetuned moved weights by about 0.3%);
  - the existing hybrid safety controller.

  Without these controls, an improvement can't be attributed to the LLM's reasoning.
- **Unresolved:**
  1. Which model produced `stress_old.csv` / `stress_dr*.csv`? The rows don't record it.
  2. Is the AirSim goal orbit reproducible at n = 20?
  3. Should `runs/ppo_avoid_dr2` (more training) become the baseline instead? It is currently untested in AirSim.
  4. What compute budget is there for long AirSim runs?
- **Safety:** simulation only. No WSP candidate is ever deployed to hardware, and the hardware flight-control chain is undefined.
