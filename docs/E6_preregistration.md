# E6 Pre-registration: LLM-Constructed Speed-Conditional Brake Circuit (WSP)

**Status: DRAFT, awaiting user approval. Nothing will be evaluated on test3 before approval.**
When approved, this file and the listed artifacts are frozen, and their sha256 hashes are recorded in `experiments/E6/preregistration.json`.

## 1. Question

Can a frontier LLM write a working speed-conditional control circuit into the existing PPO actor by direct, gradient-free weight edits? Does that circuit keep the E5a oracle's benefit without the PT-201 trade-off?

## 2. Evidence used for design (all dev seeds; none of it counts towards claims)

- **E4 (test2):** PT-201 raises airsim_dyn target success from 35.7% to 65.7%, but freezes in train-dynamics `cluster` (200/200 timeouts).
- **E5a (dev 0–99):** the oracle "remove the DX-001 forward contribution when v > 1 m/s" kept most of the gain:
  - dyn single 6 → 79%, dyn slalom 59 → 96%, dyn level4 47 → 65%;
  - train cluster 52 → 50%, train cluster_rand 91 → 81%.

  **Selection caveat:** v₀ = 1.0 m/s was the best of 6 gates on these seeds.
- **E6 neuron screen:** mean-replacement on the even dev episodes (`experiments/E6/neuron_screen.json`).
- **E6 circuit validation** (`experiments/E6/circuit_validation.json`; odd dev episodes, 61,703 states; static checks only, because the dev-rollout part was stopped for low memory):
  - **Structure:** exactly the 427 patched entries changed. Critic, log_std and dtypes are bit-identical. Save → reload gives an identical state dict and identical actions.
  - **Circuit vs intended sigmoid** (raw a0): mean |err| 0.0018, p99 0.0069, max 0.23.
    - The maximum occurs in rare slow states, from the folded neurons. Mean a0 shift at v < 0.5 m/s is -0.004.
    - By speed bin, the mean Δa0 matches the sigmoid: -0.099 vs -0.094 (0.5–0.8 m/s), -0.465 vs -0.465 (0.8–1.2), -0.968 vs -0.973 (1.2–2.0), -0.999 vs -1.000 (≥ 2).
    - Speed sweep on 2000 real states: max |err| 0.19.
  - **Unintended a1 change** (raw): mean 0.0012, p99 0.0043, max 0.074.
  - **Agreement with the E5a oracle** (clipped a0): correlation 0.94; the two agree on whether to brake (Δ < -0.5) in 97.6% of states.
- **Correction to the expectation in `llm_proposal.json`:** the circuit is *not* a strong speed governor after clipping. The parent's raw a0 is usually well above +1, so subtracting c = 1 often leaves the clipped command unchanged. Mean commanded speed: parent 2.63, circuit 2.56, oracle 2.52 m/s.
- **Disclosure: an unregistered AirSim look.** On 2026-11-04 the user asked for an early AirSim run of PT-601, before this protocol was frozen and before any gate. It ran 5 episodes × 7 scenarios and is saved in `experiments/E6/airsim_exploratory_UNREGISTERED/`.
  - It is **exploratory, not confirmation**, and it changes nothing in sections 3–7.
  - Any later AirSim confirmation must use new episodes and must not pool with it.

## 3. Frozen intervention: PT-601

| Item | Value |
|---|---|
| Authored by | Claude Opus 5.5 (`claude-opus-5-5`) via Claude Code; prompt, reasoning and numbers in `experiments/E6/llm_proposal.json` |
| Applied by | `wsp/e6/build_circuit.py` (rule arithmetic only) → `experiments/E6/patches/PT-601.json`, `experiments/E6/patch_manifest.json` |
| Verified by | `wsp/e6/validate_circuit.py` (independent; does not import the applier) |
| Parent | `runs/ppo_avoid_dr/final.zip`, sha256 `844eb30a…f9b9` (unchanged) |
| Candidate | `checkpoints/candidates/PT-601.zip`, sha256 `e57bd927…3047` |
| Intended | a0′ = a0 − c·σ(κ(v − v₀)); a1 unchanged |
| Implemented | a0′ = a0 − (c/2)(1 + tanh(β·tanh(α(obs₃₅ − v₀/3)))) |
| Constants | v₀ = 1.0 m/s, κ = 8 /(m/s), c = 1.0, α = 3, β = 4 |
| Units | layer-1 K = 94 (dead: +0.999 ± 0.011); layer-2 J = 5 |
| Fold constants | m_K = 0.99908, m_J = −0.15052 (dev-mean outputs) |
| Size | 427 scalar edits, 1.95% of actor parameters; critic and log_std untouched |

**Stated before evaluation:** v > 1 m/s in 70–82% of dev states. In practice PT-601 is a **speed governor**: open-space cruise drops from about 3 to about 1.5 m/s. It is not an obstacle-specific brake.

## 4. Comparison arms (all deterministic, paired on identical seeds)

| Arm | Definition | Cells |
|---|---|---|
| PARENT | original checkpoint | all 26 |
| PT-201 | E4 checkpoint, forward row ×0 on units {59, 83, 48, 31} | all 26 |
| ORACLE | runtime hook from `wsp/diagnostics/unit_context.py`, gate `speed>1.0`; no checkpoint | all 26 |
| PT-601 | LLM circuit | all 26 |
| RF-01..20 | random-feature controls | 5 target cells |
| RN-01..10 | random-neuron controls | all 26 |

- **Random-feature controls (G2 null):** K = 94, J = 5, β and c are the same as PT-601. The input is wired to feature f instead of obs₃₅:
  - f is drawn uniformly from the 38 other observation indices with `numpy default_rng(20261107)`, without replacement.
  - Polarity (>/<) is a fair coin from the same generator.
  - Threshold t_f is the quantile of f on even dev states at which the gate fires on the same fraction of states as v > 1 m/s.
  - α_f = ±3 · std(obs₃₅) / std(f), using even dev states.
  - **Purpose:** same circuit, same firing rate, wrong signal.
- **Random-neuron controls:** identical speed circuit and constants, but K is drawn from layer-1 units other than 94 and J from layer-2 units other than 5, with `default_rng(20261108)`. m_K and m_J are their mean outputs on even dev states.
  - **Purpose:** tests whether the low-impact neuron selection matters. Descriptive, not a gate.

All controls are built by a script from these rules alone, and their patches are saved before any test3 episode runs.

## 5. Evaluation

- **Split:** **test3**, seeds 30000–30199, 200 episodes per cell. Never used before, and not used for any design choice.
- **Target cells (airsim_dyn):** single, slalom, gap_narrow, level3, level4.
- **Other airsim_dyn cells:** offset1, offset2, gap_wide, cluster, cluster_rand, level0, level1, level2.
- **Train-dynamics cells:** all 13 layouts and levels.
- **Per seed, recorded:** outcome (success / collision / timeout) and step count.

## 6. Gates (PT-601 only; it is the single pre-registered candidate)

- **G1:** pooled airsim_dyn target success is higher than PARENT, exact McNemar two-sided p < 0.01.
- **G2:** the pooled target improvement exceeds **all 20** random-feature controls.
- **G3:** no train-dynamics cell decreases with McNemar p < 0.05, and pooled train success drops by at most 1.0 pp.
- **G4:** no other airsim_dyn cell decreases with McNemar p < 0.05.
- **PASS = G1 ∧ G2 ∧ G3 ∧ G4** → status `passed_synthetic_gate`, not "accepted".
- Only after a PASS, and only after the user confirms Blocks is free and that this is the only AirSim process: AirSim confirmation, 20 eps × 7 scenarios, with the E3/E4 acceptance rule.
- **No gate will be changed after test3 data exist.**

## 7. Analysis plan (fixed)

- **Per cell:**
  - success, collision and timeout rates with Wilson 95% CIs;
  - mean steps;
  - paired Δ vs PARENT with exact McNemar p.
- **Pooled:**
  - target and train Δ with a paired bootstrap 95% CI (10,000 resamples of seeds within cells, `default_rng(0)`).
- **Secondary, descriptive only (no gate):**
  - PT-601 vs ORACLE and PT-601 vs PT-201, paired, per cell;
  - RN controls: distribution of per-cell regressions vs PARENT, and where PT-601 falls in it;
  - RF controls: the full Δ distribution.
- **Outputs:**
  - `experiments/E6/evaluation_results.csv`: per-seed rows for the main arms;
  - `experiments/E6/random_controls.csv`: per-seed rows for RF and RN;
  - `experiments/E6/e6_gate_results.json`;
  - `docs/E6_report.md`.

## 8. Predictions (written before test3)

- G1 and G2 are likely, given the E5a oracle.
- **G3 is at risk:** on dev, the oracle lost 10 pp on train cluster_rand, and a slower cruise may raise timeouts.
- A G3 failure will be reported as a negative result, not explained away.

## 9. Constraints honoured

- No gradients and no PPO training in E6.
- Original checkpoint, E4 and E5a artifacts are read-only.
- Observation semantics, reward and action mapping are unchanged.
- Critic and log_std are bit-identical.
- No AirSim run without a PASS, and no physical flight.
