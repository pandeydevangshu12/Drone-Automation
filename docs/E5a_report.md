# E5a Report: What Do the DX-001 Speed Units Do in Different Contexts? (read-only)

**Status: analysis only, on dev seeds 0–99 with 100 episodes per cell. No checkpoint was written.**
Every intervention was a runtime forward hook. The hook was verified to reproduce PT-201 to within 5e-7, and the parent's sha256 was checked after the run.
- Code: `wsp/diagnostics/unit_context.py`
- Output: `experiments/E5a_context/e5a_report.json` and `e5a_run.log`

## 1. PT-201's clutter failure is a freeze, not a crash

- **On test2 (E4):**
  - Train-dynamics `cluster`: 200/200 timeouts, 0 collisions.
  - `cluster_rand`: 124 timeouts and 2 collisions.
- **On dev:** 100/100 timeouts.
- **Where it freezes:** at 0.0 m/s, about **2.8 m in front of the cluster** in fairly open space (median 2 rays within 3 m), with a0 ≈ -0.91, which is a full stop.
- The units' forward contribution in those freeze states is still +0.64. Removing it is exactly what takes the command below zero speed.

| State set (median) | n | speed | min depth | rays < 3 m | a0 | U4 forward contribution |
|---|---|---|---|---|---|---|
| approach: parent, airsim_dyn target cells, depth 1–4 m | 9,652 | 1.90 m/s | 2.91 m | 1 | +0.59 | +1.00 |
| commit: parent, train cluster success, depth 1–4 m | 16,152 | 2.74 m/s | 2.26 m | 8 | +0.53 | +1.05 |
| freeze: edited, train cluster, speed < 0.3 m/s | 37,880 | 0.00 m/s | 2.77 m | 2 | -0.91 | +0.64 |

## 2. The units are mostly saturated, and their inputs barely differ between approach and clutter

- **Mean pre-activation, approach vs commit:**
  - u59: -3.32 vs -3.37
  - u83: -4.69 vs -4.50
  - u48: -2.78 vs -2.59
  - u31: +3.65 vs +3.71
- **Gradient × input attribution:** dominated by the lateral ray sectors, with nearly identical profiles in the two contexts.
- **airsim_dyn single:** all four units are saturated (|h| > 0.95) in 99–100% of states, with std below 0.09. Here they act as a **constant forward bias** of about +1.0 in a0.
- **Train-dynamics cluster and level 4:** they are saturated only 59–85% of the time (std 0.45–0.70), so they do switch in some clutter states.
- **Consequence:** an output-layer edit on these units is essentially a global change to the forward bias. Editing their incoming weights would barely change a saturated unit in approach states. Neither can produce the context dependence that is needed.

## 3. Which single feature separates the contexts (AUC)?

| Feature | approach vs commit | approach vs freeze |
|---|---|---|
| speed | 0.28 | **0.86** |
| min depth | 0.67 | 0.47 |
| side min | 0.66 | 0.47 |
| rays < 3 m | 0.37 | 0.51 |
| goal distance | 0.37 | 0.11 |

Speed separates approach from freeze. Nothing separates approach from commit cleanly.

## 4. Oracle test: does any context-gated version of the edit escape the trade-off?

The forward contribution of U4 is removed only while a predicate holds. The six predicates and their thresholds were fixed before the run. Success rates on dev seeds, n = 100 per cell:

| Gate | dyn single | dyn slalom | dyn level4 | train cluster | train cluster_rand | train level4 |
|---|---|---|---|---|---|---|
| parent (no edit) | 6% | 59% | 47% | 52% | 91% | 97% |
| always (= PT-201) | 95% | 94% | 61% | **0%** | 37% | 95% |
| **speed > 1.0 m/s** | **79%** | **96%** | **65%** | **50%** | 81% | 97% |
| speed > 1.5 m/s | 73% | 91% | 61% | 45% | 83% | 98% |
| speed > 0.5 m/s | 83% | 93% | 61% | 14% | 78% | 97% |
| rays < 2 m ≤ 4 | 95% | 94% | 57% | 0% | 56% | 94% |
| rays < 3 m ≤ 8 | 95% | 86% | 55% | 7% | 74% | 97% |
| side min ≥ 2 m | 95% | 93% | 55% | 1% | 59% | 97% |

Interpretation:
- **A speed-gated edit removes most of the trade-off:** "brake only when already moving faster than 1 m/s" keeps most of the target gain (single +73, slalom +37, level4 +18 pp) and removes the cluster freeze (52% → 50%). With the gate, the drone can always restart, and it is braked only when it carries momentum. That fits the diagnosis: the AirSim gap is about momentum.
- **Clutter-based gates do not work.** The freeze happens *before* the clutter, in open space, so a "few obstacles nearby" gate still applies the edit there.
- **A residual cost remains.** cluster_rand drops 91 → 81% at speed > 1.0. At n = 100 this would probably fail a G3-style gate. Dev seeds only, and the best of 6 gates, so the numbers carry selection bias.

## 5. Implications and proposed E6 (needs pre-registration and a fresh split, e.g. test3 = seeds 30000+)

- **The required behaviour is a speed-conditional brake:** a0 -= c · σ(k(v - v₀)). The DX-001 units can't express this, because they are saturated biases.
- **Pure-WSP route (a constructed circuit, no gradients):**
  1. Choose one low-importance layer-1 unit k and one low-importance layer-2 unit j, using the Phase 2 ablation screen with negligible ablation effect.
  2. Program them as a speed detector: h1_k = tanh(α(obs₃₅ - v₀/3)).
  3. Zero k's old outgoing weights, then route h1_k → h2_j → action_net[0, j] = -c.
  4. Size: about 300 parameters, inside the 5% actor budget. It is fully interpretable and verifiable offline against the oracle hook.
- **Controls:** the same construction with the gate input wired to a random observation feature, plus random unit choices. Gates G1–G4 unchanged.
- **Open risks:**
  - The residual cluster_rand cost.
  - Real AirSim speed estimates are noisy.
  - Speed gating does not address goal orbit (DX-002).
