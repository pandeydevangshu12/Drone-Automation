"""E6 step 1 (read-only): rank actor hidden units by how little the policy changes when the unit's output is
replaced by its mean (the exact operation the circuit construction performs before repurposing a unit).

    python -m wsp.e6.neuron_screen        -> experiments/E6/neuron_screen.json

Uses EVEN dev episodes only. Produces evidence for the LLM; it does not choose units.
"""
from __future__ import annotations

import json

import numpy as np
import torch

from wsp.common import ORIGINAL_CHECKPOINT, REPO_ROOT, load_ppo, sha256, write_json
from wsp.e6.states import load

OUT = REPO_ROOT / "experiments" / "E6"
DX001_UNITS = [59, 83, 48, 31]


def forward(pol, x, l1_override=None, l2_override=None):
    net = pol.mlp_extractor.policy_net
    with torch.no_grad():
        h1 = net[1](net[0](x))
        if l1_override is not None:
            h1 = h1.clone(); h1[:, l1_override[0]] = l1_override[1]
        h2 = net[3](net[2](h1))
        if l2_override is not None:
            h2 = h2.clone(); h2[:, l2_override[0]] = l2_override[1]
        return h1, h2, torch.clamp(pol.action_net(h2), -1, 1)


def main() -> None:
    before = sha256(ORIGINAL_CHECKPOINT)
    pol = load_ppo(str(ORIGINAL_CHECKPOINT)).policy
    sets = load(parity=0)
    x = torch.as_tensor(np.concatenate(list(sets.values())))
    h1, h2, a = forward(pol, x)
    e2 = json.load(open(REPO_ROOT / "experiments/E2_diagnostics/policy_diagnostics.json"))
    e2_l2 = sorted({r["unit"] for r in e2["ablation_screen"]["top20"] if r["layer"] == 2}
                   | {r["unit"] for r in e2["ablation_screen"]["most_speed_increasing_near"] if r["layer"] == 2})
    rows = {"layer1": [], "layer2": []}
    for layer, h in (("layer1", h1), ("layer2", h2)):
        m, sd = h.mean(0), h.std(0)
        for u in range(128):
            ov = (u, float(m[u]))
            _, _, a2 = forward(pol, x, l1_override=ov if layer == "layer1" else None,
                               l2_override=ov if layer == "layer2" else None)
            d = (a2 - a).abs()
            rows[layer].append({"unit": u, "mean": float(m[u]), "std": float(sd[u]),
                                "frac_saturated": float((h[:, u].abs() > 0.95).float().mean()),
                                "d_a0_mean": float(d[:, 0].mean()), "d_a0_p99": float(d[:, 0].quantile(0.99)),
                                "d_a0_max": float(d[:, 0].max()), "d_a1_mean": float(d[:, 1].mean()),
                                "d_a1_p99": float(d[:, 1].quantile(0.99)), "d_a1_max": float(d[:, 1].max())})
        rows[layer].sort(key=lambda r: r["d_a0_p99"] + r["d_a1_p99"])
    assert sha256(ORIGINAL_CHECKPOINT) == before
    rep = {"what": "mean-replacement screen of actor hidden units (clipped actions, |delta|)",
           "states": "EVEN dev episodes, train + airsim_dyn, 13 cells each, <=2500 states/cell",
           "n_states": int(len(x)), "parent_sha256": before,
           "excluded_from_selection": {"layer2_DX001": DX001_UNITS, "layer2_E2_screen_hits": e2_l2},
           "ranked": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(rep, OUT / "neuron_screen.json")
    for layer in rows:
        print(f"{layer}: lowest-impact units (d_a0_p99 / d_a1_p99 / max, std, sat)")
        for r in rows[layer][:8]:
            print(f"   u{r['unit']:<4} a0 p99 {r['d_a0_p99']:.4f} max {r['d_a0_max']:.3f} | a1 p99 {r['d_a1_p99']:.4f} "
                  f"max {r['d_a1_max']:.3f} | mean {r['mean']:+.3f} std {r['std']:.3f} sat {r['frac_saturated']:.2f}")
    print("E2 screen L2 hits (excluded):", e2_l2, "| n_states", len(x))


if __name__ == "__main__":
    main()
