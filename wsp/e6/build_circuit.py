"""E6 applier: turn an LLM circuit proposal (experiments/E6/llm_proposal.json) into a validated patch and candidate.

    python -m wsp.e6.build_circuit [--proposal experiments/E6/llm_proposal.json]

The applier only executes the proposal's edit_rules with the proposal's constants. It does not search, fit or
choose anything. Output: experiments/E6/patches/<id>.json, experiments/E6/patch_manifest.json,
checkpoints/candidates/<id>.zip (+ .patchlog.json), registry experiments/E6/registry.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import wsp.editing.checkpoint_manager as cm
from wsp.common import ORIGINAL_CHECKPOINT, REPO_ROOT, sha256, write_json
from wsp.editing.patch_generator import make_patch, parent_state
from wsp.editing.weight_editor import CANDIDATES, apply_patch

E6 = REPO_ROOT / "experiments" / "E6"
L0W, L0B = "mlp_extractor.policy_net.0.weight", "mlp_extractor.policy_net.0.bias"
L2W, L2B = "mlp_extractor.policy_net.2.weight", "mlp_extractor.policy_net.2.bias"
AW, AB = "action_net.weight", "action_net.bias"


def circuit_edits(st: dict, K: int, J: int, m_K: float, m_J: float, alpha: float, beta: float, s0: float, c: float,
                  feature: int = 35) -> list[dict]:
    """Rules from llm_proposal.json edit_rules (feature = input index wired to K; 35 = speed)."""
    new = {k: st[k].astype(np.float64).copy() for k in (L0W, L0B, L2W, L2B, AW, AB)}
    for i in range(128):                                   # fold K's old output into layer-2 biases
        if i != J:
            new[L2B][i] += st[L2W][i, K] * m_K
    new[L0W][K, :] = 0.0
    new[L0W][K, feature] = alpha
    new[L0B][K] = -alpha * s0
    new[L2W][:, K] = 0.0
    new[L2W][J, :] = 0.0
    new[L2W][J, K] = beta
    new[L2B][J] = 0.0
    new[AB][0] += st[AW][0, J] * m_J - c / 2               # fold J's old output, add the gate offset
    new[AB][1] += st[AW][1, J] * m_J
    new[AW][0, J] = -c / 2
    new[AW][1, J] = 0.0
    edits = []
    for name, arr in new.items():
        old = st[name]
        arr32 = arr.astype(np.float32)
        for idx in zip(*np.nonzero(arr32 != old)):
            edits.append({"tensor": name, "index": [int(i) for i in idx], "old_value": float(old[idx]),
                          "new_value": float(arr32[idx])})
    return edits


def build(proposal: dict, parent: str, proposal_path: str = "experiments/E6/llm_proposal.json") -> tuple[dict, dict]:
    st = parent_state(parent)
    if "ops" in proposal:              # rule ops written by the LLM: repurpose_l1 (fold + rewire) and set
        new = {k: st[k].astype(np.float64).copy() for k in (L0W, L0B, L2W, L2B, AW, AB)}
        for op in proposal["ops"]:
            if op["op"] == "repurpose_l1":
                K, keep = op["K"], op["keep_to"]
                for i in range(128):
                    if i != keep:
                        new[L2B][i] += st[L2W][i, K] * op["m_K"]
                        new[L2W][i, K] = 0.0
                new[L0W][K, :] = 0.0
                new[L0W][K, op["feature"]] = op["alpha"]
                new[L0B][K] = -op["alpha"] * op["s0"]
            elif op["op"] == "set":
                new[op["tensor"]][tuple(op["index"])] = op["new_value"]
            else:
                raise ValueError(f"unknown op {op['op']}")
        edits = []
        for name, arr in new.items():
            arr32 = arr.astype(np.float32)
            for idx in zip(*np.nonzero(arr32 != st[name])):
                edits.append({"tensor": name, "index": [int(i) for i in idx], "old_value": float(st[name][idx]),
                              "new_value": float(arr32[idx])})
        patch = make_patch(proposal["id"], parent, proposal["diagnostic_id"], proposal["hypothesis"],
                           f"LLM-constructed ({proposal_path}); see reasoning there", edits,
                           expected_effect=proposal["expected_effect"], regression_risks=proposal["regression_risks"])
        return patch, st
    if "explicit_edits" in proposal:   # LLM wrote every new value itself; applier only fills old_value
        edits = [{"tensor": e["tensor"], "index": e["index"], "old_value": float(st[e["tensor"]][tuple(e["index"])]),
                  "new_value": float(e["new_value"])} for e in proposal["explicit_edits"]]
        patch = make_patch(proposal["id"], parent, proposal["diagnostic_id"], proposal["hypothesis"],
                           f"LLM-constructed ({proposal_path}); see reasoning there", edits,
                           expected_effect=proposal["expected_effect"], regression_risks=proposal["regression_risks"])
        return patch, st
    c = proposal["circuit"]
    k = c["constants"]
    feature = c.get("feature_index", 35)
    edits = circuit_edits(st, c["K_layer1_unit"], c["J_layer2_unit"], c["m_K_old_mean_output"],
                          c["m_J_old_mean_output"], k["alpha"], k["beta"], k["s0"], k["c"], feature=feature)
    if feature == 35:
        dx, hyp, rat = ("DX-001", f"speed-conditional brake circuit: {c['implemented']}",
                        f"LLM-constructed ({proposal_path}); E5a oracle speed>1 m/s kept target gain without the cluster freeze")
        eff, risks = ("a0 reduced by ~c when v > 1 m/s; a1 unchanged",
                      ["slower cruise -> timeouts", "cluster_rand -10 pp under the E5a oracle"])
    else:
        dx, hyp, rat = ("DX-002", f"input-{feature} gated brake circuit: {c['implemented']}",
                        f"LLM-constructed ({proposal_path}); see reasoning there")
        eff, risks = c["intended"], ["see proposal reasoning"]
    patch = make_patch(proposal["id"], parent, dx, hyp, rat, edits, expected_effect=eff, regression_risks=risks)
    return patch, st


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--proposal", default=str(E6 / "llm_proposal.json"))
    args = ap.parse_args()
    proposal = json.load(open(args.proposal))
    parent = str(REPO_ROOT / proposal["parent_checkpoint"])
    assert sha256(parent) == proposal["parent_sha256"], "parent checkpoint does not match the proposal"
    out = Path(args.proposal).resolve().parent              # experiment dir of the proposal
    rel = Path(args.proposal).resolve().relative_to(REPO_ROOT).as_posix()
    patch, _ = build(proposal, parent, rel)
    pid = patch["id"]
    (out / "patches").mkdir(parents=True, exist_ok=True)
    write_json(patch, out / "patches" / f"{pid}.json")
    cm.REGISTRY = out / "registry.json"
    if not (CANDIDATES / f"{pid}.zip").exists():
        apply_patch(patch, parent)
    by_tensor: dict[str, int] = {}
    for e in patch["edits"]:
        by_tensor[e["tensor"]] = by_tensor.get(e["tensor"], 0) + 1
    manifest = out / ("patch_manifest.json" if out == E6 else f"patch_manifest_{pid}.json")
    write_json({"id": pid, "proposal": rel,
                "authored_by": proposal["authored_by"], "parent": proposal["parent_checkpoint"],
                "parent_sha256": proposal["parent_sha256"], "candidate": f"checkpoints/candidates/{pid}.zip",
                "candidate_sha256": sha256(CANDIDATES / f"{pid}.zip"), "n_edits": len(patch["edits"]),
                "edits_by_tensor": by_tensor, "actor_fraction": len(patch["edits"]) / 21892,
                "root_checkpoint_sha256": proposal.get("root_checkpoint_sha256", proposal["parent_sha256"]),
                "patch_file": (out / "patches" / f"{pid}.json").relative_to(REPO_ROOT).as_posix(),
                "roles": {"numerical_choices": "LLM (llm_proposal.json)", "application": "wsp/e6/build_circuit.py "
                          "(rule arithmetic only)", "verification": "wsp/e6/validate_circuit.py (independent)"}},
               manifest)
    print(f"{pid}: {len(patch['edits'])} edits {by_tensor}")


if __name__ == "__main__":
    main()
