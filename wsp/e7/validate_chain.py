"""Structural verification of a chained candidate (independent of the applier).

    python -m wsp.e7.validate_chain --id PT-604 --chain PT-601 PT-602 PT-604
        -> experiments/E7_goal/structure_validation_<id>.json

Checks: diff(original -> candidate) == union of the chain's patch edits, with each entry equal to the LAST patch's
new_value; critic + log_std bit-identical; unique actor fraction <= 5%; checkpoint round-trip; a1 drift vs PT-601 and
vs original on ODD dev states.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from wsp.common import ORIGINAL_CHECKPOINT, REPO_ROOT, load_ppo, sha256, write_json
from wsp.e6.states import load
from wsp.e6.validate_circuit import CRITIC_PREFIXES, raw_mean, stats

PATCH_DIRS = [REPO_ROOT / "experiments/E6/patches", REPO_ROOT / "experiments/E7_goal/patches"]


def patch_of(pid):
    for d in PATCH_DIRS:
        if (d / f"{pid}.json").exists():
            return json.load(open(d / f"{pid}.json"))
    raise FileNotFoundError(pid)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--chain", nargs="+", required=True)
    args = ap.parse_args()
    root = sha256(ORIGINAL_CHECKPOINT)
    final = {}
    for pid in args.chain:
        for e in patch_of(pid)["edits"]:
            final[(e["tensor"], tuple(e["index"]))] = e["new_value"]
    po, pc = load_ppo(str(ORIGINAL_CHECKPOINT)), load_ppo(str(REPO_ROOT / f"checkpoints/candidates/{args.id}.zip"))
    so = {n: t.detach().numpy() for n, t in po.policy.state_dict().items()}
    sc = {n: t.detach().numpy() for n, t in pc.policy.state_dict().items()}
    changed = {(n, tuple(int(i) for i in idx)) for n in so for idx in zip(*np.nonzero(so[n] != sc[n]))}
    # entries a later patch set back to the original value are legitimately unchanged
    expected = {k for k, v in final.items() if np.float32(v) != so[k[0]][k[1]]}
    rep = {"id": args.id, "chain": args.chain, "root_sha256": root,
           "changed_equals_chain_union": changed == expected,
           "values_equal_last_patch": all(abs(float(sc[k[0]][k[1]]) - final[k]) < 1e-6 for k in expected),
           "n_unique_changed": len(changed), "actor_fraction": len(changed) / 21892,
           "within_5pct_budget": len(changed) <= 0.05 * 21892,
           "critic_bit_identical": all(np.array_equal(so[n], sc[n]) for n in so if n.startswith(CRITIC_PREFIXES)),
           "log_std_bit_identical": bool(np.array_equal(so["log_std"], sc["log_std"]))}
    X = np.concatenate(list(load(parity=1, seed=1).values()))
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "rt.zip"
        pc.save(f)
        rep["roundtrip_actions_identical"] = bool(np.array_equal(pc.predict(X, deterministic=True)[0],
                                                                 load_ppo(str(f)).predict(X, deterministic=True)[0]))
    p601 = load_ppo(str(REPO_ROOT / "checkpoints/candidates/PT-601.zip"))
    rc = raw_mean(pc.policy, X)
    rep["a1_drift_vs_original_raw"] = stats(rc[:, 1] - raw_mean(po.policy, X)[:, 1])
    rep["a1_drift_vs_PT601_raw"] = stats(rc[:, 1] - raw_mean(p601.policy, X)[:, 1])
    rep["n_states"] = int(len(X))
    assert sha256(ORIGINAL_CHECKPOINT) == root
    write_json(rep, REPO_ROOT / "experiments/E7_goal" / f"structure_validation_{args.id}.json")
    for k, v in rep.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
