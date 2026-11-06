"""Integrity tests for the WSP tooling.  Run:  .\\venv\\Scripts\\python.exe -m tests.test_wsp_phase2"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from wsp.common import ORIGINAL_CHECKPOINT, ORIGINAL_SHA256, load_ppo, sha256  # noqa: E402
from wsp.diagnostics.failure_classifier import classify  # noqa: E402
from wsp.diagnostics.policy_diagnostics import ablate  # noqa: E402
from wsp.evaluation.synthetic_eval import make_env, rollout  # noqa: E402
from wsp.inspection.checkpoint_comparator import compare  # noqa: E402
from wsp.llm.diagnostic_schema import validate  # noqa: E402


def test_original_checkpoint_untouched():
    assert sha256(ORIGINAL_CHECKPOINT) == ORIGINAL_SHA256


def test_self_compare_is_zero():
    res = compare(str(ORIGINAL_CHECKPOINT), str(ORIGINAL_CHECKPOINT))
    assert all(v["changed"] == 0 for v in res["summary"].values())


def test_ablation_hook_is_removed():
    m = load_ppo(ORIGINAL_CHECKPOINT)
    obs = np.random.default_rng(0).uniform(-1, 1, (256, 39)).astype(np.float32)
    a_before, _ = m.predict(obs, deterministic=True)
    with ablate(m.policy, 2, [59]):
        a_hooked, _ = m.predict(obs, deterministic=True)
    a_after, _ = m.predict(obs, deterministic=True)
    assert not np.array_equal(a_before, a_hooked)
    assert np.array_equal(a_before, a_after)


def test_layer2_ablation_equals_two_weight_edit():
    """Zeroing a layer-2 unit == zeroing its 2 outgoing action_net weights (motivates sparse WSP edits)."""
    import torch
    m = load_ppo(ORIGINAL_CHECKPOINT)
    obs = np.random.default_rng(1).uniform(-1, 1, (256, 39)).astype(np.float32)
    with ablate(m.policy, 2, [59]):
        a_hook, _ = m.predict(obs, deterministic=True)
    with torch.no_grad():
        m.policy.action_net.weight[:, 59] = 0.0          # in-memory copy only; never saved
    a_edit, _ = m.predict(obs, deterministic=True)
    assert np.allclose(a_hook, a_edit, atol=1e-6)


def test_synthetic_envs_deterministic_per_seed():
    m = load_ppo(ORIGINAL_CHECKPOINT)
    for cond in ("train", "airsim_dyn"):
        r1 = rollout(m, make_env("layouts", "single", cond), 3, 1, False)[0]
        r2 = rollout(m, make_env("layouts", "single", cond), 3, 1, False)[0]
        assert r1 == r2, cond


def test_classifier_rules():
    step = lambda d, a0=1.0: {"goal_dist": d, "min_depth": 5.0, "argmin_ray": -1, "a0": a0, "a1": 0.0, "speed": 2.0}
    orbit = {"source": "synthetic", "scenario": "x", "episode": 0, "outcome": "timeout",
             "steps": [step(2.0) for _ in range(30)]}
    late = {"source": "synthetic", "scenario": "x", "episode": 1, "outcome": "collision",
            "steps": [step(8.0) for _ in range(5)]}
    assert classify(orbit)["class"] == "goal_orbit"
    assert classify(late)["class"] == "collision_late_turn"


def test_schema_rejects_critic_patch():
    doc = {"kind": "patch", "id": "PT-001", "parent_checkpoint_sha256": ORIGINAL_SHA256, "diagnostic_id": "DX-001",
           "hypothesis": "h", "rationale": "r", "gradient_free": True,
           "edits": [{"tensor": "value_net.weight", "index": [0, 0], "old_value": 0.0, "new_value": 1.0}]}
    assert validate(doc)


def _editor_sandbox():
    import tempfile
    import wsp.editing.checkpoint_manager as cm
    tmp = Path(tempfile.mkdtemp())
    cm.REGISTRY = tmp / "registry.json"          # keep the real registry clean
    return tmp


def test_editor_rejects_bad_patches():
    from wsp.editing.patch_generator import column_edit, make_patch, parent_state
    from wsp.editing.weight_editor import apply_patch
    tmp = _editor_sandbox()
    st = parent_state(str(ORIGINAL_CHECKPOINT))
    good = column_edit(st, 59)
    bad_old = [dict(good[0], old_value=good[0]["old_value"] + 0.1)]
    oob = [{"tensor": "action_net.weight", "index": [2, 0], "old_value": 0.0, "new_value": 0.0}]
    for name, edits in (("wrong old_value", bad_old), ("out of bounds", oob)):
        p = make_patch("PT-901", str(ORIGINAL_CHECKPOINT), "DX-001", "t", "t", edits)
        try:
            apply_patch(p, ORIGINAL_CHECKPOINT, out_dir=tmp)
            raise AssertionError(f"{name} was not rejected")
        except ValueError:
            pass
    p = make_patch("PT-902", str(ORIGINAL_CHECKPOINT), "DX-001", "t", "t", good)
    try:
        apply_patch(p, ORIGINAL_CHECKPOINT, out_dir=ORIGINAL_CHECKPOINT.parent.parent.parent / "checkpoints" / "original")
        raise AssertionError("write into checkpoints/original was not refused")
    except PermissionError:
        pass


def test_editor_changes_exactly_the_patched_params():
    from wsp.editing.patch_generator import column_edit, make_patch, parent_state
    from wsp.editing.weight_editor import apply_patch
    tmp = _editor_sandbox()
    st = parent_state(str(ORIGINAL_CHECKPOINT))
    p = make_patch("PT-903", str(ORIGINAL_CHECKPOINT), "DX-001", "t", "t", column_edit(st, 59))
    log = apply_patch(p, ORIGINAL_CHECKPOINT, out_dir=tmp)
    assert log["n_changed"] == 2
    res = compare(str(ORIGINAL_CHECKPOINT), log["candidate"])
    assert res["summary"]["actor"]["changed"] == 2 and res["summary"]["critic"]["changed"] == 0
    assert sha256(ORIGINAL_CHECKPOINT) == ORIGINAL_SHA256


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"FAIL {name}: {e!r}")
    sys.exit(1 if failed else 0)
