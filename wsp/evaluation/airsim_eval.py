"""Tier-2 (AirSim) evaluation wrapper. Runs the EXISTING airsim_scenarios.py + airsim_transfer_eval.py
unchanged, one scenario at a time, then aggregates. Results are never merged with synthetic results.

Requires the Blocks simulator to be running (launch_blocks_lowres.bat) with RPC on localhost:41451.

    python -m wsp.evaluation.airsim_eval --model runs/ppo_avoid_dr/final.zip --episodes 20 \
        --scenarios single offset1 offset2 gap_wide gap_narrow slalom cluster \
        --out experiments/E0_baseline/airsim

    python -m wsp.evaluation.airsim_eval --aggregate-only --out experiments/E0_baseline/airsim
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from wsp.common import REPO_ROOT, sha256, write_json
import airsim_scenarios  # noqa: E402
from stress_test import wilson  # noqa: E402


def rpc_up(host: str = "127.0.0.1", port: int = 41451) -> bool:
    try:
        with socket.create_connection((host, port), timeout=2):
            return True
    except OSError:
        return False


LOCK_FILE = REPO_ROOT / "experiments" / ".airsim_eval.lock"
BUILD_TIMEOUT_S = 180
SEC_PER_STEP_BUDGET = 0.6     # measured ~0.25 s/step; generous margin before declaring a hang
EPISODE_OVERHEAD_S = 30       # reset + takeoff + climb
GROUND_Z = -0.5               # NED: any step above this altitude means the drone left the -2 m hold


def run_scenario(model: str, scen: str, episodes: int, max_steps: int, out: Path) -> int:
    goal = airsim_scenarios.get_scenario(scen)["goal"]
    sdir = out / scen
    sdir.mkdir(parents=True, exist_ok=True)
    cmd_py = [sys.executable, "-u"]   # unbuffered, so a hang is visible in the log
    try:
        with open(sdir / "build.log", "w") as log:
            # --out keeps the scenario JSON with this run instead of overwriting scenarios/*.json
            rc = subprocess.call(cmd_py + ["airsim_scenarios.py", "--scenario", scen, "--out", str(sdir)],
                                 cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=BUILD_TIMEOUT_S)
        if rc:
            return rc
        budget = episodes * (max_steps * SEC_PER_STEP_BUDGET + EPISODE_OVERHEAD_S)
        with open(sdir / "eval.log", "w") as log:
            return subprocess.call(cmd_py + ["airsim_transfer_eval.py", "--model", model, "--episodes", str(episodes),
                                             "--goals", f"{goal[0]:g},{goal[1]:g}", "--vehicle", "Drone1",
                                             "--deterministic", "--max-steps", str(max_steps), "--record-flight",
                                             "--out", str(sdir)],
                                   cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=budget)
    except subprocess.TimeoutExpired as e:
        print(f"[{scen}] TIMEOUT after {e.timeout:.0f}s -- simulator probably hung; restart Blocks", flush=True)
        return 124


def sim_faults(sdir: Path) -> dict[str, str]:
    """Episodes whose outcome reflects a simulator fault rather than the policy.

    - grounded start: collision at step <= 1 with the drone still on the ground (takeoff failed)
    - altitude loss: the drone left the fixed -2 m altitude hold (z > -0.5 m NED) during the episode;
      the policy has no vertical control, so this is a simulator/vehicle fault (incl. sim self-reset)
    """
    faults: dict[str, str] = {}
    diag = sdir / "diagnostics.csv"
    if not diag.exists():
        return faults
    with open(diag) as f:
        rows = list(csv.DictReader(f))
    by_ep: dict[str, list[dict]] = {}
    for r in rows:
        by_ep.setdefault(r["episode"], []).append(r)
    for ep, rs in by_ep.items():
        zs = [float(r["z"]) for r in rs if r.get("z") not in (None, "")]
        if len(rs) <= 2 and any(int(float(r.get("collision") or 0)) for r in rs) and zs and max(zs) > GROUND_Z:
            faults[ep] = "grounded_start"
        elif zs and max(zs) > GROUND_Z:
            faults[ep] = "altitude_loss"
    return faults


def aggregate(out: Path) -> list[dict]:
    rows = []
    for res in sorted(out.glob("*/results.csv")):
        with open(res) as f:
            all_eps = list(csv.DictReader(f))
        faults = sim_faults(res.parent)
        eps = [e for e in all_eps if e["episode"] not in faults]
        summ = json.load(open(res.parent / "summary.json")) if (res.parent / "summary.json").exists() else {}
        n = len(eps)
        k = sum(int(e["success"]) for e in eps)
        lo, hi = wilson(k, n)
        rate = lambda key: sum(int(e[key]) for e in eps) / n if n else 0
        rows.append({"tier": "airsim", "scenario": res.parent.name, "episodes_run": len(all_eps),
                     "episodes_valid": n, "sim_fault_episodes": ";".join(f"{k_}:{v}" for k_, v in sorted(faults.items())),
                     "success_rate": k / n if n else 0, "success_ci_low": lo, "success_ci_high": hi,
                     "collision_rate": rate("collision"), "timeout_rate": rate("timeout"),
                     "failsafe_rate": rate("failsafe"),
                     "mean_steps": sum(float(e["steps"]) for e in eps) / n if n else 0,
                     "mean_path_length_m": sum(float(e["path_length"]) for e in eps) / n if n else 0,
                     "control_hz": summ.get("control_hz"), "model": summ.get("model")})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/ppo_avoid_dr/final.zip")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--scenarios", nargs="+", default=list(airsim_scenarios.SCENARIOS))
    ap.add_argument("--out", default="experiments/E0_baseline/airsim")
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()
    out = (REPO_ROOT / args.out).resolve()

    if not args.aggregate_only:
        if not rpc_up():
            sys.exit("AirSim RPC (localhost:41451) is not reachable. Start Blocks first; nothing was run.")
        # One simulator, one driver: two evals calling client.reset() on the same vehicle corrupt each other's
        # episodes (observed 2026-11-04: teleports, failed takeoffs, hung builds).
        try:
            fd = os.open(LOCK_FILE, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            sys.exit(f"Another AirSim eval appears to be running (lock {LOCK_FILE}: {LOCK_FILE.read_text().strip()}).\n"
                     f"Only one process may drive the simulator. If no eval is running, delete the lock file.")
        os.write(fd, f"pid={os.getpid()} started={time.strftime('%Y-%m-%d %H:%M:%S')}".encode())
        os.close(fd)
        try:
            before = sha256(REPO_ROOT / args.model)
            for scen in args.scenarios:
                print(f"[{scen}] building + {args.episodes} episodes ...", flush=True)
                rc = run_scenario(args.model, scen, args.episodes, args.max_steps, out)
                print(f"[{scen}] exit code {rc}", flush=True)
                if rc == 124 or not rpc_up():
                    print("Stopping: simulator unhealthy. Restart Blocks and rerun the remaining scenarios.",
                          flush=True)
                    break
            assert sha256(REPO_ROOT / args.model) == before, "checkpoint changed on disk"
        finally:
            LOCK_FILE.unlink(missing_ok=True)

    rows = aggregate(out)
    if rows:
        with open(out / "airsim_metrics.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        write_json({"tier": "airsim", "model": args.model, "rows": rows}, out / "airsim_summary.json")
    for r in rows:
        print(f"{r['scenario']:<12} n={r['episodes_valid']}/{r['episodes_run']} "
              f"faults=[{r['sim_fault_episodes']}] success {r['success_rate']:.0%} "
              f"[{r['success_ci_low']:.0%}-{r['success_ci_high']:.0%}] coll {r['collision_rate']:.0%} "
              f"timeout {r['timeout_rate']:.0%}")


if __name__ == "__main__":
    main()
