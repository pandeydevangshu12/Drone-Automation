"""Pilot comparison of original and fine-tuned AirSim PPO checkpoints."""
import argparse
import csv
import json
import math
import os
import statistics
import subprocess
import sys


def wilson(successes, total, z=1.959963984540054):
    if total == 0:
        return [0.0, 0.0]
    p = successes / total
    den = 1.0 + z * z / total
    centre = (p + z * z / (2.0 * total)) / den
    half = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / den
    return [centre - half, centre + half]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--original", default="runs/ppo_avoid_dr/final.zip")
    p.add_argument("--finetuned", default="runs/ppo_airsim_finetuned/final.zip")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--goals", default="10,0")
    p.add_argument("--out", default="airsim_results/comparison")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    all_rows = []
    for label, model in (("original", args.original), ("finetuned", args.finetuned)):
        if not os.path.exists(model):
            print(f"Skipping {label}; missing {model}")
            continue
        run_out = os.path.join(args.out, label)
        command = [sys.executable, "airsim_transfer_eval.py", "--model", model,
                   "--episodes", str(args.episodes), "--goals", args.goals,
                   "--vehicle", "Drone1", "--deterministic", "--out", run_out]
        subprocess.run(command, check=True)
        with open(os.path.join(run_out, "results.csv"), newline="") as f:
            for row in csv.DictReader(f):
                row["model"] = label
                all_rows.append(row)
    if not all_rows:
        raise SystemExit("No model results were available")
    with open(os.path.join(args.out, "comparison.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader(); writer.writerows(all_rows)
    summary = {}
    for label in sorted({r["model"] for r in all_rows}):
        rows = [r for r in all_rows if r["model"] == label]
        successes = sum(int(r["success"]) for r in rows)
        summary[label] = {"episodes": len(rows), "successes": successes,
                          "success_rate": successes / len(rows),
                          "wilson_95": wilson(successes, len(rows)),
                          "collision_rate": statistics.mean(int(r["collision"]) for r in rows),
                          "timeout_rate": statistics.mean(int(r["timeout"]) for r in rows),
                          "failsafe_rate": statistics.mean(int(r["failsafe"]) for r in rows),
                          "mean_path_length": statistics.mean(float(r["path_length"]) for r in rows)}
    with open(os.path.join(args.out, "comparison_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
