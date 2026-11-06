"""Paired, per-seed evaluation of many checkpoints on many synthetic cells, in parallel.

Writes one row per (checkpoint, condition, cell, seed) so candidates can be compared with the parent on
IDENTICAL episodes (McNemar). Tier: synthetic only.
"""
from __future__ import annotations

import csv
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from wsp.evaluation.synthetic_eval import SPLIT_OFFSET

_MODELS: dict = {}


def _task(args):
    ckpt_id, path, cond, cell, split, episodes = args
    import torch
    torch.set_num_threads(1)
    from wsp.common import load_ppo
    from wsp.evaluation.synthetic_eval import make_env, rollout
    if path not in _MODELS:
        _MODELS[path] = load_ppo(path)
    suite, name = cell.split(":")
    env = make_env(suite, name, cond)
    rows = []
    for i in range(episodes):
        seed = SPLIT_OFFSET[split] + i
        ep = rollout(_MODELS[path], env, seed, 1, False)[0]
        rows.append({"checkpoint": ckpt_id, "condition": cond, "cell": cell, "seed": seed,
                     "outcome": ep["outcome"], "steps": ep["steps"]})
    return rows


def evaluate(checkpoints: dict[str, str], jobs: list[tuple[str, str]], split: str, episodes: int,
             out_csv: Path, workers: int | None = None) -> list[dict]:
    """checkpoints: id -> path; jobs: list of (condition, cell). Appends to out_csv, skipping done work."""
    done = set()
    if out_csv.exists():
        for r in csv.DictReader(open(out_csv)):
            done.add((r["checkpoint"], r["condition"], r["cell"]))
    tasks = [(cid, p, cond, cell, split, episodes) for cid, p in checkpoints.items() for cond, cell in jobs
             if (cid, cond, cell) not in done]
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    new_file = not out_csv.exists()
    fields = ["checkpoint", "condition", "cell", "seed", "outcome", "steps"]
    if workers == 1:   # in-process: one torch runtime instead of two (low-memory machines)
        with open(out_csv, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            if new_file:
                w.writeheader()
            for k, t in enumerate(tasks, 1):
                w.writerows(_task(t))
                f.flush()
                if k % 20 == 0 or k == len(tasks):
                    print(f"  {k}/{len(tasks)} cells done", flush=True)
        return list(csv.DictReader(open(out_csv)))
    with open(out_csv, "a", newline="") as f, ProcessPoolExecutor(max_workers=workers) as ex:
        w = csv.DictWriter(f, fieldnames=fields)
        if new_file:
            w.writeheader()
        futs = [ex.submit(_task, t) for t in tasks]
        for k, fut in enumerate(as_completed(futs), 1):
            w.writerows(fut.result())
            f.flush()
            if k % 20 == 0 or k == len(futs):
                print(f"  {k}/{len(futs)} cells done", flush=True)
    return list(csv.DictReader(open(out_csv)))
