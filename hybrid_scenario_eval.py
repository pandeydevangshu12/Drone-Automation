"""Deterministic synthetic benchmark for Original PPO, Hybrid V1 and V2.

This is a controller-level simulation using fixed PPO-like actions and
geometric rays. It does not connect to AirSim or any hardware.
"""
import argparse
import csv
import json
import math
import os
from dataclasses import dataclass

import numpy as np

from avoid_env import VMAX, WMAX
from hybrid_controller import HybridController, HybridV22Controller


@dataclass(frozen=True)
class Scenario:
    name: str
    goal_x: float
    obstacles: tuple


SCENARIOS = {
    "open_space": Scenario("open_space", 12.0, ()),
    "single_pillar": Scenario("single_pillar", 12.0, ((5.0, 0.0, 0.55),)),
    "multiple_pillars": Scenario("multiple_pillars", 12.0,
                                  ((4.0, 0.0, 0.55), (7.0, 1.5, 0.55), (9.5, -1.5, 0.55))),
    "narrow_corridor": Scenario("narrow_corridor", 12.0,
                                 ((6.0, -1.35, 0.6), (6.0, 1.35, 0.6))),
    "wall_obstacle": Scenario("wall_obstacle", 12.0,
                              tuple((6.0, y, 0.5) for y in np.linspace(-3.0, 3.0, 9))),
}


class LegacyV1:
    """Small frozen reproduction of the prior speed-only V1 behavior."""
    def __init__(self):
        self.interventions = 0

    def propose(self, action, rays, state, now):
        final = np.asarray(action, dtype=np.float32).copy()
        minimum = float(np.min(np.asarray(rays)))
        if minimum <= 0.8:
            final[0] = min(final[0], -1.0)
        elif minimum < 2.0:
            allowed = 3.0 * (minimum - 0.8) / 1.2
            final[0] = min(final[0], 2.0 * allowed / VMAX - 1.0)
        changed = not np.allclose(final, action)
        self.interventions += int(changed)
        return final, changed, "v1_speed_limit" if changed else "ppo_action", "NONE", "", ""


def depth_rays(x, y, yaw, obstacles, max_range=8.0):
    rays = np.full(32, max_range, dtype=np.float32)
    for i in range(32):
        # Existing project convention: ray 0 is right, ray 31 is left.
        ray_angle = (15.5 - i) * math.radians(66.0) / 31.0
        for ox, oy, radius in obstacles:
            distance = math.hypot(ox - x, oy - y)
            bearing = math.atan2(oy - y, ox - x) - yaw
            bearing = math.atan2(math.sin(bearing), math.cos(bearing))
            if abs(bearing - ray_angle) <= math.radians(66.0) / 32.0:
                rays[i] = min(rays[i], max(0.05, distance - radius))
    return rays


def ppo_action(_step, _scenario):
    return np.array([1.0, 0.0], dtype=np.float32)


def run(scenario, controller_name, steps, dt):
    controller = (HybridV22Controller() if controller_name == "Hybrid PPO V2.2" else
                  HybridController() if controller_name == "Hybrid PPO V2" else
                  LegacyV1() if controller_name == "Hybrid PPO V1" else None)
    x = y = yaw = 0.0
    path_length = 0.0
    minimum_clearance = float("inf")
    interventions = recovery_events = stuck_events = probe_attempts = 0
    outcome = "timeout"
    for step in range(steps):
        action = ppo_action(step, scenario)
        rays = depth_rays(x, y, yaw, scenario.obstacles)
        clearance = min((math.hypot(ox - x, oy - y) - radius for ox, oy, radius in scenario.obstacles), default=8.0)
        minimum_clearance = min(minimum_clearance, clearance)
        goal_distance = max(0.0, scenario.goal_x - x)
        goal_forward = math.cos(yaw) * (scenario.goal_x - x) + math.sin(yaw) * (-y)
        goal_left = math.sin(yaw) * (scenario.goal_x - x) - math.cos(yaw) * (-y)
        state = {"position_x": x, "position_y": y, "yaw": yaw,
                 "goal_distance": math.hypot(scenario.goal_x - x, -y),
                 "heading_error": math.atan2(goal_left, goal_forward)}
        if controller_name in ("Hybrid PPO V2", "Hybrid PPO V2.2"):
            d = controller.propose(action, rays, state, now=step * dt)
            command, intervention = d.final_action, d.intervention
            recovery_events += int(d.recovery_event in ("recovery_entered", "stuck_reassessment", "recovery_timeout"))
            stuck_events += int(d.stuck_event != "")
            probe_attempts = max(probe_attempts, d.probe_attempts)
        elif controller_name == "Hybrid PPO V1":
            command, intervention, _, _, recovery_event, stuck_event = controller.propose(action, rays, state, step * dt)
            recovery_events += int(bool(recovery_event)); stuck_events += int(bool(stuck_event))
        else:
            command, intervention = action, False
        interventions += int(intervention)
        speed = (float(command[0]) + 1.0) * 0.5 * VMAX
        # Match AirSim's mapping: positive PPO yaw is left, while NED yaw is
        # clockwise-positive, so the world yaw angle decreases.
        yaw -= float(command[1]) * WMAX * dt
        nx, ny = x + speed * math.cos(yaw) * dt, y + speed * math.sin(yaw) * dt
        path_length += math.hypot(nx - x, ny - y)
        x, y = nx, ny
        if any(math.hypot(ox - x, oy - y) <= radius for ox, oy, radius in scenario.obstacles):
            outcome = "collision"; break
        if x >= scenario.goal_x:
            outcome = "success"; break
    return {
        "scenario": scenario.name, "controller": controller_name,
        "success": int(outcome == "success"), "collision": int(outcome == "collision"),
        "timeout": int(outcome == "timeout"), "outcome": outcome,
        "completion_time_s": (step + 1) * dt, "path_length_m": path_length,
        "minimum_obstacle_clearance_m": minimum_clearance,
        "safety_interventions": interventions, "recovery_events": recovery_events,
        "stuck_events": stuck_events, "probe_attempts": probe_attempts, "steps": step + 1,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", default="all", help="comma-separated names or all")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--out", default="airsim_results/hybrid_scenario_benchmark_v2")
    args = parser.parse_args()
    names = list(SCENARIOS) if args.scenarios == "all" else [x.strip() for x in args.scenarios.split(",")]
    unknown = [x for x in names if x not in SCENARIOS]
    if unknown or args.steps <= 0 or args.dt <= 0:
        parser.error(f"invalid scenarios or timing: {unknown}")
    controllers = ("Original PPO", "Hybrid PPO V1", "Hybrid PPO V2", "Hybrid PPO V2.2")
    rows = [run(SCENARIOS[name], controller, args.steps, args.dt)
            for name in names for controller in controllers]
    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, "benchmark.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    aggregates = {}
    for controller in controllers:
        group = [r for r in rows if r["controller"] == controller]
        aggregates[controller] = {
            "success_rate": float(np.mean([r["success"] for r in group])),
            "collision_rate": float(np.mean([r["collision"] for r in group])),
            "timeout_rate": float(np.mean([r["timeout"] for r in group])),
            "mean_completion_time_s": float(np.mean([r["completion_time_s"] for r in group])),
            "mean_path_length_m": float(np.mean([r["path_length_m"] for r in group])),
            "mean_minimum_clearance_m": float(np.mean([r["minimum_obstacle_clearance_m"] for r in group])),
            "safety_interventions": int(sum(r["safety_interventions"] for r in group)),
            "recovery_events": int(sum(r["recovery_events"] for r in group)),
            "stuck_events": int(sum(r["stuck_events"] for r in group)),
            "probe_attempts": int(sum(r["probe_attempts"] for r in group)),
        }
    summary = {"scenarios": names, "simulation_only": True, "ppo_weights_modified": False,
               "metrics_by_controller": aggregates, "rows": rows}
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(csv_path); print(json.dumps(aggregates, indent=2))


if __name__ == "__main__":
    main()
