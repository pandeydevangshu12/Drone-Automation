"""Deterministic PPO transfer evaluation in the real AirSim Blocks simulator."""
import argparse
import csv
import json
import math
import os
import statistics
import time

import numpy as np
from stable_baselines3 import PPO

from airsim_env import AirSimAvoidEnv
from avoid_env import VMAX, WMAX
from depth_adapter import MAX_RANGE, depth_to_rays
from ppo_flight_recorder import PPOFlightRecorder
from safety_supervisor import ObstacleSafetySupervisor
from hybrid_controller import (CAUTION, EMERGENCY, NORMAL, HybridController,
                                HybridV22Controller)


def parse_goals(value):
    return [tuple(float(x) for x in part.split(",")) for part in value.split(";")]


def validate_model(model, env):
    if model.observation_space != env.observation_space:
        raise ValueError(f"observation-space mismatch: model={model.observation_space}, env={env.observation_space}")
    if model.action_space != env.action_space:
        raise ValueError(f"action-space mismatch: model={model.action_space}, env={env.action_space}")


def snapshot_environment(env):
    """Snapshot the observation-aligned state already held by AirSimAvoidEnv."""
    state = env.last_state
    if state is None:
        env.read_state()
        state = env.last_state
    yaw = state["yaw"]
    pos = np.array([state["position_x"], state["position_y"]], dtype=np.float64)
    rel = env.goal - pos
    distance = float(np.linalg.norm(rel))
    forward = math.cos(yaw) * rel[0] + math.sin(yaw) * rel[1]
    left = math.sin(yaw) * rel[0] - math.cos(yaw) * rel[1]
    rays = np.asarray(env._rays, dtype=float).copy()
    body_forward = math.cos(yaw) * state["world_vx"] + math.sin(yaw) * state["world_vy"]
    body_right = -math.sin(yaw) * state["world_vx"] + math.cos(yaw) * state["world_vy"]
    return {
        **state,
        "body_forward_velocity": body_forward,
        "body_right_velocity": body_right,
        "target_z": env.z,
        "goal_distance": distance,
        "goal_bearing": math.atan2(left, forward),
        "heading_error": math.atan2(left, forward),
        "minimum_depth": float(rays.min()),
        "left_depth": float(rays[-1]),
        "center_depth": float(rays[len(rays) // 2]),
        "right_depth": float(rays[0]),
        "observation_timestamp": env.last_observation_timestamp,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="runs/ppo_avoid_dr/final.zip")
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--goals", default="10,0")
    p.add_argument("--vehicle", default="Drone1")
    p.add_argument("--altitude", type=float, default=-2.0)
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument("--depth-type", choices=["planar", "perspective"], default="planar")
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--out", default="airsim_results")
    p.add_argument("--diagnostics", action="store_true", help="write per-step Z/control diagnostics")
    p.add_argument("--record-flight", action="store_true", help="record synchronized PPO/AirSim flight telemetry")
    p.add_argument("--safety-shadow", action="store_true",
                   help="propose obstacle-safe actions and log them without changing AirSim commands")
    p.add_argument("--safety-distance", type=float, default=2.0)
    p.add_argument("--safety-emergency-distance", type=float, default=0.8)
    p.add_argument("--safety-corridor-start", type=int, default=0)
    p.add_argument("--safety-corridor-end", type=int, default=26)
    p.add_argument("--hybrid-shadow", action="store_true",
                   help="run hybrid controller in shadow mode; PPO action is sent to AirSim")
    p.add_argument("--hybrid-control", action="store_true",
                   help="simulation-only opt-in: send hybrid proposal to AirSim")
    p.add_argument("--hybrid-version", choices=["v2", "v2.2"], default="v2",
                   help="hybrid controller version; default preserves V2 behavior")
    p.add_argument("--hybrid-recovery-distance", type=float, default=2.5)
    p.add_argument("--hybrid-emergency-recovery-distance", type=float, default=1.2)
    p.add_argument("--hybrid-caution-speed", type=float, default=1.5)
    p.add_argument("--hybrid-front-threshold", type=float, default=2.0)
    p.add_argument("--hybrid-side-clearance", type=float, default=1.2)
    p.add_argument("--hybrid-avoidance-speed", type=float, default=0.8)
    p.add_argument("--hybrid-avoidance-yaw", type=float, default=0.55)
    p.add_argument("--hybrid-direction-commitment", type=float, default=1.0)
    p.add_argument("--hybrid-stuck-window", type=int, default=8)
    p.add_argument("--hybrid-recovery-timeout", type=float, default=4.0)
    p.add_argument("--hybrid-probe-yaw", type=float, default=0.60)
    p.add_argument("--hybrid-probe-duration", type=float, default=0.80)
    p.add_argument("--hybrid-max-probe-attempts", type=int, default=2)
    p.add_argument("--hybrid-min-clearance-improvement", type=float, default=0.15)
    p.add_argument("--hybrid-probe-timeout", type=float, default=1.0)
    p.add_argument("--hybrid-probe-trigger-distance", type=float, default=4.0)
    p.add_argument("--hybrid-goal-slowdown-distance", type=float, default=5.0)
    p.add_argument("--hybrid-goal-stop-distance", type=float, default=0.85)
    args = p.parse_args()
    if args.hybrid_shadow and args.hybrid_control:
        p.error("--hybrid-shadow and --hybrid-control are mutually exclusive")
    goals = parse_goals(args.goals)
    os.makedirs(args.out, exist_ok=True)

    model = PPO.load(args.model, device="cpu")
    env = AirSimAvoidEnv(goal=goals[0], vehicle_name=args.vehicle, altitude=args.altitude,
                         depth_type=args.depth_type, max_steps=args.max_steps, realtime=True)
    validate_model(model, env)

    rows, trajectory_rows, inference_ms, perception_ms, loop_ms = [], [], [], [], []
    diagnostic_rows = []
    lifecycle_rows = []
    recorder = PPOFlightRecorder() if args.record_flight else None
    supervisor = (ObstacleSafetySupervisor(
        safety_distance=args.safety_distance,
        emergency_distance=args.safety_emergency_distance,
        corridor_start=args.safety_corridor_start,
        corridor_end=args.safety_corridor_end,
    ) if args.safety_shadow else None)
    hybrid_cls = HybridV22Controller if args.hybrid_version == "v2.2" else HybridController
    hybrid_kwargs = dict(
        safety_distance=args.safety_distance,
        emergency_distance=args.safety_emergency_distance,
        recovery_distance=args.hybrid_recovery_distance,
        emergency_recovery_distance=args.hybrid_emergency_recovery_distance,
        caution_speed_limit=args.hybrid_caution_speed,
        front_obstacle_threshold=args.hybrid_front_threshold,
        minimum_side_clearance=args.hybrid_side_clearance,
        avoidance_forward_speed=args.hybrid_avoidance_speed,
        avoidance_yaw_magnitude=args.hybrid_avoidance_yaw,
        direction_commitment_s=args.hybrid_direction_commitment,
        stuck_detection_window=args.hybrid_stuck_window,
        recovery_timeout_s=args.hybrid_recovery_timeout,
        corridor_start=args.safety_corridor_start,
        corridor_end=args.safety_corridor_end,
    )
    if args.hybrid_version == "v2.2":
        hybrid_kwargs.update(probe_yaw_magnitude=args.hybrid_probe_yaw,
                             probe_duration_s=args.hybrid_probe_duration,
                             max_probe_attempts=args.hybrid_max_probe_attempts,
                             min_clearance_improvement=args.hybrid_min_clearance_improvement,
                             probe_timeout_s=args.hybrid_probe_timeout,
                             probe_trigger_distance=args.hybrid_probe_trigger_distance,
                             goal_slowdown_distance=args.hybrid_goal_slowdown_distance,
                             goal_stop_distance=args.hybrid_goal_stop_distance)
    hybrid = (hybrid_cls(**hybrid_kwargs)
              if (args.hybrid_shadow or args.hybrid_control) else None)
    flight_step_id = 0
    try:
        for goal_index, goal in enumerate(goals):
            for episode in range(args.episodes):
                obs, info = env.reset(seed=goal_index * 1000 + episode, options={"goal": goal})
                lifecycle_rows.append({"event": "reset", "goal": f"{goal[0]:g},{goal[1]:g}",
                                       "episode": episode, "target_altitude_z": env.z,
                                       "landing_command_issued": 0,
                                       "calls": "reset;enableApiControl(True);armDisarm(True);takeoffAsync;moveToZAsync;hoverAsync"})
                print(f"RESET: client.reset -> enableApiControl(True) -> armDisarm(True) -> "
                      f"takeoffAsync -> moveToZAsync(z={env.z}) -> hoverAsync", flush=True)
                if not np.isfinite(obs).all() or not env.observation_space.contains(obs):
                    raise ValueError("invalid initial observation")
                if goal_index == 0 and episode == 0:
                    image, _ = env._read_depth()
                    if image is not None:
                        rays, conf = depth_to_rays(image, kind=args.depth_type)
                        np.save(os.path.join(args.out, "depth_debug.npy"), rays)
                        try:
                            import matplotlib
                            matplotlib.use("Agg")
                            import matplotlib.pyplot as plt
                            plt.figure(figsize=(8, 3))
                            plt.plot(np.arange(len(rays)), rays)
                            plt.ylim(0, MAX_RANGE)
                            plt.xlabel("Ray index (0 right -> 31 left)")
                            plt.ylabel("Range (m)")
                            plt.title(f"AirSim depth rays ({args.depth_type}), confidence={conf.mean():.2f}")
                            plt.tight_layout()
                            plt.savefig(os.path.join(args.out, "depth_debug.png"), dpi=120)
                            plt.close()
                        except Exception:
                            pass
                start = time.perf_counter()
                steps = 0
                path_length = 0.0
                outcome = "timeout"
                while steps < args.max_steps:
                    pre = snapshot_environment(env)
                    observation_latency_ms = env.last_observation_latency_ms
                    perception_latency_ms = env.last_perception_latency_ms
                    t0 = time.perf_counter()
                    policy_obs = np.asarray(obs, dtype=np.float32).copy()   # logged only (Phase 2 WSP telemetry)
                    action, _ = model.predict(obs, deterministic=args.deterministic)
                    action = np.asarray(action, dtype=np.float32).reshape(-1)
                    inference_latency_ms = (time.perf_counter() - t0) * 1000.0
                    inference_ms.append(inference_latency_ms)
                    action_timestamp = time.time()
                    safety_decision = (supervisor.propose(action, env._rays)
                                       if supervisor is not None else None)
                    hybrid_state = {**(env.last_state or {}),
                                    "goal_distance": pre["goal_distance"],
                                    "heading_error": pre["heading_error"]}
                    hybrid_decision = (hybrid.propose(action, env._rays, hybrid_state)
                                       if hybrid is not None else None)
                    command_action = (hybrid_decision.final_action
                                      if args.hybrid_control and hybrid_decision is not None else action)
                    if hybrid_decision is not None and hybrid_decision.intervention:
                        print(f"HYBRID {'CONTROL' if args.hybrid_control else 'SHADOW'} "
                              f"step={flight_step_id} mode={hybrid_decision.mode} "
                              f"reason={hybrid_decision.reason} "
                              f"original={hybrid_decision.ppo_action.tolist()} "
                              f"proposed={hybrid_decision.final_action.tolist()} "
                              f"min_depth={hybrid_decision.minimum_depth:.2f}m", flush=True)
                    if safety_decision is not None and safety_decision.intervention:
                        print(f"SAFETY SHADOW step={flight_step_id} trigger={safety_decision.trigger} "
                              f"original={safety_decision.original_action.tolist()} "
                              f"proposed={safety_decision.supervised_action.tolist()} "
                              f"min_depth={safety_decision.minimum_forward_depth:.2f}m", flush=True)
                    previous = env._last_pos.copy()
                    t1 = time.perf_counter()
                    obs, reward, terminated, truncated, info = env.step(command_action)
                    perception_ms.append((time.perf_counter() - t1) * 1000.0)
                    loop_ms.append(info["loop_ms"])
                    current = env._last_pos.copy()
                    post = snapshot_environment(env)
                    state_pos = np.array([post["position_x"], post["position_y"]])
                    state_vel = np.array([post["world_vx"], post["world_vy"]])
                    kinematics = env.client.getMultirotorState(vehicle_name=env.vehicle).kinematics_estimated
                    v_cmd = (float(action[0]) + 1.0) * 0.5 * VMAX
                    yaw_rate_rad_left = float(action[1]) * WMAX
                    yaw_rate_deg_clockwise = -yaw_rate_rad_left * 180.0 / np.pi
                    if recorder is not None:
                        recorder.record({
                            "step_id": flight_step_id,
                            "episode": goal_index * args.episodes + episode,
                            "step": steps,
                            "observation_timestamp": pre["observation_timestamp"],
                            "action_timestamp": action_timestamp,
                            "command_timestamp": env.last_command_timestamp,
                            "result_timestamp": post["observation_timestamp"],
                            "a0": float(action[0]), "a1": float(action[1]),
                            "commanded_forward_velocity": v_cmd,
                            "commanded_yaw_rate": yaw_rate_rad_left,
                            "commanded_yaw_rate_deg_clockwise": yaw_rate_deg_clockwise,
                            "supervised_a0": (float(hybrid_decision.final_action[0])
                                              if hybrid_decision is not None else
                                              (float(safety_decision.supervised_action[0])
                                               if safety_decision is not None else float(action[0]))),
                            "supervised_a1": (float(hybrid_decision.final_action[1])
                                              if hybrid_decision is not None else
                                              (float(safety_decision.supervised_action[1])
                                               if safety_decision is not None else float(action[1]))),
                            "actual_command_a0": float(command_action[0]),
                            "actual_command_a1": float(command_action[1]),
                            "safety_shadow_mode": int(safety_decision is not None),
                            "safety_intervention": (int(hybrid_decision.intervention)
                                                     if hybrid_decision is not None else
                                                     (int(safety_decision.intervention)
                                                      if safety_decision is not None else 0)),
                            "safety_trigger": (hybrid_decision.reason
                                                if hybrid_decision is not None else
                                                (safety_decision.trigger
                                                 if safety_decision is not None else "disabled")),
                            "safety_minimum_forward_depth": (hybrid_decision.minimum_depth
                                                              if hybrid_decision is not None else
                                                              (safety_decision.minimum_forward_depth
                                                               if safety_decision is not None else "")),
                            "supervised_forward_velocity": ((float(hybrid_decision.final_action[0]) + 1.0) * 0.5 * VMAX
                                                             if hybrid_decision is not None else
                                                             (safety_decision.supervised_forward_speed
                                                              if safety_decision is not None else v_cmd)),
                            "controller_mode": (hybrid_decision.mode if hybrid_decision is not None else "DISABLED"),
                            "intervention_reason": (hybrid_decision.reason if hybrid_decision is not None else "disabled"),
                            "mode_elapsed_s": (hybrid_decision.mode_elapsed_s if hybrid_decision is not None else ""),
                            "normal_time_s": (hybrid_decision.mode_time_s[NORMAL] if hybrid_decision is not None else ""),
                            "caution_time_s": (hybrid_decision.mode_time_s[CAUTION] if hybrid_decision is not None else ""),
                            "emergency_time_s": (hybrid_decision.mode_time_s[EMERGENCY] if hybrid_decision is not None else ""),
                            "actual_command_forward_velocity": (float(command_action[0]) + 1.0) * 0.5 * VMAX,
                            "actual_command_yaw_rate": float(command_action[1]) * WMAX,
                            "avoidance_direction": (hybrid_decision.avoidance_direction if hybrid_decision is not None else "NONE"),
                            "right_clearance": (hybrid_decision.right_clearance if hybrid_decision is not None else ""),
                            "front_right_clearance": (hybrid_decision.front_right_clearance if hybrid_decision is not None else ""),
                            "front_clearance": (hybrid_decision.front_clearance if hybrid_decision is not None else ""),
                            "front_left_clearance": (hybrid_decision.front_left_clearance if hybrid_decision is not None else ""),
                            "left_clearance": (hybrid_decision.left_clearance if hybrid_decision is not None else ""),
                            "recovery_state": (hybrid_decision.recovery_state if hybrid_decision is not None else "NONE"),
                            "recovery_event": (hybrid_decision.recovery_event if hybrid_decision is not None else ""),
                            "stuck_event": (hybrid_decision.stuck_event if hybrid_decision is not None else ""),
                            "probe_direction": (hybrid_decision.probe_direction if hybrid_decision is not None else "NONE"),
                            "probe_yaw_command": (hybrid_decision.probe_yaw_command if hybrid_decision is not None else 0.0),
                            "clearance_before_probe": (hybrid_decision.clearance_before_probe if hybrid_decision is not None else ""),
                            "clearance_after_probe": (hybrid_decision.clearance_after_probe if hybrid_decision is not None else ""),
                            "clearance_improvement": (hybrid_decision.clearance_improvement if hybrid_decision is not None else ""),
                            "probe_attempts": (hybrid_decision.probe_attempts if hybrid_decision is not None else 0),
                            "probe_event": (hybrid_decision.probe_event if hybrid_decision is not None else ""),
                            "collision_event": (hybrid_decision.collision_event if hybrid_decision is not None else ""),
                            "final_controller_mode": (hybrid_decision.final_controller_mode if hybrid_decision is not None else "DISABLED"),
                            **{f"pre_{key}": (math.degrees(value) if key in ("yaw", "pitch", "roll") else value)
                               for key, value in pre.items() if key != "observation_timestamp"},
                            **{f"post_{key}": (math.degrees(value) if key in ("yaw", "pitch", "roll") else value)
                               for key, value in post.items() if key != "observation_timestamp"},
                            "reward": reward,
                            "collision": int(bool(info["collision"])),
                            "goal_reached": int(bool(info["success"])),
                            "failsafe": int(bool(info["failsafe"])),
                            "termination_reason": info.get("termination_reason", ""),
                            "collision_info_json": info.get("collision_info_json", "{}"),
                            "observation_latency_ms": observation_latency_ms,
                            "inference_latency_ms": inference_latency_ms,
                            "perception_latency_ms": perception_latency_ms,
                            "command_latency_ms": env.last_command_latency_ms,
                            **{f"obs_{i:02d}": float(v) for i, v in enumerate(policy_obs)},
                        })
                        if safety_decision is not None:
                            recorder.record_safety_event({
                                "step_id": flight_step_id,
                                "episode": goal_index * args.episodes + episode,
                                "step": steps,
                                "action_timestamp": action_timestamp,
                                "a0": float(action[0]), "a1": float(action[1]),
                                "supervised_a0": float(safety_decision.supervised_action[0]),
                                "supervised_a1": float(safety_decision.supervised_action[1]),
                                "intervention": int(safety_decision.intervention),
                                "trigger": safety_decision.trigger,
                                "minimum_forward_depth": safety_decision.minimum_forward_depth,
                                "probe_direction": "NONE", "probe_yaw_command": 0.0,
                                "clearance_before_probe": "", "clearance_after_probe": "",
                                "clearance_improvement": "", "probe_attempts": 0,
                                "probe_event": "", "collision_event": "",
                                "final_controller_mode": "SAFETY_SUPERVISOR",
                            })
                        elif hybrid_decision is not None:
                            recorder.record_safety_event({
                                "step_id": flight_step_id,
                                "episode": goal_index * args.episodes + episode,
                                "step": steps,
                                "action_timestamp": action_timestamp,
                                "a0": float(action[0]), "a1": float(action[1]),
                                "supervised_a0": float(hybrid_decision.final_action[0]),
                                "supervised_a1": float(hybrid_decision.final_action[1]),
                                "intervention": int(hybrid_decision.intervention),
                                "trigger": hybrid_decision.reason,
                                "minimum_forward_depth": hybrid_decision.minimum_depth,
                                "probe_direction": hybrid_decision.probe_direction,
                                "probe_yaw_command": hybrid_decision.probe_yaw_command,
                                "clearance_before_probe": hybrid_decision.clearance_before_probe,
                                "clearance_after_probe": hybrid_decision.clearance_after_probe,
                                "clearance_improvement": hybrid_decision.clearance_improvement,
                                "probe_attempts": hybrid_decision.probe_attempts,
                                "probe_event": hybrid_decision.probe_event,
                                "collision_event": hybrid_decision.collision_event,
                                "final_controller_mode": hybrid_decision.final_controller_mode,
                            })
                    diagnostic_rows.append({
                        "goal": f"{goal[0]:g},{goal[1]:g}", "episode": episode, "step": steps,
                        "x": state_pos[0], "y": state_pos[1], "z": kinematics.position.z_val,
                        "vx": state_vel[0], "vy": state_vel[1], "vz": kinematics.linear_velocity.z_val,
                        "target_altitude_z": env.z, "action_a0": action[0], "action_a1": action[1],
                        "actual_command_a0": command_action[0], "actual_command_a1": command_action[1],
                        "commanded_forward_velocity": (float(command_action[0]) + 1.0) * 0.5 * VMAX,
                        "commanded_yaw_rate_deg": -float(command_action[1]) * WMAX * 180.0 / math.pi,
                        "goal_distance": pre["goal_distance"], "goal_bearing": pre["goal_bearing"],
                        "heading_error": pre["heading_error"], "minimum_obstacle_distance": pre["minimum_depth"],
                        "controller_mode": (hybrid_decision.mode if hybrid_decision is not None else "DISABLED"),
                        "intervention_reason": (hybrid_decision.reason if hybrid_decision is not None else "disabled"),
                        "collision": int(bool(info["collision"])),
                        "goal_reached": int(bool(info["success"])),
                        "landing_command_issued": int(bool(env.landing_command_issued)),
                        "hover_command_issued": int(bool(env.last_hover_command)),
                        "terminated": int(bool(terminated)), "truncated": int(bool(truncated)),
                    })
                    path_length += float(np.linalg.norm(current - previous))
                    trajectory_rows.append({"goal": f"{goal[0]:g},{goal[1]:g}", "episode": episode,
                                            "step": steps, "north": current[0], "east": current[1],
                                            "distance": info["dist"], "reward": reward})
                    steps += 1
                    flight_step_id += 1
                    if info["collision"]:
                        outcome = "collision"
                    elif info["failsafe"]:
                        outcome = "failsafe"
                    elif info["success"]:
                        outcome = "success"
                    if terminated or truncated:
                        break
                rows.append({"episode": episode, "goal": f"{goal[0]:g},{goal[1]:g}", "outcome": outcome,
                             "steps": steps, "path_length": path_length, "final_distance": info["dist"],
                             "success": int(outcome == "success"), "collision": int(outcome == "collision"),
                             "timeout": int(outcome == "timeout"), "failsafe": int(outcome == "failsafe"),
                             "mean_inference_ms": statistics.mean(inference_ms[-steps:]) if steps else 0.0,
                             "mean_perception_ms": statistics.mean(perception_ms[-steps:]) if steps else 0.0,
                             "control_hz": 1000.0 / statistics.mean(loop_ms[-steps:]) if steps and statistics.mean(loop_ms[-steps:]) > 0 else 0.0})
                print(f"episode={episode} goal={goal} outcome={outcome} steps={steps} distance={info['dist']:.2f}", flush=True)
    finally:
        pre_land = env.client.getMultirotorState(vehicle_name=env.vehicle).kinematics_estimated
        lifecycle_rows.append({"event": "before_close", "goal": "", "episode": "",
                               "target_altitude_z": env.z, "landing_command_issued": 0,
                               "z": pre_land.position.z_val, "vz": pre_land.linear_velocity.z_val,
                               "calls": "hoverAsync pending;landAsync pending"})
        env.close()
        post_land = env.client.getMultirotorState(vehicle_name=env.vehicle).kinematics_estimated
        lifecycle_rows.append({"event": "after_close", "goal": "", "episode": "",
                               "target_altitude_z": env.z, "landing_command_issued": 1,
                               "z": post_land.position.z_val, "vz": post_land.linear_velocity.z_val,
                               "calls": "hoverAsync;landAsync;armDisarm(False);enableApiControl(False)"})
        print("CLOSE: hoverAsync -> landAsync -> armDisarm(False) -> enableApiControl(False)", flush=True)

    if recorder is not None:
        flight_log = recorder.close()
        print(f"Flight recording: {flight_log}", flush=True)

    if diagnostic_rows:
        with open(os.path.join(args.out, "diagnostics.csv"), "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(diagnostic_rows[0].keys()))
            writer.writeheader(); writer.writerows(diagnostic_rows)
    with open(os.path.join(args.out, "lifecycle.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=sorted({key for row in lifecycle_rows for key in row}))
        writer.writeheader(); writer.writerows(lifecycle_rows)

    with open(os.path.join(args.out, "results.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader(); writer.writerows(rows)
    with open(os.path.join(args.out, "trajectories.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(trajectory_rows[0].keys()))
        writer.writeheader(); writer.writerows(trajectory_rows)
    summary = {"episodes": len(rows), "success_rate": float(np.mean([r["success"] for r in rows])),
               "collision_rate": float(np.mean([r["collision"] for r in rows])),
               "timeout_rate": float(np.mean([r["timeout"] for r in rows])),
               "failsafe_rate": float(np.mean([r["failsafe"] for r in rows])),
               "mean_inference_ms": statistics.mean(inference_ms) if inference_ms else 0.0,
               "mean_perception_ms": statistics.mean(perception_ms) if perception_ms else 0.0,
               "control_hz": 1000.0 / statistics.mean(loop_ms) if loop_ms and statistics.mean(loop_ms) > 0 else 0.0,
               "model": args.model, "depth_type": args.depth_type, "vehicle": args.vehicle}
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        data = {}
        for r in trajectory_rows:
            data.setdefault((r["goal"], r["episode"]), []).append(r)
        plt.figure(figsize=(7, 7))
        for key, values in data.items():
            plt.plot([v["east"] for v in values], [v["north"] for v in values], label=str(key))
        plt.xlabel("East (m)"); plt.ylabel("North (m)"); plt.grid(alpha=0.3); plt.axis("equal")
        plt.legend(); plt.tight_layout(); plt.savefig(os.path.join(args.out, "trajectory_plot.png"), dpi=120); plt.close()
    except Exception as exc:
        print(f"plot skipped: {exc}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
