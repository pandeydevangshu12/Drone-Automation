"""Opt-in recorder for temporally aligned PPO/AirSim evaluation telemetry."""
import csv
import json
import os
import uuid
from collections import defaultdict
from datetime import datetime, timezone

FIELDS = [
    "step_id", "episode", "step", "observation_timestamp", "action_timestamp",
    "command_timestamp", "result_timestamp", "a0", "a1",
    "commanded_forward_velocity", "commanded_yaw_rate", "commanded_yaw_rate_deg_clockwise",
    "supervised_a0", "supervised_a1", "actual_command_a0", "actual_command_a1",
    "safety_shadow_mode", "safety_intervention", "safety_trigger",
    "safety_minimum_forward_depth", "supervised_forward_velocity",
    "controller_mode", "intervention_reason", "mode_elapsed_s",
    "normal_time_s", "caution_time_s", "emergency_time_s",
    "actual_command_forward_velocity", "actual_command_yaw_rate",
    "avoidance_direction", "right_clearance", "front_right_clearance",
    "front_clearance", "front_left_clearance", "left_clearance",
    "recovery_state", "recovery_event", "stuck_event",
    "probe_direction", "probe_yaw_command", "clearance_before_probe",
    "clearance_after_probe", "clearance_improvement", "probe_attempts",
    "probe_event", "collision_event", "final_controller_mode",
    "pre_position_x", "pre_position_y", "pre_position_z", "pre_world_vx", "pre_world_vy", "pre_world_vz",
    "pre_body_forward_velocity", "pre_body_right_velocity", "pre_yaw", "pre_pitch", "pre_roll",
    "pre_target_z", "pre_goal_distance", "pre_goal_bearing", "pre_heading_error", "pre_minimum_depth", "pre_left_depth",
    "pre_center_depth", "pre_right_depth", "post_position_x", "post_position_y", "post_position_z",
    "post_world_vx", "post_world_vy", "post_world_vz", "post_body_forward_velocity",
    "post_body_right_velocity", "post_yaw", "post_pitch", "post_roll", "post_target_z",
    "post_goal_distance", "post_goal_bearing", "post_heading_error", "post_minimum_depth", "post_left_depth",
    "post_center_depth", "post_right_depth", "reward", "collision", "failsafe",
    "goal_reached", "termination_reason", "collision_info_json", "observation_latency_ms", "inference_latency_ms",
    "perception_latency_ms", "command_latency_ms",
] + [f"obs_{i:02d}" for i in range(39)]   # exact 39-dim policy input at prediction time (Phase 2 WSP)


class PPOFlightRecorder:
    def __init__(self, root="airsim_results/ppo_flight_logs"):
        os.makedirs(root, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        self.run_id = f"flight_{stamp}_{uuid.uuid4().hex[:8]}"
        self.root = os.path.join(root, self.run_id)
        os.makedirs(self.root, exist_ok=False)
        self.rows = []
        self.safety_events = []

    def record(self, row):
        self.rows.append({key: row.get(key, "") for key in FIELDS})

    def record_safety_event(self, row):
        self.safety_events.append(dict(row))

    def close(self):
        if not self.rows:
            return None
        csv_path = os.path.join(self.root, f"{self.run_id}.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader(); writer.writerows(self.rows)
        self._plot()
        if self.safety_events:
            event_path = os.path.join(self.root, "safety_events.csv")
            event_fields = ["step_id", "episode", "step", "action_timestamp",
                            "a0", "a1", "supervised_a0", "supervised_a1",
                            "intervention", "trigger", "minimum_forward_depth"]
            event_fields += ["probe_direction", "probe_yaw_command", "clearance_before_probe",
                             "clearance_after_probe", "clearance_improvement", "probe_attempts",
                             "probe_event", "collision_event", "final_controller_mode"]
            with open(event_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=event_fields)
                writer.writeheader()
                writer.writerows({key: row.get(key, "") for key in event_fields}
                                 for row in self.safety_events)
        with open(os.path.join(self.root, "summary.json"), "w") as f:
            json.dump({"run_id": self.run_id, "rows": len(self.rows),
                       "episodes": sorted({r["episode"] for r in self.rows}), "csv": csv_path}, f, indent=2)
        return csv_path

    def _plot(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        by_episode = defaultdict(list)
        for row in self.rows:
            by_episode[row["episode"]].append(row)

        def save(name, title, ylabel, series):
            fig, ax = plt.subplots(figsize=(10, 4))
            for ep, rows in by_episode.items():
                t0 = float(rows[0]["action_timestamp"])
                t = [float(r["action_timestamp"]) - t0 for r in rows]
                for key, label, color in series:
                    ax.plot(t, [float(r[key]) for r in rows], label=f"ep {ep} {label}", color=color, alpha=0.8)
            ax.set_title(title); ax.set_xlabel("Action time from episode start (s)"); ax.set_ylabel(ylabel)
            ax.grid(alpha=0.3); ax.legend(fontsize=8, ncol=2)
            fig.tight_layout(); fig.savefig(os.path.join(self.root, name), dpi=130); plt.close(fig)

        save("ppo_actions.png", "PPO actions", "Action", [("a0", "a0", "tab:blue"), ("a1", "a1", "tab:orange")])
        save("velocities.png", "Forward and lateral velocity", "Velocity (m/s)", [
            ("post_body_forward_velocity", "post forward", "tab:green"),
            ("post_body_right_velocity", "post right", "tab:red")])
        save("attitude.png", "Yaw, pitch and roll", "Angle (deg)", [
            ("post_yaw", "post yaw", "tab:blue"), ("post_pitch", "post pitch", "tab:orange"),
            ("post_roll", "post roll", "tab:green")])
        save("goal_distance.png", "Goal distance", "Distance (m)", [("post_goal_distance", "post goal distance", "tab:purple")])
        save("minimum_depth.png", "Minimum obstacle depth", "Depth (m)", [
            ("post_minimum_depth", "minimum", "tab:red"), ("post_left_depth", "left", "tab:blue"),
            ("post_center_depth", "center", "tab:green"), ("post_right_depth", "right", "tab:orange")])
        save("altitude.png", "Altitude against target altitude", "NED Z (m)", [
            ("post_position_z", "post z", "tab:blue"), ("post_target_z", "target z", "tab:orange")])
