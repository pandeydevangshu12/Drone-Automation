"""Analyze the uploaded A/B/C AirSim movement data without changing PPO or controls."""
import csv
import math
import os
from collections import defaultdict


INPUT = "sysid_results/sysid.csv"
OUT = "movement_analysis"
VMAX = 3.0
WMAX = 1.5
COMMAND_DURATION = 0.3


def load_rows():
    with open(INPUT, newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key, value in list(row.items()):
            if key != "test":
                row[key] = float(value)
    return rows


def enrich(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["test"]].append(row)
    out = []
    for test, test_rows in grouped.items():
        for i, row in enumerate(test_rows):
            yaw = row["yaw_rad"]
            vf, vr = row["v_fwd"], row["v_right"]
            # Inverse of the body-to-world transform used by AirSimAvoidEnv:
            # v_fwd = cos(yaw)*vn + sin(yaw)*ve
            # v_right = -sin(yaw)*vn + cos(yaw)*ve
            vn = math.cos(yaw) * vf - math.sin(yaw) * vr
            ve = math.sin(yaw) * vf + math.cos(yaw) * vr
            dt = row["t"] - test_rows[i - 1]["t"] if i else float("nan")
            out.append({
                "test": test,
                "t": row["t"],
                "ppo_action_a0": "",
                "ppo_action_a1": "",
                "ppo_action_available": 0,
                "v_cmd_mps": row["v_cmd"],
                "w_cmd_rad_s_left_positive": row["w_cmd"],
                "commanded_forward_velocity_mps": row["v_cmd"],
                "commanded_yaw_rate_rad_s": row["w_cmd"],
                "command_derived_action_a0_not_ppo": row["v_cmd"] / VMAX * 2.0 - 1.0,
                "command_derived_action_a1_not_ppo": row["w_cmd"] / WMAX,
                "measured_forward_velocity_mps": vf,
                "measured_lateral_velocity_right_mps": vr,
                "measured_speed_mps": row["speed"],
                "world_velocity_north_derived_mps": vn,
                "world_velocity_east_derived_mps": ve,
                "yaw_rad": yaw,
                "yaw_deg": math.degrees(yaw),
                "measured_yaw_rate_left_positive_rad_s": row["w_left"],
                "pitch_deg": row["pitch_deg"],
                "target_altitude_z_m": -2.0,
                "actual_altitude_z_m": "",
                "altitude_telemetry_available": 0,
                "dt_s": dt,
                "command_duration_s": COMMAND_DURATION,
                "command_update_hz": 1.0 / dt if dt > 0 else "",
            })
    return out


def write_csv(rows):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "ppo_action_control_velocity_aligned.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def make_plots(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_test = defaultdict(list)
    for row in rows:
        by_test[row["test"]].append(row)
    colors = {"A": "tab:blue", "B": "tab:orange", "C": "tab:green"}

    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=False)
    for test, values in by_test.items():
        t = [r["t"] for r in values]
        c = colors.get(test, None)
        axes[0].plot(t, [r["measured_forward_velocity_mps"] for r in values], color=c, label=f"{test} forward measured")
        axes[0].plot(t, [r["commanded_forward_velocity_mps"] for r in values], "--", color=c, alpha=0.55, label=f"{test} forward command")
        axes[1].plot(t, [r["measured_lateral_velocity_right_mps"] for r in values], color=c, label=f"{test} lateral measured")
        axes[2].plot(t, [r["yaw_deg"] for r in values], color=c, label=f"{test} yaw")
    axes[0].set_ylabel("Forward velocity (m/s)")
    axes[1].set_ylabel("Right velocity (m/s)")
    axes[2].set_ylabel("Yaw (deg)")
    axes[2].set_xlabel("Time within test (s)")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, ncol=2)
    fig.suptitle("AirSim A/B/C movement data: velocity and yaw")
    fig.tight_layout()
    velocity_path = os.path.join(OUT, "forward_lateral_velocity_yaw.png")
    fig.savefig(velocity_path, dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=False)
    for test, values in by_test.items():
        t = [r["t"] for r in values]
        c = colors.get(test, None)
        axes[0].plot(t, [r["command_derived_action_a0_not_ppo"] for r in values], color=c,
                     label=f"{test} command-derived a0 (not PPO)")
        axes[1].plot(t, [r["command_derived_action_a1_not_ppo"] for r in values], color=c,
                     label=f"{test} command-derived a1 (not PPO)")
    axes[0].set_ylabel("Equivalent a0")
    axes[1].set_ylabel("Equivalent a1")
    axes[1].set_xlabel("Time within test (s)")
    for ax in axes:
        ax.set_ylim(-1.1, 1.1)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("PPO actions unavailable in A/B/C data; dashed-equivalent controls only")
    fig.tight_layout()
    action_path = os.path.join(OUT, "ppo_actions_over_time.png")
    fig.savefig(action_path, dpi=130)
    plt.close(fig)
    return velocity_path, action_path


def make_report(rows):
    by_test = defaultdict(list)
    for row in rows:
        by_test[row["test"]].append(row)
    lines = [
        "# Movement-data diagnosis",
        "",
        f"Input: `{INPUT}`",
        "",
        "## Data availability",
        "",
        "The A/B/C file is open-loop system-identification data generated by `airsim_sysid.py`. It contains `v_cmd` and `w_cmd`, not PPO action outputs. PPO action columns are therefore explicitly blank in the aligned CSV; command-derived normalized values are labeled as non-PPO equivalents.",
        "",
        "Raw altitude/Z telemetry is absent. The commanded target is known from the sysid script as NED z=-2.0 m, but actual altitude maintenance cannot be verified from this file.",
        "",
        "World-frame horizontal velocities are reconstructed algebraically from the recorded body-frame velocities and yaw; they are not raw world-velocity fields.",
        "",
        "## Per-test findings",
        "",
    ]
    for test in sorted(by_test):
        rs = by_test[test]
        dts = [rs[i]["t"] - rs[i - 1]["t"] for i in range(1, len(rs))]
        pitch_rates = [abs(rs[i]["pitch_deg"] - rs[i - 1]["pitch_deg"]) / dts[i - 1] for i in range(1, len(rs))]
        lines.append(f"### Test {test}")
        lines.append("")
        lines.append(f"- Samples: {len(rs)}; median timestep: {sorted(dts)[len(dts)//2]:.3f} s")
        lines.append(f"- Commanded forward range: {min(r['v_cmd_mps'] for r in rs):.2f} to {max(r['v_cmd_mps'] for r in rs):.2f} m/s")
        lines.append(f"- Commanded yaw range: {min(r['w_cmd_rad_s_left_positive'] for r in rs):.2f} to {max(r['w_cmd_rad_s_left_positive'] for r in rs):.2f} rad/s")
        lines.append(f"- Measured forward range: {min(r['measured_forward_velocity_mps'] for r in rs):.2f} to {max(r['measured_forward_velocity_mps'] for r in rs):.2f} m/s")
        lines.append(f"- Measured lateral speed maximum: {max(abs(r['measured_lateral_velocity_right_mps']) for r in rs):.2f} m/s")
        lines.append(f"- Pitch range: {min(r['pitch_deg'] for r in rs):.1f} to {max(r['pitch_deg'] for r in rs):.1f} deg")
        lines.append(f"- Maximum sampled pitch-change rate: {max(pitch_rates):.1f} deg/s")
        lines.append("")
    lines += [
        "## Diagnosis",
        "",
        "### Confirmed from the data",
        "",
        "- Tests A/B/C do not contain PPO actions, so PPO action extraction for these tests is impossible without a new PPO diagnostic recording.",
        "- Commands were sampled every 0.1 s, approximately 10 Hz.",
        "- The sysid command lease was 0.3 s, so each command was valid for three nominal update intervals; it was refreshed every 0.1 s and was not held too long in the recorded data.",
        "- Test B and the turning phase of Test C deliberately command the configured maximum yaw rate of 1.5 rad/s. This is not evidence of excessive PPO yaw output.",
        "- Forward-velocity sign changes can be explained by the body/world coordinate transform during yaw and by measured lateral slip. The available A/B/C data do not establish an incorrect control sign.",
        "- Sharp pitch changes are real measured vehicle attitude changes during acceleration/turning. The dataset does not contain enough information to attribute them to PPO actions.",
        "",
        "### Not identifiable from this dataset",
        "",
        "- Whether PPO itself issued excessive yaw commands.",
        "- Whether actual altitude was maintained during A/B/C.",
        "- Whether command timing stalled during a particular PPO evaluation.",
        "- Whether a sign error exists in the PPO action mapping, because PPO actions are absent from the file.",
        "",
        "## Required next capture for PPO diagnosis",
        "",
        "A PPO-controlled recording must include, per timestep: PPO a0/a1, commanded vx/yaw rate, world vx/vy/vz, body forward/right velocity, x/y/z, yaw/pitch, target z, collision, and command timestamp. The existing evaluator diagnostics can be extended to capture these fields during a PPO run.",
    ]
    path = os.path.join(OUT, "diagnosis.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


def main():
    rows = enrich(load_rows())
    csv_path = write_csv(rows)
    velocity_path, action_path = make_plots(rows)
    report_path = make_report(rows)
    print(csv_path)
    print(velocity_path)
    print(action_path)
    print(report_path)


if __name__ == "__main__":
    main()
