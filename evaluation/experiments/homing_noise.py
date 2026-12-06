import csv
import json
import math
import random
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from navigation.cx import CentralComplex
from navigation.estimator import EstimatorConfig, StateEstimator, WheelGeometry
from navigation.heading import normalize_angle
from navigation.steering import PFLSteering, PFLSteeringConfig


GYRO_BIAS_PCTS = [0.0, 0.2, 0.5, 1.0]
SLIP_PCTS = [0.0, 3.0, 10.0]
OUTBOUND_DISTANCES_M = [5.0, 10.0, 15.0]
TRIALS_PER_CELL = 20
BASE_SEED = 2026

NOMINAL_TURN_RATE_RAD_S = 1.5
MAX_WHEEL_SPEED_M_S = 0.50
DT = 0.05


def _quantiles(values: list[float]) -> tuple[float, float, float]:
    sorted_vals = sorted(values)
    n = len(sorted_vals)
    q25 = sorted_vals[n // 4]
    med = statistics.median(sorted_vals)
    q75 = sorted_vals[(3 * n) // 4]
    return med, q25, q75


def run_single_trial(
    outbound_distance_m: float,
    gyro_bias_pct: float,
    slip_pct: float,
    seed: int,
) -> dict:
    """
    Simulate one outbound excursion of `outbound_distance_m` followed by
    closed-loop CX (EPG + CPU4) + PFL3 homing under injected gyro bias & wheel slip.
    """
    rng = random.Random(seed)
    geom = WheelGeometry(wheel_radius_m=0.0325, wheel_base_m=0.16, ticks_per_rev=40)

    # Convert percentage parameters into physical sensor errors
    bias_sign = rng.choice([-1.0, 1.0])
    gyro_bias_rad_s = bias_sign * (gyro_bias_pct / 100.0) * NOMINAL_TURN_RATE_RAD_S
    gyro_noise_std = 0.0 if (gyro_bias_pct == 0.0 and slip_pct == 0.0) else 0.008
    true_slip_factor = 1.0 - (slip_pct / 100.0)

    initial_heading = rng.uniform(-math.pi, math.pi)
    true_x, true_y, true_theta = 0.0, 0.0, initial_heading
    left_ticks_f, right_ticks_f = 0.0, 0.0

    # Uncalibrated estimator (does not know true bias or true slip)
    estimator = StateEstimator(
        geometry=geom,
        config=EstimatorConfig(gyro_bias_rad_s=0.0, gyro_scale=1.0, slip_factor=1.0),
        initial_heading_rad=initial_heading,
    )
    cx = CentralComplex(initial_heading_rad=initial_heading)
    steering = PFLSteering(
        PFLSteeringConfig(
            base_speed=0.45,
            slowdown_radius_m=0.60,
            arrival_radius_m=0.12,
        )
    )

    # Phase 1: Curved 2-leg outbound excursion totaling `outbound_distance_m`
    leg1_dist = 0.6 * outbound_distance_m
    leg2_dist = 0.4 * outbound_distance_m
    turn_angle = rng.uniform(math.radians(35.0), math.radians(75.0)) * rng.choice([-1.0, 1.0])

    outbound_segments = [
        (0.40, 0.0, leg1_dist / 0.40),
        (0.0, math.copysign(0.8, turn_angle), abs(turn_angle) / 0.8),
        (0.40, 0.0, leg2_dist / 0.40),
    ]

    for cmd_speed, cmd_omega, duration in outbound_segments:
        steps = max(1, round(duration / DT))
        for _ in range(steps):
            v_l_cmd = cmd_speed - 0.5 * cmd_omega * geom.wheel_base_m
            v_r_cmd = cmd_speed + 0.5 * cmd_omega * geom.wheel_base_m

            # Physical motion suffers true wheel slip
            v_l_true = v_l_cmd * true_slip_factor
            v_r_true = v_r_cmd * true_slip_factor
            v_lin_true = 0.5 * (v_l_true + v_r_true)
            omega_true = (v_r_true - v_l_true) / geom.wheel_base_m

            true_theta = normalize_angle(true_theta + omega_true * DT)
            true_x += v_lin_true * math.cos(true_theta) * DT
            true_y += v_lin_true * math.sin(true_theta) * DT

            # Wheel encoders measure commanded wheel rotation (blind to slip)
            left_ticks_f += (v_l_cmd * DT) / geom.meters_per_tick
            right_ticks_f += (v_r_cmd * DT) / geom.meters_per_tick

            noisy_gyro = (
                omega_true
                + gyro_bias_rad_s
                + (rng.gauss(0.0, gyro_noise_std) if gyro_noise_std > 0.0 else 0.0)
            )

            est = estimator.update(
                gyro_z=noisy_gyro,
                left_ticks=round(left_ticks_f),
                right_ticks=round(right_ticks_f),
                dt=DT,
            )
            cx.update(est.yaw_rate_rad_s, est.linear_speed_m_s, DT)

    outbound_end_dist = math.hypot(true_x, true_y)

    # Phase 2: Closed-loop Central Complex + PFL3 homing
    max_return_steps = int((outbound_distance_m * 4.5) / (0.25 * DT))
    arrived_by_cx = False

    for _ in range(max_return_steps):
        cx_out = cx.decode()
        cmd = steering.home_from_cx(cx_out)
        if cmd.arrived:
            arrived_by_cx = True
            break

        v_l_cmd = cmd.left * MAX_WHEEL_SPEED_M_S
        v_r_cmd = cmd.right * MAX_WHEEL_SPEED_M_S

        v_l_true = v_l_cmd * true_slip_factor
        v_r_true = v_r_cmd * true_slip_factor
        v_lin_true = 0.5 * (v_l_true + v_r_true)
        omega_true = (v_r_true - v_l_true) / geom.wheel_base_m

        true_theta = normalize_angle(true_theta + omega_true * DT)
        true_x += v_lin_true * math.cos(true_theta) * DT
        true_y += v_lin_true * math.sin(true_theta) * DT

        left_ticks_f += (v_l_cmd * DT) / geom.meters_per_tick
        right_ticks_f += (v_r_cmd * DT) / geom.meters_per_tick

        noisy_gyro = (
            omega_true
            + gyro_bias_rad_s
            + (rng.gauss(0.0, gyro_noise_std) if gyro_noise_std > 0.0 else 0.0)
        )

        est = estimator.update(
            gyro_z=noisy_gyro,
            left_ticks=round(left_ticks_f),
            right_ticks=round(right_ticks_f),
            dt=DT,
        )
        cx.update(est.yaw_rate_rad_s, est.linear_speed_m_s, DT)

    return_error_m = math.hypot(true_x, true_y)
    return {
        "outbound_target_m": outbound_distance_m,
        "outbound_actual_m": round(outbound_end_dist, 4),
        "gyro_bias_pct": gyro_bias_pct,
        "slip_pct": slip_pct,
        "seed": seed,
        "arrived_by_cx": arrived_by_cx,
        "return_error_m": round(return_error_m, 4),
        "success_025m": return_error_m <= 0.25,
    }


def run_experiment_e1(
    trials_per_cell: int = TRIALS_PER_CELL,
    output_dir: Path | str = Path("docs") / "results",
) -> dict:
    """Execute Experiment E1 across the full noise grid and save CSV, JSON, MD, and PNG."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    all_trials: list[dict] = []
    grid_summary: list[dict] = []

    cell_idx = 0
    for dist_m in OUTBOUND_DISTANCES_M:
        for bias_pct in GYRO_BIAS_PCTS:
            for slip_pct in SLIP_PCTS:
                cell_trials = []
                for t in range(trials_per_cell):
                    trial_seed = BASE_SEED + cell_idx * 1000 + t
                    res = run_single_trial(
                        outbound_distance_m=dist_m,
                        gyro_bias_pct=bias_pct,
                        slip_pct=slip_pct,
                        seed=trial_seed,
                    )
                    cell_trials.append(res)
                    all_trials.append(res)

                errors = [r["return_error_m"] for r in cell_trials]
                med, q25, q75 = _quantiles(errors)
                succ_025 = sum(1 for r in cell_trials if r["success_025m"])

                grid_summary.append(
                    {
                        "outbound_m": dist_m,
                        "gyro_bias_pct": bias_pct,
                        "slip_pct": slip_pct,
                        "trials": trials_per_cell,
                        "median_error_m": round(med, 4),
                        "q25_error_m": round(q25, 4),
                        "q75_error_m": round(q75, 4),
                        "iqr_error_m": round(q75 - q25, 4),
                        "success_025m": succ_025,
                        "success_025m_pct": round(100.0 * succ_025 / trials_per_cell, 1),
                    }
                )
                cell_idx += 1

    # 1. Save trial-level CSV
    csv_path = out_path / "e1_homing_noise.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_trials[0].keys()))
        writer.writeheader()
        writer.writerows(all_trials)

    # 2. Save structured JSON summary
    json_path = out_path / "e1_homing_noise.json"
    payload = {
        "experiment": "E1_cx_homing_vs_noise_grid",
        "trials_per_cell": trials_per_cell,
        "gyro_bias_pcts": GYRO_BIAS_PCTS,
        "slip_pcts": SLIP_PCTS,
        "outbound_distances_m": OUTBOUND_DISTANCES_M,
        "cells": grid_summary,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # 3. Save Markdown summary table
    md_lines = [
        "# Experiment E1: Central Complex Path-Integration Homing vs. Noise Grid",
        "",
        f"Trials per cell: **{trials_per_cell}** | Metrics: **Median Return Error (m)**, **IQR (m)**, and **Success (<= 0.25 m)**",
        "",
        "| Outbound (m) | Gyro Bias (%) | Slip (%) | Median Error (m) | IQR (m) | Success (<= 0.25 m) |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in grid_summary:
        md_lines.append(
            f"| {row['outbound_m']:.0f} | {row['gyro_bias_pct']:.1f}% | {row['slip_pct']:.0f}% | "
            f"{row['median_error_m']:.3f} | {row['iqr_error_m']:.3f} | "
            f"{row['success_025m']}/{row['trials']} ({row['success_025m_pct']:.0f}%) |"
        )
    md_path = out_path / "e1_homing_noise.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # 4. Generate 3-panel Return Error vs. Noise Heatmap (5m, 10m, 15m)
    fig, axes = plt.subplots(1, len(OUTBOUND_DISTANCES_M), figsize=(15, 4.8), sharey=True)
    vmax = max(row["median_error_m"] for row in grid_summary)

    for idx, dist_m in enumerate(OUTBOUND_DISTANCES_M):
        ax = axes[idx]
        matrix = np.zeros((len(GYRO_BIAS_PCTS), len(SLIP_PCTS)))
        for row in grid_summary:
            if math.isclose(row["outbound_m"], dist_m):
                r_i = GYRO_BIAS_PCTS.index(row["gyro_bias_pct"])
                c_i = SLIP_PCTS.index(row["slip_pct"])
                matrix[r_i, c_i] = row["median_error_m"]

        im = ax.imshow(matrix, cmap="YlOrRd", vmin=0.0, vmax=vmax, aspect="auto")
        ax.set_title(f"Outbound = {dist_m:.0f} m", fontsize=11, fontweight="bold")
        ax.set_xticks(range(len(SLIP_PCTS)))
        ax.set_xticklabels([f"{s:.0f}%" for s in SLIP_PCTS])
        ax.set_xlabel("Wheel Slip (%)")
        if idx == 0:
            ax.set_yticks(range(len(GYRO_BIAS_PCTS)))
            ax.set_yticklabels([f"{b:.1f}%" for b in GYRO_BIAS_PCTS])
            ax.set_ylabel("Gyro Bias (%)")

        for r_i in range(len(GYRO_BIAS_PCTS)):
            for c_i in range(len(SLIP_PCTS)):
                val = matrix[r_i, c_i]
                text_color = "white" if val > 0.6 * vmax else "black"
                ax.text(
                    c_i,
                    r_i,
                    f"{val:.2f}m",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=9,
                    fontweight="bold",
                )

    fig.suptitle(
        "Experiment E1: Central Complex Median Return Error vs. Gyro Bias & Wheel Slip",
        fontsize=13,
        fontweight="bold",
    )
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.88, pad=0.02)
    cbar.set_label("Median Return Error (m)")

    fig_path = out_path / "e1_homing_noise_heatmap.png"
    fig.savefig(fig_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(md_path.read_text(encoding="utf-8"))
    print(f"Saved heatmap figure to: {fig_path}")
    return payload


if __name__ == "__main__":
    run_experiment_e1()