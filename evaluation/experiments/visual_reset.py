"""Experiment E2: Visual Reset vs. Raw Path Integration benchmark.

Answers PRD v3 §7 Question E2: "Do snapshots reset drift?"
Compares four conditions across 20 fixed seeds (20 trials per cell):
  1. PI-Only (Textured)         - noisy gyro/odometry path integration only
  2. PI+VisualReset (Textured)  - noisy PI + SnapshotGraph & VisualFamiliarityController
  3. PI-Only (Dark-Blank)       - noisy PI in an untextured dark arena control
  4. PI+VisualReset (Dark-Blank)- ensures visual reset stays silent without landmarks

Reports return error (median + IQR), success within 0.25 m / 0.05 m, mid-route
CPU4 drift, and resets triggered, and generates the E2 headline comparison plot.

Run:
    python -m evaluation.experiments.visual_reset
"""

import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from learning.familiarity import (
    FamiliarityConfig,
    VisualFamiliarityController,
    apply_cpu4_reset,
)
from navigation.heading import normalize_angle
from navigation.home_vector import HomeVector
from perception.ommatidia import OmmatidiaEncoder
from perception.snapshots import SnapshotConfig, SnapshotGraph


ARENA_HALF = 3.0       # 6x6 m enclosed arena [-3, 3] x [-3, 3]
DT = 0.1               # 10 Hz camera & control loop
CRUISE_SPEED = 0.45    # m/s realistic rover speed
HOME_TOL_M = 0.25      # physical home arrival radius (PRD v3)
SEEDS = list(range(200, 220))  # 20 fixed seeds


@dataclass(frozen=True)
class E2TrialMetrics:
    seed: int
    condition: str
    arena: str
    visual_reset_enabled: bool
    return_error_m: float
    success_025m: bool
    success_005m: bool
    mid_route_cpu4_error_m: float
    resets_triggered: int
    snapshot_nodes: int
    path_length_m: float


def _build_arena_pillars(seed: int) -> list[tuple[float, float, float, float]]:
    """Generate deterministic textured interior landmarks (x, y, radius, tex_freq)."""
    rng = np.random.default_rng(seed)
    pillars: list[tuple[float, float, float, float]] = []
    for freq in (10.0, 14.0, 18.0, 22.0, 26.0):
        px = float(rng.uniform(-2.3, 2.3))
        py = float(rng.uniform(-2.3, 2.3))
        # Keep start/home area (0,0) clear
        if math.hypot(px, py) < 0.7:
            px += 1.0 if px >= 0.0 else -1.0
        pillars.append((px, py, float(rng.uniform(0.18, 0.28)), freq))
    return pillars


def _render_arena_view(
    x: float,
    y: float,
    heading: float,
    pillars: list[tuple[float, float, float, float]],
    *,
    textured: bool,
    width: int = 96,
    height: int = 48,
    fov_rad: float = math.radians(60.0),
) -> np.ndarray:
    """Fast vectorized 2D raycaster; returns uniform dark frame if `textured=False`."""
    if not textured:
        return np.full((height, width), 20, dtype=np.uint8)

    angles = np.linspace(fov_rad / 2.0, -fov_rad / 2.0, width)
    ray_angles = heading + angles
    dx = np.cos(ray_angles)
    dy = np.sin(ray_angles)

    best_t = np.full(width, 15.0, dtype=np.float64)
    col_intensity = np.full(width, 160.0, dtype=np.float64)

    with np.errstate(divide="ignore", invalid="ignore"):
        for wx, freq in ((-ARENA_HALF, 3.2), (ARENA_HALF, 4.7)):
            t = np.where(np.abs(dx) > 1e-8, (wx - x) / dx, -1.0)
            hy = y + t * dy
            hit = (t > 0.05) & (t < best_t) & (np.abs(hy) <= ARENA_HALF)
            best_t = np.where(hit, t, best_t)
            tex = 160.0 + 55.0 * np.sin(freq * hy) / (1.0 + 0.1 * t)
            col_intensity = np.where(hit, tex, col_intensity)

        for wy, freq in ((-ARENA_HALF, 5.9), (ARENA_HALF, 7.3)):
            t = np.where(np.abs(dy) > 1e-8, (wy - y) / dy, -1.0)
            hx = x + t * dx
            hit = (t > 0.05) & (t < best_t) & (np.abs(hx) <= ARENA_HALF)
            best_t = np.where(hit, t, best_t)
            tex = 160.0 + 55.0 * np.sin(freq * hx) / (1.0 + 0.1 * t)
            col_intensity = np.where(hit, tex, col_intensity)

    for px, py, prad, pfreq in pillars:
        ocx = x - px
        ocy = y - py
        b = ocx * dx + ocy * dy
        c = ocx * ocx + ocy * ocy - prad * prad
        disc = b * b - c
        valid = disc >= 0.0
        t = np.where(valid, -b - np.sqrt(np.maximum(disc, 0.0)), -1.0)
        hit = valid & (t > 0.05) & (t < best_t)
        best_t = np.where(hit, t, best_t)
        hx = x + t * dx
        hy = y + t * dy
        ang_p = np.arctan2(hy - py, hx - px)
        tex_p = 80.0 + 45.0 * np.sin(pfreq * ang_p)
        col_intensity = np.where(hit, tex_p, col_intensity)

    row_grad = np.linspace(0.80, 1.15, height)[:, None]
    return np.clip(row_grad * col_intensity[None, :], 0, 255).astype(np.uint8)


def _generate_waypoints(seed: int) -> list[tuple[float, float]]:
    """Build a seeded ~10 m polygonal excursion loop starting near (0, 0)."""
    rng = np.random.default_rng(seed + 500)
    base_angle = float(rng.uniform(-math.pi, math.pi))
    r1 = float(rng.uniform(1.6, 2.2))
    r2 = float(rng.uniform(1.7, 2.2))
    r3 = float(rng.uniform(1.4, 2.0))
    return [
        (r1 * math.cos(base_angle), r1 * math.sin(base_angle)),
        (r2 * math.cos(base_angle + 0.85), r2 * math.sin(base_angle + 0.85)),
        (r3 * math.cos(base_angle + 1.65), r3 * math.sin(base_angle + 1.65)),
        (0.6 * math.cos(base_angle + 2.1), 0.6 * math.sin(base_angle + 2.1)),
    ]


def run_trial(
    seed: int,
    *,
    textured: bool,
    visual_reset_enabled: bool,
) -> E2TrialMetrics:
    """Run one seeded E2 trial: prior route memory + noisy excursion + PI return home."""
    pillars = _build_arena_pillars(seed)
    waypoints = _generate_waypoints(seed)
    rng = np.random.default_rng(seed + 1000)

    encoder = OmmatidiaEncoder()
    graph = SnapshotGraph(SnapshotConfig(novelty_threshold=0.05, max_nodes=180))
    ctrl = VisualFamiliarityController(
        FamiliarityConfig(
            reset_threshold=0.94,
            route_threshold=0.70,
            blend_alpha=0.85,
            cooldown_steps=6,
        )
    )

    # Familiarization pass: rover captures topological snapshot nodes along the route
    # (in dark-blank control, zero-contrast frames yield 0 stored nodes).
    tx, ty = 0.0, 0.0
    t_ms = 0
    for wx, wy in waypoints:
        seg_dist = math.hypot(wx - tx, wy - ty)
        heading = math.atan2(wy - ty, wx - tx)
        n_steps = max(1, int(round(seg_dist / (CRUISE_SPEED * DT))))
        for _ in range(n_steps):
            tx += (seg_dist / n_steps) * math.cos(heading)
            ty += (seg_dist / n_steps) * math.sin(heading)
            frame = _render_arena_view(tx, ty, heading, pillars, textured=textured)
            omm = encoder.encode(frame, t_ms=t_ms)
            graph.step(omm, est_heading_rad=heading, cpu4_vector=(tx, ty))
            t_ms += int(DT * 1000)

    # Noisy test run: 2 outbound/loop passes (~10-12 m) with realistic gyro bias + slip,
    # followed by blind PI RETURN_HOME using HomeVector only.
    x, y, true_heading = 0.0, 0.0, math.atan2(waypoints[0][1], waypoints[0][0])
    est_heading = true_heading
    hv = HomeVector()

    gyro_bias = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.010, 0.018))  # ~0.6-1.0 deg/s
    gyro_noise_std = 0.025
    slip_scale = float(rng.uniform(0.90, 1.10))

    path_len = 0.0
    resets_triggered = 0
    mid_errors: list[float] = []

    # Traverse two noisy laps along the route waypoints before final home return
    for lap in range(2):
        for wx, wy in waypoints:
            for _ in range(65):
                dx_goal = wx - x
                dy_goal = wy - y
                dist_goal = math.hypot(dx_goal, dy_goal)
                if dist_goal < 0.22:
                    break

                desired_h = math.atan2(dy_goal, dx_goal)
                turn_rate = float(np.clip(2.8 * normalize_angle(desired_h - true_heading), -2.2, 2.2))
                true_heading = normalize_angle(true_heading + turn_rate * DT)

                noisy_yaw_rate = turn_rate + gyro_bias + float(rng.normal(0.0, gyro_noise_std))
                est_heading = normalize_angle(est_heading + noisy_yaw_rate * DT)

                step_dist = min(CRUISE_SPEED * DT, dist_goal)
                x += step_dist * math.cos(true_heading)
                y += step_dist * math.sin(true_heading)
                path_len += step_dist

                noisy_speed = (step_dist / DT) * slip_scale + float(rng.normal(0.0, 0.02))
                hv.update(est_heading, noisy_speed, DT)

                if visual_reset_enabled:
                    frame = _render_arena_view(x, y, true_heading, pillars, textured=textured)
                    omm = encoder.encode(frame, t_ms=t_ms)
                    res = ctrl.evaluate(
                        omm,
                        graph,
                        est_heading_rad=est_heading,
                        current_cpu4=(hv.x, hv.y),
                    )
                    if apply_cpu4_reset(hv, res):
                        est_heading = normalize_angle(
                            est_heading + 0.85 * res.estimated_heading_offset_rad
                        )
                        resets_triggered += 1

                mid_errors.append(math.hypot(hv.x - x, hv.y - y))
                t_ms += int(DT * 1000)

    # Final RETURN_HOME phase driven solely by HomeVector + noisy est_heading
    for _ in range(180):
        if hv.distance_from_home() <= HOME_TOL_M:
            break

        desired_home = hv.direction_home()
        err_h = normalize_angle(desired_home - est_heading)
        turn_rate = float(np.clip(2.5 * err_h, -2.2, 2.2))
        true_heading = normalize_angle(true_heading + turn_rate * DT)

        noisy_yaw_rate = turn_rate + gyro_bias + float(rng.normal(0.0, gyro_noise_std))
        est_heading = normalize_angle(est_heading + noisy_yaw_rate * DT)

        speed_cmd = min(CRUISE_SPEED, max(0.15, hv.distance_from_home()))
        step_dist = speed_cmd * DT
        x += step_dist * math.cos(true_heading)
        y += step_dist * math.sin(true_heading)
        path_len += step_dist

        noisy_speed = speed_cmd * slip_scale + float(rng.normal(0.0, 0.02))
        hv.update(est_heading, noisy_speed, DT)

        if visual_reset_enabled:
            frame = _render_arena_view(x, y, true_heading, pillars, textured=textured)
            omm = encoder.encode(frame, t_ms=t_ms)
            res = ctrl.evaluate(
                omm,
                graph,
                est_heading_rad=est_heading,
                current_cpu4=(hv.x, hv.y),
            )
            if apply_cpu4_reset(hv, res):
                est_heading = normalize_angle(
                    est_heading + 0.85 * res.estimated_heading_offset_rad
                )
                resets_triggered += 1

        t_ms += int(DT * 1000)

    return_err = math.hypot(x, y)
    arena_label = "Textured" if textured else "Dark-Blank"
    cond_label = f"{'PI+VisualReset' if visual_reset_enabled else 'PI-Only'} ({arena_label})"

    return E2TrialMetrics(
        seed=seed,
        condition=cond_label,
        arena=arena_label,
        visual_reset_enabled=visual_reset_enabled,
        return_error_m=round(return_err, 4),
        success_025m=return_err <= 0.25,
        success_005m=return_err <= 0.05,
        mid_route_cpu4_error_m=round(statistics.median(mid_errors) if mid_errors else 0.0, 4),
        resets_triggered=resets_triggered,
        snapshot_nodes=graph.node_count,
        path_length_m=round(path_len, 3),
    )


def _median_iqr(values: list[float]) -> tuple[float, float, float, float]:
    s = sorted(values)
    n = len(s)
    q25 = s[n // 4]
    q75 = s[(3 * n) // 4]
    return statistics.median(s), q75 - q25, q25, q75


def run_e2(out_dir: Path | None = None) -> dict:
    """Run all 4 E2 conditions across 20 seeds and emit CSV, JSON, MD, and PNG."""
    out_dir = out_dir or (Path("docs") / "results")
    out_dir.mkdir(parents=True, exist_ok=True)

    cells = [
        (True, False),   # PI-Only (Textured)
        (True, True),    # PI+VisualReset (Textured)
        (False, False),  # PI-Only (Dark-Blank)
        (False, True),   # PI+VisualReset (Dark-Blank)
    ]

    all_rows: list[E2TrialMetrics] = []
    for textured, vr in cells:
        for seed in SEEDS:
            all_rows.append(run_trial(seed, textured=textured, visual_reset_enabled=vr))

    csv_path = out_dir / "e2_visual_reset.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(E2TrialMetrics.__dataclass_fields__.keys()))
        writer.writeheader()
        for row in all_rows:
            writer.writerow(row.__dict__)

    summary: dict[str, dict] = {}
    ordered_conditions = [
        "PI-Only (Textured)",
        "PI+VisualReset (Textured)",
        "PI-Only (Dark-Blank)",
        "PI+VisualReset (Dark-Blank)",
    ]
    for cond in ordered_conditions:
        sub = [r for r in all_rows if r.condition == cond]
        err_med, err_iqr, err_q25, err_q75 = _median_iqr([r.return_error_m for r in sub])
        mid_med, mid_iqr, _, _ = _median_iqr([r.mid_route_cpu4_error_m for r in sub])
        rst_med, _, _, _ = _median_iqr([float(r.resets_triggered) for r in sub])
        summary[cond] = {
            "n": len(sub),
            "success_025m": sum(r.success_025m for r in sub),
            "success_025m_pct": round(100.0 * sum(r.success_025m for r in sub) / len(sub), 1),
            "success_005m": sum(r.success_005m for r in sub),
            "success_005m_pct": round(100.0 * sum(r.success_005m for r in sub) / len(sub), 1),
            "return_error_median_m": round(err_med, 3),
            "return_error_iqr_m": round(err_iqr, 3),
            "return_error_q25_m": round(err_q25, 3),
            "return_error_q75_m": round(err_q75, 3),
            "mid_route_cpu4_error_median_m": round(mid_med, 3),
            "mid_route_cpu4_error_iqr_m": round(mid_iqr, 3),
            "resets_median": round(rst_med, 1),
            "snapshot_nodes_median": round(statistics.median([r.snapshot_nodes for r in sub]), 1),
        }

    (out_dir / "e2_visual_reset.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        "# Experiment E2: Visual Snapshot Reset vs. Raw Path Integration (20 Seeds/Cell)",
        "",
        "| Condition | Success (<=0.25m) | Success (<=0.05m) | Return Error Median (IQR) [m] | Mid-Route CPU4 Drift Median (IQR) [m] | Resets Median |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cond in ordered_conditions:
        s = summary[cond]
        md.append(
            f"| {cond} | {s['success_025m']}/{s['n']} ({s['success_025m_pct']}%) | "
            f"{s['success_005m']}/{s['n']} ({s['success_005m_pct']}%) | "
            f"{s['return_error_median_m']} ({s['return_error_iqr_m']}) | "
            f"{s['mid_route_cpu4_error_median_m']} ({s['mid_route_cpu4_error_iqr_m']}) | "
            f"{s['resets_median']} |"
        )
    (out_dir / "e2_visual_reset.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # Headline Plot: Snapshot Reset vs Path Integration (Return Error + Mid-Route Drift)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    short_labels = ["PI-Only\n(Textured)", "PI+Reset\n(Textured)", "PI-Only\n(Dark)", "PI+Reset\n(Dark)"]
    colors = ["#7f7f7f", "#2ca02c", "#9e9e9e", "#d62728"]

    data_ret = [[r.return_error_m for r in all_rows if r.condition == c] for c in ordered_conditions]
    bp1 = axes[0].boxplot(data_ret, tick_labels=short_labels, patch_artist=True, showfliers=False)
    for patch, col in zip(bp1["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.65)
    axes[0].axhline(0.25, color="#1f77b4", linestyle="--", linewidth=1.2, label="0.25 m target")
    axes[0].set_title("Final Return Error (E2)")
    axes[0].set_ylabel("Return Error (m)")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend()

    data_mid = [[r.mid_route_cpu4_error_m for r in all_rows if r.condition == c] for c in ordered_conditions]
    bp2 = axes[1].boxplot(data_mid, tick_labels=short_labels, patch_artist=True, showfliers=False)
    for patch, col in zip(bp2["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.65)
    axes[1].set_title("Mid-Route CPU4 Drift (E2)")
    axes[1].set_ylabel("CPU4 Position Error (m)")
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.suptitle("Experiment E2: Snapshot Reset vs. Path Integration (20 Seeds/Cell)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "e2_visual_reset.png", dpi=150)
    plt.close(fig)

    return summary


if __name__ == "__main__":
    print(json.dumps(run_e2(), indent=2))
