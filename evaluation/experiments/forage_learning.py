"""Experiment E4 (Task 2.8): Recurring-forage Mushroom Body learning benchmark.

Runs 3-5 consecutive EXPLORE -> FORAGE -> RETURN_HOME cycles across 20 fixed
seeds, comparing:
  - MB-Learning-ON: plastic KC -> MBON weights persisted across cycles within a seed
  - MB-Frozen-Control: identical pipeline with weights frozen at uniform baseline

Reports per-cycle path length, route entropy, bumps, return error, and weight
statistics before/after (median + IQR) honestly—whether positive, neutral, or negative.

Run:
    python -m evaluation.experiments.forage_learning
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

from learning.dopamine import DopamineConfig, DopamineModulator
from learning.kenyon import KenyonCellLayer, KenyonConfig
from learning.mbon import MBONConfig, MBONReadout
from navigation.heading import normalize_angle
from navigation.home_vector import HomeVector
from perception.ommatidia import OmmatidiaEncoder


ARENA_HALF = 2.0        # 4x4 m enclosed arena [-2, 2] x [-2, 2]
ROVER_RADIUS = 0.12
FOOD_RADIUS = 0.30
HOME_RADIUS = 0.25
DT = 0.1                # 10 Hz camera & control loop
EXPLORE_SPEED = 0.40    # m/s realistic rover speed per PRD v3
MAX_EXPLORE_STEPS = 240
MAX_HOME_STEPS = 220
NUM_CYCLES = 4
SEEDS = list(range(100, 120))  # 20 fixed seeds


@dataclass(frozen=True)
class CycleMetrics:
    seed: int
    condition: str
    cycle: int
    found_food: bool
    returned_home: bool
    path_length_m: float
    route_entropy_bits: float
    bump_count: int
    stall_count: int
    return_error_m: float
    weight_delta_l2_before: float
    weight_delta_l2_after: float
    modified_fraction_after: float


def _build_layout(seed: int) -> tuple[tuple[float, float], list[tuple[float, float, float]]]:
    """Generate deterministic obstacles and a landmark-rich food patch for one seed."""
    rng = np.random.default_rng(seed)
    angle = float(rng.uniform(-math.pi, math.pi))
    dist = float(rng.uniform(1.1, 1.5))
    food_xy = (dist * math.cos(angle), dist * math.sin(angle))

    obstacles: list[tuple[float, float, float]] = []
    attempts = 0
    while len(obstacles) < 4 and attempts < 40:
        attempts += 1
        ox = float(rng.uniform(-1.4, 1.4))
        oy = float(rng.uniform(-1.4, 1.4))
        rad = float(rng.uniform(0.18, 0.28))
        # Keep start (0,0) and food zone unobstructed
        if math.hypot(ox, oy) < rad + 0.45:
            continue
        if math.hypot(ox - food_xy[0], oy - food_xy[1]) < rad + FOOD_RADIUS + 0.25:
            continue
        obstacles.append((ox, oy, rad))

    return food_xy, obstacles


def _render_arena_camera(
    x: float,
    y: float,
    heading: float,
    food_xy: tuple[float, float],
    obstacles: list[tuple[float, float, float]],
    width: int = 96,
    height: int = 48,
    fov_rad: float = math.radians(60.0),
) -> np.ndarray:
    """Fast vectorized 2D raycaster producing forward grayscale camera frames."""
    angles = np.linspace(fov_rad / 2.0, -fov_rad / 2.0, width)
    ray_angles = heading + angles
    dx = np.cos(ray_angles)
    dy = np.sin(ray_angles)

    best_t = np.full(width, 10.0, dtype=np.float64)
    col_intensity = np.full(width, 165.0, dtype=np.float64)

    # Walls at +-ARENA_HALF
    with np.errstate(divide="ignore", invalid="ignore"):
        for wx, freq in ((-ARENA_HALF, 3.0), (ARENA_HALF, 4.0)):
            t = np.where(np.abs(dx) > 1e-8, (wx - x) / dx, -1.0)
            hy = y + t * dy
            hit = (t > 0.05) & (t < best_t) & (np.abs(hy) <= ARENA_HALF)
            best_t = np.where(hit, t, best_t)
            tex = 175.0 + 35.0 * np.sin(freq * hy)
            col_intensity = np.where(hit, tex, col_intensity)

        for wy, freq in ((-ARENA_HALF, 5.0), (ARENA_HALF, 6.0)):
            t = np.where(np.abs(dy) > 1e-8, (wy - y) / dy, -1.0)
            hx = x + t * dx
            hit = (t > 0.05) & (t < best_t) & (np.abs(hx) <= ARENA_HALF)
            best_t = np.where(hit, t, best_t)
            tex = 175.0 + 35.0 * np.sin(freq * hx)
            col_intensity = np.where(hit, tex, col_intensity)

    # Dark circular obstacles
    for ox, oy, orad in obstacles:
        ocx = x - ox
        ocy = y - oy
        b = ocx * dx + ocy * dy
        c = ocx * ocx + ocy * ocy - orad * orad
        disc = b * b - c
        valid = disc >= 0.0
        t = np.where(valid, -b - np.sqrt(np.maximum(disc, 0.0)), -1.0)
        hit = valid & (t > 0.05) & (t < best_t)
        best_t = np.where(hit, t, best_t)
        col_intensity = np.where(hit, 45.0, col_intensity)

    # Bright textured food beacon cylinder (visual cue)
    fx, fy = food_xy
    ocx = x - fx
    ocy = y - fy
    b = ocx * dx + ocy * dy
    c = ocx * ocx + ocy * ocy - (0.16 * 0.16)
    disc = b * b - c
    valid = disc >= 0.0
    t = np.where(valid, -b - np.sqrt(np.maximum(disc, 0.0)), -1.0)
    hit = valid & (t > 0.05) & (t < best_t)
    best_t = np.where(hit, t, best_t)
    col_intensity = np.where(hit, 240.0, col_intensity)

    row_grad = np.linspace(0.85, 1.10, height)[:, None]
    return np.clip(row_grad * col_intensity[None, :], 0, 255).astype(np.uint8)


def _route_entropy(positions: list[tuple[float, float]], cell_size: float = 0.35) -> float:
    """Compute Shannon spatial-cell visitation entropy (bits) along a cycle path."""
    if not positions:
        return 0.0
    counts: dict[tuple[int, int], int] = {}
    for px, py in positions:
        key = (int(math.floor(px / cell_size)), int(math.floor(py / cell_size)))
        counts[key] = counts.get(key, 0) + 1
    total = float(len(positions))
    entropy = 0.0
    for c in counts.values():
        p = c / total
        entropy -= p * math.log2(p)
    return entropy


def _front_clearance(
    x: float,
    y: float,
    heading: float,
    obstacles: list[tuple[float, float, float]],
) -> float:
    """Simulator rangefinder distance (front +/-35 deg cone, max 2.0 m)."""
    best = 2.0
    for ox, oy, rad in obstacles:
        dx = ox - x
        dy = oy - y
        dist = math.hypot(dx, dy)
        ang = abs(normalize_angle(math.atan2(dy, dx) - heading))
        ang_rad = math.asin(min(1.0, rad / max(dist, 1e-6)))
        if ang <= math.radians(35.0) + ang_rad:
            best = min(best, max(0.0, dist - rad))
    # Wall clearance along heading ray
    ch, sh = math.cos(heading), math.sin(heading)
    for lim, pos, comp in ((ARENA_HALF, x, ch), (-ARENA_HALF, x, ch), (ARENA_HALF, y, sh), (-ARENA_HALF, y, sh)):
        if abs(comp) > 1e-6:
            t = (lim - pos) / comp
            if t > 0.0:
                best = min(best, t)
    return best


def run_seed(seed: int, *, learning_enabled: bool, cycles: int = NUM_CYCLES) -> list[CycleMetrics]:
    """Run paired multi-cycle foraging episode for one seed."""
    food_xy, obstacles = _build_layout(seed)
    rng = np.random.default_rng(seed + 999)

    encoder = OmmatidiaEncoder()
    kenyon = KenyonCellLayer(KenyonConfig(seed=seed))
    mbon = MBONReadout(MBONConfig(learning_enabled=learning_enabled, turn_gain=2.0))
    dopamine = DopamineModulator(DopamineConfig(learning_rate=0.18, trace_decay=0.85))

    cond_label = "MB-Learning-ON" if learning_enabled else "MB-Frozen-Control"
    results: list[CycleMetrics] = []

    for cycle_idx in range(1, cycles + 1):
        # Reset rover pose at nest & clear eligibility trace (weights persist across cycles!)
        x, y, true_heading = 0.0, 0.0, float(rng.uniform(-math.pi, math.pi))
        est_heading = true_heading
        hv = HomeVector()
        dopamine.reset_trace()

        w_before = mbon.weight_stats()["weight_delta_l2"]
        path_len = 0.0
        bumps = 0
        stalls = 0
        positions: list[tuple[float, float]] = [(x, y)]
        found_food = False
        returned_home = False
        t_ms = 0

        # Phase 1: EXPLORE -> FORAGE
        for _ in range(MAX_EXPLORE_STEPS):
            frame = _render_arena_camera(x, y, true_heading, food_xy, obstacles)
            omm = encoder.encode(frame, t_ms=t_ms)
            bias, kst = mbon.evaluate(omm, kenyon)

            clearance = _front_clearance(x, y, true_heading, obstacles)
            turn_rate = 0.0
            speed = EXPLORE_SPEED

            if clearance < 0.42:
                # Simple rangefinder avoidance + slight noise
                turn_rate = 1.8 if (rng.random() > 0.5) else -1.8
                speed = 0.12
            else:
                # P1 Task 1.5 explore hook: random wander modulated by MBON turn_bias
                wander = float(rng.normal(0.0, 0.35))
                turn_rate = wander + 1.1 * bias.turn_bias

            true_heading = normalize_angle(true_heading + turn_rate * DT)
            est_heading = normalize_angle(est_heading + (turn_rate + float(rng.normal(0.0, 0.02))) * DT)

            nx = x + speed * math.cos(true_heading) * DT
            ny = y + speed * math.sin(true_heading) * DT

            bumped = abs(nx) >= ARENA_HALF - ROVER_RADIUS or abs(ny) >= ARENA_HALF - ROVER_RADIUS
            if not bumped:
                for ox, oy, rad in obstacles:
                    if math.hypot(nx - ox, ny - oy) < rad + ROVER_RADIUS:
                        bumped = True
                        break

            if bumped:
                bumps += 1
                true_heading = normalize_angle(true_heading + math.radians(110.0))
                est_heading = normalize_angle(est_heading + math.radians(110.0))
                step_dist = 0.0
            else:
                step_dist = math.hypot(nx - x, ny - y)
                x, y = nx, ny

            path_len += step_dist
            hv.update(est_heading, step_dist / DT, DT)
            positions.append((x, y))

            if math.hypot(x - food_xy[0], y - food_xy[1]) <= FOOD_RADIUS:
                found_food = True

            dopamine.step(
                kst,
                mbon,
                bias,
                food_found=found_food,
                bumper=bumped,
                stalled=(step_dist == 0.0 and not bumped),
                t_ms=t_ms,
            )
            t_ms += int(DT * 1000)
            if found_food:
                break

        # Phase 2: RETURN_HOME using HomeVector + obstacle avoidance
        for _ in range(MAX_HOME_STEPS):
            frame = _render_arena_camera(x, y, true_heading, food_xy, obstacles)
            omm = encoder.encode(frame, t_ms=t_ms)
            bias, kst = mbon.evaluate(omm, kenyon)

            desired = hv.direction_home()
            err = normalize_angle(desired - est_heading)
            clearance = _front_clearance(x, y, true_heading, obstacles)

            if clearance < 0.38:
                turn_rate = 2.0
                speed = 0.10
            else:
                turn_rate = float(np.clip(2.2 * err, -2.0, 2.0))
                speed = min(EXPLORE_SPEED, max(0.15, hv.distance_from_home()))

            true_heading = normalize_angle(true_heading + turn_rate * DT)
            est_heading = normalize_angle(est_heading + (turn_rate + float(rng.normal(0.0, 0.02))) * DT)

            nx = x + speed * math.cos(true_heading) * DT
            ny = y + speed * math.sin(true_heading) * DT
            bumped = abs(nx) >= ARENA_HALF - ROVER_RADIUS or abs(ny) >= ARENA_HALF - ROVER_RADIUS
            if not bumped:
                for ox, oy, rad in obstacles:
                    if math.hypot(nx - ox, ny - oy) < rad + ROVER_RADIUS:
                        bumped = True
                        break

            if bumped:
                bumps += 1
                true_heading = normalize_angle(true_heading + math.radians(95.0))
                est_heading = normalize_angle(est_heading + math.radians(95.0))
                step_dist = 0.0
            else:
                step_dist = math.hypot(nx - x, ny - y)
                x, y = nx, ny

            path_len += step_dist
            hv.update(est_heading, step_dist / DT, DT)
            positions.append((x, y))

            if hv.distance_from_home() <= HOME_RADIUS or math.hypot(x, y) <= HOME_RADIUS:
                returned_home = math.hypot(x, y) <= HOME_RADIUS

            dopamine.step(
                kst,
                mbon,
                bias,
                arrived_home=returned_home,
                bumper=bumped,
                t_ms=t_ms,
            )
            t_ms += int(DT * 1000)
            if hv.distance_from_home() <= HOME_RADIUS:
                break

        w_after_stats = mbon.weight_stats()
        results.append(
            CycleMetrics(
                seed=seed,
                condition=cond_label,
                cycle=cycle_idx,
                found_food=found_food,
                returned_home=returned_home,
                path_length_m=round(path_len, 4),
                route_entropy_bits=round(_route_entropy(positions), 4),
                bump_count=bumps,
                stall_count=stalls,
                return_error_m=round(math.hypot(x, y), 4),
                weight_delta_l2_before=round(w_before, 4),
                weight_delta_l2_after=round(w_after_stats["weight_delta_l2"], 4),
                modified_fraction_after=round(w_after_stats["modified_fraction"], 4),
            )
        )

    return results


def _median_iqr(values: list[float]) -> tuple[float, float, float, float]:
    s = sorted(values)
    n = len(s)
    q25 = s[n // 4]
    q75 = s[(3 * n) // 4]
    return statistics.median(s), q75 - q25, q25, q75


def run_e4(out_dir: Path | None = None) -> dict:
    """Execute full 20-seed E4 experiment and write JSON, CSV, MD, and PNG outputs."""
    out_dir = out_dir or (Path("docs") / "results")
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[CycleMetrics] = []
    for seed in SEEDS:
        all_rows.extend(run_seed(seed, learning_enabled=True, cycles=NUM_CYCLES))
        all_rows.extend(run_seed(seed, learning_enabled=False, cycles=NUM_CYCLES))

    # Write raw per-seed per-cycle CSV
    csv_path = out_dir / "e4_forage_learning.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(CycleMetrics.__dataclass_fields__.keys()))
        writer.writeheader()
        for r in all_rows:
            writer.writerow(r.__dict__)

    summary: dict[str, dict[int, dict]] = {"MB-Learning-ON": {}, "MB-Frozen-Control": {}}
    for cond in ("MB-Learning-ON", "MB-Frozen-Control"):
        for c in range(1, NUM_CYCLES + 1):
            sub = [r for r in all_rows if r.condition == cond and r.cycle == c]
            pl_med, pl_iqr, pl_q25, pl_q75 = _median_iqr([r.path_length_m for r in sub])
            en_med, en_iqr, en_q25, en_q75 = _median_iqr([r.route_entropy_bits for r in sub])
            bp_med, bp_iqr, _, _ = _median_iqr([float(r.bump_count) for r in sub])
            err_med, err_iqr, _, _ = _median_iqr([r.return_error_m for r in sub])
            w_med, _, _, _ = _median_iqr([r.weight_delta_l2_after for r in sub])

            summary[cond][c] = {
                "n": len(sub),
                "food_found_pct": round(100.0 * sum(r.found_food for r in sub) / len(sub), 1),
                "path_length_median": round(pl_med, 3),
                "path_length_iqr": round(pl_iqr, 3),
                "path_length_q25": round(pl_q25, 3),
                "path_length_q75": round(pl_q75, 3),
                "entropy_median": round(en_med, 3),
                "entropy_iqr": round(en_iqr, 3),
                "entropy_q25": round(en_q25, 3),
                "entropy_q75": round(en_q75, 3),
                "bumps_median": round(bp_med, 2),
                "bumps_iqr": round(bp_iqr, 2),
                "return_error_median": round(err_med, 3),
                "return_error_iqr": round(err_iqr, 3),
                "weight_delta_l2_median": round(w_med, 3),
            }

    json_path = out_dir / "e4_forage_learning.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Markdown report
    md = [
        "# Experiment E4: Recurring-Forage Mushroom Body Learning (20 Seeds × 4 Cycles)",
        "",
        "| Condition | Cycle | Food Found | Path Length Median (IQR) [m] | Route Entropy Median (IQR) [bits] | Bumps Median (IQR) | Return Error Median (IQR) [m] | Weight ΔL2 Median |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cond in ("MB-Learning-ON", "MB-Frozen-Control"):
        for c in range(1, NUM_CYCLES + 1):
            s = summary[cond][c]
            md.append(
                f"| {cond} | {c} | {s['food_found_pct']}% | "
                f"{s['path_length_median']} ({s['path_length_iqr']}) | "
                f"{s['entropy_median']} ({s['entropy_iqr']}) | "
                f"{s['bumps_median']} ({s['bumps_iqr']}) | "
                f"{s['return_error_median']} ({s['return_error_iqr']}) | "
                f"{s['weight_delta_l2_median']} |"
            )
    (out_dir / "e4_forage_learning.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # Plot learning curves (median + IQR shaded bands)
    cycles_x = list(range(1, NUM_CYCLES + 1))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    for cond, color in (("MB-Learning-ON", "#1f77b4"), ("MB-Frozen-Control", "#7f7f7f")):
        pl_med = [summary[cond][c]["path_length_median"] for c in cycles_x]
        pl_q25 = [summary[cond][c]["path_length_q25"] for c in cycles_x]
        pl_q75 = [summary[cond][c]["path_length_q75"] for c in cycles_x]
        axes[0].plot(cycles_x, pl_med, marker="o", color=color, label=cond)
        axes[0].fill_between(cycles_x, pl_q25, pl_q75, color=color, alpha=0.18)

        en_med = [summary[cond][c]["entropy_median"] for c in cycles_x]
        en_q25 = [summary[cond][c]["entropy_q25"] for c in cycles_x]
        en_q75 = [summary[cond][c]["entropy_q75"] for c in cycles_x]
        axes[1].plot(cycles_x, en_med, marker="o", color=color, label=cond)
        axes[1].fill_between(cycles_x, en_q25, en_q75, color=color, alpha=0.18)

    axes[0].set_title("Path Length per Cycle (Median + IQR)")
    axes[0].set_xlabel("Forage Cycle")
    axes[0].set_ylabel("Path Length (m)")
    axes[0].set_xticks(cycles_x)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Route Entropy per Cycle (Median + IQR)")
    axes[1].set_xlabel("Forage Cycle")
    axes[1].set_ylabel("Route Entropy (bits)")
    axes[1].set_xticks(cycles_x)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_dir / "e4_forage_learning.png", dpi=150)
    plt.close(fig)

    return summary


if __name__ == "__main__":
    summary_out = run_e4()
    print(json.dumps(summary_out, indent=2))
