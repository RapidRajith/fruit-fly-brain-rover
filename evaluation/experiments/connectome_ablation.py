"""Experiment E6 (Stretch Task 2.9): DNp01 Connectome Reflex Ablation.

Answers PRD v3 §7 Question E6: "Does the connectome reflex module matter?"
Compares `DNp01-Intact` vs `DNp01-Ablated` across 25 fixed-seed approach runs
with randomized obstacle offsets, approach speeds, sensor noise, and simulated
camera dropouts, outputting median + IQR metrics and the E6 ablation figure.

Run:
    python -m evaluation.experiments.connectome_ablation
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

from learning.connectome_reflex import ConnectomeReflex, ConnectomeReflexConfig
from perception.flow import FlowConfig, OpticFlowEstimator
from perception.ommatidia import OmmatidiaEncoder


DT = 0.1
SEEDS = list(range(300, 325))  # 25 fixed seeds per condition


@dataclass(frozen=True)
class E6TrialMetrics:
    seed: int
    condition: str
    dnp01_ablated: bool
    collided: bool
    escaped: bool
    min_clearance_m: float
    trigger_distance_m: float
    peak_dnp01_v: float


def _render_obstacle_approach(
    distance_m: float,
    lateral_offset_m: float,
    obstacle_radius_m: float,
    rng: np.random.Generator,
    width: int = 128,
    height: int = 64,
    fov_rad: float = math.radians(60.0),
) -> np.ndarray:
    angles = np.linspace(-fov_rad / 2.0, fov_rad / 2.0, width)
    left_edge = math.atan2(-obstacle_radius_m - lateral_offset_m, max(distance_m, 0.05))
    right_edge = math.atan2(obstacle_radius_m - lateral_offset_m, max(distance_m, 0.05))

    bg = np.full((height, width), 200.0, dtype=np.float64)
    in_obs = (angles >= left_edge) & (angles <= right_edge)
    u = (angles - left_edge) / max(right_edge - left_edge, 1e-4)
    tex = 50.0 + 35.0 * np.cos(6.0 * math.pi * u)
    bg[:, in_obs] = tex[None, in_obs]
    noisy = bg + rng.normal(0.0, 4.0, bg.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def run_trial(seed: int, *, dnp01_ablated: bool) -> E6TrialMetrics:
    rng = np.random.default_rng(seed)
    lateral_offset = float(rng.uniform(-0.20, 0.20))
    obs_radius = float(rng.uniform(0.30, 0.48))
    speed = float(rng.uniform(0.38, 0.55))

    enc = OmmatidiaEncoder()
    flow_est = OpticFlowEstimator(FlowConfig(method="lk"))
    reflex = ConnectomeReflex(ConnectomeReflexConfig(dnp01_ablated=dnp01_ablated))

    distance = float(rng.uniform(1.8, 2.4))
    min_clearance = distance
    trigger_dist = 0.0
    peak_v = 0.0
    escaped = False
    collided = False

    # Note: simulates camera-only reflex protection (e.g. during rangefinder blind-spot / dropout)
    for step in range(55):
        t_ms = int(step * DT * 1000)
        # 10% simulated camera frame drop
        if rng.random() < 0.10:
            omm = enc.encode(None, t_ms=t_ms)
        else:
            raw = _render_obstacle_approach(distance, lateral_offset, obs_radius, rng)
            omm = enc.encode(raw, t_ms=t_ms)

        adv = reflex.step(flow_est.update(omm), omm)
        peak_v = max(peak_v, reflex.last_state.v_dnp01)

        if adv.triggered:
            trigger_dist = distance
            escaped = True
            break

        distance -= speed * DT
        min_clearance = min(min_clearance, max(0.0, distance))
        if distance <= 0.18:
            collided = True
            break

    return E6TrialMetrics(
        seed=seed,
        condition="DNp01-Ablated" if dnp01_ablated else "DNp01-Intact",
        dnp01_ablated=dnp01_ablated,
        collided=collided,
        escaped=escaped,
        min_clearance_m=round(min_clearance, 4),
        trigger_distance_m=round(trigger_dist, 4),
        peak_dnp01_v=round(peak_v, 4),
    )


def _median_iqr(vals: list[float]) -> tuple[float, float]:
    s = sorted(vals)
    q25 = s[len(s) // 4]
    q75 = s[(3 * len(s)) // 4]
    return statistics.median(s), q75 - q25


def run_e6(out_dir: Path | None = None) -> dict:
    out_dir = out_dir or (Path("docs") / "results")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[E6TrialMetrics] = []
    for ablated in (False, True):
        for seed in SEEDS:
            rows.append(run_trial(seed, dnp01_ablated=ablated))

    csv_path = out_dir / "e6_connectome_ablation.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(E6TrialMetrics.__dataclass_fields__.keys()))
        writer.writeheader()
        for r in rows:
            writer.writerow(r.__dict__)

    summary: dict[str, dict] = {}
    for cond in ("DNp01-Intact", "DNp01-Ablated"):
        sub = [r for r in rows if r.condition == cond]
        clr_med, clr_iqr = _median_iqr([r.min_clearance_m for r in sub])
        trig_vals = [r.trigger_distance_m for r in sub if r.escaped]
        trig_med, trig_iqr = _median_iqr(trig_vals) if trig_vals else (0.0, 0.0)
        summary[cond] = {
            "n": len(sub),
            "collisions": sum(r.collided for r in sub),
            "collision_rate_pct": round(100.0 * sum(r.collided for r in sub) / len(sub), 1),
            "escape_rate_pct": round(100.0 * sum(r.escaped for r in sub) / len(sub), 1),
            "min_clearance_median_m": round(clr_med, 3),
            "min_clearance_iqr_m": round(clr_iqr, 3),
            "trigger_distance_median_m": round(trig_med, 3),
            "trigger_distance_iqr_m": round(trig_iqr, 3),
        }

    (out_dir / "e6_connectome_ablation.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    md = [
        "# Experiment E6 (Stretch): DNp01 Connectome Reflex Ablation (25 Seeds/Condition)",
        "",
        "| Condition | Collisions | Collision Rate | Escape Rate | Min Clearance Median (IQR) [m] | Trigger Distance Median (IQR) [m] |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cond in ("DNp01-Intact", "DNp01-Ablated"):
        s = summary[cond]
        md.append(
            f"| {cond} | {s['collisions']}/{s['n']} | {s['collision_rate_pct']}% | "
            f"{s['escape_rate_pct']}% | {s['min_clearance_median_m']} ({s['min_clearance_iqr_m']}) | "
            f"{s['trigger_distance_median_m']} ({s['trigger_distance_iqr_m']}) |"
        )
    (out_dir / "e6_connectome_ablation.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # Ablation figure
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0))
    conds = ["DNp01-Intact", "DNp01-Ablated"]
    coll_rates = [summary[c]["collision_rate_pct"] for c in conds]
    bars = axes[0].bar(conds, coll_rates, color=["#2ca02c", "#d62728"], alpha=0.8)
    axes[0].set_ylim(0, 110)
    axes[0].set_ylabel("Collision Rate (%)")
    axes[0].set_title("Collision Rate: DNp01 Intact vs. Ablated")
    axes[0].grid(True, axis="y", alpha=0.3)
    for bar, val in zip(bars, coll_rates):
        axes[0].text(bar.get_x() + bar.get_width() / 2.0, val + 3.0, f"{val:.1f}%", ha="center")

    clr_data = [[r.min_clearance_m for r in rows if r.condition == c] for c in conds]
    bp = axes[1].boxplot(clr_data, tick_labels=conds, patch_artist=True, showfliers=False)
    for patch, col in zip(bp["boxes"], ["#2ca02c", "#d62728"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.65)
    axes[1].axhline(0.18, color="#333333", linestyle="--", linewidth=1.1, label="Collision radius")
    axes[1].set_ylabel("Minimum Clearance (m)")
    axes[1].set_title("Closest Approach Before Escape / Impact")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend()

    fig.suptitle("Experiment E6: Connectome DNp01 Reflex Ablation (25 Seeds)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "e6_connectome_ablation.png", dpi=150)
    plt.close(fig)

    return summary


if __name__ == "__main__":
    print(json.dumps(run_e6(), indent=2))
