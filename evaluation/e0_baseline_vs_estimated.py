import json
import statistics
from pathlib import Path

from simulation.evaluate import (
    SCENARIOS,
    generate_extra_scenarios,
    run_scenario,
)
from simulation.stress_test import SCENARIOS_PER_SEED, SEEDS


CONDITIONS = {
    "Baseline-GT": {
        "use_ground_truth": True,
        "gyro_bias": 0.0,
        "gyro_noise_std": 0.0,
        "speed_noise_std": 0.0,
    },
    "Estimated-Clean": {
        "use_ground_truth": False,
        "gyro_bias": 0.0,
        "gyro_noise_std": 0.0,
        "speed_noise_std": 0.0,
    },
    "Estimated-Noisy": {
        "use_ground_truth": False,
        "gyro_bias": 0.005,      # ~0.29 deg/s constant gyro bias
        "gyro_noise_std": 0.02,  # rad/s gyro white noise
        "speed_noise_std": 0.03, # m/s odometry noise
    },
}


def summarize(results: list[dict]) -> dict:
    errors = [r["final_distance_m"] for r in results]
    sorted_err = sorted(errors)
    n = len(sorted_err)
    q25 = sorted_err[n // 4]
    q75 = sorted_err[(3 * n) // 4]

    return {
        "total": n,
        "success_005m": sum(r["arrival"] for r in results),
        "success_005m_pct": round(100.0 * sum(r["arrival"] for r in results) / n, 2),
        "success_025m": sum(r["arrival_025m"] for r in results),
        "success_025m_pct": round(100.0 * sum(r["arrival_025m"] for r in results) / n, 2),
        "collision_scenarios": sum(r["collision_steps"] > 0 for r in results),
        "median_error_m": round(statistics.median(errors), 3),
        "iqr_error_m": round(q75 - q25, 3),
        "max_error_m": round(max(errors), 3),
    }


def run_e0():
    bench_scenarios = dict(SCENARIOS)
    bench_scenarios.update(generate_extra_scenarios())

    stress_scenarios = []
    for seed in SEEDS:
        for name, obs in generate_extra_scenarios(
            count=SCENARIOS_PER_SEED, seed=seed
        ).items():
            stress_scenarios.append((f"Seed {seed} - {name}", obs, seed))

    report = {"benchmark_25": {}, "stress_200": {}}

    for cond_name, params in CONDITIONS.items():
        bench_res = [
            run_scenario(name, obs, seed=42, **params)
            for name, obs in bench_scenarios.items()
        ]
        stress_res = [
            run_scenario(name, obs, seed=seed, **params)
            for name, obs, seed in stress_scenarios
        ]

        report["benchmark_25"][cond_name] = summarize(bench_res)
        report["stress_200"][cond_name] = summarize(stress_res)

    results_dir = Path("docs") / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    json_path = results_dir / "e0_results.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        "# Experiment E0: Ground-Truth Baseline vs. Estimated State",
        "",
        "## 25-Scenario Benchmark",
        "| Condition | Success (<=0.05m) | Success (<=0.25m) | Collisions | Median Error (m) | IQR (m) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cond, s in report["benchmark_25"].items():
        md_lines.append(
            f"| {cond} | {s['success_005m']}/{s['total']} ({s['success_005m_pct']}%) | "
            f"{s['success_025m']}/{s['total']} ({s['success_025m_pct']}%) | "
            f"{s['collision_scenarios']} | {s['median_error_m']} | {s['iqr_error_m']} |"
        )

    md_lines.extend([
        "",
        "## 200-Scenario Multi-Seed Stress Test",
        "| Condition | Success (<=0.05m) | Success (<=0.25m) | Collisions | Median Error (m) | IQR (m) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for cond, s in report["stress_200"].items():
        md_lines.append(
            f"| {cond} | {s['success_005m']}/{s['total']} ({s['success_005m_pct']}%) | "
            f"{s['success_025m']}/{s['total']} ({s['success_025m_pct']}%) | "
            f"{s['collision_scenarios']} | {s['median_error_m']} | {s['iqr_error_m']} |"
        )

    md_path = results_dir / "e0_summary.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(md_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    run_e0()