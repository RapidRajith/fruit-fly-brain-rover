from pathlib import Path
from evaluation.experiments.homing_noise import run_experiment_e1, run_single_trial


def test_noise_free_cell_achieves_low_error():
    res = run_single_trial(
        outbound_distance_m=5.0,
        gyro_bias_pct=0.0,
        slip_pct=0.0,
        seed=42,
    )
    assert res["arrived_by_cx"] is True
    assert res["return_error_m"] < 0.25


def test_experiment_e1_generates_reproducible_artifacts(tmp_path: Path):
    summary = run_experiment_e1(trials_per_cell=2, output_dir=tmp_path)
    assert len(summary["cells"]) == 4 * 3 * 3
    assert (tmp_path / "e1_homing_noise.csv").exists()
    assert (tmp_path / "e1_homing_noise.json").exists()
    assert (tmp_path / "e1_homing_noise.md").exists()
    assert (tmp_path / "e1_homing_noise_heatmap.png").exists()