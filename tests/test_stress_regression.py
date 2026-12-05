from simulation.evaluate import run_scenario


def test_seed_2026_generated_07_regression():
    """Regression test for Task 1.7 limit-cycle trap scenario."""
    obstacles = [
        (2.43, 4.99, 0.39),
        (3.48, 3.19, 0.45),
        (2.43, 0.22, 0.46),
        (0.74, -0.1, 0.47),
        (4.83, 3.82, 0.48),
        (2.25, 0.2, 0.42),
    ]
    result = run_scenario(
        "Seed 2026 - Generated 07",
        obstacles,
        use_ground_truth=False,
        seed=2026,
    )
    assert result["collision_steps"] == 0
    assert result["arrival_025m"] is True