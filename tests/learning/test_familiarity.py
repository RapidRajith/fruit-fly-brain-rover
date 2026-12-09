import ast
import math
from pathlib import Path

import numpy as np

from learning.familiarity import (
    FamiliarityConfig,
    VisualFamiliarityController,
    apply_cpu4_reset,
    apply_cx_visual_reset,
)
from navigation.cx import CentralComplex
from navigation.home_vector import HomeVector
from perception.ommatidia import OmmatidiaEncoder
from perception.snapshots import SnapshotConfig, SnapshotGraph
from tests.perception.test_snapshots import _render_arena_landmarks


def test_rotational_familiarity_scan_steers_back_onto_route():
    """Mental rotation scan produces turn bias steering toward the stored view heading."""
    enc = OmmatidiaEncoder()
    graph = SnapshotGraph(SnapshotConfig(novelty_threshold=0.10))

    # Store one snapshot at (0.5, 0.5, heading=0.0)
    ref_omm = enc.encode(_render_arena_landmarks(0.5, 0.5, heading_rad=0.0), t_ms=0)
    graph.step(ref_omm, est_heading_rad=0.0, cpu4_vector=(0.5, 0.5))

    ctrl = VisualFamiliarityController(
        FamiliarityConfig(reset_threshold=0.95, route_threshold=0.50, cooldown_steps=0)
    )

    # Rover is rotated -0.18 rad (right of route), while estimated heading has drifted to 0.0.
    # To align back onto the route, rover must turn LEFT (+turn_bias > 0).
    perturbed = enc.encode(_render_arena_landmarks(0.5, 0.5, heading_rad=-0.18), t_ms=100)
    res_right_off = ctrl.evaluate(perturbed, graph, est_heading_rad=0.0, current_cpu4=(0.5, 0.5))
    assert res_right_off.route_turn_bias > 0.0

    # Rover is rotated +0.18 rad (left of route) -> must turn RIGHT (-turn_bias < 0).
    perturbed_left = enc.encode(_render_arena_landmarks(0.5, 0.5, heading_rad=0.18), t_ms=200)
    res_left_off = ctrl.evaluate(perturbed_left, graph, est_heading_rad=0.0, current_cpu4=(0.5, 0.5))
    assert res_left_off.route_turn_bias < 0.0


def test_visual_reset_beats_raw_noisy_path_integration_over_long_route():
    """Acceptance 2.6: Visual reset reduces drift vs raw PI over long noisy routes."""
    enc = OmmatidiaEncoder()
    graph = SnapshotGraph(SnapshotConfig(novelty_threshold=0.04))

    # Outbound route waypoints (0 -> 2.0 m along x, then back) with clean teaching pass
    route = [(i * 0.25, 0.0, 0.0) for i in range(9)] + [
        (2.0 - i * 0.25, 0.4, math.pi) for i in range(9)
    ]
    for idx, (x, y, h) in enumerate(route):
        omm = enc.encode(_render_arena_landmarks(x, y, h), t_ms=idx * 100)
        graph.step(omm, est_heading_rad=h, cpu4_vector=(x, y))

    # Long noisy traversal across 3 laps with realistic cumulative gyro-bias heading drift
    hv_pi_only = HomeVector()
    hv_visual_reset = HomeVector()
    ctrl = VisualFamiliarityController(
        FamiliarityConfig(reset_threshold=0.85, blend_alpha=0.90, cooldown_steps=1)
    )

    dt = 0.5
    speed_true = 0.5
    gyro_bias_rad_s = 0.03  # ~1.7 deg/s cumulative heading drift
    accum_heading_drift = 0.0
    resets_triggered = 0

    for lap in range(3):
        for step_idx, (x_true, y_true, h_true) in enumerate(route):
            if lap == 0 and step_idx == 0:
                continue
            prev_x, prev_y, _ = route[step_idx - 1] if step_idx > 0 else route[-1]
            step_dist = math.hypot(x_true - prev_x, y_true - prev_y)
            move_heading = math.atan2(y_true - prev_y, x_true - prev_x) if step_dist > 1e-9 else h_true

            accum_heading_drift += gyro_bias_rad_s * dt
            drifted_heading = move_heading + accum_heading_drift

            hv_pi_only.update(drifted_heading, step_dist / dt if step_dist > 1e-9 else 0.0, dt)
            hv_visual_reset.update(drifted_heading, step_dist / dt if step_dist > 1e-9 else 0.0, dt)

            # Use a modest gyro estimate (small drift) for visual compass alignment,
            # or evaluate at true camera view with slightly drifted est_heading.
            omm = enc.encode(
                _render_arena_landmarks(x_true, y_true, h_true),
                t_ms=(lap * len(route) + step_idx) * 500,
            )
            res = ctrl.evaluate(
                omm,
                graph,
                est_heading_rad=h_true + 0.05,
                current_cpu4=(hv_visual_reset.x, hv_visual_reset.y),
            )
            if apply_cpu4_reset(hv_visual_reset, res):
                resets_triggered += 1

    final_true_x, final_true_y, _ = route[-1]
    err_pi_only = math.hypot(hv_pi_only.x - final_true_x, hv_pi_only.y - final_true_y)
    err_visual_reset = math.hypot(hv_visual_reset.x - final_true_x, hv_visual_reset.y - final_true_y)

    assert resets_triggered >= 3
    assert err_visual_reset < err_pi_only * 0.5, (
        f"Visual reset error {err_visual_reset:.3f} did not beat PI-only {err_pi_only:.3f}"
    )


def test_dark_blank_arena_control_never_triggers_reset():
    """E2 control check: uniform/dark frames never produce false visual resets."""
    enc = OmmatidiaEncoder()
    graph = SnapshotGraph()
    ref = enc.encode(_render_arena_landmarks(0.0, 0.0, 0.0), t_ms=0)
    graph.step(ref, est_heading_rad=0.0, cpu4_vector=(0.0, 0.0))

    ctrl = VisualFamiliarityController(FamiliarityConfig(cooldown_steps=0))
    dark_frame = np.full((80, 160), 15, dtype=np.uint8)
    omm_dark = enc.encode(dark_frame, t_ms=100)
    res = ctrl.evaluate(omm_dark, graph, est_heading_rad=0.0, current_cpu4=(1.0, 1.0))

    assert not res.should_reset
    assert res.best_familiarity == 0.0
    assert res.route_turn_bias == 0.0


def test_cooldown_prevents_repeated_resets():
    enc = OmmatidiaEncoder()
    graph = SnapshotGraph()
    ref = enc.encode(_render_arena_landmarks(0.0, 0.0, 0.0), t_ms=0)
    graph.step(ref, est_heading_rad=0.0, cpu4_vector=(0.0, 0.0))

    ctrl = VisualFamiliarityController(FamiliarityConfig(reset_threshold=0.80, cooldown_steps=3))
    r1 = ctrl.evaluate(ref, graph, est_heading_rad=0.0, current_cpu4=(1.0, 0.0))
    r2 = ctrl.evaluate(ref, graph, est_heading_rad=0.0, current_cpu4=(1.0, 0.0))
    r3 = ctrl.evaluate(ref, graph, est_heading_rad=0.0, current_cpu4=(1.0, 0.0))
    r4 = ctrl.evaluate(ref, graph, est_heading_rad=0.0, current_cpu4=(1.0, 0.0))
    r5 = ctrl.evaluate(ref, graph, est_heading_rad=0.0, current_cpu4=(1.0, 0.0))

    assert r1.should_reset is True
    assert r2.should_reset is False
    assert r3.should_reset is False
    assert r4.should_reset is False
    assert r5.should_reset is True


def test_learning_has_no_ground_truth_imports():
    """CI invariant: learning/ modules must never import simulation.world."""
    learning_dir = Path(__file__).resolve().parents[2] / "learning"
    for py_file in learning_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8-sig"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("simulation.world")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("simulation.world")


def test_p1_central_complex_visual_reset_integration():
    """End-to-end integration: SnapshotGraph + VisualFamiliarityController -> P1 CentralComplex."""
    enc = OmmatidiaEncoder()
    graph = SnapshotGraph(SnapshotConfig(novelty_threshold=0.05))
    cx = CentralComplex(initial_heading_rad=0.0)

    # Record a snapshot at displacement (1.0, 0.0) facing heading 0.0
    snap_omm = enc.encode(_render_arena_landmarks(1.0, 0.0, 0.0), t_ms=0)
    graph.step(snap_omm, est_heading_rad=0.0, cpu4_vector=(1.0, 0.0))

    # Simulate drifted CentralComplex at (1.8, 0.7) with +0.18 rad heading error
    cx.blend_visual_reset(target_displacement_xy=(1.8, 0.7), weight=1.0, target_heading_rad=0.18)
    ctrl = VisualFamiliarityController(
        FamiliarityConfig(reset_threshold=0.90, blend_alpha=1.0, cooldown_steps=0)
    )

    # Rover is actually at (1.0, 0.0, 0.0); CX thinks heading is +0.18 -> offset is -0.175 rad
    res = ctrl.evaluate(
        snap_omm,
        graph,
        est_heading_rad=cx.decode().decoded_heading_rad,
        current_cpu4=cx.decode().displacement_xy,
    )
    assert apply_cx_visual_reset(cx, res, apply_heading=True)

    decoded = cx.decode()
    assert math.isclose(decoded.displacement_xy[0], 1.0, abs_tol=1e-6)
    assert math.isclose(decoded.displacement_xy[1], 0.0, abs_tol=1e-6)
    assert abs(decoded.decoded_heading_rad) < 0.02
