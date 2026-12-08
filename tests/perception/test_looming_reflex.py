import ast
import math
from pathlib import Path

import numpy as np

from perception.flow import FlowConfig, OpticFlowEstimator
from perception.looming import LoomingConfig, LoomingDetector, LoomingReflex
from perception.ommatidia import OmmatidiaEncoder
from tests.perception.test_ommatidia import _gaussian_blur_2d


def _render_approaching_wall_frame(
    distance_m: float,
    lateral_offset_m: float = 0.0,
    wall_half_width_m: float = 0.45,
    width: int = 160,
    height: int = 80,
    fov_rad: float = math.radians(60.0),
) -> np.ndarray:
    """Render a textured dark obstacle expanding across the forward FOV as distance shrinks."""
    angles = np.linspace(-fov_rad / 2.0, fov_rad / 2.0, width)
    left_edge = math.atan2(-wall_half_width_m - lateral_offset_m, max(distance_m, 0.05))
    right_edge = math.atan2(wall_half_width_m - lateral_offset_m, max(distance_m, 0.05))

    # Bright background with a textured dark obstacle whose edges expand outward.
    bg = np.full((height, width), 210.0, dtype=np.float64)
    in_wall = (angles >= left_edge) & (angles <= right_edge)

    # Vertical stripe texture anchored in obstacle-relative coordinates so LK tracks edge expansion.
    u_wall = (angles - left_edge) / max(right_edge - left_edge, 1e-4)
    wall_tex = 55.0 + 35.0 * np.cos(6.0 * math.pi * u_wall)
    bg[:, in_wall] = wall_tex[None, in_wall]

    return np.clip(bg, 0, 255).astype(np.uint8)


def _render_clear_yaw_frame(yaw_rad: float, width: int = 160, height: int = 80) -> np.ndarray:
    """Distant textured arena wall viewed under pure yaw rotation (no looming)."""
    fov = math.radians(60.0)
    world_angles = yaw_rad + np.linspace(fov / 2.0, -fov / 2.0, width)
    sig = 0.5 + 0.35 * np.sin(5.0 * world_angles) + 0.15 * np.cos(9.0 * world_angles)
    return np.clip(np.tile(sig, (height, 1)) * 255.0, 0, 255).astype(np.uint8)


def test_looming_fires_on_approaching_wall():
    """Acceptance 2.3: Looming detector triggers before impact on an approaching wall."""
    enc = OmmatidiaEncoder()
    flow_est = OpticFlowEstimator(FlowConfig(method="lk"))
    detector = LoomingDetector(LoomingConfig(trigger_threshold=0.9, release_threshold=0.4))

    dt = 0.1
    speed = 0.45  # m/s realistic rover approach speed
    distance = 2.0
    triggered_distance = None

    for step in range(40):
        raw = _render_approaching_wall_frame(distance)
        omm = enc.encode(raw, t_ms=int(step * dt * 1000))
        flow = flow_est.update(omm)
        loom = detector.update(flow, omm)
        if loom.detected and triggered_distance is None:
            triggered_distance = distance
            break
        distance -= speed * dt

    assert triggered_distance is not None, "Looming detector failed to fire before collision"
    assert triggered_distance > 0.35, f"Looming fired too late: {triggered_distance:.2f} m"


def test_looming_false_positive_rate_under_5_percent_in_clear_runs():
    """Acceptance 2.3: False-positive rate < 5% during pure yaw rotation and clear cruising."""
    enc = OmmatidiaEncoder()
    flow_est = OpticFlowEstimator(FlowConfig(method="lk"))
    detector = LoomingDetector(LoomingConfig(trigger_threshold=0.9, release_threshold=0.4))

    rng = np.random.default_rng(7)
    false_positives = 0
    total_steps = 100
    yaw = 0.0

    for step in range(total_steps):
        raw = _render_clear_yaw_frame(yaw)
        noisy = np.clip(raw.astype(np.int16) + rng.integers(-4, 5, raw.shape), 0, 255).astype(np.uint8)
        omm = enc.encode(noisy, t_ms=step * 100)
        flow = flow_est.update(omm)
        loom = detector.update(flow, omm)
        if loom.detected:
            false_positives += 1
        yaw += 0.6 * 0.1

    fp_rate = false_positives / total_steps
    assert fp_rate < 0.05, f"False-positive rate {fp_rate:.2%} >= 5%"


def test_reflex_lesion_raises_collision_rate_in_synthetic_trials():
    """Acceptance 2.4: Turning looming reflex OFF raises collision rate in approach tests."""

    def run_approach_trial(reflex_enabled: bool, lateral_offset_m: float) -> bool:
        enc = OmmatidiaEncoder()
        flow_est = OpticFlowEstimator(FlowConfig(method="lk"))
        reflex = LoomingReflex(
            detector=LoomingDetector(LoomingConfig(trigger_threshold=0.9, release_threshold=0.4)),
            enabled=reflex_enabled,
        )

        distance = 2.0
        speed = 0.45
        dt = 0.1
        for step in range(45):
            raw = _render_approaching_wall_frame(distance, lateral_offset_m=lateral_offset_m)
            omm = enc.encode(raw, t_ms=step * 100)
            flow = flow_est.update(omm)
            adv = reflex.step(flow, omm)
            if adv.triggered:
                # Governor honors advisory and avoids collision.
                return False
            distance -= speed * dt
            if distance <= 0.15:
                return True  # collided
        return False

    offsets = [-0.15, -0.05, 0.0, 0.05, 0.15]
    collisions_intact = sum(run_approach_trial(True, off) for off in offsets)
    collisions_lesioned = sum(run_approach_trial(False, off) for off in offsets)

    assert collisions_intact == 0
    assert collisions_lesioned > collisions_intact


def test_reflex_lesion_flag_and_turn_direction():
    enc = OmmatidiaEncoder()
    flow_est = OpticFlowEstimator()
    reflex = LoomingReflex(
        detector=LoomingDetector(LoomingConfig(trigger_threshold=0.5, release_threshold=0.2, min_consecutive_frames=1)),
        enabled=False,
    )

    # Even on rapid approach, lesioned reflex must emit triggered=False and lesioned=True.
    for step, dist in enumerate([1.5, 1.0, 0.6]):
        omm = enc.encode(_render_approaching_wall_frame(dist), t_ms=step * 100)
        flow = flow_est.update(omm)
        adv = reflex.step(flow, omm)
        assert not adv.triggered
        assert adv.lesioned
        assert adv.reverse_cmd == 0.0 and adv.turn_cmd == 0.0


def test_perception_has_no_ground_truth_imports():
    """CI invariant: perception/ modules must never import simulation.world."""
    perception_dir = Path(__file__).resolve().parents[2] / "perception"
    for py_file in perception_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8-sig"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("simulation.world"), (
                        f"Ground-truth import in {py_file.name}: {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("simulation.world"), (
                    f"Ground-truth import in {py_file.name}: {mod}"
                )


def test_looming_fires_under_blur_noise_and_handles_dropped_frames():
    """§10 mitigation: Looming still triggers pre-impact under blur, noise, and None frame drops."""
    enc = OmmatidiaEncoder()
    flow_est = OpticFlowEstimator(FlowConfig(method="lk"))
    reflex = LoomingReflex(
        detector=LoomingDetector(LoomingConfig(trigger_threshold=0.85, release_threshold=0.4)),
        enabled=True,
    )
    rng = np.random.default_rng(33)

    distance = 2.0
    speed = 0.45
    dt = 0.1
    triggered_distance = None

    for step in range(42):
        t_ms = int(step * dt * 1000)
        if step % 5 == 2:
            # Dropped frame must not crash or falsely fire reflex
            adv_drop = reflex.step(flow_est.update(enc.encode(None, t_ms=t_ms)), None)
            assert not adv_drop.triggered
            distance -= speed * dt
            continue

        raw = _render_approaching_wall_frame(distance)
        blurred = _gaussian_blur_2d(raw, sigma=1.5)
        noisy = np.clip(
            blurred.astype(np.float64) + rng.normal(0.0, 5.0, blurred.shape),
            0,
            255,
        ).astype(np.uint8)
        omm = enc.encode(noisy, t_ms=t_ms)
        flow = flow_est.update(omm)
        adv = reflex.step(flow, omm)
        if adv.triggered:
            triggered_distance = distance
            break
        distance -= speed * dt

    assert triggered_distance is not None
    assert triggered_distance > 0.30


def test_looming_clear_blurred_noisy_yaw_false_positives_under_5_percent():
    """§10 mitigation: Blurred + noisy yaw rotation with lighting shifts & drops keeps FP < 5%."""
    enc = OmmatidiaEncoder()
    flow_est = OpticFlowEstimator(FlowConfig(method="lk"))
    detector = LoomingDetector(LoomingConfig(trigger_threshold=0.9, release_threshold=0.4))
    rng = np.random.default_rng(77)

    false_positives = 0
    total_steps = 100
    yaw = 0.0

    for step in range(total_steps):
        if step % 7 == 3:
            loom = detector.update(flow_est.update(None), None)
        else:
            raw = _render_clear_yaw_frame(yaw)
            gain = 0.65 + 0.5 * math.sin(step * 0.1)
            lit = np.clip(raw.astype(np.float64) * gain + 15.0, 0, 255).astype(np.uint8)
            blurred = _gaussian_blur_2d(lit, sigma=1.6)
            noisy = np.clip(
                blurred.astype(np.float64) + rng.normal(0.0, 6.0, blurred.shape),
                0,
                255,
            ).astype(np.uint8)
            omm = enc.encode(noisy, t_ms=step * 100)
            loom = detector.update(flow_est.update(omm), omm)
        if loom.detected:
            false_positives += 1
        yaw += 0.6 * 0.1

    assert (false_positives / total_steps) < 0.05
