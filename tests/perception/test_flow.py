import math
import time

import numpy as np
import pytest

from perception.flow import FlowConfig, OpticFlowEstimator
from perception.ommatidia import OmmatidiaEncoder


def _render_cylindrical_panorama_frame(
    yaw_rad: float,
    width: int = 160,
    height: int = 80,
    fov_rad: float = math.radians(60.0),
) -> np.ndarray:
    """Render a deterministic textured 360-deg panorama projected into a 60-deg camera."""
    # Column angles in world coordinates: when camera rotates +yaw (left/CCW),
    # column angles span [yaw + fov/2 (left edge) .. yaw - fov/2 (right edge)].
    # Wait: in image coordinates c=0 is left (+fov/2) and c=W-1 is right (-fov/2).
    # Let's verify: if camera yaw increases (+delta), a stationary feature at theta=0
    # moves from center toward the RIGHT edge (-fov/2 relative to camera, larger col c).
    rel_angles = np.linspace(fov_rad / 2.0, -fov_rad / 2.0, width)
    world_angles = yaw_rad + rel_angles

    # Smooth multi-frequency texture so 8x16 ommatidia sample cleanly without aliasing.
    sig = (
        0.45 * np.sin(4.0 * world_angles)
        + 0.35 * np.cos(7.0 * world_angles + 0.5)
        + 0.20 * np.sin(11.0 * world_angles)
    )
    row_mod = np.linspace(0.85, 1.15, height)[:, None]
    img = np.clip((0.5 + 0.4 * sig[None, :] * row_mod) * 255.0, 0, 255).astype(np.uint8)
    return img


@pytest.mark.parametrize("true_yaw_rate", [0.4, -0.4, 0.9, -0.9, 1.3])
def test_lk_yaw_estimate_error_under_15_percent(true_yaw_rate: float):
    """Acceptance 2.2: On synthetic rotations, yaw estimate error is under 15%."""
    fov = math.radians(60.0)
    enc = OmmatidiaEncoder()
    flow_est = OpticFlowEstimator(FlowConfig(method="lk", fov_rad=fov))

    dt = 0.1  # 10 Hz camera
    errors = []
    yaw = 0.0
    for step in range(15):
        raw = _render_cylindrical_panorama_frame(yaw, fov_rad=fov)
        omm = enc.encode(raw, t_ms=int(step * dt * 1000))
        est = flow_est.update(omm)
        if est.valid:
            rel_err = abs(est.yaw_rate_rad_s - true_yaw_rate) / abs(true_yaw_rate)
            errors.append(rel_err)
            # Optomotor stabilization must oppose the observed yaw direction.
            assert est.optomotor_yaw_cmd * true_yaw_rate < 0.0
        yaw += true_yaw_rate * dt

    assert len(errors) >= 10
    median_rel_error = float(np.median(errors))
    assert median_rel_error < 0.15, f"Median yaw error {median_rel_error:.3f} >= 0.15"


def test_hr_correlator_detects_rotation_sign():
    """T4/T5 Hassenstein-Reichardt mode tracks turn direction and optomotor sign."""
    enc = OmmatidiaEncoder()
    flow_est = OpticFlowEstimator(FlowConfig(method="hr"))

    dt = 0.1
    yaw = 0.0
    for step in range(6):
        raw = _render_cylindrical_panorama_frame(yaw)
        omm = enc.encode(raw, t_ms=int(step * dt * 1000))
        est = flow_est.update(omm)
        yaw += 0.8 * dt

    assert est.valid
    assert est.yaw_rate_rad_s > 0.0
    assert est.optomotor_yaw_cmd < 0.0


def test_flow_throughput_at_least_10_fps():
    """Acceptance 2.2: Ommatidia + optic flow pipeline runs well above 10 fps."""
    enc = OmmatidiaEncoder()
    flow_est = OpticFlowEstimator(FlowConfig(method="lk"))

    frames = [
        _render_cylindrical_panorama_frame(0.05 * i)
        for i in range(100)
    ]

    t0 = time.perf_counter()
    for i, raw in enumerate(frames):
        omm = enc.encode(raw, t_ms=i * 100)
        flow_est.update(omm)
    elapsed = time.perf_counter() - t0

    fps = len(frames) / max(elapsed, 1e-9)
    assert fps >= 10.0, f"Pipeline throughput too slow: {fps:.1f} fps"
