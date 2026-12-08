import math
import time

import numpy as np
import pytest

from perception.flow import FlowConfig, OpticFlowEstimator
from perception.ommatidia import OmmatidiaEncoder
from tests.perception.test_ommatidia import _gaussian_blur_2d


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


@pytest.mark.parametrize("true_yaw_rate", [0.6, -0.6])
def test_flow_under_blur_noise_illumination_and_frame_drops(true_yaw_rate: float):
    """§10 mitigation: LK flow stays within <15% yaw error under blur, noise, lighting ramps, and None drops."""
    fov = math.radians(60.0)
    enc = OmmatidiaEncoder()
    flow_est = OpticFlowEstimator(FlowConfig(method="lk", fov_rad=fov))
    rng = np.random.default_rng(101)

    dt = 0.1
    errors = []
    yaw = 0.0
    for step in range(25):
        t_ms = int(step * dt * 1000)
        # Drop ~20% of frames as None (simulating camera packet drops at ~10 Hz)
        if step in (3, 8, 14, 19):
            assert enc.encode(None, t_ms=t_ms) is None
            dropped_flow = flow_est.update(None)
            assert not dropped_flow.valid
            yaw += true_yaw_rate * dt
            continue

        raw = _render_cylindrical_panorama_frame(yaw, fov_rad=fov)
        # Apply time-varying illumination ramp + blur + readout noise
        gain = 0.6 + 0.6 * (step / 24.0)
        lit = np.clip(raw.astype(np.float64) * gain + 12.0, 0, 255).astype(np.uint8)
        blurred = _gaussian_blur_2d(lit, sigma=1.6)
        noisy = np.clip(
            blurred.astype(np.float64) + rng.normal(0.0, 5.0, blurred.shape),
            0,
            255,
        ).astype(np.uint8)

        omm = enc.encode(noisy, t_ms=t_ms)
        est = flow_est.update(omm)
        if est.valid:
            errors.append(abs(est.yaw_rate_rad_s - true_yaw_rate) / abs(true_yaw_rate))
        yaw += true_yaw_rate * dt

    assert len(errors) >= 12
    assert float(np.median(errors)) < 0.15
