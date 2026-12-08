import numpy as np
import pytest

from perception.ommatidia import OmmatidiaConfig, OmmatidiaEncoder


def test_ommatidia_deterministic_on_fixture_frames():
    enc = OmmatidiaEncoder(OmmatidiaConfig(rows=8, cols=16, normalize_mode="zscore"))

    # Non-divisible resolution (e.g., 60x100) still downsamples deterministically
    rng = np.random.default_rng(123)
    fixture = rng.integers(0, 256, size=(60, 100), dtype=np.uint8)

    out1 = enc.encode(fixture, t_ms=100)
    out2 = enc.encode(fixture.copy(), t_ms=100)

    assert out1 is not None and out2 is not None
    assert out1.grid.shape == (8, 16)
    assert out1.left_hemifield.shape == (8, 8)
    assert out1.right_hemifield.shape == (8, 8)
    assert out1.flat.shape == (128,)
    assert np.array_equal(out1.grid, out2.grid)
    assert np.array_equal(out1.left_hemifield, out1.grid[:, :8])
    assert np.array_equal(out1.right_hemifield, out1.grid[:, 8:])


def test_ommatidia_brightness_normalisation_invariance():
    enc = OmmatidiaEncoder(OmmatidiaConfig(rows=8, cols=16, normalize_mode="zscore"))

    # Horizontal gradient pattern under two different global brightness/contrast scales
    base = np.tile(np.linspace(40, 140, 64, dtype=np.float64), (32, 1))
    bright = np.clip(base * 1.4 + 30.0, 0, 255).astype(np.uint8)
    dim = np.clip(base * 0.6, 0, 255).astype(np.uint8)

    out_bright = enc.encode(bright, t_ms=0)
    out_dim = enc.encode(dim, t_ms=100)

    assert out_bright is not None and out_dim is not None
    assert np.allclose(out_bright.grid, out_dim.grid, atol=0.05)
    assert out_bright.mean_luminance > out_dim.mean_luminance


def test_ommatidia_none_and_uniform_frame_handling():
    enc = OmmatidiaEncoder()
    assert enc.encode(None, t_ms=50) is None

    uniform = np.full((32, 64), 128, dtype=np.uint8)
    out = enc.encode(uniform, t_ms=100)
    assert out is not None
    assert np.allclose(out.grid, 0.0)
    assert np.isfinite(out.grid).all()


def _gaussian_blur_2d(img: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    """Separable 2D Gaussian blur using pure NumPy (no SciPy/OpenCV dependency)."""
    radius = max(1, int(math.ceil(2.5 * sigma))) if "math" in globals() else max(1, int(2.5 * sigma + 1))
    xs = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (xs / sigma) ** 2)
    kernel /= kernel.sum()
    pad = radius
    # Blur horizontally then vertically with edge replication
    h_padded = np.pad(img.astype(np.float64), ((0, 0), (pad, pad)), mode="edge")
    horiz = np.apply_along_axis(lambda r: np.convolve(r, kernel, mode="valid"), 1, h_padded)
    v_padded = np.pad(horiz, ((pad, pad), (0, 0)), mode="edge")
    vert = np.apply_along_axis(lambda c: np.convolve(c, kernel, mode="valid"), 0, v_padded)
    return np.clip(vert, 0, 255).astype(np.uint8)


def test_ommatidia_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        OmmatidiaConfig(rows=8, cols=15)  # odd cols cannot split into L/R hemifields

    enc = OmmatidiaEncoder()
    with pytest.raises(ValueError):
        enc.encode(np.zeros((8, 16, 3), dtype=np.uint8))  # RGB instead of grayscale


def test_ommatidia_robust_to_blur_noise_and_illumination_ramp():
    """§10 mitigation: coarse 8x16 ommatidia preserve structure under blur, noise, and lighting shifts."""
    enc = OmmatidiaEncoder(OmmatidiaConfig(rows=8, cols=16, normalize_mode="zscore"))
    rng = np.random.default_rng(42)

    xs = np.linspace(0.0, 2.0 * np.pi, 160)
    clean_pattern = 128.0 + 70.0 * np.sin(2.0 * xs) + 30.0 * np.cos(3.0 * xs)
    clean = np.clip(np.tile(clean_pattern, (80, 1)), 0, 255).astype(np.uint8)
    ref = enc.encode(clean, t_ms=0)
    assert ref is not None

    # Degrade with Gaussian blur + additive sensor readout noise + global dimming/brightening
    for scale, offset in ((0.45, 10.0), (1.35, 35.0)):
        lit = np.clip(clean.astype(np.float64) * scale + offset, 0, 255).astype(np.uint8)
        blurred = _gaussian_blur_2d(lit, sigma=1.8)
        noisy = np.clip(
            blurred.astype(np.float64) + rng.normal(0.0, 6.0, blurred.shape),
            0,
            255,
        ).astype(np.uint8)
        out = enc.encode(noisy, t_ms=100)
        assert out is not None
        corr = float(np.dot(ref.flat, out.flat) / (np.linalg.norm(ref.flat) * np.linalg.norm(out.flat)))
        assert corr > 0.90, f"Ommatidia correlation degraded too much ({corr:.3f}) under scale={scale}"
