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


def test_ommatidia_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        OmmatidiaConfig(rows=8, cols=15)  # odd cols cannot split into L/R hemifields

    enc = OmmatidiaEncoder()
    with pytest.raises(ValueError):
        enc.encode(np.zeros((8, 16, 3), dtype=np.uint8))  # RGB instead of grayscale
