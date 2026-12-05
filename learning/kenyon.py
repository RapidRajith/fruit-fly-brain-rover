"""Layer D Mushroom Body Kenyon Cell layer (Task 2.7).

Implements a ~2,000-neuron sparse random expansion from the normalized 8x16
ommatidial view (~5% input connectivity per KC) followed by global APL-like
k-Winner-Take-All inhibition (~5% active KCs) to orthogonalize visual scenes
for dopamine-gated associative learning.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from perception.ommatidia import OmmatidiaFrame


@dataclass(frozen=True)
class KenyonConfig:
    """Configuration for the sparse random Kenyon Cell expansion layer."""

    n_inputs: int = 128          # 8x16 ommatidial receptor count
    n_kcs: int = 2000            # ~2000 Drosophila Kenyon Cells
    connection_prob: float = 0.05 # ~5% sparse random projection per KC
    active_fraction: float = 0.05 # ~5% active KCs via APL global inhibition
    seed: int = 42
    contrast_eps: float = 1e-6   # guards blank/dark frames

    def __post_init__(self) -> None:
        if self.n_inputs < 1 or self.n_kcs < 1:
            raise ValueError("n_inputs and n_kcs must be >= 1")
        if not 0.0 < self.connection_prob <= 1.0:
            raise ValueError("connection_prob must be in (0.0, 1.0]")
        if not 0.0 < self.active_fraction <= 1.0:
            raise ValueError("active_fraction must be in (0.0, 1.0]")
        if self.contrast_eps <= 0.0:
            raise ValueError("contrast_eps must be positive")


@dataclass(frozen=True)
class KenyonState:
    """Sparse population activation vector produced for one visual input."""

    activity: np.ndarray        # (n_kcs,) non-negative unit-normalized KC firing rates
    active_indices: np.ndarray  # indices of non-zero active KCs
    active_count: int
    sparsity: float             # active_count / n_kcs
    has_input: bool             # False when input was None or uniform/dark


class KenyonCellLayer:
    """Fixed sparse random projection + k-WTA Mushroom Body Kenyon Cell layer."""

    def __init__(self, config: Optional[KenyonConfig] = None) -> None:
        self.config = config or KenyonConfig()
        self.weights = self._build_sparse_projection(self.config)
        self._k_active = max(1, int(round(self.config.n_kcs * self.config.active_fraction)))

    @staticmethod
    def _build_sparse_projection(cfg: KenyonConfig) -> np.ndarray:
        """Construct seeded ~5% sparse PN->KC connectivity matrix (n_inputs, n_kcs)."""
        rng = np.random.default_rng(cfg.seed)
        fan_in = max(1, int(round(cfg.n_inputs * cfg.connection_prob)))
        proj = np.zeros((cfg.n_inputs, cfg.n_kcs), dtype=np.float64)
        weight_val = 1.0 / np.sqrt(float(fan_in))

        for kc_idx in range(cfg.n_kcs):
            chosen = rng.choice(cfg.n_inputs, size=fan_in, replace=False)
            proj[chosen, kc_idx] = weight_val
        return proj

    def _empty_state(self) -> KenyonState:
        return KenyonState(
            activity=np.zeros(self.config.n_kcs, dtype=np.float64),
            active_indices=np.empty(0, dtype=np.int64),
            active_count=0,
            sparsity=0.0,
            has_input=False,
        )

    def encode_vector(self, vec: Optional[np.ndarray]) -> KenyonState:
        """Encode a flat 1D receptor vector into sparse ~5%-active KC activations."""
        if vec is None:
            return self._empty_state()

        arr = np.asarray(vec, dtype=np.float64).reshape(-1)
        if arr.shape[0] != self.config.n_inputs:
            raise ValueError(
                f"Expected input length {self.config.n_inputs}, got {arr.shape[0]}"
            )

        norm = float(np.linalg.norm(arr))
        if norm < self.config.contrast_eps:
            return self._empty_state()

        # Linear dendritic sum followed by APL-like k-Winner-Take-All gating.
        raw = arr @ self.weights
        k = min(self._k_active, self.config.n_kcs)
        top_idx = np.argpartition(raw, -k)[-k:]
        top_vals = raw[top_idx]

        # Keep only strictly positive activations among top-k candidates.
        pos_mask = top_vals > 0.0
        if not np.any(pos_mask):
            return self._empty_state()

        active_idx = np.sort(top_idx[pos_mask])
        activity = np.zeros(self.config.n_kcs, dtype=np.float64)
        activity[active_idx] = raw[active_idx]

        act_norm = float(np.linalg.norm(activity))
        if act_norm > 0.0:
            activity /= act_norm

        active_count = int(active_idx.shape[0])
        return KenyonState(
            activity=activity,
            active_indices=active_idx,
            active_count=active_count,
            sparsity=active_count / float(self.config.n_kcs),
            has_input=True,
        )

    def encode(self, ommatidia: Optional[OmmatidiaFrame]) -> KenyonState:
        """Encode an OmmatidiaFrame into sparse KC activations."""
        if ommatidia is None:
            return self._empty_state()
        return self.encode_vector(ommatidia.flat)
