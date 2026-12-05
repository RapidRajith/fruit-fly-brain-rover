"""Layer C topological snapshot graph for visual place memory (Task 2.5).

Stores compressed ommatidial views paired with P1's Central Complex (CPU4 /
HomeVector) estimate and estimated heading whenever visual novelty exceeds a
threshold. Nodes are linked by observed traversal edges only—there is strictly
no SLAM, no occupancy grid, and no metric loop-closure optimiser anywhere.
"""

from dataclasses import dataclass
import math
from typing import Optional

import numpy as np

from navigation.heading import normalize_angle
from perception.ommatidia import OmmatidiaFrame


@dataclass(frozen=True)
class SnapshotConfig:
    """Configuration for novelty-gated topological snapshot memory."""

    novelty_threshold: float = 0.35   # cosine distance above which a new node is stored
    max_nodes: int = 200              # hard cap on stored snapshot nodes
    fov_rad: float = math.radians(60.0)
    min_overlap_cols: int = 6         # minimum overlapping columns for valid match
    contrast_eps: float = 1e-6        # minimum L2 norm (guards blank/dark frames)

    def __post_init__(self) -> None:
        if not 0.0 <= self.novelty_threshold <= 1.0:
            raise ValueError("novelty_threshold must be in [0.0, 1.0]")
        if self.max_nodes < 1 or self.min_overlap_cols < 1:
            raise ValueError("max_nodes and min_overlap_cols must be >= 1")
        if self.fov_rad <= 0.0 or self.contrast_eps <= 0.0:
            raise ValueError("fov_rad and contrast_eps must be positive")


@dataclass
class SnapshotNode:
    """One topological place node pairing an ommatidial view with P1 state."""

    node_id: int
    grid: np.ndarray                 # (rows, cols) normalised ommatidia grid
    heading_rad: float               # P1 estimated heading at capture
    cpu4_vector: tuple[float, float] # P1 CPU4 / HomeVector (x, y) at capture
    t_ms: int
    visit_count: int = 1


@dataclass
class SnapshotEdge:
    """Directed traversal edge between two consecutively visited snapshot nodes."""

    src_id: int
    dst_id: int
    traversal_count: int = 1
    last_t_ms: int = 0


@dataclass(frozen=True)
class SnapshotMatch:
    """Result of querying/updating the SnapshotGraph for one camera frame."""

    active_node_id: Optional[int]
    matched_node_id: Optional[int]
    distance: float         # [0, 1] normalized dissimilarity (0 = exact match)
    similarity: float       # 1.0 - distance in [0, 1]
    stored_new_node: bool
    has_contrast: bool


def align_ommatidia_view(
    grid: np.ndarray,
    source_heading_rad: float,
    target_heading_rad: float,
    fov_rad: float = math.radians(60.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate `grid` horizontally from `source_heading_rad` into `target_heading_rad`.

    Uses linear column interpolation across the limited forward FOV and returns
    `(aligned_grid, valid_col_mask)` where `valid_col_mask` marks columns that
    actually fall inside the source camera's field of view (no false wrap-around).
    """
    _, cols = grid.shape
    delta_theta = normalize_angle(target_heading_rad - source_heading_rad)
    rad_per_col = fov_rad / float(cols)
    delta_cols = delta_theta / rad_per_col

    target_cols = np.arange(cols, dtype=np.float64)
    src_cols = target_cols - delta_cols
    valid_mask = (src_cols >= 0.0) & (src_cols <= float(cols - 1))

    if not np.any(valid_mask):
        return np.zeros_like(grid, dtype=np.float64), valid_mask

    clipped = np.clip(src_cols, 0.0, float(cols - 1))
    c0 = np.floor(clipped).astype(int)
    c1 = np.minimum(c0 + 1, cols - 1)
    alpha = clipped - c0

    aligned = (1.0 - alpha[None, :]) * grid[:, c0] + alpha[None, :] * grid[:, c1]
    aligned[:, ~valid_mask] = 0.0
    return aligned, valid_mask


def view_similarity(
    grid_a: np.ndarray,
    grid_b: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    min_overlap_cols: int = 6,
    contrast_eps: float = 1e-6,
) -> tuple[float, bool]:
    """Compute bounded cosine similarity in [0, 1] over valid overlapping columns.

    Returns `(similarity, has_contrast)`. Blank/uniform frames return `(0.0, False)`
    so dark-arena controls cannot fabricate false matches.
    """
    if valid_mask is not None:
        if int(np.count_nonzero(valid_mask)) < min_overlap_cols:
            return 0.0, False
        vec_a = grid_a[:, valid_mask].reshape(-1)
        vec_b = grid_b[:, valid_mask].reshape(-1)
    else:
        vec_a = grid_a.reshape(-1)
        vec_b = grid_b.reshape(-1)

    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))
    if norm_a < contrast_eps or norm_b < contrast_eps:
        return 0.0, False

    cos_sim = float(np.dot(vec_a, vec_b) / (norm_a * norm_b))
    cos_sim = max(-1.0, min(1.0, cos_sim))
    # Map [-1, 1] -> [0, 1] cleanly so identical=1.0, orthogonal=0.5, opposite=0.0.
    similarity = 0.5 * (cos_sim + 1.0)
    return similarity, True


class SnapshotGraph:
    """Topological graph of compass-aligned ommatidial views and CPU4 vectors."""

    def __init__(self, config: Optional[SnapshotConfig] = None) -> None:
        self.config = config or SnapshotConfig()
        self.nodes: list[SnapshotNode] = []
        self.edges: dict[tuple[int, int], SnapshotEdge] = {}
        self.active_node_id: Optional[int] = None

    def reset(self) -> None:
        """Clear all stored snapshot nodes, traversal edges, and active cursor."""
        self.nodes.clear()
        self.edges.clear()
        self.active_node_id = None

    @property
    def node_count(self) -> int:
        return len(self.nodes)

    @property
    def edge_count(self) -> int:
        return len(self.edges)

    def neighbors(self, node_id: int) -> list[int]:
        """Return destination node IDs reachable from `node_id` via traversal edges."""
        return [dst for (src, dst) in self.edges if src == node_id]

    def _record_edge(self, src_id: Optional[int], dst_id: int, t_ms: int) -> None:
        if src_id is None or src_id == dst_id:
            return
        key = (src_id, dst_id)
        if key in self.edges:
            edge = self.edges[key]
            edge.traversal_count += 1
            edge.last_t_ms = t_ms
        else:
            self.edges[key] = SnapshotEdge(
                src_id=src_id,
                dst_id=dst_id,
                traversal_count=1,
                last_t_ms=t_ms,
            )

    def match_view(
        self,
        grid: np.ndarray,
        est_heading_rad: float,
    ) -> tuple[Optional[SnapshotNode], float, bool]:
        """Find the best compass-aligned match in the graph without modifying it.

        Returns `(best_node, best_similarity, frame_has_contrast)`. When the input
        frame has contrast but no stored node shares overlapping FOV columns,
        returns `(None, 0.0, True)` so `step()` treats the view as novel.
        """
        frame_has_contrast = float(np.linalg.norm(grid)) >= self.config.contrast_eps
        if not frame_has_contrast or not self.nodes:
            return None, 0.0, frame_has_contrast

        best_node: Optional[SnapshotNode] = None
        best_sim = -1.0

        for node in self.nodes:
            aligned, mask = align_ommatidia_view(
                grid=grid,
                source_heading_rad=est_heading_rad,
                target_heading_rad=node.heading_rad,
                fov_rad=self.config.fov_rad,
            )
            sim, pair_valid = view_similarity(
                aligned,
                node.grid,
                valid_mask=mask,
                min_overlap_cols=self.config.min_overlap_cols,
                contrast_eps=self.config.contrast_eps,
            )
            if pair_valid and sim > best_sim:
                best_sim = sim
                best_node = node

        if best_node is None:
            return None, 0.0, True

        return best_node, best_sim, True

    def step(
        self,
        ommatidia: Optional[OmmatidiaFrame],
        est_heading_rad: float,
        cpu4_vector: tuple[float, float],
    ) -> SnapshotMatch:
        """Update topological snapshot graph with the current observation."""
        if ommatidia is None:
            return SnapshotMatch(
                active_node_id=self.active_node_id,
                matched_node_id=None,
                distance=1.0,
                similarity=0.0,
                stored_new_node=False,
                has_contrast=False,
            )

        best_node, best_sim, has_contrast = self.match_view(
            ommatidia.grid,
            est_heading_rad=est_heading_rad,
        )
        if not has_contrast:
            return SnapshotMatch(
                active_node_id=self.active_node_id,
                matched_node_id=None,
                distance=1.0,
                similarity=0.0,
                stored_new_node=False,
                has_contrast=False,
            )

        best_dist = 1.0 - best_sim if best_node is not None else 1.0
        prev_active = self.active_node_id

        # Novelty check: insert a new node when empty or sufficiently novel.
        is_novel = best_node is None or best_dist > self.config.novelty_threshold
        if is_novel and len(self.nodes) < self.config.max_nodes:
            new_id = len(self.nodes)
            new_node = SnapshotNode(
                node_id=new_id,
                grid=ommatidia.grid.copy(),
                heading_rad=normalize_angle(est_heading_rad),
                cpu4_vector=(float(cpu4_vector[0]), float(cpu4_vector[1])),
                t_ms=ommatidia.t_ms,
            )
            self.nodes.append(new_node)
            self._record_edge(prev_active, new_id, ommatidia.t_ms)
            self.active_node_id = new_id
            return SnapshotMatch(
                active_node_id=new_id,
                matched_node_id=best_node.node_id if best_node is not None else None,
                distance=best_dist,
                similarity=best_sim,
                stored_new_node=True,
                has_contrast=True,
            )

        # Re-localize onto existing node (or best available node if at max_nodes).
        if best_node is not None:
            best_node.visit_count += 1
            self._record_edge(prev_active, best_node.node_id, ommatidia.t_ms)
            self.active_node_id = best_node.node_id
            return SnapshotMatch(
                active_node_id=best_node.node_id,
                matched_node_id=best_node.node_id,
                distance=best_dist,
                similarity=best_sim,
                stored_new_node=False,
                has_contrast=True,
            )

        return SnapshotMatch(
            active_node_id=self.active_node_id,
            matched_node_id=None,
            distance=1.0,
            similarity=0.0,
            stored_new_node=False,
            has_contrast=True,
        )
