import ast
import math
from pathlib import Path

import numpy as np

from perception.ommatidia import OmmatidiaEncoder
from perception.snapshots import (
    SnapshotConfig,
    SnapshotGraph,
    align_ommatidia_view,
    view_similarity,
)
from tests.perception.test_ommatidia import _gaussian_blur_2d


def _render_arena_landmarks(
    x: float,
    y: float,
    heading_rad: float,
    width: int = 160,
    height: int = 80,
    fov_rad: float = math.radians(60.0),
) -> np.ndarray:
    """Synthetic raycasted 4-wall textured room + interior pillars (pure test fixture)."""
    # Enclosed room bounds [-1.0, 3.0] x [-1.0, 3.0]
    x_min, x_max = -1.0, 3.0
    y_min, y_max = -1.0, 3.0
    pillars = [
        (0.8, 0.8, 0.22, 14.0),
        (1.8, 1.4, 0.20, 20.0),
    ]

    angles = np.linspace(fov_rad / 2.0, -fov_rad / 2.0, width)
    ray_angles = heading_rad + angles
    dx = np.cos(ray_angles)
    dy = np.sin(ray_angles)

    # Intersect each ray with the 4 room walls
    dists = np.full(width, 20.0, dtype=np.float64)
    wall_coords = np.zeros(width, dtype=np.float64)
    wall_freqs = np.full(width, 3.0, dtype=np.float64)

    for i in range(width):
        rx, ry = float(dx[i]), float(dy[i])
        best_t = 20.0
        best_s = 0.0
        best_f = 3.0

        # Vertical walls x = x_min, x_max
        if abs(rx) > 1e-8:
            for wx, freq in ((x_min, 3.5), (x_max, 5.5)):
                t = (wx - x) / rx
                if t > 0.05 and t < best_t:
                    hy = y + t * ry
                    if y_min <= hy <= y_max:
                        best_t = t
                        best_s = hy
                        best_f = freq
        # Horizontal walls y = y_min, y_max
        if abs(ry) > 1e-8:
            for wy, freq in ((y_min, 7.0), (y_max, 9.0)):
                t = (wy - y) / ry
                if t > 0.05 and t < best_t:
                    hx = x + t * rx
                    if x_min <= hx <= x_max:
                        best_t = t
                        best_s = hx + 4.0
                        best_f = freq

        # Interior pillars
        for px, py, prad, pfreq in pillars:
            ocx = x - px
            ocy = y - py
            b = ocx * rx + ocy * ry
            c = ocx * ocx + ocy * ocy - prad * prad
            disc = b * b - c
            if disc >= 0.0:
                t = -b - math.sqrt(disc)
                if 0.05 < t < best_t:
                    best_t = t
                    hx = x + t * rx
                    hy = y + t * ry
                    best_s = math.atan2(hy - py, hx - px)
                    best_f = pfreq

        dists[i] = best_t
        wall_coords[i] = best_s
        wall_freqs[i] = best_f

    # Apparent wall stripe texture + vertical horizon & distance shading
    tex = 135.0 + 75.0 * np.sin(wall_freqs * wall_coords) / (1.0 + 0.15 * dists)
    row_profile = np.linspace(0.75, 1.15, height)[:, None]
    img = np.clip(row_profile * tex[None, :], 0, 255).astype(np.uint8)
    return img


def test_compass_alignment_matches_rotated_view():
    enc = OmmatidiaEncoder()
    raw0 = _render_arena_landmarks(0.5, 0.5, heading_rad=0.0)
    raw_rot = _render_arena_landmarks(0.5, 0.5, heading_rad=0.22)

    omm0 = enc.encode(raw0, t_ms=0)
    omm_rot = enc.encode(raw_rot, t_ms=100)
    assert omm0 is not None and omm_rot is not None

    aligned, mask = align_ommatidia_view(
        omm_rot.grid,
        source_heading_rad=0.22,
        target_heading_rad=0.0,
    )
    sim, has_contrast = view_similarity(aligned, omm0.grid, valid_mask=mask)
    assert has_contrast
    assert sim > 0.90, f"Expected high compass-aligned similarity, got {sim:.3f}"


def test_snapshot_graph_builds_on_loop_route_without_duplicating_lap2():
    """Acceptance 2.5: Graph builds nodes + traversal edges on a loop and re-localizes."""
    enc = OmmatidiaEncoder()
    graph = SnapshotGraph(SnapshotConfig(novelty_threshold=0.04, max_nodes=100))

    # Build a closed square loop trajectory (32 waypoints around 1.5x1.5 m)
    waypoints = []
    for i in range(8):
        waypoints.append((i * 0.2, 0.0, 0.0))
    for i in range(8):
        waypoints.append((1.6, i * 0.2, math.pi / 2.0))
    for i in range(8):
        waypoints.append((1.6 - i * 0.2, 1.6, math.pi))
    for i in range(8):
        waypoints.append((0.0, 1.6 - i * 0.2, -math.pi / 2.0))

    # Lap 1: populate snapshot graph
    for idx, (x, y, h) in enumerate(waypoints):
        omm = enc.encode(_render_arena_landmarks(x, y, h), t_ms=idx * 100)
        graph.step(omm, est_heading_rad=h, cpu4_vector=(x, y))

    nodes_after_lap1 = graph.node_count
    edges_after_lap1 = graph.edge_count
    assert 4 <= nodes_after_lap1 <= len(waypoints)
    assert edges_after_lap1 >= nodes_after_lap1 - 1

    # Lap 2: revisit same loop -> should mostly re-localize onto existing nodes
    reused_count = 0
    for idx, (x, y, h) in enumerate(waypoints):
        omm = enc.encode(_render_arena_landmarks(x, y, h), t_ms=(len(waypoints) + idx) * 100)
        match = graph.step(omm, est_heading_rad=h, cpu4_vector=(x, y))
        if not match.stored_new_node and match.matched_node_id is not None:
            reused_count += 1

    assert reused_count >= int(0.8 * len(waypoints))
    assert graph.node_count <= nodes_after_lap1 + 2


def test_snapshots_has_no_metric_optimiser_or_ground_truth_imports():
    """Acceptance 2.5: No SLAM / metric optimiser and no simulation.world import."""
    snap_path = Path(__file__).resolve().parents[2] / "perception" / "snapshots.py"
    src = snap_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(snap_path))

    forbidden_modules = ("simulation.world", "scipy.optimize", "cv2", "g2o", "gtsam")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                for bad in forbidden_modules:
                    assert not alias.name.startswith(bad)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for bad in forbidden_modules:
                assert not mod.startswith(bad)


def test_snapshots_tolerate_blur_noise_lighting_and_dropped_frames():
    """§10 mitigation: SnapshotGraph preserves state on None drops and matches degraded revisits."""
    enc = OmmatidiaEncoder()
    graph = SnapshotGraph(SnapshotConfig(novelty_threshold=0.05, max_nodes=100))
    rng = np.random.default_rng(55)

    waypoints = (
        [(i * 0.25, 0.0, 0.0) for i in range(6)]
        + [(1.5, i * 0.25, math.pi / 2.0) for i in range(6)]
        + [(1.5 - i * 0.25, 1.5, math.pi) for i in range(6)]
        + [(0.0, 1.5 - i * 0.25, -math.pi / 2.0) for i in range(6)]
    )

    for idx, (x, y, h) in enumerate(waypoints):
        omm = enc.encode(_render_arena_landmarks(x, y, h), t_ms=idx * 100)
        graph.step(omm, est_heading_rad=h, cpu4_vector=(x, y))

    nodes_lap1 = graph.node_count
    prev_active = graph.active_node_id

    # Dropped frame must preserve active_node_id without altering node count
    drop_match = graph.step(None, est_heading_rad=0.0, cpu4_vector=(0.0, 0.0))
    assert not drop_match.stored_new_node
    assert drop_match.active_node_id == prev_active
    assert graph.node_count == nodes_lap1

    # Revisit loop under blur + readout noise + illumination shift
    reused = 0
    for idx, (x, y, h) in enumerate(waypoints):
        raw = _render_arena_landmarks(x, y, h)
        lit = np.clip(raw.astype(np.float64) * 0.7 + 20.0, 0, 255).astype(np.uint8)
        blurred = _gaussian_blur_2d(lit, sigma=1.5)
        noisy = np.clip(
            blurred.astype(np.float64) + rng.normal(0.0, 5.0, blurred.shape),
            0,
            255,
        ).astype(np.uint8)
        omm = enc.encode(noisy, t_ms=(len(waypoints) + idx + 1) * 100)
        match = graph.step(omm, est_heading_rad=h, cpu4_vector=(x, y))
        if not match.stored_new_node and match.matched_node_id is not None:
            reused += 1

    assert reused >= int(0.75 * len(waypoints))
    assert graph.node_count <= nodes_lap1 + 4
