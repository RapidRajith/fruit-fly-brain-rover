# Vision Subsystem Report (P2: Fly Eye & Snapshot Graph)

> **Scope:** Tasks `2.1`–`2.5` (`perception/ommatidia.py`, `perception/flow.py`, `perception/looming.py`, `perception/snapshots.py`)  
> **Architectural Boundary:** Consumes only `SensorPacket.frame` (grayscale `H×W` `uint8`, `~10 Hz`, `~60°` forward FOV) and P1's estimated state (`est_heading_rad`, `HomeVector` / `CPU4`); never accesses `simulation.world` ground truth.

---

## 1. Biological Grounding vs. Engineered I/O

Following PRD v3 (§10–§11), the visual pipeline adopts circuit motifs and computational principles from *Drosophila* vision while keeping physical I/O interfaces explicitly engineered for a wheeled rover:

| Module | Biological Principle | Engineered Implementation |
| :--- | :--- | :--- |
| **`perception/ommatidia.py`** (`2.1`) | Compound-eye coarse spatial pooling & lamina (LMC) contrast adaptation | Deterministic area-averaged downsampling to `8×16` (`128` receptors), left/right `8×8` hemifields, `zscore`/`divisive`/`minmax` contrast normalization, `None` frame pass-through |
| **`perception/flow.py`** (`2.2`) | T4/T5 Elementary Motion Detectors & lobula plate HS tangential yaw pooling | Supports `3×3`-pooled iterative lattice Lucas–Kanade (`method="lk"`, calibrated in `rad/s`) and T4/T5 Hassenstein–Reichardt delay-and-correlate (`method="hr"`), plus bounded `optomotor_yaw_cmd` |
| **`perception/looming.py`** (`2.3`–`2.4`) | LPLC2 radial-expansion neurons rejecting yaw + Giant Fiber / DN escape reflex | Bilateral outward hemifield pooling (`left_out = max(0, -mean(u_left))`, `right_out = max(0, mean(u_right))`) with common-mode yaw suppression, dual-threshold hysteresis, and lesionable `LoomingReflex` emitting `ReflexAdvisory` to P3's safety governor |
| **`perception/snapshots.py`** (`2.5`) | Insect visual place memory paired with idiothetic path integration | Novelty-gated topological `SnapshotGraph` storing compass-aligned `8×16` views (`align_ommatidia_view` + masked cosine `view_similarity`) and P1 `CPU4`/`HomeVector` tuples linked by traversal edges |

**Explicit Non-Claims:**
- **No SLAM / No Metric Optimiser:** `SnapshotGraph` contains zero pose-graph optimization, bundle adjustment, ICP, or occupancy grids (verified statically in `tests/perception/test_snapshots.py`).
- **Governor Supremacy:** `LoomingReflex` emits an advisory (`ReflexAdvisory`) to P3's non-neural safety governor (`safety/governor.py`) and cannot override hardware safety limits; an explicit `enabled` switch supports Experiment **E3** lesions.

---

## 2. Verification & Robustness Summary

All 53 repository tests pass (`python -m pytest -v`), including 22 dedicated perception tests across `tests/perception/`:

1. **Ommatidial Front-End (`test_ommatidia.py`):**
   - Bitwise-deterministic `8×16` output across arbitrary input resolutions (e.g., `60×100`).
   - Invariant to affine illumination scaling (`bright` vs. `dim`), handles uniform frames cleanly (`0.0`), and maintains `> 0.90` correlation under Gaussian blur (`sigma=1.8`), readout noise (`std=6`), and `0.45x–1.35x` lighting ramps.
2. **Optic Flow & Optomotor (`test_flow.py`):**
   - Achieves `< 15%` median yaw estimation error on synthetic rotations (`±0.4, ±0.9, ±1.3 rad/s`) and preserves `< 15%` median error under combined blur, readout noise, illumination ramps, and `20%` dropped `None` frames.
   - Runs comfortably above the `10 fps` target on CPU.
3. **Looming & Reflex Lesion (`test_looming_reflex.py`):**
   - Triggers pre-impact (`> 0.30–0.35 m`) on approaching textured walls, both cleanly and under blur/noise/`None` frame drops.
   - Maintains `< 5%` false-positive rate during pure yaw rotations with noise and lighting variations.
   - Synthetic approach trials verify turning the reflex OFF (`enabled=False`) raises collision rate compared to intact reflex (`0` vs. `> 0`).
4. **Snapshot Graph (`test_snapshots.py`):**
   - Compass alignment recovers `> 0.90` similarity across `0.22 rad` rotations.
   - Loop-route traversals build bounded nodes/edges and achieve `>= 80%` (`>= 75%` under blur/noise/lighting shifts) re-localisation on revisit laps without duplicating nodes, while preserving `active_node_id` across `None` frame drops.

---

## 3. Known Limitations & Pending Integration

- **60° Forward Camera FOV:** Unlike a ~270–360° biological compound eye, a forward `60°` camera has zero FOV overlap once heading differs by `>= 60°`, requiring `SnapshotGraph` to store orientation-specific views around turns and bounding the effective range of rotational alignment.
- **Pending Joint Experiment E3 (with P3):** Full collision-rate ablation under simulated `0/100/150 ms` link latency and `0/5/15%` packet loss awaits integration with P3's `simulation/camera.py`, `link_emulator.py`, and `safety/governor.py`.
- **Sim-to-Real Camera Gap:** Synthetic raycasted 2D views lack lens distortion, motion blur during fast turns, and floor specularities; Phase H validation will use recorded ESP32-CAM (`160×120` grayscale) clips.
