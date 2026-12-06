# Fruit-Fly Brain Rover

A bio-inspired autonomous rover control stack modeled on the *Drosophila melanogaster* navigation and learning circuits. The rover explores an unknown arena, maintains an insect-style spatial representation without SLAM or ground-truth GPS/odometry leaks, improves recurring foraging routes via dopamine-gated associative plasticity, and enforces hard physical safety through a non-neural governor.

---

## Core Architecture

The control pipeline strictly separates sensorimotor estimation, bio-inspired neural computation, and deterministic safety enforcement through a fixed packet contract (`SensorPacket` $\rightarrow$ Brain $\rightarrow$ `CommandPacket` $\rightarrow$ Safety Governor):

* **State Estimator (`navigation/estimator.py`):** Integrates gyroscope yaw rate (`gyro_z`) and differential wheel encoder ticks (`left_ticks`, `right_ticks`) with configurable wheel geometry, bias/scale calibration, and slip compensation.
* **Central Complex (`navigation/cx.py`):**
  * **EPG Compass Ring:** 8-column ring attractor maintaining a cosine activity bump shifted continuously by angular velocity.
  * **CPU4 Path Integrator:** 8-column accumulator integrating forward velocity modulated by the EPG heading bump to encode an outbound home vector (decoded via population-vector phase and amplitude).
* **PFL3 Steering (`navigation/steering.py`):** Computes opponent left/right differential wheel commands (`[-1, 1]`) from the angular error between the decoded CPU4 home bearing and EPG compass heading, with smooth near-home deceleration.
* **Optic Lobe & Visual Reflexes (`perception/`):** Ommatidial downsampling (`ommatidia.py`), elementary motion / optic flow yaw estimation (`flow.py`), LPLC2-style looming collision reflexes (`looming.py`), and compass-aligned visual snapshot graphs (`snapshots.py`).
* **Mushroom Body & Familiarity (`learning/`):** Sparse random projection into ~2,000 Kenyon cells (`kenyon.py`), readout via Mushroom Body Output Neurons (`mbon.py`), three-factor dopamine plasticity driven by PAM/PPL1 reinforcement (`dopamine.py`), and visual familiarity reset (`familiarity.py`).
* **Safety Governor (`safety/governor.py`):** Non-neural override layer enforcing obstacle clearance, looming stops, and actuator limits that cannot be bypassed by the neural controller.

---

## Repository Layout

```text
fruit-fly-brain-rover/
├── navigation/              # State estimation, Central Complex (EPG/CPU4), PFL3 steering
│   ├── estimator.py
│   ├── cx.py
│   ├── steering.py
│   ├── heading.py
│   └── home_vector.py
├── perception/              # Ommatidia, optic flow, looming reflex, visual snapshot graph
│   ├── ommatidia.py
│   ├── flow.py
│   ├── looming.py
│   └── snapshots.py
├── learning/                # Kenyon cells, MBONs, PAM/PPL1 dopamine, visual familiarity
│   ├── kenyon.py
│   ├── mbon.py
│   ├── dopamine.py
│   └── familiarity.py
├── safety/                  # Non-neural safety governor
│   └── governor.py
├── simulation/              # 2D kinematic simulator, benchmarks, stress tests, Baseline-GT
│   ├── legacy/              # Frozen ground-truth baseline rover (Baseline-GT)
│   ├── rover.py
│   ├── world.py
│   ├── evaluate.py
│   └── stress_test.py
├── evaluation/              # Reproducible thesis experiments (E0–E5) & plotting scripts
│   ├── e0_baseline_vs_estimated.py
│   └── experiments/
│       └── forage_learning.py
├── tests/                   # Unit, regression, and subsystem test suites
└── docs/                    # Architecture notes, PRD, and logged experiment results