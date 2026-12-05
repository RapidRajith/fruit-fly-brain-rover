# Experiment E0: Ground-Truth Baseline vs. Estimated State

## 25-Scenario Benchmark
| Condition | Success (<=0.05m) | Success (<=0.25m) | Collisions | Median Error (m) | IQR (m) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline-GT | 24/25 (96.0%) | 24/25 (96.0%) | 0 | 0.03 | 0.013 |
| Estimated-Clean | 24/25 (96.0%) | 24/25 (96.0%) | 0 | 0.03 | 0.013 |
| Estimated-Noisy | 0/25 (0.0%) | 6/25 (24.0%) | 0 | 0.563 | 0.986 |

## 200-Scenario Multi-Seed Stress Test
| Condition | Success (<=0.05m) | Success (<=0.25m) | Collisions | Median Error (m) | IQR (m) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline-GT | 194/200 (97.0%) | 194/200 (97.0%) | 0 | 0.03 | 0.014 |
| Estimated-Clean | 194/200 (97.0%) | 194/200 (97.0%) | 0 | 0.03 | 0.014 |
| Estimated-Noisy | 0/200 (0.0%) | 37/200 (18.5%) | 0 | 0.768 | 1.263 |
