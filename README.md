# Battery State-of-Charge Estimation with an Unscented Kalman Filter

State-of-charge (SOC) can't be measured directly — it has to be
estimated from voltage and current readings. This project implements
a UKF (and an adaptive variant) to do that, validated against real
Panasonic 18650PF cell discharge data and benchmarked against a
published paper's results, not just against itself.

## Why a Kalman filter, not a lookup table or a neural net

Simple SOC methods (coulomb counting, OCV lookup tables) drift over
time or fail under dynamic load. A Kalman filter fuses a physical
battery model with noisy sensor readings, correcting the model's
drift using measurements at every timestep — and because the
relationship between voltage, current and SOC is non-linear, it
needs the *unscented* transform (sigma points) rather than a
standard linear Kalman filter.

## Benchmark results (Panasonic 18650PF, UDDS@25°C)

Compared against Guo, Li, Xue & Luo (2026), *Batteries* 12(3), 84, Table 4:

| Method | MAE (%) | RMSE (%) |
|---|---|---|
| This project — UKF | 3.46 | 3.84 |
| **This project — Sage-Husa Adaptive UKF** | **1.88** | **2.04** |
| Paper — UKF | 1.79 | 2.11 |
| Paper — AUKF | 0.11 | 0.53 |
| Paper — PSO-AUKF | 0.099 | 0.41 |
| Paper — QPSO-AUKF | 0.075 | 0.18 |

The adaptive filter roughly halves the error of the fixed UKF
(0.54× the MAE, 0.53× the RMSE) — the expected direction and
rough scale of improvement adaptive noise estimation should give.
It doesn't reach the paper's heavily-tuned optimizer-based variants
(PSO/QPSO-AUKF), which is expected — those add a metaheuristic
optimization layer on top of adaptation that this implementation
doesn't attempt. Having a real published number to compare against,
rather than only an internal "is it better than before" check, is
the point — it shows where this implementation sits, honestly.

## What's in this repo

- `ukf.py`, `sigma_points.py` — core UKF implementation
- `ukf_adaptive.py` — Sage-Husa adaptive noise estimation on top of the UKF
- `models.py` / `models_real_data.py` / `models_panasonic.py` — battery
  equivalent-circuit models at increasing levels of realism
- `data_loader.py` / `data_loader_panasonic.py` — parsing the raw
  Panasonic discharge test data
- `panasonic_benchmark.py` — reproduces the comparison table above
- `test_ukf_*.py` — validation against synthetic and real data
- `diagnose_*.py` — debugging scripts written while tracking down
  specific failure modes (see below)

## Data

Validated against two real datasets: the Panasonic 18650PF cell
tests (`data/Panasonic_18650PF_Data/`) and the SP2 25°C DST profile
(`data/SP2_25C_DST/`). These are real experimental discharge logs,
not synthetic — that's a deliberate choice, since synthetic data
can hide problems a real noisy sensor log will expose.

## Running it

```bash
git clone https://github.com/ansharoraiitd/unscented-kalman-filter
cd unscented-kalman-filter
pip install -r requirements.txt
python panasonic_benchmark.py
```

## Tech stack

Python · NumPy · SciPy · Matplotlib
