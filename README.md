# Mobility-Telehealth-LLA

Code and supplementary clinical validation figures for:

> **"Automated Two-Minute Walk Distance Estimation and Optimal Wearable Inertial Sensor Placement for Lower Limb Amputation"**  
> Seyed Mojtaba Mohasel, Scott Monfort, Corey A. Pew  
> *Department of Mechanical and Industrial Engineering, Montana State University*

---

## Overview

This repository provides open-source Python implementations of:
1. **I-AWM (`code/iawm.py`)**: Individualized Adaptive Weinberg Model for 2-Minute Walk Test (2MWT) distance estimation using a single wearable inertial measurement unit (IMU).
2. **Digiwalk (`code/digiwalk.py`)**: Dual-integration + Zero Velocity Update (ZVU) baseline algorithm for walking distance estimation (Trentzsch et al., *Brain Sciences*, 2021).

It also hosts participant-level clinical validation plots across all 11 evaluated lower-body IMU placements for 22 participants (6 individuals with lower limb amputation and 16 able-bodied controls).

---

## Repository Structure

```text
├── code/
│   ├── iawm.py                           # Proposed I-AWM algorithm (Algorithm 1)
│   └── digiwalk.py                       # Digiwalk benchmark algorithm
├── Supplementary_Clinical_Plots_A01.zip  # 11-sensor validation plots (Amputee A01)
├── ...
├── Supplementary_Clinical_Plots_A06.zip  # 11-sensor validation plots (Amputee A06)
├── Supplementary_Clinical_Plots_C01.zip  # 11-sensor validation plots (Control C01)
├── ...
└── Supplementary_Clinical_Plots_C16.zip  # 11-sensor validation plots (Control C16)

pip install numpy scipy


import numpy as np
from code.iawm import calibrate_iawm, predict_iawm

fs = 148.0
t = np.arange(0, 120.0, 1.0 / fs)

# Longitudinal acceleration (m/s^2) and sagittal angular velocity (deg/s)
acc_cal = 9.81 + 4.5 * np.sin(2 * np.pi * 1.8 * t)
gyr_cal = 120.0 * np.sin(2 * np.pi * 0.9 * t)

# Calibration on baseline trial (Trial 1, reference distance = 140 m)
k_ind = calibrate_iawm(acc_cal, gyr_cal, d_ref=140.0, fs=fs)

# Prediction on unsupervised trial (Trials 2–5)
acc_test = 9.81 + 4.8 * np.sin(2 * np.pi * 1.8 * t)
gyr_test = 125.0 * np.sin(2 * np.pi * 0.9 * t)
est_distance = predict_iawm(acc_test, gyr_test, k_ind=k_ind, fs=fs)

print(f"Calibrated K_ind: {k_ind:.4f}")
print(f"Estimated distance: {est_distance:.2f} m")



import numpy as np
from code.digiwalk import digiwalk_distance

# 3-axis acceleration array (N, 3) in m/s^2
demo_acc = np.column_stack([
    2.0 * np.sin(2 * np.pi * t),
    0.5 * np.sin(4 * np.pi * t),
    9.81 + 1.5 * np.cos(2 * np.pi * t),
])

est_distance = digiwalk_distance(demo_acc, fs=128.0, input_in_g=False)
print(f"Digiwalk distance: {est_distance:.2f} m")
