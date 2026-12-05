"""
Generic implementation of the Individualized Adaptive Weinberg Model (I-AWM)
for 2-Minute Walk Test (2MWT) distance estimation from a single wearable IMU.

Consistent with Algorithm 1 in:
    Mohasel et al., "Automatic 2-Minute Walk Distance Estimation and Optimal
    Sensor Placement for Individuals with Lower Limb Amputation."
"""

import numpy as np
from scipy import signal
from scipy.signal import find_peaks


def preprocess_signals(
    acc_vertical: np.ndarray,
    gyr_sagittal: np.ndarray,
    fs: float = 148.0,
    cutoff_hz: float = 3.0,
    input_in_g: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Step 1 (Preprocessing): Apply a 4th-order zero-phase Butterworth low-pass
    filter to longitudinal/vertical acceleration A (m/s^2) and sagittal
    angular velocity G (deg/s).
    """
    acc = np.asarray(acc_vertical, dtype=float)
    gyr = np.asarray(gyr_sagittal, dtype=float)

    if acc.shape != gyr.shape or acc.ndim != 1:
        raise ValueError("`acc_vertical` and `gyr_sagittal` must be 1D arrays of equal length.")

    if input_in_g:
        acc = acc * 9.81

    nyq = 0.5 * fs
    b, a = signal.butter(4, cutoff_hz / nyq, btype="low")
    acc_filt = signal.filtfilt(b, a, acc)
    gyr_filt = signal.filtfilt(b, a, gyr)
    return acc_filt, gyr_filt


def detect_peaks(
    gyr_filt: np.ndarray,
    fs: float = 148.0,
    min_interval_s: float = 0.5,
    min_prominence_dps: float = 15.0,
) -> np.ndarray:
    """
    Step 1 (Line 2): Identify swing peaks P = {p_1, ..., p_n} in filtered
    sagittal gyroscope signal G with distance >= 0.5 s and prominence >= 15 deg/s.
    """
    min_samples = max(1, int(fs * min_interval_s))
    peaks, _ = find_peaks(gyr_filt, distance=min_samples, prominence=min_prominence_dps)
    return peaks


def calibrate_iawm(
    acc_vertical: np.ndarray,
    gyr_sagittal: np.ndarray,
    d_ref: float,
    fs: float = 148.0,
    input_in_g: bool = False,
    min_delta_a: float = 1.0,
) -> float:
    """
    Step 2 (Calibration Phase): Compute individualized Weinberg factor K_ind
    from a supervised baseline trial of known reference distance d_ref (m).
    """
    acc_filt, gyr_filt = preprocess_signals(acc_vertical, gyr_sagittal, fs=fs, input_in_g=input_in_g)
    peaks = detect_peaks(gyr_filt, fs=fs)

    if len(peaks) < 2:
        raise ValueError("Insufficient peaks detected during calibration trial.")

    denom = 0.0
    for i in range(1, len(peaks)):
        window = acc_filt[peaks[i - 1] : peaks[i]]
        delta_a = float(np.max(window) - np.min(window))
        if delta_a > min_delta_a:
            denom += delta_a ** 0.25

    if denom <= 0.0:
        raise ValueError("Calibration denominator is zero; check signal units or orientation.")

    return float(d_ref / denom)


def predict_iawm(
    acc_vertical: np.ndarray,
    gyr_sagittal: np.ndarray,
    k_ind: float,
    fs: float = 148.0,
    input_in_g: bool = False,
    min_delta_a: float = 1.0,
) -> float:
    """
    Step 3 (Prediction Phase): Estimate total walking distance D (m) on an
    unsupervised trial using calibrated K_ind.
    """
    acc_filt, gyr_filt = preprocess_signals(acc_vertical, gyr_sagittal, fs=fs, input_in_g=input_in_g)
    peaks = detect_peaks(gyr_filt, fs=fs)

    total_distance = 0.0
    for i in range(1, len(peaks)):
        window = acc_filt[peaks[i - 1] : peaks[i]]
        delta_a = float(np.max(window) - np.min(window))
        if delta_a > min_delta_a:
            step_len = k_ind * (delta_a ** 0.25)
            total_distance += step_len

    return float(total_distance)


if __name__ == "__main__":
    # Minimal standalone synthetic example (120 s at 148 Hz, ~108 gait cycles)
    fs = 148.0
    t = np.arange(0, 120.0, 1.0 / fs)
    freq_hz = 0.9  # 108 cycles / 120 s

    acc_cal = 9.81 + 4.5 * np.sin(2 * np.pi * 2 * freq_hz * t)
    gyr_cal = 120.0 * np.sin(2 * np.pi * freq_hz * t)
    k_ind = calibrate_iawm(acc_cal, gyr_cal, d_ref=140.0, fs=fs, input_in_g=False)

    acc_test = 9.81 + 4.8 * np.sin(2 * np.pi * 2 * freq_hz * t)
    gyr_test = 125.0 * np.sin(2 * np.pi * freq_hz * t)
    est_dist = predict_iawm(acc_test, gyr_test, k_ind=k_ind, fs=fs, input_in_g=False)

    print(f"Calibrated K_ind: {k_ind:.4f}")
    print(f"Predicted distance: {est_dist:.2f} m")
