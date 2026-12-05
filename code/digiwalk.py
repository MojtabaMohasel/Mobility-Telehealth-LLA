"""
Generic implementation of the Digiwalk Algorithm (DWA) for walking distance estimation
from 3-axis accelerometer data using Zero Velocity Updates (ZVU).

Reference:
    Trentzsch et al., "Automated Analysis of the Two-Minute Walk Test in Clinical
    Practice Using Accelerometer Data," Brain Sciences, 2021, 11(11), 1507.
"""

import numpy as np
from scipy import signal
from scipy.integrate import cumulative_trapezoid


def digiwalk_distance(
    acc: np.ndarray,
    fs: float = 128.0,
    input_in_g: bool = False,
    lowpass_hz: float = 60.0,
    rest_threshold: float = 1.0,
) -> float:
    """
    Estimate cumulative walking distance (in meters) from 3-axis acceleration.

    Parameters
    ----------
    acc : np.ndarray, shape (N, 3)
        Raw 3-axis acceleration (ax, ay, az).
    fs : float, optional
        Sampling frequency in Hz (default: 128.0 Hz).
    input_in_g : bool, optional
        Set True if `acc` is in units of g; False if already in m/s^2 (default: False).
    lowpass_hz : float, optional
        Low-pass Butterworth cutoff frequency in Hz (default: 60.0 Hz).
    rest_threshold : float, optional
        Acceleration magnitude threshold (m/s^2) for ZVU rest detection (default: 1.0).

    Returns
    -------
    float
        Estimated cumulative walking distance in meters.
    """
    acc_ms2 = np.asarray(acc, dtype=float)
    if acc_ms2.ndim != 2 or acc_ms2.shape[1] != 3:
        raise ValueError("`acc` must be a 2D array of shape (N, 3).")

    if input_in_g:
        acc_ms2 = acc_ms2 * 9.81

    # 1. Gravity removal via axis-wise mean subtraction
    acc_centered = acc_ms2 - np.mean(acc_ms2, axis=0)

    # 2. Low-pass filtering (4th-order zero-phase Butterworth)
    nyq = 0.5 * fs
    if lowpass_hz < nyq:
        b, a = signal.butter(4, lowpass_hz / nyq, btype="low")
        acc_filt = signal.filtfilt(b, a, acc_centered, axis=0)
    else:
        acc_filt = acc_centered

    # 3. Foot-flat / rest detection: |a| < rest_threshold
    acc_mag = np.linalg.norm(acc_filt, axis=1)
    is_resting = acc_mag < rest_threshold

    # 4. First integration to velocity with Zero Velocity Updates (ZVU)
    dt = 1.0 / fs
    velocity = np.zeros_like(acc_filt)
    for t in range(1, len(acc_filt)):
        if is_resting[t]:
            velocity[t] = 0.0
        else:
            velocity[t] = velocity[t - 1] + acc_filt[t] * dt

    # 5. Second integration of velocity magnitude to cumulative distance
    vel_mag = np.linalg.norm(velocity, axis=1)
    distance = cumulative_trapezoid(vel_mag, dx=dt, initial=0.0)
    return float(distance[-1])


if __name__ == "__main__":
    # Minimal standalone example (2 minutes at 128 Hz)
    fs = 128.0
    t = np.arange(0, 120, 1.0 / fs)
    demo_acc = np.column_stack([
        2.0 * np.sin(2 * np.pi * 1.0 * t),
        0.5 * np.sin(2 * np.pi * 2.0 * t),
        9.81 + 1.5 * np.cos(2 * np.pi * 1.0 * t),
    ])
    est_dist = digiwalk_distance(demo_acc, fs=fs, input_in_g=False)
    print(f"Estimated distance: {est_dist:.2f} m")
