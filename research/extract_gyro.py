"""Extract gyro/IMU telemetry from the DJI O4 Pro MP4 into a .npz file."""

import numpy as np
import telemetry_parser

SRC = "data/DJI_20260724120009_0008_D.MP4"

tp = telemetry_parser.Parser(SRC)
print("camera:", tp.camera)
print("model:", tp.model)

imu = tp.normalized_imu()
print("IMU samples:", len(imu))
print("first sample:", imu[0])
print("last sample:", imu[-1])

t = np.array([s["timestamp_ms"] for s in imu], dtype=np.float64)
gyro = np.array([s["gyro"] for s in imu], dtype=np.float64)   # deg/s
accl = np.array(
    [s["accl"] if s.get("accl") is not None else (np.nan, np.nan, np.nan) for s in imu],
    dtype=np.float64,
)

np.savez("gyro_data.npz", t_ms=t, gyro=gyro, accl=accl)
print(f"saved gyro_data.npz: t range {t[0]:.2f}..{t[-1]:.2f} ms")
dt = np.diff(t)
print(f"nominal dt: median={np.median(dt):.4f} ms -> {1000/np.median(dt):.1f} Hz")
