"""Gyroflow gcsv export of the repaired gyro rates."""

from __future__ import annotations

import numpy as np

from .repair import _increments_deg


def write_gcsv(path: str, ts, q, ident: str) -> None:
    # The gcsv t column is a uniform sample index, so rates are computed with
    # the nominal (median) step rather than per-step timestamps.
    dt = float(np.median(np.diff(ts)))
    w = _increments_deg(q) / dt
    with open(path, "w") as f:
        f.write("GYROFLOW IMU LOG\n")
        f.write(f"version,1.3\nid,{ident}\norientation,xyz\n")
        f.write(f"tscale,{dt:.9f}\ngscale,0.017453293\nascale,1.0\n")
        f.write("t,gx,gy,gz\n")
        for i in range(len(w)):
            f.write(f"{i},{w[i, 0]:.5f},{w[i, 1]:.5f},{w[i, 2]:.5f}\n")
