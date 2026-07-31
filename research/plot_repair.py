"""Before/after verification of the gyro repair."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from repair_gyro import PX_PER_DEG, lag_metric, rates_from_quats

d = np.load("dbgi_quats_repaired.npz")
q0, q1 = d["quat_orig"], d["quat"]
ts = d["ts_us"] * 1e-6
t = ts - ts[0]

B0 = np.abs(lag_metric(ts, q0)).max(axis=1) * PX_PER_DEG
B1 = np.abs(lag_metric(ts, q1)).max(axis=1) * PX_PER_DEG
w0 = rates_from_quats(ts, q0)
w1 = rates_from_quats(ts, q1)

fig = plt.figure(figsize=(15, 9))
gs = fig.add_gridspec(2, 3, height_ratios=[1, 1])

ax = fig.add_subplot(gs[0, :])
ax.semilogy(t[:-2], np.maximum(B0, 1e-3), lw=0.5, color="salmon", label="before repair")
ax.semilogy(t[:-2], np.maximum(B1, 1e-3), lw=0.5, color="seagreen", label="after repair", alpha=0.85)
ax.axhline(0.5, color="red", ls=":", lw=1)
ax.set_ylabel("attitude lag (px @604px)")
ax.set_xlabel("time (s)")
ax.legend(loc="upper right")
ax.set_title(f"screen-space artifact amplitude before/after rotation-spline inpainting "
             f"(samples >0.5px: {(B0 > 0.5).sum()} -> {(B1 > 0.5).sum()})")

for k, (tc, axn, ttl) in enumerate([(34.213, 0, "stumble @34.21s (x)"),
                                    (103.474, 0, "stumble @103.47s (x)"),
                                    (71.334, 0, "jitter burst @71.33s (x)")]):
    ax = fig.add_subplot(gs[1, k])
    i0 = np.argmin(np.abs(t - tc))
    sl = slice(i0 - 20, i0 + 21)
    ax.plot(t[sl], w0[sl, axn], ".-", color="salmon", lw=0.9, ms=3, label="before")
    ax.plot(t[sl], w1[sl, axn], ".-", color="seagreen", lw=0.9, ms=3, label="after")
    ax.set_title(ttl, fontsize=9)
    ax.set_xlabel("time (s)", fontsize=8)
    if k == 0:
        ax.set_ylabel("rate (deg/s)")
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig("repair_verification.png", dpi=110)
print("saved repair_verification.png")
