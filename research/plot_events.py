"""Plot angular-rate waveforms around candidate artifact events."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

d = np.load("gyro_analysis.npz")
t, tm, omega, mag = d["t"], d["tm"], d["omega"], d["mag"]

fig, axes = plt.subplots(5, 1, figsize=(14, 16))

ax = axes[0]
ax.plot(tm, mag, lw=0.3)
ax.set_title("|angular rate| full clip")
ax.set_ylabel("deg/s")

windows = [(18.4, 19.9), (71.1, 71.7), (73.1, 74.7), (103.1, 103.9)]
for ax, (t0, t1) in zip(axes[1:], windows):
    m = (tm >= t0) & (tm <= t1)
    for i, (c, lbl) in enumerate(zip("rgb", "xyz")):
        ax.plot(tm[m], omega[m, i], c + ".-", lw=0.7, ms=2, label=lbl)
    ax.legend()
    ax.set_title(f"angular rate {t0}-{t1}s")
    ax.set_ylabel("deg/s")

axes[-1].set_xlabel("time (s)")
plt.tight_layout()
plt.savefig("events_overview.png", dpi=110)
print("saved events_overview.png")
