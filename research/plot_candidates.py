"""Plot zoomed windows around all SG-residual candidates for visual classification."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import savgol_filter

d = np.load("gyro_analysis.npz")
tm, omega = d["tm"], d["omega"]
sm = savgol_filter(omega, 9, 3, axis=0)
resid = omega - sm
rmax = np.abs(resid).max(axis=1)

THR = 5.0
idx = np.where(rmax > THR)[0]
events = []
s = p = idx[0]
for i in idx[1:]:
    if i - p > 24:
        events.append((s, p))
        s = i
    p = i
events.append((s, p))
print(f"{len(events)} candidate events at thr={THR}")

n = len(events)
cols = 3
rows = (n + cols - 1) // cols
fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 3.2 * rows))
axes = np.atleast_2d(axes)
for k, (s, e) in enumerate(events):
    ax = axes[k // cols, k % cols]
    a, b = max(s - 30, 0), min(e + 30, len(tm))
    for i, (c, lbl) in enumerate(zip("rgb", "xyz")):
        ax.plot(tm[a:b], omega[a:b, i], c + ".-", lw=0.7, ms=2.5, label=lbl)
    peak = rmax[s:e + 1].max()
    ax.set_title(f"#{k} t={tm[s]:.3f}s peak={peak:.1f}", fontsize=9)
    ax.legend(fontsize=7)
for k in range(n, rows * cols):
    axes[k // cols, k % cols].axis("off")
plt.tight_layout()
plt.savefig("candidates.png", dpi=100)
print("saved candidates.png")
for k, (s, e) in enumerate(events):
    print(f"#{k}: t={tm[s]:.3f}-{tm[e]:.3f} peak={rmax[s:e+1].max():.1f} nsamp={e-s+1}")
