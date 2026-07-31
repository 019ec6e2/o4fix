"""Final figure: stumble population overview + example waveforms."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

d = np.load("gyro_analysis.npz")
tm, omega, mag = d["tm"], d["omega"], d["mag"]
s = np.load("stumbles_v2.npz")
ev, axes_dom, B, tr, Bm = s["ev"], s["axes"], s["B"], s["tr"], s["Bm"]
PX_PER_DEG = 604.33 * np.pi / 180.0

fig = plt.figure(figsize=(15, 11))
gs = fig.add_gridspec(3, 4, height_ratios=[1.1, 0.9, 1.0])

ax1 = fig.add_subplot(gs[0, :])
ax1.plot(tm, mag, lw=0.4, color="steelblue", zorder=1)
lag_px = ev[:, 2]
vis = lag_px > 0.5
ax1.scatter(ev[~vis, 0], np.full((~vis).sum(), -40), marker="|", color="orange", s=60,
            label=f"stumble <0.5px ({(~vis).sum()})")
ax1.scatter(ev[vis, 0], np.full(vis.sum(), -40), marker="v", color="red", s=45,
            label=f"stumble >0.5px ({vis.sum()})")
ax1.set_ylabel("|angular rate| (deg/s)")
ax1.set_ylim(-80, 1080)
ax1.legend(loc="upper left", fontsize=9)
ax1.set_title("total angular rate with all detected gyro stumbles — artifacts cluster on the rate spikes "
              "(visibility scales with angular acceleration)")

ax2 = fig.add_subplot(gs[1, :])
ax2.semilogy(tr, np.maximum(Bm * PX_PER_DEG, 1e-3), lw=0.5, color="gray")
ax2.axhline(0.5, color="red", ls=":", lw=1)
ax2.annotate("0.5 px visibility threshold", (2, 0.58), color="red", fontsize=8)
ax2.set_ylabel("attitude lag (px @604px)")
ax2.set_title("band-passed integrated gyro residual (screen-space shake amplitude)")

examples = [(34.213, 0, "34.21s: 2-sample stall, dip to 55%"),
            (86.332, 1, "86.33s: stall + catch-up during 500deg/s roll"),
            (77.407, 2, "77.41s: 2-axis stall in dive"),
            (103.474, 0, "103.47s: 1-sample stall, roll braking")]
for k, (tc, axn, ttl) in enumerate(examples):
    ax = fig.add_subplot(gs[2, k])
    i0 = np.argmin(np.abs(tm - tc))
    sl = slice(i0 - 14, i0 + 15)
    dd = np.diff(omega[:, axn])
    ax.plot(tm[sl], dd[sl], ".-", color="purple", lw=0.9, ms=3.5)
    ax.axvspan(tm[i0 - 1], tm[i0 + 2], color="red", alpha=0.12)
    ax.set_title(ttl, fontsize=8.5)
    ax.set_xlabel("time (s)", fontsize=8)
    if k == 0:
        ax.set_ylabel("rate step per sample (deg/s)")

plt.tight_layout()
plt.savefig("stumbles_report.png", dpi=110)
print("saved stumbles_report.png")
