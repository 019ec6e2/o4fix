"""Final quantification and plots of the two gyro artifacts."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

d = np.load("gyro_analysis.npz")
tm, omega, mag = d["tm"], d["omega"], d["mag"]
FS = 119.88
DT = 1.0 / FS
FOCAL_PX = 604.33  # from clip metadata, pixels

w = omega
D4 = np.zeros_like(w)
D4[2:-2] = w[:-4] - 4 * w[1:-3] + 6 * w[2:-2] - 4 * w[3:-1] + w[4:]
D4m = np.abs(D4).max(axis=1)


def event_metrics(name, i0, i1, ax_main):
    """Deviation vs baseline interpolated from surrounding clean samples."""
    pre = slice(i0 - 12, i0)
    post = slice(i1 + 1, i1 + 13)
    tt = np.r_[tm[pre], tm[post]]
    seg = slice(i0 - 12, i1 + 13)
    print(f"\n=== {name}: samples {i0}..{i1}, t={tm[i0]:.4f}-{tm[i1]:.4f} s "
          f"({(i1 - i0 + 1)} samples, {(i1 - i0 + 1) * DT * 1e3:.1f} ms)")
    dev_full = np.zeros((i1 - i0 + 1, 3))
    for ax in range(3):
        coef = np.polyfit(tt, np.r_[w[pre, ax], w[post, ax]], 3)
        base = np.polyval(coef, tm[i0:i1 + 1])
        dev = w[i0:i1 + 1, ax] - base
        dev_full[:, ax] = dev
        pk = dev[np.argmax(np.abs(dev))]
        ang = np.trapezoid(dev, dx=DT)
        print(f"  axis {'xyz'[ax]}: peak dev {pk:+8.2f} deg/s, net angle err {ang:+.3f} deg")
    # overall
    devmag = np.linalg.norm(dev_full, axis=1)
    pk = devmag.max()
    # peak-to-peak wobble angle: integrate deviation, take range
    cum = np.cumsum(dev_full, axis=0) * DT
    wob = np.ptp(cum, axis=0)
    accel = np.abs(np.diff(w[i0 - 1:i1 + 2, ax_main])) / DT
    px = np.radians(wob) * FOCAL_PX
    print(f"  peak |dev| {pk:.1f} deg/s; attitude wobble p-p (deg): "
          f"x={wob[0]:.3f} y={wob[1]:.3f} z={wob[2]:.3f}")
    print(f"  screen-space shake @604px focal: x={px[0]:.1f}px y={px[1]:.1f}px z={px[2]:.1f}px")
    print(f"  peak angular accel ({'xyz'[ax_main]}): {accel.max():.0f} deg/s^2")
    print(f"  peak |D4|: {D4m[i0:i1 + 1].max():.0f} deg/s")


# Event boundaries chosen from sample-level inspection
event_metrics("EVENT 1 (jitter burst)", 8548, 8556, 0)
event_metrics("EVENT 2 (stumble / stale sample)", 12404, 12406, 0)

# background stats
print("\n=== background (excluding events) ===")
mask = np.ones(len(D4m), bool)
mask[8540:8565] = False
mask[12396:12414] = False
print(f"|D4| p99.9 excl events: {np.percentile(D4m[mask], 99.9):.1f} deg/s, max: {D4m[mask].max():.1f}")
print(f"|omega| max (real flips): {mag.max():.0f} deg/s")

# ---- plots ----
fig = plt.figure(figsize=(15, 10))
gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.2])

ax1 = fig.add_subplot(gs[0, :])
ax1.plot(tm, mag, lw=0.4, color="steelblue")
ax1.set_ylabel("|angular rate| (deg/s)")
ax1.set_title("DJI O4 Pro clip: total angular rate (derived from dbgi attitude quaternions @119.88 Hz)")
for t0, lbl in [(71.34, "EVENT 1\njitter burst"), (103.48, "EVENT 2\nstumble")]:
    ax1.axvline(t0, color="red", ls="--", lw=1)
    ax1.annotate(lbl, (t0, 950), color="red", ha="center", fontsize=9)

ax2 = fig.add_subplot(gs[1, :])
ax2.semilogy(tm, np.maximum(D4m, 1e-2), lw=0.4, color="gray")
ax2.axhline(100, color="red", ls=":", lw=1)
ax2.set_ylabel("4th-diff |D4| (deg/s)")
ax2.set_title("artifact metric: max-axis 4th-order difference (log scale) — events at 599 and 125, "
              "clean-flight ceiling ≈75")

ax3 = fig.add_subplot(gs[2, 0])
m = (tm >= 71.20) & (tm <= 71.50)
for i, (c, lbl) in enumerate(zip("rgb", "xyz")):
    ax3.plot(tm[m], omega[m, i], c + ".-", lw=0.8, ms=3.5, label=lbl)
ax3.axvspan(tm[8548], tm[8556], color="red", alpha=0.12)
ax3.set_title("EVENT 1 @ 71.32-71.38 s: x-axis jitter burst (spike +96, drop -42 deg/s)")
ax3.set_xlabel("time (s)")
ax3.set_ylabel("deg/s")
ax3.legend()

ax4 = fig.add_subplot(gs[2, 1])
m = (tm >= 103.38) & (tm <= 103.58)
for i, (c, lbl) in enumerate(zip("rgb", "xyz")):
    ax4.plot(tm[m], omega[m, i], c + ".-", lw=0.8, ms=3.5, label=lbl)
ax4.axvspan(tm[12404], tm[12406], color="red", alpha=0.12)
ax4.set_title("EVENT 2 @ 103.483 s: one-sample stall + catch-up during roll braking")
ax4.set_xlabel("time (s)")
ax4.set_ylabel("deg/s")
ax4.legend()

plt.tight_layout()
plt.savefig("gyro_artifacts_report.png", dpi=110)
print("\nsaved gyro_artifacts_report.png")
