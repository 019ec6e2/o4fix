"""Detect gyro jitter/stumble artifacts via per-axis second differences."""

import numpy as np

d = np.load("gyro_analysis.npz")
tm, omega, mag = d["tm"], d["omega"], d["mag"]
FS = 119.88
DT = 1.0 / FS

# second difference per axis (units: deg/s), centered on sample i
L = omega[:-2] - 2 * omega[1:-1] + omega[2:]
Lmag = np.abs(L).max(axis=1)  # worst axis
tL = tm[1:-1]

print("|L| percentiles (deg/s):")
for p in (50, 90, 99, 99.5, 99.9, 99.97, 100):
    print(f"  p{p}: {np.percentile(Lmag, p):.2f}")

# threshold: real motion stays < ~25 even in flips; artifacts are 10x that
THR = 30.0
mask = Lmag > THR
print(f"\nthreshold {THR} deg/s -> {mask.sum()} flagged samples")

# group into events with 12-sample (100 ms) merge distance
idx = np.where(mask)[0]
events = []
if len(idx):
    s = p = idx[0]
    for i in idx[1:]:
        if i - p > 12:
            events.append((s, p))
            s = i
        p = i
    events.append((s, p))
print(f"events: {len(events)}\n")

# per-event metrics
print(f"{'#':>3} {'t(s)':>8} {'dur(ms)':>8} {'peak|L|':>8} {'ax':>3} "
      f"{'peakDev(deg/s)':>14} {'angErr(deg)':>11} {'|w|bg':>7}")
rows = []
for k, (s, e) in enumerate(events):
    # widen window for metrics
    a, b = max(s - 6, 0), min(e + 8, len(tL))
    seg = slice(a, b)
    peakL = Lmag[seg].max()
    ax = np.argmax(np.abs(L[seg]).max(axis=0))
    # deviation from linear trend across the window (per dominant axis)
    w = omega[a + 1:b + 1, ax]
    tt = np.arange(len(w))
    # fit line on first/last 3 samples (pre/post baseline)
    fit_idx = np.r_[0:3, len(w) - 3:len(w)]
    coef = np.polyfit(tt[fit_idx], w[fit_idx], 1)
    dev = w - np.polyval(coef, tt)
    peak_dev = dev[np.argmax(np.abs(dev))]
    ang_err = np.abs(np.trapezoid(dev, dx=DT))  # integrated attitude error, deg
    bg = np.median(mag[a + 1:b + 1])
    dur = (e - s + 1) * DT * 1000
    rows.append((k, tL[s], dur, peakL, "xyz"[ax], peak_dev, ang_err, bg))
    print(f"{k:3d} {tL[s]:8.3f} {dur:8.1f} {peakL:8.1f} {'xyz'[ax]:>3} "
          f"{peak_dev:14.2f} {ang_err:11.3f} {bg:7.1f}")

ev = np.array([(r[1], r[2], r[3], r[5], r[6], r[7]) for r in rows])
ax_dom = np.array([r[4] for r in rows])
np.savez("artifact_events.npz", events=ev, ax_dom=ax_dom, L=L, tL=tL, thr=THR)

print(f"\ntotals: {len(events)} events in {tm[-1]:.1f} s "
      f"({len(events) / (tm[-1] / 60):.2f}/min)")
axes, counts = np.unique(ax_dom, return_counts=True)
print("dominant axis:", dict(zip(axes, counts)))
