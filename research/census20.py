"""Artifact census for file 0020 at 1000 Hz: impulses and bursts per axis."""

import numpy as np
from scipy.ndimage import median_filter

d = np.load("gyro20.npz")
t, tm, omega = d["t"], d["tm"], d["omega"]
PX_PER_DEG = 1019.95 * np.pi / 180.0
DT = 1e-3

# residual vs 51ms median trend (kills transients <=25ms, keeps real motion)
med = np.stack([median_filter(omega[:, i], size=51, mode="nearest") for i in range(3)], axis=1)
r = omega - med

# noise floor per axis from global MAD
mad = np.median(np.abs(r), axis=0) * 1.4826
print("residual noise floor (deg/s):", np.round(mad, 2))

THR = np.maximum(8 * mad, 15.0)
print("thresholds (deg/s):", np.round(THR, 1))

hit = (np.abs(r) > THR).any(axis=1)
idx = np.where(hit)[0]
groups = []
s = p = idx[0]
for i in idx[1:]:
    if i - p > 10:
        groups.append((s, p))
        s = i
    p = i
groups.append((s, p))

rows = []
for s, e in groups:
    a, b = max(s - 2, 0), min(e + 3, len(r))
    seg = r[a:b]
    ax = int(np.abs(seg).max(axis=0).argmax())
    peak = seg[np.abs(seg[:, ax]).argmax(), ax]
    ang = np.abs(np.cumsum(seg[:, ax]) * DT).max()
    dur = (e - s + 1) * DT * 1e3
    rows.append((tm[s], dur, ax, peak, ang, ang * PX_PER_DEG))

rows_arr = np.array([(x[0], x[1], x[2], x[3], x[4], x[5]) for x in rows])
np.savez("census20.npz", rows=rows_arr)

dur = rows_arr[:, 1]
axn = rows_arr[:, 2].astype(int)
ang = rows_arr[:, 4]
px = rows_arr[:, 5]
total_min = (t[-1] - t[0]) / 60
print(f"\nevents: {len(rows)} in {t[-1] - t[0]:.1f}s = {len(rows) / total_min:.1f}/min")
print("by axis:", {"xyz"[i]: int((axn == i).sum()) for i in range(3)})
print(f"duration ms: median {np.median(dur):.0f}, p90 {np.percentile(dur, 90):.0f}, "
      f"max {dur.max():.0f}")
print(f"fake rotation deg: median {np.median(ang):.3f}, p90 {np.percentile(ang, 90):.3f}, "
      f"max {ang.max():.2f}")
print(f"screen px @1020px focal: median {np.median(px):.1f}, p90 {np.percentile(px, 90):.1f}, "
      f"max {px.max():.0f}")
for thr_px in (0.5, 1, 5, 10, 50):
    print(f"  events >{thr_px}px: {(px > thr_px).sum()}")

print("\ntop 20 by screen displacement:")
order = np.argsort(px)[::-1]
print(f"{'t(s)':>8} {'ax':>3} {'dur(ms)':>8} {'peak(deg/s)':>11} {'fake rot(deg)':>13} {'px':>7}")
for i in order[:20]:
    print(f"{rows_arr[i, 0]:8.3f} {'xyz'[int(rows_arr[i, 2])]:>3} {rows_arr[i, 1]:8.0f} "
          f"{rows_arr[i, 3]:11.1f} {rows_arr[i, 4]:13.3f} {rows_arr[i, 5]:7.1f}")
