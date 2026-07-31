"""Stumble detection v2: band-passed integrated step-residual (angle lag).

A stall of any length (1-3 samples) followed by catch-up creates a V-shaped
excursion in the integrated residual; a stall without catch-up creates a step.
Detect excursion peaks with a physical floor (deg) plus local-noise gate.
"""

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks, savgol_filter

d = np.load("gyro_analysis.npz")
tm, omega = d["tm"], d["omega"]
FS = 119.88
DT = 1.0 / FS
PX_PER_DEG = 604.33 * np.pi / 180.0

w = omega
dd = np.diff(w, axis=0)
trend = savgol_filter(dd, 11, 2, axis=0)
r = dd - trend
C = np.cumsum(r, axis=0) * DT                      # integrated residual (deg)
B = C - savgol_filter(C, 31, 1, axis=0)            # band-passed: local angle-lag
tr = tm[:-1]

sig = np.stack([median_filter(np.abs(B[:, i]), size=121, mode="nearest")
                for i in range(3)], axis=1) * 1.4826 + 1e-4

Bm = np.abs(B).max(axis=1)
axm = np.abs(B).argmax(axis=1)
nsB = (np.abs(B) / sig).max(axis=1)

FLOOR = 0.02        # deg, ~0.2 px: below this it cannot be seen
NSIG = 8.0

cand = (Bm > FLOOR) & (nsB > NSIG)
peaks, _ = find_peaks(np.where(cand, Bm, 0), distance=12)
peaks = peaks[cand[peaks]]

print(f"{len(peaks)} events (floor {FLOOR} deg, {NSIG} sigma)\n")
print(f"{'#':>3} {'t(s)':>8} {'ax':>3} {'lag(deg)':>9} {'lag(px)':>8} {'stall(ms)':>9} "
      f"{'dipRatio':>8} {'|w|bg':>7} {'acc_bg':>7} {'nsig':>6}")
rows = []
for k, p in enumerate(peaks):
    ax = axm[p]
    lag = Bm[p]
    # stall extent: contiguous samples with same-sign B above half peak
    s = p
    while s > 0 and np.sign(B[s - 1, ax]) == np.sign(B[p, ax]) and abs(B[s - 1, ax]) > 0.35 * lag:
        s -= 1
    e = p
    while e < len(B) - 1 and np.sign(B[e + 1, ax]) == np.sign(B[p, ax]) and abs(B[e + 1, ax]) > 0.35 * lag:
        e += 1
    stall_ms = (e - s + 1) * DT * 1e3
    # dip ratio: measured step vs trend step at dip center
    tr_step = trend[p, ax]
    dip = dd[p, ax] / tr_step if abs(tr_step) > 1 else np.nan
    bg_w = float(np.median(np.abs(w[max(p - 10, 0):p + 10, ax])))
    bg_a = float(np.median(np.abs(trend[max(p - 10, 0):p + 10, ax])) / DT)
    rows.append((tr[p], "xyz"[ax], lag, lag * PX_PER_DEG, stall_ms, dip, bg_w, bg_a, nsB[p]))
    print(f"{k:3d} {tr[p]:8.3f} {'xyz'[ax]:>3} {lag:9.3f} {lag * PX_PER_DEG:8.2f} {stall_ms:9.1f} "
          f"{dip:8.2f} {bg_w:7.1f} {bg_a:7.0f} {nsB[p]:6.1f}")

lags = np.array([x[2] for x in rows])
print(f"\ntotal: {len(rows)} events = {len(rows) / (tm[-1] / 60):.1f}/min")
print(f"visible (>0.5px): {(lags * PX_PER_DEG > 0.5).sum()}, strong (>1px): {(lags * PX_PER_DEG > 1).sum()}")

# correlation with acceleration
acc_bg = np.array([x[7] for x in rows])
print(f"\nlag vs bg accel correlation (log-log): "
      f"{np.corrcoef(np.log10(np.maximum(acc_bg, 10)), np.log10(lags))[0, 1]:.2f}")

# periodicity test
ev_t = np.array([x[0] for x in rows])
gaps = np.diff(ev_t)
print("gap stats: median", np.round(np.median(gaps), 2), "s; gaps<1.2s:", (gaps < 1.2).sum())
# autocorrelation of impulse train
grid = np.zeros(int(tm[-1] * 50) + 1)
grid[(ev_t * 50).astype(int)] = 1
ac = np.correlate(grid, grid, "full")[len(grid) - 1:]
top = np.argsort(ac[10:400])[::-1][:8] + 10
print("impulse autocorr top lags (s):", np.round(top / 50, 2), "counts:", ac[top].astype(int))

np.savez("stumbles_v2.npz", ev=np.array([(x[0], x[2], x[3], x[4], x[6], x[7], x[8]) for x in rows]),
         axes=np.array([x[1] for x in rows]), B=B, tr=tr, Bm=Bm)
