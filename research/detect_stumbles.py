"""Detect stall-and-catch-up stumbles: rate delta dips below trend for 1-3
samples, then over-corrects. Signature is scale-invariant (rides on maneuvers).
"""

import numpy as np
from scipy.signal import savgol_filter
from scipy.ndimage import median_filter

d = np.load("gyro_analysis.npz")
tm, omega = d["tm"], d["omega"]
FS = 119.88
DT = 1.0 / FS

w = omega
dd = np.diff(w, axis=0)                      # per-sample rate step (deg/s)
trend = savgol_filter(dd, 11, 2, axis=0)     # smooth jerk trend
r = dd - trend                               # step residual
tr = tm[:-1]

# matched filter for dip(1-3 samples)->catchup: kernel [-1,-1,1,1]
kern = np.array([1.0, 1.0, -1.0, -1.0]) / 2
score = np.stack([np.convolve(r[:, i], kern, mode="same") for i in range(3)], axis=1)

# adaptive noise floor per axis: robust sigma over +/-45 samples
sig = np.stack([median_filter(np.abs(r[:, i]), size=91, mode="nearest") for i in range(3)],
               axis=1) * 1.4826 + 0.05

ns = np.abs(score) / sig                     # normalized score
nsm = ns.max(axis=1)

print("normalized score percentiles:", [round(np.percentile(nsm, p), 1) for p in (50, 90, 99, 99.9)])

THR = 12.0
mask = nsm > THR
idx = np.where(mask)[0]
groups = []
if len(idx):
    s = p = idx[0]
    for i in idx[1:]:
        if i - p > 10:
            groups.append((s, p))
            s = i
        p = i
    groups.append((s, p))

print(f"\n{len(groups)} events at normalized threshold {THR}\n")
print(f"{'#':>3} {'t(s)':>8} {'ax':>3} {'stall(ms)':>9} {'lag(deg)':>9} {'peakDev':>8} "
      f"{'|w|bg':>7} {'|accel|bg':>9} {'nscore':>7}")
rows = []
for k, (s, e) in enumerate(groups):
    a, b = max(s - 6, 0), min(e + 8, len(r))
    ax = int(np.argmax(np.abs(score[s:e + 1]).max(axis=0)))
    seg = r[a:b, ax]
    # cumulative angle deviation within window (deg): how far attitude lagged
    c = np.cumsum(seg) * DT
    c -= np.linspace(0, c[-1], len(c))       # close the loop (catch-up recovers)
    lag = np.abs(c).max()
    # stall duration: consecutive run where residual has the dip sign
    dip_sign = np.sign(seg[np.argmax(np.abs(seg))]) * -1
    peak_dev = np.abs(r[s - 2:e + 3, ax] / DT * DT).max()  # deg/s step dev
    stall_n = int(np.sum(np.abs(seg) > 0.35 * np.abs(seg).max()))
    bg_w = float(np.median(np.abs(w[a:b, ax])))
    bg_acc = float(np.median(np.abs(trend[a:b, ax])) / DT)
    nsc = float(nsm[s:e + 1].max())
    rows.append((tm[s], "xyz"[ax], stall_n * DT * 1e3, lag, peak_dev, bg_w, bg_acc, nsc))
    print(f"{k:3d} {tm[s]:8.3f} {'xyz'[ax]:>3} {stall_n * DT * 1e3:9.1f} {lag:9.3f} "
          f"{peak_dev:8.2f} {bg_w:7.1f} {bg_acc:9.0f} {nsc:7.1f}")

lags = np.array([x[3] for x in rows])
print(f"\nevents: {len(rows)} in {tm[-1]:.1f}s = {len(rows) / (tm[-1] / 60):.1f}/min")
print(f"lag angle: median {np.median(lags):.3f} deg, max {lags.max():.3f} deg")
ts_ev = np.array([x[0] for x in rows])
print("inter-event gaps (s):", np.round(np.diff(ts_ev), 2))
np.savez("stumble_events.npz", rows=np.array([(x[0], x[2], x[3], x[4], x[5], x[6], x[7]) for x in rows]),
         axes=np.array([x[1] for x in rows]), ns=nsm, tr=tr)
