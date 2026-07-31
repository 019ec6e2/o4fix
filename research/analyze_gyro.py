"""Analyze O4P attitude/gyro stream for jitter and stumble artifacts."""

import numpy as np


def qmul(a, b):
    w1, x1, y1, z1 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    w2, x2, y2, z2 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], axis=-1)


def qconj(q):
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def load():
    d = np.load("dbgi_quats.npz")
    q = d["quat"]
    ts = d["ts_us"] * 1e-6  # seconds
    # fix quaternion double-cover: enforce continuity
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    return ts, q, d


def angular_rate(ts, q):
    """Body angular rate (deg/s) between consecutive samples, assigned to interval i -> i+1."""
    dq = qmul(qconj(q[:-1]), q[1:])
    dq = np.where(dq[:, [0]] < 0, -dq, dq)
    angle = 2.0 * np.arctan2(np.linalg.norm(dq[:, 1:], axis=1), dq[:, 0])  # rad
    axis = dq[:, 1:] / np.maximum(np.linalg.norm(dq[:, 1:], axis=1, keepdims=True), 1e-12)
    dt = np.diff(ts)
    omega = np.degrees(angle[:, None] * axis) / dt[:, None]  # deg/s, per axis
    mag = np.degrees(angle) / dt
    return omega, mag, dt


def main():
    ts, q, d = load()
    t = ts - ts[0]
    omega, mag, dt = angular_rate(ts, q)
    tm = t[:-1] + dt / 2  # midpoint time of each rate sample

    print(f"duration: {t[-1]:.2f} s, samples: {len(q)}, rate samples: {len(mag)}")
    print(f"|omega| deg/s: median={np.median(mag):.2f} mean={mag.mean():.2f} "
          f"p95={np.percentile(mag, 95):.1f} p99={np.percentile(mag, 99):.1f} max={mag.max():.1f}")

    # --- 1. Frozen (repeated) attitude samples: stumbles ---
    dq_identical = np.all(q[1:] == q[:-1], axis=1)
    step_angle = np.degrees(2 * np.arctan2(np.linalg.norm(qmul(qconj(q[:-1]), q[1:])[:, 1:], axis=1),
                                           np.abs(qmul(qconj(q[:-1]), q[1:])[:, 0])))
    frozen = step_angle < 1e-7
    print(f"\nbit-identical consecutive quats: {dq_identical.sum()}")
    print(f"steps < 1e-7 deg: {frozen.sum()}")

    # --- 2. Jitter: residual vs local median (temporal spikes) ---
    from scipy.ndimage import median_filter
    k = 9
    med = np.stack([median_filter(omega[:, i], size=k, mode="nearest") for i in range(3)], axis=1)
    resid = omega - med
    rmag = np.linalg.norm(resid, axis=1)
    # robust threshold from MAD
    mad = np.median(np.abs(rmag - np.median(rmag)))
    thr = np.median(rmag) + 10 * 1.4826 * mad
    print(f"\nresidual |deg/s|: median={np.median(rmag):.3f} MAD={mad:.3f} thr(10sig)={thr:.2f}")
    spikes = rmag > thr
    print(f"spike samples: {spikes.sum()} ({spikes.sum() / (t[-1] / 60):.1f}/min)")

    # group spikes into events (gap > 5 samples = new event)
    idx = np.where(spikes)[0]
    events = []
    if len(idx):
        start = idx[0]
        prev = idx[0]
        for i in idx[1:]:
            if i - prev > 5:
                events.append((start, prev))
                start = i
            prev = i
        events.append((start, prev))
    print(f"spike events: {len(events)}")

    # --- 3. Second difference (angular acceleration) outliers ---
    accel = np.diff(omega, axis=0) / dt[:-1, None]  # deg/s^2
    amag = np.linalg.norm(accel, axis=1)
    print(f"\n|angular accel| deg/s^2: median={np.median(amag):.1f} p99={np.percentile(amag, 99):.1f} "
          f"p99.9={np.percentile(amag, 99.9):.1f} max={amag.max():.1f}")

    # --- event table ---
    print("\n--- events (top 40 by peak residual) ---")
    rows = []
    for s, e in events:
        seg = slice(max(s - 1, 0), min(e + 2, len(rmag)))
        peak = rmag[seg].max()
        peak_i = np.argmax(rmag[seg]) + seg.start
        dur_ms = (e - s + 1) * 8.342
        axis_dom = np.argmax(np.abs(resid[peak_i]))
        rows.append((tm[peak_i], dur_ms, peak, "xyz"[axis_dom],
                     resid[peak_i, 0], resid[peak_i, 1], resid[peak_i, 2]))
    rows.sort(key=lambda r: -r[2])
    print(f"{'t(s)':>8} {'dur(ms)':>8} {'peak(deg/s)':>12} {'ax':>3} {'rx':>9} {'ry':>9} {'rz':>9}")
    for r in rows[:40]:
        print(f"{r[0]:8.3f} {r[1]:8.1f} {r[2]:12.2f} {r[3]:>3} {r[4]:9.2f} {r[5]:9.2f} {r[6]:9.2f}")

    np.savez("gyro_analysis.npz", t=t, tm=tm, omega=omega, mag=mag, resid=resid,
             rmag=rmag, thr=thr, spikes=spikes, events=np.array(events), step_angle=step_angle)
    print("\nsaved gyro_analysis.npz")


if __name__ == "__main__":
    main()
