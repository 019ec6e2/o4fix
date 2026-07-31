"""Repair the stumble artifacts by rotation-spline inpainting.

For each detected event, quaternions inside the corrupted window are replaced
with a RotationSpline fit through surrounding clean samples. Outputs corrected
quaternion log + Gyroflow-compatible gcsv + verification metrics.
"""

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks, savgol_filter
from scipy.spatial.transform import Rotation, RotationSpline

FS = 119.88
DT = 1.0 / FS
PX_PER_DEG = 604.33 * np.pi / 180.0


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


def rates_from_quats(ts, q):
    dq = qmul(qconj(q[:-1]), q[1:])
    dq = np.where(dq[:, [0]] < 0, -dq, dq)
    angle = 2.0 * np.arctan2(np.linalg.norm(dq[:, 1:], axis=1), dq[:, 0])
    axis = dq[:, 1:] / np.maximum(np.linalg.norm(dq[:, 1:], axis=1, keepdims=True), 1e-12)
    return np.degrees(angle[:, None] * axis) / np.diff(ts)[:, None]


def lag_metric(ts, q):
    """Band-passed integrated step residual (deg), max over axes."""
    w = rates_from_quats(ts, q)
    dd = np.diff(w, axis=0)
    r = dd - savgol_filter(dd, 11, 2, axis=0)
    C = np.cumsum(r, axis=0) * DT
    B = C - savgol_filter(C, 31, 1, axis=0)
    return B


def detect_windows(ts, q, floor=0.02, nsig=8.0):
    B = lag_metric(ts, q)
    sig = np.stack([median_filter(np.abs(B[:, i]), size=121, mode="nearest")
                    for i in range(3)], axis=1) * 1.4826 + 1e-4
    Bm = np.abs(B).max(axis=1)
    ns = (np.abs(B) / sig).max(axis=1)
    cand = (Bm > floor) & (ns > nsig)
    peaks, _ = find_peaks(np.where(cand, Bm, 0), distance=12)
    peaks = peaks[cand[peaks]]
    wins = []
    for p in peaks:
        lo = p
        while lo > 0 and Bm[lo - 1] > max(0.3 * Bm[p], 0.005):
            lo -= 1
        hi = p
        while hi < len(Bm) - 1 and Bm[hi + 1] > max(0.3 * Bm[p], 0.005):
            hi += 1
        # B is index-shifted ~2 vs quats (diff+diff); pad generously
        wins.append((max(lo - 1, 2), min(hi + 4, len(q) - 3), p, Bm[p]))
    # merge overlaps
    wins.sort()
    merged = [list(wins[0])]
    for lo, hi, p, pk in wins[1:]:
        if lo <= merged[-1][1] + 2:
            merged[-1][1] = max(merged[-1][1], hi)
            if pk > merged[-1][3]:
                merged[-1][2], merged[-1][3] = p, pk
        else:
            merged.append([lo, hi, p, pk])
    return merged, Bm


def inpaint(ts, q, wins, ctx=18):
    qf = q.copy()
    for lo, hi, _p, _pk in wins:
        a, b = max(lo - ctx, 0), min(hi + ctx, len(q) - 1)
        idx_ctx = np.r_[a:lo, hi + 1:b + 1]
        rot = Rotation.from_quat(qf[idx_ctx][:, [1, 2, 3, 0]])  # wxyz -> xyzw
        spline = RotationSpline(ts[idx_ctx], rot)
        fixed = spline(ts[lo:hi + 1]).as_quat()  # xyzw
        qf[lo:hi + 1] = fixed[:, [3, 0, 1, 2]]
        # keep double-cover continuity
        for i in range(lo, hi + 2):
            if np.dot(qf[i], qf[i - 1]) < 0:
                qf[i] = -qf[i]
    return qf


def main():
    d = np.load("dbgi_quats.npz")
    q = d["quat"].copy()
    ts = d["ts_us"] * 1e-6
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]

    wins, Bm0 = detect_windows(ts, q)
    n_frames = sum(hi - lo + 1 for lo, hi, _, _ in wins)
    print(f"repairing {len(wins)} windows, {n_frames} frames "
          f"({100 * n_frames / len(q):.1f}% of clip)")

    qf = inpaint(ts, q, wins)

    # correction magnitude per window
    dqe = qmul(qconj(q), qf)
    err = np.degrees(2 * np.arctan2(np.linalg.norm(dqe[:, 1:], axis=1), np.abs(dqe[:, 0])))
    print(f"max applied correction: {err.max():.3f} deg ({err.max() * PX_PER_DEG:.1f} px), "
          f"corrected frames: {(err > 1e-4).sum()}")

    # verify: residual lag metric after repair
    B1 = np.abs(lag_metric(ts, qf)).max(axis=1)
    print("\nverification (lag metric in px @604px focal):")
    print(f"  before: max {Bm0.max() * PX_PER_DEG:.2f}, "
          f">0.5px samples: {(Bm0 * PX_PER_DEG > 0.5).sum()}")
    print(f"  after : max {B1.max() * PX_PER_DEG:.2f}, "
          f">0.5px samples: {(B1 * PX_PER_DEG > 0.5).sum()}")
    wins2, _ = detect_windows(ts, qf)
    print(f"  re-running detector on repaired data: {len(wins2)} events remain")

    t0 = ts - ts[0]
    np.savez("dbgi_quats_repaired.npz", ts_us=d["ts_us"], quat=qf, quat_orig=q,
             windows=np.array([(lo, hi) for lo, hi, _, _ in wins]))

    # Gyroflow gcsv export: gyro rates from repaired quats
    w = rates_from_quats(ts, qf)
    with open("gyro_repaired.gcsv", "w") as f:
        f.write("GYROFLOW IMU LOG\n")
        f.write("version,1.3\nid,dji_o4p_repaired\norientation,xyz\n")
        f.write(f"tscale,{DT:.9f}\ngscale,0.017453293\nascale,1.0\n")
        f.write("t,gx,gy,gz\n")
        for i in range(len(w)):
            f.write(f"{i},{w[i, 0]:.5f},{w[i, 1]:.5f},{w[i, 2]:.5f}\n")
    print("\nsaved dbgi_quats_repaired.npz and gyro_repaired.gcsv")


if __name__ == "__main__":
    main()
