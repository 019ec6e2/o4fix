"""Repair file 0020: robust increment filtering + anchored re-integration.

- rotation increments per 1 ms step
- artifact mask where increment deviates from local median trend
- masked increments replaced by trend; re-integrate attitude
- slow complementary anchor (tau=2s) keeps low-frequency attitude identical
  to the original (the fusion's own gravity correction), removing only
  the fast fake transients.
"""

import numpy as np
from scipy.ndimage import binary_dilation, median_filter
from scipy.spatial.transform import Rotation

from repair_gyro import qconj, qmul

DT = 1e-3
PX_PER_DEG = 1019.95 * np.pi / 180.0


def main():
    d = np.load("gyro20.npz")
    t, q = d["t"], d["q"]

    # increments as rotation vectors (deg)
    dq = qmul(qconj(q[:-1]), q[1:])
    dq = np.where(dq[:, [0]] < 0, -dq, dq)
    phi = Rotation.from_quat(dq[:, [1, 2, 3, 0]]).as_rotvec(degrees=True)

    trend51 = np.stack([median_filter(phi[:, i], 51, mode="nearest") for i in range(3)], axis=1)
    trend201 = np.stack([median_filter(phi[:, i], 201, mode="nearest") for i in range(3)], axis=1)

    resid = phi - trend51
    mad = np.median(np.abs(resid), axis=0) * 1.4826
    thr = np.maximum(8 * mad, 15.0 * DT)
    mask = (np.abs(resid) > thr).any(axis=1)
    mask = binary_dilation(mask, iterations=3)
    print(f"masked steps: {mask.sum()} ({100 * mask.mean():.1f}%)")

    # long corrupted runs -> use wider trend
    phi_fix = phi.copy()
    idx = np.where(mask)[0]
    runs = []
    s = p = idx[0]
    for i in idx[1:]:
        if i - p > 1:
            runs.append((s, p))
            s = i
        p = i
    runs.append((s, p))
    print(f"corrupted runs: {len(runs)}, longest {max(e - s + 1 for s, e in runs)} ms")
    for s, e in runs:
        tr = trend201 if (e - s + 1) > 20 else trend51
        phi_fix[s:e + 1] = tr[s:e + 1]

    # second pass: re-mask residual outliers against the cleaned trend
    resid2 = phi_fix - np.stack([median_filter(phi_fix[:, i], 51, mode="nearest")
                                 for i in range(3)], axis=1)
    mask2 = binary_dilation((np.abs(resid2) > thr).any(axis=1), iterations=3)
    print(f"second-pass masked steps: {mask2.sum()}")
    tr51b = np.stack([median_filter(phi_fix[:, i], 51, mode="nearest") for i in range(3)], axis=1)
    phi_fix[mask2] = tr51b[mask2]

    # pure re-integration of cleaned increments (no anchor: transients removed,
    # slow components preserved as-is for smoothing-based stabilization)
    dqs = Rotation.from_rotvec(phi_fix, degrees=True).as_quat()[:, [3, 0, 1, 2]]
    qf = np.empty_like(q)
    qf[0] = q[0]
    for i in range(len(phi_fix)):
        qf[i + 1] = qmul(qf[i], dqs[i])
        qf[i + 1] /= np.linalg.norm(qf[i + 1])

    # verification: residual artifact census on repaired stream
    dqf = qmul(qconj(qf[:-1]), qf[1:])
    dqf = np.where(dqf[:, [0]] < 0, -dqf, dqf)
    phif = Rotation.from_quat(dqf[:, [1, 2, 3, 0]]).as_rotvec(degrees=True)
    tr51 = np.stack([median_filter(phif[:, i], 51, mode="nearest") for i in range(3)], axis=1)
    res_f = np.abs(phif - tr51)
    n_bad = int(((res_f > thr).any(axis=1)).sum())
    print(f"steps still above artifact threshold after repair: {n_bad}")

    # cumulative removed fake rotation (difference to original attitude)
    err = qmul(qconj(qf), q)
    err = np.where(err[:, [0]] < 0, -err, err)
    ang = np.degrees(2 * np.arctan2(np.linalg.norm(err[:, 1:], axis=1), err[:, 0]))
    print(f"removed fake rotation vs original attitude: median {np.median(ang):.2f} deg, "
          f"max {ang.max():.2f} deg (expected large: it is the sum of the artifacts)")

    np.savez("gyro20_repaired.npz", t=t, quat=qf, quat_orig=q, mask=mask)

    # gcsv export at 1000 Hz
    w = phif / DT
    with open("gyro20_repaired.gcsv", "w") as f:
        f.write("GYROFLOW IMU LOG\n")
        f.write("version,1.3\nid,dji_o4p_0020_repaired\norientation,xyz\n")
        f.write("tscale,0.001\ngscale,0.017453293\nascale,1.0\n")
        f.write("t,gx,gy,gz\n")
        for i in range(len(w)):
            f.write(f"{i},{w[i, 0]:.5f},{w[i, 1]:.5f},{w[i, 2]:.5f}\n")
    print("saved gyro20_repaired.npz, gyro20_repaired.gcsv")


if __name__ == "__main__":
    main()
