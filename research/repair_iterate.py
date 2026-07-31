"""Iterative detect->inpaint repair with per-window validation.

A window repair is accepted only if it reduces the local lag metric; corrections
are bounded to avoid rewriting genuine motion during hard maneuvers.
"""

import numpy as np

from repair_gyro import (DT, PX_PER_DEG, detect_windows, inpaint, lag_metric,
                         qconj, qmul, rates_from_quats)

MAX_CORR_DEG = 3.0  # never rotate a frame more than this


def corr_angle(qa, qb):
    dq = qmul(qconj(qa), qb)
    return np.degrees(2 * np.arctan2(np.linalg.norm(dq[..., 1:], axis=-1), np.abs(dq[..., 0])))


def repair_pass(ts, q, floor, nsig):
    wins, _ = detect_windows(ts, q, floor=floor, nsig=nsig)
    B0 = np.abs(lag_metric(ts, q)).max(axis=1)
    qf = q.copy()
    accepted = rejected = 0
    for win in wins:
        lo, hi, p, pk = win
        trial = inpaint(ts, qf, [win])
        ca = corr_angle(qf[lo:hi + 1], trial[lo:hi + 1])
        if ca.max() > MAX_CORR_DEG:
            rejected += 1
            continue
        # local validation: lag metric must improve around the window
        Bt = np.abs(lag_metric(ts, trial)).max(axis=1)
        a, b = max(lo - 12, 0), min(hi + 12, len(B0))
        if Bt[a:b].max() < 0.9 * B0[a:b].max():
            qf = trial
            accepted += 1
        else:
            rejected += 1
    return qf, len(wins), accepted, rejected


def main():
    d = np.load("dbgi_quats.npz")
    q = d["quat"].copy()
    ts = d["ts_us"] * 1e-6
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]

    B = np.abs(lag_metric(ts, q)).max(axis=1)
    print(f"initial: max lag {B.max() * PX_PER_DEG:.2f} px, "
          f">0.5px: {(B * PX_PER_DEG > 0.5).sum()} samples")

    qf = q
    for it, (floor, nsig) in enumerate([(0.02, 8), (0.01, 6), (0.008, 5), (0.008, 5)]):
        qf, n, acc, rej = repair_pass(ts, qf, floor, nsig)
        B = np.abs(lag_metric(ts, qf)).max(axis=1)
        print(f"pass {it + 1} (floor={floor}, nsig={nsig}): {n} events, "
              f"{acc} repaired, {rej} skipped -> max lag {B.max() * PX_PER_DEG:.2f} px, "
              f">0.5px: {(B * PX_PER_DEG > 0.5).sum()}")

    wins_left, _ = detect_windows(ts, qf)
    print(f"\nfinal detector run: {len(wins_left)} events above visibility criteria")
    for lo, hi, p, pk in wins_left:
        print(f"  t={ts[p] - ts[0]:8.3f}s  lag={pk * PX_PER_DEG:.2f}px")

    ca = corr_angle(q, qf)
    n_mod = (ca > 1e-4).sum()
    print(f"\ntotal modified frames: {n_mod} ({100 * n_mod / len(q):.1f}%), "
          f"max correction {ca.max():.3f} deg ({ca.max() * PX_PER_DEG:.1f} px)")

    np.savez("dbgi_quats_repaired.npz", ts_us=d["ts_us"], quat=qf, quat_orig=q, corr_deg=ca)

    w = rates_from_quats(ts, qf)
    with open("gyro_repaired.gcsv", "w") as f:
        f.write("GYROFLOW IMU LOG\n")
        f.write("version,1.3\nid,dji_o4p_repaired\norientation,xyz\n")
        f.write(f"tscale,{DT:.9f}\ngscale,0.017453293\nascale,1.0\n")
        f.write("t,gx,gy,gz\n")
        for i in range(len(w)):
            f.write(f"{i},{w[i, 0]:.5f},{w[i, 1]:.5f},{w[i, 2]:.5f}\n")
    print("saved dbgi_quats_repaired.npz, gyro_repaired.gcsv")


if __name__ == "__main__":
    main()
