"""Artifact detection and repair for O4 Pro attitude streams.

Two pipelines, matching the two recording modes:

Dense (EIS off, ~1000 Hz unique attitude):
  Per-step rotation increments are compared against a local median trend;
  steps deviating beyond 8x the noise MAD are fake transients (impulses and
  stall/catch-up pairs confirmed against optical flow). Masked increments are
  replaced by the trend and the attitude is re-integrated.

Sparse (EIS on, per-frame attitude at video fps):
  Stumbles show up as V-shaped excursions of the band-passed integrated
  step residual ("angle lag"). Detected windows are re-inpainted with a
  RotationSpline through surrounding clean samples; each window repair is
  accepted only if it reduces the local lag metric, so genuine aggressive
  maneuvers are never rewritten.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation, median_filter
from scipy.signal import find_peaks, savgol_filter
from scipy.spatial.transform import Rotation, RotationSpline

# ---------------------------------------------------------------- quaternions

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
    """Body angular rates (deg/s, per axis) from a quaternion sequence."""
    dq = qmul(qconj(q[:-1]), q[1:])
    dq = np.where(dq[:, [0]] < 0, -dq, dq)
    angle = 2.0 * np.arctan2(np.linalg.norm(dq[:, 1:], axis=1), dq[:, 0])
    axis = dq[:, 1:] / np.maximum(np.linalg.norm(dq[:, 1:], axis=1, keepdims=True), 1e-12)
    return np.degrees(angle[:, None] * axis) / np.diff(ts)[:, None]


def corr_angle(qa, qb):
    """Rotation angle (deg) between two quaternion arrays."""
    dq = qmul(qconj(qa), qb)
    return np.degrees(2 * np.arctan2(np.linalg.norm(dq[..., 1:], axis=-1), np.abs(dq[..., 0])))


def _increments_deg(q):
    """Per-step rotation vectors in degrees."""
    dq = qmul(qconj(q[:-1]), q[1:])
    dq = np.where(dq[:, [0]] < 0, -dq, dq)
    return Rotation.from_quat(dq[:, [1, 2, 3, 0]]).as_rotvec(degrees=True)


def _med3(x, size):
    return np.stack([median_filter(x[:, i], size, mode="nearest") for i in range(3)], axis=1)


# ------------------------------------------------------------- dense pipeline

def census_dense(t, q, px_per_deg, log):
    """Count and characterize fake transients in a dense stream."""
    dt = float(np.median(np.diff(t)))
    omega = rates_from_quats(t, q)
    r = omega - _med3(omega, 51)
    mad = np.median(np.abs(r), axis=0) * 1.4826
    thr = np.maximum(8 * mad, 15.0)

    hit = (np.abs(r) > thr).any(axis=1)
    idx = np.where(hit)[0]
    if len(idx) == 0:
        return []
    groups = []
    s = p = idx[0]
    for i in idx[1:]:
        if i - p > 10:
            groups.append((s, p))
            s = i
        p = i
    groups.append((s, p))

    rows = []  # (t, dur_ms, axis, peak_deg_s, fake_rot_deg, px)
    for s, e in groups:
        a, b = max(s - 2, 0), min(e + 3, len(r))
        seg = r[a:b]
        ax = int(np.abs(seg).max(axis=0).argmax())
        peak = seg[np.abs(seg[:, ax]).argmax(), ax]
        ang = np.abs(np.cumsum(seg[:, ax]) * dt).max()
        rows.append((t[s] - t[0], (e - s + 1) * dt * 1e3, ax, peak, ang, ang * px_per_deg))

    dur = np.array([r[1] for r in rows])
    px = np.array([r[5] for r in rows])
    minutes = (t[-1] - t[0]) / 60
    log(f"artifacts: {len(rows)} events in {t[-1] - t[0]:.1f}s "
        f"({len(rows) / max(minutes, 1e-9):.1f}/min)")
    log(f"  duration ms: median {np.median(dur):.0f}, p90 {np.percentile(dur, 90):.0f}, "
        f"max {dur.max():.0f}")
    log(f"  screen displacement px: median {np.median(px):.1f}, "
        f"p90 {np.percentile(px, 90):.1f}, max {px.max():.0f}")
    for thr_px in (1, 5, 10, 50):
        log(f"  events >{thr_px:>2}px: {(px > thr_px).sum()}")
    return rows


def repair_dense(t, q, log):
    """Robust increment filtering + re-integration. Returns repaired quats."""
    dt = float(np.median(np.diff(t)))
    phi = _increments_deg(q)
    trend51 = _med3(phi, 51)
    trend201 = _med3(phi, 201)

    resid = phi - trend51
    mad = np.median(np.abs(resid), axis=0) * 1.4826
    thr = np.maximum(8 * mad, 15.0 * dt)
    mask = (np.abs(resid) > thr).any(axis=1)
    mask = binary_dilation(mask, iterations=3)
    log(f"masked steps: {mask.sum()} ({100 * mask.mean():.1f}% of stream)")
    if not mask.any():
        return q.copy(), mask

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
    log(f"corrupted runs: {len(runs)}, longest {max(e - s + 1 for s, e in runs)} steps")
    for s, e in runs:
        tr = trend201 if (e - s + 1) > 20 else trend51
        phi_fix[s:e + 1] = tr[s:e + 1]

    # second pass: residual outliers against the cleaned trend
    mask2 = binary_dilation(
        (np.abs(phi_fix - _med3(phi_fix, 51)) > thr).any(axis=1), iterations=3)
    if mask2.any():
        log(f"second-pass masked steps: {mask2.sum()}")
        tr51b = _med3(phi_fix, 51)
        phi_fix[mask2] = tr51b[mask2]

    # re-integrate cleaned increments
    dqs = Rotation.from_rotvec(phi_fix, degrees=True).as_quat()[:, [3, 0, 1, 2]]
    qf = np.empty_like(q)
    qf[0] = q[0]
    for i in range(len(phi_fix)):
        qf[i + 1] = qmul(qf[i], dqs[i])
        qf[i + 1] /= np.linalg.norm(qf[i + 1])

    # verification
    phif = _increments_deg(qf)
    res_f = np.abs(phif - _med3(phif, 51))
    log(f"steps still above artifact threshold after repair: "
        f"{int(((res_f > thr).any(axis=1)).sum())}")
    ang = corr_angle(qf, q)
    log(f"removed fake rotation vs original attitude: median {np.median(ang):.2f} deg, "
        f"max {ang.max():.2f} deg (cumulative sum of the artifacts)")
    return qf, mask


# ------------------------------------------------------------ sparse pipeline

def lag_metric(ts, q):
    """Band-passed integrated step residual (deg) per axis."""
    dt = float(np.median(np.diff(ts)))
    w = rates_from_quats(ts, q)
    dd = np.diff(w, axis=0)
    r = dd - savgol_filter(dd, 11, 2, axis=0)
    C = np.cumsum(r, axis=0) * dt
    return C - savgol_filter(C, 31, 1, axis=0)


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
        # B is index-shifted ~2 vs quats (diff of diff); pad generously
        wins.append((max(lo - 1, 2), min(hi + 4, len(q) - 3), p, Bm[p]))
    if not wins:
        return [], Bm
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
        fixed = spline(ts[lo:hi + 1]).as_quat()
        qf[lo:hi + 1] = fixed[:, [3, 0, 1, 2]]
        for i in range(lo, hi + 2):     # keep double-cover continuity
            if np.dot(qf[i], qf[i - 1]) < 0:
                qf[i] = -qf[i]
    return qf


MAX_CORR_DEG = 3.0      # never rotate a frame more than this
SPARSE_PASSES = [(0.02, 8), (0.01, 6), (0.008, 5), (0.008, 5)]


def _repair_pass(ts, q, floor, nsig):
    wins, _ = detect_windows(ts, q, floor=floor, nsig=nsig)
    B0 = np.abs(lag_metric(ts, q)).max(axis=1)
    qf = q.copy()
    accepted = rejected = 0
    for win in wins:
        lo, hi, _p, _pk = win
        trial = inpaint(ts, qf, [win])
        if corr_angle(qf[lo:hi + 1], trial[lo:hi + 1]).max() > MAX_CORR_DEG:
            rejected += 1
            continue
        # accept only if the lag metric improves around the window
        Bt = np.abs(lag_metric(ts, trial)).max(axis=1)
        a, b = max(lo - 12, 0), min(hi + 12, len(B0))
        if Bt[a:b].max() < 0.9 * B0[a:b].max():
            qf = trial
            accepted += 1
        else:
            rejected += 1
    return qf, len(wins), accepted, rejected


def repair_sparse(ts, q, px_per_deg, log):
    """Iterative detect -> inpaint -> validate. Returns repaired quats."""
    B = np.abs(lag_metric(ts, q)).max(axis=1)
    log(f"initial: max lag {B.max() * px_per_deg:.2f} px, "
        f">0.5px: {(B * px_per_deg > 0.5).sum()} samples")
    qf = q
    for it, (floor, nsig) in enumerate(SPARSE_PASSES):
        qf, n, acc, rej = _repair_pass(ts, qf, floor, nsig)
        B = np.abs(lag_metric(ts, qf)).max(axis=1)
        log(f"pass {it + 1} (floor={floor}, nsig={nsig}): {n} events, "
            f"{acc} repaired, {rej} skipped -> max lag {B.max() * px_per_deg:.2f} px, "
            f">0.5px: {(B * px_per_deg > 0.5).sum()}")
    wins_left, _ = detect_windows(ts, qf)
    log(f"remaining events above visibility criteria: {len(wins_left)}")
    ca = corr_angle(q, qf)
    n_mod = int((ca > 1e-4).sum())
    log(f"modified frames: {n_mod} ({100 * n_mod / len(q):.1f}%), "
        f"max correction {ca.max():.3f} deg ({ca.max() * px_per_deg:.1f} px)")
    return qf, ca


def census_sparse(ts, q, px_per_deg, log):
    """List detected stumble events on a sparse stream."""
    wins, Bm = detect_windows(ts, q)
    minutes = (ts[-1] - ts[0]) / 60
    log(f"artifacts: {len(wins)} stumble events in {ts[-1] - ts[0]:.1f}s "
        f"({len(wins) / max(minutes, 1e-9):.1f}/min)")
    rows = [(ts[p] - ts[0], (ts[hi] - ts[lo]) * 1e3, pk, pk * px_per_deg)
            for lo, hi, p, pk in wins]
    return rows
