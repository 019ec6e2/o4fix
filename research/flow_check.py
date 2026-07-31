"""Cross-check gyro against actual camera motion from the video.

For chosen windows, decode frames, estimate inter-frame global motion
(rotation + translation via feature matching), convert to deg using the
focal length, and compare with the gyro integrated over each frame interval.
"""

import subprocess

import cv2
import numpy as np

from repair_gyro import qconj, qmul

SRC = "data/DJI_20260731132849_0020_D.MP4"
FOCAL = 1019.95          # px, from clip metadata (2688x1512)
FPS = 48.0


def video_motion(t0, t1):
    """Per-frame-interval camera motion (roll deg, pan deg, tilt deg)."""
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", str(t0 - 0.05), "-to", str(t1 + 0.05),
         "-i", SRC, "-map", "0:0", "-vf", "scale=1344:756", "-f", "rawvideo",
         "-pix_fmt", "gray", "-"],
        capture_output=True, check=True)
    wpx, hpx = 1344, 756
    n = len(out.stdout) // (wpx * hpx)
    frames = np.frombuffer(out.stdout[: n * wpx * hpx], np.uint8).reshape(n, hpx, wpx)
    scale = 2688 / wpx
    f_scaled = FOCAL / scale
    orb = cv2.ORB_create(1500)
    res = []
    prev_kp = prev_des = None
    for i in range(n):
        kp, des = orb.detectAndCompute(frames[i], None)
        if prev_des is not None and des is not None and len(kp) > 20:
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            matches = bf.match(prev_des, des)
            if len(matches) > 30:
                src = np.float32([prev_kp[m.queryIdx].pt for m in matches])
                dst = np.float32([kp[m.trainIdx].pt for m in matches])
                M, inl = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=2.0)
                if M is not None:
                    rot = np.degrees(np.arctan2(M[1, 0], M[0, 0]))
                    tx, ty = M[0, 2] - (1 - M[0, 0]) * wpx / 2 + M[0, 1] * hpx / 2, \
                             M[1, 2] - (1 - M[1, 1]) * hpx / 2 - M[1, 0] * wpx / 2
                    pan = np.degrees(np.arctan2(tx, f_scaled))
                    tilt = np.degrees(np.arctan2(ty, f_scaled))
                    res.append((t0 - 0.05 + (i - 0.5) / FPS, rot, pan, tilt,
                                int(inl.sum()) if inl is not None else 0))
        prev_kp, prev_des = kp, des
    return res


def gyro_motion(t, q, ta, tb):
    """Integrated rotation (deg, per axis) between two times."""
    ia, ib = np.searchsorted(t, ta), np.searchsorted(t, tb)
    ia = max(ia, 0)
    ib = min(ib, len(q) - 1)
    dq = qmul(qconj(q[ia]), q[ib])
    if dq[0] < 0:
        dq = -dq
    ang = 2 * np.arctan2(np.linalg.norm(dq[1:]), dq[0])
    ax = dq[1:] / max(np.linalg.norm(dq[1:]), 1e-12)
    return np.degrees(ang * ax)


def main():
    d = np.load("gyro20.npz")
    t, q = d["t"], d["q"]

    for (t0, t1, label) in [(13.35, 13.55, "burst @13.45s"),
                            (50.30, 50.50, "burst @50.40s"),
                            (30.00, 30.30, "quiet control @30s")]:
        print(f"\n=== {label} ===")
        vm = video_motion(t0, t1)
        print(f"{'t(s)':>8} {'video rot':>9} {'video pan':>9} {'video tilt':>10} "
              f"{'gyro x':>8} {'gyro y':>8} {'gyro z':>8} {'inliers':>7}")
        for tv, rot, pan, tilt, inl in vm:
            g = gyro_motion(t, q, tv - 0.5 / FPS, tv + 0.5 / FPS)
            print(f"{tv:8.3f} {rot:9.3f} {pan:9.3f} {tilt:10.3f} "
                  f"{g[0]:8.3f} {g[1]:8.3f} {g[2]:8.3f} {inl:7d}")


if __name__ == "__main__":
    main()
