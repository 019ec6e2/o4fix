"""Artifact analysis of the 1000 Hz unique attitude stream (file 0020)."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from repair_gyro import qconj, qmul

d = np.load("stream20.npz")
t_all, q_all = d["t"], d["quat"]

# verify pairwise duplication globally, then dedupe to 1000 Hz
n2 = len(q_all) // 2
pair_eq = np.all(q_all[0::2][:n2] == q_all[1::2][:n2], axis=1)
print(f"pairwise duplication holds for {pair_eq.sum()}/{n2} pairs")
bad = np.where(~pair_eq)[0]
if len(bad):
    print("  first exceptions at pair idx:", bad[:10], "-> t:", np.round(t_all[bad[:5] * 2] - t_all[0], 3))

t = t_all[0::2].copy()
q = q_all[0::2].copy()
for i in range(1, len(q)):
    if np.dot(q[i], q[i - 1]) < 0:
        q[i] = -q[i]
t -= t[0]
dt = np.diff(t)
print(f"unique stream: {len(q)} samples, dt median {np.median(dt) * 1e6:.0f} us, "
      f"range {dt.min() * 1e6:.0f}-{dt.max() * 1e6:.0f}")

# angular rate
dq = qmul(qconj(q[:-1]), q[1:])
dq = np.where(dq[:, [0]] < 0, -dq, dq)
angle = 2 * np.arctan2(np.linalg.norm(dq[:, 1:], axis=1), dq[:, 0])
axis = dq[:, 1:] / np.maximum(np.linalg.norm(dq[:, 1:], axis=1, keepdims=True), 1e-12)
omega = np.degrees(angle[:, None] * axis) / dt[:, None]
mag = np.degrees(angle) / dt
tm = t[:-1] + dt / 2

print(f"|omega|: median {np.median(mag):.1f}, p99 {np.percentile(mag, 99):.0f}, "
      f"max {mag.max():.0f} deg/s")

# step-level metrics
w = omega
D4 = np.zeros_like(w)
D4[2:-2] = w[:-4] - 4 * w[1:-3] + 6 * w[2:-2] - 4 * w[3:-1] + w[4:]
D4m = np.abs(D4).max(axis=1)
print(f"|D4|: p50 {np.percentile(D4m, 50):.1f}, p99 {np.percentile(D4m, 99):.0f}, "
      f"p99.9 {np.percentile(D4m, 99.9):.0f}, max {D4m.max():.0f} deg/s")

# rank top events
idx = np.argsort(D4m)[::-1][:3000]
idx = np.sort(idx)
groups = []
s = p = idx[0]
for i in idx[1:]:
    if i - p > 100:
        groups.append((s, p))
        s = i
    p = i
groups.append((s, p))
rows = []
for s, e in groups:
    pk = D4m[s:e + 1].max()
    pi = s + int(np.argmax(D4m[s:e + 1]))
    rows.append((tm[pi], pk, pi, e - s + 1))
rows.sort(key=lambda r: -r[1])
print(f"\n{len(groups)} event groups, top 30 by |D4|:")
for tt, pk, pi, n in rows[:30]:
    print(f"  t={tt:8.3f}s  |D4|={pk:9.1f}  n={n}")

np.savez("gyro20.npz", t=t, q=q, tm=tm, omega=omega, mag=mag, D4m=D4m)

fig, axes = plt.subplots(2, 1, figsize=(15, 7))
axes[0].plot(tm, mag, lw=0.3)
axes[0].set_ylabel("|angular rate| (deg/s)")
axes[0].set_title("file 0020: total angular rate @1000 Hz")
axes[1].semilogy(tm, np.maximum(D4m, 0.1), lw=0.3, color="gray")
axes[1].set_ylabel("|D4| (deg/s)")
axes[1].set_xlabel("time (s)")
plt.tight_layout()
plt.savefig("overview20.png", dpi=110)
print("saved overview20.png")
