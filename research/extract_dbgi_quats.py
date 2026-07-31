"""Extract per-frame attitude quaternions from the 'DJI dbgi' track.

Structure per sample (protobuf, discovered by wire inspection):
  2.1.1.2   frame timestamp (us since power-up)
  2.1.1.3   frame sequence number
  2.1.11.1  counter (varint)
  2.1.11.2  quaternion, 4x float32 LE
  2.1.11.7.1  counter
  2.1.11.7.3  quaternion (same as 11.2)
  2.1.11.7.4  quaternion of adjacent frame
"""

import struct

import numpy as np

from dump_djmd import try_parse_message
from read_dbgi import SRC, get_track_samples


def gf(fields, num):
    return [v for f, wt, v in fields if f == num]


def q16(buf):
    return struct.unpack("<4f", buf)


def main():
    samples = get_track_samples(b"DJI dbgi")
    n = len(samples)
    ts = np.full(n, np.nan)
    seq = np.full(n, np.nan)
    cnt = np.full(n, np.nan)
    quat = np.full((n, 4), np.nan)
    quat_adj = np.full((n, 4), np.nan)
    n_sub7 = np.zeros(n, dtype=int)

    with open(SRC, "rb") as f:
        for i, (off, size) in enumerate(samples):
            f.seek(off)
            data = f.read(size)
            top = try_parse_message(data)
            if not top:
                continue
            f2 = gf(top, 2)
            if not f2:
                continue
            m = try_parse_message(f2[0])
            m1 = try_parse_message(gf(m, 1)[0])
            hdr = try_parse_message(gf(m1, 1)[0])
            v = gf(hdr, 2)
            if v:
                ts[i] = v[0]
            v = gf(hdr, 3)
            if v:
                seq[i] = v[0]
            f11 = gf(m1, 11)
            if not f11:
                continue
            p11 = try_parse_message(f11[0])
            v = gf(p11, 1)
            if v:
                cnt[i] = v[0]
            v = gf(p11, 2)
            if v and len(v[0]) == 16:
                quat[i] = q16(v[0])
            subs = gf(p11, 7)
            n_sub7[i] = len(subs)
            if subs:
                p7 = try_parse_message(subs[0])
                v = gf(p7, 4)
                if v and len(v[0]) == 16:
                    quat_adj[i] = q16(v[0])

    print(f"frames: {n}")
    print(f"missing quat: {np.isnan(quat[:, 0]).sum()}")
    print(f"sub7 counts: {np.unique(n_sub7, return_counts=True)}")
    norms = np.linalg.norm(quat, axis=1)
    print(f"quat norm: mean={np.nanmean(norms):.6f} std={np.nanstd(norms):.2e}")
    print(f"counter: first={cnt[0]}, last={cnt[-1]}, diffs={np.unique(np.diff(cnt))[:10]}")
    dt = np.diff(ts)
    print(f"ts dt us: median={np.median(dt)}, min={dt.min()}, max={dt.max()}")
    np.savez("dbgi_quats.npz", ts_us=ts, seq=seq, cnt=cnt, quat=quat, quat_adj=quat_adj)
    print("saved dbgi_quats.npz")


if __name__ == "__main__":
    main()
