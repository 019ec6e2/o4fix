"""Extract the high-rate attitude stream from the EIS-off O4P clip (file 0020).

djmd packet structure (wire-inspected):
  3.1.1 frame_seq, 3.1.2 frame_timestamp (us)
  3.3.2.1 attitude block timestamp (us)
  3.3.2.2 vsync counter
  3.3.2.3 repeated Quaternion (float32 w,x,y,z) at IMU rate (2000/s nominal)
  3.3.2.4 offset (float)
"""

import struct

import numpy as np

import dump_djmd
from dump_djmd import get_packets, parse_varint, try_parse_message

SRC = "data/DJI_20260731132849_0020_D.MP4"
dump_djmd.SRC = SRC


def gf(fields, num):
    return [v for f, wt, v in fields if f == num]


def parse_quat_msg(buf):
    fields = try_parse_message(buf)
    out = [np.nan] * 4
    for f, wt, v in fields:
        if wt == 5 and 1 <= f <= 4:
            out[f - 1] = struct.unpack("<f", v)[0]
    return out


def main():
    pkts = get_packets()
    frames = []
    with open(SRC, "rb") as f:
        for idx, (pos, size, pts) in enumerate(pkts):
            f.seek(pos)
            buf = f.read(size)
            top = try_parse_message(buf)
            fm = gf(top, 3)
            if not fm:
                continue
            frame = try_parse_message(fm[0])
            hdr = try_parse_message(gf(frame, 1)[0])
            seq = gf(hdr, 1)[0] if gf(hdr, 1) else idx
            fts = gf(hdr, 2)[0] if gf(hdr, 2) else np.nan
            imu = gf(frame, 3)
            if not imu:
                continue
            att_l = gf(try_parse_message(imu[0]), 2)
            if not att_l:
                continue
            att = try_parse_message(att_l[0])
            ats = gf(att, 1)[0] if gf(att, 1) else np.nan
            vsync = gf(att, 2)[0] if gf(att, 2) else -1
            quats = [parse_quat_msg(q) for q in gf(att, 3)]
            off = struct.unpack("<f", gf(att, 4)[0])[0] if gf(att, 4) else np.nan
            frames.append((idx, seq, fts, ats, vsync, off, np.array(quats)))

    print(f"frames with attitude: {len(frames)} / {len(pkts)}")
    nq = np.array([len(fr[6]) for fr in frames])
    print(f"quats per frame: min={nq.min()} max={nq.max()} mean={nq.mean():.2f} total={nq.sum()}")

    # check pairwise duplication
    fr = frames[500][6]
    dup = np.all(fr[0::2][: len(fr) // 2] == fr[1::2][: len(fr) // 2])
    print("exact pairwise duplication in frame 500:", dup)

    ats = np.array([fr[3] for fr in frames], dtype=np.float64)
    fts = np.array([fr[2] for fr in frames], dtype=np.float64)
    d_ats = np.diff(ats)
    print(f"attitude-block ts steps (us): median={np.median(d_ats)}, "
          f"min={d_ats.min()}, max={d_ats.max()}")
    print(f"block_ts step vs nquats*500us: "
          f"{np.abs(d_ats - nq[:-1] * 500).max():.0f} us max mismatch")
    print(f"offset field values: {sorted(set(float(fr[5]) for fr in frames[:100]))[:5]}")

    # build continuous stream: sample i of frame k at ats[k] + 500us * i
    t_list = []
    q_list = []
    for k, fr in enumerate(frames):
        n = len(fr[6])
        t_list.append(fr[3] + 500.0 * np.arange(n))
        q_list.append(fr[6])
    t = np.concatenate(t_list) * 1e-6
    q = np.concatenate(q_list)
    norms = np.linalg.norm(q, axis=1)
    print(f"\nstream: {len(q)} quats, norm mean={norms.mean():.6f} std={norms.std():.2e}")
    dt = np.diff(t)
    print(f"stream dt (us): median={np.median(dt) * 1e6:.0f}, "
          f"min={dt.min() * 1e6:.0f}, max={dt.max() * 1e6:.0f}, "
          f"nonpositive={np.sum(dt <= 0)}")
    np.savez("stream20.npz", t=t, quat=q, frame_ts=fts, att_ts=ats, nq=nq)
    print("saved stream20.npz")


if __name__ == "__main__":
    main()
