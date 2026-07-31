"""Decode per-frame attitude quaternions from the O4P djmd track.

Layout (protobuf field paths, discovered by wire-format inspection):
  3.1.1  frame_seq_num (varint)
  3.1.2  frame_timestamp (varint, microseconds since power-up)
  3.2.16.1  packed varints x4 -> zigzag fixed-point quaternion
  3.2.10.1  packed varints -> accelerometer-like data
"""

import numpy as np

from dump_djmd import SRC, get_packets, parse_varint, try_parse_message


def get_field(fields, num):
    return [v for f, wt, v in fields if f == num]


def parse_packed_varints(buf):
    vals = []
    i = 0
    while i < len(buf):
        v, i = parse_varint(buf, i)
        vals.append(v)
    return vals


def zigzag(v):
    return (v >> 1) ^ -(v & 1)


def main():
    pkts = get_packets()
    rows = []
    with open(SRC, "rb") as f:
        for idx, (pos, size, pts) in enumerate(pkts):
            f.seek(pos)
            buf = f.read(size)
            top = try_parse_message(buf)
            if top is None:
                rows.append((idx, pts, None, None, None, None))
                continue
            fm = get_field(top, 3)
            if not fm:
                rows.append((idx, pts, None, None, None, None))
                continue
            frame = try_parse_message(fm[0])
            hdr = try_parse_message(get_field(frame, 1)[0])
            seq = get_field(hdr, 1)
            ts = get_field(hdr, 2)
            seq = seq[0] if seq else None
            ts = ts[0] if ts else None

            quat = None
            acc = None
            cam = get_field(frame, 2)
            if cam:
                camf = try_parse_message(cam[0])
                f16 = get_field(camf, 16)
                if f16:
                    sub = try_parse_message(f16[0])
                    if sub:
                        raw = get_field(sub, 1)
                        if raw:
                            quat = [zigzag(v) for v in parse_packed_varints(raw[0])]
                f10 = get_field(camf, 10)
                if f10:
                    sub = try_parse_message(f10[0])
                    if sub:
                        raw = get_field(sub, 1)
                        if raw:
                            acc = [zigzag(v) for v in parse_packed_varints(raw[0])]
            rows.append((idx, pts, seq, ts, quat, acc))

    n_quat = sum(1 for r in rows if r[4] is not None)
    qlens = {len(r[4]) for r in rows if r[4] is not None}
    alens = {len(r[5]) for r in rows if r[5] is not None}
    print(f"frames: {len(rows)}, with quat: {n_quat}, quat lens: {qlens}, acc lens: {alens}")

    good = [r for r in rows if r[4] is not None and len(r[4]) == 4]
    q = np.array([r[4] for r in good], dtype=np.float64)
    print("raw quat range:", q.min(), q.max())
    for scale_bits in (28, 29, 30, 31):
        norm = np.linalg.norm(q / 2**scale_bits, axis=1)
        print(f"scale 2^{scale_bits}: norm mean={norm.mean():.6f} std={norm.std():.6f}")

    ts = np.array([r[3] for r in good], dtype=np.float64)
    seq = np.array([r[2] for r in good], dtype=np.float64)
    pts = np.array([r[1] for r in good], dtype=np.float64)
    acc_rows = [r[5] for r in good]
    maxa = max(len(a) if a else 0 for a in acc_rows)
    acc = np.full((len(good), maxa), np.nan)
    for i, a in enumerate(acc_rows):
        if a:
            acc[i, : len(a)] = a

    np.savez("attitude_raw.npz", seq=seq, ts_us=ts, pts_s=pts, quat_raw=q, acc_raw=acc)
    print("saved attitude_raw.npz")
    print("first quats:", q[:3])
    print("first acc:", acc[:3])
    print("ts diffs (us):", np.diff(ts[:10]))


if __name__ == "__main__":
    main()
