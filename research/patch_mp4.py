"""Write the repaired attitude quaternions directly back into the MP4.

The dbgi track stores three float32[4] quaternions per sample (fields
2.1.11.2, 2.1.11.7.3, 2.1.11.7.4). They are fixed-size, so we can overwrite
them in place in a copy of the file — no remuxing, video bits untouched.
"""

import shutil
import struct

import numpy as np

from read_dbgi import SRC, get_track_samples
from repair_gyro import qconj, qmul

DST = "data/DJI_20260724120009_0008_D_REPAIRED.MP4"


def parse_fields(buf, base):
    """One protobuf level: list of (field, wiretype, payload_abs_off, payload_len)."""
    out = []
    i = 0
    n = len(buf)
    while i < n:
        key = 0
        shift = 0
        while True:
            b = buf[i]
            key |= (b & 0x7F) << shift
            i += 1
            if not (b & 0x80):
                break
            shift += 7
        field, wt = key >> 3, key & 7
        if wt == 0:
            v = 0
            shift = 0
            while True:
                b = buf[i]
                v |= (b & 0x7F) << shift
                i += 1
                if not (b & 0x80):
                    break
                shift += 7
            out.append((field, wt, None, v))
        elif wt == 2:
            ln = 0
            shift = 0
            while True:
                b = buf[i]
                ln |= (b & 0x7F) << shift
                i += 1
                if not (b & 0x80):
                    break
                shift += 7
            out.append((field, wt, base + i, ln))
            i += ln
        elif wt == 5:
            out.append((field, wt, base + i, 4))
            i += 4
        elif wt == 1:
            out.append((field, wt, base + i, 8))
            i += 8
        else:
            raise ValueError(f"wiretype {wt}")
    return out


def get_sub(fields, num):
    return next((f for f in fields if f[0] == num), None)


def quat_offsets(f, sample_off, sample_len):
    """Absolute file offsets of the three quat payloads in one dbgi sample."""
    f.seek(sample_off)
    buf = f.read(sample_len)
    top = parse_fields(buf, sample_off)
    _, _, off2, len2 = get_sub(top, 2)
    f.seek(off2)
    lvl2 = parse_fields(f.read(len2), off2)
    _, _, off1, len1 = get_sub(lvl2, 1)
    f.seek(off1)
    lvl1 = parse_fields(f.read(len1), off1)
    e11 = get_sub(lvl1, 11)
    if e11 is None:
        return None
    f.seek(e11[2])
    lvl11 = parse_fields(f.read(e11[3]), e11[2])
    q2 = get_sub(lvl11, 2)
    e7 = get_sub(lvl11, 7)
    q73 = q74 = None
    if e7 is not None:
        f.seek(e7[2])
        lvl7 = parse_fields(f.read(e7[3]), e7[2])
        q73 = get_sub(lvl7, 3)
        q74 = get_sub(lvl7, 4)
    return (q2[2] if q2 and q2[3] == 16 else None,
            q73[2] if q73 and q73[3] == 16 else None,
            q74[2] if q74 and q74[3] == 16 else None)


def read_q(f, off):
    f.seek(off)
    w = struct.unpack("<4f", f.read(16))
    return np.array(w)


def write_q(f, off, q, orig):
    if np.dot(q, orig) < 0:      # preserve stored double-cover sign
        q = -q
    f.seek(off)
    f.write(struct.pack("<4f", *q))


def main():
    d = np.load("dbgi_quats_repaired.npz")
    q_orig, q_new, corr = d["quat_orig"], d["quat"], d["corr_deg"]
    modified = np.where(corr > 1e-4)[0]
    print(f"frames to patch: {len(modified)}")

    # per-frame body correction rotation for the adjacent quat
    delta = qmul(qconj(q_orig), q_new)

    print("copying file...")
    shutil.copyfile(SRC, DST)

    samples = get_track_samples(b"DJI dbgi")
    n_bytes = 0
    with open(DST, "r+b") as f:
        for i in modified:
            offs = quat_offsets(f, *samples[i])
            if offs is None:
                continue
            o2, o73, o74 = offs
            for off in (o2, o73):
                if off is not None:
                    orig = read_q(f, off)
                    write_q(f, off, q_new[i], orig)
                    n_bytes += 16
            if o74 is not None:
                orig = read_q(f, o74)
                # apply same body-frame correction to the adjacent-time quat
                sgn = 1.0 if orig[0] * q_orig[i, 0] >= 0 else -1.0
                fixed = qmul(sgn * orig, delta[i])
                write_q(f, o74, fixed, orig)
                n_bytes += 16
    print(f"patched {n_bytes} bytes across {len(modified)} dbgi samples")
    print(f"wrote {DST}")


if __name__ == "__main__":
    main()
