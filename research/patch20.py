"""Patch repaired attitude into file 0020's MP4 (djmd + dbgi tracks, in place)."""

import shutil
import struct

import numpy as np

import dump_djmd
import read_dbgi
from patch_mp4 import parse_fields, get_sub, quat_offsets
from repair_gyro import qconj, qmul

SRC = "data/DJI_20260731132849_0020_D.MP4"
DST = "data/DJI_20260731132849_0020_D_REPAIRED.MP4"
dump_djmd.SRC = read_dbgi.SRC = SRC


def all_subs(fields, num):
    return [f for f in fields if f[0] == num]


def main():
    d = np.load("gyro20_repaired.npz")
    qf, q0 = d["quat"], d["quat_orig"]

    print("copying file...")
    shutil.copyfile(SRC, DST)

    pkts = dump_djmd.get_packets()
    n_quats = n_pkts = 0
    m = 0  # global quat counter over the raw (duplicated) stream
    with open(DST, "r+b") as f:
        for pos, size, _pts in pkts:
            f.seek(pos)
            buf = f.read(size)
            top = parse_fields(buf, pos)
            e3 = get_sub(top, 3)
            if e3 is None:
                continue
            f.seek(e3[2])
            frame = parse_fields(f.read(e3[3]), e3[2])
            imu = get_sub(frame, 3)
            if imu is None:
                continue
            f.seek(imu[2])
            l_imu = parse_fields(f.read(imu[3]), imu[2])
            att = get_sub(l_imu, 2)
            if att is None:
                continue
            f.seek(att[2])
            l_att = parse_fields(f.read(att[3]), att[2])
            for qmsg in all_subs(l_att, 3):
                f.seek(qmsg[2])
                l_q = parse_fields(f.read(qmsg[3]), qmsg[2])
                offs = {fld: off for fld, wt, off, ln in l_q if wt == 5}
                if len(offs) != 4:
                    m += 1
                    continue
                new = qf[min(m // 2, len(qf) - 1)]
                # preserve stored double-cover sign
                f.seek(offs[1])
                stored_w = struct.unpack("<f", f.read(4))[0]
                stored = [stored_w]
                for k in (2, 3, 4):
                    f.seek(offs[k])
                    stored.append(struct.unpack("<f", f.read(4))[0])
                if np.dot(new, stored) < 0:
                    new = -new
                for k in range(4):
                    f.seek(offs[k + 1])
                    f.write(struct.pack("<f", new[k]))
                n_quats += 1
                m += 1
            n_pkts += 1

        print(f"djmd: patched {n_quats} quats in {n_pkts} packets")

        # dbgi field-11 quats: match each frame's stored quat to a stream sample
        samples = read_dbgi.get_track_samples(b"DJI dbgi")
        s20 = np.load("stream20.npz")
        nq = s20["nq"]
        starts = np.r_[0, np.cumsum(nq)[:-1]]  # raw-stream start index per frame
        n_dbgi = 0
        for k, (off, size) in enumerate(samples):
            offs = quat_offsets(f, off, size)
            if offs is None:
                continue
            o2, o73, o74 = offs
            for off_q in (o2, o73, o74):
                if off_q is None:
                    continue
                f.seek(off_q)
                stored = np.array(struct.unpack("<4f", f.read(16)))
                # locate best-matching raw sample in this frame's block (+/- one block)
                a = int(starts[k])
                b = int(starts[min(k + 2, len(starts) - 1)] if k + 2 < len(starts)
                        else a + nq[k])
                cand = np.arange(max(a - 42, 0), min(b + 42, 2 * len(qf)))
                dots = np.abs((q0[np.minimum(cand // 2, len(q0) - 1)] * stored).sum(axis=1))
                j = int(cand[np.argmax(dots)])
                new = qf[min(j // 2, len(qf) - 1)]
                if np.dot(new, stored) < 0:
                    new = -new
                f.seek(off_q)
                f.write(struct.pack("<4f", *new))
                n_dbgi += 1
        print(f"dbgi: patched {n_dbgi} quats in {len(samples)} samples")
    print(f"wrote {DST}")


if __name__ == "__main__":
    main()
