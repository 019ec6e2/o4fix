"""Write repaired quaternions back into a copy of the MP4.

All attitude quaternions are fixed-size float32[4] payloads, so they can be
overwritten in place: no remuxing, the video/audio bits are untouched and
every other metadata field keeps its exact bytes. Gyroflow (and any other
consumer of the DJI telemetry) then reads the cleaned attitude transparently.
"""

from __future__ import annotations

import shutil
import struct
from typing import BinaryIO

import numpy as np

from . import proto
from .repair import qconj, qmul


def _dbgi_quat_offsets(f: BinaryIO, sample_off: int, sample_len: int):
    """Absolute offsets of the three quat payloads (2.1.11.2/.7.3/.7.4)."""
    f.seek(sample_off)
    top = proto.parse(f.read(sample_len), sample_off)
    m1 = proto.sub(proto.first(proto.sub(proto.first(top, 2)) or [], 1))
    p11 = proto.sub(proto.first(m1 or [], 11))
    if p11 is None:
        return None
    q2 = proto.first(p11, 2)
    p7 = proto.sub(proto.first(p11, 7))
    q73 = proto.first(p7, 3) if p7 else None
    q74 = proto.first(p7, 4) if p7 else None
    return (q2.off if q2 is not None and q2.ln == 16 else None,
            q73.off if q73 is not None and q73.ln == 16 else None,
            q74.off if q74 is not None and q74.ln == 16 else None)


def _read_q(f: BinaryIO, off: int) -> np.ndarray:
    f.seek(off)
    return np.array(struct.unpack("<4f", f.read(16)))


def _write_q(f: BinaryIO, off: int, q, stored) -> None:
    if np.dot(q, stored) < 0:       # preserve stored double-cover sign
        q = -q
    f.seek(off)
    f.write(struct.pack("<4f", *q))


def patch_sparse(src: str, dst: str, dbgi_samples, sample_idx, q_orig, q_new, log):
    """Overwrite per-frame dbgi quats for frames modified by the repair."""
    ca = qmul(qconj(q_orig), q_new)
    modified = np.where(
        np.degrees(2 * np.arctan2(np.linalg.norm(ca[:, 1:], axis=1),
                                  np.abs(ca[:, 0]))) > 1e-4)[0]
    log(f"frames to patch: {len(modified)}")
    delta = qmul(qconj(q_orig), q_new)  # body-frame correction per frame

    shutil.copyfile(src, dst)
    n_bytes = 0
    with open(dst, "r+b") as f:
        for i in modified:
            offs = _dbgi_quat_offsets(f, *dbgi_samples[sample_idx[i]])
            if offs is None:
                continue
            o2, o73, o74 = offs
            for off in (o2, o73):
                if off is not None:
                    stored = _read_q(f, off)
                    _write_q(f, off, q_new[i], stored)
                    n_bytes += 16
            if o74 is not None:
                stored = _read_q(f, o74)
                # apply the same body-frame correction to the adjacent quat
                sgn = 1.0 if stored[0] * q_orig[i, 0] >= 0 else -1.0
                _write_q(f, o74, qmul(sgn * stored, delta[i]), stored)
                n_bytes += 16
    log(f"patched {n_bytes} bytes across {len(modified)} dbgi samples")


def patch_dense(src: str, dst: str, djmd_samples, dbgi_samples,
                q_orig, q_new, nq, dup: bool, log):
    """Overwrite the high-rate djmd quats and the per-frame dbgi quats."""
    shutil.copyfile(src, dst)
    step = 2 if dup else 1
    n_quats = 0
    m = 0   # counter over the raw (possibly duplicated) stream
    with open(dst, "r+b") as f:
        for pos, size in djmd_samples:
            f.seek(pos)
            top = proto.parse(f.read(size), pos)
            frame = proto.sub(proto.first(top, 3))
            if frame is None:
                continue
            imu = proto.sub(proto.first(frame, 3))
            att = proto.sub(proto.first(imu or [], 2))
            if att is None:
                continue
            for qmsg in proto.all_of(att, 3):
                lq = proto.parse(qmsg.val, qmsg.off)
                offs = {fl.num: fl.off for fl in lq or [] if fl.wt == 5}
                if len(offs) != 4:
                    m += 1
                    continue
                new = q_new[min(m // step, len(q_new) - 1)]
                stored = np.array([struct.unpack("<f",
                                   _read_bytes(f, offs[k], 4))[0] for k in (1, 2, 3, 4)])
                if np.dot(new, stored) < 0:
                    new = -new
                for k in range(4):
                    f.seek(offs[k + 1])
                    f.write(struct.pack("<f", new[k]))
                n_quats += 1
                m += 1
        log(f"djmd: patched {n_quats} quats")

        # dbgi per-frame quats: match each stored quat to its stream sample
        if dbgi_samples:
            starts = np.r_[0, np.cumsum(nq)[:-1]]  # raw-stream start per frame
            n_dbgi = 0
            for k, (off, size) in enumerate(dbgi_samples):
                offs = _dbgi_quat_offsets(f, off, size)
                if offs is None:
                    continue
                for off_q in offs:
                    if off_q is None:
                        continue
                    stored = _read_q(f, off_q)
                    a = int(starts[min(k, len(starts) - 1)])
                    b = int(starts[k + 2]) if k + 2 < len(starts) else a + int(nq[min(k, len(nq) - 1)])
                    cand = np.arange(max(a - 42, 0), min(b + 42, step * len(q_new)))
                    if len(cand) == 0:
                        continue
                    uidx = np.minimum(cand // step, len(q_orig) - 1)
                    j = int(cand[np.argmax(np.abs((q_orig[uidx] * stored).sum(axis=1)))])
                    _write_q(f, off_q, q_new[min(j // step, len(q_new) - 1)], stored)
                    n_dbgi += 1
            log(f"dbgi: patched {n_dbgi} quats in {len(dbgi_samples)} samples")


def _read_bytes(f: BinaryIO, off: int, n: int) -> bytes:
    f.seek(off)
    return f.read(n)
