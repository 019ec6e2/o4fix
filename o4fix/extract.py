"""Extract attitude quaternion streams from the DJI O4 Pro metadata tracks.

Reverse-engineered field numbers (dvtm_O4P.proto, firmware 01.00.07.00):

Clip header = first djmd sample:
  1.1.1   proto file name ("dvtm_O4P.proto")
  1.1.10  product name ("DJI O4P")
  1.8.1   lens focal length in pixels (float32)
  1.9.1   EIS enabled flag (field 9 empty when EIS off)
  1.10.1  IMU sampling rate in Hz (present on EIS-off clips)
  2.3.1/2/3  video width / height / fps

Dense stream (EIS off) -- every djmd sample:
  3.1.1   frame sequence, 3.1.2 frame timestamp (us)
  3.3.2.1 attitude block timestamp (us)
  3.3.2.3 repeated quaternion message {1:w 2:x 3:y 4:z float32} at IMU rate
Consecutive raw samples are typically exact duplicates (2000 Hz raw ->
1000 Hz unique); extract_dense detects this and dedupes.

Sparse stream (EIS on) -- every dbgi sample:
  2.1.1.2   frame timestamp (us since power-up)
  2.1.11.2  attitude quaternion, 4x float32 LE (w,x,y,z)
  2.1.11.7.3 / .4  same quat + adjacent-frame quat (patched consistently)
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import BinaryIO

import numpy as np

from . import proto


@dataclass
class ClipInfo:
    product: str = "?"
    proto_name: str = "?"
    focal_px: float | None = None
    eis_on: bool | None = None
    imu_rate: float | None = None
    width: int | None = None
    height: int | None = None
    fps: float | None = None


def read_clip_info(f: BinaryIO, djmd_samples) -> ClipInfo:
    info = ClipInfo()
    off, size = djmd_samples[0]
    f.seek(off)
    top = proto.parse(f.read(size), off)
    m1 = proto.sub(proto.first(top, 1))
    if m1:
        ident = proto.sub(proto.first(m1, 1))
        if ident:
            v = proto.first(ident, 1)
            if v is not None and v.wt == 2:
                info.proto_name = v.val.decode("ascii", "replace")
            v = proto.first(ident, 10)
            if v is not None and v.wt == 2:
                info.product = v.val.decode("ascii", "replace")
        focal = proto.sub(proto.first(m1, 8))
        if focal:
            info.focal_px = proto.f32(proto.first(focal, 1))
        eis = proto.first(m1, 9)
        if eis is not None:
            flag = proto.first(proto.sub(eis) or [], 1)
            info.eis_on = bool(flag.val) if flag is not None else False
        imu = proto.sub(proto.first(m1, 10))
        if imu:
            v = proto.first(imu, 1)
            if v is not None:
                info.imu_rate = float(v.val)
    m2 = proto.sub(proto.first(top, 2))
    if m2:
        vid = proto.sub(proto.first(m2, 3))
        if vid:
            w = proto.first(vid, 1)
            h = proto.first(vid, 2)
            r = proto.first(vid, 3)
            info.width = w.val if w else None
            info.height = h.val if h else None
            info.fps = proto.f32(r)
    return info


def _quat_msg(field: proto.Field) -> list[float]:
    out = [np.nan] * 4
    for f in proto.parse(field.val) or []:
        if f.wt == 5 and 1 <= f.num <= 4:
            out[f.num - 1] = struct.unpack("<f", f.val)[0]
    return out


def extract_dense(f: BinaryIO, djmd_samples) -> dict | None:
    """High-rate attitude stream from the djmd track (EIS-off clips).

    Returns dict with the deduplicated stream, or None if this clip does not
    carry high-rate attitude (i.e. it is an EIS-on clip).
    """
    t_list, q_list, nq = [], [], []
    for off, size in djmd_samples:
        f.seek(off)
        top = proto.parse(f.read(size), off)
        frame = proto.sub(proto.first(top, 3))
        if frame is None:
            continue
        imu = proto.sub(proto.first(frame, 3))
        if imu is None:
            continue
        att = proto.sub(proto.first(imu, 2))
        if att is None:
            continue
        ats_f = proto.first(att, 1)
        quats = [_quat_msg(qm) for qm in proto.all_of(att, 3)]
        if not quats or ats_f is None:
            continue
        n = len(quats)
        # raw samples are spaced 1/imu_rate; block ts marks the first one
        t_list.append(float(ats_f.val) + 500.0 * np.arange(n))
        q_list.append(np.asarray(quats))
        nq.append(n)
    if not q_list:
        return None

    t_raw = np.concatenate(t_list) * 1e-6
    q_raw = np.concatenate(q_list)
    nq = np.asarray(nq)

    # the 2000 Hz raw stream duplicates each unique 1000 Hz sample
    n2 = len(q_raw) // 2
    pair_eq = np.all(q_raw[0::2][:n2] == q_raw[1::2][:n2], axis=1)
    dup = pair_eq.mean() > 0.99 if n2 else False
    step = 2 if dup else 1
    t = t_raw[0::step].copy()
    q = q_raw[0::step].copy()
    for i in range(1, len(q)):          # hemisphere continuity
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    return {"t": t, "q": q, "nq": nq, "dup": dup, "n_raw": len(q_raw)}


def extract_sparse(f: BinaryIO, dbgi_samples) -> dict | None:
    """Per-frame attitude quaternions from the dbgi track (EIS-on clips)."""
    n = len(dbgi_samples)
    ts = np.full(n, np.nan)
    quat = np.full((n, 4), np.nan)
    for i, (off, size) in enumerate(dbgi_samples):
        f.seek(off)
        top = proto.parse(f.read(size), off)
        m1 = proto.sub(proto.first(proto.sub(proto.first(top, 2)) or [], 1))
        if m1 is None:
            continue
        hdr = proto.sub(proto.first(m1, 1))
        v = proto.first(hdr, 2)
        if v is not None:
            ts[i] = v.val
        p11 = proto.sub(proto.first(m1, 11))
        v = proto.first(p11, 2)
        if v is not None and v.ln == 16:
            quat[i] = struct.unpack("<4f", v.val)
    good = ~np.isnan(quat[:, 0]) & ~np.isnan(ts)
    if good.sum() < 32:
        return None
    ts = ts[good] * 1e-6
    q = quat[good].copy()
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    return {"ts": ts, "q": q, "sample_idx": np.where(good)[0]}
