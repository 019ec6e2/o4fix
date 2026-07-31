"""o4fix command-line interface."""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

from . import __version__, extract, gcsv, mp4, repair
from .patch import patch_dense, patch_sparse

DJMD = b"DJI meta"
DBGI = b"DJI dbgi"


def log(msg: str = "") -> None:
    print(msg)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="o4fix",
        description="Repair gyro/attitude artifacts (jitters, stumbles) in "
                    "DJI O4 Pro MP4 footage. Writes a patched copy of the MP4 "
                    "with cleaned attitude telemetry; video bits are untouched.")
    ap.add_argument("input", help="DJI O4 Pro .MP4 file")
    ap.add_argument("-o", "--output",
                    help="output MP4 path (default: <input>_FIXED.MP4)")
    ap.add_argument("--gcsv", metavar="PATH",
                    help="also write a Gyroflow gcsv log of the repaired gyro")
    ap.add_argument("--analyze", action="store_true",
                    help="analyze and report artifacts only, write nothing")
    ap.add_argument("--version", action="version", version=f"o4fix {__version__}")
    args = ap.parse_args(argv)

    src = args.input
    if not os.path.isfile(src):
        ap.error(f"no such file: {src}")

    with open(src, "rb") as f:
        djmd = mp4.track_samples(f, DJMD)
        dbgi = mp4.track_samples(f, DBGI)
        if not djmd:
            log("error: no 'DJI meta' track found - not an O4 telemetry MP4?")
            return 2

        info = extract.read_clip_info(f, djmd)
        log(f"{os.path.basename(src)}: {info.product} ({info.proto_name})")
        log(f"  video: {info.width}x{info.height} @ {info.fps:.2f} fps, "
            f"EIS {'on' if info.eis_on else 'off'}, focal {info.focal_px:.1f} px"
            + (f", IMU {info.imu_rate:.0f} Hz" if info.imu_rate else ""))
        px_per_deg = (info.focal_px or 600.0) * np.pi / 180.0

        dense = extract.extract_dense(f, djmd)
        sparse = None if dense else extract.extract_sparse(f, dbgi or [])

    out = args.output or os.path.splitext(src)[0] + "_FIXED" + os.path.splitext(src)[1]

    if dense:
        t, q = dense["t"], dense["q"]
        rate = 1.0 / np.median(np.diff(t))
        log(f"  attitude: high-rate stream in djmd, {len(q)} samples @ {rate:.0f} Hz"
            f"{' (deduplicated 2x)' if dense['dup'] else ''}")
        log()
        repair.census_dense(t, q, px_per_deg, log)
        if args.analyze:
            return 0
        log()
        log("repairing (robust increment filter + re-integration)...")
        qf, _mask = repair.repair_dense(t, q, log)
        log()
        log(f"writing {out} ...")
        patch_dense(src, out, djmd, dbgi or [], q, qf, dense["nq"], dense["dup"], log)
        if args.gcsv:
            gcsv.write_gcsv(args.gcsv, t, qf, "o4fix_" + os.path.basename(src))
            log(f"wrote {args.gcsv}")
        return 0

    if sparse:
        ts, q = sparse["ts"], sparse["q"]
        rate = 1.0 / np.median(np.diff(ts))
        log(f"  attitude: per-frame quats in dbgi, {len(q)} samples @ {rate:.1f} Hz")
        log()
        rows = repair.census_sparse(ts, q, px_per_deg, log)
        for tt, dur, pk, px in sorted(rows, key=lambda r: -r[3])[:15]:
            log(f"  t={tt:8.3f}s  dur={dur:5.0f}ms  lag={px:6.2f}px")
        if args.analyze:
            return 0
        log()
        log("repairing (rotation-spline inpainting with validation)...")
        qf, _corr = repair.repair_sparse(ts, q, px_per_deg, log)
        log()
        log(f"writing {out} ...")
        patch_sparse(src, out, dbgi, sparse["sample_idx"], q, qf, log)
        if args.gcsv:
            gcsv.write_gcsv(args.gcsv, ts, qf, "o4fix_" + os.path.basename(src))
            log(f"wrote {args.gcsv}")
        return 0

    log("error: found no attitude stream in this file "
        "(neither high-rate djmd nor per-frame dbgi quaternions)")
    return 2


if __name__ == "__main__":
    sys.exit(main())
