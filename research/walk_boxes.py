"""Walk top-level (and some nested) MP4 boxes to find non-standard payloads."""

import struct

SRC = "data/DJI_20260724120009_0008_D.MP4"

CONTAINERS = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"udta", b"edts", b"dinf"}


def walk(f, start, end, depth=0, max_depth=3):
    pos = start
    while pos < end - 8:
        f.seek(pos)
        hdr = f.read(8)
        if len(hdr) < 8:
            break
        size, typ = struct.unpack(">I4s", hdr)
        hdr_len = 8
        if size == 1:
            size = struct.unpack(">Q", f.read(8))[0]
            hdr_len = 16
        elif size == 0:
            size = end - pos
        name = typ.decode("latin1")
        print("  " * depth + f"{name}  size={size:,}  @ {pos:,}")
        if typ in CONTAINERS and depth < max_depth:
            walk(f, pos + hdr_len, pos + size, depth + 1, max_depth)
        pos += size


with open(SRC, "rb") as f:
    f.seek(0, 2)
    fsize = f.tell()
    print(f"file size: {fsize:,}")
    walk(f, 0, fsize)
