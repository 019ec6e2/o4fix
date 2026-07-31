"""Dump raw djmd packets from the DJI MP4 and explore protobuf structure."""

import json
import struct
import subprocess
import sys

SRC = "data/DJI_20260724120009_0008_D.MP4"


def get_packets():
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "1", "-show_packets",
         "-show_entries", "packet=pos,size,pts_time", "-of", "json", SRC],
        capture_output=True, text=True, check=True,
    )
    pkts = json.loads(out.stdout)["packets"]
    return [(int(p["pos"]), int(p["size"]), float(p["pts_time"])) for p in pkts]


def read_packet(f, pos, size):
    f.seek(pos)
    return f.read(size)


def parse_varint(buf, i):
    val = 0
    shift = 0
    while True:
        b = buf[i]
        val |= (b & 0x7F) << shift
        i += 1
        if not (b & 0x80):
            return val, i
        shift += 7
        if shift > 70:
            raise ValueError("varint too long")


def try_parse_message(buf):
    """Parse protobuf wire format; return list of (field, wiretype, value) or None."""
    fields = []
    i = 0
    n = len(buf)
    while i < n:
        try:
            key, i = parse_varint(buf, i)
        except (IndexError, ValueError):
            return None
        field, wt = key >> 3, key & 7
        if field == 0 or field > 10000:
            return None
        if wt == 0:
            try:
                val, i = parse_varint(buf, i)
            except (IndexError, ValueError):
                return None
        elif wt == 1:
            if i + 8 > n:
                return None
            val = buf[i:i + 8]
            i += 8
        elif wt == 2:
            try:
                ln, i = parse_varint(buf, i)
            except (IndexError, ValueError):
                return None
            if ln < 0 or i + ln > n:
                return None
            val = buf[i:i + ln]
            i += ln
        elif wt == 5:
            if i + 4 > n:
                return None
            val = buf[i:i + 4]
            i += 4
        else:
            return None
        fields.append((field, wt, val))
    return fields


def describe(buf, depth=0, max_depth=8):
    """Recursively describe a protobuf message."""
    fields = try_parse_message(buf)
    if fields is None:
        return None
    out = []
    for field, wt, val in fields:
        ind = "  " * depth
        if wt == 0:
            out.append(f"{ind}{field}: varint = {val}")
        elif wt == 1:
            d, = struct.unpack("<d", val)
            u, = struct.unpack("<Q", val)
            out.append(f"{ind}{field}: 64bit = double:{d:.6g} u64:{u}")
        elif wt == 5:
            fl, = struct.unpack("<f", val)
            u, = struct.unpack("<I", val)
            out.append(f"{ind}{field}: 32bit = float:{fl:.6g} u32:{u}")
        elif wt == 2:
            sub = describe(val, depth + 1, max_depth) if depth < max_depth and len(val) > 0 else None
            if sub is not None:
                out.append(f"{ind}{field}: msg ({len(val)} bytes) {{")
                out.extend(sub)
                out.append(f"{ind}}}")
            else:
                try:
                    s = val.decode("utf-8")
                    printable = all(31 < ord(c) < 127 for c in s)
                except UnicodeDecodeError:
                    printable = False
                if printable and len(val) > 0:
                    out.append(f"{ind}{field}: str = {s!r}")
                else:
                    out.append(f"{ind}{field}: bytes[{len(val)}] = {val[:24].hex()}...")
    return out


if __name__ == "__main__":
    idx = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    pkts = get_packets()
    print(f"total packets: {len(pkts)}")
    with open(SRC, "rb") as f:
        pos, size, pts = pkts[idx]
        buf = read_packet(f, pos, size)
    print(f"packet {idx}: pts={pts:.4f}s size={size}")
    desc = describe(buf)
    print("\n".join(desc) if desc else "FAILED TO PARSE AS PROTOBUF")
