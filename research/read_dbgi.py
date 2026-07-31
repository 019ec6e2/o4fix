"""Read samples of the 'DJI dbgi' track directly from the MP4 sample tables."""

import struct

SRC = "data/DJI_20260724120009_0008_D.MP4"

CONTAINERS = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"udta", b"edts", b"dinf"}


def find_boxes(f, start, end):
    """Yield (type, payload_start, payload_end) for boxes in [start, end)."""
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
        yield typ, pos + hdr_len, pos + size
        pos += size


def get_track_samples(handler_name: bytes):
    """Return list of (offset, size) for the track whose hdlr contains handler_name."""
    with open(SRC, "rb") as f:
        f.seek(0, 2)
        fsize = f.tell()
        moov = next(s for t, s, e in find_boxes(f, 0, fsize) if t == b"moov")
        moov_t, moov_s, moov_e = next(
            (t, s, e) for t, s, e in find_boxes(f, 0, fsize) if t == b"moov"
        )
        for t, s, e in find_boxes(f, moov_s, moov_e):
            if t != b"trak":
                continue
            mdia = next(((s2, e2) for t2, s2, e2 in find_boxes(f, s, e) if t2 == b"mdia"), None)
            if not mdia:
                continue
            hdlr = next(((s3, e3) for t3, s3, e3 in find_boxes(f, *mdia) if t3 == b"hdlr"), None)
            f.seek(hdlr[0])
            hd = f.read(hdlr[1] - hdlr[0])
            if handler_name not in hd:
                continue
            minf = next((s3, e3) for t3, s3, e3 in find_boxes(f, *mdia) if t3 == b"minf")
            stbl = next((s4, e4) for t4, s4, e4 in find_boxes(f, *minf) if t4 == b"stbl")
            boxes = {t5: (s5, e5) for t5, s5, e5 in find_boxes(f, *stbl)}

            def payload(name):
                s5, e5 = boxes[name]
                f.seek(s5)
                return f.read(e5 - s5)

            # stsz
            stsz = payload(b"stsz")
            _, uniform, count = struct.unpack(">III", stsz[:12])
            if uniform:
                sizes = [uniform] * count
            else:
                sizes = list(struct.unpack(f">{count}I", stsz[12:12 + 4 * count]))

            # chunk offsets
            if b"stco" in boxes:
                stco = payload(b"stco")
                (_, n) = struct.unpack(">II", stco[:8])
                chunk_offsets = list(struct.unpack(f">{n}I", stco[8:8 + 4 * n]))
            else:
                co64 = payload(b"co64")
                (_, n) = struct.unpack(">II", co64[:8])
                chunk_offsets = list(struct.unpack(f">{n}Q", co64[8:8 + 8 * n]))

            # stsc: sample-to-chunk
            stsc = payload(b"stsc")
            (_, n) = struct.unpack(">II", stsc[:8])
            entries = [struct.unpack(">III", stsc[8 + 12 * i:20 + 12 * i]) for i in range(n)]

            samples = []
            si = 0
            for ei, (first_chunk, spc, _sdi) in enumerate(entries):
                last_chunk = entries[ei + 1][0] - 1 if ei + 1 < len(entries) else len(chunk_offsets)
                for ci in range(first_chunk - 1, last_chunk):
                    off = chunk_offsets[ci]
                    for _ in range(spc):
                        if si >= len(sizes):
                            break
                        samples.append((off, sizes[si]))
                        off += sizes[si]
                        si += 1
            return samples
    raise RuntimeError("track not found")


if __name__ == "__main__":
    samples = get_track_samples(b"DJI dbgi")
    print("dbgi samples:", len(samples))
    print("sizes: first 10:", [s for _, s in samples[:10]])
    import collections
    c = collections.Counter(s for _, s in samples)
    print("unique sizes:", sorted(c.items())[:20])
    with open(SRC, "rb") as f:
        off, size = samples[500]
        f.seek(off)
        data = f.read(size)
    print("sample 500 hex head:", data[:64].hex())
