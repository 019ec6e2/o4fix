"""Minimal protobuf wire-format parser with absolute file offsets.

DJI's dvtm_O4P telemetry is protobuf-encoded but the schema is not public.
This parser walks the wire format generically; field meaning is assigned by
the callers (see extract.py) based on reverse-engineered field numbers.

Offsets are tracked so fixed-size payloads (float32[4] quaternions) can be
overwritten in place when patching the MP4.
"""

from __future__ import annotations

import struct
from typing import NamedTuple


class Field(NamedTuple):
    num: int        # field number
    wt: int         # wire type: 0 varint, 1 64-bit, 2 length-delimited, 5 32-bit
    val: object     # int for varint, bytes otherwise
    off: int        # absolute payload offset in the file (-1 for varint)
    ln: int         # payload length in bytes (0 for varint)


def _varint(buf: bytes, i: int) -> tuple[int, int]:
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


def parse(buf: bytes, base: int = 0) -> list[Field] | None:
    """Parse one message level. Returns None if buf is not valid wire format.

    `base` is the absolute file offset of buf[0]; payload offsets in the
    returned fields are absolute file offsets.
    """
    fields = []
    i = 0
    n = len(buf)
    while i < n:
        try:
            key, i = _varint(buf, i)
        except (IndexError, ValueError):
            return None
        num, wt = key >> 3, key & 7
        if num == 0 or num > 10000:
            return None
        if wt == 0:
            try:
                val, i = _varint(buf, i)
            except (IndexError, ValueError):
                return None
            fields.append(Field(num, wt, val, -1, 0))
        elif wt == 1:
            if i + 8 > n:
                return None
            fields.append(Field(num, wt, buf[i:i + 8], base + i, 8))
            i += 8
        elif wt == 2:
            try:
                ln, i = _varint(buf, i)
            except (IndexError, ValueError):
                return None
            if ln < 0 or i + ln > n:
                return None
            fields.append(Field(num, wt, buf[i:i + ln], base + i, ln))
            i += ln
        elif wt == 5:
            if i + 4 > n:
                return None
            fields.append(Field(num, wt, buf[i:i + 4], base + i, 4))
            i += 4
        else:
            return None
    return fields


def first(fields: list[Field] | None, num: int) -> Field | None:
    if not fields:
        return None
    return next((f for f in fields if f.num == num), None)


def all_of(fields: list[Field] | None, num: int) -> list[Field]:
    if not fields:
        return []
    return [f for f in fields if f.num == num]


def sub(field: Field | None) -> list[Field] | None:
    """Parse a length-delimited field as a nested message."""
    if field is None or field.wt != 2:
        return None
    return parse(field.val, field.off)


def f32(field: Field | None) -> float | None:
    if field is None or field.wt != 5:
        return None
    return struct.unpack("<f", field.val)[0]
