"""Reader and writer for the .wscope v1 trace format (see docs/FORMAT.md)."""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

try:  # Python 3.14+
    from compression import zstd as _zstd

    def _compress(b: bytes) -> bytes:
        return _zstd.compress(b, level=10)

    def _decompress(b: bytes) -> bytes:
        return _zstd.decompress(b)

except ImportError:  # pragma: no cover - older Pythons
    import zstandard as _zs

    def _compress(b: bytes) -> bytes:
        return _zs.ZstdCompressor(level=10).compress(b)

    def _decompress(b: bytes) -> bytes:
        return _zs.ZstdDecompressor().decompress(b)


MAGIC = b"WSCOPE\x00\x01"
VERSION = 1
CHUNK_EVENTS = 4096

GLOBAL_LOAD, GLOBAL_STORE, SHARED_LOAD, SHARED_STORE = 0, 1, 2, 3
BRANCH, BARRIER_ARRIVE, BARRIER_RELEASE, EXIT = 4, 5, 6, 7
EVENT_NAMES = [
    "GLOBAL_LOAD", "GLOBAL_STORE", "SHARED_LOAD", "SHARED_STORE",
    "BRANCH", "BARRIER_ARRIVE", "BARRIER_RELEASE", "EXIT",
]

EVENT_DTYPE = np.dtype(
    [
        ("seq", "<u4"),
        ("sm", "<u2"),
        ("warp", "<u2"),
        ("instr", "<u4"),
        ("type", "u1"),
        ("degree", "u1"),
        ("sectors", "u1"),
        ("segments", "u1"),
        ("mask", "<u4"),
        ("cta", "<u4"),
        ("base", "<u8"),
        ("offsets", "<i4", (32,)),
    ]
)
assert EVENT_DTYPE.itemsize == 160


@dataclass
class Trace:
    header: dict
    events: np.ndarray = field(repr=False)

    @property
    def instrs(self) -> list[dict]:
        return self.header["instrs"]

    def lane_addresses(self, idx: int) -> np.ndarray:
        e = self.events[idx]
        return np.int64(e["base"]) + e["offsets"].astype(np.int64)


def empty_events(n: int) -> np.ndarray:
    return np.zeros(n, dtype=EVENT_DTYPE)


def write(path: str | Path, header: dict, events: np.ndarray, chunk_events: int = CHUNK_EVENTS) -> int:
    """Write a trace. Returns the number of bytes written."""
    if events.dtype != EVENT_DTYPE:
        raise TypeError("events must use EVENT_DTYPE")
    chunks, blobs, offset = [], [], 0
    for start in range(0, len(events), chunk_events):
        part = events[start : start + chunk_events]
        blob = _compress(part.tobytes())
        chunks.append({"offset": offset, "csize": len(blob), "count": int(len(part)), "seq0": int(part["seq"][0])})
        blobs.append(blob)
        offset += len(blob)
    hdr = dict(header, version=VERSION, record_size=EVENT_DTYPE.itemsize, chunks=chunks, event_count=int(len(events)))
    hbytes = json.dumps(hdr, separators=(",", ":")).encode()
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<I", len(hbytes)))
        f.write(hbytes)
        for b in blobs:
            f.write(b)
    return 12 + len(hbytes) + offset


def read_header(path: str | Path) -> tuple[dict, int]:
    with open(path, "rb") as f:
        if f.read(8) != MAGIC:
            raise ValueError(f"{path}: not a .wscope file")
        (n,) = struct.unpack("<I", f.read(4))
        return json.loads(f.read(n)), 12 + n


def read(path: str | Path) -> Trace:
    header, data_start = read_header(path)
    raw = Path(path).read_bytes()[data_start:]
    parts = [
        np.frombuffer(_decompress(raw[c["offset"] : c["offset"] + c["csize"]]), dtype=EVENT_DTYPE)
        for c in header["chunks"]
    ]
    events = np.concatenate(parts) if parts else empty_events(0)
    return Trace(header, events.copy())
