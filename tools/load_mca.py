"""Pure-Python Minecraft 26.3 Anvil (.mca) Region Loader -> GPU BaseWorldPool.

Parses zlib-compressed NBT chunks (1.18+ / 26.3 paletted block_states) using
only the Python standard library and maps every block name to its exact
Minecraft 26.3 uint16 BlockId from tools/mc263_dump.json.
"""

from __future__ import annotations

import ctypes
import gzip
import json
import struct
import zlib
from pathlib import Path
from typing import Any


class _NBTReader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0

    def u8(self) -> int:
        v = self.data[self.pos]
        self.pos += 1
        return v

    def i8(self) -> int:
        v = struct.unpack_from(">b", self.data, self.pos)[0]
        self.pos += 1
        return v

    def i16(self) -> int:
        v = struct.unpack_from(">h", self.data, self.pos)[0]
        self.pos += 2
        return v

    def i32(self) -> int:
        v = struct.unpack_from(">i", self.data, self.pos)[0]
        self.pos += 4
        return v

    def i64(self) -> int:
        v = struct.unpack_from(">q", self.data, self.pos)[0]
        self.pos += 8
        return v

    def f32(self) -> float:
        v = struct.unpack_from(">f", self.data, self.pos)[0]
        self.pos += 4
        return v

    def f64(self) -> float:
        v = struct.unpack_from(">d", self.data, self.pos)[0]
        self.pos += 8
        return v

    def string(self) -> str:
        n = struct.unpack_from(">H", self.data, self.pos)[0]
        self.pos += 2
        s = self.data[self.pos : self.pos + n].decode("utf-8", errors="replace")
        self.pos += n
        return s

    def payload(self, tag: int) -> Any:
        if tag == 1:
            return self.i8()
        if tag == 2:
            return self.i16()
        if tag == 3:
            return self.i32()
        if tag == 4:
            return self.i64()
        if tag == 5:
            return self.f32()
        if tag == 6:
            return self.f64()
        if tag == 7:
            n = self.i32()
            b = self.data[self.pos : self.pos + n]
            self.pos += n
            return b
        if tag == 8:
            return self.string()
        if tag == 9:
            elem_tag = self.u8()
            n = self.i32()
            return [self.payload(elem_tag) for _ in range(n)]
        if tag == 10:
            out = {}
            while True:
                t = self.u8()
                if t == 0:
                    break
                name = self.string()
                out[name] = self.payload(t)
            return out
        if tag == 11:
            n = self.i32()
            vals = struct.unpack_from(f">{n}i", self.data, self.pos)
            self.pos += 4 * n
            return list(vals)
        if tag == 12:
            n = self.i32()
            vals = struct.unpack_from(f">{n}Q", self.data, self.pos)
            self.pos += 8 * n
            return list(vals)
        raise ValueError(f"Unknown NBT tag {tag}")

    def read_root(self) -> dict[str, Any]:
        tag = self.u8()
        if tag != 10:
            raise ValueError("Root NBT tag is not Compound")
        _ = self.string()
        return self.payload(10)


def load_block_name_map() -> dict[str, int]:
    dump = Path(__file__).resolve().parent / "mc263_dump.json"
    data = json.loads(dump.read_text(encoding="utf-8"))
    return {b["name"]: int(b["id"]) for b in data["blocks"]}


def read_mca_region_slice(
    mca_path: Path,
    size_x: int = 64,
    size_y: int = 96,
    size_z: int = 64,
    mc_y_offset: int = -16,
    chunk_x0: int = 0,
    chunk_z0: int = 0,
):
    """Extract a (size_x, size_y, size_z) uint16 voxel slice from a Minecraft .mca region file."""
    name_to_id = load_block_name_map()
    raw = mca_path.read_bytes()
    out = (ctypes.c_uint16 * (size_x * size_y * size_z))()

    chunks_x = (size_x + 15) // 16
    chunks_z = (size_z + 15) // 16

    for cz_rel in range(chunks_z):
        for cx_rel in range(chunks_x):
            cx = (chunk_x0 + cx_rel) & 31
            cz = (chunk_z0 + cz_rel) & 31
            hdr_off = 4 * (cx + cz * 32)
            loc = struct.unpack_from(">I", raw, hdr_off)[0]
            sector_off = (loc >> 8) * 4096
            sector_cnt = loc & 0xFF
            if sector_off == 0 or sector_cnt == 0 or sector_off + 5 > len(raw):
                continue

            length = struct.unpack_from(">I", raw, sector_off)[0]
            ctype = raw[sector_off + 4]
            payload = raw[sector_off + 5 : sector_off + 4 + length]
            if ctype == 1:
                nbt_bytes = gzip.decompress(payload)
            elif ctype == 2:
                nbt_bytes = zlib.decompress(payload)
            else:
                continue

            chunk = _NBTReader(nbt_bytes).read_root()
            for sec in chunk.get("sections", []):
                sec_y = int(sec.get("Y", 0)) * 16
                bs = sec.get("block_states")
                if not bs:
                    continue
                palette = bs.get("palette", [])
                if not palette:
                    continue
                pal_ids = [name_to_id.get(p.get("Name") or p.get("id") or "minecraft:air", 0) for p in palette]
                packed = bs.get("data", [])

                bits = max(4, (len(pal_ids) - 1).bit_length()) if len(pal_ids) > 1 else 0
                per_long = 64 // bits if bits > 0 else 4096
                mask = (1 << bits) - 1

                for ly in range(16):
                    wy = (sec_y + ly) - mc_y_offset
                    if wy < 0 or wy >= size_y:
                        continue
                    for lz in range(16):
                        wz = cz_rel * 16 + lz
                        if wz >= size_z:
                            continue
                        for lx in range(16):
                            wx = cx_rel * 16 + lx
                            if wx >= size_x:
                                continue
                            if bits == 0 or not packed:
                                bid = pal_ids[0]
                            else:
                                idx = (ly * 16 + lz) * 16 + lx
                                li = idx // per_long
                                bi = (idx % per_long) * bits
                                pidx = (packed[li] >> bi) & mask if li < len(packed) else 0
                                bid = pal_ids[pidx] if pidx < len(pal_ids) else 0
                            out[(wy * size_z + wz) * size_x + wx] = bid
    return out


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python tools/load_mca.py <path/to/r.0.0.mca>")
        sys.exit(0)
    buf = read_mca_region_slice(Path(sys.argv[1]))
    nonzero = sum(1 for v in buf if v != 0)
    print(f"Loaded .mca slice: {len(buf)} voxels ({nonzero} non-air blocks)")
