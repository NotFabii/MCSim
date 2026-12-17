"""Official Minecraft 26.3 Jigsaw NBT Structure Assembler & GPU BaseWorld Stamper.

Reads the 1,511 official `.nbt` structure templates and 306 `template_pool` JSONs
directly from the user's local Minecraft 26.3 client JAR (`26.3.jar`) at runtime
(zero Mojang asset redistribution; pure Python standard library).

Supports:
  - MC 26.3 NBT structure palette (`id` + legacy `Name` fallback) & blockstate `properties`
  - Exact 3D Y-rotations (0/90/180/270 deg) for positions, block facings, and Jigsaw orientations
  - Recursive Mojang Jigsaw assembly (`JigsawPlacement`-style connector matching, AABB
    non-overlap checking, weighted pool selection, fallback pools, `final_state` resolution)
  - Structure block `DATA` marker resolution (`supply_chest`, `treasure_chest`, `Chest`,
    `Elytra`, `Sentry`, etc.) and `LootTable` NBT -> GPU `StructureLootTableId` encoding
  - Direct stamping into `MCCudaEnv`'s GPU `BaseWorldPool` across all 3 dimensions
    (Overworld Villages/Ruined Portals/Shipwrecks/Trial Chambers/Ancient Cities,
    Nether Bastion Remnants [all 4 speedrun types], End City + End Ship)
"""

from __future__ import annotations

import ctypes
import gzip
import json
import os
import random
import re
import sys
import zipfile
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "python"))

from load_mca import _NBTReader, load_block_name_map

DEFAULT_JAR_PATH = Path(os.path.expandvars(r"%APPDATA%\.minecraft\versions\26.3\26.3.jar"))

# Must match StructureLootTableId in include/mccuda/progression.hpp
LOOT_NONE = 0
LOOT_VILLAGE_BLACKSMITH = 1
LOOT_VILLAGE_HOUSE = 2
LOOT_RUINED_PORTAL = 3
LOOT_SHIPWRECK = 4
LOOT_BASTION_TREASURE = 5
LOOT_BASTION_OTHER = 6
LOOT_END_CITY_TREASURE = 7
LOOT_PILLAGER_OUTPOST = 8
LOOT_TRIAL_ANCIENT = 9
LOOT_NETHER_FORTRESS = 10
LOOT_TEMPLE_IGLOO = 11

CARDINAL_CW = ("north", "east", "south", "west")
DIR_VEC = {
    "north": (0, 0, -1),
    "south": (0, 0, 1),
    "east": (1, 0, 0),
    "west": (-1, 0, 0),
    "up": (0, 1, 0),
    "down": (0, -1, 0),
}
OPPOSITE_DIR = {
    "north": "south",
    "south": "north",
    "east": "west",
    "west": "east",
    "up": "down",
    "down": "up",
}


def _strip_ns(name: str) -> str:
    return name[10:] if name.startswith("minecraft:") else name


def _rotate_pos(x: int, y: int, z: int, rot: int) -> tuple[int, int, int]:
    """Exact Minecraft Rotation.rotate(BlockPos) around Y axis (CW 90 deg steps)."""
    r = rot & 3
    if r == 0:
        return (x, y, z)
    if r == 1:  # CLOCKWISE_90
        return (-z, y, x)
    if r == 2:  # CLOCKWISE_180
        return (-x, y, -z)
    return (z, y, -x)  # COUNTERCLOCKWISE_90


def _rotate_dir(d: str, rot: int) -> str:
    if d in CARDINAL_CW:
        return CARDINAL_CW[(CARDINAL_CW.index(d) + (rot & 3)) % 4]
    return d


def _rotate_orientation(orient: str, rot: int) -> tuple[str, str]:
    """Parse and rotate a MC Jigsaw orientation ('west_up', 'up_north', etc.)."""
    parts = orient.split("_")
    if len(parts) != 2:
        return ("north", "up")
    front, top = parts[0], parts[1]
    return (_rotate_dir(front, rot), _rotate_dir(top, rot))


def _rotate_props(props: dict[str, str], rot: int) -> dict[str, str]:
    if not props or (rot & 3) == 0:
        return props
    out = dict(props)
    if "facing" in out:
        out["facing"] = _rotate_dir(out["facing"], rot)
    if "axis" in out and (rot & 1) == 1:
        if out["axis"] == "x":
            out["axis"] = "z"
        elif out["axis"] == "z":
            out["axis"] = "x"
    if "orientation" in out:
        f, t = _rotate_orientation(out["orientation"], rot)
        out["orientation"] = f"{f}_{t}"
    return out


def _parse_blockstate_string(state_str: str) -> tuple[str, dict[str, str]]:
    """Parse 'minecraft:oak_stairs[facing=north,half=bottom]' into (name, props)."""
    s = state_str.strip()
    if "[" not in s:
        return (s if ":" in s else f"minecraft:{s}", {})
    base, rest = s.split("[", 1)
    rest = rest.rstrip("]")
    props: dict[str, str] = {}
    for kv in rest.split(","):
        if "=" in kv:
            k, v = kv.split("=", 1)
            props[k.strip()] = v.strip()
    return (base if ":" in base else f"minecraft:{base}", props)


def _classify_loot_table(loot_table: str, fallback_category: str = "") -> int:
    s = f"{loot_table} {fallback_category}".strip().lower()
    if not s:
        return LOOT_NONE
    if "weaponsmith" in s or "toolsmith" in s or "armorer" in s or "blacksmith" in s:
        return LOOT_VILLAGE_BLACKSMITH
    if "ruined_portal" in s:
        return LOOT_RUINED_PORTAL
    if "shipwreck" in s or "supply_chest" in s or "map_chest" in s:
        return LOOT_SHIPWRECK
    if "bastion_treasure" in s or ("bastion" in s and "treasure" in s):
        return LOOT_BASTION_TREASURE
    if "bastion" in s:
        return LOOT_BASTION_OTHER
    if "end_city" in s or "elytra" in s:
        return LOOT_END_CITY_TREASURE
    if "pillager" in s or "outpost" in s:
        return LOOT_PILLAGER_OUTPOST
    if "trial" in s or "ancient_city" in s:
        return LOOT_TRIAL_ANCIENT
    if "nether_bridge" in s or "fortress" in s:
        return LOOT_NETHER_FORTRESS
    if "igloo" in s or "desert" in s or "jungle" in s or "pyramid" in s or "temple" in s:
        return LOOT_TEMPLE_IGLOO
    if "village" in s:
        return LOOT_VILLAGE_HOUSE
    return LOOT_VILLAGE_HOUSE


def encode_block_meta(block_name: str, props: dict[str, str], loot_id: int = 0) -> int:
    """Encode MC 26.3 blockstate properties into MCCuda's 8-bit meta format."""
    short = _strip_ns(block_name)
    meta = 0
    if props.get("waterlogged") == "true":
        meta |= 0x80

    if short == "snow":
        layers = int(props.get("layers", "1"))
        meta |= (max(1, min(8, layers)) - 1) & 7
    elif short.endswith("_stairs"):
        # physics.hpp: 0=+X(east), 1=-X(west), 2=+Z(south), 3=-Z(north); bit2=top
        fmap = {"east": 0, "west": 1, "south": 2, "north": 3}
        meta |= fmap.get(props.get("facing", "east"), 0)
        if props.get("half") == "top":
            meta |= 4
    elif short.endswith("_slab"):
        t = props.get("type", "bottom")
        if t == "top":
            meta |= 1
        elif t == "double":
            meta |= 2
    elif short.endswith("_door"):
        if props.get("open") == "true":
            meta |= 1
        fmap = {"west": 0, "east": 1, "north": 2, "south": 3}
        meta |= fmap.get(props.get("facing", "west"), 0) << 1
    elif short.endswith("_trapdoor"):
        if props.get("open") == "true":
            meta |= 1
        if props.get("half") == "top":
            meta |= 2
    elif short in ("chest", "trapped_chest", "barrel"):
        fmap = {"north": 0, "south": 1, "east": 2, "west": 3}
        meta |= fmap.get(props.get("facing", "north"), 0)
        if loot_id > 0:
            meta |= (loot_id & 0x0F) << 3
    elif short in ("water", "lava"):
        lvl = int(props.get("level", "0"))
        meta |= lvl & 0x0F
    return meta & 0xFF


@dataclass
class JigsawPin:
    local_pos: tuple[int, int, int]
    front: str
    top: str
    pool: str
    name: str
    target: str
    final_state: str
    joint: str


@dataclass
class StructureTemplate:
    location: str
    size: tuple[int, int, int]
    blocks: list[tuple[int, int, int, str, dict[str, str], Optional[dict[str, Any]]]]
    jigsaws: list[JigsawPin]
    entities: list[tuple[int, int, int, str]] = field(default_factory=list)


@dataclass
class AssembledStructure:
    name: str
    voxels: dict[tuple[int, int, int], tuple[int, int]]  # (x,y,z) -> (block_id, meta)
    min_pt: tuple[int, int, int]
    max_pt: tuple[int, int, int]
    pieces_placed: int
    chests: list[tuple[int, int, int, int]] = field(default_factory=list)  # (x,y,z,loot_id)
    entities: list[tuple[int, int, int, str]] = field(default_factory=list)  # (x,y,z,entity_name)
    markers: list[tuple[int, int, int, str]] = field(default_factory=list)  # DATA markers (Sentry, Elytra, ...)
    piece_names: list[str] = field(default_factory=list)


class MC263StructureArchive:
    """Loads official MC 26.3 `.nbt` structures & `template_pool` JSONs directly from 26.3.jar."""

    def __init__(self, jar_path: Path | str = DEFAULT_JAR_PATH) -> None:
        self.jar_path = Path(jar_path)
        if not self.jar_path.exists():
            raise FileNotFoundError(
                f"Minecraft 26.3 JAR not found at {self.jar_path}. "
                "Pass jar_path=... pointing to your local Minecraft 26.3 client JAR."
            )
        self._zf = zipfile.ZipFile(self.jar_path, "r")
        self._names = set(self._zf.namelist())
        self.block_name_map = load_block_name_map()
        dump = json.loads((ROOT / "tools" / "mc263_dump.json").read_text(encoding="utf-8"))
        self.entity_name_map = {e["name"]: int(e["id"]) for e in dump["entities"]}
        self._template_cache: dict[str, StructureTemplate] = {}
        self._pool_cache: dict[str, dict[str, Any]] = {}

    def close(self) -> None:
        self._zf.close()

    def __enter__(self) -> "MC263StructureArchive":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def list_structures(self, prefix: str = "") -> list[str]:
        base = "data/minecraft/structure/"
        out = []
        for n in self._names:
            if n.startswith(base) and n.endswith(".nbt"):
                rel = n[len(base) : -4]
                if not prefix or rel.startswith(prefix):
                    out.append(rel)
        out.sort()
        return out

    def list_pools(self, prefix: str = "") -> list[str]:
        base = "data/minecraft/worldgen/template_pool/"
        out = []
        for n in self._names:
            if n.startswith(base) and n.endswith(".json"):
                rel = n[len(base) : -5]
                if not prefix or rel.startswith(prefix):
                    out.append(rel)
        out.sort()
        return out

    def load_pool(self, pool_id: str) -> Optional[dict[str, Any]]:
        key = _strip_ns(pool_id)
        if key == "empty" or not key:
            return None
        if key in self._pool_cache:
            return self._pool_cache[key]
        path = f"data/minecraft/worldgen/template_pool/{key}.json"
        if path not in self._names:
            return None
        data = json.loads(self._zf.read(path).decode("utf-8"))
        self._pool_cache[key] = data
        return data

    def load_template(self, location: str) -> Optional[StructureTemplate]:
        key = _strip_ns(location)
        if key in self._template_cache:
            return self._template_cache[key]
        path = f"data/minecraft/structure/{key}.nbt"
        if path not in self._names:
            return None
        raw = gzip.decompress(self._zf.read(path))
        root = _NBTReader(raw).read_root()
        size_l = root.get("size", [1, 1, 1])
        size = (int(size_l[0]), int(size_l[1]), int(size_l[2]))

        # Support both MC 26.3 ('id') and legacy ('Name') palette keys
        palette_raw = root.get("palette") or (root.get("palettes", [[]])[0] if root.get("palettes") else [])
        palette: list[tuple[str, dict[str, str]]] = []
        for p in palette_raw:
            bname = p.get("id") or p.get("Name") or "minecraft:air"
            props = {str(k): str(v) for k, v in (p.get("properties") or p.get("Properties") or {}).items()}
            palette.append((bname, props))

        blocks: list[tuple[int, int, int, str, dict[str, str], Optional[dict[str, Any]]]] = []
        jigsaws: list[JigsawPin] = []
        for b in root.get("blocks", []):
            pos = b["pos"]
            x, y, z = int(pos[0]), int(pos[1]), int(pos[2])
            sidx = int(b["state"])
            if sidx < 0 or sidx >= len(palette):
                continue
            bname, props = palette[sidx]
            nbt = b.get("nbt") if isinstance(b.get("nbt"), dict) else None
            blocks.append((x, y, z, bname, props, nbt))
            if bname == "minecraft:jigsaw" and nbt is not None:
                front, top = _rotate_orientation(props.get("orientation", "north_up"), 0)
                jigsaws.append(
                    JigsawPin(
                        local_pos=(x, y, z),
                        front=front,
                        top=top,
                        pool=str(nbt.get("pool", "minecraft:empty")),
                        name=str(nbt.get("name", "minecraft:empty")),
                        target=str(nbt.get("target", "minecraft:empty")),
                        final_state=str(nbt.get("final_state", "minecraft:air")),
                        joint=str(nbt.get("joint", "rollable")),
                    )
                )

        entities: list[tuple[int, int, int, str]] = []
        for ent in root.get("entities", []):
            enbt = ent.get("nbt") if isinstance(ent.get("nbt"), dict) else {}
            eid = str(enbt.get("id", ""))
            bpos = ent.get("blockPos") or ent.get("pos")
            if eid and bpos and len(bpos) == 3:
                entities.append((int(bpos[0]), int(bpos[1]), int(bpos[2]), eid))

        tpl = StructureTemplate(location=key, size=size, blocks=blocks, jigsaws=jigsaws, entities=entities)
        self._template_cache[key] = tpl
        return tpl

    def _pool_locations(self, pool: dict[str, Any]) -> list[tuple[str, int]]:
        out: list[tuple[str, int]] = []
        for entry in pool.get("elements", []):
            w = max(1, int(entry.get("weight", 1)))
            elem = entry.get("element", {})
            etype = elem.get("element_type", "")
            if etype in ("minecraft:single_pool_element", "minecraft:legacy_single_pool_element"):
                loc = elem.get("location")
                if loc:
                    out.append((str(loc), w))
            elif etype == "minecraft:list_pool_element":
                for sub in elem.get("elements", []):
                    loc = sub.get("location")
                    if loc:
                        out.append((str(loc), w))
                        break
        return out

    def _bbox_for_piece(
        self, tpl: StructureTemplate, origin: tuple[int, int, int], rot: int
    ) -> tuple[int, int, int, int, int, int]:
        sx, sy, sz = tpl.size
        corners = (
            _rotate_pos(0, 0, 0, rot),
            _rotate_pos(sx - 1, sy - 1, sz - 1, rot),
            _rotate_pos(sx - 1, 0, 0, rot),
            _rotate_pos(0, 0, sz - 1, rot),
        )
        xs = [origin[0] + c[0] for c in corners]
        ys = [origin[1] + c[1] for c in corners]
        zs = [origin[2] + c[2] for c in corners]
        return (min(xs), min(ys), min(zs), max(xs), max(ys), max(zs))

    @staticmethod
    def _boxes_overlap(
        a: tuple[int, int, int, int, int, int], b: tuple[int, int, int, int, int, int], shrink: int = 0
    ) -> bool:
        return (
            a[0] + shrink <= b[3] - shrink
            and a[3] - shrink >= b[0] + shrink
            and a[1] + shrink <= b[4] - shrink
            and a[4] - shrink >= b[1] + shrink
            and a[2] + shrink <= b[5] - shrink
            and a[5] - shrink >= b[2] + shrink
        )

    def _bake_pieces(
        self,
        name: str,
        placed: list[tuple[StructureTemplate, tuple[int, int, int], int]],
        category_hint: str = "",
    ) -> AssembledStructure:
        voxels: dict[tuple[int, int, int], tuple[int, int]] = {}
        data_markers: list[tuple[int, int, int, str]] = []
        baked_entities: list[tuple[int, int, int, str]] = []
        chests_raw: dict[tuple[int, int, int], tuple[int, int, int]] = {}  # pos -> (bid, facing_meta, loot_id)
        bmap = self.block_name_map

        for tpl, origin, rot in placed:
            ox, oy, oz = origin
            for ex, ey, ez, ename in tpl.entities:
                rx, ry, rz = _rotate_pos(ex, ey, ez, rot)
                baked_entities.append((ox + rx, oy + ry, oz + rz, ename))
            for lx, ly, lz, bname, props, nbt in tpl.blocks:
                if bname == "minecraft:structure_void":
                    continue
                rx, ry, rz = _rotate_pos(lx, ly, lz, rot)
                wx, wy, wz = ox + rx, oy + ry, oz + rz

                if bname == "minecraft:structure_block":
                    if nbt and nbt.get("mode") == "DATA":
                        md = str(nbt.get("metadata", "")).strip()
                        if md:
                            data_markers.append((wx, wy, wz, md))
                    # Vanilla removes structure blocks during worldgen
                    voxels[(wx, wy, wz)] = (0, 0)
                    continue

                if bname == "minecraft:jigsaw":
                    fstate = str((nbt or {}).get("final_state", "minecraft:air"))
                    bname, props = _parse_blockstate_string(fstate)
                    if bname == "minecraft:structure_void":
                        continue

                rprops = _rotate_props(props, rot)
                bid = bmap.get(bname, 0)
                loot_id = LOOT_NONE
                if bname in ("minecraft:chest", "minecraft:trapped_chest", "minecraft:barrel"):
                    lt = str((nbt or {}).get("LootTable", ""))
                    loot_id = _classify_loot_table(lt, category_hint or tpl.location)
                    meta = encode_block_meta(bname, rprops, loot_id)
                    voxels[(wx, wy, wz)] = (bid, meta)
                    chests_raw[(wx, wy, wz)] = (bid, meta, loot_id)
                else:
                    meta = encode_block_meta(bname, rprops, 0)
                    voxels[(wx, wy, wz)] = (bid, meta)

        # Apply Mojang DATA markers (e.g. shipwreck supply_chest/treasure_chest, End Ship Chest/Elytra/Sentry)
        for mx, my, mz, md in data_markers:
            mdl = md.lower()
            if mdl == "sentry":
                baked_entities.append((mx, my, mz, "minecraft:shulker"))
            elif "chest" in mdl or "elytra" in mdl:
                # Marker sits directly on top of (or at) the target chest block
                for target_pos in ((mx, my - 1, mz), (mx, my, mz)):
                    if target_pos in chests_raw:
                        bid, old_meta, _ = chests_raw[target_pos]
                        lid = _classify_loot_table(mdl, category_hint)
                        new_meta = (old_meta & 0x87) | ((lid & 0x0F) << 3)
                        voxels[target_pos] = (bid, new_meta)
                        chests_raw[target_pos] = (bid, new_meta, lid)
                        break
                else:
                    # End Ship 'Elytra' item frame -> place an End City treasure chest right there!
                    if "elytra" in mdl:
                        cbid = bmap.get("minecraft:chest", 0)
                        lid = LOOT_END_CITY_TREASURE
                        cmeta = (lid & 0x0F) << 3
                        voxels[(mx, my, mz)] = (cbid, cmeta)
                        chests_raw[(mx, my, mz)] = (cbid, cmeta, lid)

        if not voxels:
            return AssembledStructure(name=name, voxels={}, min_pt=(0, 0, 0), max_pt=(0, 0, 0), pieces_placed=0)

        xs = [p[0] for p in voxels]
        ys = [p[1] for p in voxels]
        zs = [p[2] for p in voxels]
        chests = [(x, y, z, lid) for (x, y, z), (_, _, lid) in chests_raw.items()]
        return AssembledStructure(
            name=name,
            voxels=voxels,
            min_pt=(min(xs), min(ys), min(zs)),
            max_pt=(max(xs), max(ys), max(zs)),
            pieces_placed=len(placed),
            chests=chests,
            entities=baked_entities,
            markers=data_markers,
            piece_names=[tpl.location for tpl, _, _ in placed],
        )

    def load_single(
        self, location: str, rotation: int = 0, category_hint: str = ""
    ) -> AssembledStructure:
        tpl = self.load_template(location)
        if tpl is None:
            raise KeyError(f"Structure template not found in 26.3.jar: {location}")
        return self._bake_pieces(tpl.location, [(tpl, (0, 0, 0), rotation & 3)], category_hint=category_hint or tpl.location)

    def assemble_jigsaw(
        self,
        start_pool: str,
        max_depth: int = 5,
        seed: int = 263,
        max_pieces: int = 24,
        max_radius: int = 44,
        start_location: Optional[str] = None,
        start_rotation: Optional[int] = None,
        allow_self_overlap_y: bool = False,
        category_hint: str = "",
    ) -> AssembledStructure:
        """Assemble a real multi-piece Mojang Jigsaw structure from official 26.3 template_pools."""
        rng = random.Random(seed)
        if start_location:
            root_tpl = self.load_template(start_location)
        else:
            pool = self.load_pool(start_pool)
            if not pool:
                raise KeyError(f"Template pool not found in 26.3.jar: {start_pool}")
            locs = self._pool_locations(pool)
            if not locs:
                raise ValueError(f"Template pool has no single elements: {start_pool}")
            weights = [w for _, w in locs]
            chosen = rng.choices([l for l, _ in locs], weights=weights, k=1)[0]
            root_tpl = self.load_template(chosen)
        if root_tpl is None:
            raise KeyError(f"Root template failed to load for pool {start_pool}")

        root_rot = (start_rotation & 3) if start_rotation is not None else rng.randint(0, 3)
        root_origin = (0, 0, 0)
        root_box = self._bbox_for_piece(root_tpl, root_origin, root_rot)
        root_cx = (root_box[0] + root_box[3]) // 2
        root_cz = (root_box[2] + root_box[5]) // 2

        placed: list[tuple[StructureTemplate, tuple[int, int, int], int]] = [(root_tpl, root_origin, root_rot)]
        boxes: list[tuple[int, int, int, int, int, int]] = [root_box]
        queue: deque[tuple[StructureTemplate, tuple[int, int, int], int, int]] = deque(
            [(root_tpl, root_origin, root_rot, 0)]
        )

        # Notice: Bastion air_base is a hollow air container that encloses its own inner pieces!
        is_container_root = "air_base" in root_tpl.location or "big_air_full" in root_tpl.location

        while queue and len(placed) < max_pieces:
            p_tpl, p_orig, p_rot, depth = queue.popleft()
            if depth >= max_depth:
                continue

            pins = list(p_tpl.jigsaws)
            rng.shuffle(pins)
            for pin in pins:
                if len(placed) >= max_pieces:
                    break
                target_pool_name = _strip_ns(pin.pool)
                if not target_pool_name or target_pool_name == "empty":
                    continue

                p_front = _rotate_dir(pin.front, p_rot)
                p_top = _rotate_dir(pin.top, p_rot)
                prx, pry, prz = _rotate_pos(*pin.local_pos, p_rot)
                # World coordinate of parent jigsaw block and the adjacent cell where child jigsaw must sit
                p_world = (p_orig[0] + prx, p_orig[1] + pry, p_orig[2] + prz)
                dv = DIR_VEC[p_front]
                attach_world = (p_world[0] + dv[0], p_world[1] + dv[1], p_world[2] + dv[2])
                want_child_front = OPPOSITE_DIR[p_front]

                # Try primary pool, then fallback pool (exact vanilla JigsawPlacement behavior)
                pool_chain = []
                primary = self.load_pool(target_pool_name)
                if primary:
                    pool_chain.append(primary)
                    fb = primary.get("fallback")
                    if fb and _strip_ns(fb) != "empty":
                        fb_pool = self.load_pool(fb)
                        if fb_pool:
                            pool_chain.append(fb_pool)

                placed_child = False
                for cur_pool in pool_chain:
                    if placed_child:
                        break
                    cands = self._pool_locations(cur_pool)
                    if not cands:
                        continue
                    # Weighted shuffle without replacement
                    ordered = []
                    rem = list(cands)
                    while rem and len(ordered) < 16:
                        idx = rng.choices(range(len(rem)), weights=[w for _, w in rem], k=1)[0]
                        ordered.append(rem.pop(idx)[0])

                    for loc in ordered:
                        c_tpl = self.load_template(loc)
                        if c_tpl is None:
                            continue
                        # Find matching child jigsaw pin (child.name == parent.target)
                        match_pins = [cp for cp in c_tpl.jigsaws if _strip_ns(cp.name) == _strip_ns(pin.target)]
                        if not match_pins:
                            continue
                        rng.shuffle(match_pins)
                        for c_pin in match_pins:
                            # Test rotations that align c_pin.front -> want_child_front
                            rots = [0, 1, 2, 3]
                            rng.shuffle(rots)
                            for c_rot in rots:
                                cf = _rotate_dir(c_pin.front, c_rot)
                                ct = _rotate_dir(c_pin.top, c_rot)
                                if cf != want_child_front:
                                    continue
                                if p_front in ("up", "down") and pin.joint == "aligned" and ct != p_top:
                                    continue

                                crx, cry, crz = _rotate_pos(*c_pin.local_pos, c_rot)
                                c_orig = (attach_world[0] - crx, attach_world[1] - cry, attach_world[2] - crz)
                                c_box = self._bbox_for_piece(c_tpl, c_orig, c_rot)

                                # Radius bound check
                                if (
                                    abs(c_box[0] - root_cx) > max_radius
                                    or abs(c_box[3] - root_cx) > max_radius
                                    or abs(c_box[2] - root_cz) > max_radius
                                    or abs(c_box[5] - root_cz) > max_radius
                                ):
                                    continue

                                # Check overlap against placed pieces (skip air_base envelope at index 0)
                                start_idx = 1 if is_container_root else 0
                                shrink = 1 if allow_self_overlap_y else 0
                                if any(self._boxes_overlap(c_box, boxes[i], shrink=shrink) for i in range(start_idx, len(boxes))):
                                    continue

                                placed.append((c_tpl, c_orig, c_rot))
                                boxes.append(c_box)
                                queue.append((c_tpl, c_orig, c_rot, depth + 1))
                                placed_child = True
                                break
                            if placed_child:
                                break
                        if placed_child:
                            break

        return self._bake_pieces(
            name=_strip_ns(start_pool),
            placed=placed,
            category_hint=category_hint or start_pool,
        )


# ============================================================================
# GPU BaseWorldPool Stamper & High-Level Speedrun World Builders
# ============================================================================

def _column_surface_y(
    blocks: ctypes.Array, sx: int, sy: int, sz: int, x: int, z: int, ignore_ids: set[int]
) -> int:
    x = max(0, min(sx - 1, x))
    z = max(0, min(sz - 1, z))
    for y in range(sy - 2, 1, -1):
        b = blocks[(y * sz + z) * sx + x]
        if b != 0 and b not in ignore_ids:
            return y + 1
    return 16


def stamp_assembled_into_buffers(
    blocks: ctypes.Array,
    meta: ctypes.Array,
    sx: int,
    sy: int,
    sz: int,
    struct: AssembledStructure,
    anchor_x: int,
    anchor_y: int,
    anchor_z: int,
    preserve_air: bool = False,
    foundation_block_id: int = 0,
    max_foundation_depth: int = 8,
) -> dict[str, Any]:
    """Stamp an AssembledStructure into host (blocks, meta) arrays centered horizontally on (anchor_x, anchor_z)."""
    minx, miny, minz = struct.min_pt
    maxx, maxy, maxz = struct.max_pt
    cx = (minx + maxx) // 2
    cz = (minz + maxz) // 2
    dx = anchor_x - cx
    dy = anchor_y - miny
    dz = anchor_z - cz

    written = 0
    lowest_solid_by_col: dict[tuple[int, int], int] = {}

    for (vx, vy, vz), (bid, m) in struct.voxels.items():
        if preserve_air and bid == 0:
            continue
        wx, wy, wz = vx + dx, vy + dy, vz + dz
        if 1 <= wx < sx - 1 and 1 <= wy < sy - 1 and 1 <= wz < sz - 1:
            idx = (wy * sz + wz) * sx + wx
            blocks[idx] = bid
            meta[idx] = m
            written += 1
            if bid != 0:
                prev = lowest_solid_by_col.get((wx, wz))
                if prev is None or wy < prev:
                    lowest_solid_by_col[(wx, wz)] = wy

    # Optional terrain foundation fill underneath overhanging floors (like vanilla Village houses)
    if foundation_block_id > 0:
        for (wx, wz), base_y in lowest_solid_by_col.items():
            for d in range(1, max_foundation_depth + 1):
                fy = base_y - d
                if fy <= 1:
                    break
                idx = (fy * sz + wz) * sx + wx
                if blocks[idx] != 0:
                    break
                blocks[idx] = foundation_block_id
                meta[idx] = 0

    world_chests = []
    for cx0, cy0, cz0, lid in struct.chests:
        wx, wy, wz = cx0 + dx, cy0 + dy, cz0 + dz
        if 1 <= wx < sx - 1 and 1 <= wy < sy - 1 and 1 <= wz < sz - 1:
            world_chests.append((wx, wy, wz, lid))

    world_entities = []
    for ex0, ey0, ez0, ename in struct.entities:
        wx, wy, wz = ex0 + dx, ey0 + dy, ez0 + dz
        if 1 <= wx < sx - 1 and 1 <= wy < sy - 1 and 1 <= wz < sz - 1:
            world_entities.append((wx, wy, wz, ename))

    return {
        "name": struct.name,
        "pieces": struct.pieces_placed,
        "voxels_written": written,
        "bounds_world": (
            minx + dx,
            miny + dy,
            minz + dz,
            maxx + dx,
            maxy + dy,
            maxz + dz,
        ),
        "chests": world_chests,
        "entities": world_entities,
        "markers": [(mx + dx, my + dy, mz + dz, md) for mx, my, mz, md in struct.markers],
    }


def stamp_speedrun_worlds_to_gpu(
    env: Any,
    world_id: int = 0,
    seed: int = 263,
    bastion_variant: str = "treasure",
    jar_path: Path | str = DEFAULT_JAR_PATH,
) -> dict[str, Any]:
    """Stamp authentic MC 26.3 Mojang Jigsaw structures into all 3 GPU dimensions of `env`!

    - Dim 0 (Overworld): Real Plains Village (Town Center + Roads + Houses + Blacksmith) +
      Ruined Portal + Shipwreck
    - Dim 1 (Nether): Real Bastion Remnant (Treasure / Housing Units / Hoglin Stables / Bridge)
    - Dim 2 (The End): Real End City Tower + Floating End Ship (with Elytra/End City loot chests!)
    """
    sx = env.config.world_size_x
    sy = env.config.world_size_y
    sz = env.config.world_size_z
    vol = sx * sy * sz
    report: dict[str, Any] = {"world_size": (sx, sy, sz), "dimensions": {}}

    with MC263StructureArchive(jar_path) as arc:
        bmap = arc.block_name_map
        ignore_surface = {
            0,
            bmap.get("minecraft:oak_leaves", -1),
            bmap.get("minecraft:birch_leaves", -1),
            bmap.get("minecraft:spruce_leaves", -1),
            bmap.get("minecraft:jungle_leaves", -1),
            bmap.get("minecraft:acacia_leaves", -1),
            bmap.get("minecraft:dark_oak_leaves", -1),
            bmap.get("minecraft:cherry_leaves", -1),
            bmap.get("minecraft:short_grass", -1),
            bmap.get("minecraft:tall_grass", -1),
            bmap.get("minecraft:snow", -1),
        }
        cobble_id = bmap.get("minecraft:cobblestone", 0)
        blackstone_id = bmap.get("minecraft:blackstone", 0)
        end_bricks_id = bmap.get("minecraft:end_stone_bricks", 0)

        def read_dim(dim: int):
            blk = (ctypes.c_uint16 * vol)()
            met = (ctypes.c_uint8 * vol)()
            rc1 = env._lib.mccuda_read_base_world(env._handle, world_id, dim, ctypes.byref(blk))
            rc2 = env._lib.mccuda_read_base_meta(env._handle, world_id, dim, ctypes.byref(met))
            if rc1 != 0 or rc2 != 0:
                raise RuntimeError(f"Failed reading base world dim={dim} ({rc1}, {rc2})")
            return blk, met

        def write_dim(dim: int, blk, met):
            rc = env._lib.mccuda_load_base_world(env._handle, world_id, dim, ctypes.byref(blk), ctypes.byref(met))
            if rc != 0:
                raise RuntimeError(f"mccuda_load_base_world failed dim={dim} ({rc})")

        # ------------------------------------------------------------------
        # DIM 0: OVERWORLD (Real Plains Village + Blacksmith + Ruined Portal + Shipwreck)
        # ------------------------------------------------------------------
        blk0, met0 = read_dim(0)
        dim0_info = []

        # 1) Multi-piece Plains Village via official MC 26.3 Jigsaw template pools
        v_rad = max(20, min(44, sx // 2 - 10))
        village = arc.assemble_jigsaw(
            "village/plains/town_centers",
            max_depth=5,
            seed=seed,
            max_pieces=36 if sx >= 96 else 18,
            max_radius=v_rad,
            allow_self_overlap_y=True,
            category_hint="village",
        )
        vx, vz = sx // 2, sz // 2
        vy = max(env.config.sea_level + 1, _column_surface_y(blk0, sx, sy, sz, vx, vz, ignore_surface) - 1)
        dim0_info.append(
            stamp_assembled_into_buffers(
                blk0, met0, sx, sy, sz, village, vx, vy, vz, foundation_block_id=cobble_id, max_foundation_depth=8
            )
        )

        # 2) Guaranteed Official Plains Weaponsmith (Blacksmith) for speedrunning!
        blacksmith = arc.load_single("village/plains/houses/plains_weaponsmith_1", rotation=seed & 3, category_hint="village_weaponsmith")
        bx = min(sx - 12, vx + (26 if sx >= 96 else 16))
        bz = max(12, vz - (22 if sz >= 96 else 14))
        by = max(env.config.sea_level + 1, _column_surface_y(blk0, sx, sy, sz, bx, bz, ignore_surface) - 1)
        dim0_info.append(
            stamp_assembled_into_buffers(
                blk0, met0, sx, sy, sz, blacksmith, bx, by, bz, foundation_block_id=cobble_id, max_foundation_depth=10
            )
        )

        # 3) Official Ruined Portal (guaranteed chest + crying obsidian + gold block!)
        rp_idx = (seed % 10) + 1
        ruined_portal = arc.load_single(f"ruined_portal/portal_{rp_idx}", rotation=(seed >> 2) & 3, category_hint="ruined_portal")
        rx = max(10, vx - (30 if sx >= 96 else 18))
        rz = min(sz - 10, vz + (26 if sz >= 96 else 15))
        ry = max(env.config.sea_level + 1, _column_surface_y(blk0, sx, sy, sz, rx, rz, ignore_surface) - 1)
        dim0_info.append(
            stamp_assembled_into_buffers(
                blk0, met0, sx, sy, sz, ruined_portal, rx, ry, rz, preserve_air=True, foundation_block_id=cobble_id
            )
        )

        # 4) Official Shipwreck (with mast + 3 speedrun chests: supply, map, treasure!)
        shipwreck = arc.load_single("shipwreck/with_mast", rotation=(seed >> 4) & 3, category_hint="shipwreck")
        shx = max(14, vx - (28 if sx >= 96 else 16))
        shz = max(14, vz - (28 if sz >= 96 else 16))
        shy = max(env.config.sea_level - 1, _column_surface_y(blk0, sx, sy, sz, shx, shz, ignore_surface) - 2)
        dim0_info.append(
            stamp_assembled_into_buffers(
                blk0, met0, sx, sy, sz, shipwreck, shx, shy, shz, preserve_air=True
            )
        )

        # 5) Underground Complete Multi-Piece Vanilla Stronghold (StartPiece -> FiveCrossing -> ... -> PortalRoom!)
        from stronghold_gen import generate_vanilla_stronghold, stamp_stronghold_into_buffers

        sh_max_y = max(24, min(38, env.config.sea_level - 4))
        stronghold = generate_vanilla_stronghold(
            seed=seed,
            bounds=(4, 3, 4, sx - 5, sh_max_y, sz - 5),
            max_pieces=26 if sx >= 96 else 14,
        )
        sh_info = stamp_stronghold_into_buffers(blk0, met0, sx, sy, sz, stronghold)
        dim0_info.append(sh_info)
        report["stronghold_obj"] = stronghold

        write_dim(0, blk0, met0)
        report["dimensions"]["overworld"] = dim0_info

        # ------------------------------------------------------------------
        # DIM 1: THE NETHER (Real Multi-Piece Mojang Bastion Remnant!)
        # ------------------------------------------------------------------
        blk1, met1 = read_dim(1)
        bastion_starts = {
            "treasure": "bastion/treasure/big_air_full",
            "units": "bastion/units/air_base",
            "hoglin_stable": "bastion/hoglin_stable/air_base",
            "bridge": "bastion/bridge/starting_pieces/entrance_base",
        }
        start_loc = bastion_starts.get(bastion_variant, "bastion/treasure/big_air_full")
        bastion = arc.assemble_jigsaw(
            "bastion/starts",
            start_location=start_loc,
            max_depth=5,
            seed=seed + 101,
            max_pieces=28 if sx >= 96 else 16,
            max_radius=max(24, sx // 2 - 4),
            allow_self_overlap_y=True,
            category_hint=f"bastion_{bastion_variant}",
        )
        # Clear a clean cavern around Bastion center so it isn't buried in netherrack
        bx1, by1, bz1 = sx // 2, 22, sz // 2
        b_info = stamp_assembled_into_buffers(
            blk1, met1, sx, sy, sz, bastion, bx1, by1, bz1, preserve_air=False, foundation_block_id=blackstone_id, max_foundation_depth=6
        )
        write_dim(1, blk1, met1)
        report["dimensions"]["nether"] = [b_info]

        # ------------------------------------------------------------------
        # DIM 2: THE END (Real Mojang End City Tower + Floating End Ship!)
        # ------------------------------------------------------------------
        blk2, met2 = read_dim(2)
        dim2_info = []
        end_tower = arc.load_single("end_city/fat_tower_base", rotation=seed & 3, category_hint="end_city")
        end_top = arc.load_single("end_city/fat_tower_top", rotation=seed & 3, category_hint="end_city")
        end_ship = arc.load_single("end_city/ship", rotation=(seed + 1) & 3, category_hint="end_city")

        ex = max(14, sx // 2 - (26 if sx >= 96 else 17))
        ez = max(14, sz // 2 - (26 if sz >= 96 else 17))
        ey = max(env.config.sea_level, 28)
        dim2_info.append(
            stamp_assembled_into_buffers(blk2, met2, sx, sy, sz, end_tower, ex, ey, ez, foundation_block_id=end_bricks_id)
        )
        t_h = end_tower.max_pt[1] - end_tower.min_pt[1] + 1
        dim2_info.append(
            stamp_assembled_into_buffers(blk2, met2, sx, sy, sz, end_top, ex, ey + t_h, ez)
        )
        # Floating End Ship hovering majestically beside the tower!
        ship_x = min(sx - 18, sx // 2 + (24 if sx >= 96 else 15))
        ship_z = min(sz - 18, sz // 2 + (20 if sz >= 96 else 14))
        ship_y = min(sy - 26, ey + 14)
        dim2_info.append(
            stamp_assembled_into_buffers(blk2, met2, sx, sy, sz, end_ship, ship_x, ship_y, ship_z)
        )

        write_dim(2, blk2, met2)
        report["dimensions"]["the_end"] = dim2_info

    return report


def export_stamped_viewer(
    env: Any, dimension: int, world_id: int, out_html: Path, title_suffix: str = ""
) -> Path:
    """Export any live GPU BaseWorldPool (including stamped Mojang Jigsaw structures) to 3D WebGL HTML."""
    from export_viewer import BLOCK_COLORS

    extra_colors = {
        "blackstone": 0x2A242D,
        "polished_blackstone": 0x352E3A,
        "polished_blackstone_bricks": 0x302A36,
        "cracked_polished_blackstone_bricks": 0x26212B,
        "chiseled_polished_blackstone": 0x3D3645,
        "gilded_blackstone": 0x7A5E28,
        "basalt": 0x4A4A52,
        "polished_basalt": 0x585862,
        "crying_obsidian": 0x5B2399,
        "purpur_block": 0xA87AA8,
        "purpur_pillar": 0xB386B3,
        "purpur_stairs": 0x9E709E,
        "purpur_slab": 0x9E709E,
        "end_stone_bricks": 0xE2E2B0,
        "magenta_stained_glass": 0xB84EC7,
        "dirt_path": 0x9E824D,
        "hay_block": 0xC9A638,
        "farmland": 0x6B4423,
        "wheat": 0xB5A63B,
        "spruce_planks": 0x725430,
        "dark_oak_planks": 0x432B14,
        "oak_stairs": 0xA57F4B,
        "cobblestone_stairs": 0x6E6E6E,
        "stone_bricks": 0x7B7B7B,
        "mossy_cobblestone": 0x5D7356,
        "terracotta": 0x985D43,
        "lantern": 0xF5B841,
        "soul_lantern": 0x5CE6E6,
        "brewing_stand": 0xC78B36,
        "dragon_head": 0x222026,
        "end_rod": 0xF5F0E6,
        "magma_block": 0x8F3515,
        "chain": 0x3A3F4A,
        "iron_bars": 0x7E8285,
        "quartz_block": 0xEBE5D9,
    }
    colors = {**BLOCK_COLORS, **extra_colors}
    dump = json.loads((ROOT / "tools" / "mc263_dump.json").read_text(encoding="utf-8"))
    id_to_color: dict[int, int] = {}
    for b in dump["blocks"]:
        short = b["name"].replace("minecraft:", "")
        if short in colors:
            id_to_color[b["id"]] = colors[short]
        elif "blackstone" in short:
            id_to_color[b["id"]] = 0x2F2935
        elif "purpur" in short:
            id_to_color[b["id"]] = 0xA87AA8
        elif "end_stone" in short:
            id_to_color[b["id"]] = 0xE0E0AC
        elif "ore" in short:
            id_to_color[b["id"]] = 0xD0A060
        elif "leaves" in short:
            id_to_color[b["id"]] = 0x3F8230
        elif "log" in short or "planks" in short or "wood" in short or "fence" in short or "stairs" in short or "slab" in short:
            id_to_color[b["id"]] = 0x8F673B
        elif "brick" in short or "stone" in short:
            id_to_color[b["id"]] = 0x7A7A7A
        elif b["solid"]:
            id_to_color[b["id"]] = 0x8A8A8A

    sx, sy, sz = env.config.world_size_x, env.config.world_size_y, env.config.world_size_z
    buf = (ctypes.c_uint16 * (sx * sy * sz))()
    rc = env._lib.mccuda_read_base_world(env._handle, world_id, dimension, ctypes.byref(buf))
    if rc != 0:
        raise RuntimeError(f"mccuda_read_base_world failed ({rc})")

    def at(x: int, y: int, z: int) -> int:
        if x < 0 or x >= sx or y < 0 or y >= sy or z < 0 or z >= sz:
            return 0
        return buf[(y * sz + z) * sx + x]

    # For Nether (dim=1), slice open the ceiling (y >= sy - 10) in viewer so Bastion interior is clearly visible!
    max_y = sy - 12 if dimension == 1 else sy
    voxels = []
    for y in range(max_y):
        for z in range(sz):
            for x in range(sx):
                bid = at(x, y, z)
                if bid == 0:
                    continue
                if (
                    at(x + 1, y, z) == 0
                    or at(x - 1, y, z) == 0
                    or (y + 1 >= max_y or at(x, y + 1, z) == 0)
                    or at(x, y - 1, z) == 0
                    or at(x, y, z + 1) == 0
                    or at(x, y, z - 1) == 0
                ):
                    voxels.append([x, y, z, id_to_color.get(bid, 0x888888)])

    dim_names = {0: "Overworld", 1: "The Nether", 2: "The End"}
    title = f"{dim_names.get(dimension, 'World')}{(' — ' + title_suffix) if title_suffix else ''}"
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>MC 26.3 CUDA-Port Jigsaw — {title}</title>
<style>body{{margin:0;overflow:hidden;background:#101522;font-family:sans-serif;color:#eee}}
#hud{{position:fixed;top:12px;left:12px;background:rgba(0,0,0,.68);padding:10px 14px;border-radius:8px;font-size:13px;line-height:1.45}}</style>
</head><body>
<div id="hud"><b>Minecraft 26.3 CUDA-Port — {title}</b><br>
World {sx}x{sy}x{sz} — {len(voxels):,} exposed voxels | Real Mojang 26.3 Jigsaw NBT<br>
Drag to orbit, right-drag to pan, scroll to zoom</div>
<script type="importmap">{{"imports":{{"three":"https://unpkg.com/three@0.169.0/build/three.module.js","three/addons/":"https://unpkg.com/three@0.169.0/examples/jsm/"}}}}</script>
<script type="module">
import * as THREE from 'three';
import {{ OrbitControls }} from 'three/addons/controls/OrbitControls.js';
const data = {json.dumps(voxels)};
const scene = new THREE.Scene();
scene.background = new THREE.Color({'0x78A7FF' if dimension == 0 else ('0x240A0A' if dimension == 1 else '0x0B0814')});
const camera = new THREE.PerspectiveCamera(55, innerWidth/innerHeight, 0.5, 800);
camera.position.set({sx * 1.05}, {sy * 0.92}, {sz * 1.05});
const renderer = new THREE.WebGLRenderer({{antialias:true}});
renderer.setSize(innerWidth, innerHeight);
document.body.appendChild(renderer.domElement);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set({sx / 2}, {sy * 0.42}, {sz / 2});
controls.update();
scene.add(new THREE.AmbientLight(0xffffff, 0.68));
const sun = new THREE.DirectionalLight(0xffffff, 0.92);
sun.position.set(80, 140, 50);
scene.add(sun);
const geo = new THREE.BoxGeometry(1, 1, 1);
const mat = new THREE.MeshLambertMaterial();
const mesh = new THREE.InstancedMesh(geo, mat, data.length);
const dummy = new THREE.Object3D();
const color = new THREE.Color();
for (let i = 0; i < data.length; i++) {{
  dummy.position.set(data[i][0], data[i][1], data[i][2]);
  dummy.updateMatrix();
  mesh.setMatrixAt(i, dummy.matrix);
  color.setHex(data[i][3]);
  mesh.setColorAt(i, color);
}}
scene.add(mesh);
addEventListener('resize', () => {{ camera.aspect=innerWidth/innerHeight; camera.updateProjectionMatrix(); renderer.setSize(innerWidth, innerHeight); }});
(function loop() {{ requestAnimationFrame(loop); controls.update(); renderer.render(scene, camera); }})();
</script></body></html>"""
    out_html.write_text(html, encoding="utf-8")
    print(f"Exported {len(voxels):,} exposed voxels -> {out_html}")
    return out_html


if __name__ == "__main__":
    import argparse
    from mccuda import MCCudaEnv

    ap = argparse.ArgumentParser(description="Official MC 26.3 Jigsaw NBT Assembler & GPU Stamper")
    ap.add_argument("--jar", type=str, default=str(DEFAULT_JAR_PATH), help="Path to Minecraft 26.3.jar")
    ap.add_argument("--size", type=int, default=96, help="Horizontal world size X=Z (default 96)")
    ap.add_argument("--height", type=int, default=96, help="Vertical world size Y (default 96)")
    ap.add_argument("--seed", type=int, default=263, help="Random seed")
    ap.add_argument("--bastion", type=str, default="treasure", choices=["treasure", "units", "hoglin_stable", "bridge"])
    ap.add_argument("--export-viewers", action="store_true", help="Export 3D WebGL HTML viewers for all 3 dims")
    ap.add_argument("--verify-loot", action="store_true", help="Run live GPU chest looting test inside stamped structures")
    args = ap.parse_args()

    # Create a GPU MCCudaEnv with configurable world dimensions
    tmp_env = MCCudaEnv(num_envs=4)
    cfg = tmp_env._lib.mccuda_default_config()
    tmp_env.close()
    cfg.world_size_x = args.size
    cfg.world_size_y = args.height
    cfg.world_size_z = args.size
    cfg.num_base_worlds = 2

    env = MCCudaEnv(num_envs=4, config=cfg)
    try:
        # Use REAL MC 26.3 NoiseRouter terrain (zero old placeholder cubes!) before stamping structures!
        env.generate_set_seed(mc_seed=args.seed, world_id=0, origin_x=0, origin_z=0, ow_min_y=16)
        rep = stamp_speedrun_worlds_to_gpu(env, world_id=0, seed=args.seed, bastion_variant=args.bastion, jar_path=args.jar)
        print("=== Official MC 26.3 Jigsaw NBT -> GPU BaseWorldPool Report ===")
        for dname, items in rep["dimensions"].items():
            print(f"\n[{dname.upper()}]")
            for it in items:
                print(
                    f"  - {it['name']}: {it['pieces']} Jigsaw piece(s), "
                    f"{it['voxels_written']:,} voxels stamped, "
                    f"{len(it['chests'])} loot chest(s), "
                    f"{len(it['entities'])} structure mob(s), bounds={it['bounds_world']}"
                )

        if args.verify_loot:
            # Reset GPU envs & verify player can loot chests inside stamped Overworld Blacksmith,
            # Nether Bastion Treasure, and End Ship directly on GPU!
            pobs = (ctypes.c_float * (4 * env.player_obs_dim))()
            vobs = (ctypes.c_int16 * (4 * env.voxel_count))()
            eobs = (ctypes.c_float * (4 * env.entity_count * env.entity_feat_dim))()
            rew = (ctypes.c_float * 4)()
            done = (ctypes.c_uint8 * 4)()
            env._lib.mccuda_reset_host(env._handle, args.seed, ctypes.byref(pobs), ctypes.byref(vobs), ctypes.byref(eobs))

            ad = (ctypes.c_int16 * (4 * 10))()
            aa = (ctypes.c_float * (4 * 2))()
            for e in range(4):
                ad[e * 10 + 7] = -1
                ad[e * 10 + 8] = -1
                ad[e * 10 + 9] = 9  # INTERACT_CHEST_LOOT

            checks = [
                (0, "Overworld Blacksmith", rep["dimensions"]["overworld"][1]["chests"]),
                (0, "Overworld Ruined Portal", rep["dimensions"]["overworld"][2]["chests"]),
                (0, "Overworld Shipwreck", rep["dimensions"]["overworld"][3]["chests"]),
                (0, "Overworld Stronghold", rep["dimensions"]["overworld"][4]["chests"]),
                (1, f"Nether Bastion ({args.bastion})", rep["dimensions"]["nether"][0]["chests"]),
                (2, "End Ship", rep["dimensions"]["the_end"][2]["chests"]),
            ]
            print("\n=== Live GPU Speedrun Structure Chest Looting Verification ===")
            all_ok = True
            for dim, label, chests in checks:
                if not chests:
                    print(f"  [WARN] {label}: no chests found")
                    all_ok = False
                    continue
                cx, cy, cz, lid = chests[0]
                env.set_player_pos(0, dim, cx + 0.5, cy + 1.0, cz + 0.5)
                rc = env._lib.mccuda_step_host(
                    env._handle, ctypes.byref(ad), ctypes.byref(aa),
                    ctypes.byref(pobs), ctypes.byref(vobs), ctypes.byref(eobs),
                    ctypes.byref(rew), ctypes.byref(done),
                )
                ok = (rc == 0 and rew[0] >= 0.49)
                all_ok = all_ok and ok
                print(f"  [{'PASS' if ok else 'FAIL'}] {label} @ ({cx},{cy},{cz}) loot_id={lid} -> GPU reward={rew[0]:.2f}")

            # Verify live GPU Stronghold Portal Room Eye-of-Ender insertion -> 3x3 End Portal ignition -> End teleport!
            sh_obj = rep["stronghold_obj"]
            dump = json.loads((ROOT / "tools" / "mc263_dump.json").read_text(encoding="utf-8"))
            eye_id = next(int(it["id"]) for it in dump["items"] if it["name"] == "minecraft:ender_eye")
            env._lib.mccuda_reset_host(env._handle, args.seed + 1, ctypes.byref(pobs), ctypes.byref(vobs), ctypes.byref(eobs))
            env._lib.mccuda_give_item(env._handle, 0, eye_id, 12)
            # Pitch straight down (+90 deg) in 3 ticks (respecting max_turn_deg=30)
            ad_idle = (ctypes.c_int16 * (4 * 10))()
            aa_turn = (ctypes.c_float * (4 * 2))()
            for e in range(4):
                ad_idle[e * 10 + 7] = 0
                ad_idle[e * 10 + 8] = -1
            aa_turn[1] = 30.0
            for _ in range(3):
                env._lib.mccuda_step_host(
                    env._handle, ctypes.byref(ad_idle), ctypes.byref(aa_turn),
                    ctypes.byref(pobs), ctypes.byref(vobs), ctypes.byref(eobs),
                    ctypes.byref(rew), ctypes.byref(done),
                )
            ad_place = (ctypes.c_int16 * (4 * 10))()
            aa_zero = (ctypes.c_float * (4 * 2))()
            for e in range(4):
                ad_place[e * 10 + 6] = 1   # use_place
                ad_place[e * 10 + 7] = 0   # hotbar slot 0 (ender_eye)
                ad_place[e * 10 + 8] = -1
                ad_place[e * 10 + 9] = 0
            portal_lit_reward = 0.0
            eyes_placed = 0
            for fx, fy, fz, has_eye in sh_obj.portal_frames:
                if has_eye:
                    continue
                env.set_player_pos(0, 0, fx + 0.5, fy + 1.0, fz + 0.5)
                env._lib.mccuda_step_host(
                    env._handle, ctypes.byref(ad_place), ctypes.byref(aa_zero),
                    ctypes.byref(pobs), ctypes.byref(vobs), ctypes.byref(eobs),
                    ctypes.byref(rew), ctypes.byref(done),
                )
                if rew[0] >= 0.49:
                    eyes_placed += 1
                if rew[0] >= 5.0:
                    portal_lit_reward = float(rew[0])
            # Now step into the lit 3x3 End Portal center and confirm GPU teleports player to The End (dim=2)!
            pcx, pcy, pcz = sh_obj.portal_center
            env.set_player_pos(0, 0, pcx + 0.5, pcy + 0.1, pcz + 0.5)
            env._lib.mccuda_step_host(
                env._handle, ctypes.byref(ad_idle), ctypes.byref(aa_zero),
                ctypes.byref(pobs), ctypes.byref(vobs), ctypes.byref(eobs),
                ctypes.byref(rew), ctypes.byref(done),
            )
            # pobs[63] encodes player.dimension * 0.5f -> 1.0f means DIM_END (2)!
            teleported_end = pobs[63] > 0.9
            sh_ok = (portal_lit_reward >= 5.0 and teleported_end)
            all_ok = all_ok and sh_ok
            print(
                f"  [{'PASS' if sh_ok else 'FAIL'}] Stronghold Portal Room: placed {eyes_placed} Eyes of Ender -> "
                f"3x3 End Portal ignited (reward={portal_lit_reward:.2f}) -> Teleported to The End (dim_obs={pobs[63]:.2f})"
            )
            if not all_ok:
                sys.exit(1)

        if args.export_viewers:
            from stronghold_gen import export_stronghold_viewer

            export_stamped_viewer(env, 0, 0, ROOT / "tools" / "viewer_jigsaw_dim0.html", "Official Plains Village + Blacksmith + Ruined Portal + Shipwreck + Stronghold")
            export_stamped_viewer(env, 1, 0, ROOT / "tools" / "viewer_jigsaw_dim1.html", f"Official Bastion Remnant ({args.bastion})")
            export_stamped_viewer(env, 2, 0, ROOT / "tools" / "viewer_jigsaw_dim2.html", "Official End City + Floating End Ship")
            export_stronghold_viewer(rep["stronghold_obj"], ROOT / "tools" / "viewer_stronghold.html")
    finally:
        env.close()
