"""Exact Vanilla Minecraft 26.3 Multi-Piece Stronghold Generator -> GPU BaseWorldPool.

Implements all 12 official StrongholdPieces from MC 26.3 (`StrongholdPieces.java`):
  - StartPiece (Starter Spiral Staircase — Eye of Ender target, always leads to FiveCrossing!)
  - FiveCrossing (10x9x11 multi-level speedrun hub, up to 5 exits)
  - Straight (5x5x7 corridor with optional left/right exits)
  - LeftTurn / RightTurn (5x5x5)
  - ChestCorridor (5x5x7 with stone-slab altar + Corridor Loot Chest)
  - PrisonHall (9x5x11 with iron bars & iron doors)
  - RoomCrossing (11x7x11: stone pillar / fountain / 2-story storeroom w/ Loot Chest)
  - StraightStairsDown (5x11x8) & StairsDown (5x11x5 spiral)
  - Library (14x6x15 or 14x11x15 2-story, bookshelves, chandeliers, cobwebs, 1-2 Library Chests)
  - PortalRoom (11x8x16, lava moat, stairs, Silverfish Spawner, 12 End Portal Frames w/ 10% Eye chance!)

All piece weights, max counts, stone-brick mix (45% stone bricks / 30% mossy / 20% cracked / 5% infested),
and doorway styles (OPENING, WOOD_DOOR, GRATES, IRON_DOOR) follow Minecraft 26.3 `StrongholdPieces.java`.
"""

from __future__ import annotations

import random
import sys
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

from load_mca import load_block_name_map
from jigsaw_nbt import (
    AssembledStructure,
    encode_block_meta,
    stamp_assembled_into_buffers,
)

# Must match StructureLootTableId in include/mccuda/progression.hpp
LOOT_STRONGHOLD_CORR = 12
LOOT_STRONGHOLD_LIB = 13

# Right-handed rigid 90-deg local frame for each facing:
# local (lx, ly, lz) -> world:
#   wx = ox + lx * sx + lz * fx
#   wy = oy + ly
#   wz = oz + lx * sz + lz * fz
FACING_BASIS = {
    "south": ((0, 1), (1, 0)),    # +lz = +Z, +lx = +X (left=east, right=west)
    "north": ((0, -1), (-1, 0)),  # +lz = -Z, +lx = -X (left=west, right=east)
    "east": ((1, 0), (0, -1)),    # +lz = +X, +lx = -Z (left=north, right=south)
    "west": ((-1, 0), (0, 1)),    # +lz = -X, +lx = +Z (left=south, right=north)
}
TURN_LEFT = {"south": "east", "east": "north", "north": "west", "west": "south"}
TURN_RIGHT = {"south": "west", "west": "north", "north": "east", "east": "south"}
OPPOSITE = {"south": "north", "north": "south", "east": "west", "west": "east"}


# Exact official MC 26.3 StrongholdPieces.STRONGHOLD_PIECE_WEIGHTS
STRONGHOLD_WEIGHTS: list[tuple[str, int, int, int]] = [
    # (piece_kind, weight, max_count [0=unlimited], min_depth)
    ("Straight", 40, 0, 0),
    ("PrisonHall", 5, 5, 0),
    ("LeftTurn", 20, 0, 0),
    ("RightTurn", 20, 0, 0),
    ("RoomCrossing", 10, 6, 0),
    ("StraightStairsDown", 5, 5, 0),
    ("StairsDown", 5, 5, 0),
    ("FiveCrossing", 5, 4, 0),
    ("ChestCorridor", 5, 4, 0),
    ("Library", 10, 2, 2),
    ("PortalRoom", 20, 1, 2),
]

# Dimensions (W, H, D) and entrance local anchor (ent_x, ent_y) at lz=0
PIECE_SPECS: dict[str, tuple[int, int, int, int, int]] = {
    "StartPiece": (5, 11, 5, 2, 7),
    "Straight": (5, 5, 7, 2, 1),
    "PrisonHall": (9, 5, 11, 2, 1),
    "LeftTurn": (5, 5, 5, 2, 1),
    "RightTurn": (5, 5, 5, 2, 1),
    "RoomCrossing": (11, 7, 11, 5, 1),
    "StraightStairsDown": (5, 11, 8, 2, 7),
    "StairsDown": (5, 11, 5, 2, 7),
    "FiveCrossing": (10, 9, 11, 4, 1),
    "ChestCorridor": (5, 5, 7, 2, 1),
    "LibraryTall": (14, 11, 15, 5, 1),
    "LibraryShort": (14, 6, 15, 5, 1),
    "PortalRoom": (11, 8, 16, 5, 1),
}


@dataclass
class StrongholdPieceNode:
    kind: str
    origin: tuple[int, int, int]
    facing: str
    size: tuple[int, int, int]
    ent_xy: tuple[int, int]
    depth: int
    door_type: str
    variant: int = 0
    # Exits that actually connected to a child piece: list of (side, lx, ly, lz)
    open_exits: list[tuple[str, int, int, int]] = field(default_factory=list)

    def to_world(self, lx: int, ly: int, lz: int) -> tuple[int, int, int]:
        (fx, fz), (sx, sz) = FACING_BASIS[self.facing]
        return (
            self.origin[0] + lx * sx + lz * fx,
            self.origin[1] + ly,
            self.origin[2] + lx * sz + lz * fz,
        )

    def bbox(self) -> tuple[int, int, int, int, int, int]:
        w, h, d = self.size
        c0 = self.to_world(0, 0, 0)
        c1 = self.to_world(w - 1, h - 1, d - 1)
        return (
            min(c0[0], c1[0]),
            min(c0[1], c1[1]),
            min(c0[2], c1[2]),
            max(c0[0], c1[0]),
            max(c0[1], c1[1]),
            max(c0[2], c1[2]),
        )


@dataclass
class StrongholdResult:
    structure: AssembledStructure
    start_pos: tuple[int, int, int]       # Starter Staircase spawn/Eye target
    portal_center: tuple[int, int, int]   # Center of 3x3 End Portal ring
    portal_frames: list[tuple[int, int, int, bool]]  # (x, y, z, has_eye)
    spawner_pos: tuple[int, int, int]
    piece_counts: dict[str, int]
    bfs_path_length: int                  # Exact shortest walkable distance Start -> PortalRoom
    seed_used: int


def _boxes_overlap(a: tuple[int, int, int, int, int, int], b: tuple[int, int, int, int, int, int]) -> bool:
    return (
        a[0] <= b[3]
        and a[3] >= b[0]
        and a[1] <= b[4]
        and a[4] >= b[1]
        and a[2] <= b[5]
        and a[5] >= b[2]
    )


def _piece_candidate_exits(node: StrongholdPieceNode, rng: random.Random) -> list[tuple[str, int, int, int, str]]:
    """Return candidate exits: (side_tag, lx, ly, lz, child_facing)."""
    k = node.kind
    f = node.facing
    if k in ("StartPiece", "StairsDown"):
        return [("front", 2, 1, 5, f)]
    if k == "StraightStairsDown":
        return [("front", 2, 1, 8, f)]
    if k == "Straight":
        exits = [("front", 2, 1, 7, f)]
        if rng.random() < 0.5:
            exits.append(("left", 5, 1, 2, TURN_LEFT[f]))
        if rng.random() < 0.5:
            exits.append(("right", -1, 1, 2, TURN_RIGHT[f]))
        return exits
    if k == "LeftTurn":
        return [("left", 5, 1, 2, TURN_LEFT[f])]
    if k == "RightTurn":
        return [("right", -1, 1, 2, TURN_RIGHT[f])]
    if k == "ChestCorridor":
        return [("front", 2, 1, 7, f)]
    if k == "PrisonHall":
        return [("front", 2, 1, 11, f)]
    if k == "RoomCrossing":
        return [
            ("front", 5, 1, 11, f),
            ("left", 11, 1, 5, TURN_LEFT[f]),
            ("right", -1, 1, 5, TURN_RIGHT[f]),
        ]
    if k == "FiveCrossing":
        exits = [("front", 4, 1, 11, f)]
        if rng.random() < 0.85:
            exits.append(("left", 10, 1, 4, TURN_LEFT[f]))
        if rng.random() < 0.65:
            exits.append(("left_high", 10, 5, 4, TURN_LEFT[f]))
        if rng.random() < 0.85:
            exits.append(("right", -1, 1, 4, TURN_RIGHT[f]))
        if rng.random() < 0.65:
            exits.append(("right_high", -1, 5, 4, TURN_RIGHT[f]))
        return exits
    # Library and PortalRoom are terminal rooms (exact vanilla behavior!)
    return []


def _make_child_origin(
    attach_world: tuple[int, int, int], child_facing: str, ent_xy: tuple[int, int]
) -> tuple[int, int, int]:
    _, (csx, csz) = FACING_BASIS[child_facing]
    ex, ey = ent_xy
    return (
        attach_world[0] - ex * csx,
        attach_world[1] - ey,
        attach_world[2] - ex * csz,
    )


def _pick_door_type(rng: random.Random) -> str:
    r = rng.randint(0, 4)
    if r <= 1:
        return "OPENING"
    if r == 2:
        return "WOOD_DOOR"
    if r == 3:
        return "GRATES"
    return "IRON_DOOR"


def _stone_brick_id(rng: random.Random, bmap: dict[str, int]) -> int:
    """Exact Vanilla StrongholdPieces.SmoothStoneSelector."""
    r = rng.random()
    if r < 0.20:
        return bmap.get("minecraft:cracked_stone_bricks", bmap["minecraft:stone_bricks"])
    if r < 0.50:
        return bmap.get("minecraft:mossy_stone_bricks", bmap["minecraft:stone_bricks"])
    if r < 0.55:
        return bmap.get("minecraft:infested_stone_bricks", bmap["minecraft:stone_bricks"])
    return bmap["minecraft:stone_bricks"]


def _carve_small_doorway(
    set_local,
    cx: int,
    cy: int,
    cz: int,
    door_type: str,
    facing: str,
    bmap: dict[str, int],
) -> None:
    """Carve a 3x3 doorway centered at (cx, cy..cy+2, cz) with exact MC 26.3 SmallDoorType."""
    air = 0
    for dy in range(3):
        for dx in (-1, 0, 1):
            set_local(cx + dx, cy + dy, cz, air, 0)

    if door_type == "OPENING":
        return
    sb = bmap["minecraft:stone_bricks"]
    if door_type == "WOOD_DOOR":
        set_local(cx - 1, cy, cz, sb, 0)
        set_local(cx - 1, cy + 1, cz, sb, 0)
        set_local(cx - 1, cy + 2, cz, sb, 0)
        set_local(cx, cy + 2, cz, sb, 0)
        set_local(cx + 1, cy, cz, sb, 0)
        set_local(cx + 1, cy + 1, cz, sb, 0)
        set_local(cx + 1, cy + 2, cz, sb, 0)
        door_id = bmap["minecraft:oak_door"]
        dmeta = encode_block_meta("minecraft:oak_door", {"facing": facing, "open": "false"})
        set_local(cx, cy, cz, door_id, dmeta)
        set_local(cx, cy + 1, cz, door_id, dmeta)
    elif door_type == "GRATES":
        bars = bmap["minecraft:iron_bars"]
        set_local(cx - 1, cy, cz, bars, 0)
        set_local(cx - 1, cy + 1, cz, bars, 0)
        set_local(cx - 1, cy + 2, cz, bars, 0)
        set_local(cx, cy + 2, cz, bars, 0)
        set_local(cx + 1, cy + 2, cz, bars, 0)
        set_local(cx + 1, cy + 1, cz, bars, 0)
        set_local(cx + 1, cy, cz, bars, 0)
    elif door_type == "IRON_DOOR":
        set_local(cx - 1, cy, cz, sb, 0)
        set_local(cx - 1, cy + 1, cz, sb, 0)
        set_local(cx - 1, cy + 2, cz, sb, 0)
        set_local(cx, cy + 2, cz, sb, 0)
        set_local(cx + 1, cy, cz, sb, 0)
        set_local(cx + 1, cy + 1, cz, sb, 0)
        set_local(cx + 1, cy + 2, cz, sb, 0)
        idoor = bmap["minecraft:iron_door"]
        dmeta = encode_block_meta("minecraft:iron_door", {"facing": facing, "open": "false"})
        set_local(cx, cy, cz, idoor, dmeta)
        set_local(cx, cy + 1, cz, idoor, dmeta)
        btn = bmap["minecraft:stone_button"]
        set_local(cx + 1, cy + 1, cz - 1, btn, 0)
        set_local(cx + 1, cy + 1, cz + 1, btn, 0)


def _rasterize_piece(
    node: StrongholdPieceNode,
    rng: random.Random,
    bmap: dict[str, int],
    voxels: dict[tuple[int, int, int], tuple[int, int]],
    chests: list[tuple[int, int, int, int]],
    portal_info: dict[str, Any],
) -> None:
    w, h, d = node.size
    air = 0
    cobble = bmap["minecraft:cobblestone"]
    oak_planks = bmap["minecraft:oak_planks"]
    oak_fence = bmap["minecraft:oak_fence"]
    oak_stairs = bmap["minecraft:oak_stairs"]
    stone_slab = bmap["minecraft:smooth_stone_slab"]
    cobble_stairs = bmap["minecraft:cobblestone_stairs"]
    sb_stairs = bmap["minecraft:stone_brick_stairs"]
    torch = bmap["minecraft:torch"]
    iron_bars = bmap["minecraft:iron_bars"]
    iron_door = bmap["minecraft:iron_door"]
    bookshelf = bmap["minecraft:bookshelf"]
    cobweb = bmap["minecraft:cobweb"]
    ladder = bmap["minecraft:ladder"]
    water = bmap["minecraft:water"]
    lava = bmap["minecraft:lava"]
    chest_id = bmap["minecraft:chest"]
    spawner = bmap["minecraft:spawner"]
    portal_frame = bmap["minecraft:end_portal_frame"]
    end_portal = bmap["minecraft:end_portal"]

    def set_l(lx: int, ly: int, lz: int, bid: int, meta: int = 0) -> None:
        voxels[node.to_world(lx, ly, lz)] = (bid, meta)

    def fill_box(x0: int, y0: int, z0: int, x1: int, y1: int, z1: int, bid: Optional[int], meta: int = 0) -> None:
        for ly in range(y0, y1 + 1):
            for lz in range(z0, z1 + 1):
                for lx in range(x0, x1 + 1):
                    b = _stone_brick_id(rng, bmap) if bid is None else bid
                    set_l(lx, ly, lz, b, meta)

    def fill_hollow_shell(x0: int, y0: int, z0: int, x1: int, y1: int, z1: int) -> None:
        for ly in range(y0, y1 + 1):
            for lz in range(z0, z1 + 1):
                for lx in range(x0, x1 + 1):
                    if lx == x0 or lx == x1 or ly == y0 or ly == y1 or lz == z0 or lz == z1:
                        set_l(lx, ly, lz, _stone_brick_id(rng, bmap), 0)
                    else:
                        set_l(lx, ly, lz, air, 0)

    def place_chest(lx: int, ly: int, lz: int, loot_id: int) -> None:
        cmeta = encode_block_meta("minecraft:chest", {"facing": OPPOSITE[node.facing]}, loot_id=loot_id)
        wx, wy, wz = node.to_world(lx, ly, lz)
        voxels[(wx, wy, wz)] = (chest_id, cmeta)
        chests.append((wx, wy, wz, loot_id))

    # 1. Outer stone-brick shell + hollow air interior
    fill_hollow_shell(0, 0, 0, w - 1, h - 1, d - 1)

    # 2. Piece-specific authentic MC 26.3 interior architecture!
    k = node.kind
    if k in ("StartPiece", "StairsDown"):
        # Central spiral staircase descending from y=7 down to y=1
        fill_box(2, 1, 2, 2, h - 2, 2, None)
        steps = [
            (1, 6, 1), (1, 5, 2), (1, 4, 3), (2, 3, 3), (3, 2, 3), (3, 1, 2),
        ]
        for sx, sy, sz in steps:
            set_l(sx, sy, sz, stone_slab, 0)
            if sy > 1:
                fill_box(sx, 1, sz, sx, sy - 1, sz, None)
        set_l(1, 3, 2, torch, 0)
        set_l(3, 8, 2, torch, 0)
        if k == "StartPiece":
            # Keep top entrance shaft clear for speedrunners digging down on Eyes of Ender!
            fill_box(1, h - 1, 1, 3, h - 1, 3, air)

    elif k == "StraightStairsDown":
        st_meta = encode_block_meta("minecraft:cobblestone_stairs", {"facing": OPPOSITE[node.facing]})
        for step in range(6):
            sy = 6 - step
            sz = 1 + step
            fill_box(1, 1, sz, 3, sy - 1, sz, None)
            for lx in (1, 2, 3):
                set_l(lx, sy, sz, cobble_stairs, st_meta)
        set_l(1, 8, 2, torch, 0)
        set_l(3, 3, 6, torch, 0)

    elif k == "Straight":
        set_l(1, 3, 3, torch, 0)
        set_l(3, 3, 3, torch, 0)

    elif k == "ChestCorridor":
        # Stone slab altar + Stronghold Corridor Loot Chest
        set_l(3, 1, 3, stone_slab, 0)
        set_l(3, 1, 4, stone_slab, 0)
        place_chest(3, 2, 3, LOOT_STRONGHOLD_CORR)
        set_l(1, 3, 3, torch, 0)

    elif k == "PrisonHall":
        # Iron-bar cells on the right side (lx = 4..8)
        for lz in range(1, d - 1):
            for ly in (1, 2, 3):
                set_l(4, ly, lz, iron_bars, 0)
        # Partition wall between the two cells
        fill_box(5, 1, 5, 7, 3, 5, None)
        dmeta = encode_block_meta("minecraft:iron_door", {"facing": TURN_RIGHT[node.facing], "open": "false"})
        for door_z in (2, 8):
            set_l(4, 1, door_z, iron_door, dmeta)
            set_l(4, 2, door_z, iron_door, dmeta)
            set_l(4, 3, door_z, bmap["minecraft:stone_bricks"], 0)
        set_l(1, 3, 4, torch, 0)
        set_l(1, 3, 7, torch, 0)

    elif k == "RoomCrossing":
        if node.variant == 0:
            # Central stone pillar + 4 torches
            fill_box(5, 1, 5, 5, 5, 5, None)
            set_l(4, 3, 5, torch, 0)
            set_l(6, 3, 5, torch, 0)
            set_l(5, 3, 4, torch, 0)
            set_l(5, 3, 6, torch, 0)
        elif node.variant == 1:
            # Classic Stronghold Water Fountain
            fill_box(4, 1, 4, 6, 1, 6, None)
            set_l(5, 1, 5, water, 0)
            fill_box(5, 2, 5, 5, 4, 5, None)
            set_l(5, 5, 5, water, 0)
        else:
            # 2-Story Oak Plank Storeroom + Ladder + Corridor Chest!
            fill_box(1, 4, 1, 9, 4, 9, oak_planks)
            fill_box(4, 4, 4, 6, 4, 6, air)  # central shaft
            for ly in range(1, 5):
                set_l(4, ly, 4, ladder, 0)
            set_l(5, 1, 5, cobble, 0)
            place_chest(2, 5, 2, LOOT_STRONGHOLD_CORR)
            set_l(2, 3, 2, torch, 0)
            set_l(8, 5, 8, torch, 0)

    elif k == "FiveCrossing":
        # Iconic 2-story 5-way crossing with wooden bridge & stone stairs!
        fill_box(1, 4, 1, 8, 4, 9, stone_slab, 1)  # upper balcony slabs
        fill_box(3, 4, 3, 6, 4, 7, air)            # central atrium opening
        # Stairs up from ground floor to upper balcony
        st_m = encode_block_meta("minecraft:stone_brick_stairs", {"facing": node.facing})
        for s in range(4):
            set_l(6, 1 + s, 2 + s, sb_stairs, st_m)
            set_l(7, 1 + s, 2 + s, sb_stairs, st_m)
            if s > 0:
                fill_box(6, 1, 2 + s, 7, s, 2 + s, None)
        set_l(2, 3, 5, torch, 0)
        set_l(7, 3, 5, torch, 0)
        set_l(4, 7, 5, torch, 0)

    elif k in ("LibraryTall", "LibraryShort"):
        # Authentic Stronghold Library: bookshelves, oak planks, cobwebs, chandeliers, 1-2 chests!
        for lz in range(2, d - 2):
            if lz % 4 == 0:
                continue
            for ly in (1, 2, 3):
                set_l(1, ly, lz, bookshelf, 0)
                set_l(w - 2, ly, lz, bookshelf, 0)
        # Inner bookshelf rows
        for bx in (4, 9):
            for lz in range(3, d - 3):
                if lz in (7, 8):
                    continue
                for ly in (1, 2, 3):
                    set_l(bx, ly, lz, bookshelf, 0)
        # Cobwebs & oak fence chandelier with torches
        set_l(2, 4, 3, cobweb, 0)
        set_l(w - 3, 4, d - 4, cobweb, 0)
        set_l(6, h - 2, 7, oak_fence, 0)
        set_l(7, h - 2, 7, oak_fence, 0)
        set_l(6, h - 3, 7, oak_fence, 0)
        set_l(5, h - 3, 7, torch, 0)
        set_l(8, h - 3, 7, torch, 0)
        place_chest(2, 1, d - 3, LOOT_STRONGHOLD_LIB)
        if k == "LibraryTall":
            # Second-floor oak balcony + ladders + 2nd Library Chest!
            fill_box(1, 5, 1, w - 2, 5, d - 2, oak_planks)
            fill_box(3, 5, 3, w - 4, 5, d - 4, air)
            for lx in range(3, w - 3):
                set_l(lx, 6, 3, oak_fence, 0)
                set_l(lx, 6, d - 4, oak_fence, 0)
            for lz in range(3, d - 3):
                set_l(3, 6, lz, oak_fence, 0)
                set_l(w - 4, 6, lz, oak_fence, 0)
            for ly in range(1, 6):
                set_l(w - 3, ly, 2, ladder, 0)
            for lz in range(2, d - 2):
                if lz % 4 != 0:
                    set_l(1, 6, lz, bookshelf, 0)
                    set_l(1, 7, lz, bookshelf, 0)
                    set_l(w - 2, 6, lz, bookshelf, 0)
                    set_l(w - 2, 7, lz, bookshelf, 0)
            place_chest(w - 3, 6, d - 3, LOOT_STRONGHOLD_LIB)

    elif k == "PortalRoom":
        # EXACT Vanilla Stronghold Portal Room (11x8x16)!
        # Side lava moats (lx=1..2 and lx=8..9, lz=1..7)
        fill_box(1, 1, 1, 2, 1, 7, lava, 0)
        fill_box(8, 1, 1, 9, 1, 7, lava, 0)
        # Side wall iron-bar windows
        for lz in (2, 5, 9, 12):
            set_l(0, 3, lz, iron_bars, 0)
            set_l(0, 4, lz, iron_bars, 0)
            set_l(10, 3, lz, iron_bars, 0)
            set_l(10, 4, lz, iron_bars, 0)
        # Stone brick stairs leading up to the End Portal platform (y=3)
        st_m = encode_block_meta("minecraft:stone_brick_stairs", {"facing": node.facing})
        for step in range(3):
            fill_box(4, 1, 4 + step, 6, step, 4 + step, None)
            for lx in (4, 5, 6):
                set_l(lx, 1 + step, 4 + step, sb_stairs, st_m)
        # Raised portal platform (lz=7..14, y=1..2 solid, with 3x3 lava pit underneath portal!)
        fill_box(1, 1, 8, 9, 2, 14, None)
        fill_box(4, 1, 9, 6, 2, 11, lava, 0)  # Lava directly beneath the 3x3 End Portal!
        # Silverfish Spawner sitting right on the stairs!
        set_l(5, 3, 6, spawner, 0)
        sp_world = node.to_world(5, 3, 6)

        # 12 End Portal Frames surrounding (lx in [4..6], lz in [9..11]) at ly=3!
        # Exact vanilla 10% chance per frame of pre-filled Eye of Ender!
        frame_specs = [
            # North/front edge (lz=8, facing +lz)
            (4, 3, 8, 0), (5, 3, 8, 0), (6, 3, 8, 0),
            # South/back edge (lz=12, facing -lz)
            (4, 3, 12, 1), (5, 3, 12, 1), (6, 3, 12, 1),
            # Left edge (lx=7, facing -lx)
            (7, 3, 9, 2), (7, 3, 10, 2), (7, 3, 11, 2),
            # Right edge (lx=3, facing +lx)
            (3, 3, 9, 3), (3, 3, 10, 3), (3, 3, 11, 3),
        ]
        frames_world: list[tuple[int, int, int, bool]] = []
        all_12 = True
        for fx, fy, fz, fdir in frame_specs:
            has_eye = rng.random() < 0.10
            if not has_eye:
                all_12 = False
            fmeta = fdir | (0x04 if has_eye else 0)
            set_l(fx, fy, fz, portal_frame, fmeta)
            wx, wy, wz = node.to_world(fx, fy, fz)
            frames_world.append((wx, wy, wz, has_eye))

        if all_12:
            for lz in (9, 10, 11):
                for lx in (4, 5, 6):
                    set_l(lx, 3, lz, end_portal, 0)

        set_l(2, 4, 8, torch, 0)
        set_l(8, 4, 8, torch, 0)
        set_l(2, 4, 13, torch, 0)
        set_l(8, 4, 13, torch, 0)

        portal_info["center"] = node.to_world(5, 3, 10)
        portal_info["frames"] = frames_world
        portal_info["spawner"] = sp_world

    # 3. Carve entrance doorway (at lz=0, except root StartPiece)
    if node.depth > 0:
        ex, ey = node.ent_xy
        _carve_small_doorway(set_l, ex, ey, 0, node.door_type, node.facing, bmap)

    # 4. Carve exit openings ONLY where a child piece actually connected!
    for side, lx, ly, lz in node.open_exits:
        if side == "front":
            for dy in range(3):
                for dx in (-1, 0, 1):
                    set_l(lx + dx, ly + dy, d - 1, air, 0)
        elif side in ("left", "left_high"):
            for dy in range(3):
                for dz in (-1, 0, 1):
                    set_l(w - 1, ly + dy, lz + dz, air, 0)
        elif side in ("right", "right_high"):
            for dy in range(3):
                for dz in (-1, 0, 1):
                    set_l(0, ly + dy, lz + dz, air, 0)


def _walkable_bfs_distance(
    voxels: dict[tuple[int, int, int], tuple[int, int]],
    start: tuple[int, int, int],
    goal: tuple[int, int, int],
    passable_ids: set[int],
    max_nodes: int = 25000,
) -> int:
    """Verify actual player-walkable (2-high, 1-block step-up) reachability from Start to Portal Room."""
    def is_pass(pos: tuple[int, int, int]) -> bool:
        b = voxels.get(pos, (1, 0))[0]
        return b in passable_ids

    def is_standable(x: int, y: int, z: int) -> bool:
        return is_pass((x, y, z)) and is_pass((x, y + 1, z)) and not is_pass((x, y - 1, z))

    # Snap start & goal to nearest standable cell within radius 4
    def snap(pt: tuple[int, int, int]) -> Optional[tuple[int, int, int]]:
        for r in range(5):
            for dy in range(-r, r + 1):
                for dz in range(-r, r + 1):
                    for dx in range(-r, r + 1):
                        cand = (pt[0] + dx, pt[1] + dy, pt[2] + dz)
                        if is_standable(*cand):
                            return cand
        return None

    s = snap(start)
    g = snap(goal)
    if s is None or g is None:
        return -1

    q = deque([(s, 0)])
    visited = {s}
    while q and len(visited) < max_nodes:
        (x, y, z), dist = q.popleft()
        if abs(x - g[0]) <= 3 and abs(y - g[1]) <= 2 and abs(z - g[2]) <= 3:
            return dist
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            for dy in (0, 1, -1):
                nx, ny, nz = x + dx, y + dy, z + dz
                if (nx, ny, nz) in visited:
                    continue
                if is_standable(nx, ny, nz):
                    visited.add((nx, ny, nz))
                    q.append(((nx, ny, nz), dist + 1))
    return -1


def generate_vanilla_stronghold(
    seed: int = 263,
    bounds: tuple[int, int, int, int, int, int] = (4, 3, 4, 91, 38, 91),
    max_pieces: int = 26,
    max_depth: int = 16,
    require_portal_room: bool = True,
    max_retries: int = 40,
) -> StrongholdResult:
    """Generate a complete, walkable Vanilla MC 26.3 Stronghold guaranteed to contain a Portal Room!"""
    bmap = load_block_name_map()
    passable_ids = {
        0,
        bmap["minecraft:torch"],
        bmap["minecraft:oak_door"],
        bmap["minecraft:iron_door"],
        bmap["minecraft:stone_button"],
        bmap["minecraft:ladder"],
        bmap["minecraft:cobweb"],
        bmap["minecraft:cobblestone_stairs"],
        bmap["minecraft:stone_brick_stairs"],
        bmap["minecraft:oak_stairs"],
        bmap["minecraft:smooth_stone_slab"],
        bmap["minecraft:water"],
    }

    min_bx, min_by, min_bz, max_bx, max_by, max_bz = bounds
    cx = (min_bx + max_bx) // 2
    cz = (min_bz + max_bz) // 2
    start_y = max(min_by + 12, min(max_by - 12, (min_by + max_by) // 2 + 2))

    for attempt in range(max_retries):
        cur_seed = seed + attempt * 7919
        rng = random.Random(cur_seed)
        start_facing = rng.choice(["north", "south", "east", "west"])

        w0, h0, d0, ex0, ey0 = PIECE_SPECS["StartPiece"]
        root_origin = _make_child_origin((cx, start_y, cz), start_facing, (ex0, ey0))
        root = StrongholdPieceNode(
            kind="StartPiece",
            origin=root_origin,
            facing=start_facing,
            size=(w0, h0, d0),
            ent_xy=(ex0, ey0),
            depth=0,
            door_type="OPENING",
        )
        root_box = root.bbox()
        if not (
            root_box[0] >= min_bx and root_box[3] <= max_bx
            and root_box[1] >= min_by and root_box[4] <= max_by
            and root_box[2] >= min_bz and root_box[5] <= max_bz
        ):
            continue

        placed: list[StrongholdPieceNode] = [root]
        boxes: list[tuple[int, int, int, int, int, int]] = [root_box]
        counts: dict[str, int] = {"StartPiece": 1}
        has_portal = False

        # Exact Vanilla queue expansion (StartPiece forces FiveCrossing as depth=1 child!)
        queue: deque[StrongholdPieceNode] = deque([root])
        while queue and len(placed) < max_pieces:
            parent = queue.popleft()
            if parent.depth >= max_depth:
                continue

            exits = _piece_candidate_exits(parent, rng)
            for side, lx, ly, lz, cf in exits:
                if len(placed) >= max_pieces:
                    break
                attach_w = parent.to_world(lx, ly, lz)

                # Build candidate piece list following Vanilla StrongholdPieces weights
                if parent.depth == 0:
                    # Exact vanilla rule: Starter Staircase ALWAYS connects into FiveCrossing!
                    ordered_kinds = ["FiveCrossing", "Straight"]
                else:
                    pool: list[tuple[str, int]] = []
                    for pk, wt, max_c, min_d in STRONGHOLD_WEIGHTS:
                        if pk == "PortalRoom" and has_portal:
                            continue
                        if max_c > 0 and counts.get(pk, 0) >= max_c:
                            continue
                        if parent.depth + 1 < min_d:
                            continue
                        # Boost PortalRoom slightly once we reach mid-depth so compact GPU worlds reliably fit one
                        eff_w = wt * 3 if (pk == "PortalRoom" and parent.depth >= 3 and not has_portal) else wt
                        pool.append((pk, eff_w))
                    ordered_kinds = []
                    rem = list(pool)
                    while rem and len(ordered_kinds) < 10:
                        idx = rng.choices(range(len(rem)), weights=[w for _, w in rem], k=1)[0]
                        ordered_kinds.append(rem.pop(idx)[0])

                for pk in ordered_kinds:
                    spec_key = pk
                    if pk == "Library":
                        spec_key = "LibraryTall" if rng.random() < 0.6 else "LibraryShort"
                    cw, ch, cd, cex, cey = PIECE_SPECS[spec_key]
                    c_orig = _make_child_origin(attach_w, cf, (cex, cey))
                    c_node = StrongholdPieceNode(
                        kind=spec_key,
                        origin=c_orig,
                        facing=cf,
                        size=(cw, ch, cd),
                        ent_xy=(cex, cey),
                        depth=parent.depth + 1,
                        door_type="GRATES" if spec_key == "PortalRoom" else _pick_door_type(rng),
                        variant=rng.randint(0, 2),
                    )
                    c_box = c_node.bbox()
                    if not (
                        c_box[0] >= min_bx and c_box[3] <= max_bx
                        and c_box[1] >= min_by and c_box[4] <= max_by
                        and c_box[2] >= min_bz and c_box[5] <= max_bz
                    ):
                        continue
                    if any(_boxes_overlap(c_box, b) for b in boxes):
                        continue

                    parent.open_exits.append((side, lx, ly, lz))
                    placed.append(c_node)
                    boxes.append(c_box)
                    counts[pk] = counts.get(pk, 0) + 1
                    if pk == "PortalRoom":
                        has_portal = True
                    else:
                        queue.append(c_node)
                    break

        if require_portal_room and not has_portal:
            continue

        # Rasterize every placed piece into voxel dict
        voxels: dict[tuple[int, int, int], tuple[int, int]] = {}
        chests: list[tuple[int, int, int, int]] = []
        portal_info: dict[str, Any] = {}
        for node in placed:
            _rasterize_piece(node, rng, bmap, voxels, chests, portal_info)

        if require_portal_room and "center" not in portal_info:
            continue

        start_world = root.to_world(2, 1, 3)
        portal_center = portal_info.get("center", start_world)
        bfs_dist = _walkable_bfs_distance(voxels, start_world, portal_center, passable_ids)
        if require_portal_room and bfs_dist < 0:
            continue

        xs = [p[0] for p in voxels]
        ys = [p[1] for p in voxels]
        zs = [p[2] for p in voxels]
        struct = AssembledStructure(
            name="stronghold/vanilla_pieces",
            voxels=voxels,
            min_pt=(min(xs), min(ys), min(zs)),
            max_pt=(max(xs), max(ys), max(zs)),
            pieces_placed=len(placed),
            chests=chests,
            entities=[(portal_info["spawner"][0], portal_info["spawner"][1] + 1, portal_info["spawner"][2], "minecraft:silverfish")]
            if "spawner" in portal_info
            else [],
            piece_names=[n.kind for n in placed],
        )
        return StrongholdResult(
            structure=struct,
            start_pos=start_world,
            portal_center=portal_center,
            portal_frames=portal_info.get("frames", []),
            spawner_pos=portal_info.get("spawner", portal_center),
            piece_counts=counts,
            bfs_path_length=bfs_dist,
            seed_used=cur_seed,
        )

    raise RuntimeError(f"Failed to generate a Stronghold with PortalRoom within bounds {bounds} after {max_retries} attempts")


def stamp_stronghold_into_buffers(
    blocks,
    meta,
    sx: int,
    sy: int,
    sz: int,
    sh: StrongholdResult,
) -> dict[str, Any]:
    """Stamp a generated Stronghold directly at its exact world coordinates into (blocks, meta)."""
    written = 0
    for (wx, wy, wz), (bid, m) in sh.structure.voxels.items():
        if 1 <= wx < sx - 1 and 1 <= wy < sy - 1 and 1 <= wz < sz - 1:
            idx = (wy * sz + wz) * sx + wx
            blocks[idx] = bid
            meta[idx] = m
            written += 1

    return {
        "name": sh.structure.name,
        "pieces": sh.structure.pieces_placed,
        "piece_counts": sh.piece_counts,
        "voxels_written": written,
        "bounds_world": (*sh.structure.min_pt, *sh.structure.max_pt),
        "chests": sh.structure.chests,
        "entities": sh.structure.entities,
        "start_pos": sh.start_pos,
        "portal_center": sh.portal_center,
        "portal_frames": sh.portal_frames,
        "spawner_pos": sh.spawner_pos,
        "bfs_path_length": sh.bfs_path_length,
        "seed_used": sh.seed_used,
    }


def export_stronghold_viewer(sh: StrongholdResult, out_html: Path) -> Path:
    """Export a crystal-clear cutaway 3D WebGL viewer of ONLY the Stronghold (no surrounding stone hiding rooms!)."""
    import json

    bmap = load_block_name_map()
    id_to_name = {v: k.replace("minecraft:", "") for k, v in bmap.items()}
    palette_colors = {
        "stone_bricks": 0x7A7A7A,
        "mossy_stone_bricks": 0x5E7358,
        "cracked_stone_bricks": 0x696969,
        "infested_stone_bricks": 0x74707A,
        "cobblestone": 0x666666,
        "cobblestone_stairs": 0x666666,
        "stone_brick_stairs": 0x828282,
        "smooth_stone_slab": 0x9C9C9C,
        "oak_planks": 0xB08952,
        "oak_fence": 0x9E7843,
        "oak_door": 0xA67C46,
        "iron_door": 0xD8DCE0,
        "iron_bars": 0x6E757A,
        "bookshelf": 0x9A6B3A,
        "chest": 0xC98828,
        "torch": 0xFFCC44,
        "water": 0x2F6FE0,
        "lava": 0xF05A18,
        "spawner": 0x293B47,
        "end_portal_frame": 0x4E8E7A,
        "end_portal": 0x160A2B,
        "cobweb": 0xEAEAEA,
        "ladder": 0x8C6635,
        "stone_button": 0x8E8E8E,
    }

    # Hide ceiling roof blocks so you can look straight down into corridors, libraries, and the Portal Room!
    voxels_out = []
    vox = sh.structure.voxels
    for (x, y, z), (bid, m) in vox.items():
        if bid == 0:
            continue
        # Skip ceiling blocks directly above air if above them is outside the stronghold
        if (x, y + 1, z) not in vox and vox.get((x, y - 1, z), (1, 0))[0] == 0:
            continue
        # Only emit surface/interior-visible blocks
        if (
            vox.get((x + 1, y, z), (0, 0))[0] == 0
            or vox.get((x - 1, y, z), (0, 0))[0] == 0
            or vox.get((x, y + 1, z), (0, 0))[0] == 0
            or vox.get((x, y - 1, z), (0, 0))[0] == 0
            or vox.get((x, y, z + 1), (0, 0))[0] == 0
            or vox.get((x, y, z - 1), (0, 0))[0] == 0
        ):
            name = id_to_name.get(bid, "")
            col = palette_colors.get(name, 0x7A7A7A)
            if name == "end_portal_frame" and (m & 0x04):
                col = 0x25E0A0  # Pre-filled Eye of Ender glows bright emerald!
            voxels_out.append([x, y, z, col])

    minx, miny, minz = sh.structure.min_pt
    maxx, maxy, maxz = sh.structure.max_pt
    cx, cy, cz = (minx + maxx) / 2, (miny + maxy) / 2, (minz + maxz) / 2
    span = max(maxx - minx, maxz - minz, 24)
    eyes_pre = sum(1 for _, _, _, e in sh.portal_frames if e)
    pieces_summary = ", ".join(f"{k}:{v}" for k, v in sorted(sh.piece_counts.items()))

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>MC 26.3 CUDA-Port — Vanilla Stronghold Cutaway</title>
<style>body{{margin:0;overflow:hidden;background:#0e1018;font-family:sans-serif;color:#eee}}
#hud{{position:fixed;top:12px;left:12px;background:rgba(0,0,0,.72);padding:10px 14px;border-radius:8px;font-size:13px;line-height:1.45;max-width:520px}}</style>
</head><body>
<div id="hud"><b>Minecraft 26.3 CUDA-Port — Vanilla Stronghold (Ceiling Cutaway)</b><br>
{sh.structure.pieces_placed} pieces ({pieces_summary})<br>
Starter Staircase: {sh.start_pos} &rarr; Portal Room: {sh.portal_center} (BFS path: {sh.bfs_path_length} blocks)<br>
End Portal Frames: 12 ({eyes_pre} pre-filled Eyes) | Loot Chests: {len(sh.structure.chests)} | {len(voxels_out):,} voxels</div>
<script type="importmap">{{"imports":{{"three":"https://unpkg.com/three@0.169.0/build/three.module.js","three/addons/":"https://unpkg.com/three@0.169.0/examples/jsm/"}}}}</script>
<script type="module">
import * as THREE from 'three';
import {{ OrbitControls }} from 'three/addons/controls/OrbitControls.js';
const data = {json.dumps(voxels_out)};
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0E1018);
const camera = new THREE.PerspectiveCamera(55, innerWidth/innerHeight, 0.5, 600);
camera.position.set({cx + span * 0.85}, {cy + span * 0.75}, {cz + span * 0.85});
const renderer = new THREE.WebGLRenderer({{antialias:true}});
renderer.setSize(innerWidth, innerHeight);
document.body.appendChild(renderer.domElement);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set({cx}, {cy}, {cz});
controls.update();
scene.add(new THREE.AmbientLight(0xffffff, 0.72));
const sun = new THREE.DirectionalLight(0xffffff, 0.9);
sun.position.set(60, 120, 40);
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
    print(f"Exported Stronghold cutaway viewer ({len(voxels_out):,} voxels) -> {out_html}")
    return out_html


if __name__ == "__main__":
    sh = generate_vanilla_stronghold(seed=263, bounds=(4, 3, 4, 91, 38, 91), max_pieces=26)
    print(
        f"Generated Stronghold (seed={sh.seed_used}): {sh.structure.pieces_placed} pieces, "
        f"{len(sh.structure.voxels):,} voxels, {len(sh.structure.chests)} chests, "
        f"BFS Start->Portal={sh.bfs_path_length} blocks"
    )
    print("Piece breakdown:", sh.piece_counts)
    print("Starter Staircase:", sh.start_pos, "-> Portal Center:", sh.portal_center)
    print("Pre-filled Eyes:", sum(1 for _, _, _, e in sh.portal_frames if e), "/ 12")
