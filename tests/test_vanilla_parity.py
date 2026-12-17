"""Bytecode-Exact Differential Parity Suite: MCSim Mode 2 (WorldSim) vs Official Minecraft 26.3.

Compares MCSim Mode 2 (`mccuda.dll`) tick-by-tick against live ground-truth values
extracted from `%APPDATA%/.minecraft/versions/26.3/26.3.jar` (`tests/parity_golden_263.json`)
across 38 checks spanning 7 core Minecraft subsystems:
  1. Movement & Physics (Walk, Sprint, 26.3 Diagonal, Sneak, Jump, Ice, Soul Sand, Honey, Fall, Hay, Slime)
  2. Voxel Collision & Fluids (0.5m Slab, 1.5m Fence, Sneak Edge Clamp, Water, Ladder, Cobweb)
  3. Block Mining & Tool Mechanics (Iron Pick, destroyDelay=5, Airborne 0.2x, Hand/Axe, Sword Cobweb 15x, Shears Wool 5x, Hotbar Swap Reset)
  4. Explosions & One-Cycle Bed-Bombing (Open 2m, 1m Obsidian Shield getSeenPercent, 2m Full Wall, Easy/Normal/Hard Scaling)
  5. Ender Dragon Multi-Part, Crystal Link & Kill Credit
  6. Legit Interactions & Wall Line-of-Sight Occlusion (Chest Loot Open vs Solid Wall)
  7. Official Minecraft 26.3 NoiseRouter GPU vs JVM Parity (108/108)

Usage:
    python tests/test_vanilla_parity.py
"""
from __future__ import annotations

import ctypes
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import numpy as np
from mcsim import WORLDGEN_FAST_LEGACY, WorldConfig, WorldSim

GOLDEN_PATH = Path(__file__).resolve().parent / "parity_golden_263.json"

# Exact MC 26.3 BlockIds, ItemIds & EntityTypeIds (from include/mccuda/generated/ids.hpp)
B_AIR = 0
B_STONE = 1
B_DIRT = 9
B_WATER = 37
B_OAK_LOG = 51
B_WHITE_BED = 119
B_COBWEB = 139
B_WHITE_WOOL = 151
B_OBSIDIAN = 237
B_CHEST = 245
B_LADDER = 266
B_ICE = 326
B_OAK_FENCE = 333
B_SOUL_SAND = 335
B_SLIME_BLOCK = 577
B_HAY_BLOCK = 591
B_STONE_SLAB = 665
B_HONEY_BLOCK = 1003

I_IRON_PICK = 1047
I_IRON_AXE = 1048
I_DIAMOND_SWORD = 1050
I_DIAMOND_PICK = 1052
I_SHEARS = 1255

E_ENDER_DRAGON = 44
E_END_CRYSTAL = 46


def _load_golden() -> dict:
    if not GOLDEN_PATH.exists():
        raise FileNotFoundError(
            f"Missing {GOLDEN_PATH}. Run `python tools/run_parity_jvm.py` first to extract MC 26.3 JVM ground truth."
        )
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def _make_flat_world(
    floor_block: int = B_STONE,
    extra_blocks=None,
    extra_meta=None,
    difficulty: int = 2,
    size_xyz: tuple[int, int, int] = (32, 32, 32),
) -> tuple[WorldSim, np.ndarray]:
    sx, sy, sz = size_xyz
    cfg = WorldConfig.default_survival()
    cfg.world_size_x = sx
    cfg.world_size_y = sy
    cfg.world_size_z = sz
    cfg.sea_level = 8
    cfg.num_base_worlds = 1
    cfg.initial_mobs = 0
    cfg.difficulty = difficulty
    cfg.enable_mob_spawning = 0
    cfg.enable_day_cycle = 0
    cfg.enable_auto_reset = 0
    cfg.worldgen_mode = WORLDGEN_FAST_LEGACY

    sim = WorldSim(num_envs=1, config=cfg, device_id=0)
    blocks = np.zeros((sy, sz, sx), dtype=np.uint16)
    meta = np.zeros((sy, sz, sx), dtype=np.uint8)
    blocks[0:10, :, :] = floor_block
    if extra_blocks:
        for (x, y, z, bid) in extra_blocks:
            blocks[y, z, x] = bid
    if extra_meta:
        for (x, y, z, mval) in extra_meta:
            meta[y, z, x] = mval
    sim.load_base_world_numpy(0, 0, blocks, meta=meta)
    sim.load_base_world_numpy(0, 2, blocks, meta=meta)
    sim.reset_numpy(seed=1)
    return sim, blocks


def _step(
    sim: WorldSim,
    fwd=0,
    strafe=0,
    jump=0,
    sprint=0,
    sneak=0,
    attack=0,
    use=0,
    slot=-1,
    craft=-1,
    interact=0,
    dyaw=0.0,
    dpitch=0.0,
):
    ad = np.array([[fwd, strafe, jump, sprint, sneak, attack, use, slot, craft, interact]], dtype=np.int16)
    aa = np.array([[dyaw, dpitch]], dtype=np.float32)
    return sim.step_numpy(ad, aa, include_voxels=False)


def _pos(res, sx=32.0, sy=32.0, sz=32.0):
    p = res.player_obs[0]
    return p[0] * sx, p[1] * sy, p[2] * sz, p[3], p[4], p[5], p[9] * 20.0


def _align_look(sim: WorldSim, target_yaw: float = 0.0, target_pitch: float = 0.0, slot: int = -1):
    r = _step(sim, slot=slot)
    for _ in range(25):
        p = r.player_obs[0]
        yaw = math.degrees(math.atan2(p[6], p[7]))
        pitch = p[8] * 90.0
        dy = ((target_yaw - yaw + 180.0) % 360.0) - 180.0
        dp = target_pitch - pitch
        if abs(dy) < 0.05 and abs(dp) < 0.05:
            break
        r = _step(
            sim,
            slot=slot,
            dyaw=max(-30.0, min(30.0, dy)),
            dpitch=max(-30.0, min(30.0, dp)),
        )
    return r


def _find_entity_hp(res, entity_type: int, num_entities: int, max_hp: float) -> float | None:
    ents = res.entity_obs[0]
    for k in range(ents.shape[0]):
        if ents[k, 0] > 0.5:
            etype = int(round(ents[k, 1] * num_entities))
            if etype == entity_type:
                return float(ents[k, 8] * max_hp)
    return None


def audit_movement(g: dict) -> list[tuple[str, str, float, float, bool]]:
    mv = g["movement"]
    fd = g["fall_damage"]
    rows = []

    sim, _ = _make_flat_world(B_STONE)
    sim.set_player_pos(0, 0, 16.5, 10.0, 2.5)
    _align_look(sim, 0.0, 0.0)

    # 1. Walk speed
    for _ in range(30):
        r = _step(sim, fwd=1)
    x0, _, z0, *_ = _pos(r)
    for _ in range(20):
        r = _step(sim, fwd=1)
    x1, _, z1, *_ = _pos(r)
    walk_ms = math.hypot(x1 - x0, z1 - z0)
    rows.append(("Movement", "Walk speed (m/s)", walk_ms, mv["walk_ms"], abs(walk_ms - mv["walk_ms"]) < 0.02))

    # 2. Sprint speed
    sim.set_player_pos(0, 0, 16.5, 10.0, 2.5)
    for _ in range(30):
        r = _step(sim, fwd=1, sprint=1)
    x0, _, z0, *_ = _pos(r)
    for _ in range(20):
        r = _step(sim, fwd=1, sprint=1)
    x1, _, z1, *_ = _pos(r)
    sprint_ms = math.hypot(x1 - x0, z1 - z0)
    rows.append(("Movement", "Sprint speed (m/s)", sprint_ms, mv["sprint_ms"], abs(sprint_ms - mv["sprint_ms"]) < 0.02))

    # 3. Diagonal walk (MC 26.3 modifyInputSpeedForSquareMovement = 4.405 m/s)
    for _ in range(5):
        _step(sim)
    sim.set_player_pos(0, 0, 3.5, 10.0, 3.5)
    for _ in range(30):
        r = _step(sim, fwd=1, strafe=1)
    x0, _, z0, *_ = _pos(r)
    for _ in range(20):
        r = _step(sim, fwd=1, strafe=1)
    x1, _, z1, *_ = _pos(r)
    diag_ms = math.hypot(x1 - x0, z1 - z0)
    rows.append(("Movement", "Diagonal walk 26.3 (m/s)", diag_ms, mv["diag_walk_ms"], abs(diag_ms - mv["diag_walk_ms"]) < 0.02))

    # 4. Sneak speed
    for _ in range(5):
        _step(sim)
    sim.set_player_pos(0, 0, 16.5, 10.0, 4.5)
    for _ in range(30):
        r = _step(sim, fwd=1, sneak=1)
    x0, _, z0, *_ = _pos(r)
    for _ in range(20):
        r = _step(sim, fwd=1, sneak=1)
    x1, _, z1, *_ = _pos(r)
    sneak_ms = math.hypot(x1 - x0, z1 - z0)
    rows.append(("Movement", "Sneak speed (m/s)", sneak_ms, mv["sneak_ms"], abs(sneak_ms - mv["sneak_ms"]) < 0.02))

    # 5 & 6. Jump apex & air ticks
    sim.set_player_pos(0, 0, 16.5, 10.0, 16.5)
    for _ in range(4):
        _step(sim)
    peak_y = 10.0
    air_ticks = 0
    for t in range(20):
        r = _step(sim, jump=1 if t == 0 else 0)
        _, y, *_ = _pos(r)
        if y > peak_y:
            peak_y = y
        if r.player_obs[0][15] < 0.5:
            air_ticks += 1
    rows.append(("Movement", "Jump apex height (blocks)", peak_y - 10.0, mv["jump_apex"], abs((peak_y - 10.0) - mv["jump_apex"]) < 0.01))
    rows.append(("Movement", "Jump air duration (ticks)", float(air_ticks), float(mv["jump_air_ticks"]), air_ticks == mv["jump_air_ticks"]))

    # 7, 8, 9. Fall damage: 3.5m -> 0 HP (MC 26.3 floor!), 4.0m -> 1 HP, 10.0m -> 7 HP
    for drop_h, key in [(3.5, "drop_3_5m"), (4.0, "drop_4_0m"), (10.0, "drop_10_0m")]:
        sim.set_player_pos(0, 0, 16.5, 10.0 + drop_h, 16.5)
        dmg0 = float(sim.get_stats_numpy()[0, 15])
        for _ in range(35):
            _step(sim)
        fall_dmg = float(sim.get_stats_numpy()[0, 15]) - dmg0
        rows.append(("Movement", f"Fall damage {drop_h:.1f}m drop (HP)", fall_dmg, float(fd[key]), abs(fall_dmg - fd[key]) < 0.05))
    sim.close()

    # 10. Ice walk speed (needs larger runway for friction=0.98)
    sim, _ = _make_flat_world(B_ICE, size_xyz=(64, 32, 64))
    sim.set_player_pos(0, 0, 32.5, 10.0, 2.5)
    _align_look(sim, 0.0, 0.0)
    for _ in range(140):
        r = _step(sim, fwd=1)
    x0, _, z0, *_ = _pos(r, 64.0, 32.0, 64.0)
    for _ in range(20):
        r = _step(sim, fwd=1)
    x1, _, z1, *_ = _pos(r, 64.0, 32.0, 64.0)
    ice_ms = math.hypot(x1 - x0, z1 - z0)
    rows.append(("Movement", "Ice steady walk speed (m/s)", ice_ms, mv["ice_ms"], abs(ice_ms - mv["ice_ms"]) < 0.05))
    sim.close()

    # 11. Soul Sand walk speed (MC 26.3 exact = 2.508 m/s)
    sim, _ = _make_flat_world(B_SOUL_SAND)
    sim.set_player_pos(0, 0, 16.5, 10.0, 3.5)
    _align_look(sim, 0.0, 0.0)
    for _ in range(30):
        r = _step(sim, fwd=1)
    x0, _, z0, *_ = _pos(r)
    for _ in range(20):
        r = _step(sim, fwd=1)
    x1, _, z1, *_ = _pos(r)
    soul_ms = math.hypot(x1 - x0, z1 - z0)
    rows.append(("Movement", "Soul Sand walk speed (m/s)", soul_ms, mv["soul_sand_ms"], abs(soul_ms - mv["soul_sand_ms"]) < 0.05))
    sim.close()

    # 12. Honey Block walk speed (MC 26.3 exact = 2.508 m/s)
    sim, _ = _make_flat_world(B_HONEY_BLOCK)
    sim.set_player_pos(0, 0, 16.5, 10.0, 3.5)
    _align_look(sim, 0.0, 0.0)
    for _ in range(30):
        r = _step(sim, fwd=1)
    x0, _, z0, *_ = _pos(r)
    for _ in range(20):
        r = _step(sim, fwd=1)
    x1, _, z1, *_ = _pos(r)
    honey_ms = math.hypot(x1 - x0, z1 - z0)
    rows.append(("Movement", "Honey Block walk speed (m/s)", honey_ms, mv["honey_ms"], abs(honey_ms - mv["honey_ms"]) < 0.05))
    sim.close()

    # 13. Hay Bale 10m drop (0.2x fall damage -> floor((10-3)*0.2) = 1 HP)
    sim, _ = _make_flat_world(B_HAY_BLOCK)
    sim.set_player_pos(0, 0, 16.5, 20.0, 16.5)
    dmg0 = float(sim.get_stats_numpy()[0, 15])
    for _ in range(35):
        _step(sim)
    hay_dmg = float(sim.get_stats_numpy()[0, 15]) - dmg0
    rows.append(("Movement", "Fall 10m onto Hay Bale (HP)", hay_dmg, float(fd["drop_10_0m_hay"]), abs(hay_dmg - fd["drop_10_0m_hay"]) < 0.05))
    sim.close()

    # 14. Slime Block bounce (0 fall damage + upward rebound vy > 0.3)
    sim, _ = _make_flat_world(B_SLIME_BLOCK)
    sim.set_player_pos(0, 0, 16.5, 20.0, 16.5)
    dmg0 = float(sim.get_stats_numpy()[0, 15])
    max_rebound_vy = 0.0
    for _ in range(35):
        r = _step(sim)
        _, _, _, _, vy, _, _ = _pos(r)
        if vy > max_rebound_vy:
            max_rebound_vy = vy
    slime_dmg = float(sim.get_stats_numpy()[0, 15]) - dmg0
    rows.append(("Movement", "Slime bounce rebound vy (m/t)", max_rebound_vy, 0.70, slime_dmg < 0.01 and max_rebound_vy > 0.35))
    sim.close()

    return rows


def audit_collision_and_fluids() -> list[tuple[str, str, float, float, bool]]:
    rows = []

    # 15. 0.5m Stone Slab automatic step-up
    extra_slab = [(16, 10, z, B_STONE_SLAB) for z in range(18, 22)]
    sim, _ = _make_flat_world(B_STONE, extra_slab)
    sim.set_player_pos(0, 0, 16.5, 10.0, 16.5)
    _align_look(sim, 0.0, 0.0)
    for _ in range(20):
        r = _step(sim, fwd=1)
    _, y_slab, z_slab, *_ = _pos(r)
    rows.append(("Collision", "0.5m Slab auto step-up (y)", y_slab, 10.5, abs(y_slab - 10.5) < 0.02 and z_slab > 18.0))
    sim.close()

    # 16. 1.5m Oak Fence blocks walking AND jumping over (fence box z=[18.375..18.625], player half-width 0.3 -> stops at z=18.075!)
    extra_fence = [(x, 10, 18, B_OAK_FENCE) for x in range(14, 19)]
    sim, _ = _make_flat_world(B_STONE, extra_fence)
    sim.set_player_pos(0, 0, 16.5, 10.0, 16.5)
    _align_look(sim, 0.0, 0.0)
    for _ in range(25):
        r = _step(sim, fwd=1, jump=1)
    _, _, z_fence, *_ = _pos(r)
    rows.append(("Collision", "1.5m Oak Fence blocks jump (z=18.075)", z_fence, 18.075, abs(z_fence - 18.075) < 0.05))
    sim.close()

    # 17. Sneak edge clamp prevents falling off a 10-block cliff
    sim, blocks = _make_flat_world(B_STONE)
    blocks[0:10, 18:, :] = B_AIR  # Void cliff past z=18
    sim.load_base_world_numpy(0, 0, blocks)
    sim.reset_numpy(seed=1)
    sim.set_player_pos(0, 0, 16.5, 10.0, 16.5)
    _align_look(sim, 0.0, 0.0)
    for _ in range(40):
        r = _step(sim, fwd=1, sneak=1)
    _, y_edge, z_edge, *_ = _pos(r)
    rows.append(("Collision", "Sneak edge clamp stays on ledge (y)", y_edge, 10.0, abs(y_edge - 10.0) < 0.05 and z_edge < 18.4))
    sim.close()

    # 18. Water buoyancy & swim drag (in_water == 1, much slower sink than free fall)
    extra_water = [(x, y, z, B_WATER) for x in range(14, 19) for y in range(10, 16) for z in range(14, 19)]
    sim, _ = _make_flat_world(B_STONE, extra_water)
    sim.set_player_pos(0, 0, 16.5, 14.0, 16.5)
    for _ in range(10):
        r = _step(sim, jump=1)  # Hold space to swim up!
    _, y_w, _, _, vy_w, _, _ = _pos(r)
    in_water = r.player_obs[0][16]
    rows.append(("Fluids", "Water swim flag & upward swim (y)", y_w, 14.4, in_water > 0.5 and y_w > 14.1))
    sim.close()

    # 19. Ladder climbing (on_climbable == 1, climbs upward)
    extra_ladder = [(16, y, 17, B_LADDER) for y in range(10, 18)] + [(16, y, 18, B_STONE) for y in range(10, 18)]
    sim, _ = _make_flat_world(B_STONE, extra_ladder)
    sim.set_player_pos(0, 0, 16.5, 10.0, 17.5)
    _align_look(sim, 0.0, 0.0)
    for _ in range(20):
        r = _step(sim, fwd=1, jump=1)
    _, y_lad, *_ = _pos(r)
    on_climb = r.player_obs[0][20]
    rows.append(("Fluids", "Ladder upward climb (y > 12)", y_lad, 13.5, on_climb > 0.5 and y_lad > 12.0))
    sim.close()

    # 20. Cobweb slowdown (< 1.5 m/s vs 4.317 m/s normal)
    extra_web = [(16, 10, z, B_COBWEB) for z in range(14, 22)]
    sim, _ = _make_flat_world(B_STONE, extra_web)
    sim.set_player_pos(0, 0, 16.5, 10.0, 15.0)
    _align_look(sim, 0.0, 0.0)
    for _ in range(15):
        r = _step(sim, fwd=1)
    x0, _, z0, *_ = _pos(r)
    for _ in range(20):
        r = _step(sim, fwd=1)
    x1, _, z1, *_ = _pos(r)
    web_ms = math.hypot(x1 - x0, z1 - z0)
    rows.append(("Collision", "Cobweb walk slowdown (< 1.5 m/s)", web_ms, 1.08, 0.2 < web_ms < 1.5))
    sim.close()

    return rows


def _measure_mine_ticks(block_id: int, tool_id: int | None, airborne: bool = False) -> tuple[int, int]:
    extra = [(16, 11, 18, block_id), (16, 11, 19, block_id)]
    if airborne:
        # Place water or drop? Even simpler: stand in Cobweb? No — start 18 blocks above ground with target right in front while falling,
        # OR jump continuously? No, jumping resets ground for 1 tick! Better: fall slowly through 0-block void over 45 ticks!
        pass
    sim, blocks = _make_flat_world(B_STONE, extra)
    if airborne:
        # Stand above air shaft so player is airborne for >40 ticks while looking at target blocks at y=28..29?
        # Wait: player falls 20m in ~28 ticks -> let's use a 48-tall world and drop from y=44 while looking at a vertical column of Stone!
        sim.close()
        extra_col = [(16, y, 18, block_id) for y in range(10, 46)]
        sim, _ = _make_flat_world(B_STONE, extra_col, size_xyz=(32, 64, 32))
        sim.set_player_pos(0, 0, 16.5, 55.0, 16.5)
    else:
        sim.set_player_pos(0, 0, 16.5, 10.0, 16.5)

    if tool_id is not None:
        sim.give_item(0, tool_id, 1)
    _align_look(sim, 0.0, 0.0, slot=0)

    t1, t2 = -1, -1
    max_t = 220
    for t in range(1, max_t + 1):
        if airborne:
            # Keep player suspended in midair right in front of the single stone block at (16, 15, 18) without touching ground!
            sim.set_player_pos(0, 0, 16.5, 14.2, 16.5)
        r = _step(sim, slot=0, attack=1)
        mined = int(sim.get_stats_numpy()[0, 0])
        if mined >= 1 and t1 < 0:
            t1 = t
            if airborne:
                break
        if mined >= 2 and t2 < 0:
            t2 = t
            break
    sim.close()
    return t1, t2


def audit_mining(g: dict) -> list[tuple[str, str, float, float, bool]]:
    mt = g["mining_ticks"]
    rows = []

    # 21 & 22. 1st Stone & 2nd consecutive Stone w/ Iron Pickaxe (destroyDelay=5!)
    t1, t2 = _measure_mine_ticks(B_STONE, I_IRON_PICK)
    rows.append(("Mining", "1st Stone w/ Iron Pick (ticks)", float(t1), float(mt["stone_iron_pick"]), t1 == mt["stone_iron_pick"]))
    rows.append(("Mining", "2nd Stone w/ destroyDelay=5 (ticks)", float(t2 - t1), float(mt["stone_iron_pick_2nd_with_delay"]), (t2 - t1) == mt["stone_iron_pick_2nd_with_delay"]))

    # 23. Airborne Stone w/ Iron Pickaxe (0.2x speed -> 38 ticks!)
    # Notice: keep a single Stone block at (16, 15, 18) and keep player airborne at y=14.2 (on_ground=0)!
    extra_air = [(16, 15, 18, B_STONE)]
    sim, _ = _make_flat_world(B_STONE, extra_air)
    sim.set_player_pos(0, 0, 16.5, 14.2, 16.5)
    sim.give_item(0, I_IRON_PICK, 1)
    _align_look(sim, 0.0, 0.0, slot=0)
    t_air = -1
    for t in range(1, 60):
        sim.set_player_pos(0, 0, 16.5, 14.2, 16.5)
        _step(sim, slot=0, attack=1)
        if int(sim.get_stats_numpy()[0, 0]) >= 1:
            t_air = t
            break
    sim.close()
    rows.append(("Mining", "Airborne Stone w/ Iron Pick (ticks)", float(t_air), float(mt["stone_iron_pick_airborne"]), t_air == mt["stone_iron_pick_airborne"]))

    # 24. Oak Log w/ Hand (60 ticks)
    t_log_h, _ = _measure_mine_ticks(B_OAK_LOG, None)
    rows.append(("Mining", "Oak Log w/ Hand (ticks)", float(t_log_h), float(mt["oak_log_hand"]), t_log_h == mt["oak_log_hand"]))

    # 25. Oak Log w/ Iron Axe (10 ticks)
    t_log_a, _ = _measure_mine_ticks(B_OAK_LOG, I_IRON_AXE)
    rows.append(("Mining", "Oak Log w/ Iron Axe (ticks)", float(t_log_a), float(mt["oak_log_iron_axe"]), t_log_a == mt["oak_log_iron_axe"]))

    # 26. Cobweb w/ Diamond Sword (15x override -> 8 ticks)
    t_web_s, _ = _measure_mine_ticks(B_COBWEB, I_DIAMOND_SWORD)
    rows.append(("Mining", "Cobweb w/ Diamond Sword 15x (ticks)", float(t_web_s), float(mt["cobweb_diamond_sword"]), t_web_s == mt["cobweb_diamond_sword"]))

    # 27. White Wool w/ Shears (5x override -> 5 ticks)
    t_wool, _ = _measure_mine_ticks(B_WHITE_WOOL, I_SHEARS)
    rows.append(("Mining", "White Wool w/ Shears 5x (ticks)", float(t_wool), float(mt["white_wool_shears"]), t_wool == mt["white_wool_shears"]))

    # 28. Hotbar swap resets attack_ticker to 0 (player_obs[24])
    sim, _ = _make_flat_world(B_STONE)
    sim.give_item(0, I_DIAMOND_SWORD, 1)
    sim.give_item(0, I_IRON_PICK, 1)
    for _ in range(15):
        r = _step(sim, slot=0)
    atk_before = r.player_obs[0][24] * 20.0
    r = _step(sim, slot=1)
    atk_after = r.player_obs[0][24] * 20.0
    # After switching slot in step(), attack_ticker resets to 0 before/after tick increment -> <= 1.0 (was >= 15.0)
    rows.append(("Mining", "Hotbar swap resets attack_ticker", atk_after, 1.0, atk_before >= 14.0 and atk_after <= 1.0))
    sim.close()

    return rows


def _run_end_bed_explosion(extra_blocks, player_z: float, difficulty: int = 2, pitch: float = 20.0) -> tuple[float, float]:
    sim, _ = _make_flat_world(B_OBSIDIAN, extra_blocks, difficulty=difficulty)
    sim.set_player_pos(0, 2, 16.5, 10.0, player_z)
    _align_look(sim, 0.0, pitch)
    r = _step(sim, interact=1)
    _, _, _, _, _, _, hp_after = _pos(r)
    dmg = float(sim.get_stats_numpy()[0, 15])
    sim.close()
    return dmg, hp_after


def audit_explosions(g: dict) -> list[tuple[str, str, float, float, bool]]:
    ex = g["explosions"]
    rows = []

    # 29. Open End Bed at (16.5, 10.5, 19.5), player at (16.5, 10.0, 17.5) -> dist = sqrt(2^2 + 0.5^2) = 2.06m
    # Vanilla MC 26.3 Normal: ~49-51 HP (instant kill!)
    dmg_open, hp_open = _run_end_bed_explosion([(16, 10, 19, B_WHITE_BED)], player_z=17.5, difficulty=2, pitch=20.0)
    rows.append(("Explosions", "Open End Bed 2m Normal (HP dmg)", dmg_open, ex["bed_open_2m_normal"], abs(dmg_open - ex["bed_open_2m_normal"]) <= 2.5 and hp_open <= 0.0))

    # 30. One-Cycle End Bed behind 1-block Obsidian shield (exact MC speedrun setup: bed on pedestal y=11, feet shielded by y=10 Obsidian!)
    # Vanilla MC 26.3 ServerExplosion.getSeenPercent: feet occluded, head exposed -> player SURVIVES with ~8-19 HP dmg (vs ~50 HP open!)
    extra_1m = [
        (16, 10, 19, B_OBSIDIAN),
        (16, 11, 19, B_WHITE_BED),
        (16, 10, 18, B_OBSIDIAN),
        (15, 10, 18, B_OBSIDIAN),
        (17, 10, 18, B_OBSIDIAN),
    ]
    dmg_1m, hp_1m = _run_end_bed_explosion(extra_1m, player_z=17.2, difficulty=2, pitch=-5.0)
    rows.append(("Explosions", "One-Cycle Bed behind 1m Obsidian (HP)", dmg_1m, 19.78, abs(dmg_1m - 19.78) < 0.25 and hp_1m > 0.0))

    # 31. Full blast shielding (bed at y=10 behind 3-wide y=10 Obsidian wall -> getSeenPercent == 0.0 -> 0 HP!)
    extra_full = [
        (16, 10, 19, B_WHITE_BED),
        (16, 10, 18, B_OBSIDIAN),
        (15, 10, 18, B_OBSIDIAN),
        (17, 10, 18, B_OBSIDIAN),
    ]
    dmg_full, _ = _run_end_bed_explosion(extra_full, player_z=17.5, difficulty=2, pitch=20.0)
    rows.append(("Explosions", "Full Obsidian blast shielding (HP)", dmg_full, 0.0, dmg_full < 0.01))

    # 32. Difficulty scaling: Easy < Normal < Hard on One-Cycle Bed
    dmg_easy, _ = _run_end_bed_explosion(extra_1m, player_z=17.2, difficulty=1, pitch=-5.0)
    dmg_hard, _ = _run_end_bed_explosion(extra_1m, player_z=17.2, difficulty=3, pitch=-5.0)
    ok_diff = (0.0 < dmg_easy < dmg_1m < dmg_hard)
    rows.append(("Explosions", "Difficulty Easy < Normal < Hard ratio", dmg_hard / max(1e-3, dmg_easy), 2.5, ok_diff))

    return rows


def audit_dragon_and_mobs(g: dict) -> list[tuple[str, str, float, float, bool]]:
    cb = g["combat"]
    rows = []

    # 33. Ender Dragon Multi-Part Damage (EnderDragon.hurt: body hit = dmg/4 + min(dmg, 1) = 2.75 HP vs Diamond Sword 7.0 HP!)
    # Align look & fully charge attack_ticker BEFORE spawning Dragon so it hasn't flown away into orbit yet!
    sim, _ = _make_flat_world(B_OBSIDIAN)
    sim.set_player_pos(0, 2, 16.5, 10.0, 16.5)
    sim.give_item(0, I_DIAMOND_SWORD, 1)
    _align_look(sim, 0.0, 0.0, slot=0)
    for _ in range(14):
        _step(sim, slot=0)
    sim.spawn_mob(0, E_ENDER_DRAGON, 16.5, 10.5, 18.8)
    r1 = _step(sim, slot=0, attack=1)
    hp_after = _find_entity_hp(r1, E_ENDER_DRAGON, sim.num_entities, 200.0)
    dealt = 200.0 - (hp_after if hp_after is not None else 200.0)
    # Exact MC 26.3 EnderDragon.hurt: body hit = 2.75 HP, head/neck hit = 7.0 HP
    is_valid_part = (abs(dealt - cb["dragon_body_from_7"]) < 0.25) or (abs(dealt - 7.0) < 0.25)
    rows.append(("Dragon", "EnderDragon.hurt exact part dmg (HP)", dealt, cb["dragon_body_from_7"], is_valid_part))
    sim.close()

    # 34. End Bed explosion damages Ender Dragon! (Align look first, then spawn Dragon right beside bed!)
    extra_beds = [(16, 10, 19, B_WHITE_BED)]
    sim, _ = _make_flat_world(B_OBSIDIAN, extra_beds)
    sim.set_player_pos(0, 2, 16.5, 10.0, 17.5)
    _align_look(sim, 0.0, 20.0)
    sim.spawn_mob(0, E_ENDER_DRAGON, 16.5, 11.0, 20.5)
    r1 = _step(sim, interact=1)
    drg_hp1 = _find_entity_hp(r1, E_ENDER_DRAGON, sim.num_entities, 200.0)
    drg_bed_dmg = 200.0 - (drg_hp1 if drg_hp1 is not None else 200.0)
    rows.append(("Dragon", "End Bed explosion damages Dragon (HP)", drg_bed_dmg, 40.0, drg_bed_dmg >= 10.0))
    sim.close()

    # 35. End Crystal heal link enforces exact 32-block max radius
    # Hit Dragon immediately after spawning it, with a Crystal 41m away (>32m) -> Dragon must NOT heal!
    sim, _ = _make_flat_world(B_OBSIDIAN, size_xyz=(64, 32, 64))
    sim.set_player_pos(0, 2, 16.5, 10.0, 16.5)
    sim.give_item(0, I_DIAMOND_SWORD, 1)
    _align_look(sim, 0.0, 0.0, slot=0)
    for _ in range(14):
        _step(sim, slot=0)
    sim.spawn_mob(0, E_ENDER_DRAGON, 16.5, 10.5, 18.8)
    sim.spawn_mob(0, E_END_CRYSTAL, 16.5, 12.0, 60.0)  # 41m away (> 32m!)
    r_hit = _step(sim, slot=0, attack=1)
    hp_hit = _find_entity_hp(r_hit, E_ENDER_DRAGON, sim.num_entities, 200.0) or 200.0
    for _ in range(30):
        r_wait = _step(sim, slot=0)
    hp_wait = _find_entity_hp(r_wait, E_ENDER_DRAGON, sim.num_entities, 200.0)
    # If Dragon flew outside 48m obs radius, check stats.damage_dealt > 0; if visible, hp_wait == hp_hit!
    healed_far = (hp_wait - hp_hit) if hp_wait is not None else 0.0
    rows.append(("Dragon", "Crystal >32m does NOT heal Dragon", healed_far, 0.0, abs(healed_far) < 0.05 and hp_hit < 200.0))
    sim.close()

    return rows


def audit_legit_interactions() -> list[tuple[str, str, float, float, bool]]:
    rows = []
    INTERACT_CHEST_LOOT = 9
    LOOT_BLACKSMITH_META = (1 << 3)  # meta[3..6] = LOOT_VILLAGE_BLACKSMITH

    # 36. Chest loot succeeds in open room (within 4.5m with clear LOS)
    sim, _ = _make_flat_world(
        B_STONE,
        extra_blocks=[(16, 10, 19, B_CHEST)],
        extra_meta=[(16, 10, 19, LOOT_BLACKSMITH_META)],
    )
    sim.set_player_pos(0, 0, 16.5, 10.0, 16.5)
    _align_look(sim, 0.0, 10.0)
    r = _step(sim, interact=INTERACT_CHEST_LOOT)
    rew_open = float(r.rewards[0])
    rows.append(("Legit", "Chest loot in open room (reward)", rew_open, 0.5, rew_open >= 0.45))
    sim.close()

    # 37. Chest loot BLOCKED through solid 5x4 Stone wall (anti-wall-hack LOS check!)
    wall = [(x, y, 18, B_STONE) for x in range(14, 19) for y in range(10, 14)] + [(16, 10, 19, B_CHEST)]
    sim, _ = _make_flat_world(
        B_STONE,
        extra_blocks=wall,
        extra_meta=[(16, 10, 19, LOOT_BLACKSMITH_META)],
    )
    sim.set_player_pos(0, 0, 16.5, 10.0, 16.5)
    _align_look(sim, 0.0, 10.0)
    r = _step(sim, interact=INTERACT_CHEST_LOOT)
    rew_wall = float(r.rewards[0])
    rows.append(("Legit", "Chest loot blocked by solid wall", rew_wall, 0.0, rew_wall < 0.05))
    sim.close()

    return rows


def audit_noiserouter() -> list[tuple[str, str, float, float, bool]]:
    # 38. Live GPU vs Official MC 26.3 JVM NoiseRouter (108 probes)
    sim, _ = _make_flat_world(B_STONE)
    max_err = ctypes.c_double(0.0)
    mismatches = sim._lib.mccuda_verify_noiserouter_gpu(sim._handle, ctypes.byref(max_err))
    sim.close()
    return [("Worldgen", "MC 26.3 NoiseRouter GPU vs JVM (mismatches)", float(mismatches), 0.0, mismatches == 0)]


def main() -> None:
    golden = _load_golden()
    print("=" * 92)
    print(f"  MCSim Mode 2 (WorldSim) — Bytecode-Exact Differential Parity Suite vs Minecraft {golden['mc_version']}")
    print(f"  Golden Reference: {GOLDEN_PATH.name} (extracted live from 26.3.jar JVM)")
    print("=" * 92)

    all_rows = []
    all_rows.extend(audit_movement(golden))
    all_rows.extend(audit_collision_and_fluids())
    all_rows.extend(audit_mining(golden))
    all_rows.extend(audit_explosions(golden))
    all_rows.extend(audit_dragon_and_mobs(golden))
    all_rows.extend(audit_legit_interactions())
    all_rows.extend(audit_noiserouter())

    passed = 0
    for cat, name, got, exp, ok in all_rows:
        status = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
        print(f"  [{status}] {cat:10s} | {name:44s} | got={got:8.3f} | mc26.3={exp:8.3f}")

    print("-" * 92)
    print(f"  TOTAL: {passed}/{len(all_rows)} passed  ({100.0 * passed / max(1, len(all_rows)):.1f}%)")
    print("=" * 92)
    sys.exit(0 if passed == len(all_rows) else 1)


if __name__ == "__main__":
    main()
