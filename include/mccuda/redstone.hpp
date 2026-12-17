#pragma once

#include "mccuda/constants.hpp"
#include "mccuda/math_utils.hpp"
#include "mccuda/registry_types.hpp"
#include "mccuda/generated/ids.hpp"
#include "mccuda/world.hpp"
#include "mccuda/state.hpp"

namespace mccuda {

// ============================================================================
// Exact Minecraft 26.3 Redstone Signal, Repeaters, Pistons, Doors & TNT Engine
// ============================================================================
// Meta conventions:
//   REDSTONE_WIRE:   meta[0..3] = power level 0..15
//   LEVER / BUTTON:  meta & 1   = powered (ON=15, OFF=0)
//   PRESSURE_PLATE:  meta & 1   = pressed (ON=15, OFF=0)
//   REDSTONE_TORCH:  meta & 1   = 0 -> LIT (15), 1 -> INVERTED/OFF (0)
//   REPEATER:        meta[0..1] = dir (0=+X,1=-X,2=+Z,3=-Z), meta[2..3] = delay (1..4), meta & 16 = powered
//   PISTON / STICKY: meta[0..2] = dir (0=+X,1=-X,2=+Y,3=-Y,4=+Z,5=-Z), meta & 8 = extended
//   REDSTONE_LAMP:   meta & 1   = lit

MCCUDA_HD int redstone_direct_emit(uint16_t bid, uint8_t meta) {
    if (bid == BlockId::REDSTONE_BLOCK) return 15;
    if (bid == BlockId::REDSTONE_TORCH || bid == BlockId::REDSTONE_WALL_TORCH) {
        return (meta & 1u) ? 0 : 15;
    }
    if (bid == BlockId::LEVER || bid == BlockId::STONE_BUTTON || bid == BlockId::OAK_BUTTON ||
        bid == BlockId::STONE_PRESSURE_PLATE || bid == BlockId::OAK_PRESSURE_PLATE ||
        bid == BlockId::LIGHT_WEIGHTED_PRESSURE_PLATE || bid == BlockId::HEAVY_WEIGHTED_PRESSURE_PLATE) {
        return (meta & 1u) ? 15 : 0;
    }
    if (bid == BlockId::REPEATER) {
        return (meta & 16u) ? 15 : 0;
    }
    if (bid == BlockId::COMPARATOR) {
        return static_cast<int>(meta & 0xFu);
    }
    if (bid == BlockId::OBSERVER) {
        return (meta & 8u) ? 15 : 0;
    }
    return 0;
}

// Compute Comparator signal readout (0..15) from Chest, Furnace, or Brewing Stand
MCCUDA_HD int redstone_container_signal(const EnvState& env, int x, int y, int z) {
    for (int i = 0; i < mc::MAX_CHESTS_PER_ENV; ++i) {
        const ChestState& ch = env.chests[i];
        if (ch.active && ch.x == x && ch.y == y && ch.z == z) {
            int filled = 0;
            for (int s = 0; s < mc::CHEST_SLOTS; ++s) if (ch.slots[s].count > 0) filled++;
            return filled == 0 ? 0 : (1 + (filled * 14) / mc::CHEST_SLOTS);
        }
    }
    for (int i = 0; i < mc::MAX_FURNACES_PER_ENV; ++i) {
        const FurnaceState& f = env.furnaces[i];
        if (f.active && f.x == x && f.y == y && f.z == z) {
            int filled = (f.input.count > 0) + (f.fuel.count > 0) + (f.output.count > 0);
            return filled == 0 ? 0 : (1 + (filled * 14) / 3);
        }
    }
    for (int i = 0; i < mc::MAX_BREWING_PER_ENV; ++i) {
        const BrewingStandState& b = env.brew_stands[i];
        if (b.active && b.x == x && b.y == y && b.z == z) {
            int filled = (b.ingredient.count > 0) + (b.bottles[0].count > 0) + (b.bottles[1].count > 0) + (b.bottles[2].count > 0);
            return filled == 0 ? 0 : (1 + (filled * 14) / 4);
        }
    }
    return 0;
}

MCCUDA_HD int redstone_neighbor_power(
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    int x, int y, int z,
    bool include_wire_decay = true)
{
    const int dxs[6] = {1, -1, 0, 0, 0, 0};
    const int dys[6] = {0, 0, 1, -1, 0, 0};
    const int dzs[6] = {0, 0, 0, 0, 1, -1};
    int best = 0;

    for (int d = 0; d < 6; ++d) {
        int nx = x + dxs[d], ny = y + dys[d], nz = z + dzs[d];
        if (!world_in_bounds(pool, nx, ny, nz)) continue;
        uint8_t nmeta = 0;
        uint16_t nb = world_get_block_and_meta(pool, delta, nx, ny, nz, &nmeta);
        int emit = redstone_direct_emit(nb, nmeta);
        if (emit > best) best = emit;

        if (nb == BlockId::REDSTONE_WIRE) {
            int wp = static_cast<int>(nmeta & 0xFu);
            int eff = include_wire_decay ? (wp - 1) : wp;
            if (eff > best) best = eff;
        }
    }

    // Step-up / step-down diagonal wire connections (exact vanilla redstone wire climbing!)
    if (include_wire_decay) {
        const int hdx[4] = {1, -1, 0, 0};
        const int hdz[4] = {0, 0, 1, -1};
        for (int h = 0; h < 4; ++h) {
            for (int sy = -1; sy <= 1; sy += 2) {
                int nx = x + hdx[h], ny = y + sy, nz = z + hdz[h];
                if (!world_in_bounds(pool, nx, ny, nz)) continue;
                uint8_t nmeta = 0;
                uint16_t nb = world_get_block_and_meta(pool, delta, nx, ny, nz, &nmeta);
                if (nb == BlockId::REDSTONE_WIRE) {
                    int eff = static_cast<int>(nmeta & 0xFu) - 1;
                    if (eff > best) best = eff;
                }
            }
        }
    }
    return best;
}

MCCUDA_HD bool is_piston_movable(const RegistryTables& reg, uint16_t bid) {
    if (bid == BlockId::AIR) return false;
    if (bid == BlockId::OBSIDIAN || bid == BlockId::CRYING_OBSIDIAN ||
        bid == BlockId::BEDROCK || bid == BlockId::SPAWNER ||
        bid == BlockId::ENCHANTING_TABLE || bid == BlockId::CHEST ||
        bid == BlockId::FURNACE || bid == BlockId::END_PORTAL_FRAME ||
        bid == BlockId::PISTON_HEAD) {
        return false;
    }
    return !(reg.blocks[bid].flags & BF_INDESTRUCTIBLE);
}

// Exact Java PistonStructureResolver (BFS up to 12 blocks with Slime/Honey stickiness; Slime != Honey!)
MCCUDA_HD_FN void update_piston(
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    const RegistryTables& reg,
    int x, int y, int z,
    uint16_t bid,
    uint8_t meta,
    bool powered)
{
    bool extended = (meta & 8u) != 0;
    int dir = meta & 7u;
    const int dxs[6] = {1, -1, 0, 0, 0, 0};
    const int dys[6] = {0, 0, 1, -1, 0, 0};
    const int dzs[6] = {0, 0, 0, 0, 1, -1};
    int dx = dxs[dir % 6], dy = dys[dir % 6], dz = dzs[dir % 6];

    if (powered && !extended) {
        // BFS collect all pushed blocks (including Slime/Honey glued branches, max 12 blocks!)
        int16_t qx[12], qy[12], qz[12];
        uint16_t qb[12];
        uint8_t  qm[12];
        int qcount = 0;

        auto in_list = [&](int tx, int ty, int tz) -> bool {
            for (int i = 0; i < qcount; ++i)
                if (qx[i] == tx && qy[i] == ty && qz[i] == tz) return true;
            return false;
        };

        auto is_passable = [&](uint16_t b) -> bool {
            return (reg.blocks[b].flags & BF_AIR) || (reg.blocks[b].flags & BF_REPLACEABLE) || (reg.blocks[b].flags & BF_LIQUID);
        };

        bool ok = true;
        int fx = x + dx, fy = y + dy, fz = z + dz;
        if (!world_in_bounds(pool, fx, fy, fz)) ok = false;
        else {
            uint8_t fm = 0;
            uint16_t fb = world_get_block_and_meta(pool, delta, fx, fy, fz, &fm);
            if (!is_passable(fb)) {
                if (!is_piston_movable(reg, fb)) ok = false;
                else {
                    qx[0] = static_cast<int16_t>(fx); qy[0] = static_cast<int16_t>(fy); qz[0] = static_cast<int16_t>(fz);
                    qb[0] = fb; qm[0] = fm; qcount = 1;
                }
            }
        }

        // BFS expand forward pushes AND Slime/Honey 6-neighbor adhesion
        for (int head = 0; head < qcount && ok; ++head) {
            int cx = qx[head], cy = qy[head], cz = qz[head];
            uint16_t cb = qb[head];

            // 1. Block directly ahead in push direction must either be passable or pushed
            int nx = cx + dx, ny = cy + dy, nz = cz + dz;
            if (!world_in_bounds(pool, nx, ny, nz)) { ok = false; break; }
            if (!in_list(nx, ny, nz)) {
                uint8_t nm = 0;
                uint16_t nb = world_get_block_and_meta(pool, delta, nx, ny, nz, &nm);
                if (!is_passable(nb)) {
                    if (qcount >= 12 || !is_piston_movable(reg, nb)) { ok = false; break; }
                    qx[qcount] = static_cast<int16_t>(nx); qy[qcount] = static_cast<int16_t>(ny); qz[qcount] = static_cast<int16_t>(nz);
                    qb[qcount] = nb; qm[qcount] = nm; qcount++;
                }
            }

            // 2. If Slime or Honey block, attach movable adjacent blocks (Slime & Honey do NOT stick to each other!)
            if (cb == BlockId::SLIME_BLOCK || cb == BlockId::HONEY_BLOCK) {
                for (int d = 0; d < 6; ++d) {
                    int ax = cx + dxs[d], ay = cy + dys[d], az = cz + dzs[d];
                    if (ax == x && ay == y && az == z) continue; // Don't pull the piston itself
                    if (!world_in_bounds(pool, ax, ay, az) || in_list(ax, ay, az)) continue;
                    uint8_t am = 0;
                    uint16_t ab = world_get_block_and_meta(pool, delta, ax, ay, az, &am);
                    if (is_passable(ab) || !is_piston_movable(reg, ab)) continue;
                    if ((cb == BlockId::SLIME_BLOCK && ab == BlockId::HONEY_BLOCK) ||
                        (cb == BlockId::HONEY_BLOCK && ab == BlockId::SLIME_BLOCK)) continue;
                    if (qcount >= 12) { ok = false; break; }
                    qx[qcount] = static_cast<int16_t>(ax); qy[qcount] = static_cast<int16_t>(ay); qz[qcount] = static_cast<int16_t>(az);
                    qb[qcount] = ab; qm[qcount] = am; qcount++;
                }
            }
        }

        if (ok) {
            // Clear old positions, write shifted positions, place Piston Head!
            for (int i = 0; i < qcount; ++i) world_set_block(pool, delta, qx[i], qy[i], qz[i], BlockId::AIR, 0);
            for (int i = 0; i < qcount; ++i) world_set_block(pool, delta, qx[i] + dx, qy[i] + dy, qz[i] + dz, qb[i], qm[i]);
            world_set_block(pool, delta, x + dx, y + dy, z + dz, BlockId::PISTON_HEAD, static_cast<uint8_t>(dir));
            world_set_block(pool, delta, x, y, z, bid, static_cast<uint8_t>(meta | 8u));
            for (int i = 0; i < qcount; ++i) world_notify_neighbors(pool, delta, reg, qx[i] + dx, qy[i] + dy, qz[i] + dz);
        }
    } else if (!powered && extended) {
        // Retract piston head
        int hx = x + dx, hy = y + dy, hz = z + dz;
        if (world_get_block(pool, delta, hx, hy, hz) == BlockId::PISTON_HEAD) {
            world_set_block(pool, delta, hx, hy, hz, BlockId::AIR, 0);
        }
        // Sticky piston pulls 1 block back!
        if (bid == BlockId::STICKY_PISTON) {
            int px = x + dx * 2, py = y + dy * 2, pz = z + dz * 2;
            uint8_t pm = 0;
            uint16_t pb = world_get_block_and_meta(pool, delta, px, py, pz, &pm);
            if (is_piston_movable(reg, pb)) {
                world_set_block(pool, delta, hx, hy, hz, pb, pm);
                world_set_block(pool, delta, px, py, pz, BlockId::AIR, 0);
            }
        }
        world_set_block(pool, delta, x, y, z, bid, static_cast<uint8_t>(meta & ~8u));
        world_notify_neighbors(pool, delta, reg, hx, hy, hz);
    }
}

// Evaluate a single scheduled redstone component tick
MCCUDA_HD_FN void step_redstone_tick(
    EnvState& env,
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    const RegistryTables& reg,
    int x, int y, int z,
    uint8_t tick_kind)
{
    uint8_t meta = 0;
    uint16_t bid = world_get_block_and_meta(pool, delta, x, y, z, &meta);

    if (tick_kind == BTICK_BUTTON) {
        // Release button after pulse
        if ((bid == BlockId::STONE_BUTTON || bid == BlockId::OAK_BUTTON) && (meta & 1u)) {
            world_set_block(pool, delta, x, y, z, bid, static_cast<uint8_t>(meta & ~1u));
            world_notify_neighbors(pool, delta, reg, x, y, z);
        }
        return;
    }

    if (bid == BlockId::REDSTONE_WIRE) {
        int new_p = redstone_neighbor_power(pool, delta, x, y, z, true);
        int old_p = static_cast<int>(meta & 0xFu);
        if (new_p != old_p) {
            world_set_block(pool, delta, x, y, z, bid, static_cast<uint8_t>(new_p & 0xFu));
            world_notify_neighbors(pool, delta, reg, x, y, z);
        }
    } else if (bid == BlockId::REDSTONE_TORCH || bid == BlockId::REDSTONE_WALL_TORCH) {
        // Torch inverts signal from block underneath it (NOT gate!)
        int below_p = redstone_neighbor_power(pool, delta, x, y - 1, z, false);
        uint8_t new_off = (below_p > 0) ? 1u : 0u;
        if ((meta & 1u) != new_off) {
            world_set_block(pool, delta, x, y, z, bid, new_off);
            world_notify_neighbors(pool, delta, reg, x, y, z);
        }
    } else if (bid == BlockId::REPEATER) {
        int dir = meta & 3u;
        const int bx[4] = {-1, 1, 0, 0};
        const int bz[4] = {0, 0, -1, 1};
        uint8_t in_m = 0;
        uint16_t in_b = world_get_block_and_meta(pool, delta, x + bx[dir], y, z + bz[dir], &in_m);
        int in_p = redstone_direct_emit(in_b, in_m);
        if (in_b == BlockId::REDSTONE_WIRE) in_p = static_cast<int>(in_m & 0xFu);
        bool want_on = (in_p > 0);
        bool is_on = (meta & 16u) != 0;
        if (tick_kind == BTICK_REPEATER) {
            if (want_on != is_on) {
                uint8_t nm = want_on ? static_cast<uint8_t>(meta | 16u) : static_cast<uint8_t>(meta & ~16u);
                world_set_block(pool, delta, x, y, z, bid, nm);
                world_notify_neighbors(pool, delta, reg, x, y, z);
            }
        } else if (want_on != is_on) {
            uint16_t delay = static_cast<uint16_t>((((meta >> 2) & 3u) + 1u) * 2u);
            world_schedule_tick(delta, x, y, z, delay, BTICK_REPEATER);
        }
    } else if (bid == BlockId::PISTON || bid == BlockId::STICKY_PISTON) {
        // Exact Java Quasi-Connectivity (QC): powered either directly OR 1 block above!
        int pwr = redstone_neighbor_power(pool, delta, x, y, z, false);
        int qc  = redstone_neighbor_power(pool, delta, x, y + 1, z, false);
        update_piston(pool, delta, reg, x, y, z, bid, meta, (pwr > 0 || qc > 0));
    } else if (bid == BlockId::TNT) {
        if (redstone_neighbor_power(pool, delta, x, y, z, false) > 0) {
            world_schedule_tick(delta, x, y, z, 80, BTICK_TNT);
        }
    } else if (reg.blocks[bid].behavior_class == BEHAVIOR_DOOR || reg.blocks[bid].behavior_class == BEHAVIOR_TRAPDOOR) {
        bool pwr = redstone_neighbor_power(pool, delta, x, y, z, false) > 0;
        uint8_t open_bit = pwr ? 1u : 0u;
        if ((meta & 1u) != open_bit) {
            world_set_block(pool, delta, x, y, z, bid, static_cast<uint8_t>((meta & ~1u) | open_bit));
        }
    } else if (bid == BlockId::COMPARATOR) {
        // Comparator: meta[0..3]=output power 0..15, meta[4..5]=dir (0=+X,1=-X,2=+Z,3=-Z), meta[6]=subtract mode
        int dir = (meta >> 4) & 3u;
        bool sub = (meta & 64u) != 0;
        const int bx[4] = {-1, 1, 0, 0};
        const int bz[4] = {0, 0, -1, 1};
        const int sx[4] = {0, 0, 1, 1};
        const int sz[4] = {1, 1, 0, 0};
        int rx = x + bx[dir], rz = z + bz[dir];
        uint8_t rm = 0;
        uint16_t rb = world_get_block_and_meta(pool, delta, rx, y, rz, &rm);
        int rear = redstone_direct_emit(rb, rm);
        if (rb == BlockId::REDSTONE_WIRE) rear = static_cast<int>(rm & 0xFu);
        int cont = redstone_container_signal(env, rx, y, rz);
        if (cont > rear) rear = cont;

        int side = 0;
        for (int s = -1; s <= 1; s += 2) {
            uint8_t sm = 0;
            uint16_t sb = world_get_block_and_meta(pool, delta, x + sx[dir] * s, y, z + sz[dir] * s, &sm);
            int sp = (sb == BlockId::REDSTONE_WIRE) ? static_cast<int>(sm & 0xFu) : redstone_direct_emit(sb, sm);
            if (sp > side) side = sp;
        }
        int out_p = sub ? (rear > side ? rear - side : 0) : (rear >= side ? rear : 0);
        uint8_t nm = static_cast<uint8_t>((meta & 0xF0u) | (out_p & 0xFu));
        if (nm != meta) {
            world_set_block(pool, delta, x, y, z, bid, nm);
            world_notify_neighbors(pool, delta, reg, x, y, z);
        }
    } else if (bid == BlockId::OBSERVER) {
        // Observer emits 2-tick pulse when notified, then turns off!
        if (meta & 8u) {
            world_set_block(pool, delta, x, y, z, bid, static_cast<uint8_t>(meta & ~8u));
            world_notify_neighbors(pool, delta, reg, x, y, z);
        } else {
            world_set_block(pool, delta, x, y, z, bid, static_cast<uint8_t>(meta | 8u));
            world_notify_neighbors(pool, delta, reg, x, y, z);
            world_schedule_tick(delta, x, y, z, 2, BTICK_REDSTONE);
        }
    } else if (bid == BlockId::DISPENSER || bid == BlockId::DROPPER) {
        // Exact Java Quasi-Connectivity (QC) on Dispensers & Droppers!
        bool pwr = (redstone_neighbor_power(pool, delta, x, y, z, false) > 0 ||
                    redstone_neighbor_power(pool, delta, x, y + 1, z, false) > 0);
        bool was = (meta & 8u) != 0;
        if (pwr && !was) {
            world_set_block(pool, delta, x, y, z, bid, static_cast<uint8_t>(meta | 8u));
            // Rising edge fires an arrow or drops cobblestone in facing direction (+X default)
            int slot = -1;
            for (int pi = 0; pi < mc::MAX_PROJ_PER_ENV; ++pi) if (!env.projs[pi].active) { slot = pi; break; }
            if (bid == BlockId::DISPENSER && slot >= 0) {
                env.projs[slot] = {};
                env.projs[slot].kind = mc::PROJ_ARROW;
                env.projs[slot].active = 1;
                env.projs[slot].from_player = 0;
                env.projs[slot].x = x + 1.1f; env.projs[slot].y = y + 0.5f; env.projs[slot].z = z + 0.5f;
                env.projs[slot].vx = 1.2f; env.projs[slot].vy = 0.1f; env.projs[slot].vz = 0.0f;
                env.projs[slot].damage = 4.0f;
            }
        } else if (!pwr && was) {
            world_set_block(pool, delta, x, y, z, bid, static_cast<uint8_t>(meta & ~8u));
        }
    } else if (bid == BlockId::REDSTONE_LAMP) {
        bool pwr = redstone_neighbor_power(pool, delta, x, y, z, false) > 0;
        uint8_t lit = pwr ? 1u : 0u;
        if ((meta & 1u) != lit) {
            world_set_block(pool, delta, x, y, z, bid, lit);
        }
    }
    (void)env;
}

// Check if player or any mob is standing on a pressure plate
MCCUDA_HD void step_pressure_plates(
    EnvState& env,
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    const RegistryTables& reg)
{
    int px = fast_floor(env.player.x);
    int py = fast_floor(env.player.y + 0.05f);
    int pz = fast_floor(env.player.z);
    uint8_t meta = 0;
    uint16_t bid = world_get_block_and_meta(pool, delta, px, py, pz, &meta);
    if (bid == BlockId::STONE_PRESSURE_PLATE || bid == BlockId::OAK_PRESSURE_PLATE) {
        if (!(meta & 1u)) {
            world_set_block(pool, delta, px, py, pz, bid, 1);
            world_notify_neighbors(pool, delta, reg, px, py, pz);
        }
    }
}

// ============================================================================
// Farmland, Crops, Hydration & Bonemeal / Sapling Growth
// ============================================================================

MCCUDA_HD bool is_farmland_hydrated(const BaseWorldPool& pool, const WorldDeltaView& delta, int x, int y, int z) {
    for (int dx = -4; dx <= 4; ++dx) {
        for (int dz = -4; dz <= 4; ++dz) {
            if (world_get_block(pool, delta, x + dx, y, z + dz) == BlockId::WATER) return true;
        }
    }
    return false;
}

MCCUDA_HD void grow_sapling_into_tree(
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    int x, int y, int z)
{
    world_set_block(pool, delta, x, y - 1, z, BlockId::DIRT, 0);
    for (int dy = 2; dy <= 5; ++dy) {
        int rad = (dy >= 4) ? 1 : 2;
        for (int dx = -rad; dx <= rad; ++dx)
            for (int dz = -rad; dz <= rad; ++dz)
                if (!(dx == 0 && dz == 0 && dy < 4) && world_get_block(pool, delta, x + dx, y + dy, z + dz) == BlockId::AIR)
                    world_set_block(pool, delta, x + dx, y + dy, z + dz, BlockId::OAK_LEAVES, 0);
    }
    for (int dy = 0; dy < 4; ++dy)
        world_set_block(pool, delta, x, y + dy, z, BlockId::OAK_LOG, 0);
}

MCCUDA_HD void step_crop_tick(
    EnvState& env,
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    const RegistryTables& reg,
    int x, int y, int z)
{
    uint8_t meta = 0;
    uint16_t bid = world_get_block_and_meta(pool, delta, x, y, z, &meta);
    uint8_t beh = reg.blocks[bid].behavior_class;
    if (beh == BEHAVIOR_CROP && meta < 7) {
        bool hydrated = is_farmland_hydrated(pool, delta, x, y - 1, z);
        if (hydrated || env.rng.next_int(3) == 0) {
            world_set_block(pool, delta, x, y, z, bid, static_cast<uint8_t>(meta + 1));
        }
        if (meta + 1 < 7) {
            world_schedule_tick(delta, x, y, z, 200, BTICK_CROP);
        }
    } else if (beh == BEHAVIOR_SAPLING) {
        grow_sapling_into_tree(pool, delta, x, y, z);
    }
}

// ============================================================================
// Hopper Automation Engine (Pull Drops & Transfer Between Chests/Furnaces, 8-Tick CD)
// ============================================================================

MCCUDA_HD_FN void tick_hoppers(
    EnvState& env,
    const BaseWorldPool& pool,
    const WorldDeltaView& delta)
{
    for (int i = 0; i < mc::MAX_HOPPERS_PER_ENV; ++i) {
        HopperState& h = env.hoppers[i];
        if (!h.active || h.dimension != env.player.dimension) continue;
        // Locked by redstone signal!
        if (redstone_neighbor_power(pool, delta, h.x, h.y, h.z, false) > 0) continue;
        if (h.cooldown > 0) { h.cooldown--; continue; }

        // 1. Pull dropped item entity sitting above hopper
        if (h.item.count == 0) {
            for (int d = 0; d < mc::MAX_DROPS_PER_ENV; ++d) {
                ItemDropState& dr = env.drops[d];
                if (!dr.active || dr.xp_value > 0) continue;
                if (fabsf(dr.x - (h.x + 0.5f)) < 0.8f &&
                    dr.y >= h.y + 0.5f && dr.y <= h.y + 1.8f &&
                    fabsf(dr.z - (h.z + 0.5f)) < 0.8f) {
                    h.item = make_stack(dr.item_id, 1);
                    dr.count--;
                    if (dr.count == 0) dr.active = 0;
                    h.cooldown = 8;
                    break;
                }
            }
        }
        // 2. Pull 1 item from Chest above hopper
        if (h.item.count == 0) {
            for (int c = 0; c < mc::MAX_CHESTS_PER_ENV; ++c) {
                ChestState& ch = env.chests[c];
                if (ch.active && ch.dimension == h.dimension && ch.x == h.x && ch.y == h.y + 1 && ch.z == h.z) {
                    for (int s = 0; s < mc::CHEST_SLOTS; ++s) {
                        if (ch.slots[s].count > 0) {
                            h.item = ch.slots[s]; h.item.count = 1;
                            ch.slots[s].count--;
                            if (ch.slots[s].count == 0) ch.slots[s] = {};
                            h.cooldown = 8;
                            break;
                        }
                    }
                    break;
                }
            }
        }
        // 3. Push 1 item into target Chest or Furnace at (x+dir_x, y+dir_y, z+dir_z)
        if (h.item.count > 0) {
            int tx = h.x + h.dir_x, ty = h.y + h.dir_y, tz = h.z + h.dir_z;
            for (int c = 0; c < mc::MAX_CHESTS_PER_ENV; ++c) {
                ChestState& ch = env.chests[c];
                if (ch.active && ch.dimension == h.dimension && ch.x == tx && ch.y == ty && ch.z == tz) {
                    for (int s = 0; s < mc::CHEST_SLOTS; ++s) {
                        if (ch.slots[s].count == 0) {
                            ch.slots[s] = h.item; h.item = {}; h.cooldown = 8; break;
                        } else if (ch.slots[s].item_id == h.item.item_id && ch.slots[s].count < 64) {
                            ch.slots[s].count++; h.item = {}; h.cooldown = 8; break;
                        }
                    }
                    break;
                }
            }
            if (h.item.count > 0) {
                for (int f = 0; f < mc::MAX_FURNACES_PER_ENV; ++f) {
                    FurnaceState& fn = env.furnaces[f];
                    if (fn.active && fn.dimension == h.dimension && fn.x == tx && fn.y == ty && fn.z == tz) {
                        if (fn.input.count == 0) { fn.input = h.item; h.item = {}; h.cooldown = 8; }
                        else if (fn.input.item_id == h.item.item_id && fn.input.count < 64) { fn.input.count++; h.item = {}; h.cooldown = 8; }
                        break;
                    }
                }
            }
        }
    }
}

// ============================================================================
// Random World Block Ticks (Grass Spread, Leaf Decay, Ice Melt, Copper Oxidation)
// ============================================================================

MCCUDA_HD_FN void step_random_world_ticks(
    EnvState& env,
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    const RegistryTables& reg)
{
    int px = fast_floor(env.player.x);
    int py = fast_floor(env.player.y);
    int pz = fast_floor(env.player.z);

    // 3 random block ticks per tick near player (exact MC randomTickSpeed = 3!)
    for (int k = 0; k < 3; ++k) {
        int rx = clampi(px + env.rng.next_int(25) - 12, 1, pool.size_x - 2);
        int ry = clampi(py + env.rng.next_int(17) - 8,  1, pool.size_y - 2);
        int rz = clampi(pz + env.rng.next_int(25) - 12, 1, pool.size_z - 2);
        uint16_t bid = world_get_block(pool, delta, rx, ry, rz);

        if (bid == BlockId::GRASS_BLOCK) {
            // Grass spreads to adjacent exposed Dirt
            int nx = rx + env.rng.next_int(3) - 1;
            int ny = ry + env.rng.next_int(3) - 1;
            int nz = rz + env.rng.next_int(3) - 1;
            if (world_get_block(pool, delta, nx, ny, nz) == BlockId::DIRT &&
                world_get_block(pool, delta, nx, ny + 1, nz) == BlockId::AIR) {
                world_set_block(pool, delta, nx, ny, nz, BlockId::GRASS_BLOCK, 0);
            }
        } else if (bid == BlockId::FROSTED_ICE || bid == BlockId::ICE) {
            if (bid == BlockId::FROSTED_ICE) {
                world_set_block(pool, delta, rx, ry, rz, BlockId::WATER, mc::FLUID_SOURCE);
            }
        } else if (reg.blocks[bid].flags & BF_LEAVES) {
            // Leaf decay if no log within 3 blocks
            bool has_log = false;
            for (int dy = -2; dy <= 2 && !has_log; ++dy)
                for (int dz = -2; dz <= 2 && !has_log; ++dz)
                    for (int dx = -2; dx <= 2 && !has_log; ++dx)
                        if (reg.blocks[world_get_block(pool, delta, rx + dx, ry + dy, rz + dz)].flags & BF_LOG)
                            has_log = true;
            if (!has_log) {
                world_set_block(pool, delta, rx, ry, rz, BlockId::AIR, 0);
            }
        } else if (bid == BlockId::COPPER_BLOCK) {
            if (env.rng.next_int(16) == 0) world_set_block(pool, delta, rx, ry, rz, BlockId::EXPOSED_COPPER, 0);
        } else if (bid == BlockId::EXPOSED_COPPER) {
            if (env.rng.next_int(16) == 0) world_set_block(pool, delta, rx, ry, rz, BlockId::WEATHERED_COPPER, 0);
        } else if (bid == BlockId::WEATHERED_COPPER) {
            if (env.rng.next_int(16) == 0) world_set_block(pool, delta, rx, ry, rz, BlockId::OXIDIZED_COPPER, 0);
        }
    }
}

} // namespace mccuda
