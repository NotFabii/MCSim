#pragma once

#include "mccuda/constants.hpp"
#include "mccuda/math_utils.hpp"
#include "mccuda/registry_types.hpp"
#include "mccuda/generated/ids.hpp"
#include "mccuda/world.hpp"
#include "mccuda/state.hpp"
#include <cmath>

namespace mccuda {

// ============================================================================
// Pure __host__ __device__ Nether & The End GPU Generators
// ============================================================================

MCCUDA_HD_FN void worldgen_nether_column(
    BaseWorldPool pool,
    const RegistryTables& reg,
    int wid,
    int x,
    int z,
    uint64_t seed)
{
    uint32_t sb = static_cast<uint32_t>(seed ^ (seed >> 32)) ^ 0x6660BEEFu ^ (static_cast<uint32_t>(wid) * 2654435761u);
    float fx = static_cast<float>(x);
    float fz = static_cast<float>(z);

    float bnoise = fbm2d(fx * 0.015f, fz * 0.015f, 3, sb ^ 0x1111u);
    // 0 = Nether Wastes, 1 = Soul Sand Valley, 2 = Crimson Forest, 3 = Warped Forest, 4 = Basalt Deltas
    uint8_t nbiome = 0;
    if (bnoise < -0.35f)      nbiome = 1;
    else if (bnoise < -0.10f) nbiome = 4;
    else if (bnoise > 0.35f)  nbiome = 3;
    else if (bnoise > 0.10f)  nbiome = 2;

    size_t area = static_cast<size_t>(pool.size_x) * pool.size_z;
    pool.biomes[base_world_slot(pool, wid, mc::DIM_NETHER) * area + static_cast<size_t>(z) * pool.size_x + x] = nbiome;

    int lava_level = 18;
    int top_y = pool.size_y - 1;
    uint8_t floor_h = static_cast<uint8_t>(lava_level + 2);

    for (int y = 0; y < pool.size_y; ++y) {
        size_t idx = base_voxel_index(pool, wid, x, y, z, mc::DIM_NETHER);
        uint16_t bid = BlockId::AIR;
        uint8_t meta = 0;

        if (y == 0 || y == top_y) {
            bid = BlockId::BEDROCK;
        } else if (y < 4 || y > top_y - 4) {
            int dist = (y < 4) ? y : (top_y - y);
            bid = ((hash3i(x, y, z, sb) % static_cast<uint32_t>(dist + 1)) == 0u) ? BlockId::BEDROCK : BlockId::NETHERRACK;
        } else {
            // Large horizontal Nether caverns between y=18 and y=top_y-12
            float ny_norm = static_cast<float>(y) / static_cast<float>(pool.size_y);
            float arch = 1.0f - 4.0f * (ny_norm - 0.5f) * (ny_norm - 0.5f); // Peaks at middle Y
            float n3 = fbm3d(fx * 0.045f, static_cast<float>(y) * 0.06f, fz * 0.045f, 3, sb ^ 0x3333u);
            float density = n3 + 0.32f - arch * 0.72f;

            // Keep center area walkable above lava
            float cx = fx - static_cast<float>(pool.size_x) * 0.5f;
            float cz = fz - static_cast<float>(pool.size_z) * 0.5f;
            if (cx * cx + cz * cz < 100.0f && y >= 22 && y <= 26) density = 0.5f;
            if (cx * cx + cz * cz < 100.0f && y >= 27 && y <= 36) density = -0.5f;

            if (density > 0.0f) {
                uint32_t h = hash3i(x, y, z, sb ^ 0x7777u) % 1000u;
                if (y <= 18 && h < 4u) {
                    bid = BlockId::ANCIENT_DEBRIS;
                } else if (h >= 4u && h < 24u) {
                    bid = BlockId::NETHER_QUARTZ_ORE;
                } else if (h >= 24u && h < 38u) {
                    bid = BlockId::NETHER_GOLD_ORE;
                } else if (nbiome == 4) {
                    bid = (h < 500u) ? BlockId::BASALT : BlockId::BLACKSTONE;
                } else if (nbiome == 1 && y < 34) {
                    bid = (h < 500u) ? BlockId::SOUL_SAND : BlockId::SOUL_SOIL;
                } else {
                    bid = BlockId::NETHERRACK;
                }
            } else if (y <= lava_level) {
                bid = BlockId::LAVA;
                meta = mc::FLUID_SOURCE;
            }
        }
        pool.blocks[idx] = bid;
        pool.meta[idx]   = meta;
    }

    // Surface dressing (Nylium, Glowstone on ceilings, Soul Fire) & walkable height
    for (int y = 20; y < pool.size_y - 6; ++y) {
        size_t idx = base_voxel_index(pool, wid, x, y, z, mc::DIM_NETHER);
        size_t up  = base_voxel_index(pool, wid, x, y + 1, z, mc::DIM_NETHER);
        size_t dn  = base_voxel_index(pool, wid, x, y - 1, z, mc::DIM_NETHER);
        if (pool.blocks[idx] == BlockId::NETHERRACK && pool.blocks[up] == BlockId::AIR) {
            if (nbiome == 2) pool.blocks[idx] = BlockId::CRIMSON_NYLIUM;
            else if (nbiome == 3) pool.blocks[idx] = BlockId::WARPED_NYLIUM;
            floor_h = static_cast<uint8_t>(y + 1);
        } else if (pool.blocks[idx] == BlockId::NETHERRACK && pool.blocks[dn] == BlockId::AIR && y > 45) {
            if ((hash3i(x, y, z, sb ^ 0x9999u) % 60u) == 0u) {
                pool.blocks[dn] = BlockId::GLOWSTONE;
            }
        }
    }
    pool.heightmap[base_world_slot(pool, wid, mc::DIM_NETHER) * area + static_cast<size_t>(z) * pool.size_x + x] = floor_h;
    (void)reg;
}

MCCUDA_HD_FN void worldgen_end_column(
    BaseWorldPool pool,
    const RegistryTables& reg,
    int wid,
    int x,
    int z,
    uint64_t seed)
{
    uint32_t sb = static_cast<uint32_t>(seed ^ (seed >> 32)) ^ 0xE4D01234u ^ (static_cast<uint32_t>(wid) * 7919u);
    float cx = static_cast<float>(x) - static_cast<float>(pool.size_x) * 0.5f;
    float cz = static_cast<float>(z) - static_cast<float>(pool.size_z) * 0.5f;
    float dist = sqrtf(cx * cx + cz * cz);
    float rad = fminf(static_cast<float>(pool.size_x), static_cast<float>(pool.size_z)) * 0.42f;

    int base_top = pool.sea_level;
    uint8_t sky_h = 0;

    for (int y = 0; y < pool.size_y; ++y) {
        size_t idx = base_voxel_index(pool, wid, x, y, z, mc::DIM_END);
        uint16_t bid = BlockId::AIR;

        if (dist < rad) {
            float edge = 1.0f - (dist / rad);
            float n = fbm2d(static_cast<float>(x) * 0.05f, static_cast<float>(z) * 0.05f, 3, sb);
            int top_h = base_top + static_cast<int>(n * 4.0f + edge * 3.0f);
            int bot_h = base_top - static_cast<int>(edge * 16.0f + 2.0f + n * 4.0f);
            if (bot_h < 4) bot_h = 4;
            if (y >= bot_h && y <= top_h) {
                bid = BlockId::END_STONE;
                sky_h = static_cast<uint8_t>(y + 1);
            }
        }
        pool.blocks[idx] = bid;
        pool.meta[idx]   = 0;
    }

    size_t area = static_cast<size_t>(pool.size_x) * pool.size_z;
    pool.biomes[base_world_slot(pool, wid, mc::DIM_END) * area + static_cast<size_t>(z) * pool.size_x + x] = 0;
    pool.heightmap[base_world_slot(pool, wid, mc::DIM_END) * area + static_cast<size_t>(z) * pool.size_x + x] = sky_h;
    (void)reg;
}

// ============================================================================
// Procedural Vanilla Structures (Village Blacksmith, Ruined Portal, Stronghold,
// Nether Fortress, End 10 Obsidian Pillars + Exit Fountain)
// ============================================================================

MCCUDA_HD void set_base_safe(BaseWorldPool& pool, int wid, uint8_t dim, int x, int y, int z, uint16_t bid, uint8_t meta = 0) {
    if (!world_in_bounds(pool, x, y, z)) return;
    size_t idx = base_voxel_index(pool, wid, x, y, z, dim);
    pool.blocks[idx] = bid;
    pool.meta[idx]   = meta;
}

MCCUDA_HD_FN void worldgen_structures(
    BaseWorldPool pool,
    const RegistryTables& reg,
    int wid,
    uint64_t seed)
{
    int cx = pool.size_x / 2;
    int cz = pool.size_z / 2;

    // ---- 1. OVERWORLD STRUCTURES (dim = 0) ----
    {
        // 1A. Village Blacksmith House (offset +10, +8)
        int vx = clampi(cx + 10, 6, pool.size_x - 10);
        int vz = clampi(cz + 8,  6, pool.size_z - 10);
        int vy = world_get_sky_height(pool, wid, vx + 3, vz + 3, mc::DIM_OVERWORLD);
        if (vy > pool.sea_level && vy < pool.size_y - 10) {
            for (int dx = 0; dx < 7; ++dx) {
                for (int dz = 0; dz < 6; ++dz) {
                    // Cobblestone foundation
                    for (int fy = vy - 3; fy <= vy; ++fy)
                        set_base_safe(pool, wid, mc::DIM_OVERWORLD, vx + dx, fy, vz + dz, BlockId::COBBLESTONE);
                    // Interior air
                    for (int dy = 1; dy <= 3; ++dy)
                        set_base_safe(pool, wid, mc::DIM_OVERWORLD, vx + dx, vy + dy, vz + dz, BlockId::AIR);
                    // Roof
                    set_base_safe(pool, wid, mc::DIM_OVERWORLD, vx + dx, vy + 4, vz + dz, BlockId::STONE_SLAB);
                }
            }
            // Walls & Corner Logs
            for (int dy = 1; dy <= 3; ++dy) {
                for (int dx = 0; dx < 7; ++dx) {
                    set_base_safe(pool, wid, mc::DIM_OVERWORLD, vx + dx, vy + dy, vz,     BlockId::OAK_PLANKS);
                    set_base_safe(pool, wid, mc::DIM_OVERWORLD, vx + dx, vy + dy, vz + 5, BlockId::OAK_PLANKS);
                }
                for (int dz = 0; dz < 6; ++dz) {
                    set_base_safe(pool, wid, mc::DIM_OVERWORLD, vx,     vy + dy, vz + dz, BlockId::OAK_PLANKS);
                    set_base_safe(pool, wid, mc::DIM_OVERWORLD, vx + 6, vy + dy, vz + dz, BlockId::OAK_PLANKS);
                }
                set_base_safe(pool, wid, mc::DIM_OVERWORLD, vx,     vy + dy, vz,     BlockId::OAK_LOG);
                set_base_safe(pool, wid, mc::DIM_OVERWORLD, vx + 6, vy + dy, vz,     BlockId::OAK_LOG);
                set_base_safe(pool, wid, mc::DIM_OVERWORLD, vx,     vy + dy, vz + 5, BlockId::OAK_LOG);
                set_base_safe(pool, wid, mc::DIM_OVERWORLD, vx + 6, vy + dy, vz + 5, BlockId::OAK_LOG);
            }
            // Doorway & Blacksmith Utility Blocks
            set_base_safe(pool, wid, mc::DIM_OVERWORLD, vx + 3, vy + 1, vz, BlockId::OAK_DOOR, 0);
            set_base_safe(pool, wid, mc::DIM_OVERWORLD, vx + 3, vy + 2, vz, BlockId::AIR, 0);
            set_base_safe(pool, wid, mc::DIM_OVERWORLD, vx + 1, vy + 1, vz + 4, BlockId::CRAFTING_TABLE);
            set_base_safe(pool, wid, mc::DIM_OVERWORLD, vx + 2, vy + 1, vz + 4, BlockId::FURNACE);
            set_base_safe(pool, wid, mc::DIM_OVERWORLD, vx + 4, vy + 1, vz + 4, BlockId::CHEST);
            set_base_safe(pool, wid, mc::DIM_OVERWORLD, vx + 5, vy + 1, vz + 4, BlockId::ANVIL);
        }

        // 1B. Ruined Nether Portal (offset -12, +8)
        int rx = clampi(cx - 12, 4, pool.size_x - 8);
        int rz = clampi(cz + 8,  4, pool.size_z - 8);
        int ry = world_get_sky_height(pool, wid, rx + 2, rz + 1, mc::DIM_OVERWORLD);
        if (ry > pool.sea_level && ry < pool.size_y - 10) {
            for (int dx = 0; dx < 4; ++dx)
                set_base_safe(pool, wid, mc::DIM_OVERWORLD, rx + dx, ry, rz, BlockId::OBSIDIAN);
            for (int dy = 1; dy <= 4; ++dy) {
                set_base_safe(pool, wid, mc::DIM_OVERWORLD, rx,     ry + dy, rz, BlockId::OBSIDIAN);
                set_base_safe(pool, wid, mc::DIM_OVERWORLD, rx + 3, ry + dy, rz, BlockId::OBSIDIAN);
                set_base_safe(pool, wid, mc::DIM_OVERWORLD, rx + 1, ry + dy, rz, BlockId::AIR);
                set_base_safe(pool, wid, mc::DIM_OVERWORLD, rx + 2, ry + dy, rz, BlockId::AIR);
            }
            set_base_safe(pool, wid, mc::DIM_OVERWORLD, rx + 1, ry + 4, rz, BlockId::OBSIDIAN);
            set_base_safe(pool, wid, mc::DIM_OVERWORLD, rx + 2, ry + 4, rz, BlockId::OBSIDIAN);
            set_base_safe(pool, wid, mc::DIM_OVERWORLD, rx + 1, ry + 5, rz, BlockId::GOLD_BLOCK);
            set_base_safe(pool, wid, mc::DIM_OVERWORLD, rx + 4, ry + 1, rz, BlockId::CHEST);
        }

        // 1C. Underground Stronghold End Portal Room (y = 14)
        int sx = clampi(cx - 6, 6, pool.size_x - 10);
        int sz = clampi(cz - 10, 6, pool.size_z - 10);
        int sy = 14;
        if (sy + 6 < pool.size_y) {
            for (int dx = 0; dx < 7; ++dx) {
                for (int dz = 0; dz < 7; ++dz) {
                    for (int dy = 0; dy <= 5; ++dy) {
                        bool wall = (dx == 0 || dx == 6 || dz == 0 || dz == 6 || dy == 0 || dy == 5);
                        set_base_safe(pool, wid, mc::DIM_OVERWORLD, sx + dx, sy + dy, sz + dz,
                                      wall ? BlockId::STONE_BRICKS : BlockId::AIR);
                    }
                }
            }
            // 3x3 End Portal framed by 12 End Portal Frames
            for (int i = 2; i <= 4; ++i) {
                set_base_safe(pool, wid, mc::DIM_OVERWORLD, sx + i, sy + 1, sz + 1, BlockId::END_PORTAL_FRAME);
                set_base_safe(pool, wid, mc::DIM_OVERWORLD, sx + i, sy + 1, sz + 5, BlockId::END_PORTAL_FRAME);
                set_base_safe(pool, wid, mc::DIM_OVERWORLD, sx + 1, sy + 1, sz + i, BlockId::END_PORTAL_FRAME);
                set_base_safe(pool, wid, mc::DIM_OVERWORLD, sx + 5, sy + 1, sz + i, BlockId::END_PORTAL_FRAME);
            }
            for (int px = 2; px <= 4; ++px)
                for (int pz = 2; pz <= 4; ++pz)
                    set_base_safe(pool, wid, mc::DIM_OVERWORLD, sx + px, sy + 1, sz + pz, BlockId::END_PORTAL);
        }

        // 1D. Underground Ancient City / Trial Chamber Vault (Sculk + Copper + Heavy Core Chest at y=14)
        int ax = clampi(cx + 12, 4, pool.size_x - 8);
        int az = clampi(cz - 12, 4, pool.size_z - 8);
        int ay = 14;
        if (ay + 6 < pool.size_y) {
            for (int dx = 0; dx < 6; ++dx)
                for (int dz = 0; dz < 6; ++dz)
                    for (int dy = 0; dy <= 4; ++dy) {
                        bool wall = (dx == 0 || dx == 5 || dz == 0 || dz == 5 || dy == 0 || dy == 4);
                        uint16_t b = wall ? ((dy == 0 && (dx + dz) % 2 == 0) ? BlockId::SCULK : BlockId::DEEPSLATE_TILES) : BlockId::AIR;
                        set_base_safe(pool, wid, mc::DIM_OVERWORLD, ax + dx, ay + dy, az + dz, b);
                    }
            set_base_safe(pool, wid, mc::DIM_OVERWORLD, ax + 1, ay + 1, az + 1, BlockId::SCULK_CATALYST);
            set_base_safe(pool, wid, mc::DIM_OVERWORLD, ax + 4, ay + 1, az + 4, BlockId::COPPER_BLOCK);
            set_base_safe(pool, wid, mc::DIM_OVERWORLD, ax + 2, ay + 1, az + 2, BlockId::CHEST);
        }

        // 1E. Village Smithing Table & Grindstone & Enchanting Setup in Blacksmith
        if (vy > pool.sea_level && vy < pool.size_y - 10) {
            set_base_safe(pool, wid, mc::DIM_OVERWORLD, vx + 3, vy + 1, vz + 4, BlockId::SMITHING_TABLE);
            set_base_safe(pool, wid, mc::DIM_OVERWORLD, vx + 1, vy + 1, vz + 3, BlockId::GRINDSTONE);
            set_base_safe(pool, wid, mc::DIM_OVERWORLD, vx + 1, vy + 1, vz + 2, BlockId::STONECUTTER);
        }
    }

    // ---- 2. NETHER FORTRESS & BASTION REMNANT (dim = 1) ----
    if (pool.num_dims > mc::DIM_NETHER) {
        int fx = clampi(cx - 5, 4, pool.size_x - 12);
        int fz = clampi(cz - 5, 4, pool.size_z - 12);
        int fy = 26;
        for (int dx = 0; dx < 11; ++dx) {
            for (int dz = 0; dz < 11; ++dz) {
                set_base_safe(pool, wid, mc::DIM_NETHER, fx + dx, fy, fz + dz, BlockId::NETHER_BRICKS);
                for (int dy = 1; dy <= 5; ++dy)
                    set_base_safe(pool, wid, mc::DIM_NETHER, fx + dx, fy + dy, fz + dz, BlockId::AIR);
                if (dx == 0 || dx == 10 || dz == 0 || dz == 10)
                    set_base_safe(pool, wid, mc::DIM_NETHER, fx + dx, fy + 1, fz + dz, BlockId::NETHER_BRICK_FENCE);
            }
        }
        // Blaze spawner & Nether Wart garden & Brewing Stand
        set_base_safe(pool, wid, mc::DIM_NETHER, fx + 5, fy + 1, fz + 5, BlockId::SPAWNER);
        for (int dx = 2; dx <= 4; ++dx) {
            set_base_safe(pool, wid, mc::DIM_NETHER, fx + dx, fy,     fz + 2, BlockId::SOUL_SAND);
            set_base_safe(pool, wid, mc::DIM_NETHER, fx + dx, fy + 1, fz + 2, BlockId::NETHER_WART);
        }
        set_base_safe(pool, wid, mc::DIM_NETHER, fx + 8, fy + 1, fz + 8, BlockId::CHEST);
        set_base_safe(pool, wid, mc::DIM_NETHER, fx + 8, fy + 1, fz + 7, BlockId::BREWING_STAND);

        // 2B. Bastion Remnant Treasure Room (Polished Blackstone + Gilded Blackstone + Gold Blocks + Netherite Template Chest!)
        int bx = clampi(cx + 12, 4, pool.size_x - 10);
        int bz = clampi(cz + 10, 4, pool.size_z - 10);
        int by = 26;
        for (int dx = 0; dx < 7; ++dx) {
            for (int dz = 0; dz < 7; ++dz) {
                set_base_safe(pool, wid, mc::DIM_NETHER, bx + dx, by, bz + dz, BlockId::POLISHED_BLACKSTONE_BRICKS);
                for (int dy = 1; dy <= 5; ++dy) {
                    bool wall = (dx == 0 || dx == 6 || dz == 0 || dz == 6 || dy == 5);
                    set_base_safe(pool, wid, mc::DIM_NETHER, bx + dx, by + dy, bz + dz,
                                  wall ? (((dx + dy + dz) % 5 == 0) ? BlockId::GILDED_BLACKSTONE : BlockId::POLISHED_BLACKSTONE_BRICKS) : BlockId::AIR);
                }
            }
        }
        set_base_safe(pool, wid, mc::DIM_NETHER, bx + 3, by + 1, bz, BlockId::AIR);
        set_base_safe(pool, wid, mc::DIM_NETHER, bx + 3, by + 2, bz, BlockId::AIR);
        set_base_safe(pool, wid, mc::DIM_NETHER, bx + 2, by + 1, bz + 4, BlockId::GOLD_BLOCK);
        set_base_safe(pool, wid, mc::DIM_NETHER, bx + 4, by + 1, bz + 4, BlockId::GOLD_BLOCK);
        set_base_safe(pool, wid, mc::DIM_NETHER, bx + 3, by + 1, bz + 3, BlockId::CHEST);
    }

    // ---- 3. THE END: 10 OBSIDIAN PILLARS & EXIT PORTAL FOUNTAIN (dim = 2) ----
    if (pool.num_dims > mc::DIM_END) {
        int top_y = world_get_sky_height(pool, wid, cx, cz, mc::DIM_END);
        if (top_y < 10) top_y = pool.sea_level + 1;

        // 10 Obsidian Pillars in vanilla circle
        float pr = fminf(static_cast<float>(pool.size_x), static_cast<float>(pool.size_z)) * 0.28f;
        for (int p = 0; p < mc::MAX_CRYSTALS_PER_ENV; ++p) {
            float ang = static_cast<float>(p) * (2.0f * mc::PI_F / 10.0f);
            int px = clampi(cx + static_cast<int>(cosf(ang) * pr), 3, pool.size_x - 4);
            int pz = clampi(cz + static_cast<int>(sinf(ang) * pr), 3, pool.size_z - 4);
            int ph = top_y + 10 + (p % 4) * 3;
            if (ph >= pool.size_y - 4) ph = pool.size_y - 5;

            for (int y = top_y - 4; y <= ph; ++y) {
                for (int dx = -1; dx <= 1; ++dx) {
                    for (int dz = -1; dz <= 1; ++dz) {
                        set_base_safe(pool, wid, mc::DIM_END, px + dx, y, pz + dz, BlockId::OBSIDIAN);
                    }
                }
            }
            set_base_safe(pool, wid, mc::DIM_END, px, ph + 1, pz, BlockId::BEDROCK);
        }

        // Central Exit Portal Bedrock Fountain (inactive until Ender Dragon dies)
        for (int dx = -2; dx <= 2; ++dx) {
            for (int dz = -2; dz <= 2; ++dz) {
                int r2 = dx * dx + dz * dz;
                if (r2 <= 5) {
                    set_base_safe(pool, wid, mc::DIM_END, cx + dx, top_y - 1, cz + dz, BlockId::BEDROCK);
                    if (r2 >= 4) {
                        set_base_safe(pool, wid, mc::DIM_END, cx + dx, top_y, cz + dz, BlockId::BEDROCK);
                    } else {
                        set_base_safe(pool, wid, mc::DIM_END, cx + dx, top_y, cz + dz, BlockId::AIR);
                    }
                }
            }
        }
        for (int dy = 0; dy <= 3; ++dy) {
            set_base_safe(pool, wid, mc::DIM_END, cx, top_y + dy, cz, BlockId::BEDROCK);
        }

        // 3B. End City Outpost & Elytra Ship Platform (Purpur Tower + Elytra Chest!)
        int ex = clampi(cx - 14, 4, pool.size_x - 8);
        int ez = clampi(cz - 14, 4, pool.size_z - 8);
        int ey = pool.sea_level + 6;
        for (int dx = 0; dx < 5; ++dx) {
            for (int dz = 0; dz < 5; ++dz) {
                set_base_safe(pool, wid, mc::DIM_END, ex + dx, ey, ez + dz, BlockId::PURPUR_BLOCK);
                for (int dy = 1; dy <= 4; ++dy) {
                    bool wall = (dx == 0 || dx == 4 || dz == 0 || dz == 4 || dy == 4);
                    set_base_safe(pool, wid, mc::DIM_END, ex + dx, ey + dy, ez + dz, wall ? BlockId::PURPUR_BLOCK : BlockId::AIR);
                }
            }
        }
        set_base_safe(pool, wid, mc::DIM_END, ex + 2, ey + 1, ez, BlockId::AIR);
        set_base_safe(pool, wid, mc::DIM_END, ex + 2, ey + 2, ez, BlockId::AIR);
        set_base_safe(pool, wid, mc::DIM_END, ex + 2, ey + 1, ez + 2, BlockId::CHEST);
    }
    (void)reg; (void)seed;
}

// ============================================================================
// Portal Ignition & Multi-Dimension Teleportation
// ============================================================================

MCCUDA_HD bool try_ignite_nether_portal(
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    int x, int y, int z)
{
    // Check if (x,y,z) is inside a valid >=2x3 Obsidian frame along X or Z axis
    for (int axis = 0; axis < 2; ++axis) {
        int ax = (axis == 0) ? 1 : 0;
        int az = (axis == 0) ? 0 : 1;

        // Find bottom obsidian
        int by = y;
        while (by > 1 && world_get_block(pool, delta, x, by - 1, z) == BlockId::AIR) by--;
        if (world_get_block(pool, delta, x, by - 1, z) != BlockId::OBSIDIAN) continue;

        // Check 2x3 interior starting at (x, by, z) or (x-ax, by, z-az)
        for (int shift = -1; shift <= 0; ++shift) {
            int ox = x + shift * ax;
            int oz = z + shift * az;
            bool ok = true;
            // Bottom & top obsidian
            for (int i = 0; i < 2; ++i) {
                if (world_get_block(pool, delta, ox + i * ax, by - 1, oz + i * az) != BlockId::OBSIDIAN ||
                    world_get_block(pool, delta, ox + i * ax, by + 3, oz + i * az) != BlockId::OBSIDIAN) {
                    ok = false; break;
                }
            }
            // Left & right obsidian walls
            for (int dy = 0; dy < 3 && ok; ++dy) {
                if (world_get_block(pool, delta, ox - ax,     by + dy, oz - az)     != BlockId::OBSIDIAN ||
                    world_get_block(pool, delta, ox + 2 * ax, by + dy, oz + 2 * az) != BlockId::OBSIDIAN) {
                    ok = false; break;
                }
            }
            if (ok) {
                for (int dy = 0; dy < 3; ++dy)
                    for (int i = 0; i < 2; ++i)
                        world_set_block(pool, delta, ox + i * ax, by + dy, oz + i * az, BlockId::NETHER_PORTAL, 0);
                return true;
            }
        }
    }
    return false;
}

MCCUDA_HD void setup_end_crystals(EnvState& env, const BaseWorldPool& pool) {
    int cx = pool.size_x / 2;
    int cz = pool.size_z / 2;
    int top_y = world_get_sky_height(pool, env.base_world_id, cx, cz, mc::DIM_END);
    if (top_y < 10) top_y = pool.sea_level + 1;
    float pr = fminf(static_cast<float>(pool.size_x), static_cast<float>(pool.size_z)) * 0.28f;
    for (int p = 0; p < mc::MAX_CRYSTALS_PER_ENV; ++p) {
        float ang = static_cast<float>(p) * (2.0f * mc::PI_F / 10.0f);
        int px = clampi(cx + static_cast<int>(cosf(ang) * pr), 3, pool.size_x - 4);
        int pz = clampi(cz + static_cast<int>(sinf(ang) * pr), 3, pool.size_z - 4);
        int ph = top_y + 10 + (p % 4) * 3;
        if (ph >= pool.size_y - 4) ph = pool.size_y - 5;
        env.crystals[p] = {static_cast<float>(px) + 0.5f, static_cast<float>(ph) + 2.0f, static_cast<float>(pz) + 0.5f, 1, {0,0,0}};
    }
}

MCCUDA_HD void activate_end_exit_portal(const BaseWorldPool& pool, WorldDeltaView delta) {
    delta.dimension = mc::DIM_END;
    int cx = pool.size_x / 2;
    int cz = pool.size_z / 2;
    int top_y = world_get_sky_height(pool, delta.base_world_id, cx, cz, mc::DIM_END);
    if (top_y < 10) top_y = pool.sea_level + 1;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dz = -1; dz <= 1; ++dz) {
            if (dx == 0 && dz == 0) continue;
            world_set_block(pool, delta, cx + dx, top_y, cz + dz, BlockId::END_PORTAL, 0);
        }
    }
}

MCCUDA_HD void teleport_player_dimension(
    EnvState& env,
    const BaseWorldPool& pool,
    WorldDeltaView& delta,
    const RegistryTables& reg,
    uint8_t target_dim)
{
    if (pool.num_dims <= target_dim) return;
    PlayerState& p = env.player;
    uint8_t prev_dim  = p.dimension;
    p.dimension       = target_dim;
    delta.dimension   = target_dim;
    p.portal_ticks    = 0;
    p.portal_cooldown = 100;
    p.fall_distance   = 0.0f;
    p.vx = p.vy = p.vz = 0.0f;
    env.stats.portals_traversed++;
    env.stats.reward_step += 5.0f;

    int tx = pool.size_x / 2;
    int tz = pool.size_z / 2;
    if (pool.max_chunks > 0) {
        int mc_x = pool.origin_x + fast_floor(p.x);
        int mc_z = pool.origin_z + fast_floor(p.z);
        if (prev_dim == mc::DIM_OVERWORLD && target_dim == mc::DIM_NETHER) {
            tx = floor_div8(mc_x) - pool.origin_x;
            tz = floor_div8(mc_z) - pool.origin_z;
        } else if (prev_dim == mc::DIM_NETHER && target_dim == mc::DIM_OVERWORLD) {
            tx = (mc_x * 8) - pool.origin_x;
            tz = (mc_z * 8) - pool.origin_z;
        }
    }
    int ty = world_get_sky_height(pool, env.base_world_id, tx, tz, target_dim);
    if (target_dim == mc::DIM_NETHER) {
        ty = 27;
        // Safe obsidian platform in Nether
        for (int dx = -1; dx <= 1; ++dx)
            for (int dz = -1; dz <= 1; ++dz) {
                world_set_block(pool, delta, tx + dx, ty - 1, tz + dz, BlockId::OBSIDIAN, 0);
                world_set_block(pool, delta, tx + dx, ty,     tz + dz, BlockId::AIR, 0);
                world_set_block(pool, delta, tx + dx, ty + 1, tz + dz, BlockId::AIR, 0);
            }
        // Build return Nether Portal nearby
        world_set_block(pool, delta, tx + 2, ty, tz, BlockId::NETHER_PORTAL, 0);
    } else if (target_dim == mc::DIM_END) {
        if (ty < 10) ty = pool.sea_level + 1;
        tx = clampi(pool.size_x / 2 + 8, 4, pool.size_x - 5);
        for (int dx = -1; dx <= 1; ++dx)
            for (int dz = -1; dz <= 1; ++dz) {
                world_set_block(pool, delta, tx + dx, ty - 1, tz + dz, BlockId::OBSIDIAN, 0);
                world_set_block(pool, delta, tx + dx, ty,     tz + dz, BlockId::AIR, 0);
                world_set_block(pool, delta, tx + dx, ty + 1, tz + dz, BlockId::AIR, 0);
            }
        // Setup 10 End Crystals if not already defeated
        if (!env.stats.dragon_killed) {
            setup_end_crystals(env, pool);
        }
    } else {
        if (ty < pool.sea_level) ty = pool.sea_level + 1;
        if (prev_dim == mc::DIM_NETHER && pool.max_chunks > 0) {
            // Safe arrival pad when returning from Nether to newly streamed Overworld coords
            for (int dx = -1; dx <= 1; ++dx)
                for (int dz = -1; dz <= 1; ++dz) {
                    world_set_block(pool, delta, tx + dx, ty - 1, tz + dz, BlockId::OBSIDIAN, 0);
                    world_set_block(pool, delta, tx + dx, ty,     tz + dz, BlockId::AIR, 0);
                    world_set_block(pool, delta, tx + dx, ty + 1, tz + dz, BlockId::AIR, 0);
                }
        }
    }

    p.x = static_cast<float>(tx) + 0.5f;
    p.y = static_cast<float>(ty) + 0.05f;
    p.z = static_cast<float>(tz) + 0.5f;
    (void)reg;
}

} // namespace mccuda
