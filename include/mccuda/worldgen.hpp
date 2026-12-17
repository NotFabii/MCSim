#pragma once

#include "mccuda/constants.hpp"
#include "mccuda/math_utils.hpp"
#include "mccuda/world.hpp"
#include "mccuda/generated/ids.hpp"
#include <cstdint>

namespace mccuda {

// ============================================================================
// Pure __host__ __device__ GPU Minecraft 26.3 Overworld Generator
// Column-parallel terrain + 3D caves + biome surface rules + ores + trees
// ============================================================================

MCCUDA_HD uint8_t sample_biome(float temp, float humid, float cont, float erosion, float ridge) {
    if (cont < -0.22f) return mc::BIOME_OCEAN;
    if (fabsf(ridge) < 0.045f && cont < 0.15f) return mc::BIOME_RIVER;
    if (erosion < -0.25f && cont > 0.15f) {
        if (temp < -0.1f) return mc::BIOME_SNOWY_PLAINS;
        return mc::BIOME_MOUNTAINS;
    }
    if (temp > 0.42f) {
        if (humid < -0.1f) return (erosion < 0.0f) ? mc::BIOME_BADLANDS : mc::BIOME_DESERT;
        if (humid < 0.2f)  return mc::BIOME_SAVANNA;
        return mc::BIOME_JUNGLE;
    }
    if (temp < -0.30f) {
        return (humid > 0.05f) ? mc::BIOME_TAIGA : mc::BIOME_SNOWY_PLAINS;
    }
    if (humid > 0.35f) {
        return (cont < 0.02f) ? mc::BIOME_SWAMP : mc::BIOME_FOREST;
    }
    if (humid > 0.12f) return (temp > 0.15f) ? mc::BIOME_CHERRY_GROVE : mc::BIOME_BIRCH_FOREST;
    if (humid < -0.15f) return mc::BIOME_PLAINS;
    return mc::BIOME_FOREST;
}

// Generate one (x, z) column of a base world (designed for 1 CUDA thread per column!)
MCCUDA_HD void worldgen_column(
    BaseWorldPool pool,
    const RegistryTables& reg,
    int wid,
    int x,
    int z,
    uint64_t seed)
{
    uint32_t s_base   = static_cast<uint32_t>(seed ^ (seed >> 32)) + static_cast<uint32_t>(wid) * 2654435761u;
    uint32_t s_temp   = s_base ^ 0x1A2B3C4Du;
    uint32_t s_humid  = s_base ^ 0x5E6F7A8Bu;
    uint32_t s_cont   = s_base ^ 0x9C0D1E2Fu;
    uint32_t s_eros   = s_base ^ 0x3A4B5C6Du;
    uint32_t s_ridge  = s_base ^ 0x7E8F9A0Bu;
    uint32_t s_dens   = s_base ^ 0xB1C2D3E4u;
    uint32_t s_cave1  = s_base ^ 0xF5E6D7C8u;
    uint32_t s_cave2  = s_base ^ 0x13579BDFu;
    uint32_t s_ore    = s_base ^ 0x2468ACE0u;

    float fx = static_cast<float>(x);
    float fz = static_cast<float>(z);

    // Multi-noise 2D climate channels
    float temp    = fbm2d(fx * 0.008f, fz * 0.008f, 3, s_temp);
    float humid   = fbm2d(fx * 0.008f, fz * 0.008f, 3, s_humid);
    float cont    = fbm2d(fx * 0.010f, fz * 0.010f, 4, s_cont);
    float erosion = fbm2d(fx * 0.012f, fz * 0.012f, 3, s_eros);
    float ridge   = fbm2d(fx * 0.016f, fz * 0.016f, 3, s_ridge);

    // Keep world center spawnable land (avoid spawning in middle of deep ocean)
    float cx = fx - static_cast<float>(pool.size_x) * 0.5f;
    float cz = fz - static_cast<float>(pool.size_z) * 0.5f;
    float center_dist = sqrtf(cx * cx + cz * cz);
    if (center_dist < 16.0f) {
        float w = 1.0f - center_dist / 16.0f;
        cont = lerpf(w * 0.7f, cont, 0.25f);
    }

    uint8_t biome = sample_biome(temp, humid, cont, erosion, ridge);
    size_t area = static_cast<size_t>(pool.size_x) * pool.size_z;
    pool.biomes[static_cast<size_t>(wid) * area + static_cast<size_t>(z) * pool.size_x + x] = biome;

    // Target surface height via MC-style continentalness + erosion + ridge spline
    float sea = static_cast<float>(pool.sea_level);
    float base_h = sea + 2.0f + cont * 16.0f;
    if (biome == mc::BIOME_OCEAN) {
        base_h = sea - 10.0f + cont * 12.0f;
    } else if (biome == mc::BIOME_RIVER) {
        base_h = sea - 5.0f;
    } else if (biome == mc::BIOME_MOUNTAINS) {
        base_h = sea + 14.0f + fabsf(ridge) * 26.0f - erosion * 8.0f;
    } else if (biome == mc::BIOME_PLAINS || biome == mc::BIOME_DESERT || biome == mc::BIOME_SAVANNA) {
        base_h = sea + 3.0f + cont * 6.0f + ridge * 3.0f;
    } else {
        base_h = sea + 4.0f + cont * 10.0f + fabsf(ridge) * 7.0f;
    }

    float max_y_f = static_cast<float>(pool.size_y - 6);
    base_h = clampf(base_h, 12.0f, max_y_f);

    int deepslate_y = 20; // Lower strata = deepslate (analogous to Y <= 0 in MC)
    int lava_y      = 8;  // Underground lava flood level

    // Pass 1: 3D density + caves + bedrock + fluids
    int top_solid_y = 0;
    for (int y = 0; y < pool.size_y; ++y) {
        size_t idx = base_voxel_index(pool, wid, x, y, z);
        uint16_t bid = BlockId::AIR;
        uint8_t  meta = 0;

        if (y == 0) {
            bid = BlockId::BEDROCK;
        } else if (y < 4) {
            uint32_t bh = hash3i(x, y, z, s_base);
            if ((bh % static_cast<uint32_t>(y + 1)) == 0u) {
                bid = BlockId::BEDROCK;
            }
        }

        if (bid == BlockId::AIR) {
            // 3D blended density field allowing realistic overhangs & hills
            float d3 = fbm3d(fx * 0.04f, static_cast<float>(y) * 0.055f, fz * 0.04f, 3, s_dens);
            float density = (base_h - static_cast<float>(y)) + d3 * 8.0f;

            if (density > 0.0f) {
                // Carve cheese & spaghetti caves underground (never break bedrock or ocean floor thinly)
                bool carved = false;
                if (y > 4 && y < static_cast<int>(base_h) - 2) {
                    float cheese = fbm3d(fx * 0.045f, static_cast<float>(y) * 0.065f, fz * 0.045f, 2, s_cave1);
                    float spag1  = noise3d(fx * 0.055f, static_cast<float>(y) * 0.07f, fz * 0.055f, s_cave2);
                    float spag2  = noise3d(fx * 0.055f + 31.7f, static_cast<float>(y) * 0.07f, fz * 0.055f - 19.3f, s_cave2 + 7u);
                    if (cheese > 0.44f || (fabsf(spag1) < 0.055f && fabsf(spag2) < 0.055f)) {
                        carved = true;
                    }
                }
                if (carved) {
                    if (y <= lava_y) {
                        bid = BlockId::LAVA;
                        meta = mc::FLUID_SOURCE;
                    } else {
                        bid = BlockId::AIR;
                    }
                } else {
                    bid = (y < deepslate_y) ? BlockId::DEEPSLATE : BlockId::STONE;
                    if (y > top_solid_y) top_solid_y = y;
                }
            } else if (y <= pool.sea_level) {
                bid = BlockId::WATER;
                meta = mc::FLUID_SOURCE;
            }
        }

        pool.blocks[idx] = bid;
        pool.meta[idx] = meta;
    }

    // Pass 2: Surface rules (topsoil + subsoil) & Ores
    int depth_from_surface = -1;
    uint8_t sky_h = 0;
    for (int y = pool.size_y - 1; y >= 1; --y) {
        size_t idx = base_voxel_index(pool, wid, x, y, z);
        uint16_t bid = pool.blocks[idx];

        if (bid == BlockId::STONE || bid == BlockId::DEEPSLATE) {
            depth_from_surface++;
            if (depth_from_surface == 0) {
                // Top surface block
                if (y < pool.sea_level - 1) {
                    pool.blocks[idx] = (biome == mc::BIOME_OCEAN || biome == mc::BIOME_RIVER) ? BlockId::SAND : BlockId::GRAVEL;
                } else if (biome == mc::BIOME_DESERT) {
                    pool.blocks[idx] = BlockId::SAND;
                } else if (biome == mc::BIOME_BADLANDS) {
                    pool.blocks[idx] = BlockId::RED_SAND;
                } else if (biome == mc::BIOME_MOUNTAINS && y > pool.sea_level + 22) {
                    pool.blocks[idx] = BlockId::SNOW_BLOCK;
                } else if (biome == mc::BIOME_MOUNTAINS && y > pool.sea_level + 14) {
                    pool.blocks[idx] = BlockId::STONE;
                } else if (biome == mc::BIOME_TAIGA) {
                    pool.blocks[idx] = (hash3i(x, y, z, s_base) & 3u) == 0u ? BlockId::PODZOL : BlockId::GRASS_BLOCK;
                } else {
                    pool.blocks[idx] = BlockId::GRASS_BLOCK;
                }
            } else if (depth_from_surface <= 3) {
                if (biome == mc::BIOME_DESERT) {
                    pool.blocks[idx] = (depth_from_surface == 3) ? BlockId::SANDSTONE : BlockId::SAND;
                } else if (biome == mc::BIOME_BADLANDS) {
                    pool.blocks[idx] = BlockId::TERRACOTTA;
                } else if (biome != mc::BIOME_MOUNTAINS || y <= pool.sea_level + 14) {
                    pool.blocks[idx] = BlockId::DIRT;
                }
            } else {
                // Authentic MC 26.3 ore generation strata (scaled to world height)
                uint32_t oh = hash3i(x, y, z, s_ore);
                uint32_t roll = oh % 1000u;
                bool is_deep = (bid == BlockId::DEEPSLATE);

                if (y <= 22 && roll < 5u) {
                    pool.blocks[idx] = is_deep ? BlockId::DEEPSLATE_DIAMOND_ORE : BlockId::DIAMOND_ORE;
                } else if (y <= 24 && roll >= 5u && roll < 14u) {
                    pool.blocks[idx] = is_deep ? BlockId::DEEPSLATE_REDSTONE_ORE : BlockId::REDSTONE_ORE;
                } else if (y <= 32 && roll >= 14u && roll < 22u) {
                    pool.blocks[idx] = is_deep ? BlockId::DEEPSLATE_GOLD_ORE : BlockId::GOLD_ORE;
                } else if (y <= 34 && roll >= 22u && roll < 28u) {
                    pool.blocks[idx] = is_deep ? BlockId::DEEPSLATE_LAPIS_ORE : BlockId::LAPIS_ORE;
                } else if (y >= 8 && y <= 68 && roll >= 28u && roll < 48u) {
                    pool.blocks[idx] = is_deep ? BlockId::DEEPSLATE_IRON_ORE : BlockId::IRON_ORE;
                } else if (y >= 24 && y <= 76 && roll >= 48u && roll < 64u) {
                    pool.blocks[idx] = BlockId::COPPER_ORE;
                } else if (y >= 20 && roll >= 64u && roll < 88u) {
                    pool.blocks[idx] = BlockId::COAL_ORE;
                } else if (biome == mc::BIOME_MOUNTAINS && y >= 50 && roll == 90u) {
                    pool.blocks[idx] = BlockId::EMERALD_ORE;
                } else if (roll >= 92u && roll < 104u && y < 56) {
                    pool.blocks[idx] = BlockId::GRAVEL;
                }
            }
        } else if (bid == BlockId::AIR) {
            depth_from_surface = -1;
        }

        if (sky_h == 0 && (reg.blocks[pool.blocks[idx]].flags & BF_SKY_BLOCKING)) {
            sky_h = static_cast<uint8_t>(y + 1 < 255 ? y + 1 : 255);
        }
    }

    // Place snow layer on snowy plains surface
    if (biome == mc::BIOME_SNOWY_PLAINS && sky_h > 1 && sky_h < pool.size_y - 1) {
        size_t below_idx = base_voxel_index(pool, wid, x, sky_h - 1, z);
        size_t cur_idx   = base_voxel_index(pool, wid, x, sky_h, z);
        if (pool.blocks[below_idx] == BlockId::GRASS_BLOCK && pool.blocks[cur_idx] == BlockId::AIR) {
            pool.blocks[cur_idx] = BlockId::SNOW;
        }
    }

    pool.heightmap[static_cast<size_t>(wid) * area + static_cast<size_t>(z) * pool.size_x + x] = sky_h;
}

// Pass 3: Place biome-accurate trees, cacti, flowers, and tall grass (grid-cell parallel to avoid write races!)
MCCUDA_HD void worldgen_feature_cell(
    BaseWorldPool pool,
    const RegistryTables& reg,
    int wid,
    int cell_x,
    int cell_z,
    uint64_t seed)
{
    // Each 6x6 cell places at most 1 tree (max leaf radius 2 -> guaranteed race-free!)
    constexpr int CELL = 6;
    uint32_t s_feat = static_cast<uint32_t>(seed ^ (seed >> 32)) ^ 0xCAFEBABEu ^ (static_cast<uint32_t>(wid) * 7919u);
    uint32_t h = hash3i(cell_x, 0, cell_z, s_feat);

    int tx = cell_x * CELL + 2 + static_cast<int>(h % 2u);
    int tz = cell_z * CELL + 2 + static_cast<int>((h >> 4) % 2u);
    if (tx < 3 || tx >= pool.size_x - 3 || tz < 3 || tz >= pool.size_z - 3) return;

    // Keep exact spawn point clear
    int cx = pool.size_x / 2;
    int cz = pool.size_z / 2;
    if (abs(tx - cx) <= 2 && abs(tz - cz) <= 2) return;

    int ty = world_get_sky_height(pool, wid, tx, tz);
    if (ty <= pool.sea_level || ty >= pool.size_y - 10) return;

    uint16_t ground = pool.blocks[base_voxel_index(pool, wid, tx, ty - 1, tz)];
    uint8_t biome   = world_get_biome(pool, wid, tx, tz);

    uint32_t roll = (h >> 8) % 100u;

    // Desert cactus
    if (biome == mc::BIOME_DESERT && ground == BlockId::SAND) {
        if (roll < 15u) {
            int ch = 2 + static_cast<int>((h >> 16) % 2u);
            for (int dy = 0; dy < ch; ++dy) {
                pool.blocks[base_voxel_index(pool, wid, tx, ty + dy, tz)] = BlockId::CACTUS;
            }
        }
        return;
    }

    if (ground != BlockId::GRASS_BLOCK && ground != BlockId::PODZOL && ground != BlockId::DIRT) return;

    // Tree density by biome
    uint32_t tree_chance = 18u;
    if (biome == mc::BIOME_FOREST || biome == mc::BIOME_BIRCH_FOREST || biome == mc::BIOME_JUNGLE) tree_chance = 68u;
    else if (biome == mc::BIOME_TAIGA || biome == mc::BIOME_CHERRY_GROVE) tree_chance = 55u;
    else if (biome == mc::BIOME_SWAMP || biome == mc::BIOME_SAVANNA) tree_chance = 32u;
    else if (biome == mc::BIOME_PLAINS || biome == mc::BIOME_SNOWY_PLAINS) tree_chance = 10u;
    else if (biome == mc::BIOME_MOUNTAINS) tree_chance = 15u;

    if (roll < tree_chance) {
        uint16_t log_id = BlockId::OAK_LOG;
        uint16_t leaf_id = BlockId::OAK_LEAVES;
        int trunk_h = 4 + static_cast<int>((h >> 16) % 3u);

        if (biome == mc::BIOME_BIRCH_FOREST) {
            log_id = BlockId::BIRCH_LOG; leaf_id = BlockId::BIRCH_LEAVES; trunk_h = 5 + static_cast<int>((h >> 16) % 2u);
        } else if (biome == mc::BIOME_TAIGA) {
            log_id = BlockId::SPRUCE_LOG; leaf_id = BlockId::SPRUCE_LEAVES; trunk_h = 6 + static_cast<int>((h >> 16) % 3u);
        } else if (biome == mc::BIOME_JUNGLE) {
            log_id = BlockId::JUNGLE_LOG; leaf_id = BlockId::JUNGLE_LEAVES; trunk_h = 7 + static_cast<int>((h >> 16) % 3u);
        } else if (biome == mc::BIOME_SAVANNA) {
            log_id = BlockId::ACACIA_LOG; leaf_id = BlockId::ACACIA_LEAVES;
        } else if (biome == mc::BIOME_CHERRY_GROVE) {
            log_id = BlockId::CHERRY_LOG; leaf_id = BlockId::CHERRY_LEAVES;
        }

        // Convert grass under trunk to dirt (exact vanilla behavior)
        pool.blocks[base_voxel_index(pool, wid, tx, ty - 1, tz)] = BlockId::DIRT;

        // Place leaf canopy (radius 2 lower, radius 1 top)
        for (int dy = trunk_h - 2; dy <= trunk_h + 1; ++dy) {
            int rad = (dy >= trunk_h) ? 1 : 2;
            for (int dx = -rad; dx <= rad; ++dx) {
                for (int dz = -rad; dz <= rad; ++dz) {
                    if (dx == 0 && dz == 0 && dy < trunk_h) continue;
                    if (abs(dx) == rad && abs(dz) == rad && dy == trunk_h + 1) continue;
                    size_t lidx = base_voxel_index(pool, wid, tx + dx, ty + dy, tz + dz);
                    if (pool.blocks[lidx] == BlockId::AIR) {
                        pool.blocks[lidx] = leaf_id;
                    }
                }
            }
        }
        // Place trunk logs
        for (int dy = 0; dy < trunk_h; ++dy) {
            pool.blocks[base_voxel_index(pool, wid, tx, ty + dy, tz)] = log_id;
        }
        // Update column heightmap at trunk
        size_t area = static_cast<size_t>(pool.size_x) * pool.size_z;
        pool.heightmap[static_cast<size_t>(wid) * area + static_cast<size_t>(tz) * pool.size_x + tx] =
            static_cast<uint8_t>(ty + trunk_h);
    } else if (roll < tree_chance + 25u) {
        // Tall grass or flower
        size_t idx = base_voxel_index(pool, wid, tx, ty, tz);
        if (pool.blocks[idx] == BlockId::AIR) {
            uint32_t fr = (h >> 20) % 10u;
            if (fr < 7u)      pool.blocks[idx] = BlockId::SHORT_GRASS;
            else if (fr == 7u) pool.blocks[idx] = BlockId::DANDELION;
            else if (fr == 8u) pool.blocks[idx] = BlockId::POPPY;
            else               pool.blocks[idx] = BlockId::PUMPKIN;
        }
    }
    (void)reg;
}

} // namespace mccuda
