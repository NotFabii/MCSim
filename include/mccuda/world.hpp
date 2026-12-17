#pragma once

#include "mccuda/constants.hpp"
#include "mccuda/registry_types.hpp"
#include "mccuda/generated/ids.hpp"
#include <cstdint>

namespace mccuda {

// ============================================================================
// Copy-on-Write GPU Voxel World (Shared Base Worlds + Per-Env Sparse Deltas)
// ============================================================================

struct DeltaEntry {
    uint32_t key;      // Packed (x | (y << 10) | (z << 20)), 0xFFFFFFFF = empty
    uint16_t block_id;
    uint8_t  meta;     // Fluid level (0..15), crop age, door open bit, slab top bit
    uint8_t  occupied;
};

struct ScheduledBlockTick {
    int16_t  x, y, z;
    uint16_t delay_ticks; // 0 = execute this tick
    uint8_t  tick_kind;   // 1 = fluid spread, 2 = falling block, 3 = TNT fuse, 4 = fire
    uint8_t  active;
};

enum BlockTickKind : uint8_t {
    BTICK_NONE     = 0,
    BTICK_FLUID    = 1,
    BTICK_FALLING  = 2,
    BTICK_TNT      = 3,
    BTICK_FIRE     = 4,
    BTICK_REDSTONE = 5,
    BTICK_REPEATER = 6,
    BTICK_BUTTON   = 7,
    BTICK_CROP     = 8,
};

struct BaseWorldPool {
    uint16_t* blocks;     // [num_base_worlds * num_dims * W * H * D]
    uint8_t*  meta;       // [num_base_worlds * num_dims * W * H * D]
    uint8_t*  heightmap;  // [num_base_worlds * num_dims * W * D] (highest sky-blocking Y+1)
    uint8_t*  biomes;     // [num_base_worlds * num_dims * W * D]
    int32_t   num_worlds;
    int32_t   num_dims;   // 3 (Overworld=0, Nether=1, End=2)
    int32_t   size_x;
    int32_t   size_y;
    int32_t   size_z;
    int32_t   sea_level;
};

struct WorldDeltaView {
    DeltaEntry*         entries;       // [DELTA_TABLE_CAPACITY] for this env
    ScheduledBlockTick* tick_queue;    // [MAX_BLOCK_TICKS_PER_ENV] for this env
    uint32_t*           delta_count;   // pointer to per-env count
    int32_t             base_world_id;
    uint8_t             dimension;     // 0=Overworld, 1=Nether, 2=End
};

MCCUDA_HD uint32_t pack_voxel_key(int x, int y, int z, uint8_t dim = 0) {
    return (static_cast<uint32_t>(x) & 0x3FFu)
         | ((static_cast<uint32_t>(y) & 0x3FFu) << 10)
         | ((static_cast<uint32_t>(z) & 0x3FFu) << 20)
         | ((static_cast<uint32_t>(dim) & 0x3u) << 30);
}

MCCUDA_HD uint32_t hash_voxel_key(uint32_t k) {
    k ^= k >> 16;
    k *= 0x7FEB352Du;
    k ^= k >> 15;
    k *= 0x846CA68Bu;
    k ^= k >> 16;
    return k;
}

MCCUDA_HD bool world_in_bounds(const BaseWorldPool& pool, int x, int y, int z) {
    return x >= 0 && x < pool.size_x &&
           y >= 0 && y < pool.size_y &&
           z >= 0 && z < pool.size_z;
}

MCCUDA_HD size_t base_world_slot(const BaseWorldPool& pool, int wid, uint8_t dim = 0) {
    int nd = pool.num_dims > 0 ? pool.num_dims : 1;
    int d  = (static_cast<int>(dim) < nd) ? static_cast<int>(dim) : 0;
    return static_cast<size_t>(wid) * static_cast<size_t>(nd) + static_cast<size_t>(d);
}

MCCUDA_HD size_t base_voxel_index(const BaseWorldPool& pool, int wid, int x, int y, int z, uint8_t dim = 0) {
    size_t vol = static_cast<size_t>(pool.size_x) * pool.size_y * pool.size_z;
    return base_world_slot(pool, wid, dim) * vol
         + (static_cast<size_t>(y) * pool.size_z + static_cast<size_t>(z)) * pool.size_x
         + static_cast<size_t>(x);
}

// O(1) Copy-on-Write voxel query (multi-dimension aware!)
MCCUDA_HD uint16_t world_get_block_and_meta(
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    int x, int y, int z,
    uint8_t* out_meta = nullptr)
{
    if (!world_in_bounds(pool, x, y, z)) {
        if (out_meta) *out_meta = 0;
        if (delta.dimension == mc::DIM_END) return BlockId::AIR;
        return (y < 0) ? BlockId::BEDROCK : BlockId::AIR;
    }

    if (*delta.delta_count > 0) {
        uint32_t key = pack_voxel_key(x, y, z, delta.dimension);
        uint32_t slot = hash_voxel_key(key) & mc::DELTA_TABLE_MASK;
        for (int probe = 0; probe < 32; ++probe) {
            const DeltaEntry& e = delta.entries[(slot + probe) & mc::DELTA_TABLE_MASK];
            if (!e.occupied) break;
            if (e.key == key) {
                if (out_meta) *out_meta = e.meta;
                return e.block_id;
            }
        }
    }

    size_t idx = base_voxel_index(pool, delta.base_world_id, x, y, z, delta.dimension);
    if (out_meta) *out_meta = pool.meta[idx];
    return pool.blocks[idx];
}

MCCUDA_HD uint16_t world_get_block(
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    int x, int y, int z)
{
    return world_get_block_and_meta(pool, delta, x, y, z, nullptr);
}

MCCUDA_HD uint8_t world_get_biome(const BaseWorldPool& pool, int wid, int x, int z, uint8_t dim = 0) {
    int cx = x < 0 ? 0 : (x >= pool.size_x ? pool.size_x - 1 : x);
    int cz = z < 0 ? 0 : (z >= pool.size_z ? pool.size_z - 1 : z);
    size_t area = static_cast<size_t>(pool.size_x) * pool.size_z;
    return pool.biomes[base_world_slot(pool, wid, dim) * area + static_cast<size_t>(cz) * pool.size_x + cx];
}

MCCUDA_HD int world_get_sky_height(const BaseWorldPool& pool, int wid, int x, int z, uint8_t dim = 0) {
    int cx = x < 0 ? 0 : (x >= pool.size_x ? pool.size_x - 1 : x);
    int cz = z < 0 ? 0 : (z >= pool.size_z ? pool.size_z - 1 : z);
    size_t area = static_cast<size_t>(pool.size_x) * pool.size_z;
    return static_cast<int>(pool.heightmap[base_world_slot(pool, wid, dim) * area + static_cast<size_t>(cz) * pool.size_x + cx]);
}

MCCUDA_HD bool world_schedule_tick(
    const WorldDeltaView& delta,
    int x, int y, int z,
    uint16_t delay,
    uint8_t kind)
{
    int free_idx = -1;
    for (int i = 0; i < mc::MAX_BLOCK_TICKS_PER_ENV; ++i) {
        const ScheduledBlockTick& t = delta.tick_queue[i];
        if (t.active) {
            if (t.x == x && t.y == y && t.z == z && t.tick_kind == kind) {
                return true; // already scheduled
            }
        } else if (free_idx < 0) {
            free_idx = i;
        }
    }
    if (free_idx >= 0) {
        delta.tick_queue[free_idx] = {
            static_cast<int16_t>(x), static_cast<int16_t>(y), static_cast<int16_t>(z),
            delay, kind, 1
        };
        return true;
    }
    return false;
}

// O(1) Copy-on-Write voxel mutation
MCCUDA_HD bool world_set_block(
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    int x, int y, int z,
    uint16_t block_id,
    uint8_t meta = 0)
{
    if (!world_in_bounds(pool, x, y, z)) return false;

    uint32_t key = pack_voxel_key(x, y, z, delta.dimension);
    uint32_t slot = hash_voxel_key(key) & mc::DELTA_TABLE_MASK;
    for (int probe = 0; probe < 32; ++probe) {
        DeltaEntry& e = delta.entries[(slot + probe) & mc::DELTA_TABLE_MASK];
        if (!e.occupied) {
            e.key = key;
            e.block_id = block_id;
            e.meta = meta;
            e.occupied = 1;
            (*delta.delta_count)++;
            return true;
        }
        if (e.key == key) {
            e.block_id = block_id;
            e.meta = meta;
            return true;
        }
    }
    return false; // Delta table full
}

// Schedule neighbor updates when a block changes (water/lava spread, falling sand/gravel)
MCCUDA_HD void world_notify_neighbors(
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    const RegistryTables& reg,
    int x, int y, int z)
{
    const int dx[7] = {0, 1, -1, 0, 0, 0, 0};
    const int dy[7] = {0, 0, 0, 1, -1, 0, 0};
    const int dz[7] = {0, 0, 0, 0, 0, 1, -1};
    for (int i = 0; i < 7; ++i) {
        int nx = x + dx[i], ny = y + dy[i], nz = z + dz[i];
        if (!world_in_bounds(pool, nx, ny, nz)) continue;
        uint16_t nb = world_get_block(pool, delta, nx, ny, nz);
        uint8_t beh = reg.blocks[nb].behavior_class;
        if (beh == BEHAVIOR_WATER) {
            world_schedule_tick(delta, nx, ny, nz, 5, BTICK_FLUID);
        } else if (beh == BEHAVIOR_LAVA) {
            world_schedule_tick(delta, nx, ny, nz, 30, BTICK_FLUID);
        } else if (beh == BEHAVIOR_FALLING) {
            world_schedule_tick(delta, nx, ny, nz, 2, BTICK_FALLING);
        } else if (beh == BEHAVIOR_FIRE) {
            world_schedule_tick(delta, nx, ny, nz, 30, BTICK_FIRE);
        } else if (beh == BEHAVIOR_REDSTONE_WIRE || beh == BEHAVIOR_REDSTONE_TORCH ||
                   beh == BEHAVIOR_TNT || beh == BEHAVIOR_DOOR || beh == BEHAVIOR_TRAPDOOR ||
                   nb == BlockId::REPEATER || nb == BlockId::COMPARATOR || nb == BlockId::PISTON ||
                   nb == BlockId::STICKY_PISTON || nb == BlockId::REDSTONE_LAMP || nb == BlockId::DISPENSER ||
                   nb == BlockId::DROPPER || nb == BlockId::OBSERVER) {
            world_schedule_tick(delta, nx, ny, nz, 1, BTICK_REDSTONE);
        }
    }
}

} // namespace mccuda
