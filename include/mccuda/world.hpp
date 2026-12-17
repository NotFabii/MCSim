#pragma once

#include "mccuda/constants.hpp"
#include "mccuda/registry_types.hpp"
#include "mccuda/generated/ids.hpp"
#include <cstdint>

namespace mccuda {

// ============================================================================
// Copy-on-Write GPU Voxel World (Shared Base Worlds + GPU Chunk Cache + Per-Env Deltas)
// ============================================================================

static constexpr int32_t  CHUNK_SIZE            = 16;
static constexpr int32_t  CHUNK_AREA            = 256; // 16 * 16
static constexpr uint64_t CHUNK_KEY_EMPTY       = 0xFFFFFFFFFFFFFFFFULL;
static constexpr uint64_t DELTA_KEY_EMPTY       = 0xFFFFFFFFFFFFFFFFULL;
static constexpr int32_t  WORLD_BORDER_XZ       = 29999984;
static constexpr int32_t  MAX_CHUNK_REQS_STEP   = 256;

struct DeltaEntry {
    uint64_t key;      // Global (x, y, z, dim) packed key; DELTA_KEY_EMPTY = empty
    uint16_t block_id;
    uint8_t  meta;     // Fluid level (0..15), crop age, door open bit, slab top bit
    uint8_t  occupied;
    uint32_t _pad;
};

struct ScheduledBlockTick {
    int32_t  x, z;
    int16_t  y;
    uint16_t delay_ticks; // 0 = execute this tick
    uint8_t  tick_kind;   // 1 = fluid spread, 2 = falling block, 3 = TNT fuse, 4 = fire
    uint8_t  active;
    uint8_t  _pad[2];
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

struct ChunkHashEntry {
    uint64_t key;       // pack_chunk_key(wid, dim, cx, cz), CHUNK_KEY_EMPTY = empty
    int32_t  slot_idx;  // 0..max_chunks-1, or -1 if empty
    uint32_t _pad;
};

struct ChunkGenReq {
    int32_t wid;
    int32_t cx;
    int32_t cz;
    int32_t slot;
    uint8_t dim;
    uint8_t _pad[3];
};

struct BaseWorldPool {
    // Fast-path spawn region [0..size_x) x [0..size_y) x [0..size_z)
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

    // Shared GPU Chunk Cache for seamless infinite 16xHx16 chunk streaming
    uint16_t*       chunk_blocks;    // [max_chunks * 16 * size_y * 16]
    uint8_t*        chunk_meta;      // [max_chunks * 16 * size_y * 16]
    uint8_t*        chunk_heightmap; // [max_chunks * 256]
    uint8_t*        chunk_biomes;    // [max_chunks * 256]
    ChunkHashEntry* chunk_hash;      // [chunk_hash_mask + 1]
    int32_t         max_chunks;      // 0 = fixed-box mode (unit tests), >0 = infinite streaming
    int32_t         chunk_hash_mask; // power-of-2 hash table size - 1
    int32_t         origin_x;        // Real MC world X corresponding to sim x=0
    int32_t         origin_z;        // Real MC world Z corresponding to sim z=0
    int32_t         ow_min_y;        // Real MC world Y corresponding to sim y=0
};

struct WorldDeltaView {
    DeltaEntry*         entries;       // [DELTA_TABLE_CAPACITY] for this env
    ScheduledBlockTick* tick_queue;    // [MAX_BLOCK_TICKS_PER_ENV] for this env
    uint32_t*           delta_count;   // pointer to per-env count
    int32_t             base_world_id;
    uint8_t             dimension;     // 0=Overworld, 1=Nether, 2=End
};

MCCUDA_HD int32_t floor_div16(int32_t v) {
    return (v >= 0) ? (v >> 4) : -(((-v - 1) >> 4) + 1);
}

MCCUDA_HD int32_t floor_div8(int32_t v) {
    return (v >= 0) ? (v >> 3) : -(((-v - 1) >> 3) + 1);
}

MCCUDA_HD uint64_t hash_u64(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// Signed 24-bit X [-8M..+8M], signed 24-bit Z [-8M..+8M], 12-bit Y [0..4095], 2-bit dim [0..3]
MCCUDA_HD uint64_t pack_voxel_key(int x, int y, int z, uint8_t dim = 0) {
    uint64_t ux = static_cast<uint64_t>(x + (1 << 23)) & 0xFFFFFFULL;
    uint64_t uz = static_cast<uint64_t>(z + (1 << 23)) & 0xFFFFFFULL;
    uint64_t uy = static_cast<uint64_t>(y) & 0xFFFULL;
    uint64_t ud = static_cast<uint64_t>(dim & 0x3u);
    return ux | (uz << 24) | (uy << 48) | (ud << 60);
}

MCCUDA_HD uint32_t hash_voxel_key(uint64_t k) {
    return static_cast<uint32_t>(hash_u64(k));
}

// Signed 22-bit chunk X/Z [-2M..+2M chunks = +-33M blocks], 16-bit wid, 2-bit dim
MCCUDA_HD uint64_t pack_chunk_key(int32_t wid, uint8_t dim, int32_t cx, int32_t cz) {
    uint64_t ux = static_cast<uint64_t>(cx + (1 << 21)) & 0x3FFFFFULL;
    uint64_t uz = static_cast<uint64_t>(cz + (1 << 21)) & 0x3FFFFFULL;
    uint64_t uw = static_cast<uint64_t>(wid & 0xFFFF);
    uint64_t ud = static_cast<uint64_t>(dim & 0x3u);
    return ux | (uz << 22) | (uw << 44) | (ud << 60);
}

MCCUDA_HD bool world_in_base_rect(const BaseWorldPool& pool, int x, int z) {
    return x >= 0 && x < pool.size_x && z >= 0 && z < pool.size_z;
}

MCCUDA_HD bool chunk_fully_in_base(const BaseWorldPool& pool, int cx, int cz) {
    int x0 = cx * CHUNK_SIZE;
    int z0 = cz * CHUNK_SIZE;
    return x0 >= 0 && (x0 + CHUNK_SIZE) <= pool.size_x &&
           z0 >= 0 && (z0 + CHUNK_SIZE) <= pool.size_z;
}

MCCUDA_HD bool world_in_bounds(const BaseWorldPool& pool, int x, int y, int z) {
    if (y < 0 || y >= pool.size_y) return false;
    if (pool.max_chunks > 0) {
        return x >= -WORLD_BORDER_XZ && x < WORLD_BORDER_XZ &&
               z >= -WORLD_BORDER_XZ && z < WORLD_BORDER_XZ;
    }
    return x >= 0 && x < pool.size_x && z >= 0 && z < pool.size_z;
}

MCCUDA_HD float world_min_x(const BaseWorldPool& pool, float margin = 0.5f) {
    return (pool.max_chunks > 0) ? (-static_cast<float>(WORLD_BORDER_XZ) + margin) : margin;
}

MCCUDA_HD float world_max_x(const BaseWorldPool& pool, float margin = 0.5f) {
    return (pool.max_chunks > 0) ? (static_cast<float>(WORLD_BORDER_XZ) - margin)
                                 : (static_cast<float>(pool.size_x) - margin);
}

MCCUDA_HD float world_min_z(const BaseWorldPool& pool, float margin = 0.5f) {
    return (pool.max_chunks > 0) ? (-static_cast<float>(WORLD_BORDER_XZ) + margin) : margin;
}

MCCUDA_HD float world_max_z(const BaseWorldPool& pool, float margin = 0.5f) {
    return (pool.max_chunks > 0) ? (static_cast<float>(WORLD_BORDER_XZ) - margin)
                                 : (static_cast<float>(pool.size_z) - margin);
}

MCCUDA_HD int32_t chunk_cache_find(
    const BaseWorldPool& pool,
    int32_t wid, uint8_t dim, int32_t cx, int32_t cz)
{
    if (pool.max_chunks <= 0 || !pool.chunk_hash) return -1;
    uint64_t key  = pack_chunk_key(wid, dim, cx, cz);
    uint32_t mask = static_cast<uint32_t>(pool.chunk_hash_mask);
    uint32_t slot = static_cast<uint32_t>(hash_u64(key)) & mask;
    for (int probe = 0; probe < 64; ++probe) {
        const ChunkHashEntry& e = pool.chunk_hash[(slot + probe) & mask];
        if (e.key == CHUNK_KEY_EMPTY) return -1;
        if (e.key == key) return e.slot_idx;
    }
    return -1;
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

// O(1) Copy-on-Write voxel query (multi-dimension + infinite GPU chunk streaming!)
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
        uint64_t key  = pack_voxel_key(x, y, z, delta.dimension);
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

    if (world_in_base_rect(pool, x, z)) {
        size_t idx = base_voxel_index(pool, delta.base_world_id, x, y, z, delta.dimension);
        if (out_meta) *out_meta = pool.meta[idx];
        return pool.blocks[idx];
    }

    // Streamed 16 x size_y x 16 GPU chunk lookup
    int32_t cx = floor_div16(x);
    int32_t cz = floor_div16(z);
    int32_t cslot = chunk_cache_find(pool, delta.base_world_id, delta.dimension, cx, cz);
    if (cslot >= 0) {
        int32_t lx = x - (cx << 4);
        int32_t lz = z - (cz << 4);
        size_t cvol = static_cast<size_t>(pool.size_y) * CHUNK_AREA;
        size_t idx  = static_cast<size_t>(cslot) * cvol
                    + (static_cast<size_t>(y) * CHUNK_SIZE + static_cast<size_t>(lz)) * CHUNK_SIZE
                    + static_cast<size_t>(lx);
        if (out_meta) *out_meta = pool.chunk_meta[idx];
        return pool.chunk_blocks[idx];
    }

    if (out_meta) *out_meta = 0;
    if (delta.dimension == mc::DIM_END) return BlockId::AIR;
    return (y == 0) ? BlockId::BEDROCK : BlockId::AIR;
}

MCCUDA_HD uint16_t world_get_block(
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    int x, int y, int z)
{
    return world_get_block_and_meta(pool, delta, x, y, z, nullptr);
}

MCCUDA_HD uint8_t world_get_biome(const BaseWorldPool& pool, int wid, int x, int z, uint8_t dim = 0) {
    if (world_in_base_rect(pool, x, z)) {
        size_t area = static_cast<size_t>(pool.size_x) * pool.size_z;
        return pool.biomes[base_world_slot(pool, wid, dim) * area + static_cast<size_t>(z) * pool.size_x + x];
    }
    if (pool.max_chunks > 0) {
        int32_t cx = floor_div16(x);
        int32_t cz = floor_div16(z);
        int32_t cslot = chunk_cache_find(pool, wid, dim, cx, cz);
        if (cslot >= 0) {
            int32_t lx = x - (cx << 4);
            int32_t lz = z - (cz << 4);
            return pool.chunk_biomes[static_cast<size_t>(cslot) * CHUNK_AREA + static_cast<size_t>(lz) * CHUNK_SIZE + lx];
        }
        return (dim == mc::DIM_END) ? 30 : (dim == mc::DIM_NETHER ? 20 : 1);
    }
    int cx = x < 0 ? 0 : (x >= pool.size_x ? pool.size_x - 1 : x);
    int cz = z < 0 ? 0 : (z >= pool.size_z ? pool.size_z - 1 : z);
    size_t area = static_cast<size_t>(pool.size_x) * pool.size_z;
    return pool.biomes[base_world_slot(pool, wid, dim) * area + static_cast<size_t>(cz) * pool.size_x + cx];
}

MCCUDA_HD int world_get_sky_height(const BaseWorldPool& pool, int wid, int x, int z, uint8_t dim = 0) {
    if (world_in_base_rect(pool, x, z)) {
        size_t area = static_cast<size_t>(pool.size_x) * pool.size_z;
        return static_cast<int>(pool.heightmap[base_world_slot(pool, wid, dim) * area + static_cast<size_t>(z) * pool.size_x + x]);
    }
    if (pool.max_chunks > 0) {
        int32_t cx = floor_div16(x);
        int32_t cz = floor_div16(z);
        int32_t cslot = chunk_cache_find(pool, wid, dim, cx, cz);
        if (cslot >= 0) {
            int32_t lx = x - (cx << 4);
            int32_t lz = z - (cz << 4);
            return static_cast<int>(pool.chunk_heightmap[static_cast<size_t>(cslot) * CHUNK_AREA + static_cast<size_t>(lz) * CHUNK_SIZE + lx]);
        }
        return pool.sea_level + 1;
    }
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
            static_cast<int32_t>(x), static_cast<int32_t>(z), static_cast<int16_t>(y),
            delay, kind, 1, {0, 0}
        };
        return true;
    }
    return false;
}

// O(1) Copy-on-Write voxel mutation (supports global coordinates across all streamed chunks!)
MCCUDA_HD bool world_set_block(
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    int x, int y, int z,
    uint16_t block_id,
    uint8_t meta = 0)
{
    if (!world_in_bounds(pool, x, y, z)) return false;

    uint64_t key  = pack_voxel_key(x, y, z, delta.dimension);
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
