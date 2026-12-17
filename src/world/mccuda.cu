#define MCCUDA_EXPORTS
#include "mccuda/api.h"
#include "mccuda/constants.hpp"
#include "mccuda/registry_types.hpp"
#include "mccuda/generated/ids.hpp"
#include "mccuda/world.hpp"
#include "mccuda/worldgen.hpp"
#include "mccuda/dimensions.hpp"
#include "mccuda/state.hpp"
#include "mccuda/step.hpp"

namespace mccuda {
int32_t nr263_verify_gpu_impl(int32_t* out_passed, int32_t* out_failed);
int32_t nr263_generate_set_seed_impl(
    BaseWorldPool pool,
    cudaStream_t stream,
    int32_t world_id,
    int64_t mc_seed,
    int32_t origin_x,
    int32_t origin_z,
    int32_t ow_min_y);
int32_t nr263_alloc_states_gpu_impl(int32_t num_worlds, void** out_d_states);
void    nr263_free_states_gpu_impl(void* d_states);
int32_t nr263_upload_state_gpu_impl(void* d_states, int32_t world_id, int64_t mc_seed, cudaStream_t stream);
int32_t nr263_generate_chunks_batch_impl(
    const void*        d_states,
    const int64_t*     d_world_seeds,
    BaseWorldPool      pool,
    const ChunkGenReq* d_reqs,
    int32_t            num_reqs,
    cudaStream_t       stream);
} // namespace mccuda

#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>

using namespace mccuda;

namespace {

#define CUDA_CHECK_RET(call, ret)                                                  \
    do {                                                                           \
        cudaError_t err__ = (call);                                                \
        if (err__ != cudaSuccess) {                                                \
            fprintf(stderr, "[MCCuda] CUDA error %s:%d: %s\n",                     \
                    __FILE__, __LINE__, cudaGetErrorString(err__));                \
            return (ret);                                                          \
        }                                                                          \
    } while (0)

__global__ void worldgen_columns_kernel(
    BaseWorldPool pool,
    RegistryTables reg,
    uint64_t seed)
{
    int col_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int cols_per_world = pool.size_x * pool.size_z;
    int total_cols = pool.num_worlds * cols_per_world;
    if (col_idx >= total_cols) return;

    int wid = col_idx / cols_per_world;
    int rem = col_idx % cols_per_world;
    int z   = rem / pool.size_x;
    int x   = rem % pool.size_x;

    worldgen_column(pool, reg, wid, x, z, seed);
    if (pool.num_dims > mc::DIM_NETHER) {
        worldgen_nether_column(pool, reg, wid, x, z, seed);
    }
    if (pool.num_dims > mc::DIM_END) {
        worldgen_end_column(pool, reg, wid, x, z, seed);
    }
}

__global__ void worldgen_structures_kernel(
    BaseWorldPool pool,
    RegistryTables reg,
    uint64_t seed)
{
    int wid = blockIdx.x * blockDim.x + threadIdx.x;
    if (wid >= pool.num_worlds) return;
    worldgen_structures(pool, reg, wid, seed);
}

__global__ void worldgen_features_kernel(
    BaseWorldPool pool,
    RegistryTables reg,
    uint64_t seed)
{
    constexpr int CELL = 6;
    int cells_x = pool.size_x / CELL;
    int cells_z = pool.size_z / CELL;
    int cells_per_world = cells_x * cells_z;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pool.num_worlds * cells_per_world) return;

    int wid = idx / cells_per_world;
    int rem = idx % cells_per_world;
    int cz  = rem / cells_x;
    int cx  = rem % cells_x;

    worldgen_feature_cell(pool, reg, wid, cx, cz, seed);
}

__global__ void reset_envs_kernel(
    EnvState*           envs,
    DeltaEntry*         all_deltas,
    ScheduledBlockTick* all_ticks,
    BaseWorldPool       pool,
    RegistryTables      reg,
    SimConfig           cfg,
    int32_t             num_envs,
    uint64_t            seed,
    const uint8_t*      reset_mask,
    float*              out_player_obs,
    int16_t*            out_voxel_obs,
    float*              out_entity_obs)
{
    int env_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (env_id >= num_envs) return;
    if (reset_mask && !reset_mask[env_id]) return;

    EnvState& env = envs[env_id];
    WorldDeltaView delta{
        all_deltas + static_cast<size_t>(env_id) * mc::DELTA_TABLE_CAPACITY,
        all_ticks  + static_cast<size_t>(env_id) * mc::MAX_BLOCK_TICKS_PER_ENV,
        &env.delta_count,
        0,
        mc::DIM_OVERWORLD
    };

    reset_env(env, pool, delta, reg, cfg, env_id, seed);
    delta.base_world_id = env.base_world_id;
    delta.dimension     = env.player.dimension;

    float*   p_obs = out_player_obs ? (out_player_obs + static_cast<size_t>(env_id) * mc::OBS_PLAYER_DIM) : nullptr;
    int16_t* v_obs = out_voxel_obs  ? (out_voxel_obs  + static_cast<size_t>(env_id) * mc::OBS_VOXEL_COUNT) : nullptr;
    float*   e_obs = out_entity_obs ? (out_entity_obs + static_cast<size_t>(env_id) * mc::OBS_NEAREST_ENTITIES * mc::OBS_ENTITY_FEAT_DIM) : nullptr;
    build_observations(env, pool, delta, reg, p_obs, v_obs, e_obs);
}

__global__ void get_stats_kernel(
    const EnvState* envs,
    int32_t         num_envs,
    float*          out_stats)
{
    int env_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (env_id >= num_envs) return;
    const EnvStats& s = envs[env_id].stats;
    float* dst = out_stats + static_cast<size_t>(env_id) * mc::STATS_DIM;
    dst[0]  = static_cast<float>(s.blocks_mined);
    dst[1]  = static_cast<float>(s.blocks_placed);
    dst[2]  = static_cast<float>(s.items_crafted);
    dst[3]  = static_cast<float>(s.items_smelted);
    dst[4]  = static_cast<float>(s.mobs_killed);
    dst[5]  = static_cast<float>(s.items_picked_up);
    dst[6]  = static_cast<float>(s.items_enchanted);
    dst[7]  = static_cast<float>(s.potions_brewed);
    dst[8]  = static_cast<float>(s.trades_completed);
    dst[9]  = static_cast<float>(s.portals_traversed);
    dst[10] = static_cast<float>(s.piglin_barters);
    dst[11] = static_cast<float>(s.netherite_upgrades);
    dst[12] = static_cast<float>(s.raids_won);
    dst[13] = static_cast<float>(s.dragon_killed);
    dst[14] = s.damage_dealt;
    dst[15] = s.damage_taken;
}

__global__ void craft_mask_kernel(
    const EnvState*     envs,
    DeltaEntry*         all_deltas,
    ScheduledBlockTick* all_ticks,
    BaseWorldPool       pool,
    RegistryTables      reg,
    int32_t             num_envs,
    const int16_t*      recipe_ids,
    int32_t             num_candidates,
    uint8_t*            out_mask)
{
    int env_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (env_id >= num_envs) return;

    const EnvState& env = envs[env_id];
    WorldDeltaView delta{
        all_deltas + static_cast<size_t>(env_id) * mc::DELTA_TABLE_CAPACITY,
        all_ticks  + static_cast<size_t>(env_id) * mc::MAX_BLOCK_TICKS_PER_ENV,
        const_cast<uint32_t*>(&env.delta_count),
        env.base_world_id,
        env.player.dimension
    };
    const bool near_table = has_nearby_block_behavior(pool, delta, reg, env.player, BEHAVIOR_CRAFTING_TABLE, 4);
    uint8_t* dst = out_mask + static_cast<size_t>(env_id) * num_candidates;

    for (int k = 0; k < num_candidates; ++k) {
        int rid = static_cast<int>(recipe_ids[k]);
        if (rid < 0) {
            dst[k] = 1; // No-op is always valid
            continue;
        }
        if (rid >= reg.num_recipes) {
            dst[k] = 0;
            continue;
        }
        const CraftingRecipe& r = reg.recipes[rid];
        if (r.needs_table && !near_table) {
            dst[k] = 0;
            continue;
        }
        uint8_t ok = 1;
        for (int i = 0; i < r.num_ingredients; ++i) {
            if (inv_count_matching(env.player, reg, r.ing[i].item_id, r.ing[i].tag_bit) < r.ing[i].count) {
                ok = 0;
                break;
            }
        }
        dst[k] = ok;
    }
}

__global__ void step_envs_kernel(
    EnvState*           envs,
    DeltaEntry*         all_deltas,
    ScheduledBlockTick* all_ticks,
    BaseWorldPool       pool,
    RegistryTables      reg,
    SimConfig           cfg,
    int32_t             num_envs,
    const int16_t*      act_disc,
    const float*        act_aim,
    float*              out_player_obs,
    int16_t*            out_voxel_obs,
    float*              out_entity_obs,
    float*              out_rewards,
    uint8_t*            out_dones)
{
    int env_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (env_id >= num_envs) return;

    EnvState& env = envs[env_id];
    WorldDeltaView delta{
        all_deltas + static_cast<size_t>(env_id) * mc::DELTA_TABLE_CAPACITY,
        all_ticks  + static_cast<size_t>(env_id) * mc::MAX_BLOCK_TICKS_PER_ENV,
        &env.delta_count,
        env.base_world_id,
        env.player.dimension
    };

    ActionInput act{};
    if (act_disc) {
        const int16_t* ad = act_disc + static_cast<size_t>(env_id) * mc::ACTION_DISC_DIM;
        act.forward      = static_cast<int8_t>(ad[0]);
        act.strafe       = static_cast<int8_t>(ad[1]);
        act.jump         = static_cast<int8_t>(ad[2]);
        act.sprint       = static_cast<int8_t>(ad[3]);
        act.sneak        = static_cast<int8_t>(ad[4]);
        act.attack_mine  = static_cast<int8_t>(ad[5]);
        act.use_place    = static_cast<int8_t>(ad[6]);
        act.hotbar_slot  = static_cast<int8_t>(ad[7]);
        act.craft_recipe = ad[8];
        act.interact     = static_cast<int8_t>(ad[9]);
    } else {
        act.hotbar_slot  = -1;
        act.craft_recipe = -1;
    }
    if (act_aim) {
        const float* aa = act_aim + static_cast<size_t>(env_id) * mc::ACTION_AIM_DIM;
        act.delta_yaw   = aa[0];
        act.delta_pitch = aa[1];
    }

    float*   p_obs = out_player_obs ? (out_player_obs + static_cast<size_t>(env_id) * mc::OBS_PLAYER_DIM) : nullptr;
    int16_t* v_obs = out_voxel_obs  ? (out_voxel_obs  + static_cast<size_t>(env_id) * mc::OBS_VOXEL_COUNT) : nullptr;
    float*   e_obs = out_entity_obs ? (out_entity_obs + static_cast<size_t>(env_id) * mc::OBS_NEAREST_ENTITIES * mc::OBS_ENTITY_FEAT_DIM) : nullptr;
    float*   rew   = out_rewards    ? (out_rewards + env_id) : nullptr;
    uint8_t* done  = out_dones      ? (out_dones + env_id)   : nullptr;

    step_env(env, pool, delta, reg, cfg, act, env_id, p_obs, v_obs, e_obs, rew, done);
}

__global__ void give_item_kernel(EnvState* envs, RegistryTables reg, int32_t env_id, uint16_t item_id, uint8_t count) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        inv_add_item(envs[env_id].player, reg, item_id, count);
    }
}

__global__ void spawn_mob_kernel(EnvState* envs, RegistryTables reg, int32_t env_id, uint16_t etype, float x, float y, float z) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        spawn_mob(envs[env_id], reg, etype, x, y, z);
    }
}

__global__ void set_player_pos_kernel(EnvState* envs, int32_t env_id, uint8_t dim, float x, float y, float z) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        PlayerState& p = envs[env_id].player;
        p.dimension = dim;
        p.x = x; p.y = y; p.z = z;
        p.vx = 0.0f; p.vy = 0.0f; p.vz = 0.0f;
        p.fall_distance = 0.0f;
    }
}

__global__ void recompute_heightmap_kernel(BaseWorldPool pool, RegistryTables reg, int32_t world_id, uint8_t dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int area = pool.size_x * pool.size_z;
    if (idx >= area) return;
    int x = idx % pool.size_x;
    int z = idx / pool.size_x;
    size_t slot = base_world_slot(pool, world_id, dim);
    size_t vol = static_cast<size_t>(pool.size_x) * pool.size_y * pool.size_z;
    const uint16_t* blocks = pool.blocks + slot * vol;
    int top_y = 1;
    for (int y = pool.size_y - 1; y >= 0; --y) {
        uint16_t bid = blocks[(static_cast<size_t>(y) * pool.size_z + z) * pool.size_x + x];
        if (bid != BlockId::AIR && !(reg.blocks[bid].flags & BF_AIR)) {
            top_y = y + 1;
            break;
        }
    }
    if (top_y > 255) top_y = 255;
    pool.heightmap[slot * static_cast<size_t>(area) + idx] = static_cast<uint8_t>(top_y);
}

SimConfig to_sim_config(const MCCudaConfig* c) {
    if (!c) return SimConfig::default_survival();
    SimConfig s{};
    s.world_size_x        = c->world_size_x > 16 ? c->world_size_x : 64;
    s.world_size_y        = c->world_size_y > 16 ? c->world_size_y : 96;
    s.world_size_z        = c->world_size_z > 16 ? c->world_size_z : 64;
    s.sea_level           = c->sea_level > 4 ? c->sea_level : (s.world_size_y / 2 - 4);
    s.num_base_worlds     = c->num_base_worlds > 0 ? c->num_base_worlds : 16;
    s.max_episode_ticks   = c->max_episode_ticks;
    s.initial_mobs        = c->initial_mobs;
    s.world_seed          = c->world_seed;
    s.max_turn_deg        = c->max_turn_deg > 0.0f ? c->max_turn_deg : 30.0f;
    s.enable_mob_spawning = c->enable_mob_spawning;
    s.enable_hunger       = c->enable_hunger;
    s.enable_day_cycle    = c->enable_day_cycle;
    s.enable_block_ticks  = c->enable_block_ticks;
    s.enable_auto_reset   = c->enable_auto_reset;
    s.difficulty          = c->difficulty;
    s.reward_preset       = c->reward_preset;
    s.worldgen_mode       = c->worldgen_mode;
    return s;
}

static constexpr int32_t CHUNK_DEDUP_SIZE = 1024;
static constexpr int32_t CHUNK_DEDUP_MASK = CHUNK_DEDUP_SIZE - 1;
static constexpr int32_t CHUNK_STREAM_RADIUS = 2; // 5x5 chunks = 32..48 blocks around every agent

__global__ void scan_missing_chunks_kernel(
    const EnvState* envs,
    BaseWorldPool   pool,
    int32_t         num_envs,
    uint64_t*       dedup_keys,
    ChunkGenReq*    req_queue,
    int32_t*        req_count)
{
    int env_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (env_id >= num_envs) return;
    if (pool.max_chunks <= 0) return;

    const EnvState& env = envs[env_id];
    const int32_t wid = env.base_world_id;
    const uint8_t dim = env.player.dimension;
    if (wid < 0 || wid >= pool.num_worlds || dim >= pool.num_dims) return;

    const int32_t pcx = floor_div16(fast_floor(env.player.x));
    const int32_t pcz = floor_div16(fast_floor(env.player.z));

    for (int32_t dz = -CHUNK_STREAM_RADIUS; dz <= CHUNK_STREAM_RADIUS; ++dz) {
        for (int32_t dx = -CHUNK_STREAM_RADIUS; dx <= CHUNK_STREAM_RADIUS; ++dx) {
            int32_t cx = pcx + dx;
            int32_t cz = pcz + dz;
            if (chunk_fully_in_base(pool, cx, cz)) continue;
            if (chunk_cache_find(pool, wid, dim, cx, cz) >= 0) continue;

            uint64_t key = pack_chunk_key(wid, dim, cx, cz);
            uint32_t slot = static_cast<uint32_t>(hash_u64(key)) & CHUNK_DEDUP_MASK;
            bool claimed = false;
            for (int probe = 0; probe < 32; ++probe) {
                uint32_t idx = (slot + probe) & CHUNK_DEDUP_MASK;
                unsigned long long prev = atomicCAS(
                    reinterpret_cast<unsigned long long*>(&dedup_keys[idx]),
                    static_cast<unsigned long long>(CHUNK_KEY_EMPTY),
                    static_cast<unsigned long long>(key));
                if (prev == static_cast<unsigned long long>(CHUNK_KEY_EMPTY)) {
                    claimed = true;
                    break;
                }
                if (prev == static_cast<unsigned long long>(key)) {
                    break; // already requested by another env this tick
                }
            }
            if (claimed) {
                int32_t pos = atomicAdd(req_count, 1);
                if (pos < MAX_CHUNK_REQS_STEP) {
                    req_queue[pos] = { wid, cx, cz, -1, dim, {0, 0, 0} };
                }
            }
        }
    }
}

__global__ void insert_chunk_hash_kernel(
    BaseWorldPool      pool,
    const ChunkGenReq* reqs,
    int32_t            num_reqs)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_reqs) return;
    const ChunkGenReq r = reqs[i];
    uint64_t key  = pack_chunk_key(r.wid, r.dim, r.cx, r.cz);
    uint32_t mask = static_cast<uint32_t>(pool.chunk_hash_mask);
    uint32_t slot = static_cast<uint32_t>(hash_u64(key)) & mask;
    for (int probe = 0; probe < 64; ++probe) {
        uint32_t idx = (slot + probe) & mask;
        unsigned long long prev = atomicCAS(
            reinterpret_cast<unsigned long long*>(&pool.chunk_hash[idx].key),
            static_cast<unsigned long long>(CHUNK_KEY_EMPTY),
            static_cast<unsigned long long>(key));
        if (prev == static_cast<unsigned long long>(CHUNK_KEY_EMPTY) ||
            prev == static_cast<unsigned long long>(key)) {
            pool.chunk_hash[idx].slot_idx = r.slot;
            return;
        }
    }
}

__global__ void rebuild_chunk_hash_kernel(
    BaseWorldPool   pool,
    const uint64_t* slot_keys,
    int32_t         num_slots)
{
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= num_slots) return;
    uint64_t key = slot_keys[s];
    if (key == CHUNK_KEY_EMPTY) return;
    uint32_t mask = static_cast<uint32_t>(pool.chunk_hash_mask);
    uint32_t slot = static_cast<uint32_t>(hash_u64(key)) & mask;
    for (int probe = 0; probe < 64; ++probe) {
        uint32_t idx = (slot + probe) & mask;
        unsigned long long prev = atomicCAS(
            reinterpret_cast<unsigned long long*>(&pool.chunk_hash[idx].key),
            static_cast<unsigned long long>(CHUNK_KEY_EMPTY),
            static_cast<unsigned long long>(key));
        if (prev == static_cast<unsigned long long>(CHUNK_KEY_EMPTY) ||
            prev == static_cast<unsigned long long>(key)) {
            pool.chunk_hash[idx].slot_idx = s;
            return;
        }
    }
}

__global__ void get_block_single_kernel(
    const EnvState*     envs,
    DeltaEntry*         all_deltas,
    ScheduledBlockTick* all_ticks,
    BaseWorldPool       pool,
    int32_t             env_id,
    int32_t             x,
    int32_t             y,
    int32_t             z,
    uint16_t*           out_block)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    EnvState& env = const_cast<EnvState&>(envs[env_id]);
    WorldDeltaView delta{
        all_deltas + static_cast<size_t>(env_id) * mc::DELTA_TABLE_CAPACITY,
        all_ticks  + static_cast<size_t>(env_id) * mc::MAX_BLOCK_TICKS_PER_ENV,
        &env.delta_count,
        env.base_world_id,
        env.player.dimension
    };
    *out_block = world_get_block(pool, delta, x, y, z);
}

__global__ void set_block_single_kernel(
    EnvState*           envs,
    DeltaEntry*         all_deltas,
    ScheduledBlockTick* all_ticks,
    BaseWorldPool       pool,
    int32_t             env_id,
    int32_t             x,
    int32_t             y,
    int32_t             z,
    uint16_t            block_id,
    uint8_t             meta)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    EnvState& env = envs[env_id];
    WorldDeltaView delta{
        all_deltas + static_cast<size_t>(env_id) * mc::DELTA_TABLE_CAPACITY,
        all_ticks  + static_cast<size_t>(env_id) * mc::MAX_BLOCK_TICKS_PER_ENV,
        &env.delta_count,
        env.base_world_id,
        env.player.dimension
    };
    world_set_block(pool, delta, x, y, z, block_id, meta);
}

} // namespace

struct MCCudaHandle {
    int32_t             device_id;
    int32_t             num_envs;
    SimConfig           cfg;
    cudaStream_t        stream;
    cudaStream_t        owned_stream;

    // Device registries (permanently hot in RTX L2 cache!)
    BlockProps*         d_blocks;
    ItemProps*          d_items;
    EntityProps*        d_entities;
    CraftingRecipe*     d_recipes;
    SmeltingRecipe*     d_smelting;
    SmithingRecipe*     d_smithing;
    StonecutRecipe*     d_stonecut;
    VillagerTrade*      d_trades;
    DamageTypeProps*    d_damage_types;
    BiomeProps*         d_biomes;
    RegistryTables      d_reg;

    // Shared CoW Base World Pool + GPU Chunk Streaming Cache
    BaseWorldPool       d_pool;
    int32_t             chunk_cache_cap;       // allocated capacity (0 if disabled)
    int32_t             chunk_allocated;       // number of live chunks in cache
    int32_t             chunk_next_slot;       // ring-buffer allocation cursor
    int64_t             total_chunks_generated;
    void*               d_nr_states;           // NoiseRouter263State[num_worlds] on GPU
    int64_t*            d_world_seeds;         // int64_t[num_worlds] on GPU
    int64_t*            h_world_seeds;         // host copy of seeds
    uint64_t*           h_slot_keys;           // host shadow of live chunk keys per slot
    uint64_t*           d_slot_keys;           // device mirror for fast hash rebuild
    uint64_t*           d_req_dedup;           // [CHUNK_DEDUP_SIZE]
    ChunkGenReq*        d_req_queue;           // [MAX_CHUNK_REQS_STEP]
    ChunkGenReq*        h_req_queue;           // pinned/host staging [MAX_CHUNK_REQS_STEP]
    int32_t*            d_req_count;
    int32_t*            h_pinned_req_count;
    uint16_t*           d_single_block;

    // Per-Env State + Sparse Deltas + Tick Queues
    EnvState*           d_envs;
    DeltaEntry*         d_deltas;
    ScheduledBlockTick* d_ticks;

    // Staging buffers for host convenience API
    int16_t*            d_act_disc_buf;
    float*              d_act_aim_buf;
    float*              d_pobs_buf;
    int16_t*            d_vobs_buf;
    float*              d_eobs_buf;
    float*              d_rew_buf;
    uint8_t*            d_done_buf;
    float*              d_stats_buf;
};

namespace {

int32_t reset_chunk_cache(MCCudaHandle* h) {
    if (!h || h->chunk_cache_cap <= 0) return 0;
    size_t hash_size = static_cast<size_t>(h->d_pool.chunk_hash_mask + 1);
    CUDA_CHECK_RET(cudaMemsetAsync(h->d_pool.chunk_hash, 0xFF, sizeof(ChunkHashEntry) * hash_size, h->stream), -1);
    for (int32_t i = 0; i < h->chunk_cache_cap; ++i) {
        h->h_slot_keys[i] = CHUNK_KEY_EMPTY;
    }
    h->chunk_allocated = 0;
    h->chunk_next_slot = 0;
    return 0;
}

int32_t ensure_chunks_streamed(MCCudaHandle* h) {
    if (!h || h->d_pool.max_chunks <= 0 || !h->d_nr_states) return 0;

    // Loop until all agents' 5x5 chunk neighborhoods are resident in GPU cache
    for (int pass = 0; pass < 8; ++pass) {
        CUDA_CHECK_RET(cudaMemsetAsync(h->d_req_dedup, 0xFF, sizeof(uint64_t) * CHUNK_DEDUP_SIZE, h->stream), -1);
        CUDA_CHECK_RET(cudaMemsetAsync(h->d_req_count, 0, sizeof(int32_t), h->stream), -1);

        int threads = 128;
        int blocks  = (h->num_envs + threads - 1) / threads;
        scan_missing_chunks_kernel<<<blocks, threads, 0, h->stream>>>(
            h->d_envs, h->d_pool, h->num_envs,
            h->d_req_dedup, h->d_req_queue, h->d_req_count);
        CUDA_CHECK_RET(cudaGetLastError(), -2);

        CUDA_CHECK_RET(cudaMemcpyAsync(
            h->h_pinned_req_count, h->d_req_count, sizeof(int32_t),
            cudaMemcpyDeviceToHost, h->stream), -3);
        CUDA_CHECK_RET(cudaStreamSynchronize(h->stream), -4);

        int32_t total_req = *h->h_pinned_req_count;
        if (total_req <= 0) return 0;

        int32_t n = (total_req > MAX_CHUNK_REQS_STEP) ? MAX_CHUNK_REQS_STEP : total_req;
        CUDA_CHECK_RET(cudaMemcpyAsync(
            h->h_req_queue, h->d_req_queue, sizeof(ChunkGenReq) * static_cast<size_t>(n),
            cudaMemcpyDeviceToHost, h->stream), -5);
        CUDA_CHECK_RET(cudaStreamSynchronize(h->stream), -6);

        bool need_rebuild = false;
        for (int32_t i = 0; i < n; ++i) {
            int32_t slot = h->chunk_next_slot % h->d_pool.max_chunks;
            h->chunk_next_slot++;
            if (h->chunk_allocated < h->d_pool.max_chunks) {
                h->chunk_allocated++;
            } else {
                need_rebuild = true;
            }
            h->h_req_queue[i].slot = slot;
            h->h_slot_keys[slot] = pack_chunk_key(
                h->h_req_queue[i].wid, h->h_req_queue[i].dim,
                h->h_req_queue[i].cx,  h->h_req_queue[i].cz);
        }

        CUDA_CHECK_RET(cudaMemcpyAsync(
            h->d_req_queue, h->h_req_queue, sizeof(ChunkGenReq) * static_cast<size_t>(n),
            cudaMemcpyHostToDevice, h->stream), -7);

        // Generate all n missing 16 x size_y x 16 MC 26.3 chunks in parallel in __shared__ memory!
        int32_t rc = nr263_generate_chunks_batch_impl(
            h->d_nr_states, h->d_world_seeds, h->d_pool, h->d_req_queue, n, h->stream);
        if (rc != 0) return -8;

        // Publish generated chunks into GPU Chunk Hash Table
        if (!need_rebuild) {
            int hblocks = (n + 255) / 256;
            insert_chunk_hash_kernel<<<hblocks, 256, 0, h->stream>>>(h->d_pool, h->d_req_queue, n);
            CUDA_CHECK_RET(cudaGetLastError(), -9);
        } else {
            size_t hash_size = static_cast<size_t>(h->d_pool.chunk_hash_mask + 1);
            CUDA_CHECK_RET(cudaMemsetAsync(h->d_pool.chunk_hash, 0xFF, sizeof(ChunkHashEntry) * hash_size, h->stream), -10);
            CUDA_CHECK_RET(cudaMemcpyAsync(
                h->d_slot_keys, h->h_slot_keys, sizeof(uint64_t) * static_cast<size_t>(h->d_pool.max_chunks),
                cudaMemcpyHostToDevice, h->stream), -11);
            int rblocks = (h->d_pool.max_chunks + 255) / 256;
            rebuild_chunk_hash_kernel<<<rblocks, 256, 0, h->stream>>>(
                h->d_pool, h->d_slot_keys, h->d_pool.max_chunks);
            CUDA_CHECK_RET(cudaGetLastError(), -12);
        }

        h->total_chunks_generated += n;
        if (total_req <= MAX_CHUNK_REQS_STEP) break;
    }
    return 0;
}

} // namespace

extern "C" {

MCCUDA_API MCCudaConfig mccuda_default_config(void) {
    SimConfig s = SimConfig::default_survival();
    MCCudaConfig c{};
    std::memcpy(&c, &s, sizeof(MCCudaConfig));
    return c;
}

MCCUDA_API MCCudaHandle* mccuda_create(int32_t num_envs, const MCCudaConfig* cfg_in, int32_t device_id) {
    if (num_envs <= 0) return nullptr;
    if (cudaSetDevice(device_id) != cudaSuccess) return nullptr;

    MCCudaHandle* h = new MCCudaHandle();
    std::memset(h, 0, sizeof(MCCudaHandle));
    h->device_id = device_id;
    h->num_envs  = num_envs;
    h->cfg       = to_sim_config(cfg_in);

    if (cudaStreamCreate(&h->owned_stream) != cudaSuccess) { delete h; return nullptr; }
    h->stream = h->owned_stream;

    // 1. Upload ALL Minecraft 26.3 registries to GPU
    RegistryTables hreg = get_host_registries();
    cudaMalloc(&h->d_blocks,   sizeof(BlockProps)     * hreg.num_blocks);
    cudaMalloc(&h->d_items,    sizeof(ItemProps)      * hreg.num_items);
    cudaMalloc(&h->d_entities, sizeof(EntityProps)    * hreg.num_entities);
    cudaMalloc(&h->d_recipes,  sizeof(CraftingRecipe) * hreg.num_recipes);
    cudaMalloc(&h->d_smelting, sizeof(SmeltingRecipe) * hreg.num_smelting);
    cudaMalloc(&h->d_smithing,     sizeof(SmithingRecipe)  * hreg.num_smithing);
    cudaMalloc(&h->d_stonecut,     sizeof(StonecutRecipe)  * hreg.num_stonecut);
    cudaMalloc(&h->d_trades,       sizeof(VillagerTrade)   * hreg.num_trades);
    cudaMalloc(&h->d_damage_types, sizeof(DamageTypeProps) * hreg.num_damage_types);
    cudaMalloc(&h->d_biomes,       sizeof(BiomeProps)      * hreg.num_biomes);

    cudaMemcpy(h->d_blocks,       hreg.blocks,       sizeof(BlockProps)      * hreg.num_blocks,       cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_items,        hreg.items,        sizeof(ItemProps)       * hreg.num_items,        cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_entities,     hreg.entities,     sizeof(EntityProps)     * hreg.num_entities,     cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_recipes,      hreg.recipes,      sizeof(CraftingRecipe)  * hreg.num_recipes,      cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_smelting,     hreg.smelting,     sizeof(SmeltingRecipe)  * hreg.num_smelting,     cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_smithing,     hreg.smithing,     sizeof(SmithingRecipe)  * hreg.num_smithing,     cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_stonecut,     hreg.stonecut,     sizeof(StonecutRecipe)  * hreg.num_stonecut,     cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_trades,       hreg.trades,       sizeof(VillagerTrade)   * hreg.num_trades,       cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_damage_types, hreg.damage_types, sizeof(DamageTypeProps) * hreg.num_damage_types, cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_biomes,       hreg.biomes,       sizeof(BiomeProps)      * hreg.num_biomes,       cudaMemcpyHostToDevice);

    h->d_reg = {h->d_blocks, h->d_items, h->d_entities, h->d_recipes, h->d_smelting,
                h->d_smithing, h->d_stonecut, h->d_trades, h->d_damage_types, h->d_biomes,
                hreg.num_blocks, hreg.num_items, hreg.num_entities, hreg.num_recipes,
                hreg.num_smelting, hreg.num_smithing, hreg.num_stonecut, hreg.num_trades,
                hreg.num_damage_types, hreg.num_biomes};

    // 2. Allocate Base World Pool (All 3 Dimensions: Overworld, Nether, The End!)
    size_t wvol = static_cast<size_t>(h->cfg.world_size_x) * h->cfg.world_size_y * h->cfg.world_size_z;
    size_t warea = static_cast<size_t>(h->cfg.world_size_x) * h->cfg.world_size_z;
    size_t nw_total = static_cast<size_t>(h->cfg.num_base_worlds) * mc::NUM_DIMENSIONS;

    h->d_pool.num_worlds = h->cfg.num_base_worlds;
    h->d_pool.num_dims   = mc::NUM_DIMENSIONS;
    h->d_pool.size_x     = h->cfg.world_size_x;
    h->d_pool.size_y     = h->cfg.world_size_y;
    h->d_pool.size_z     = h->cfg.world_size_z;
    h->d_pool.sea_level  = h->cfg.sea_level;
    h->d_pool.origin_x   = -(h->cfg.world_size_x / 2);
    h->d_pool.origin_z   = -(h->cfg.world_size_z / 2);
    h->d_pool.ow_min_y   = 63 - h->cfg.sea_level;

    cudaMalloc(&h->d_pool.blocks,    sizeof(uint16_t) * nw_total * wvol);
    cudaMalloc(&h->d_pool.meta,      sizeof(uint8_t)  * nw_total * wvol);
    cudaMalloc(&h->d_pool.heightmap, sizeof(uint8_t)  * nw_total * warea);
    cudaMalloc(&h->d_pool.biomes,    sizeof(uint8_t)  * nw_total * warea);

    // 2B. Allocate Shared GPU Chunk Cache for seamless infinite MC 26.3 chunk streaming!
    h->chunk_cache_cap = (num_envs <= 64) ? 1024 : 2048;
    int32_t hash_size  = h->chunk_cache_cap * 4; // load factor <= 0.25 -> ~1.12 avg probes
    size_t cvol        = static_cast<size_t>(h->cfg.world_size_y) * CHUNK_AREA;
    h->d_pool.max_chunks      = (h->cfg.worldgen_mode == mc::WORLDGEN_NOISEROUTER) ? h->chunk_cache_cap : 0;
    h->d_pool.chunk_hash_mask = hash_size - 1;

    cudaMalloc(&h->d_pool.chunk_blocks,    sizeof(uint16_t) * static_cast<size_t>(h->chunk_cache_cap) * cvol);
    cudaMalloc(&h->d_pool.chunk_meta,      sizeof(uint8_t)  * static_cast<size_t>(h->chunk_cache_cap) * cvol);
    cudaMalloc(&h->d_pool.chunk_heightmap, sizeof(uint8_t)  * static_cast<size_t>(h->chunk_cache_cap) * CHUNK_AREA);
    cudaMalloc(&h->d_pool.chunk_biomes,    sizeof(uint8_t)  * static_cast<size_t>(h->chunk_cache_cap) * CHUNK_AREA);
    cudaMalloc(&h->d_pool.chunk_hash,      sizeof(ChunkHashEntry) * static_cast<size_t>(hash_size));

    nr263_alloc_states_gpu_impl(h->cfg.num_base_worlds, &h->d_nr_states);
    cudaMalloc(&h->d_world_seeds, sizeof(int64_t) * static_cast<size_t>(h->cfg.num_base_worlds));
    h->h_world_seeds = new int64_t[h->cfg.num_base_worlds]();
    h->h_slot_keys   = new uint64_t[h->chunk_cache_cap];
    cudaMalloc(&h->d_slot_keys, sizeof(uint64_t) * static_cast<size_t>(h->chunk_cache_cap));
    cudaMalloc(&h->d_req_dedup, sizeof(uint64_t) * CHUNK_DEDUP_SIZE);
    cudaMalloc(&h->d_req_queue, sizeof(ChunkGenReq) * MAX_CHUNK_REQS_STEP);
    h->h_req_queue = new ChunkGenReq[MAX_CHUNK_REQS_STEP]();
    cudaMalloc(&h->d_req_count, sizeof(int32_t));
    cudaMallocHost(&h->h_pinned_req_count, sizeof(int32_t));
    *h->h_pinned_req_count = 0;
    cudaMalloc(&h->d_single_block, sizeof(uint16_t));
    reset_chunk_cache(h);

    // 3. Allocate Per-Environment States & CoW Delta Tables
    cudaMalloc(&h->d_envs,   sizeof(EnvState) * num_envs);
    cudaMalloc(&h->d_deltas, sizeof(DeltaEntry) * static_cast<size_t>(num_envs) * mc::DELTA_TABLE_CAPACITY);
    cudaMalloc(&h->d_ticks,  sizeof(ScheduledBlockTick) * static_cast<size_t>(num_envs) * mc::MAX_BLOCK_TICKS_PER_ENV);

    // 4. Staging buffers for host API
    cudaMalloc(&h->d_act_disc_buf, sizeof(int16_t) * static_cast<size_t>(num_envs) * mc::ACTION_DISC_DIM);
    cudaMalloc(&h->d_act_aim_buf,  sizeof(float)   * static_cast<size_t>(num_envs) * mc::ACTION_AIM_DIM);
    cudaMalloc(&h->d_pobs_buf,     sizeof(float)   * static_cast<size_t>(num_envs) * mc::OBS_PLAYER_DIM);
    cudaMalloc(&h->d_vobs_buf,     sizeof(int16_t) * static_cast<size_t>(num_envs) * mc::OBS_VOXEL_COUNT);
    cudaMalloc(&h->d_eobs_buf,     sizeof(float)   * static_cast<size_t>(num_envs) * mc::OBS_NEAREST_ENTITIES * mc::OBS_ENTITY_FEAT_DIM);
    cudaMalloc(&h->d_rew_buf,      sizeof(float)   * num_envs);
    cudaMalloc(&h->d_done_buf,     sizeof(uint8_t) * num_envs);
    cudaMalloc(&h->d_stats_buf,    sizeof(float)   * static_cast<size_t>(num_envs) * mc::STATS_DIM);

    // 5. Generate initial MC 26.3 worlds on GPU
    mccuda_generate_worlds(h, h->cfg.world_seed);
    cudaStreamSynchronize(h->stream);
    return h;
}

MCCUDA_API void mccuda_destroy(MCCudaHandle* h) {
    if (!h) return;
    cudaSetDevice(h->device_id);
    cudaStreamSynchronize(h->stream);
    cudaFree(h->d_blocks);
    cudaFree(h->d_items);
    cudaFree(h->d_entities);
    cudaFree(h->d_recipes);
    cudaFree(h->d_smelting);
    cudaFree(h->d_smithing);
    cudaFree(h->d_stonecut);
    cudaFree(h->d_trades);
    cudaFree(h->d_damage_types);
    cudaFree(h->d_biomes);
    cudaFree(h->d_pool.blocks);
    cudaFree(h->d_pool.meta);
    cudaFree(h->d_pool.heightmap);
    cudaFree(h->d_pool.biomes);
    cudaFree(h->d_pool.chunk_blocks);
    cudaFree(h->d_pool.chunk_meta);
    cudaFree(h->d_pool.chunk_heightmap);
    cudaFree(h->d_pool.chunk_biomes);
    cudaFree(h->d_pool.chunk_hash);
    nr263_free_states_gpu_impl(h->d_nr_states);
    cudaFree(h->d_world_seeds);
    delete[] h->h_world_seeds;
    delete[] h->h_slot_keys;
    cudaFree(h->d_slot_keys);
    cudaFree(h->d_req_dedup);
    cudaFree(h->d_req_queue);
    delete[] h->h_req_queue;
    cudaFree(h->d_req_count);
    if (h->h_pinned_req_count) cudaFreeHost(h->h_pinned_req_count);
    cudaFree(h->d_single_block);
    cudaFree(h->d_envs);
    cudaFree(h->d_deltas);
    cudaFree(h->d_ticks);
    cudaFree(h->d_act_disc_buf);
    cudaFree(h->d_act_aim_buf);
    cudaFree(h->d_pobs_buf);
    cudaFree(h->d_vobs_buf);
    cudaFree(h->d_eobs_buf);
    cudaFree(h->d_rew_buf);
    cudaFree(h->d_done_buf);
    cudaFree(h->d_stats_buf);
    if (h->owned_stream) {
        cudaStreamDestroy(h->owned_stream);
    }
    delete h;
}

MCCUDA_API int32_t mccuda_num_envs(const MCCudaHandle* h) { return h ? h->num_envs : 0; }
MCCUDA_API int32_t mccuda_obs_player_dim(void)            { return mc::OBS_PLAYER_DIM; }
MCCUDA_API int32_t mccuda_obs_voxel_count(void)           { return mc::OBS_VOXEL_COUNT; }
MCCUDA_API int32_t mccuda_obs_entity_count(void)          { return mc::OBS_NEAREST_ENTITIES; }
MCCUDA_API int32_t mccuda_obs_entity_feat_dim(void)       { return mc::OBS_ENTITY_FEAT_DIM; }
MCCUDA_API int32_t mccuda_num_blocks(void)                { return NUM_BLOCKS; }
MCCUDA_API int32_t mccuda_num_items(void)                 { return NUM_ITEMS; }
MCCUDA_API int32_t mccuda_num_entities(void)              { return NUM_ENTITY_TYPES; }
MCCUDA_API int32_t mccuda_num_recipes(void)               { return NUM_CRAFT_RECIPES; }
MCCUDA_API int32_t mccuda_stats_dim(void)                 { return mc::STATS_DIM; }

MCCUDA_API int32_t mccuda_generate_worlds(MCCudaHandle* h, uint64_t seed) {
    if (!h) return -1;
    CUDA_CHECK_RET(cudaSetDevice(h->device_id), -1);

    reset_chunk_cache(h);

    // Default (worldgen_mode == 0): Official compiled MC 26.3 NoiseRouter (Overworld + Nether + End)
    if (h->cfg.worldgen_mode == mc::WORLDGEN_NOISEROUTER) {
        const int32_t ow_min_y = 63 - h->d_pool.sea_level;
        const int32_t ox = -(h->d_pool.size_x / 2);
        const int32_t oz = -(h->d_pool.size_z / 2);
        h->d_pool.origin_x   = ox;
        h->d_pool.origin_z   = oz;
        h->d_pool.ow_min_y   = ow_min_y;
        h->d_pool.max_chunks = h->chunk_cache_cap;
        for (int32_t w = 0; w < h->d_pool.num_worlds; ++w) {
            const uint64_t wseed_u = (w == 0) ? seed : (seed ^ (static_cast<uint64_t>(w) * 0x9E3779B97F4A7C15ULL));
            h->h_world_seeds[w] = static_cast<int64_t>(wseed_u);
            nr263_upload_state_gpu_impl(h->d_nr_states, w, h->h_world_seeds[w], h->stream);
            const int32_t rc = nr263_generate_set_seed_impl(
                h->d_pool, h->stream, w, h->h_world_seeds[w], ox, oz, ow_min_y);
            if (rc != 0) return rc;
        }
        CUDA_CHECK_RET(cudaMemcpyAsync(
            h->d_world_seeds, h->h_world_seeds,
            sizeof(int64_t) * static_cast<size_t>(h->d_pool.num_worlds),
            cudaMemcpyHostToDevice, h->stream), -5);
        return 0;
    }

    // Fast legacy synthetic worldgen (worldgen_mode == 1): bounded synthetic world
    h->d_pool.max_chunks = 0;
    int total_cols = h->d_pool.num_worlds * h->d_pool.size_x * h->d_pool.size_z;
    int threads = 256;
    int blocks = (total_cols + threads - 1) / threads;
    worldgen_columns_kernel<<<blocks, threads, 0, h->stream>>>(h->d_pool, h->d_reg, seed);
    CUDA_CHECK_RET(cudaGetLastError(), -2);

    int cells = h->d_pool.num_worlds * (h->d_pool.size_x / 6) * (h->d_pool.size_z / 6);
    int fblocks = (cells + threads - 1) / threads;
    worldgen_features_kernel<<<fblocks, threads, 0, h->stream>>>(h->d_pool, h->d_reg, seed);
    CUDA_CHECK_RET(cudaGetLastError(), -3);

    int sblocks = (h->d_pool.num_worlds + 31) / 32;
    worldgen_structures_kernel<<<sblocks, 32, 0, h->stream>>>(h->d_pool, h->d_reg, seed);
    CUDA_CHECK_RET(cudaGetLastError(), -4);
    return 0;
}

MCCUDA_API int32_t mccuda_generate_set_seed(
    MCCudaHandle* h,
    int32_t       world_id,
    int64_t       mc_seed,
    int32_t       origin_x,
    int32_t       origin_z,
    int32_t       ow_min_y)
{
    if (!h || world_id < 0 || world_id >= h->d_pool.num_worlds) return -1;
    CUDA_CHECK_RET(cudaSetDevice(h->device_id), -1);
    h->d_pool.origin_x   = origin_x;
    h->d_pool.origin_z   = origin_z;
    h->d_pool.ow_min_y   = ow_min_y;
    h->d_pool.max_chunks = h->chunk_cache_cap;
    h->h_world_seeds[world_id] = mc_seed;
    nr263_upload_state_gpu_impl(h->d_nr_states, world_id, mc_seed, h->stream);
    CUDA_CHECK_RET(cudaMemcpyAsync(
        h->d_world_seeds + world_id, &h->h_world_seeds[world_id],
        sizeof(int64_t), cudaMemcpyHostToDevice, h->stream), -2);
    reset_chunk_cache(h);
    return nr263_generate_set_seed_impl(h->d_pool, h->stream, world_id, mc_seed, origin_x, origin_z, ow_min_y);
}

MCCUDA_API int32_t mccuda_verify_noiserouter_gpu(int32_t* out_passed, int32_t* out_failed) {
    return nr263_verify_gpu_impl(out_passed, out_failed);
}

MCCUDA_API int32_t mccuda_reset_masked_gpu(
    MCCudaHandle*  h,
    uint64_t       seed,
    const uint8_t* d_mask,
    float*         d_player_obs,
    int16_t*       d_voxel_obs,
    float*         d_entity_obs)
{
    if (!h) return -1;
    CUDA_CHECK_RET(cudaSetDevice(h->device_id), -1);
    int threads = 128;
    int blocks  = (h->num_envs + threads - 1) / threads;
    reset_envs_kernel<<<blocks, threads, 0, h->stream>>>(
        h->d_envs, h->d_deltas, h->d_ticks, h->d_pool, h->d_reg, h->cfg,
        h->num_envs, seed, d_mask, d_player_obs, d_voxel_obs, d_entity_obs);
    CUDA_CHECK_RET(cudaGetLastError(), -2);
    return 0;
}

MCCUDA_API int32_t mccuda_reset_gpu(
    MCCudaHandle* h,
    uint64_t seed,
    float*   d_player_obs,
    int16_t* d_voxel_obs,
    float*   d_entity_obs)
{
    return mccuda_reset_masked_gpu(h, seed, nullptr, d_player_obs, d_voxel_obs, d_entity_obs);
}

MCCUDA_API int32_t mccuda_get_stats_gpu(MCCudaHandle* h, float* d_stats) {
    if (!h || !d_stats) return -1;
    CUDA_CHECK_RET(cudaSetDevice(h->device_id), -1);
    int threads = 128;
    int blocks  = (h->num_envs + threads - 1) / threads;
    get_stats_kernel<<<blocks, threads, 0, h->stream>>>(h->d_envs, h->num_envs, d_stats);
    CUDA_CHECK_RET(cudaGetLastError(), -2);
    return 0;
}

MCCUDA_API int32_t mccuda_get_stats_host(MCCudaHandle* h, float* h_stats) {
    if (!h || !h_stats) return -1;
    int rc = mccuda_get_stats_gpu(h, h->d_stats_buf);
    if (rc != 0) return rc;
    CUDA_CHECK_RET(cudaMemcpyAsync(
        h_stats, h->d_stats_buf,
        sizeof(float) * static_cast<size_t>(h->num_envs) * mc::STATS_DIM,
        cudaMemcpyDeviceToHost, h->stream), -3);
    CUDA_CHECK_RET(cudaStreamSynchronize(h->stream), -4);
    return 0;
}

MCCUDA_API int32_t mccuda_get_craft_mask_gpu(
    MCCudaHandle*  h,
    const int16_t* d_recipe_ids,
    int32_t        num_candidates,
    uint8_t*       d_out_mask)
{
    if (!h || !d_recipe_ids || !d_out_mask || num_candidates <= 0) return -1;
    CUDA_CHECK_RET(cudaSetDevice(h->device_id), -1);
    int threads = 128;
    int blocks  = (h->num_envs + threads - 1) / threads;
    craft_mask_kernel<<<blocks, threads, 0, h->stream>>>(
        h->d_envs, h->d_deltas, h->d_ticks, h->d_pool, h->d_reg,
        h->num_envs, d_recipe_ids, num_candidates, d_out_mask);
    CUDA_CHECK_RET(cudaGetLastError(), -2);
    return 0;
}

MCCUDA_API int32_t mccuda_step_gpu(
    MCCudaHandle*  h,
    const int16_t* d_act_disc,
    const float*   d_act_aim,
    float*         d_player_obs,
    int16_t*       d_voxel_obs,
    float*         d_entity_obs,
    float*         d_rewards,
    uint8_t*       d_dones)
{
    if (!h) return -1;
    CUDA_CHECK_RET(cudaSetDevice(h->device_id), -1);
    if (h->d_pool.max_chunks > 0) {
        int32_t src = ensure_chunks_streamed(h);
        if (src != 0) return src;
    }
    int threads = 128;
    int blocks  = (h->num_envs + threads - 1) / threads;
    step_envs_kernel<<<blocks, threads, 0, h->stream>>>(
        h->d_envs, h->d_deltas, h->d_ticks, h->d_pool, h->d_reg, h->cfg,
        h->num_envs, d_act_disc, d_act_aim,
        d_player_obs, d_voxel_obs, d_entity_obs, d_rewards, d_dones);
    CUDA_CHECK_RET(cudaGetLastError(), -2);
    return 0;
}

MCCUDA_API int32_t mccuda_reset_host(
    MCCudaHandle* h,
    uint64_t seed,
    float*   h_player_obs,
    int16_t* h_voxel_obs,
    float*   h_entity_obs)
{
    if (!h) return -1;
    int rc = mccuda_reset_gpu(h, seed,
        h_player_obs ? h->d_pobs_buf : nullptr,
        h_voxel_obs  ? h->d_vobs_buf : nullptr,
        h_entity_obs ? h->d_eobs_buf : nullptr);
    if (rc != 0) return rc;
    if (h_player_obs) cudaMemcpyAsync(h_player_obs, h->d_pobs_buf, sizeof(float) * h->num_envs * mc::OBS_PLAYER_DIM, cudaMemcpyDeviceToHost, h->stream);
    if (h_voxel_obs)  cudaMemcpyAsync(h_voxel_obs,  h->d_vobs_buf, sizeof(int16_t) * h->num_envs * mc::OBS_VOXEL_COUNT, cudaMemcpyDeviceToHost, h->stream);
    if (h_entity_obs) cudaMemcpyAsync(h_entity_obs, h->d_eobs_buf, sizeof(float) * h->num_envs * mc::OBS_NEAREST_ENTITIES * mc::OBS_ENTITY_FEAT_DIM, cudaMemcpyDeviceToHost, h->stream);
    CUDA_CHECK_RET(cudaStreamSynchronize(h->stream), -3);
    return 0;
}

MCCUDA_API int32_t mccuda_step_host(
    MCCudaHandle*  h,
    const int16_t* h_act_disc,
    const float*   h_act_aim,
    float*         h_player_obs,
    int16_t*       h_voxel_obs,
    float*         h_entity_obs,
    float*         h_rewards,
    uint8_t*       h_dones)
{
    if (!h) return -1;
    if (h_act_disc) cudaMemcpyAsync(h->d_act_disc_buf, h_act_disc, sizeof(int16_t) * h->num_envs * mc::ACTION_DISC_DIM, cudaMemcpyHostToDevice, h->stream);
    if (h_act_aim)  cudaMemcpyAsync(h->d_act_aim_buf,  h_act_aim,  sizeof(float)   * h->num_envs * mc::ACTION_AIM_DIM, cudaMemcpyHostToDevice, h->stream);

    int rc = mccuda_step_gpu(h,
        h_act_disc ? h->d_act_disc_buf : nullptr,
        h_act_aim  ? h->d_act_aim_buf  : nullptr,
        h_player_obs ? h->d_pobs_buf : nullptr,
        h_voxel_obs  ? h->d_vobs_buf : nullptr,
        h_entity_obs ? h->d_eobs_buf : nullptr,
        h_rewards    ? h->d_rew_buf  : nullptr,
        h_dones      ? h->d_done_buf : nullptr);
    if (rc != 0) return rc;

    if (h_player_obs) cudaMemcpyAsync(h_player_obs, h->d_pobs_buf, sizeof(float)   * h->num_envs * mc::OBS_PLAYER_DIM, cudaMemcpyDeviceToHost, h->stream);
    if (h_voxel_obs)  cudaMemcpyAsync(h_voxel_obs,  h->d_vobs_buf, sizeof(int16_t) * h->num_envs * mc::OBS_VOXEL_COUNT, cudaMemcpyDeviceToHost, h->stream);
    if (h_entity_obs) cudaMemcpyAsync(h_entity_obs, h->d_eobs_buf, sizeof(float)   * h->num_envs * mc::OBS_NEAREST_ENTITIES * mc::OBS_ENTITY_FEAT_DIM, cudaMemcpyDeviceToHost, h->stream);
    if (h_rewards)    cudaMemcpyAsync(h_rewards,    h->d_rew_buf,  sizeof(float)   * h->num_envs, cudaMemcpyDeviceToHost, h->stream);
    if (h_dones)      cudaMemcpyAsync(h_dones,      h->d_done_buf, sizeof(uint8_t) * h->num_envs, cudaMemcpyDeviceToHost, h->stream);
    CUDA_CHECK_RET(cudaStreamSynchronize(h->stream), -3);
    return 0;
}

MCCUDA_API int32_t mccuda_give_item(MCCudaHandle* h, int32_t env_id, uint16_t item_id, uint8_t count) {
    if (!h || env_id < 0 || env_id >= h->num_envs) return -1;
    CUDA_CHECK_RET(cudaSetDevice(h->device_id), -1);
    give_item_kernel<<<1, 1, 0, h->stream>>>(h->d_envs, h->d_reg, env_id, item_id, count);
    CUDA_CHECK_RET(cudaStreamSynchronize(h->stream), -2);
    return 0;
}

MCCUDA_API int32_t mccuda_spawn_mob(MCCudaHandle* h, int32_t env_id, uint16_t entity_type, float x, float y, float z) {
    if (!h || env_id < 0 || env_id >= h->num_envs) return -1;
    CUDA_CHECK_RET(cudaSetDevice(h->device_id), -1);
    spawn_mob_kernel<<<1, 1, 0, h->stream>>>(h->d_envs, h->d_reg, env_id, entity_type, x, y, z);
    CUDA_CHECK_RET(cudaStreamSynchronize(h->stream), -2);
    return 0;
}

MCCUDA_API int32_t mccuda_set_player_pos(MCCudaHandle* h, int32_t env_id, uint8_t dimension, float x, float y, float z) {
    if (!h || env_id < 0 || env_id >= h->num_envs || dimension >= h->d_pool.num_dims) return -1;
    CUDA_CHECK_RET(cudaSetDevice(h->device_id), -1);
    set_player_pos_kernel<<<1, 1, 0, h->stream>>>(h->d_envs, env_id, dimension, x, y, z);
    CUDA_CHECK_RET(cudaStreamSynchronize(h->stream), -2);
    if (h->d_pool.max_chunks > 0) {
        int32_t src = ensure_chunks_streamed(h);
        if (src != 0) return src;
        CUDA_CHECK_RET(cudaStreamSynchronize(h->stream), -3);
    }
    return 0;
}

MCCUDA_API int32_t mccuda_load_base_world(
    MCCudaHandle*   h,
    int32_t         world_id,
    uint8_t         dimension,
    const uint16_t* h_blocks,
    const uint8_t*  h_meta)
{
    if (!h || !h_blocks || world_id < 0 || world_id >= h->d_pool.num_worlds || dimension >= h->d_pool.num_dims) {
        return -1;
    }
    CUDA_CHECK_RET(cudaSetDevice(h->device_id), -1);
    size_t vol = static_cast<size_t>(h->d_pool.size_x) * h->d_pool.size_y * h->d_pool.size_z;
    size_t slot = base_world_slot(h->d_pool, world_id, dimension);
    CUDA_CHECK_RET(cudaMemcpyAsync(h->d_pool.blocks + slot * vol, h_blocks, sizeof(uint16_t) * vol, cudaMemcpyHostToDevice, h->stream), -2);
    if (h_meta) {
        CUDA_CHECK_RET(cudaMemcpyAsync(h->d_pool.meta + slot * vol, h_meta, sizeof(uint8_t) * vol, cudaMemcpyHostToDevice, h->stream), -3);
    } else {
        CUDA_CHECK_RET(cudaMemsetAsync(h->d_pool.meta + slot * vol, 0, sizeof(uint8_t) * vol, h->stream), -3);
    }
    int area = h->d_pool.size_x * h->d_pool.size_z;
    int threads = 256;
    int blocks = (area + threads - 1) / threads;
    recompute_heightmap_kernel<<<blocks, threads, 0, h->stream>>>(h->d_pool, h->d_reg, world_id, dimension);
    CUDA_CHECK_RET(cudaGetLastError(), -5);
    CUDA_CHECK_RET(cudaStreamSynchronize(h->stream), -4);
    return 0;
}

MCCUDA_API int32_t mccuda_read_base_world(
    MCCudaHandle* h,
    int32_t       world_id,
    uint8_t       dimension,
    uint16_t*     h_out_blocks)
{
    if (!h || !h_out_blocks || world_id < 0 || world_id >= h->d_pool.num_worlds || dimension >= h->d_pool.num_dims) {
        return -1;
    }
    CUDA_CHECK_RET(cudaSetDevice(h->device_id), -1);
    size_t vol = static_cast<size_t>(h->d_pool.size_x) * h->d_pool.size_y * h->d_pool.size_z;
    size_t slot = base_world_slot(h->d_pool, world_id, dimension);
    CUDA_CHECK_RET(cudaMemcpyAsync(h_out_blocks, h->d_pool.blocks + slot * vol, sizeof(uint16_t) * vol, cudaMemcpyDeviceToHost, h->stream), -2);
    CUDA_CHECK_RET(cudaStreamSynchronize(h->stream), -3);
    return 0;
}

MCCUDA_API int32_t mccuda_read_base_meta(
    MCCudaHandle* h,
    int32_t       world_id,
    uint8_t       dimension,
    uint8_t*      h_out_meta)
{
    if (!h || !h_out_meta || world_id < 0 || world_id >= h->d_pool.num_worlds || dimension >= h->d_pool.num_dims) {
        return -1;
    }
    CUDA_CHECK_RET(cudaSetDevice(h->device_id), -1);
    size_t vol = static_cast<size_t>(h->d_pool.size_x) * h->d_pool.size_y * h->d_pool.size_z;
    size_t slot = base_world_slot(h->d_pool, world_id, dimension);
    CUDA_CHECK_RET(cudaMemcpyAsync(h_out_meta, h->d_pool.meta + slot * vol, sizeof(uint8_t) * vol, cudaMemcpyDeviceToHost, h->stream), -2);
    CUDA_CHECK_RET(cudaStreamSynchronize(h->stream), -3);
    return 0;
}

MCCUDA_API int32_t mccuda_sync(MCCudaHandle* h) {
    if (!h) return -1;
    CUDA_CHECK_RET(cudaStreamSynchronize(h->stream), -1);
    return 0;
}

MCCUDA_API int32_t mccuda_set_cuda_stream(MCCudaHandle* h, void* cuda_stream) {
    if (!h) return -1;
    h->stream = cuda_stream ? reinterpret_cast<cudaStream_t>(cuda_stream) : h->owned_stream;
    return 0;
}

MCCUDA_API int32_t mccuda_stream_stats(
    const MCCudaHandle* h,
    int32_t*            out_loaded_chunks,
    int32_t*            out_max_chunks,
    int64_t*            out_total_generated)
{
    if (!h) return -1;
    if (out_loaded_chunks)   *out_loaded_chunks   = h->chunk_allocated;
    if (out_max_chunks)      *out_max_chunks      = h->d_pool.max_chunks;
    if (out_total_generated) *out_total_generated = h->total_chunks_generated;
    return 0;
}

MCCUDA_API int32_t mccuda_get_block_host(
    MCCudaHandle* h,
    int32_t       env_id,
    int32_t       x,
    int32_t       y,
    int32_t       z,
    uint16_t*     out_block_id)
{
    if (!h || !out_block_id || env_id < 0 || env_id >= h->num_envs) return -1;
    CUDA_CHECK_RET(cudaSetDevice(h->device_id), -1);
    get_block_single_kernel<<<1, 1, 0, h->stream>>>(
        h->d_envs, h->d_deltas, h->d_ticks, h->d_pool, env_id, x, y, z, h->d_single_block);
    CUDA_CHECK_RET(cudaMemcpyAsync(out_block_id, h->d_single_block, sizeof(uint16_t), cudaMemcpyDeviceToHost, h->stream), -2);
    CUDA_CHECK_RET(cudaStreamSynchronize(h->stream), -3);
    return 0;
}

MCCUDA_API int32_t mccuda_set_block_host(
    MCCudaHandle* h,
    int32_t       env_id,
    int32_t       x,
    int32_t       y,
    int32_t       z,
    uint16_t      block_id,
    uint8_t       meta)
{
    if (!h || env_id < 0 || env_id >= h->num_envs) return -1;
    CUDA_CHECK_RET(cudaSetDevice(h->device_id), -1);
    set_block_single_kernel<<<1, 1, 0, h->stream>>>(
        h->d_envs, h->d_deltas, h->d_ticks, h->d_pool, env_id, x, y, z, block_id, meta);
    CUDA_CHECK_RET(cudaStreamSynchronize(h->stream), -2);
    return 0;
}

} // extern "C"
