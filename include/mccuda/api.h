#pragma once

#include <stdint.h>

#ifdef _WIN32
  #ifdef MCCUDA_EXPORTS
    #define MCCUDA_API __declspec(dllexport)
  #else
    #define MCCUDA_API __declspec(dllimport)
  #endif
#else
  #define MCCUDA_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MCCudaHandle MCCudaHandle;

typedef struct MCCudaConfig {
    int32_t  world_size_x;
    int32_t  world_size_y;
    int32_t  world_size_z;
    int32_t  sea_level;
    int32_t  num_base_worlds;
    int32_t  max_episode_ticks;
    int32_t  initial_mobs;
    uint64_t world_seed;
    float    max_turn_deg;
    uint8_t  enable_mob_spawning;
    uint8_t  enable_hunger;
    uint8_t  enable_day_cycle;
    uint8_t  enable_block_ticks;
    uint8_t  enable_auto_reset;
    uint8_t  difficulty;
    uint8_t  reward_preset;   // 0=default, 1=wood_to_iron, 2=nether_bastion, 3=ender_dragon, 4=none
    uint8_t  worldgen_mode;   // 0=MC 26.3 NoiseRouter (default), 1=fast synthetic legacy
} MCCudaConfig;

// Action layout for zero-copy GPU stepping:
// act_disc: int16[num_envs, 10] = [fwd, strafe, jump, sprint, sneak, attack_mine, use_place, hotbar_slot, craft_recipe, interact]
// act_aim:  float32[num_envs, 2] = [delta_yaw, delta_pitch]

MCCUDA_API MCCudaConfig  mccuda_default_config(void);
MCCUDA_API MCCudaHandle* mccuda_create(int32_t num_envs, const MCCudaConfig* cfg, int32_t device_id);
MCCUDA_API void          mccuda_destroy(MCCudaHandle* h);

MCCUDA_API int32_t mccuda_num_envs(const MCCudaHandle* h);
MCCUDA_API int32_t mccuda_obs_player_dim(void);
MCCUDA_API int32_t mccuda_obs_voxel_count(void);
MCCUDA_API int32_t mccuda_obs_entity_count(void);
MCCUDA_API int32_t mccuda_obs_entity_feat_dim(void);
MCCUDA_API int32_t mccuda_num_blocks(void);
MCCUDA_API int32_t mccuda_num_items(void);
MCCUDA_API int32_t mccuda_num_entities(void);
MCCUDA_API int32_t mccuda_num_recipes(void);
MCCUDA_API int32_t mccuda_stats_dim(void);

// Regenerate base worlds on GPU with new seed
MCCUDA_API int32_t mccuda_generate_worlds(MCCudaHandle* h, uint64_t seed);

// Generate a REAL Minecraft 26.3 Set-Seed world (Overworld + Nether + The End) directly on GPU
// using the compiled official MC 26.3 NoiseRouter (exact Continents, Erosion, Ridges, 3D Caves, Nether, End!)
MCCUDA_API int32_t mccuda_generate_set_seed(
    MCCudaHandle* h,
    int32_t       world_id,
    int64_t       mc_seed,
    int32_t       origin_x,
    int32_t       origin_z,
    int32_t       ow_min_y);

// Verify compiled GPU NoiseRouter against 108 live MC 26.3 JVM reference samples
MCCUDA_API int32_t mccuda_verify_noiserouter_gpu(int32_t* out_passed, int32_t* out_failed);

// Zero-copy GPU reset (all output pointers are CUDA device pointers; any obs ptr may be NULL)
MCCUDA_API int32_t mccuda_reset_gpu(
    MCCudaHandle* h,
    uint64_t seed,
    float*   d_player_obs,
    int16_t* d_voxel_obs,
    float*   d_entity_obs);

// Selective zero-copy GPU reset: only resets envs where d_mask[i] != 0 (d_mask == NULL resets all)
MCCUDA_API int32_t mccuda_reset_masked_gpu(
    MCCudaHandle*  h,
    uint64_t       seed,
    const uint8_t* d_mask,
    float*         d_player_obs,
    int16_t*       d_voxel_obs,
    float*         d_entity_obs);

// Export per-env episode telemetry float32[num_envs, 16]:
// [blocks_mined, blocks_placed, items_crafted, items_smelted, mobs_killed, items_picked_up,
//  items_enchanted, potions_brewed, trades_completed, portals_traversed, piglin_barters,
//  netherite_upgrades, raids_won, dragon_killed, damage_dealt, damage_taken]
MCCUDA_API int32_t mccuda_get_stats_gpu(MCCudaHandle* h, float* d_stats);
MCCUDA_API int32_t mccuda_get_stats_host(MCCudaHandle* h, float* h_stats);

// Compute zero-copy GPU craftability mask uint8[num_envs, num_candidates] for candidate recipe IDs
// (recipe_id < 0 is always 1 for no-op; otherwise 1 iff inventory + nearby crafting table satisfy recipe)
MCCUDA_API int32_t mccuda_get_craft_mask_gpu(
    MCCudaHandle*  h,
    const int16_t* d_recipe_ids,
    int32_t        num_candidates,
    uint8_t*       d_out_mask);

// Zero-copy GPU step (all pointers are CUDA device pointers; any obs ptr may be NULL for max throughput)
MCCUDA_API int32_t mccuda_step_gpu(
    MCCudaHandle*  h,
    const int16_t* d_act_disc,
    const float*   d_act_aim,
    float*         d_player_obs,
    int16_t*       d_voxel_obs,
    float*         d_entity_obs,
    float*         d_rewards,
    uint8_t*       d_dones);

// Convenience host-pointer wrappers (handles H2D / D2H copies automatically)
MCCUDA_API int32_t mccuda_reset_host(
    MCCudaHandle* h,
    uint64_t seed,
    float*   h_player_obs,
    int16_t* h_voxel_obs,
    float*   h_entity_obs);

MCCUDA_API int32_t mccuda_step_host(
    MCCudaHandle*  h,
    const int16_t* h_act_disc,
    const float*   h_act_aim,
    float*         h_player_obs,
    int16_t*       h_voxel_obs,
    float*         h_entity_obs,
    float*         h_rewards,
    uint8_t*       h_dones);

// Utility: Give item, spawn mob, teleport player, inject Anvil .mca / Jigsaw .nbt base world, or snapshot live GPU voxels
MCCUDA_API int32_t mccuda_give_item(MCCudaHandle* h, int32_t env_id, uint16_t item_id, uint8_t count);
MCCUDA_API int32_t mccuda_spawn_mob(MCCudaHandle* h, int32_t env_id, uint16_t entity_type, float x, float y, float z);
MCCUDA_API int32_t mccuda_set_player_pos(MCCudaHandle* h, int32_t env_id, uint8_t dimension, float x, float y, float z);
MCCUDA_API int32_t mccuda_load_base_world(
    MCCudaHandle*   h,
    int32_t         world_id,
    uint8_t         dimension,
    const uint16_t* h_blocks,
    const uint8_t*  h_meta);
MCCUDA_API int32_t mccuda_read_base_world(
    MCCudaHandle* h,
    int32_t       world_id,
    uint8_t       dimension,
    uint16_t*     h_out_blocks);
MCCUDA_API int32_t mccuda_read_base_meta(
    MCCudaHandle* h,
    int32_t       world_id,
    uint8_t       dimension,
    uint8_t*      h_out_meta);
MCCUDA_API int32_t mccuda_sync(MCCudaHandle* h);
MCCUDA_API int32_t mccuda_set_cuda_stream(MCCudaHandle* h, void* cuda_stream);

// Live GPU Chunk Streaming telemetry & global-coordinate CoW voxel inspection
MCCUDA_API int32_t mccuda_stream_stats(
    const MCCudaHandle* h,
    int32_t*            out_loaded_chunks,
    int32_t*            out_max_chunks,
    int64_t*            out_total_generated);
MCCUDA_API int32_t mccuda_get_block_host(
    MCCudaHandle* h,
    int32_t       env_id,
    int32_t       x,
    int32_t       y,
    int32_t       z,
    uint16_t*     out_block_id);
MCCUDA_API int32_t mccuda_set_block_host(
    MCCudaHandle* h,
    int32_t       env_id,
    int32_t       x,
    int32_t       y,
    int32_t       z,
    uint16_t      block_id,
    uint8_t       meta);

#ifdef __cplusplus
}
#endif
