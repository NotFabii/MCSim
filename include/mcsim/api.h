#pragma once

#include <stdint.h>

#ifdef _WIN32
  #ifdef MCSIM_BUILD_DLL
    #define MCSIM_API __declspec(dllexport)
  #else
    #define MCSIM_API __declspec(dllimport)
  #endif
#else
  #define MCSIM_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Opaque handle to a GPU-resident vectorized Minecraft Sword PvP simulator.
typedef struct MCSimHandle MCSimHandle;

// ABI-identical mirror of mcsim::SimConfig
typedef struct MCSimConfigC {
    float    arena_half_x;
    float    arena_half_z;
    float    arena_height;
    int32_t  max_ticks;
    float    spawn_distance_min;
    float    spawn_distance_max;
    float    spawn_yaw_noise_deg;
    uint8_t  auto_reset;
    float    weapon_damage;
    float    weapon_attack_speed;
    float    armor_points;
    float    armor_toughness;
    float    armor_kb_resistance;
    float    protection_epf;
    float    attack_reach;
    float    max_turn_deg_per_tick;
    uint8_t  enable_natural_regen;
    uint8_t  enable_entity_push;
    uint8_t  enable_fall_damage;
    uint8_t  randomize_attack_order;
    int32_t  initial_food_level;
    float    initial_saturation;
    uint64_t seed;
} MCSimConfigC;

// Raw player state snapshot for inspection / custom obs / set_state (matches mcsim::PlayerState with float coords)
typedef struct MCSimPlayerStateC {
    float   x, y, z;
    float   vx, vy, vz;
    float   yaw, pitch;
    float   health;
    float   fall_distance;
    float   last_hurt;
    float   saturation;
    float   exhaustion;
    int32_t attack_ticker;
    int32_t hurt_time;
    int32_t damage_cooldown;
    int32_t no_jump_delay;
    int32_t food_level;
    int32_t food_tick_timer;
    uint8_t on_ground;
    uint8_t is_sprinting;
    uint8_t is_crouching;
    uint8_t horiz_collision;
} MCSimPlayerStateC;

// Query compile-time dimensions
MCSIM_API int32_t mcsim_obs_dim(void);
MCSIM_API int32_t mcsim_discrete_action_dim(void);
MCSIM_API int32_t mcsim_aim_action_dim(void);

// Fill `out_cfg` with exact Minecraft 26.4 Diamond Sword + Diamond Armor defaults
MCSIM_API void mcsim_default_config(MCSimConfigC* out_cfg);

// Lifecycle
MCSIM_API MCSimHandle* mcsim_create(int32_t num_envs, const MCSimConfigC* cfg, int32_t device_id);
MCSIM_API void         mcsim_destroy(MCSimHandle* handle);

// Reset all arenas (or selected arenas where mask_gpu[i] != 0 if mask_gpu != NULL)
// obs_gpu: optional device pointer float[num_envs * 2 * OBS_DIM]
MCSIM_API int32_t mcsim_reset_gpu(MCSimHandle* handle, const uint8_t* mask_gpu, float* obs_gpu);
MCSIM_API int32_t mcsim_reset_host(MCSimHandle* handle, float* obs_host);

// Zero-copy GPU step (all pointers reside in CUDA device memory)
// actions_discrete_gpu: int8[num_envs * 2 * 7]
// actions_aim_gpu:      float[num_envs * 2 * 2]
// obs_gpu:              float[num_envs * 2 * 44]  (optional, NULL to skip)
// dmg_dealt_gpu:        float[num_envs * 2]       (optional)
// dmg_taken_gpu:        float[num_envs * 2]       (optional)
// hit_flags_gpu:        uint8[num_envs * 2]       (optional)
// dones_gpu:            uint8[num_envs]           (optional)
MCSIM_API int32_t mcsim_step_gpu(MCSimHandle*  handle,
                                 const int8_t* actions_discrete_gpu,
                                 const float*  actions_aim_gpu,
                                 float*        obs_gpu,
                                 float*        dmg_dealt_gpu,
                                 float*        dmg_taken_gpu,
                                 uint8_t*      hit_flags_gpu,
                                 uint8_t*      dones_gpu);

// Convenience host-memory step (copies actions H2D, runs GPU kernel, copies outputs D2H)
MCSIM_API int32_t mcsim_step_host(MCSimHandle*  handle,
                                  const int8_t* actions_discrete_host,
                                  const float*  actions_aim_host,
                                  float*        obs_host,
                                  float*        dmg_dealt_host,
                                  float*        dmg_taken_host,
                                  uint8_t*      hit_flags_host,
                                  uint8_t*      dones_host);

// Extract observations only (GPU or Host)
MCSIM_API int32_t mcsim_get_obs_gpu(MCSimHandle* handle, float* obs_gpu);
MCSIM_API int32_t mcsim_get_obs_host(MCSimHandle* handle, float* obs_host);

// State inspection & mutation (for StateMutators, visualizers, replays, debugging)
// states_host: MCSimPlayerStateC[num_envs * 2] (ordered [env * 2 + player])
MCSIM_API int32_t mcsim_get_states_host(MCSimHandle* handle, MCSimPlayerStateC* states_host, int32_t* ticks_host);
MCSIM_API int32_t mcsim_set_states_host(MCSimHandle* handle, const MCSimPlayerStateC* states_host, const int32_t* ticks_host);

// Synchronize CUDA stream
MCSIM_API int32_t mcsim_sync(MCSimHandle* handle);

// Bind simulator execution to an external CUDA stream (e.g. PyTorch's current_stream().cuda_stream)
// for zero-host-sync interoperability. Pass NULL to revert to an internal owned stream.
MCSIM_API int32_t mcsim_set_stream(MCSimHandle* handle, void* cuda_stream);

#ifdef __cplusplus
}
#endif
