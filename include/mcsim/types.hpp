#pragma once

#include <cstdint>
#include "mcsim/constants.hpp"

namespace mcsim {

// Per-player control input for one tick.
struct PlayerAction {
    int8_t forward;     // -1 = S, 0 = none, +1 = W
    int8_t strafe;      // -1 = D (right), 0 = none, +1 = A (left)
    int8_t jump;        // 0 or 1
    int8_t sprint;      // 0 or 1
    int8_t sneak;       // 0 or 1
    int8_t attack;      // 0 or 1
    int8_t reserved;    // Reserved for future items/shield/hotbar
    float  delta_yaw;   // Degrees added to yaw (clamped by config)
    float  delta_pitch; // Degrees added to pitch (clamped to [-90, 90])
};

// Complete state of a single player (AoS representation used inside registers
// during a kernel tick, and for CPU/Python state inspection & set_state()).
struct PlayerState {
    real_t   x, y, z;
    real_t   vx, vy, vz;
    float    yaw;                  // Degrees (MC convention: 0=+Z, 90=-X, 180=-Z, -90=+X)
    float    pitch;                // Degrees (MC convention: -90=up, 0=horizon, +90=down)
    float    health;
    float    fall_distance;
    float    last_hurt;            // Damage of last hit for i-frame diff override
    float    saturation;
    float    exhaustion;
    int32_t  attack_ticker;        // Ticks since last attack/swap
    int32_t  hurt_time;            // Visual/hurt animation timer (0..10)
    int32_t  damage_cooldown;      // Invulnerable while > 10 (set to 20 on hurt)
    int32_t  no_jump_delay;        // Jump cooldown while holding space (0..10)
    int32_t  food_level;           // 0..20
    int32_t  food_tick_timer;      // Counter for natural regen (10 or 80)
    uint8_t  on_ground;
    uint8_t  is_sprinting;
    uint8_t  is_crouching;
    uint8_t  horiz_collision;
};

// Per-step combat/outcome telemetry emitted for each player on GPU.
struct StepEvent {
    float   damage_dealt;
    float   damage_taken;
    uint8_t flags;
};

// GPU-resident Structure-of-Arrays (SoA) for `num_envs` parallel 1v1 arenas.
// Indexing: player p in {0, 1} of arena e in [0, num_envs) is at index `p * num_envs + e`.
// This guarantees 100% stride-1 warp-coalesced global memory transactions!
struct ArenaSoA {
    int32_t num_envs;

    // Per-player arrays (length = 2 * num_envs)
    real_t*   x;
    real_t*   y;
    real_t*   z;
    real_t*   vx;
    real_t*   vy;
    real_t*   vz;
    float*    yaw;
    float*    pitch;
    float*    health;
    float*    fall_distance;
    float*    last_hurt;
    float*    saturation;
    float*    exhaustion;
    int32_t*  attack_ticker;
    int32_t*  hurt_time;
    int32_t*  damage_cooldown;
    int32_t*  no_jump_delay;
    int32_t*  food_level;
    int32_t*  food_tick_timer;
    uint8_t*  on_ground;
    uint8_t*  is_sprinting;
    uint8_t*  is_crouching;
    uint8_t*  horiz_collision;

    // Per-arena arrays (length = num_envs)
    int32_t*  tick_count;
    uint64_t* rng_state;
    uint8_t*  done_state;
};

// Helper device/host load & store between coalesced SoA and fast local registers.
#ifdef __CUDACC__
#define MCSIM_HD __host__ __device__ __forceinline__
#else
#define MCSIM_HD inline
#endif

MCSIM_HD PlayerState load_player(const ArenaSoA& soa, int32_t env_id, int32_t p) {
    const int32_t idx = p * soa.num_envs + env_id;
    PlayerState s;
    s.x               = soa.x[idx];
    s.y               = soa.y[idx];
    s.z               = soa.z[idx];
    s.vx              = soa.vx[idx];
    s.vy              = soa.vy[idx];
    s.vz              = soa.vz[idx];
    s.yaw             = soa.yaw[idx];
    s.pitch           = soa.pitch[idx];
    s.health          = soa.health[idx];
    s.fall_distance   = soa.fall_distance[idx];
    s.last_hurt       = soa.last_hurt[idx];
    s.saturation      = soa.saturation[idx];
    s.exhaustion      = soa.exhaustion[idx];
    s.attack_ticker   = soa.attack_ticker[idx];
    s.hurt_time       = soa.hurt_time[idx];
    s.damage_cooldown = soa.damage_cooldown[idx];
    s.no_jump_delay   = soa.no_jump_delay[idx];
    s.food_level      = soa.food_level[idx];
    s.food_tick_timer = soa.food_tick_timer[idx];
    s.on_ground       = soa.on_ground[idx];
    s.is_sprinting    = soa.is_sprinting[idx];
    s.is_crouching    = soa.is_crouching[idx];
    s.horiz_collision = soa.horiz_collision[idx];
    return s;
}

MCSIM_HD void store_player(ArenaSoA& soa, int32_t env_id, int32_t p, const PlayerState& s) {
    const int32_t idx = p * soa.num_envs + env_id;
    soa.x[idx]               = s.x;
    soa.y[idx]               = s.y;
    soa.z[idx]               = s.z;
    soa.vx[idx]              = s.vx;
    soa.vy[idx]              = s.vy;
    soa.vz[idx]              = s.vz;
    soa.yaw[idx]             = s.yaw;
    soa.pitch[idx]           = s.pitch;
    soa.health[idx]          = s.health;
    soa.fall_distance[idx]   = s.fall_distance;
    soa.last_hurt[idx]       = s.last_hurt;
    soa.saturation[idx]      = s.saturation;
    soa.exhaustion[idx]      = s.exhaustion;
    soa.attack_ticker[idx]   = s.attack_ticker;
    soa.hurt_time[idx]       = s.hurt_time;
    soa.damage_cooldown[idx] = s.damage_cooldown;
    soa.no_jump_delay[idx]   = s.no_jump_delay;
    soa.food_level[idx]      = s.food_level;
    soa.food_tick_timer[idx] = s.food_tick_timer;
    soa.on_ground[idx]       = s.on_ground;
    soa.is_sprinting[idx]    = s.is_sprinting;
    soa.is_crouching[idx]    = s.is_crouching;
    soa.horiz_collision[idx] = s.horiz_collision;
}

} // namespace mcsim
