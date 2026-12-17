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
    int8_t attack;      // 0 or 1 (left-click)
    int8_t use_item;     // 0 or 1 (right-click: Shield / Bow / Crossbow / Potion / WindCharge / Pearl / Eat / Elytra Swap)
    int8_t item_slot;    // -1 = keep slot, 0..7 = select hotbar slot
    int8_t offhand_slot; // 0 = Shield, 1 = Totem (Mace kit)
    float  delta_yaw;    // Degrees added to yaw (clamped by config)
    float  delta_pitch;  // Degrees added to pitch (clamped to [-90, 90])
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

    // Multi-kit item, shield, ammo, potion & status-effect state
    uint8_t  selected_slot;        // 0=Sword, Axe:1=Axe,2=Crossbow,3=Bow | DiaPot:1=Heal,2=Speed,3=Str,4=Food
    uint8_t  use_kind;             // mc::USE_NONE / USE_SHIELD / USE_BOW / USE_CROSSBOW / USE_EAT
    uint8_t  crossbow_loaded;      // 1 = Crossbow currently holds a charged arrow
    uint8_t  item_cooldown;        // Brief cooldown after throwing potion / firing crossbow
    int16_t  use_ticks;            // Ticks spent holding use_item (shield>=5, bow 20, xbow 25, eat 32)
    int16_t  shield_cooldown;      // Remaining ticks shield is disabled by Axe (0..100)
    int16_t  arrows;               // Remaining arrows (shared between Bow & Crossbow)
    int16_t  heal_pots;            // Remaining Splash Healing II potions
    int16_t  speed_pots;           // Remaining Splash Speed II potions
    int16_t  strength_pots;        // Remaining Splash Strength II potions
    int16_t  food_items;           // Remaining Golden Carrots
    int16_t  speed_ticks;          // Remaining Speed II effect duration (ticks)
    int16_t  strength_ticks;       // Remaining Strength II effect duration (ticks)

    // ElyMace kit state (Elytra, Absorption, Regen, Wind Charges, Pearls, Totems)
    float    absorption;           // Golden Apple (+4) / Totem (+8) absorption hearts
    float    ignore_fall_y;        // Vanilla Wind Charge / Wind Burst safe-fall origin Y (-1e6 = inactive)
    int16_t  regen_ticks;          // Remaining Regen II ticks (+1 HP every 25 ticks)
    int16_t  absorption_ticks;     // Remaining absorption duration ticks
    int16_t  wind_charges;         // Remaining Wind Charges
    int16_t  pearls;               // Remaining Ender Pearls
    int16_t  totems;               // Remaining Totems of Undying
    uint8_t  is_gliding;           // 1 = actively fall-flying with Elytra
    uint8_t  wearing_elytra;       // 1 = Elytra equipped, 0 = Netherite Chestplate equipped
    uint8_t  offhand_slot;         // 0 = Shield, 1 = Totem of Undying
    uint8_t  wind_charge_cd;       // Wind Charge cooldown (0..10)
    uint8_t  pearl_cd;             // Ender Pearl cooldown (0..20)
    uint8_t  prev_jump;            // Previous tick jump input (for rising-edge Elytra deploy)
    int16_t  firework_ticks;       // Remaining Firework Rocket Elytra boost ticks (0..44)
};

// Active flying projectile (Arrow or Splash Potion)
struct ProjectileState {
    real_t  x, y, z;
    real_t  vx, vy, vz;
    uint8_t owner;                 // 0 or 1
    uint8_t kind;                  // mc::PROJ_NONE / PROJ_ARROW / PROJ_SPLASH_*
    uint8_t is_crit;               // 1 for full-draw bow or crossbow arrow
    int16_t age;
};

// Per-step combat/outcome telemetry emitted for each player on GPU.
struct StepEvent {
    float   damage_dealt;
    float   damage_taken;
    uint8_t flags;
};

// GPU-resident Structure-of-Arrays (SoA) for `num_envs` parallel 1v1 arenas.
// Indexing: player p in {0, 1} of arena e in [0, num_envs) is at index `p * num_envs + e`.
// Projectile k in [0, MAX_PROJECTILES_PER_ARENA) is at index `k * num_envs + e`.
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

    // Multi-kit per-player arrays (length = 2 * num_envs)
    uint8_t*  selected_slot;
    uint8_t*  use_kind;
    uint8_t*  crossbow_loaded;
    uint8_t*  item_cooldown;
    int16_t*  use_ticks;
    int16_t*  shield_cooldown;
    int16_t*  arrows;
    int16_t*  heal_pots;
    int16_t*  speed_pots;
    int16_t*  strength_pots;
    int16_t*  food_items;
    int16_t*  speed_ticks;
    int16_t*  strength_ticks;
    float*    absorption;
    float*    ignore_fall_y;
    int16_t*  regen_ticks;
    int16_t*  absorption_ticks;
    int16_t*  wind_charges;
    int16_t*  pearls;
    int16_t*  totems;
    uint8_t*  is_gliding;
    uint8_t*  wearing_elytra;
    uint8_t*  offhand_slot;
    uint8_t*  wind_charge_cd;
    uint8_t*  pearl_cd;
    uint8_t*  prev_jump;
    int16_t*  firework_ticks;

    // Projectile pool arrays (length = MAX_PROJECTILES_PER_ARENA * num_envs)
    real_t*   proj_x;
    real_t*   proj_y;
    real_t*   proj_z;
    real_t*   proj_vx;
    real_t*   proj_vy;
    real_t*   proj_vz;
    uint8_t*  proj_owner;
    uint8_t*  proj_kind;
    uint8_t*  proj_is_crit;
    int16_t*  proj_age;

    // Per-arena arrays (length = num_envs)
    int32_t*  tick_count;
    uint64_t* rng_state;
    uint8_t*  done_state;
};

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
    s.selected_slot   = soa.selected_slot[idx];
    s.use_kind        = soa.use_kind[idx];
    s.crossbow_loaded = soa.crossbow_loaded[idx];
    s.item_cooldown   = soa.item_cooldown[idx];
    s.use_ticks       = soa.use_ticks[idx];
    s.shield_cooldown = soa.shield_cooldown[idx];
    s.arrows          = soa.arrows[idx];
    s.heal_pots       = soa.heal_pots[idx];
    s.speed_pots      = soa.speed_pots[idx];
    s.strength_pots   = soa.strength_pots[idx];
    s.food_items      = soa.food_items[idx];
    s.speed_ticks     = soa.speed_ticks[idx];
    s.strength_ticks  = soa.strength_ticks[idx];
    s.absorption      = soa.absorption[idx];
    s.ignore_fall_y   = soa.ignore_fall_y[idx];
    s.regen_ticks     = soa.regen_ticks[idx];
    s.absorption_ticks= soa.absorption_ticks[idx];
    s.wind_charges    = soa.wind_charges[idx];
    s.pearls          = soa.pearls[idx];
    s.totems          = soa.totems[idx];
    s.is_gliding      = soa.is_gliding[idx];
    s.wearing_elytra  = soa.wearing_elytra[idx];
    s.offhand_slot    = soa.offhand_slot[idx];
    s.wind_charge_cd  = soa.wind_charge_cd[idx];
    s.pearl_cd        = soa.pearl_cd[idx];
    s.prev_jump       = soa.prev_jump[idx];
    s.firework_ticks  = soa.firework_ticks[idx];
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
    soa.selected_slot[idx]   = s.selected_slot;
    soa.use_kind[idx]        = s.use_kind;
    soa.crossbow_loaded[idx] = s.crossbow_loaded;
    soa.item_cooldown[idx]   = s.item_cooldown;
    soa.use_ticks[idx]       = s.use_ticks;
    soa.shield_cooldown[idx] = s.shield_cooldown;
    soa.arrows[idx]          = s.arrows;
    soa.heal_pots[idx]       = s.heal_pots;
    soa.speed_pots[idx]      = s.speed_pots;
    soa.strength_pots[idx]   = s.strength_pots;
    soa.food_items[idx]      = s.food_items;
    soa.speed_ticks[idx]     = s.speed_ticks;
    soa.strength_ticks[idx]  = s.strength_ticks;
    soa.absorption[idx]      = s.absorption;
    soa.ignore_fall_y[idx]   = s.ignore_fall_y;
    soa.regen_ticks[idx]     = s.regen_ticks;
    soa.absorption_ticks[idx]= s.absorption_ticks;
    soa.wind_charges[idx]    = s.wind_charges;
    soa.pearls[idx]          = s.pearls;
    soa.totems[idx]          = s.totems;
    soa.is_gliding[idx]      = s.is_gliding;
    soa.wearing_elytra[idx]  = s.wearing_elytra;
    soa.offhand_slot[idx]    = s.offhand_slot;
    soa.wind_charge_cd[idx]  = s.wind_charge_cd;
    soa.pearl_cd[idx]        = s.pearl_cd;
    soa.prev_jump[idx]       = s.prev_jump;
    soa.firework_ticks[idx]  = s.firework_ticks;
}

MCSIM_HD ProjectileState load_proj(const ArenaSoA& soa, int32_t env_id, int32_t k) {
    const int32_t idx = k * soa.num_envs + env_id;
    ProjectileState pr;
    pr.x       = soa.proj_x[idx];
    pr.y       = soa.proj_y[idx];
    pr.z       = soa.proj_z[idx];
    pr.vx      = soa.proj_vx[idx];
    pr.vy      = soa.proj_vy[idx];
    pr.vz      = soa.proj_vz[idx];
    pr.owner   = soa.proj_owner[idx];
    pr.kind    = soa.proj_kind[idx];
    pr.is_crit = soa.proj_is_crit[idx];
    pr.age     = soa.proj_age[idx];
    return pr;
}

MCSIM_HD void store_proj(ArenaSoA& soa, int32_t env_id, int32_t k, const ProjectileState& pr) {
    const int32_t idx = k * soa.num_envs + env_id;
    soa.proj_x[idx]       = pr.x;
    soa.proj_y[idx]       = pr.y;
    soa.proj_z[idx]       = pr.z;
    soa.proj_vx[idx]      = pr.vx;
    soa.proj_vy[idx]      = pr.vy;
    soa.proj_vz[idx]      = pr.vz;
    soa.proj_owner[idx]   = pr.owner;
    soa.proj_kind[idx]    = pr.kind;
    soa.proj_is_crit[idx] = pr.is_crit;
    soa.proj_age[idx]     = pr.age;
}

} // namespace mcsim
