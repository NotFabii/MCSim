#pragma once

#include <cstdint>
#include "mcsim/constants.hpp"

namespace mcsim {

// Plain C-compatible configuration struct passed across the C ABI & CUDA kernels.
struct SimConfig {
    // Arena geometry: axis-aligned box [-arena_half_x, +arena_half_x] x [0, arena_height] x [-arena_half_z, +arena_half_z]
    float arena_half_x;
    float arena_half_z;
    float arena_height;

    // Episode settings
    int32_t max_ticks;              // Truncate episode after this many ticks (e.g. 2400 = 120s)
    float   spawn_distance_min;     // Initial distance between players on reset
    float   spawn_distance_max;     // Randomize spawn distance in [min, max]
    float   spawn_yaw_noise_deg;    // Random initial facing jitter (degrees)
    uint8_t auto_reset;             // 1 = automatically reset finished arenas on step()

    // Equipment / Kit stats (defaults = Unenchanted Diamond Sword + Full Diamond Armor)
    float weapon_damage;            // 7.0f Sword, 10.0f Sharp V DiaPot
    float weapon_attack_speed;      // 1.6f for Diamond Sword
    float armor_points;             // 20.0f for Full Diamond Armor
    float armor_toughness;          // 8.0f for Full Diamond Armor
    float armor_kb_resistance;      // 0.0f for Diamond (0.4f for Full Netherite)
    float protection_epf;           // 0.0f unenchanted, 16.0f for Prot IV x4
    float attack_reach;             // 3.0f vanilla survival reach

    // Gameplay toggles
    float   max_turn_deg_per_tick;  // Clamp |delta_yaw|, |delta_pitch| per tick (e.g. 45.0f or 60.0f)
    uint8_t enable_natural_regen;   // 1 = vanilla FoodData regen + exhaustion; 0 = pure HP duel
    uint8_t enable_entity_push;     // 1 = vanilla player-player body pushing (Entity.push)
    uint8_t enable_fall_damage;     // 1 = vanilla fall damage (> 3 blocks)
    uint8_t randomize_attack_order; // 1 = 50/50 fair same-tick attack order; 0 = P0 always first (debug)

    // Initial food state (used when enable_natural_regen == 1)
    int32_t initial_food_level;     // 20
    float   initial_saturation;     // 5.0f (or 20.0f for full-sat duel kits)

    // Base PRNG seed
    uint64_t seed;

    // Multi-Kit Configuration (v0.6: Sword, Axe, DiaPot, ElyMace)
    uint8_t kit_id;                 // 0 = Sword, 1 = Axe, 2 = DiaPot, 3 = ElyMace (Full MCTiers)
    uint8_t enable_shield;          // 1 = Offhand Shield enabled (Axe / Mace kit)
    int16_t initial_arrows;         // Shared Bow + Crossbow arrows (6 for MCTiers Axe)
    int16_t initial_heal_pots;      // Splash Healing II count (28 for MCTiers DiaPot)
    int16_t initial_speed_pots;     // Splash Speed II count (3 for MCTiers DiaPot)
    int16_t initial_strength_pots;  // Splash Strength II count (3 for MCTiers DiaPot)
    int16_t initial_food_items;     // Golden Carrots (DiaPot) or Golden Apples (Mace)
    int16_t initial_wind_charges;   // Wind Charges (64 for MCTiers Mace)
    int16_t initial_pearls;         // Ender Pearls (16 for MCTiers Mace)
    int16_t initial_totems;         // Totems of Undying (2 for MCTiers Mace)
    uint8_t enable_elytra;          // 1 = Elytra flight + Chestplate swap enabled (Mace kit)
    uint8_t initial_wearing_elytra; // 1 = Start wearing Elytra (0 = Chestplate)
    float   feather_falling_epf;    // 12.0f for Feather Falling IV boots (Mace kit)
    int16_t shield_disable_ticks;   // Axe shield disable duration in ticks (100 = 5.0s vanilla, 10 = 0.5s fast)
    uint8_t wind_burst_level;       // 1 = Wind Burst I, 2 = Wind Burst II
    uint8_t enable_fireworks;       // 1 = Slot 4 ignites Flight Duration 3 Firework Rockets while gliding
    uint8_t static_shield_dummy;    // 1 = P1 is an immobile, auto-facing, immortal shield dummy at (0,0,0)
};

inline SimConfig default_sword_config() {
    SimConfig cfg{};
    cfg.arena_half_x           = 30.0f; // 60x60 standard duel arena
    cfg.arena_half_z           = 30.0f;
    cfg.arena_height           = 24.0f;

    cfg.max_ticks              = 2400; // 2 minutes @ 20 TPS
    cfg.spawn_distance_min     = 5.0f;
    cfg.spawn_distance_max     = 9.0f;
    cfg.spawn_yaw_noise_deg    = 15.0f;
    cfg.auto_reset             = 1;

    cfg.weapon_damage          = mc::DIAMOND_SWORD_DAMAGE;
    cfg.weapon_attack_speed    = mc::DIAMOND_SWORD_ATTACK_SPEED;
    cfg.armor_points           = mc::DIAMOND_ARMOR_POINTS;
    cfg.armor_toughness        = mc::DIAMOND_ARMOR_TOUGHNESS;
    cfg.armor_kb_resistance    = mc::DIAMOND_KB_RESISTANCE;
    cfg.protection_epf         = 0.0f;
    cfg.attack_reach           = mc::ENTITY_INTERACTION_RANGE;

    cfg.max_turn_deg_per_tick  = 60.0f;
    cfg.enable_natural_regen   = 1;
    cfg.enable_entity_push     = 1;
    cfg.enable_fall_damage     = 1;
    cfg.randomize_attack_order = 1;

    cfg.initial_food_level     = mc::DEFAULT_FOOD_LEVEL;
    cfg.initial_saturation     = mc::DEFAULT_SATURATION;
    cfg.seed                   = 42ULL;

    cfg.kit_id                 = mc::KIT_SWORD;
    cfg.enable_shield          = 0;
    cfg.initial_arrows         = 0;
    cfg.initial_heal_pots      = 0;
    cfg.initial_speed_pots     = 0;
    cfg.initial_strength_pots  = 0;
    cfg.initial_food_items     = 0;
    cfg.initial_wind_charges   = 0;
    cfg.initial_pearls         = 0;
    cfg.initial_totems         = 0;
    cfg.enable_elytra          = 0;
    cfg.initial_wearing_elytra = 0;
    cfg.feather_falling_epf    = 0.0f;
    cfg.shield_disable_ticks   = mc::SHIELD_DISABLE_TICKS;
    cfg.wind_burst_level       = 1;
    cfg.enable_fireworks       = 0;
    cfg.static_shield_dummy    = 0;
    return cfg;
}

// MCTiers Standard Axe PvP Kit:
// Unenchanted Full Diamond Armor, Diamond Sword, Diamond Axe, Offhand Shield, Crossbow, Bow, 6 Arrows
inline SimConfig default_axe_config() {
    SimConfig cfg = default_sword_config();
    cfg.max_ticks              = 3600; // 3 minutes @ 20 TPS
    cfg.spawn_distance_min     = 6.0f;
    cfg.spawn_distance_max     = 12.0f;
    cfg.kit_id                 = mc::KIT_AXE;
    cfg.enable_shield          = 1;
    cfg.initial_arrows         = 6;
    cfg.initial_food_level     = 20;
    cfg.initial_saturation     = 5.0f;
    cfg.initial_food_items     = 0;
    cfg.initial_wind_charges   = 0;
    cfg.initial_pearls         = 0;
    cfg.initial_totems         = 0;
    cfg.enable_elytra          = 0;
    cfg.initial_wearing_elytra = 0;
    cfg.feather_falling_epf    = 0.0f;
    cfg.shield_disable_ticks   = mc::SHIELD_DISABLE_TICKS;
    cfg.wind_burst_level       = 1;
    cfg.enable_fireworks       = 0;
    cfg.static_shield_dummy    = 0;
    return cfg;
}

// MCTiers Standard DiaPot PvP Kit:
// Prot IV Diamond Armor, Sharp V Diamond Sword, 28x Splash Heal II, 3x Speed II, 3x Strength II, 64x Golden Carrots
inline SimConfig default_diapot_config() {
    SimConfig cfg = default_sword_config();
    cfg.max_ticks              = 4800; // 4 minutes @ 20 TPS
    cfg.spawn_distance_min     = 6.0f;
    cfg.spawn_distance_max     = 12.0f;
    cfg.weapon_damage          = mc::DIAMOND_SWORD_DAMAGE + mc::SHARPNESS_V_BONUS; // 10.0f
    cfg.protection_epf         = mc::PROT_IV_FULL_EPF;                             // 16.0f (64% reduction)
    cfg.kit_id                 = mc::KIT_DIAPOT;
    cfg.enable_shield          = 0;
    cfg.initial_arrows         = 0;
    cfg.initial_heal_pots      = 28;
    cfg.initial_speed_pots     = 3;
    cfg.initial_strength_pots  = 3;
    cfg.initial_food_items     = 64;
    cfg.initial_food_level     = 20;
    cfg.initial_saturation     = 14.4f;
    return cfg;
}

// Full MCTiers Elytra Mace PvP Kit (No Rockets):
// Prot IV Netherite Armor + Feather Falling IV + Elytra/Chestplate Swap,
// Sharp V Netherite Sword & Axe, Density V + Wind Burst I Mace, Breach IV Mace,
// 64 Wind Charges, 16 Ender Pearls, 16 Golden Apples, 2 Totems of Undying, Shield.
inline SimConfig default_mace_config() {
    SimConfig cfg = default_sword_config();
    cfg.arena_half_x           = 60.0f;  // 120x120x120 standard ElyMace arena
    cfg.arena_half_z           = 60.0f;
    cfg.arena_height           = 120.0f;
    cfg.max_ticks              = 3600; // 3 minutes @ 20 TPS
    cfg.spawn_distance_min     = 10.0f;
    cfg.spawn_distance_max     = 16.0f;
    cfg.weapon_damage          = mc::NETHERITE_SWORD_DAMAGE + mc::SHARPNESS_V_BONUS; // 11.0f
    cfg.weapon_attack_speed    = mc::DIAMOND_SWORD_ATTACK_SPEED;                     // 1.6f
    cfg.armor_points           = mc::NETHERITE_ARMOR_FULL;                           // 20.0f
    cfg.armor_toughness        = mc::NETHERITE_TOUGHNESS_FULL;                       // 12.0f
    cfg.armor_kb_resistance    = mc::NETHERITE_KB_RES_FULL;                          // 0.4f
    cfg.protection_epf         = mc::PROT_IV_FULL_EPF;                               // 16.0f
    cfg.kit_id                 = mc::KIT_MACE;
    cfg.enable_shield          = 1;
    cfg.initial_arrows         = 0;
    cfg.initial_heal_pots      = 0;
    cfg.initial_speed_pots     = 0;
    cfg.initial_strength_pots  = 0;
    cfg.initial_food_items     = 16;   // 16 Golden Apples
    cfg.initial_wind_charges   = 64;
    cfg.initial_pearls         = 16;
    cfg.initial_totems         = 2;
    cfg.enable_elytra          = 1;
    cfg.initial_wearing_elytra = 1;
    cfg.feather_falling_epf    = mc::FEATHER_FALLING_IV_EPF;                         // 12.0f
    cfg.initial_food_level     = 20;
    cfg.initial_saturation     = 14.4f;
    return cfg;
}

// Stun Slam Showcase Arena:
// P0: Elytra + Chestplate Swap, Flight Duration 3 Firework Rockets (Slot 4),
//     Netherite Axe (Slot 1), Density V + Wind Burst II Mace (Slot 2).
// P1: Static immortal dummy at (0,0,0) continuously holding Shield facing P0 (0.5s / 10-tick disable).
inline SimConfig default_stun_showcase_config() {
    SimConfig cfg = default_mace_config();
    cfg.arena_half_x           = 32.0f;
    cfg.arena_half_z           = 32.0f;
    cfg.arena_height           = 64.0f;
    cfg.max_ticks              = 1600; // 80s @ 20 TPS
    cfg.spawn_distance_min     = 10.0f;
    cfg.spawn_distance_max     = 16.0f;
    cfg.spawn_yaw_noise_deg    = 10.0f;
    cfg.initial_food_items     = 0;
    cfg.initial_wind_charges   = 64;   // 64 Flight Duration 3 Firework Rockets (auto-replenished)
    cfg.initial_pearls         = 0;
    cfg.initial_totems         = 0;
    cfg.enable_elytra          = 1;
    cfg.initial_wearing_elytra = 1;
    cfg.shield_disable_ticks   = 10;   // 0.5s shield disable for fast repeat cycles
    cfg.wind_burst_level       = 2;    // Wind Burst II (~14-block bounce)
    cfg.enable_fireworks       = 1;    // Slot 4 = Firework Rocket (Flight Duration 3)
    cfg.static_shield_dummy    = 1;    // P1 = Static auto-facing immortal shield dummy
    return cfg;
}

} // namespace mcsim
