#pragma once

#include "mccuda/constants.hpp"
#include "mccuda/math_utils.hpp"
#include "mccuda/world.hpp"
#include <cstdint>

namespace mccuda {

// ============================================================================
// Simulation Configuration (C-ABI Compatible)
// ============================================================================

struct SimConfig {
    int32_t world_size_x;          // Default 64 (or 128)
    int32_t world_size_y;          // Default 96 (or 128)
    int32_t world_size_z;          // Default 64 (or 128)
    int32_t sea_level;             // Default 48 (scales with world_size_y)
    int32_t num_base_worlds;       // Default 16 (shared CoW worlds in VRAM)
    int32_t max_episode_ticks;     // Default 6000 (5 min MC)
    int32_t initial_mobs;          // Default 12 (mix of passive & hostile)
    uint64_t world_seed;           // Base seed for Xoroshiro128++
    float   max_turn_deg;          // Max aim turn per tick (default 30.0f)
    uint8_t enable_mob_spawning;   // 1 = natural day/night mob spawning
    uint8_t enable_hunger;         // 1 = full FoodData exhaustion/regen/starvation
    uint8_t enable_day_cycle;      // 1 = 24,000 tick day/night cycle
    uint8_t enable_block_ticks;    // 1 = water/lava flow, sand/gravel fall, TNT, fire
    uint8_t enable_auto_reset;     // 1 = auto reset dead/truncated envs in-place
    uint8_t difficulty;            // 0=peaceful, 1=easy, 2=normal, 3=hard
    uint8_t reward_preset;         // 0=default, 1=wood_to_iron, 2=nether_bastion, 3=ender_dragon, 4=none
    uint8_t worldgen_mode;         // 0=MC 26.3 NoiseRouter (default), 1=fast synthetic legacy

    static SimConfig default_survival() {
        SimConfig c{};
        c.world_size_x        = 64;
        c.world_size_y        = 96;
        c.world_size_z        = 64;
        c.sea_level           = 44;
        c.num_base_worlds     = 16;
        c.max_episode_ticks   = 6000;
        c.initial_mobs        = 12;
        c.world_seed          = 26300263ULL;
        c.max_turn_deg        = 30.0f;
        c.enable_mob_spawning = 1;
        c.enable_hunger       = 1;
        c.enable_day_cycle    = 1;
        c.enable_block_ticks  = 1;
        c.enable_auto_reset   = 1;
        c.difficulty          = 2; // Normal
        c.reward_preset       = mc::REWARD_DEFAULT;
        c.worldgen_mode       = mc::WORLDGEN_NOISEROUTER;
        return c;
    }
};

// ============================================================================
// Complete Per-Environment Simulation State
// ============================================================================

struct ItemStack {
    uint16_t item_id;  // 0 = AIR / empty
    uint16_t damage;   // Durability damage taken (or PotionTypeId for potions)
    uint8_t  count;    // 0..64
    uint8_t  _pad[3];
    uint64_t ench[3];  // All 43 official MC 26.3 enchantments (3 bits each, 21 per word)
};

MCCUDA_HD int get_enchant(const ItemStack& s, uint8_t ench_id) {
    if (ench_id >= NUM_ENCHANTS) return 0;
    int word = ench_id / 21;
    int shift = (ench_id % 21) * 3;
    return static_cast<int>((s.ench[word] >> shift) & 0x7ULL);
}

MCCUDA_HD void set_enchant(ItemStack& s, uint8_t ench_id, int lvl) {
    if (ench_id >= NUM_ENCHANTS) return;
    int word = ench_id / 21;
    int shift = (ench_id % 21) * 3;
    uint64_t clamped = static_cast<uint64_t>(lvl < 0 ? 0 : (lvl > 7 ? 7 : lvl));
    s.ench[word] = (s.ench[word] & ~(0x7ULL << shift)) | (clamped << shift);
}

MCCUDA_HD bool has_any_enchant(const ItemStack& s) {
    return (s.ench[0] | s.ench[1] | s.ench[2]) != 0ULL;
}

MCCUDA_HD void clear_enchants(ItemStack& s) {
    s.ench[0] = s.ench[1] = s.ench[2] = 0ULL;
}

MCCUDA_HD ItemStack make_stack(uint16_t id, uint8_t cnt = 1, uint16_t dmg = 0) {
    ItemStack s{};
    s.item_id = id;
    s.count   = cnt;
    s.damage  = dmg;
    return s;
}

struct PlayerState {
    // Kinematics
    float    x, y, z;
    float    vx, vy, vz;
    float    yaw, pitch;
    float    fall_distance;
    float    step_bob;

    // Flags & Pose
    uint8_t  on_ground;
    uint8_t  in_water;
    uint8_t  in_lava;
    uint8_t  eyes_in_water;
    uint8_t  sprinting;
    uint8_t  sneaking;
    uint8_t  swimming;
    uint8_t  elytra_gliding;
    uint8_t  on_climbable;
    uint8_t  stuck_cobweb;
    uint8_t  horizontal_collision;
    uint8_t  vertical_collision;
    uint8_t  blocking_shield;
    uint8_t  crossbow_charged;

    // Vitals & Timers
    float    health;
    float    max_health;
    float    absorption;
    int16_t  air_supply;        // 0..300
    int16_t  fire_ticks;        // >0 = burning
    int16_t  freeze_ticks;      // 0..140 powder snow freezing
    int16_t  drown_timer;
    uint16_t firework_boost_ticks;
    uint8_t  no_jump_delay;
    uint8_t  hurt_time;
    uint8_t  invuln_time;       // damageCooldownTime (20 -> 0, invuln > 10)
    float    last_hurt;
    uint16_t attack_ticker;
    uint16_t shield_disable_ticks;
    uint16_t pearl_cooldown;
    uint16_t wind_cooldown;

    // FoodData
    int8_t   food_level;
    uint8_t  regen_timer;
    float    saturation;
    float    exhaustion;

    // Experience, Dimension, Portals & Respawn Point
    int32_t  xp_points;
    int16_t  xp_level;
    uint8_t  dimension;         // 0=Overworld, 1=Nether, 2=End
    uint8_t  selected_slot;     // 0..8 hotbar
    uint16_t portal_ticks;      // 80 ticks in Nether Portal -> teleport!
    uint16_t portal_cooldown;
    float    respawn_x, respawn_y, respawn_z;
    uint8_t  has_bed_respawn;
    uint8_t  riding_vehicle;    // 0=none, 1=boat, 2=minecart

    // Block Mining State
    int16_t  mine_x, mine_y, mine_z;
    float    mine_progress;
    uint8_t  is_mining;
    uint8_t  mine_delay;        // Exact Vanilla MultiPlayerGameMode.destroyDelay (5 ticks after non-instant break)

    // Active Item Use (Eating, Bow draw, Shield raise)
    uint8_t  use_mode;          // 0=none, 1=eat, 2=bow, 3=shield
    uint16_t use_ticks;

    // Raycast cache (computed every tick for both interaction & observation)
    int16_t  look_bx, look_by, look_bz;
    int8_t   look_nx, look_ny, look_nz;
    float    look_dist;
    uint16_t look_block_id;
    uint8_t  look_hit;

    // Status Effects
    uint16_t effect_ticks[mc::EFF_NUM];
    uint8_t  effect_amp[mc::EFF_NUM];

    // Full Minecraft Inventory: 36 slots + 4 armor + 1 offhand + 12-slot persistent Ender Chest
    ItemStack inv[mc::INV_SLOTS];
    ItemStack armor[mc::ARMOR_SLOTS]; // 0=head, 1=chest, 2=legs, 3=feet
    ItemStack offhand;
    ItemStack ender_chest[mc::CHEST_SLOTS];
    int16_t   anchor_x, anchor_y, anchor_z;
    uint8_t   anchor_charges;
    uint8_t   _pad_anchor;
};

struct MobState {
    uint16_t entity_type;  // 0..160 into EntityProps
    uint8_t  active;
    uint8_t  on_ground;
    uint8_t  in_water;
    uint8_t  in_lava;
    uint8_t  hurt_time;
    uint8_t  invuln_time;
    uint8_t  aggro;
    uint8_t  ai_phase;     // e.g. Dragon orbit/charge/perch, Creeper swelling
    uint8_t  no_jump_delay;
    uint8_t  horiz_collided;

    float    x, y, z;
    float    vx, vy, vz;
    float    yaw, pitch;
    float    hp, max_hp;
    float    fall_distance;
    float    last_hurt;
    float    wander_tx, wander_tz;

    int16_t  fire_ticks;
    int16_t  air_supply;
    uint16_t attack_cd;
    uint16_t ai_timer;     // Creeper fuse, bow draw, panic timer, teleport cd
    uint16_t age_ticks;
    uint8_t  tamed;        // 1 = tamed wolf/cat follows & defends player
    uint8_t  sheared;      // 1 = sheared sheep
    uint8_t  villager_lvl; // 1..5 trade tier
    uint8_t  dimension;    // 0=Overworld, 1=Nether, 2=End
    uint16_t breed_cd;
    uint16_t baby_ticks;
    // Cached 3D A* waypoint & special mob state
    float    path_wx, path_wy, path_wz;
    uint8_t  has_waypoint;
    uint8_t  path_recalc_cd;
    uint8_t  slime_size;       // 0=default, 1=small, 2=medium, 4=large
    uint8_t  special_flags;    // bit0=wither_armor, bit1=weakened(curable), bit2=bartering
    uint16_t special_timer;    // Wither spawn invuln, Guardian laser charge, Warden sonic cd
};

struct ItemDropState {
    uint16_t item_id;
    uint16_t xp_value;     // >0 means XP orb instead of item
    uint8_t  count;
    uint8_t  active;
    uint8_t  on_ground;
    uint8_t  pickup_delay;
    uint16_t age_ticks;
    float    x, y, z;
    float    vx, vy, vz;
};

struct ProjectileState {
    uint8_t  kind;         // ProjectileKind
    uint8_t  active;
    uint8_t  from_player;  // 1 = player fired, 0 = mob fired
    uint8_t  owner_mob_idx;
    uint8_t  pierce_left;  // Crossbow Piercing level
    uint8_t  flags;        // bit0=flame, bit1=loyalty, bit2=channeling, bit3=impaling
    uint16_t age_ticks;
    float    x, y, z;
    float    vx, vy, vz;
    float    damage;
    float    punch_kb;
};

struct HopperState {
    int16_t  x, y, z;
    int8_t   dir_x, dir_y, dir_z; // Output direction (default 0,-1,0 = down)
    uint8_t  active;
    uint8_t  dimension;
    uint8_t  cooldown;            // 8 ticks per item transfer
    ItemStack item;
};

struct FurnaceState {
    int16_t  x, y, z;
    uint8_t  active;
    uint8_t  dimension;
    ItemStack input;
    ItemStack fuel;
    ItemStack output;
    int16_t  burn_time;
    int16_t  burn_total;
    int16_t  cook_progress;
    int16_t  cook_total;
};

struct ChestState {
    int16_t   x, y, z;
    uint8_t   active;
    uint8_t   dimension;
    ItemStack slots[mc::CHEST_SLOTS];
};

struct BrewingStandState {
    int16_t   x, y, z;
    uint8_t   active;
    uint8_t   dimension;
    ItemStack ingredient;
    ItemStack bottles[3];
    int16_t   brew_time;  // 400 ticks per batch
    int16_t   fuel_uses;  // 20 uses per blaze powder
};

struct EndCrystalState {
    float   x, y, z;
    uint8_t active;
    uint8_t _pad[3];
};

struct EnvStats {
    uint32_t blocks_mined;
    uint32_t blocks_placed;
    uint32_t items_crafted;
    uint32_t items_smelted;
    uint32_t mobs_killed;
    uint32_t items_picked_up;
    uint32_t items_enchanted;
    uint32_t potions_brewed;
    uint32_t trades_completed;
    uint32_t portals_traversed;
    uint32_t piglin_barters;
    uint32_t netherite_upgrades;
    uint8_t  raid_active;
    uint8_t  raid_wave;
    uint8_t  raids_won;
    uint8_t  dragon_killed;
    uint8_t  raining;
    uint8_t  thundering;
    uint8_t  done;         // 0=running, 1=dead, 2=truncated
    float    damage_dealt;
    float    damage_taken;
    float    reward_step;
};

// Per-Environment Workspace (cleanly indexed by env_id on GPU/CPU)
struct EnvState {
    PlayerState       player;
    MobState          mobs[mc::MAX_MOBS_PER_ENV];
    ItemDropState     drops[mc::MAX_DROPS_PER_ENV];
    ProjectileState   projs[mc::MAX_PROJ_PER_ENV];
    FurnaceState      furnaces[mc::MAX_FURNACES_PER_ENV];
    ChestState        chests[mc::MAX_CHESTS_PER_ENV];
    BrewingStandState brew_stands[mc::MAX_BREWING_PER_ENV];
    HopperState       hoppers[mc::MAX_HOPPERS_PER_ENV];
    EndCrystalState   crystals[mc::MAX_CRYSTALS_PER_ENV];
    EnvStats          stats;

    Xoroshiro128PP    rng;
    int32_t           base_world_id;
    int32_t           world_origin_x; // Infinite streaming world chunk origin X
    int32_t           world_origin_z; // Infinite streaming world chunk origin Z
    int32_t           world_time;     // 0..23999
    int32_t           weather_timer;
    int32_t           episode_tick;
    uint32_t          delta_count;
};

// Action passed per environment per tick
struct ActionInput {
    int8_t  forward;        // -1, 0, +1
    int8_t  strafe;         // -1, 0, +1
    int8_t  jump;           // 0, 1
    int8_t  sprint;         // 0, 1
    int8_t  sneak;          // 0, 1
    int8_t  attack_mine;    // 0, 1 (attacks mob in reach, else mines block)
    int8_t  use_place;      // 0, 1 (eat/bow/shield/bucket/pearl/place block)
    int8_t  hotbar_slot;    // -1 = keep current, 0..8 = switch slot
    int16_t craft_recipe;   // -1 = none, 0..NUM_CRAFT_RECIPES-1 = craft recipe
    int8_t  interact;       // 0 = none, 1 = interact furnace/door/auto-equip armor
    int8_t  _pad;
    float   delta_yaw;      // degrees
    float   delta_pitch;    // degrees
};

} // namespace mccuda
