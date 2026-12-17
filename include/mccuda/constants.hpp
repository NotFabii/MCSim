#pragma once

#include <cstdint>

namespace mccuda {

#ifdef __CUDACC__
#define MCCUDA_HD __host__ __device__ __forceinline__
#define MCCUDA_HD_FN __host__ __device__ __noinline__
#else
#define MCCUDA_HD inline
#define MCCUDA_HD_FN inline
#endif

namespace mc {

// Timing & Day/Night Cycle
constexpr int   TICKS_PER_SECOND         = 20;
constexpr int   TICKS_PER_DAY            = 24000;
constexpr int   NIGHT_START_TICK         = 13000;
constexpr int   NIGHT_END_TICK           = 23000;

// Math
constexpr float PI_F                     = 3.14159265358979323846f;
constexpr float DEG_TO_RAD               = 0.017453292f; // Mth.DEG_TO_RAD

// Player Dimensions (Minecraft 26.3 Avatar)
constexpr float PLAYER_WIDTH             = 0.6f;
constexpr float PLAYER_HALF_WIDTH        = 0.3f;
constexpr float PLAYER_HEIGHT_STANDING   = 1.8f;
constexpr float PLAYER_EYE_STANDING      = 1.62f;
constexpr float PLAYER_HEIGHT_CROUCHING  = 1.5f;
constexpr float PLAYER_EYE_CROUCHING     = 1.27f;
constexpr float PLAYER_HEIGHT_SWIMMING   = 0.6f;
constexpr float PLAYER_EYE_SWIMMING      = 0.4f;

// Player Movement & Physics (Minecraft 26.3 verified)
constexpr float MAX_HEALTH               = 20.0f;
constexpr float BASE_MOVEMENT_SPEED      = 0.10000000149011612f;
constexpr float SPRINT_SPEED_MULT        = 0.30000001192092896f;
constexpr float SNEAKING_SPEED_MULT      = 0.3f;
constexpr float ITEM_USE_SPEED_MULT      = 0.2f;
constexpr float GRAVITY                  = 0.08f;
constexpr float JUMP_STRENGTH            = 0.41999998688697815f;
constexpr float SPRINT_JUMP_BOOST        = 0.2f;
constexpr float AIR_FLYING_SPEED         = 0.02f;
constexpr float AIR_SPRINT_FLYING_SPEED  = 0.025999999f;
constexpr float STEP_HEIGHT              = 0.6f;
constexpr float SAFE_FALL_DISTANCE       = 3.0f;
constexpr float ENTITY_INTERACT_RANGE    = 3.0f;
constexpr float BLOCK_INTERACT_RANGE     = 4.5f;

// Friction & Drag
constexpr float DEFAULT_FRICTION         = 0.6f;
constexpr float AIR_DRAG_HORZ            = 0.91f;
constexpr float VERTICAL_DRAG            = 0.98f;
constexpr float INPUT_SCALE              = 0.98f;
constexpr float PLAYER_HORZ_STOP_SQR     = 9.0e-6f;
constexpr float ENTITY_VERT_STOP         = 0.003f;
constexpr int   JUMP_COOLDOWN_TICKS      = 10;

// Fluid Physics (LivingEntity.travelInFluid)
constexpr float WATER_DRAG_HORZ          = 0.8f;
constexpr float WATER_SPRINT_DRAG_HORZ   = 0.9f;
constexpr float WATER_DRAG_VERT          = 0.8f;
constexpr float WATER_ACCEL              = 0.02f;
constexpr float WATER_GRAVITY_FACTOR     = 0.25f; // gravity / 4.0 in water (0.02)
constexpr float WATER_SWIM_UP_BOOST      = 0.04f; // jumpInLiquid
constexpr float LAVA_DRAG                = 0.5f;
constexpr float LAVA_ACCEL               = 0.02f;
constexpr float LAVA_GRAVITY_FACTOR      = 0.25f;
constexpr int   MAX_AIR_SUPPLY           = 300;   // 15 seconds underwater
constexpr int   DROWN_DAMAGE_INTERVAL    = 20;    // 2.0 HP every 20 ticks at 0 air

// Climbing & Special Blocks
constexpr float LADDER_CLIMB_SPEED       = 0.2f;
constexpr float LADDER_MAX_FALL_SPEED    = -0.15f;
constexpr float LADDER_MAX_HORZ_SPEED    = 0.15f;
constexpr float COBWEB_STUCK_XZ          = 0.25f;
constexpr float COBWEB_STUCK_Y           = 0.05f;
constexpr float BERRY_STUCK_XZ           = 0.8f;
constexpr float BERRY_STUCK_Y            = 0.75f;

// Combat & Armor (CombatRules)
constexpr float ARMOR_TOUGHNESS_BASE     = 2.0f;
constexpr float ARMOR_TOUGHNESS_DIV      = 4.0f;
constexpr float ARMOR_MIN_RATIO          = 0.2f;
constexpr float ARMOR_MAX_EFFECTIVE      = 20.0f;
constexpr float ARMOR_PROTECTION_DIV     = 25.0f;
constexpr int   DAMAGE_COOLDOWN_MAX      = 20;
constexpr int   DAMAGE_COOLDOWN_INVULN   = 10;
constexpr int   HURT_DURATION            = 10;
constexpr float BASE_KNOCKBACK           = 0.4000000059604645f;
constexpr float SPRINT_KNOCKBACK_BONUS   = 0.5f;
constexpr float KNOCKBACK_Y_CAP          = 0.4f;
constexpr float ATTACKER_SPRINT_SLOWDOWN = 0.6f;
constexpr float CRIT_MULTIPLIER          = 1.5f;
constexpr float FULL_STRENGTH_THRESH     = 0.9f;
constexpr int   SHIELD_RAISE_DELAY       = 5;
constexpr int   SHIELD_DISABLE_TICKS     = 100;

// Food & Hunger (FoodData)
constexpr int   DEFAULT_FOOD             = 20;
constexpr float DEFAULT_SATURATION       = 5.0f;
constexpr float MAX_EXHAUSTION           = 40.0f;
constexpr float EXHAUSTION_THRESH        = 4.0f;
constexpr int   FAST_REGEN_TICKS         = 10;
constexpr int   SLOW_REGEN_TICKS         = 80;
constexpr int   STARVE_TICKS             = 80;
constexpr int   SPRINT_MIN_FOOD          = 6;
constexpr int   EAT_DURATION_TICKS       = 32;

// Projectiles & Item Entities
constexpr float ARROW_GRAVITY            = 0.05f;
constexpr float ARROW_DRAG               = 0.99f;
constexpr float ARROW_MAX_SPEED          = 3.0f;
constexpr float PEARL_GRAVITY            = 0.03f;
constexpr float PEARL_DRAG               = 0.99f;
constexpr float PEARL_SPEED              = 1.5f;
constexpr float PEARL_SELF_DAMAGE        = 5.0f;
constexpr float FIREBALL_SPEED           = 1.0f;
constexpr float WIND_CHARGE_SPEED        = 1.5f;
constexpr float ITEM_GRAVITY             = 0.04f;
constexpr float ITEM_DRAG                = 0.98f;
constexpr int   ITEM_PICKUP_DELAY        = 10;
constexpr int   ITEM_DESPAWN_TICKS       = 6000;

// World Dimensions & Capacity Defaults
constexpr int   INV_SLOTS                = 36;
constexpr int   HOTBAR_SLOTS             = 9;
constexpr int   ARMOR_SLOTS              = 4;
constexpr int   MAX_MOBS_PER_ENV         = 32;
constexpr int   MAX_DROPS_PER_ENV        = 32;
constexpr int   MAX_PROJ_PER_ENV         = 16;
constexpr int   MAX_FURNACES_PER_ENV     = 4;
constexpr int   MAX_CHESTS_PER_ENV       = 6;
constexpr int   CHEST_SLOTS              = 12;
constexpr int   MAX_BREWING_PER_ENV      = 2;
constexpr int   MAX_HOPPERS_PER_ENV      = 4;
constexpr int   MAX_CRYSTALS_PER_ENV     = 10;
constexpr int   MAX_BLOCK_TICKS_PER_ENV  = 128;
constexpr int   DELTA_TABLE_CAPACITY     = 2048; // Power of 2, 16 KB per env!
constexpr int   DELTA_TABLE_MASK         = DELTA_TABLE_CAPACITY - 1;

// Dimension IDs
constexpr uint8_t DIM_OVERWORLD          = 0;
constexpr uint8_t DIM_NETHER             = 1;
constexpr uint8_t DIM_END                = 2;
constexpr int     NUM_DIMENSIONS         = 3;

// Exact Minecraft 26.3 Damage Types (governs Armor, Protection, Fire/Blast/Proj Prot, Immunities)
enum DamageType : uint8_t {
    DMG_MELEE      = 0,
    DMG_PROJECTILE = 1,
    DMG_EXPLOSION  = 2,
    DMG_FIRE       = 3,
    DMG_LAVA       = 4,
    DMG_FALL       = 5,
    DMG_DROWN      = 6,
    DMG_SUFFOCATE  = 7,
    DMG_FREEZE     = 8,
    DMG_SONIC_BOOM = 9,
    DMG_LIGHTNING  = 10,
    DMG_THORNS     = 11,
    DMG_KINETIC    = 12,
    DMG_VOID       = 13,
    DMG_MAGIC      = 14,
    DMG_WITHER     = 15,
};

// Potion Types stored in ItemStack::damage for POTION / SPLASH_POTION
enum PotionTypeId : uint8_t {
    POT_WATER       = 0,
    POT_AWKWARD     = 1,
    POT_HEALING     = 2,
    POT_HEALING_II  = 3,
    POT_STRENGTH    = 4,
    POT_STRENGTH_II = 5,
    POT_SPEED       = 6,
    POT_SPEED_II    = 7,
    POT_FIRE_RES    = 8,
    POT_REGEN       = 9,
    POT_REGEN_II    = 10,
    POT_POISON      = 11,
    POT_HARMING     = 12,
    POT_WEAKNESS    = 13,
    POT_SLOW_FALL   = 14,
};

// Interact sub-actions
enum InteractAction : int8_t {
    INTERACT_NONE           = 0,
    INTERACT_WORLD          = 1,  // Open door/lever/button/furnace/chest/bed/anchor/auto-armor
    INTERACT_ENCHANT_T1     = 2,  // Enchant held item tier 1
    INTERACT_ENCHANT_T2     = 3,  // Enchant held item tier 2
    INTERACT_ENCHANT_T3     = 4,  // Enchant held item tier 3
    INTERACT_ANVIL_REPAIR   = 5,  // Repair/combine held item at anvil
    INTERACT_BREW_LOAD      = 6,  // Load brewing stand & collect brewed potions
    INTERACT_VILLAGER_TRADE = 7,  // Trade with nearest villager (uses 377 official trades!)
    INTERACT_TAME_BREED     = 8,  // Feed/tame/shear nearest mob
    INTERACT_CHEST_LOOT     = 9,  // Loot nearest chest into inventory
    INTERACT_SMITHING       = 10, // Upgrade Diamond -> Netherite at Smithing Table
    INTERACT_GRINDSTONE     = 11, // Disenchant held item for XP refund
    INTERACT_STONECUTTER    = 12, // Stonecut held stone block
    INTERACT_ENDER_CHEST    = 13, // Deposit/withdraw persistent cross-dim Ender Chest
    INTERACT_BARTER_PIGLIN  = 14, // Barter Gold Ingot with nearest Piglin
    INTERACT_MOUNT_VEHICLE  = 15, // Toggle Boat / Minecart / Horse / Strider mount
    INTERACT_CURE_ZOMBIE    = 16, // Cure Zombie Villager with Weakness + Golden Apple
};

// Observation dimensions
constexpr int   OBS_PLAYER_DIM           = 64;
constexpr int   OBS_VOXEL_RX             = 5;  // 11x9x11 = 1089 local voxels
constexpr int   OBS_VOXEL_RY             = 4;
constexpr int   OBS_VOXEL_RZ             = 5;
constexpr int   OBS_VOXEL_DX             = 2 * OBS_VOXEL_RX + 1;
constexpr int   OBS_VOXEL_DY             = 2 * OBS_VOXEL_RY + 1;
constexpr int   OBS_VOXEL_DZ             = 2 * OBS_VOXEL_RZ + 1;
constexpr int   OBS_VOXEL_COUNT          = OBS_VOXEL_DX * OBS_VOXEL_DY * OBS_VOXEL_DZ;
constexpr int   OBS_NEAREST_ENTITIES     = 16;
constexpr int   OBS_ENTITY_FEAT_DIM      = 12;

// Action dimensions
constexpr int   ACTION_DISC_DIM          = 10; // fwd, strafe, jump, sprint, sneak, attack/mine, use/place, hotbar_slot, craft_recipe_id, interact
constexpr int   ACTION_AIM_DIM           = 2;  // delta_yaw, delta_pitch
constexpr int   STATS_DIM                = 16; // float32 per-env telemetry exported by mccuda_get_stats_*

// Configurable RL reward presets (SimConfig::reward_preset)
enum RewardPreset : uint8_t {
    REWARD_DEFAULT        = 0, // Built-in dense survival rewards
    REWARD_WOOD_TO_IRON   = 1, // Mining/crafting/smelting tech progression (Wood -> Stone -> Iron)
    REWARD_NETHER_BASTION = 2, // Portals, piglin barters, blaze combat, chest looting
    REWARD_ENDER_DRAGON   = 3, // Stronghold, End Crystals, Ender Dragon kill
    REWARD_NONE           = 4, // Zero CUDA reward (custom reward computed in Python/PyTorch)
};

// Base world generator selection (SimConfig::worldgen_mode)
enum WorldGenMode : uint8_t {
    WORLDGEN_NOISEROUTER = 0, // Default: Official compiled MC 26.3 NoiseRouter (Overworld + Nether + End)
    WORLDGEN_FAST_LEGACY = 1, // Fast synthetic terrain + structures (for quick synthetic tests)
};

// Fluid meta encoding (bits 0..3 = distance 0..7; 0 = source, 8 = falling)
constexpr uint8_t FLUID_SOURCE           = 0;
constexpr uint8_t FLUID_FALLING          = 8;
constexpr uint8_t WATER_MAX_DIST         = 7;
constexpr uint8_t LAVA_MAX_DIST          = 3; // Overworld

// Status effect indices
enum StatusEffectId : uint8_t {
    EFF_SPEED         = 0,
    EFF_SLOWNESS      = 1,
    EFF_HASTE         = 2,
    EFF_MINING_FATIGUE= 3,
    EFF_STRENGTH      = 4,
    EFF_WEAKNESS      = 5,
    EFF_REGENERATION  = 6,
    EFF_POISON        = 7,
    EFF_RESISTANCE    = 8,
    EFF_FIRE_RES      = 9,
    EFF_WATER_BREATH  = 10,
    EFF_JUMP_BOOST    = 11,
    EFF_HUNGER        = 12,
    EFF_LEVITATION    = 13,
    EFF_WITHER        = 14,
    EFF_SLOW_FALLING  = 15,
    EFF_DARKNESS      = 16,
    EFF_BAD_OMEN      = 17,
    EFF_HERO_VILLAGE  = 18,
    EFF_NUM           = 19,
};

// Projectile types
enum ProjectileKind : uint8_t {
    PROJ_NONE           = 0,
    PROJ_ARROW          = 1,
    PROJ_ENDER_PEARL    = 2,
    PROJ_FIREBALL       = 3, // Ghast large explosive fireball (deflectable!)
    PROJ_SMALL_FIREBALL = 4, // Blaze small fire projectile
    PROJ_WIND_CHARGE    = 5, // Player / Breeze wind charge
    PROJ_WITHER_SKULL   = 6,
    PROJ_POTION_HARM    = 7, // Witch / Splash potion
    PROJ_TRIDENT        = 8, // Thrown Trident (Loyalty / Channeling / Impaling)
    PROJ_SHULKER_BULLET = 9, // Homing Shulker bullet (applies Levitation!)
    PROJ_DRAGON_BREATH  = 10,// Ender Dragon acid fireball
};

// Biomes
enum BiomeId : uint8_t {
    BIOME_PLAINS       = 0,
    BIOME_FOREST       = 1,
    BIOME_BIRCH_FOREST = 2,
    BIOME_TAIGA        = 3,
    BIOME_DESERT       = 4,
    BIOME_SAVANNA      = 5,
    BIOME_SNOWY_PLAINS = 6,
    BIOME_JUNGLE       = 7,
    BIOME_SWAMP        = 8,
    BIOME_MOUNTAINS    = 9,
    BIOME_OCEAN        = 10,
    BIOME_RIVER        = 11,
    BIOME_BADLANDS     = 12,
    BIOME_CHERRY_GROVE = 13,
};

} // namespace mc
} // namespace mccuda
