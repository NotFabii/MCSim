#pragma once

#include <cstdint>

namespace mcsim {

// Default to FP32 for maximum Ada/Ampere/Hopper consumer GPU throughput.
// Define MCSIM_USE_FP64 to compile with FP64 for double-precision parity checks.
#ifdef MCSIM_USE_FP64
using real_t = double;
#else
using real_t = float;
#endif

// ============================================================================
// Exact Minecraft Java Edition 26.4 Physics & Combat Constants
// Extracted directly from minecraft-26.4-client.jar via javap bytecode audit.
// ============================================================================

namespace mc {

// Timing
constexpr int   TICKS_PER_SECOND           = 20;
constexpr float DEG_TO_RAD                 = 0.017453292f; // Mth.DEG_TO_RAD (float)
constexpr float PI_F                       = 3.14159265358979323846f;

// Player Dimensions (net.minecraft.world.entity.Avatar)
constexpr float PLAYER_WIDTH               = 0.6f;
constexpr float PLAYER_HALF_WIDTH          = 0.3f;
constexpr float PLAYER_HEIGHT_STANDING     = 1.8f;
constexpr float PLAYER_EYE_STANDING        = 1.62f;
constexpr float PLAYER_HEIGHT_CROUCHING    = 1.5f;
constexpr float PLAYER_EYE_CROUCHING       = 1.27f;

// Player Base Attributes (Player.createAttributes & Attributes)
constexpr float MAX_HEALTH                 = 20.0f;
constexpr float BASE_MOVEMENT_SPEED        = 0.10000000149011612f; // 0.1f
constexpr float SPRINT_SPEED_MULTIPLIER    = 0.30000001192092896f; // ADD_MULTIPLIED_TOTAL (+30%)
constexpr float SPRINT_MOVEMENT_SPEED      = BASE_MOVEMENT_SPEED * (1.0f + SPRINT_SPEED_MULTIPLIER);
constexpr float SNEAKING_SPEED_MULTIPLIER  = 0.3f;
constexpr float ITEM_USE_SPEED_MULTIPLIER  = 0.2f;                 // LocalPlayer.modifyInput while using item
constexpr float GRAVITY                    = 0.08f;
constexpr float JUMP_STRENGTH              = 0.41999998688697815f; // 0.42f
constexpr float SPRINT_JUMP_BOOST          = 0.2f;
constexpr float AIR_FLYING_SPEED           = 0.02f;
constexpr float AIR_SPRINT_FLYING_SPEED    = 0.025999999f;
constexpr float ENTITY_INTERACTION_RANGE   = 3.0f;
constexpr float SAFE_FALL_DISTANCE         = 3.0f;
constexpr float PICK_RADIUS                = 0.0f;  // Entity.getPickRadius()

// Friction & Drag (LivingEntity.travelInAir & Block defaults)
constexpr float DEFAULT_BLOCK_FRICTION     = 0.6f;
constexpr float AIR_DRAG_BASE              = 0.91f;
constexpr float GROUND_DRAG_HORZ           = DEFAULT_BLOCK_FRICTION * AIR_DRAG_BASE; // 0.546f
constexpr float AIR_DRAG_HORZ              = AIR_DRAG_BASE;                          // 0.91f
constexpr float VERTICAL_DRAG              = 0.98f;
constexpr float INPUT_SCALE                = 0.98f;  // LocalPlayer.modifyInput
constexpr float FORWARD_IMPULSE_EPS        = 1.0e-5f; // ClientInput.hasForwardImpulse
constexpr float INPUT_LEN_SQR_EPS          = 1.0e-7f; // Entity.getInputVector

// Velocity Near-Zero Clamping (LivingEntity.aiStep)
constexpr float PLAYER_HORZ_VEL_STOP_SQR   = 9.0e-6f; // 0.003^2
constexpr float ENTITY_VERT_VEL_STOP       = 0.003f;
constexpr int   JUMP_COOLDOWN_TICKS        = 10;      // noJumpDelay

// Entity Pushing (Entity.push)
constexpr float PUSH_MIN_DIST              = 0.009999999776482582f; // 0.01f
constexpr float PUSH_STRENGTH              = 0.05000000074505806f;  // 0.05f

// Combat - Melee Weapons (Items + ToolMaterial.DIAMOND / NETHERITE + MaceItem)
constexpr float FIST_DAMAGE                = 1.0f;
constexpr float FIST_ATTACK_SPEED          = 4.0f;
constexpr float DIAMOND_SWORD_DAMAGE       = 7.0f;
constexpr float DIAMOND_SWORD_ATTACK_SPEED = 1.6f;
constexpr float DIAMOND_SWORD_COOLDOWN     = 20.0f / DIAMOND_SWORD_ATTACK_SPEED; // 12.5f ticks
constexpr float DIAMOND_AXE_DAMAGE         = 9.0f;
constexpr float DIAMOND_AXE_ATTACK_SPEED   = 1.0f;
constexpr float DIAMOND_AXE_COOLDOWN       = 20.0f / DIAMOND_AXE_ATTACK_SPEED;   // 20.0f ticks
constexpr float NETHERITE_SWORD_DAMAGE     = 8.0f;
constexpr float NETHERITE_AXE_DAMAGE       = 10.0f;
constexpr float MACE_BASE_DAMAGE           = 6.0f;  // 1.0 fist + 5.0 MaceItem
constexpr float MACE_ATTACK_SPEED          = 0.6f;  // 4.0 - 3.4f -> 33.33 ticks
constexpr float MACE_SMASH_FALL_THRESHOLD  = 1.5f;
constexpr float MACE_DENSITY_V_PER_BLOCK   = 2.5f;  // 0.5 * Density V
constexpr float MACE_BREACH_IV_ARMOR_MULT  = 0.40f; // 1.0 - 0.15 * Breach IV (bypasses 60% armor)
constexpr float MACE_WIND_BURST_I_LAUNCH_Y = 0.86f; // Wind Burst I upward impulse (~7.5 blocks)
constexpr float MACE_WIND_BURST_II_LAUNCH_Y = 1.55f; // Wind Burst II upward impulse (~14 blocks)
constexpr float MACE_SMASH_KNOCKBACK_RAD   = 3.5f;
constexpr int   FIREWORK_DURATION_3_TICKS  = 44;    // Flight Duration 3 rocket boost (~2.2s @ 20 TPS)
constexpr int   FIREWORK_COOLDOWN_TICKS    = 10;    // 0.5s trigger cooldown between firework boosts
constexpr float SHARPNESS_V_BONUS          = 3.0f;  // 0.5 * 5 + 0.5
constexpr float ATTACK_STRENGTH_OFFSET     = 0.5f;  // getAttackStrengthScale(0.5f)
constexpr float ATTACK_BASE_SCALE_MIN      = 0.2f;
constexpr float ATTACK_BASE_SCALE_RANGE    = 0.8f;
constexpr float FULL_STRENGTH_THRESHOLD    = 0.9f;
constexpr float CRIT_DAMAGE_MULTIPLIER     = 1.5f;

// Combat - Shield (net.minecraft.world.item.component.BlocksAttacks)
constexpr int   SHIELD_RAISE_DELAY_TICKS   = 5;     // 0.25s raise delay before blocking
constexpr int   SHIELD_DISABLE_TICKS       = 100;   // 5.0s axe shield disable

// Combat - Ranged Weapons & Projectiles (BowItem, CrossbowItem, AbstractArrow, SplashPotion, WindCharge, Pearl)
constexpr int   BOW_FULL_CHARGE_TICKS      = 20;    // 1.0s full draw
constexpr float BOW_MAX_SPEED              = 3.0f;  // blocks/tick
constexpr float BOW_MIN_POWER              = 0.1f;
constexpr int   CROSSBOW_CHARGE_TICKS      = 25;    // 1.25s load duration
constexpr float CROSSBOW_ARROW_SPEED       = 3.15f; // blocks/tick
constexpr float ARROW_BASE_DAMAGE          = 2.0f;
constexpr float ARROW_GRAVITY              = 0.05f;
constexpr float ARROW_AIR_DRAG             = 0.99f;
constexpr float POTION_THROW_SPEED         = 0.5f;
constexpr float POTION_THROW_PITCH_OFFSET  = -20.0f;
constexpr float POTION_GRAVITY             = 0.05f;
constexpr float POTION_AIR_DRAG            = 0.99f;
constexpr float POTION_SPLASH_RADIUS_XZ    = 4.0f;
constexpr float POTION_SPLASH_RADIUS_Y     = 2.0f;
constexpr int   POTION_THROW_COOLDOWN      = 6;     // Prevents accidental multi-pot waste in 1 tick
constexpr float WIND_CHARGE_SPEED          = 1.5f;  // WindChargeItem PROJECTILE_SHOOT_POWER
constexpr float WIND_CHARGE_EXPLODE_RADIUS = 1.2f;  // Double radius = 2.4 blocks
constexpr float WIND_CHARGE_KB_MULT        = 1.22f; // WindCharge SimpleExplosionDamageCalculator
constexpr int   WIND_CHARGE_COOLDOWN       = 10;    // 0.5s vanilla cooldown
constexpr float PEARL_THROW_SPEED          = 1.5f;
constexpr float PEARL_GRAVITY              = 0.03f;
constexpr float PEARL_AIR_DRAG             = 0.99f;
constexpr int   PEARL_COOLDOWN             = 20;    // 1.0s vanilla cooldown
constexpr float PEARL_SELF_DAMAGE          = 5.0f;  // Fall-mitigated self damage on teleport
constexpr int   MAX_PROJECTILES_PER_ARENA  = 6;
constexpr int   PROJECTILE_MAX_AGE_TICKS   = 200;

// Potions, Golden Apple, Totem & Status Effects
constexpr float INSTANT_HEALTH_II_HEAL     = 8.0f;  // 4 << 1 = 8 HP (4 hearts) at direct hit
constexpr float SPEED_II_MULTIPLIER        = 0.4f;  // +40% movement speed (ADD_MULTIPLIED_TOTAL)
constexpr float STRENGTH_II_DAMAGE_BONUS   = 6.0f;  // +6.0 base attack damage (+3.0 * (amp + 1))
constexpr int   SPEED_II_DURATION_TICKS    = 1800;  // 1:30 @ 20 TPS
constexpr int   STRENGTH_II_DURATION_TICKS = 1800;  // 1:30 @ 20 TPS
constexpr int   REGEN_II_TICK_INTERVAL     = 25;    // +1.0 HP every 25 ticks (1.25s)
constexpr int   GAPPLE_FOOD                = 4;
constexpr float GAPPLE_SATURATION          = 9.6f;
constexpr int   GAPPLE_REGEN_TICKS         = 100;   // 5s Regen II
constexpr float GAPPLE_ABSORPTION          = 4.0f;  // Absorption I (+2 hearts)
constexpr int   GAPPLE_ABSORPTION_TICKS    = 2400;  // 2 min
constexpr int   TOTEM_REGEN_TICKS          = 900;   // 45s Regen II
constexpr float TOTEM_ABSORPTION           = 8.0f;  // Absorption II (+4 hearts)
constexpr int   TOTEM_ABSORPTION_TICKS     = 100;   // 5s

// Food Items (Golden Carrot — DiaPot standard)
constexpr int   EAT_DURATION_TICKS         = 32;    // 1.6s eat duration
constexpr int   GOLDEN_CARROT_FOOD         = 6;
constexpr float GOLDEN_CARROT_SATURATION   = 14.4f;

// Combat - Diamond & Netherite Armor (ArmorMaterials.DIAMOND / NETHERITE)
constexpr float DIAMOND_ARMOR_POINTS       = 20.0f;
constexpr float DIAMOND_ARMOR_TOUGHNESS    = 8.0f;
constexpr float DIAMOND_KB_RESISTANCE      = 0.0f;
constexpr float NETHERITE_ARMOR_FULL       = 20.0f;
constexpr float NETHERITE_TOUGHNESS_FULL   = 12.0f;
constexpr float NETHERITE_KB_RES_FULL      = 0.4f;
constexpr float NETHERITE_ARMOR_ELYTRA     = 12.0f; // Helmet + Leggings + Boots (no chestplate)
constexpr float NETHERITE_TOUGHNESS_ELYTRA = 9.0f;
constexpr float NETHERITE_KB_RES_ELYTRA    = 0.3f;
constexpr float PROT_IV_FULL_EPF           = 16.0f; // 4 pieces * 4 EPF => 64% post-armor reduction
constexpr float PROT_IV_ELYTRA_EPF         = 12.0f; // 3 pieces * 4 EPF => 48% post-armor reduction
constexpr float FEATHER_FALLING_IV_EPF     = 12.0f; // 3 * 4 EPF for fall damage (total capped at 20 = 80%)

// CombatRules (net.minecraft.world.damagesource.CombatRules)
constexpr float ARMOR_TOUGHNESS_BASE       = 2.0f;
constexpr float ARMOR_TOUGHNESS_DIV        = 4.0f;
constexpr float ARMOR_MIN_RATIO            = 0.2f;
constexpr float ARMOR_MAX_EFFECTIVE        = 20.0f;
constexpr float ARMOR_PROTECTION_DIV       = 25.0f;

// Damage Cooldown / Invulnerability (LivingEntity.hurtServer)
constexpr int   DAMAGE_COOLDOWN_MAX        = 20;
constexpr int   DAMAGE_COOLDOWN_INVULN     = 10; // Invulnerable when damageCooldownTime > 10
constexpr int   HURT_DURATION              = 10;

// Knockback (LivingEntity.dealDefaultKnockback, LivingEntity.knockback, Player.causeExtraKnockback)
constexpr float BASE_KNOCKBACK_STRENGTH    = 0.4000000059604645f; // 0.4f
constexpr float SPRINT_KNOCKBACK_BONUS     = 0.5f;
constexpr float KNOCKBACK_Y_CAP            = 0.4f;
constexpr float KNOCKBACK_MIN_DIR_SQR      = 9.999999747378752e-6f;
constexpr float ATTACKER_SPRINT_SLOWDOWN   = 0.6f;

// Food & Natural Regeneration (net.minecraft.world.food.FoodData)
constexpr int   DEFAULT_FOOD_LEVEL         = 20;
constexpr float DEFAULT_SATURATION         = 5.0f;
constexpr float MAX_EXHAUSTION             = 40.0f;
constexpr float EXHAUSTION_THRESHOLD       = 4.0f;
constexpr int   FAST_REGEN_TICKS           = 10;
constexpr int   SLOW_REGEN_TICKS           = 80;
constexpr float REGEN_EXHAUSTION_COST      = 6.0f;
constexpr int   SPRINT_MIN_FOOD            = 6;    // foodLevel > 6
constexpr float EXHAUSTION_ATTACK          = 0.1f;
constexpr float EXHAUSTION_SPRINT_JUMP     = 0.2f;
constexpr float EXHAUSTION_JUMP            = 0.05f;
constexpr float EXHAUSTION_SPRINT_PER_M    = 0.1f; // 0.1f per block sprinted

// Kit IDs
constexpr uint8_t KIT_SWORD                = 0;
constexpr uint8_t KIT_AXE                  = 1;
constexpr uint8_t KIT_DIAPOT               = 2;
constexpr uint8_t KIT_MACE                 = 3;

// Active Item-Use Modes
constexpr uint8_t USE_NONE                 = 0;
constexpr uint8_t USE_SHIELD               = 1;
constexpr uint8_t USE_BOW                  = 2;
constexpr uint8_t USE_CROSSBOW             = 3;
constexpr uint8_t USE_EAT                  = 4;

// Projectile Types
constexpr uint8_t PROJ_NONE                = 0;
constexpr uint8_t PROJ_ARROW               = 1;
constexpr uint8_t PROJ_SPLASH_HEAL2        = 2;
constexpr uint8_t PROJ_SPLASH_SPEED2       = 3;
constexpr uint8_t PROJ_SPLASH_STRENGTH2    = 4;
constexpr uint8_t PROJ_WIND_CHARGE         = 5;
constexpr uint8_t PROJ_ENDER_PEARL         = 6;

// Observation / Action Layout Dimensions
constexpr int   NUM_PLAYERS                = 2;
constexpr int   DISCRETE_ACTION_DIM        = 9;    // fwd, strafe, jump, sprint, sneak, attack, use_item, item_slot, offhand_slot
constexpr int   AIM_ACTION_DIM             = 2;    // delta_yaw, delta_pitch
constexpr int   OBS_DIM_SWORD              = 44;   // Base egocentric features (bit-identical to v0.1!)
constexpr int   OBS_DIM_EXT                = 76;   // Axe & DiaPot slice (bit-identical to v0.5!)
constexpr int   OBS_DIM                    = 108;  // Full multi-kit observation (44 base + 32 axe/pot + 20 elymace + 12 pearl/altitude)

// Hit / Event Flag Bitmasks
constexpr uint8_t FLAG_SWUNG               = 1u << 0;
constexpr uint8_t FLAG_LANDED_HIT          = 1u << 1;
constexpr uint8_t FLAG_WAS_CRIT            = 1u << 2;
constexpr uint8_t FLAG_WAS_SPRINT_KB       = 1u << 3;
constexpr uint8_t FLAG_BLOCKED_IFRAMES     = 1u << 4;
constexpr uint8_t FLAG_KILLED_OPPONENT     = 1u << 5;
constexpr uint8_t FLAG_DIED                = 1u << 6;
constexpr uint8_t FLAG_SPECIAL_EVENT       = 1u << 7; // Shield block/disable or splash potion heal/buff

// Done Status Codes
constexpr uint8_t DONE_RUNNING             = 0;
constexpr uint8_t DONE_TERMINATED          = 1;
constexpr uint8_t DONE_TRUNCATED           = 2;

} // namespace mc
} // namespace mcsim
