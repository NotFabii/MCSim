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

// Combat - Melee Weapons (Items + ToolMaterial.DIAMOND)
constexpr float FIST_DAMAGE                = 1.0f;
constexpr float FIST_ATTACK_SPEED          = 4.0f;
constexpr float DIAMOND_SWORD_DAMAGE       = 7.0f;
constexpr float DIAMOND_SWORD_ATTACK_SPEED = 1.6f;
constexpr float DIAMOND_SWORD_COOLDOWN     = 20.0f / DIAMOND_SWORD_ATTACK_SPEED; // 12.5f ticks
constexpr float DIAMOND_AXE_DAMAGE         = 9.0f;
constexpr float DIAMOND_AXE_ATTACK_SPEED   = 1.0f;
constexpr float DIAMOND_AXE_COOLDOWN       = 20.0f / DIAMOND_AXE_ATTACK_SPEED;   // 20.0f ticks
constexpr float SHARPNESS_V_BONUS          = 3.0f;  // 0.5 * 5 + 0.5
constexpr float ATTACK_STRENGTH_OFFSET     = 0.5f;  // getAttackStrengthScale(0.5f)
constexpr float ATTACK_BASE_SCALE_MIN      = 0.2f;
constexpr float ATTACK_BASE_SCALE_RANGE    = 0.8f;
constexpr float FULL_STRENGTH_THRESHOLD    = 0.9f;
constexpr float CRIT_DAMAGE_MULTIPLIER     = 1.5f;

// Combat - Shield (net.minecraft.world.item.component.BlocksAttacks)
constexpr int   SHIELD_RAISE_DELAY_TICKS   = 5;     // 0.25s raise delay before blocking
constexpr int   SHIELD_DISABLE_TICKS       = 100;   // 5.0s axe shield disable

// Combat - Ranged Weapons & Projectiles (BowItem, CrossbowItem, AbstractArrow, ThrownSplashPotion)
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
constexpr int   MAX_PROJECTILES_PER_ARENA  = 4;
constexpr int   PROJECTILE_MAX_AGE_TICKS   = 200;

// Potions & Status Effects (HealOrHarmMobEffect, MobEffects)
constexpr float INSTANT_HEALTH_II_HEAL     = 8.0f;  // 4 << 1 = 8 HP (4 hearts) at direct hit
constexpr float SPEED_II_MULTIPLIER        = 0.4f;  // +40% movement speed (ADD_MULTIPLIED_TOTAL)
constexpr float STRENGTH_II_DAMAGE_BONUS   = 6.0f;  // +6.0 base attack damage (+3.0 * (amp + 1))
constexpr int   SPEED_II_DURATION_TICKS    = 1800;  // 1:30 @ 20 TPS
constexpr int   STRENGTH_II_DURATION_TICKS = 1800;  // 1:30 @ 20 TPS

// Food Items (Golden Carrot — DiaPot standard)
constexpr int   EAT_DURATION_TICKS         = 32;    // 1.6s eat duration
constexpr int   GOLDEN_CARROT_FOOD         = 6;
constexpr float GOLDEN_CARROT_SATURATION   = 14.4f;

// Combat - Diamond Armor (ArmorMaterials.DIAMOND)
constexpr float DIAMOND_ARMOR_POINTS       = 20.0f;
constexpr float DIAMOND_ARMOR_TOUGHNESS    = 8.0f;
constexpr float DIAMOND_KB_RESISTANCE      = 0.0f;
constexpr float PROT_IV_FULL_EPF           = 16.0f; // 4 pieces * 4 EPF => 64% post-armor reduction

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

// Observation / Action Layout Dimensions
constexpr int   NUM_PLAYERS                = 2;
constexpr int   DISCRETE_ACTION_DIM        = 8;    // fwd, strafe, jump, sprint, sneak, attack, use_item, item_slot
constexpr int   AIM_ACTION_DIM             = 2;    // delta_yaw, delta_pitch
constexpr int   OBS_DIM_SWORD              = 44;   // Base egocentric features (bit-identical to v0.1!)
constexpr int   OBS_DIM                    = 76;   // 44 base + 32 kit/item/status/projectile features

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
