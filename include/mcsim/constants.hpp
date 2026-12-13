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

// Combat - Diamond Sword (Items.DIAMOND_SWORD + ToolMaterial.DIAMOND)
// Player base ATTACK_DAMAGE = 1.0, sword = 3.0f + material bonus 3.0f => 7.0f
// Player base ATTACK_SPEED  = 4.0, sword modifier = -2.4f => 1.6 attacks/sec
constexpr float DIAMOND_SWORD_DAMAGE       = 7.0f;
constexpr float DIAMOND_SWORD_ATTACK_SPEED = 1.6f;
constexpr float DIAMOND_SWORD_COOLDOWN     = 20.0f / DIAMOND_SWORD_ATTACK_SPEED; // 12.5f ticks
constexpr float ATTACK_STRENGTH_OFFSET     = 0.5f;  // getAttackStrengthScale(0.5f)
constexpr float ATTACK_BASE_SCALE_MIN      = 0.2f;
constexpr float ATTACK_BASE_SCALE_RANGE    = 0.8f;
constexpr float FULL_STRENGTH_THRESHOLD    = 0.9f;
constexpr float CRIT_DAMAGE_MULTIPLIER     = 1.5f;

// Combat - Diamond Armor (ArmorMaterials.DIAMOND)
// Boots(3) + Leggings(6) + Chestplate(8) + Helmet(3) = 20 armor, 2.0f * 4 = 8.0f toughness
constexpr float DIAMOND_ARMOR_POINTS       = 20.0f;
constexpr float DIAMOND_ARMOR_TOUGHNESS    = 8.0f;
constexpr float DIAMOND_KB_RESISTANCE      = 0.0f;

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

// Observation / Action Layout Dimensions
constexpr int   NUM_PLAYERS                = 2;
constexpr int   DISCRETE_ACTION_DIM        = 7;    // fwd, strafe, jump, sprint, sneak, attack, reserved
constexpr int   AIM_ACTION_DIM             = 2;    // delta_yaw, delta_pitch
constexpr int   OBS_DIM                    = 44;   // Egocentric normalized observation vector per player

// Hit / Event Flag Bitmasks
constexpr uint8_t FLAG_SWUNG               = 1u << 0;
constexpr uint8_t FLAG_LANDED_HIT          = 1u << 1;
constexpr uint8_t FLAG_WAS_CRIT            = 1u << 2;
constexpr uint8_t FLAG_WAS_SPRINT_KB       = 1u << 3;
constexpr uint8_t FLAG_BLOCKED_IFRAMES     = 1u << 4;
constexpr uint8_t FLAG_KILLED_OPPONENT     = 1u << 5;
constexpr uint8_t FLAG_DIED                = 1u << 6;

// Done Status Codes
constexpr uint8_t DONE_RUNNING             = 0;
constexpr uint8_t DONE_TERMINATED          = 1;
constexpr uint8_t DONE_TRUNCATED           = 2;

} // namespace mc
} // namespace mcsim
