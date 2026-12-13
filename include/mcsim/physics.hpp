#pragma once

#include <cmath>
#include "mcsim/constants.hpp"
#include "mcsim/config.hpp"
#include "mcsim/types.hpp"
#include "mcsim/math_utils.hpp"

namespace mcsim {

// ============================================================================
// Exact Minecraft 26.4 Player Movement, Collision, Pushing, & Food/Regen
// ============================================================================

MCSIM_HD void add_exhaustion(PlayerState& p, float amount, const SimConfig& cfg) {
    if (!cfg.enable_natural_regen) return;
    p.exhaustion = min_f(p.exhaustion + amount, mc::MAX_EXHAUSTION);
}

// LocalPlayer.distanceToUnitSquare + modifyInputSpeedForSquareMovement
MCSIM_HD void modify_input_square(float& x, float& y) {
    const float len = sqrtf(x * x + y * y);
    if (len <= 0.0f) return;
    const float inv_len = 1.0f / len;
    const float dx = x * inv_len;
    const float dy = y * inv_len;
    const float ax = abs_f(dx);
    const float ay = abs_f(dy);
    const float ratio = (ay > ax) ? (ax / ay) : (ay / ax);
    const float dist_unit_sq = sqrtf(1.0f + ratio * ratio);
    const float scale = min_f(len * dist_unit_sq, 1.0f);
    x = dx * scale;
    y = dy * scale;
}

// Compute exact Minecraft 26.4 moveRelative acceleration vector
MCSIM_HD void move_relative(PlayerState& p, float accel, float xxa, float zza) {
    const real_t rx = static_cast<real_t>(xxa);
    const real_t rz = static_cast<real_t>(zza);
    const real_t len_sqr = rx * rx + rz * rz;
    if (len_sqr < static_cast<real_t>(mc::INPUT_LEN_SQR_EPS)) return;

    real_t sx = rx;
    real_t sz = rz;
    if (len_sqr > real_t(1)) {
        const real_t inv = real_t(1) / sqrt(len_sqr);
        sx *= inv;
        sz *= inv;
    }
    const real_t sc = static_cast<real_t>(accel);
    sx *= sc;
    sz *= sc;

    const float rad = p.yaw * mc::DEG_TO_RAD;
    const real_t s = static_cast<real_t>(sinf(rad));
    const real_t c = static_cast<real_t>(cosf(rad));

    p.vx += sx * c - sz * s;
    p.vz += sz * c + sx * s;
}

// Exact Arena AABB Collision + restituteMovementAfterCollisions + checkFallDamage
MCSIM_HD void move_and_collide_arena(PlayerState& p, const SimConfig& cfg) {
    const real_t hw = static_cast<real_t>(mc::PLAYER_HALF_WIDTH);
    const real_t h  = static_cast<real_t>(p.is_crouching ? mc::PLAYER_HEIGHT_CROUCHING
                                                         : mc::PLAYER_HEIGHT_STANDING);

    const real_t min_x = -static_cast<real_t>(cfg.arena_half_x) + hw;
    const real_t max_x =  static_cast<real_t>(cfg.arena_half_x) - hw;
    const real_t min_z = -static_cast<real_t>(cfg.arena_half_z) + hw;
    const real_t max_z =  static_cast<real_t>(cfg.arena_half_z) - hw;
    const real_t min_y =  real_t(0);
    const real_t max_y =  static_cast<real_t>(cfg.arena_height) - h;

    const real_t req_dx = p.vx;
    const real_t req_dy = p.vy;
    const real_t req_dz = p.vz;

    const real_t old_x = p.x;
    const real_t old_y = p.y;
    const real_t old_z = p.z;

    const real_t unc_x = old_x + req_dx;
    const real_t unc_y = old_y + req_dy;
    const real_t unc_z = old_z + req_dz;

    const real_t new_x = clamp_r(unc_x, min_x, max_x);
    const real_t new_y = clamp_r(unc_y, min_y, max_y);
    const real_t new_z = clamp_r(unc_z, min_z, max_z);

    const real_t act_dx = new_x - old_x;
    const real_t act_dy = new_y - old_y;
    const real_t act_dz = new_z - old_z;

    // Entity.move threshold: only commit position if lengthSqr > 1e-7 or collided
    const real_t act_len_sqr = act_dx * act_dx + act_dy * act_dy + act_dz * act_dz;
    const real_t req_len_sqr = req_dx * req_dx + req_dy * req_dy + req_dz * req_dz;
    if (act_len_sqr > real_t(1e-7) || (req_len_sqr - act_len_sqr) < real_t(1e-7)) {
        p.x = new_x;
        p.y = new_y;
        p.z = new_z;
    }

    const bool x_coll        = (unc_x < min_x) || (unc_x > max_x);
    const bool z_coll        = (unc_z < min_z) || (unc_z > max_z);
    const bool horiz_coll    = x_coll || z_coll;
    const bool y_coll_below  = (unc_y < min_y);
    const bool y_coll_above  = (unc_y > max_y);
    const bool vert_coll     = y_coll_below || y_coll_above;
    const bool on_ground_now = y_coll_below || (old_y <= min_y && req_dy <= real_t(0));

    p.horiz_collision = horiz_coll ? 1 : 0;
    p.on_ground       = on_ground_now ? 1 : 0;

    // Fall distance & fall damage (Entity.checkFallDamage + LivingEntity.causeFallDamage)
    if (on_ground_now) {
        if (p.fall_distance > mc::SAFE_FALL_DISTANCE && cfg.enable_fall_damage) {
            const float raw_fall = ceilf(p.fall_distance - mc::SAFE_FALL_DISTANCE);
            if (raw_fall > 0.0f) {
                // Fall damage bypasses armor (only reduced by Feather Falling / Prot EPF)
                float fall_dmg = raw_fall;
                if (cfg.protection_epf > 0.0f) {
                    const float epf = clamp_f(cfg.protection_epf, 0.0f, 20.0f);
                    fall_dmg *= (1.0f - epf / 25.0f);
                }
                p.health = max_f(0.0f, p.health - fall_dmg);
            }
        }
        p.fall_distance = 0.0f;
    } else if (act_dy < real_t(0)) {
        p.fall_distance -= static_cast<float>(act_dy);
    } else if (act_dy > real_t(0)) {
        // Rising does not accumulate fall distance (matches vanilla jump apex behavior)
        p.fall_distance = 0.0f;
    }

    // restituteMovementAfterCollisions (bounciness == 0 on solid arena blocks)
    if (x_coll) p.vx = real_t(0);
    if (z_coll) p.vz = real_t(0);
    if (vert_coll) p.vy = real_t(0);

    // Exhaustion from sprinting on ground (Player.checkMovementStatistics: 0.1f per meter)
    if (on_ground_now && p.is_sprinting) {
        const float horiz_dist = sqrtf(static_cast<float>(act_dx * act_dx + act_dz * act_dz));
        if (horiz_dist > 0.0f) {
            // Vanilla rounds cm = round(dist * 100), exhaustion += 0.1f * cm * 0.01f
            add_exhaustion(p, mc::EXHAUSTION_SPRINT_PER_M * horiz_dist, cfg);
        }
    }
}

// Full 1-tick player movement update (LocalPlayer.aiStep + LivingEntity.aiStep + travelInAir)
MCSIM_HD void tick_player_movement(PlayerState& p, const PlayerAction& act, const SimConfig& cfg) {
    // 1. Update camera rotation (clamped turn speed per tick)
    const float max_turn = cfg.max_turn_deg_per_tick;
    const float dyaw   = clamp_f(act.delta_yaw, -max_turn, max_turn);
    const float dpitch = clamp_f(act.delta_pitch, -max_turn, max_turn);
    p.yaw   = wrap_degrees(p.yaw + dyaw);
    p.pitch = clamp_f(p.pitch + dpitch, -90.0f, 90.0f);

    // 2. Decrement per-tick timers (LivingEntity.baseTick + aiStep)
    if (p.hurt_time > 0)       p.hurt_time--;
    if (p.damage_cooldown > 0) p.damage_cooldown--;
    if (p.no_jump_delay > 0)   p.no_jump_delay--;

    // 3. KeyboardInput.tick() -> normalized Vec2(strafe, forward)
    float move_x = static_cast<float>(act.strafe);  // +1 = left (A), -1 = right (D)
    float move_y = static_cast<float>(act.forward); // +1 = forward (W), -1 = back (S)
    const float raw_len_sq = move_x * move_x + move_y * move_y;
    if (raw_len_sq > 1.0f) {
        const float inv = 1.0f / sqrtf(raw_len_sq);
        move_x *= inv;
        move_y *= inv;
    }

    const bool has_forward_impulse = (move_y > mc::FORWARD_IMPULSE_EPS);
    const bool has_enough_food     = (!cfg.enable_natural_regen) || (p.food_level > mc::SPRINT_MIN_FOOD);

    // 4. Crouching & Sprint state transitions (LocalPlayer.aiStep)
    p.is_crouching = (act.sneak != 0) ? 1 : 0;

    if (!p.is_sprinting) {
        const bool can_start = has_forward_impulse && has_enough_food && !p.is_crouching;
        if (can_start && (act.sprint != 0)) {
            p.is_sprinting = 1;
        }
    }
    if (p.is_sprinting) {
        const bool should_stop = !has_enough_food || !has_forward_impulse || (p.horiz_collision != 0) || p.is_crouching;
        if (should_stop) {
            p.is_sprinting = 0;
        }
    }

    // 5. LocalPlayer.modifyInput(moveVector)
    float xxa = move_x;
    float zza = move_y;
    if (raw_len_sq > 0.0f) {
        xxa *= mc::INPUT_SCALE;
        zza *= mc::INPUT_SCALE;
        if (p.is_crouching) {
            xxa *= mc::SNEAKING_SPEED_MULTIPLIER;
            zza *= mc::SNEAKING_SPEED_MULTIPLIER;
        }
        modify_input_square(xxa, zza);
    }

    // 6. LivingEntity.aiStep velocity near-zero clamping (Player uses horizontalDistanceSqr < 9e-6)
    if (p.vx * p.vx + p.vz * p.vz < static_cast<real_t>(mc::PLAYER_HORZ_VEL_STOP_SQR)) {
        p.vx = real_t(0);
        p.vz = real_t(0);
    }
    if (abs_r(p.vy) < static_cast<real_t>(mc::ENTITY_VERT_VEL_STOP)) {
        p.vy = real_t(0);
    }

    // 7. Jump (LivingEntity.aiStep + jumpFromGround)
    if (act.jump != 0) {
        if (p.on_ground && p.no_jump_delay == 0) {
            p.vy = max_r(static_cast<real_t>(mc::JUMP_STRENGTH), p.vy);
            if (p.is_sprinting) {
                const float rad = p.yaw * mc::DEG_TO_RAD;
                p.vx += static_cast<real_t>(-sinf(rad) * mc::SPRINT_JUMP_BOOST);
                p.vz += static_cast<real_t>( cosf(rad) * mc::SPRINT_JUMP_BOOST);
                add_exhaustion(p, mc::EXHAUSTION_SPRINT_JUMP, cfg);
            } else {
                add_exhaustion(p, mc::EXHAUSTION_JUMP, cfg);
            }
            p.no_jump_delay = mc::JUMP_COOLDOWN_TICKS;
        }
    } else {
        p.no_jump_delay = 0;
    }

    // 8. LivingEntity.travelInAir -> handleRelativeFrictionAndCalculateMovement
    // Note: blockFriction = 0.6f onGround else 1.0f.
    // On normal ground blocks (f = 0.6f): 0.21600002f / (0.6f^3) == 1.0f, so accel == speed.
    const bool was_on_ground = (p.on_ground != 0);
    const float block_friction = was_on_ground ? mc::DEFAULT_BLOCK_FRICTION : 1.0f;
    const float speed_attr = p.is_sprinting ? mc::SPRINT_MOVEMENT_SPEED : mc::BASE_MOVEMENT_SPEED;
    const float accel = was_on_ground
        ? speed_attr
        : (p.is_sprinting ? mc::AIR_SPRINT_FLYING_SPEED : mc::AIR_FLYING_SPEED);

    move_relative(p, accel, xxa, zza);

    // 9. Entity.move + Arena Collision
    move_and_collide_arena(p, cfg);

    // 10. Gravity & Drag (LivingEntity.travelInAir)
    p.vy -= static_cast<real_t>(mc::GRAVITY);
    const real_t horz_drag = static_cast<real_t>(block_friction * mc::AIR_DRAG_BASE);
    const real_t vert_drag = static_cast<real_t>(mc::VERTICAL_DRAG);
    p.vx *= horz_drag;
    p.vy *= vert_drag;
    p.vz *= horz_drag;
}

// Exact Entity.push(Entity) between the two players when AABBs overlap
MCSIM_HD void resolve_entity_push(PlayerState& p0, PlayerState& p1, const SimConfig& cfg) {
    if (!cfg.enable_entity_push) return;
    if (!aabb_intersects(player_aabb(p0), player_aabb(p1))) return;

    real_t dx = p1.x - p0.x;
    real_t dz = p1.z - p0.z;
    real_t m = max_r(abs_r(dx), abs_r(dz));
    if (m >= static_cast<real_t>(mc::PUSH_MIN_DIST)) {
        m = sqrt(m);
        dx /= m;
        dz /= m;
        real_t inv = real_t(1) / m;
        if (inv > real_t(1)) inv = real_t(1);
        dx *= inv * static_cast<real_t>(mc::PUSH_STRENGTH);
        dz *= inv * static_cast<real_t>(mc::PUSH_STRENGTH);

        // Vanilla applies push from both p0.pushEntities() and p1.pushEntities() in the same tick!
        // Each Entity.push(other) pushes self by (-dx, -dz) and other by (+dx, +dz),
        // so both players evaluating pushEntities() applies 2x the single-pair impulse.
        // We compute once per pair for symmetry:
        const real_t two = real_t(2);
        p0.vx -= dx * two;
        p0.vz -= dz * two;
        p1.vx += dx * two;
        p1.vz += dz * two;
    }
}

// Exact net.minecraft.world.food.FoodData.tick(ServerPlayer)
MCSIM_HD void tick_food_and_regen(PlayerState& p, const SimConfig& cfg) {
    if (!cfg.enable_natural_regen) return;
    if (p.health <= 0.0f) return;

    if (p.exhaustion > mc::EXHAUSTION_THRESHOLD) {
        p.exhaustion -= mc::EXHAUSTION_THRESHOLD;
        if (p.saturation > 0.0f) {
            p.saturation = max_f(p.saturation - 1.0f, 0.0f);
        } else {
            p.food_level = (p.food_level > 0) ? (p.food_level - 1) : 0;
        }
    }

    const bool can_heal = (p.health > 0.0f && p.health < mc::MAX_HEALTH);
    if (p.saturation > 0.0f && can_heal && p.food_level >= 20) {
        p.food_tick_timer++;
        if (p.food_tick_timer >= mc::FAST_REGEN_TICKS) {
            const float f = min_f(p.saturation, mc::REGEN_EXHAUSTION_COST);
            p.health = min_f(mc::MAX_HEALTH, p.health + f / mc::REGEN_EXHAUSTION_COST);
            add_exhaustion(p, f, cfg);
            p.food_tick_timer = 0;
        }
    } else if (p.food_level >= 18 && can_heal) {
        p.food_tick_timer++;
        if (p.food_tick_timer >= mc::SLOW_REGEN_TICKS) {
            p.health = min_f(mc::MAX_HEALTH, p.health + 1.0f);
            add_exhaustion(p, mc::REGEN_EXHAUSTION_COST, cfg);
            p.food_tick_timer = 0;
        }
    } else {
        p.food_tick_timer = 0;
    }
}

} // namespace mcsim
