#pragma once

#include <cmath>
#include "mcsim/constants.hpp"
#include "mcsim/config.hpp"
#include "mcsim/types.hpp"
#include "mcsim/math_utils.hpp"
#include "mcsim/physics.hpp"
#include "mcsim/combat.hpp"

namespace mcsim {

// ============================================================================
// Arena Reset, Full 1-Tick Step, and Symmetric Egocentric Observation Builder
// ============================================================================

MCSIM_HD void reset_arena_impl(ArenaSoA& soa, int32_t env_id, const SimConfig& cfg) {
    uint64_t rng = soa.rng_state[env_id];

    const float dist  = rng_range(rng, cfg.spawn_distance_min, cfg.spawn_distance_max);
    const float angle = rng_range(rng, 0.0f, 2.0f * mc::PI_F);
    const float half_d = 0.5f * dist;

    // Keep spawns safely inside arena walls
    const float max_r = min_f(cfg.arena_half_x, cfg.arena_half_z) - 2.0f;
    const float clamped_half_d = min_f(half_d, max_f(1.5f, max_r));

    const float cx = cosf(angle) * clamped_half_d;
    const float cz = sinf(angle) * clamped_half_d;

    // Yaw facing from (x0, z0) toward (x1, z1) in MC coordinates:
    // forward vector is (-sin(yaw), +cos(yaw)) => yaw = atan2(-dx, dz) * 180 / PI
    const float yaw0_base = atan2f(-(-2.0f * cx), (-2.0f * cz)) * (180.0f / mc::PI_F);
    const float yaw1_base = wrap_degrees(yaw0_base + 180.0f);

    const float noise0 = rng_range(rng, -cfg.spawn_yaw_noise_deg, cfg.spawn_yaw_noise_deg);
    const float noise1 = rng_range(rng, -cfg.spawn_yaw_noise_deg, cfg.spawn_yaw_noise_deg);

    PlayerState p0{};
    p0.x               = static_cast<real_t>(cx);
    p0.y               = real_t(0);
    p0.z               = static_cast<real_t>(cz);
    p0.vx              = real_t(0);
    p0.vy              = real_t(0);
    p0.vz              = real_t(0);
    p0.yaw             = wrap_degrees(yaw0_base + noise0);
    p0.pitch           = 0.0f;
    p0.health          = mc::MAX_HEALTH;
    p0.fall_distance   = 0.0f;
    p0.last_hurt       = 0.0f;
    p0.saturation      = cfg.initial_saturation;
    p0.exhaustion      = 0.0f;
    p0.attack_ticker   = 20; // Start fully charged
    p0.hurt_time       = 0;
    p0.damage_cooldown = 0;
    p0.no_jump_delay   = 0;
    p0.food_level      = cfg.initial_food_level;
    p0.food_tick_timer = 0;
    p0.on_ground       = 1;
    p0.is_sprinting    = 0;
    p0.is_crouching    = 0;
    p0.horiz_collision = 0;

    PlayerState p1 = p0;
    p1.x   = static_cast<real_t>(-cx);
    p1.z   = static_cast<real_t>(-cz);
    p1.yaw = wrap_degrees(yaw1_base + noise1);

    store_player(soa, env_id, 0, p0);
    store_player(soa, env_id, 1, p1);
    soa.tick_count[env_id] = 0;
    soa.done_state[env_id] = mc::DONE_RUNNING;
    soa.rng_state[env_id]  = rng;
}

// Build symmetric 44-float egocentric observation vector for player `self` observing `opp`.
MCSIM_HD void write_player_obs(const PlayerState& self,
                               const PlayerState& opp,
                               const SimConfig& cfg,
                               float* out) {
    const float inv_hx = 1.0f / max_f(cfg.arena_half_x, 1.0f);
    const float inv_hz = 1.0f / max_f(cfg.arena_half_z, 1.0f);
    const float inv_hh = 1.0f / max_f(cfg.arena_height, 1.0f);

    const float yaw_rad = self.yaw * mc::DEG_TO_RAD;
    const float sy = sinf(yaw_rad);
    const float cy = cosf(yaw_rad);

    // MC forward horizontal unit vector: (-sin(yaw), +cos(yaw))
    // MC right   horizontal unit vector: (-cos(yaw), -sin(yaw))
    const float fwd_x = -sy, fwd_z =  cy;
    const float rgt_x = -cy, rgt_z = -sy;

    // Self velocity in local (forward, right, y) frame
    const float svx = static_cast<float>(self.vx);
    const float svy = static_cast<float>(self.vy);
    const float svz = static_cast<float>(self.vz);
    const float self_vfwd = svx * fwd_x + svz * fwd_z;
    const float self_vrgt = svx * rgt_x + svz * rgt_z;

    const float self_cd = get_attack_strength_scale(self.attack_ticker, cfg.weapon_attack_speed, 0.0f);

    // 0..19: Self state (20 floats)
    out[0]  = static_cast<float>(self.x) * inv_hx;
    out[1]  = static_cast<float>(self.y) * inv_hh;
    out[2]  = static_cast<float>(self.z) * inv_hz;
    out[3]  = self_vfwd;
    out[4]  = svy;
    out[5]  = self_vrgt;
    out[6]  = sy;
    out[7]  = cy;
    out[8]  = self.pitch / 90.0f;
    out[9]  = static_cast<float>(self.on_ground);
    out[10] = static_cast<float>(self.is_sprinting);
    out[11] = static_cast<float>(self.is_crouching);
    out[12] = self.health / mc::MAX_HEALTH;
    out[13] = self_cd;
    out[14] = static_cast<float>(self.hurt_time) / static_cast<float>(mc::HURT_DURATION);
    out[15] = static_cast<float>(max_f(0.0f, static_cast<float>(self.damage_cooldown - mc::DAMAGE_COOLDOWN_INVULN))) / 10.0f;
    out[16] = min_f(self.fall_distance / 4.0f, 1.0f);
    out[17] = static_cast<float>(self.no_jump_delay) / static_cast<float>(mc::JUMP_COOLDOWN_TICKS);
    out[18] = static_cast<float>(self.food_level) / 20.0f;
    out[19] = self.saturation / 20.0f;

    // Relative vector to opponent
    const float rdx = static_cast<float>(opp.x - self.x);
    const float rdy = static_cast<float>(opp.y - self.y);
    const float rdz = static_cast<float>(opp.z - self.z);
    const float dist_horiz = sqrtf(rdx * rdx + rdz * rdz);
    const float dist_3d    = sqrtf(rdx * rdx + rdy * rdy + rdz * rdz);

    const float rel_fwd = rdx * fwd_x + rdz * fwd_z;
    const float rel_rgt = rdx * rgt_x + rdz * rgt_z;

    // Opponent velocity in self's local frame
    const float ovx = static_cast<float>(opp.vx);
    const float ovy = static_cast<float>(opp.vy);
    const float ovz = static_cast<float>(opp.vz);
    const float opp_vfwd = ovx * fwd_x + ovz * fwd_z;
    const float opp_vrgt = ovx * rgt_x + ovz * rgt_z;

    // Aim error to opponent chest center
    const float self_eye_y = static_cast<float>(player_eye_y(self));
    const float opp_mid_y  = static_cast<float>(opp.y) + (opp.is_crouching ? 0.75f : 0.9f);
    const float target_dy  = opp_mid_y - self_eye_y;

    const float target_yaw_deg   = atan2f(-rdx, rdz) * (180.0f / mc::PI_F);
    const float yaw_err_deg      = wrap_degrees(target_yaw_deg - self.yaw);
    const float yaw_err_rad      = yaw_err_deg * mc::DEG_TO_RAD;
    const float target_pitch_deg = -atan2f(target_dy, max_f(dist_horiz, 1e-5f)) * (180.0f / mc::PI_F);
    const float pitch_err_deg    = target_pitch_deg - self.pitch;

    // Opponent facing dot product toward self (+1 = opponent looking right at self)
    const float opp_yaw_rad = opp.yaw * mc::DEG_TO_RAD;
    const float opp_fx = -sinf(opp_yaw_rad);
    const float opp_fz =  cosf(opp_yaw_rad);
    const float inv_dh = 1.0f / max_f(dist_horiz, 1e-5f);
    const float opp_facing_dot = (opp_fx * (-rdx) + opp_fz * (-rdz)) * inv_dh;

    // Exact eye-to-AABB distance & raycast hit check
    const AABB opp_box = player_aabb(opp);
    const float aabb_dist = sqrtf(static_cast<float>(
        aabb_distance_sqr_to_point(opp_box, self.x, player_eye_y(self), self.z)));
    real_t hit_d = real_t(0);
    const bool aim_on_target = can_hit_target(self, opp, cfg, hit_d);

    const float opp_cd = get_attack_strength_scale(opp.attack_ticker, cfg.weapon_attack_speed, 0.0f);

    // Distance to arena walls (normalized)
    const float dx_pos = (cfg.arena_half_x - static_cast<float>(self.x)) * inv_hx;
    const float dx_neg = (cfg.arena_half_x + static_cast<float>(self.x)) * inv_hx;
    const float dz_pos = (cfg.arena_half_z - static_cast<float>(self.z)) * inv_hz;
    const float dz_neg = (cfg.arena_half_z + static_cast<float>(self.z)) * inv_hz;

    // 20..43: Opponent & Arena spatial features (24 floats)
    out[20] = rel_fwd * 0.1f;
    out[21] = rdy * 0.25f;
    out[22] = rel_rgt * 0.1f;
    out[23] = dist_3d * 0.1f;
    out[24] = opp_vfwd;
    out[25] = ovy;
    out[26] = opp_vrgt;
    out[27] = sinf(yaw_err_rad);
    out[28] = cosf(yaw_err_rad);
    out[29] = clamp_f(pitch_err_deg / 90.0f, -1.0f, 1.0f);
    out[30] = opp_facing_dot;
    out[31] = static_cast<float>(opp.on_ground);
    out[32] = static_cast<float>(opp.is_sprinting);
    out[33] = static_cast<float>(opp.is_crouching);
    out[34] = opp.health / mc::MAX_HEALTH;
    out[35] = opp_cd;
    out[36] = static_cast<float>(opp.hurt_time) / static_cast<float>(mc::HURT_DURATION);
    out[37] = static_cast<float>(max_f(0.0f, static_cast<float>(opp.damage_cooldown - mc::DAMAGE_COOLDOWN_INVULN))) / 10.0f;
    out[38] = min_f(aabb_dist / max_f(cfg.attack_reach, 1.0f), 4.0f);
    out[39] = aim_on_target ? 1.0f : 0.0f;
    out[40] = dx_pos;
    out[41] = dx_neg;
    out[42] = dz_pos;
    out[43] = dz_neg;
}

// Execute one full 20-TPS tick for a single arena `env_id`
MCSIM_HD void step_arena_impl(ArenaSoA& soa,
                              int32_t env_id,
                              const PlayerAction& act0,
                              const PlayerAction& act1,
                              const SimConfig& cfg,
                              float* obs_out,          // nullable, [num_envs, 2, OBS_DIM]
                              float* dmg_dealt_out,    // nullable, [num_envs, 2]
                              float* dmg_taken_out,    // nullable, [num_envs, 2]
                              uint8_t* hit_flags_out,  // nullable, [num_envs, 2]
                              uint8_t* done_out) {     // nullable, [num_envs]
    PlayerState p0 = load_player(soa, env_id, 0);
    PlayerState p1 = load_player(soa, env_id, 1);
    uint64_t rng = soa.rng_state[env_id];

    StepEvent evt0{0.0f, 0.0f, 0};
    StepEvent evt1{0.0f, 0.0f, 0};

    // 1. Movement physics for both players
    tick_player_movement(p0, act0, cfg);
    tick_player_movement(p1, act1, cfg);

    // 2. Player-player entity collision pushing
    resolve_entity_push(p0, p1, cfg);

    // 3. Combat resolution (50/50 fair same-tick order if configured)
    bool p0_first = true;
    if (cfg.randomize_attack_order) {
        p0_first = (rng_next_u64(rng) & 1ULL) == 0ULL;
    }

    if (p0_first) {
        resolve_attack(p0, p1, act0, cfg, rng, evt0, evt1);
        resolve_attack(p1, p0, act1, cfg, rng, evt1, evt0);
    } else {
        resolve_attack(p1, p0, act1, cfg, rng, evt1, evt0);
        resolve_attack(p0, p1, act0, cfg, rng, evt0, evt1);
    }

    // 4. End-of-tick: increment attack strength ticker & tick FoodData
    p0.attack_ticker++;
    p1.attack_ticker++;
    tick_food_and_regen(p0, cfg);
    tick_food_and_regen(p1, cfg);

    const int32_t next_tick = soa.tick_count[env_id] + 1;
    uint8_t done = mc::DONE_RUNNING;
    if (p0.health <= 0.0f || p1.health <= 0.0f) {
        done = mc::DONE_TERMINATED;
    } else if (next_tick >= cfg.max_ticks) {
        done = mc::DONE_TRUNCATED;
    }

    // Persist state & RNG
    soa.tick_count[env_id] = next_tick;
    soa.rng_state[env_id]  = rng;
    soa.done_state[env_id] = done;
    store_player(soa, env_id, 0, p0);
    store_player(soa, env_id, 1, p1);

    // Emit step telemetry (always reflects the tick that just happened, before auto-reset)
    if (dmg_dealt_out) {
        dmg_dealt_out[env_id * 2 + 0] = evt0.damage_dealt;
        dmg_dealt_out[env_id * 2 + 1] = evt1.damage_dealt;
    }
    if (dmg_taken_out) {
        dmg_taken_out[env_id * 2 + 0] = evt0.damage_taken;
        dmg_taken_out[env_id * 2 + 1] = evt1.damage_taken;
    }
    if (hit_flags_out) {
        hit_flags_out[env_id * 2 + 0] = evt0.flags;
        hit_flags_out[env_id * 2 + 1] = evt1.flags;
    }
    if (done_out) {
        done_out[env_id] = done;
    }

    // Auto-reset finished arenas in-place on GPU (CARL / IsaacGym convention)
    if (done != mc::DONE_RUNNING && cfg.auto_reset) {
        reset_arena_impl(soa, env_id, cfg);
        p0 = load_player(soa, env_id, 0);
        p1 = load_player(soa, env_id, 1);
    }

    // Write post-step (or post-auto-reset) egocentric observations
    if (obs_out) {
        float* base = obs_out + static_cast<size_t>(env_id) * 2 * mc::OBS_DIM;
        write_player_obs(p0, p1, cfg, base);
        write_player_obs(p1, p0, cfg, base + mc::OBS_DIM);
    }
}

} // namespace mcsim
