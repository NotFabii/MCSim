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
// Arena Reset, Full 1-Tick Step, and Symmetric 76-dim Egocentric Observation
// ============================================================================

MCSIM_HD void reset_arena_impl(ArenaSoA& soa, int32_t env_id, const SimConfig& cfg) {
    uint64_t rng = soa.rng_state[env_id];

    const float dist  = rng_range(rng, cfg.spawn_distance_min, cfg.spawn_distance_max);
    const float angle = rng_range(rng, 0.0f, 2.0f * mc::PI_F);
    const float half_d = 0.5f * dist;

    const float max_r = min_f(cfg.arena_half_x, cfg.arena_half_z) - 2.0f;
    const float clamped_half_d = min_f(half_d, max_f(1.5f, max_r));

    const float cx = cosf(angle) * clamped_half_d;
    const float cz = sinf(angle) * clamped_half_d;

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

    // Kit inventory & effect defaults
    p0.selected_slot   = 0;
    p0.use_kind        = mc::USE_NONE;
    p0.crossbow_loaded = 0;
    p0.item_cooldown   = 0;
    p0.use_ticks       = 0;
    p0.shield_cooldown = 0;
    p0.arrows          = cfg.initial_arrows;
    p0.heal_pots       = cfg.initial_heal_pots;
    p0.speed_pots      = cfg.initial_speed_pots;
    p0.strength_pots   = cfg.initial_strength_pots;
    p0.food_items      = cfg.initial_food_items;
    p0.speed_ticks     = 0;
    p0.strength_ticks  = 0;

    // ElyMace kit defaults
    p0.absorption       = 0.0f;
    p0.ignore_fall_y    = -1.0e6f;
    p0.regen_ticks      = 0;
    p0.absorption_ticks = 0;
    p0.wind_charges     = cfg.initial_wind_charges;
    p0.pearls           = cfg.initial_pearls;
    p0.totems           = cfg.initial_totems;
    p0.is_gliding       = 0;
    p0.wearing_elytra   = cfg.initial_wearing_elytra;
    p0.offhand_slot     = (cfg.kit_id == mc::KIT_MACE && cfg.initial_totems > 0) ? 1 : 0;
    p0.wind_charge_cd   = 0;
    p0.pearl_cd         = 0;
    p0.prev_jump        = 0;
    p0.firework_ticks   = 0;

    PlayerState p1 = p0;
    if (cfg.static_shield_dummy) {
        const float dummy_dist = min_f(dist, max_f(2.0f, max_r));
        const float p0x = cosf(angle) * dummy_dist;
        const float p0z = sinf(angle) * dummy_dist;
        p0.x   = static_cast<real_t>(p0x);
        p0.z   = static_cast<real_t>(p0z);
        p0.yaw = wrap_degrees(atan2f(-(-p0x), -p0z) * (180.0f / mc::PI_F) + noise0);

        p1.x               = real_t(0);
        p1.y               = real_t(0);
        p1.z               = real_t(0);
        p1.yaw             = wrap_degrees(atan2f(-p0x, p0z) * (180.0f / mc::PI_F));
        p1.pitch           = 0.0f;
        p1.wearing_elytra  = 0;
        p1.is_gliding      = 0;
        p1.selected_slot   = 0;
        p1.offhand_slot    = 0;
        p1.use_kind        = mc::USE_SHIELD;
        p1.use_ticks       = mc::SHIELD_RAISE_DELAY_TICKS;
        p1.wind_charges    = 0;
        p1.pearls          = 0;
        p1.totems          = 0;
        p1.food_items      = 0;
    } else {
        p1.x   = static_cast<real_t>(-cx);
        p1.z   = static_cast<real_t>(-cz);
        p1.yaw = wrap_degrees(yaw1_base + noise1);
    }

    store_player(soa, env_id, 0, p0);
    store_player(soa, env_id, 1, p1);

    ProjectileState empty_pr{};
    empty_pr.kind = mc::PROJ_NONE;
    for (int32_t k = 0; k < mc::MAX_PROJECTILES_PER_ARENA; ++k) {
        store_proj(soa, env_id, k, empty_pr);
    }

    soa.tick_count[env_id] = 0;
    soa.done_state[env_id] = mc::DONE_RUNNING;
    soa.rng_state[env_id]  = rng;
}

MCSIM_HD float normalized_use_progress(const PlayerState& p) {
    if (p.use_kind == mc::USE_SHIELD)   return min_f(1.0f, static_cast<float>(p.use_ticks) / static_cast<float>(mc::SHIELD_RAISE_DELAY_TICKS));
    if (p.use_kind == mc::USE_BOW)      return min_f(1.0f, static_cast<float>(p.use_ticks) / static_cast<float>(mc::BOW_FULL_CHARGE_TICKS));
    if (p.use_kind == mc::USE_CROSSBOW) return min_f(1.0f, static_cast<float>(p.use_ticks) / static_cast<float>(mc::CROSSBOW_CHARGE_TICKS));
    if (p.use_kind == mc::USE_EAT)      return min_f(1.0f, static_cast<float>(p.use_ticks) / static_cast<float>(mc::EAT_DURATION_TICKS));
    return 0.0f;
}

// Build symmetric 76-float egocentric observation vector for player `self` observing `opp`.
// Indices 0..43 are BIT-IDENTICAL to v0.1 Sword obs for seamless backward compatibility!
MCSIM_HD void write_player_obs(const PlayerState& self,
                               const PlayerState& opp,
                               uint8_t self_id,
                               const ProjectileState* projs,
                               const SimConfig& cfg,
                               float* out) {
    const float inv_hx = 1.0f / max_f(cfg.arena_half_x, 1.0f);
    const float inv_hz = 1.0f / max_f(cfg.arena_half_z, 1.0f);
    const float inv_hh = 1.0f / max_f(cfg.arena_height, 1.0f);

    const float yaw_rad = self.yaw * mc::DEG_TO_RAD;
    const float sy = sinf(yaw_rad);
    const float cy = cosf(yaw_rad);

    const float fwd_x = -sy, fwd_z =  cy;
    const float rgt_x = -cy, rgt_z = -sy;

    const float svx = static_cast<float>(self.vx);
    const float svy = static_cast<float>(self.vy);
    const float svz = static_cast<float>(self.vz);
    const float self_vfwd = svx * fwd_x + svz * fwd_z;
    const float self_vrgt = svx * rgt_x + svz * rgt_z;

    float self_dmg_dummy = 0.0f, self_atk_spd = cfg.weapon_attack_speed;
    bool self_axe_dummy = false;
    get_active_weapon_stats(self, cfg, self_dmg_dummy, self_atk_spd, self_axe_dummy);
    const float self_cd = get_attack_strength_scale(self.attack_ticker, self_atk_spd, 0.0f);

    // 0..19: Self base state (20 floats)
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

    const float ovx = static_cast<float>(opp.vx);
    const float ovy = static_cast<float>(opp.vy);
    const float ovz = static_cast<float>(opp.vz);
    const float opp_vfwd = ovx * fwd_x + ovz * fwd_z;
    const float opp_vrgt = ovx * rgt_x + ovz * rgt_z;

    const float self_eye_y = static_cast<float>(player_eye_y(self));
    const float opp_mid_y  = static_cast<float>(opp.y) + (opp.is_crouching ? 0.75f : 0.9f);
    const float target_dy  = opp_mid_y - self_eye_y;

    const float target_yaw_deg   = atan2f(-rdx, rdz) * (180.0f / mc::PI_F);
    const float yaw_err_deg      = wrap_degrees(target_yaw_deg - self.yaw);
    const float yaw_err_rad      = yaw_err_deg * mc::DEG_TO_RAD;
    const float target_pitch_deg = -atan2f(target_dy, max_f(dist_horiz, 1e-5f)) * (180.0f / mc::PI_F);
    const float pitch_err_deg    = target_pitch_deg - self.pitch;

    const float opp_yaw_rad = opp.yaw * mc::DEG_TO_RAD;
    const float opp_fx = -sinf(opp_yaw_rad);
    const float opp_fz =  cosf(opp_yaw_rad);
    const float inv_dh = 1.0f / max_f(dist_horiz, 1e-5f);
    const float opp_facing_dot = (opp_fx * (-rdx) + opp_fz * (-rdz)) * inv_dh;

    const AABB opp_box = player_aabb(opp);
    const float aabb_dist = sqrtf(static_cast<float>(
        aabb_distance_sqr_to_point(opp_box, self.x, player_eye_y(self), self.z)));
    real_t hit_d = real_t(0);
    const bool aim_on_target = can_hit_target(self, opp, cfg, hit_d);

    float opp_dmg_dummy = 0.0f, opp_atk_spd = cfg.weapon_attack_speed;
    bool opp_axe_dummy = false;
    get_active_weapon_stats(opp, cfg, opp_dmg_dummy, opp_atk_spd, opp_axe_dummy);
    const float opp_cd = get_attack_strength_scale(opp.attack_ticker, opp_atk_spd, 0.0f);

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

    // 44..55: Self kit/item/shield/potion/buff state (12 floats)
    const bool self_blocking = (self.use_kind == mc::USE_SHIELD && self.use_ticks >= mc::SHIELD_RAISE_DELAY_TICKS && self.shield_cooldown == 0);
    out[44] = static_cast<float>(self.selected_slot) * 0.25f;
    out[45] = (self.use_kind != mc::USE_NONE) ? 1.0f : 0.0f;
    out[46] = normalized_use_progress(self);
    out[47] = self_blocking ? 1.0f : 0.0f;
    out[48] = static_cast<float>(self.shield_cooldown) / static_cast<float>(mc::SHIELD_DISABLE_TICKS);
    out[49] = static_cast<float>(self.crossbow_loaded);
    out[50] = static_cast<float>(self.arrows) / 6.0f;
    out[51] = static_cast<float>(self.heal_pots) / 28.0f;
    out[52] = static_cast<float>(self.speed_pots) / 3.0f;
    out[53] = static_cast<float>(self.strength_pots) / 3.0f;
    out[54] = static_cast<float>(self.speed_ticks) / static_cast<float>(mc::SPEED_II_DURATION_TICKS);
    out[55] = static_cast<float>(self.strength_ticks) / static_cast<float>(mc::STRENGTH_II_DURATION_TICKS);

    // 56..65: Opponent kit/item/shield/potion/buff state (10 floats)
    const bool opp_blocking = (opp.use_kind == mc::USE_SHIELD && opp.use_ticks >= mc::SHIELD_RAISE_DELAY_TICKS && opp.shield_cooldown == 0);
    out[56] = static_cast<float>(opp.selected_slot) * 0.25f;
    out[57] = (opp.use_kind != mc::USE_NONE) ? 1.0f : 0.0f;
    out[58] = normalized_use_progress(opp);
    out[59] = opp_blocking ? 1.0f : 0.0f;
    const float shield_cd_denom = static_cast<float>((cfg.shield_disable_ticks > 0) ? cfg.shield_disable_ticks : mc::SHIELD_DISABLE_TICKS);
    out[60] = static_cast<float>(opp.shield_cooldown) / shield_cd_denom;
    out[61] = static_cast<float>(opp.crossbow_loaded);
    out[62] = static_cast<float>(opp.arrows) / 6.0f;
    out[63] = static_cast<float>(opp.heal_pots) / 28.0f;
    out[64] = static_cast<float>(opp.speed_ticks) / static_cast<float>(mc::SPEED_II_DURATION_TICKS);
    out[65] = static_cast<float>(opp.strength_ticks) / static_cast<float>(mc::STRENGTH_II_DURATION_TICKS);

    // 66..75: Nearest active projectile in local frame + kit ID (10 floats)
    int32_t best_k = -1;
    float best_d2 = 1e9f;
    if (projs && cfg.kit_id != mc::KIT_SWORD) {
        for (int32_t k = 0; k < mc::MAX_PROJECTILES_PER_ARENA; ++k) {
            if (projs[k].kind == mc::PROJ_NONE) continue;
            const float px = static_cast<float>(projs[k].x - self.x);
            const float py = static_cast<float>(projs[k].y - self.y);
            const float pz = static_cast<float>(projs[k].z - self.z);
            float d2 = px * px + py * py + pz * pz;
            // Prioritize incoming enemy arrows slightly
            if (projs[k].owner != self_id && projs[k].kind == mc::PROJ_ARROW) d2 *= 0.25f;
            if (d2 < best_d2) {
                best_d2 = d2;
                best_k = k;
            }
        }
    }

    if (best_k >= 0) {
        const ProjectileState& pr = projs[best_k];
        const float px = static_cast<float>(pr.x - self.x);
        const float py = static_cast<float>(pr.y - self.y);
        const float pz = static_cast<float>(pr.z - self.z);
        const float pvx = static_cast<float>(pr.vx);
        const float pvy = static_cast<float>(pr.vy);
        const float pvz = static_cast<float>(pr.vz);
        out[66] = 1.0f;
        out[67] = (pr.kind == mc::PROJ_ARROW) ? 1.0f : 0.0f;
        out[68] = (pr.owner != self_id) ? 1.0f : 0.0f;
        out[69] = (px * fwd_x + pz * fwd_z) * 0.1f;
        out[70] = py * 0.25f;
        out[71] = (px * rgt_x + pz * rgt_z) * 0.1f;
        out[72] = pvx * fwd_x + pvz * fwd_z;
        out[73] = pvy;
        out[74] = pvx * rgt_x + pvz * rgt_z;
    } else {
        for (int i = 66; i <= 74; ++i) out[i] = 0.0f;
    }
    out[75] = static_cast<float>(cfg.kit_id) * 0.5f;

    // 76..95: ElyMace state (20 floats; 0..43 Sword & 0..75 Axe/DiaPot remain 100% bit-identical!)
    const bool self_can_smash = (self.fall_distance > mc::MACE_SMASH_FALL_THRESHOLD && self.is_gliding == 0);
    const bool opp_can_smash  = (opp.fall_distance > mc::MACE_SMASH_FALL_THRESHOLD && opp.is_gliding == 0);
    out[76] = static_cast<float>(self.is_gliding);
    out[77] = static_cast<float>(self.wearing_elytra);
    out[78] = static_cast<float>(self.offhand_slot);
    out[79] = clamp_f(self.absorption / 8.0f, 0.0f, 1.5f);
    out[80] = clamp_f(static_cast<float>(self.regen_ticks) / static_cast<float>(mc::TOTEM_REGEN_TICKS), 0.0f, 1.0f);
    out[81] = clamp_f(static_cast<float>(self.wind_charges) / 64.0f, 0.0f, 1.5f);
    out[82] = clamp_f(static_cast<float>(self.pearls) / 16.0f, 0.0f, 1.5f);
    out[83] = clamp_f(static_cast<float>(self.food_items) / 16.0f, 0.0f, 4.0f);
    out[84] = clamp_f(static_cast<float>(self.totems) / 2.0f, 0.0f, 2.0f);
    out[85] = cfg.enable_fireworks
        ? clamp_f(static_cast<float>(self.firework_ticks) / static_cast<float>(mc::FIREWORK_DURATION_3_TICKS), 0.0f, 1.0f)
        : (static_cast<float>(self.wind_charge_cd) / static_cast<float>(mc::WIND_CHARGE_COOLDOWN));
    out[86] = static_cast<float>(self.pearl_cd) / static_cast<float>(mc::PEARL_COOLDOWN);
    out[87] = self_can_smash ? 1.0f : 0.0f;
    out[88] = static_cast<float>(opp.is_gliding);
    out[89] = static_cast<float>(opp.wearing_elytra);
    out[90] = static_cast<float>(opp.offhand_slot);
    out[91] = clamp_f(opp.absorption / 8.0f, 0.0f, 1.5f);
    out[92] = clamp_f(static_cast<float>(opp.totems) / 2.0f, 0.0f, 2.0f);
    out[93] = clamp_f(opp.fall_distance / 16.0f, 0.0f, 2.0f);
    out[94] = opp_can_smash ? 1.0f : 0.0f;
    float proj_ext = 0.0f;
    if (best_k >= 0) {
        if (projs[best_k].kind == mc::PROJ_WIND_CHARGE) proj_ext = 1.0f;
        else if (projs[best_k].kind == mc::PROJ_ENDER_PEARL) proj_ext = -1.0f;
    }
    out[95] = proj_ext;

    // 96..107: Dedicated Own & Opponent Ender Pearl tracking + exact altitudes (12 floats)
    // Never overwritten by closer Wind Charges — unlocks Pearl Catching & Elytra Dive-Bombing!
    int32_t own_prl = -1, opp_prl = -1;
    if (projs && cfg.kit_id == mc::KIT_MACE) {
        for (int32_t k = 0; k < mc::MAX_PROJECTILES_PER_ARENA; ++k) {
            if (projs[k].kind != mc::PROJ_ENDER_PEARL) continue;
            if (projs[k].owner == self_id) {
                if (own_prl < 0 || projs[k].age > projs[own_prl].age) own_prl = k;
            } else {
                if (opp_prl < 0 || projs[k].age > projs[opp_prl].age) opp_prl = k;
            }
        }
    }
    if (own_prl >= 0) {
        const ProjectileState& pr = projs[own_prl];
        const float px = static_cast<float>(pr.x - self.x);
        const float py = static_cast<float>(pr.y);
        const float pz = static_cast<float>(pr.z - self.z);
        const float dxo = static_cast<float>(pr.x - opp.x);
        const float dyo = static_cast<float>(pr.y - opp.y);
        const float dzo = static_cast<float>(pr.z - opp.z);
        out[96]  = 1.0f;
        out[97]  = clamp_f((px * fwd_x + pz * fwd_z) * 0.05f, -3.0f, 3.0f);
        out[98]  = clamp_f(py * 0.05f, 0.0f, 3.0f);
        out[99]  = clamp_f((px * rgt_x + pz * rgt_z) * 0.05f, -3.0f, 3.0f);
        out[100] = clamp_f(static_cast<float>(pr.vy), -3.0f, 3.0f);
        out[101] = clamp_f(sqrtf(dxo * dxo + dyo * dyo + dzo * dzo) * 0.05f, 0.0f, 4.0f);
    } else {
        for (int i = 96; i <= 101; ++i) out[i] = 0.0f;
    }
    if (opp_prl >= 0) {
        const ProjectileState& pr = projs[opp_prl];
        const float px = static_cast<float>(pr.x - self.x);
        const float py = static_cast<float>(pr.y);
        const float pz = static_cast<float>(pr.z - self.z);
        out[102] = 1.0f;
        out[103] = clamp_f((px * fwd_x + pz * fwd_z) * 0.05f, -3.0f, 3.0f);
        out[104] = clamp_f(py * 0.05f, 0.0f, 3.0f);
        out[105] = clamp_f((px * rgt_x + pz * rgt_z) * 0.05f, -3.0f, 3.0f);
    } else {
        for (int i = 102; i <= 105; ++i) out[i] = 0.0f;
    }
    out[106] = clamp_f(static_cast<float>(self.y) * 0.05f, 0.0f, 3.0f);
    out[107] = clamp_f(static_cast<float>(opp.y) * 0.05f, 0.0f, 3.0f);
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

    ProjectileState projs[mc::MAX_PROJECTILES_PER_ARENA];
    if (cfg.kit_id != mc::KIT_SWORD) {
        for (int32_t k = 0; k < mc::MAX_PROJECTILES_PER_ARENA; ++k) {
            projs[k] = load_proj(soa, env_id, k);
        }
    }

    StepEvent evt0{0.0f, 0.0f, 0};
    StepEvent evt1{0.0f, 0.0f, 0};

    // Remember previously ticked mainhand slots for exact MC 26.4 LivingEntity.detectEquipmentUpdates
    const uint8_t prev_slot0 = p0.selected_slot;
    const uint8_t prev_slot1 = p1.selected_slot;

    // Static Shield Dummy override: P1 stays immobile at (0,0,0), auto-faces P0, always raises Shield
    PlayerAction eff_act1 = act1;
    if (cfg.static_shield_dummy) {
        eff_act1 = PlayerAction{};
        eff_act1.use_item     = 1;
        eff_act1.item_slot    = 0;
        eff_act1.offhand_slot = 0;

        const float ddx = static_cast<float>(p0.x - p1.x);
        const float ddz = static_cast<float>(p0.z - p1.z);
        const float ddh = sqrtf(ddx * ddx + ddz * ddz);
        if (ddh > 1e-4f) {
            p1.yaw = wrap_degrees(atan2f(-ddx, ddz) * (180.0f / mc::PI_F));
        }
        const float ddy = static_cast<float>(p0.y + real_t(0.9) - (p1.y + real_t(1.62)));
        p1.pitch = clamp_f(-atan2f(ddy, max_f(ddh, 1e-4f)) * (180.0f / mc::PI_F), -45.0f, 45.0f);
    }

    // 1. Item slot selection & right-click item use (before movement so using slows speed!)
    tick_item_use_and_slots(p0, 0, act0, cfg, projs, evt0);
    tick_item_use_and_slots(p1, 1, eff_act1, cfg, projs, evt1);

    // 2. Movement physics for both players
    tick_player_movement(p0, act0, cfg);
    tick_player_movement(p1, eff_act1, cfg);

    // 3. Player-player entity collision pushing
    resolve_entity_push(p0, p1, cfg);

    // 4. Melee combat resolution (50/50 fair same-tick order if configured)
    bool p0_first = true;
    if (cfg.randomize_attack_order) {
        p0_first = (rng_next_u64(rng) & 1ULL) == 0ULL;
    }

    if (p0_first) {
        resolve_attack(p0, p1, act0, prev_slot0, cfg, rng, evt0, evt1);
        resolve_attack(p1, p0, eff_act1, prev_slot1, cfg, rng, evt1, evt0);
    } else {
        resolve_attack(p1, p0, eff_act1, prev_slot1, cfg, rng, evt1, evt0);
        resolve_attack(p0, p1, act0, prev_slot0, cfg, rng, evt0, evt1);
    }

    // 5. Projectiles (Arrows & Splash Potions)
    if (cfg.kit_id != mc::KIT_SWORD) {
        tick_projectiles(projs, p0, p1, evt0, evt1, cfg, rng);
    }

    // 6. End-of-tick: Player.tick() mainhand change detection (`resetAttackStrengthTicker`) & FoodData
    if (p0.selected_slot != prev_slot0) {
        p0.attack_ticker = 0;
    } else {
        p0.attack_ticker++;
    }
    if (p1.selected_slot != prev_slot1) {
        p1.attack_ticker = 0;
    } else {
        p1.attack_ticker++;
    }
    tick_food_and_regen(p0, cfg);
    tick_food_and_regen(p1, cfg);

    if (cfg.static_shield_dummy) {
        // Keep dummy anchored at origin and immortal so showcase loops run continuously
        p1.x              = real_t(0);
        p1.y              = real_t(0);
        p1.z              = real_t(0);
        p1.vx             = real_t(0);
        p1.vy             = real_t(0);
        p1.vz             = real_t(0);
        p1.on_ground      = 1;
        p1.fall_distance  = 0.0f;
        p1.is_gliding     = 0;
        p1.wearing_elytra = 0;
        p1.health         = mc::MAX_HEALTH;
        p1.food_level     = mc::DEFAULT_FOOD_LEVEL;
        p1.saturation     = cfg.initial_saturation;
        evt1.flags &= static_cast<uint8_t>(~mc::FLAG_DIED);
    }

    const int32_t next_tick = soa.tick_count[env_id] + 1;
    uint8_t done = mc::DONE_RUNNING;
    if (p0.health <= 0.0f || p1.health <= 0.0f) {
        done = mc::DONE_TERMINATED;
        // Environmental deaths (fall damage, Elytra wall crash, Ender Pearl self-damage)
        // must always set FLAG_DIED on the dead player and FLAG_KILLED_OPPONENT on the survivor.
        if (p0.health <= 0.0f) {
            evt0.flags |= mc::FLAG_DIED;
            if (p1.health > 0.0f) evt1.flags |= mc::FLAG_KILLED_OPPONENT;
        }
        if (p1.health <= 0.0f) {
            evt1.flags |= mc::FLAG_DIED;
            if (p0.health > 0.0f) evt0.flags |= mc::FLAG_KILLED_OPPONENT;
        }
    } else if (next_tick >= cfg.max_ticks) {
        done = mc::DONE_TRUNCATED;
    }

    // Persist state, projectiles & RNG
    soa.tick_count[env_id] = next_tick;
    soa.rng_state[env_id]  = rng;
    soa.done_state[env_id] = done;
    store_player(soa, env_id, 0, p0);
    store_player(soa, env_id, 1, p1);
    if (cfg.kit_id != mc::KIT_SWORD) {
        for (int32_t k = 0; k < mc::MAX_PROJECTILES_PER_ARENA; ++k) {
            store_proj(soa, env_id, k, projs[k]);
        }
    }

    // Emit step telemetry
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

    // Auto-reset finished arenas in-place on GPU
    if (done != mc::DONE_RUNNING && cfg.auto_reset) {
        reset_arena_impl(soa, env_id, cfg);
        p0 = load_player(soa, env_id, 0);
        p1 = load_player(soa, env_id, 1);
        if (cfg.kit_id != mc::KIT_SWORD) {
            for (int32_t k = 0; k < mc::MAX_PROJECTILES_PER_ARENA; ++k) {
                projs[k].kind = mc::PROJ_NONE;
            }
        }
    }

    // Write post-step (or post-auto-reset) egocentric observations
    if (obs_out) {
        float* base = obs_out + static_cast<size_t>(env_id) * 2 * mc::OBS_DIM;
        const ProjectileState* p_ptr = (cfg.kit_id != mc::KIT_SWORD) ? projs : nullptr;
        write_player_obs(p0, p1, 0, p_ptr, cfg, base);
        write_player_obs(p1, p0, 1, p_ptr, cfg, base + mc::OBS_DIM);
    }
}

} // namespace mcsim
