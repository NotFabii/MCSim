#pragma once

#include <cmath>
#include "mcsim/constants.hpp"
#include "mcsim/config.hpp"
#include "mcsim/types.hpp"
#include "mcsim/math_utils.hpp"
#include "mcsim/physics.hpp"

namespace mcsim {

// ============================================================================
// Exact Minecraft 26.4 Combat: Reach Raycast, Cooldowns, Crits, Armor, KB
// ============================================================================

// Player.getCurrentItemAttackStrengthDelay() & Player.getAttackStrengthScale(0.5f)
MCSIM_HD float get_attack_strength_scale(int32_t attack_ticker, float attack_speed, float adjust_ticks) {
    const float delay = 20.0f / attack_speed;
    return clamp_f((static_cast<float>(attack_ticker) + adjust_ticks) / delay, 0.0f, 1.0f);
}

// CombatRules.getDamageAfterAbsorb + CombatRules.getDamageAfterMagicAbsorb
MCSIM_HD float compute_damage_after_armor_and_prot(float raw_damage, const SimConfig& cfg) {
    // 1. Armor & Toughness
    const float f = mc::ARMOR_TOUGHNESS_BASE + cfg.armor_toughness / mc::ARMOR_TOUGHNESS_DIV;
    const float g = clamp_f(cfg.armor_points - raw_damage / f,
                            cfg.armor_points * mc::ARMOR_MIN_RATIO,
                            mc::ARMOR_MAX_EFFECTIVE);
    float dmg = raw_damage * (1.0f - g / mc::ARMOR_PROTECTION_DIV);

    // 2. Protection enchantment EPF (0 for unenchanted diamond)
    if (cfg.protection_epf > 0.0f) {
        const float epf = clamp_f(cfg.protection_epf, 0.0f, 20.0f);
        dmg *= (1.0f - epf / 25.0f);
    }
    return dmg;
}

// LivingEntity.knockback(double strength, double dx, double dz)
MCSIM_HD void apply_knockback(PlayerState& target,
                              real_t strength,
                              real_t dx, real_t dz,
                              const SimConfig& cfg,
                              uint64_t& rng_state) {
    strength *= (real_t(1) - static_cast<real_t>(cfg.armor_kb_resistance));
    if (strength <= real_t(0)) return;

    // Vanilla loops while (dx*dx + dz*dz < 1e-5) adding tiny random jitter
    if (dx * dx + dz * dz < static_cast<real_t>(mc::KNOCKBACK_MIN_DIR_SQR)) {
        dx = static_cast<real_t>((rng_uniform(rng_state) - rng_uniform(rng_state)) * 0.01f);
        dz = static_cast<real_t>((rng_uniform(rng_state) - rng_uniform(rng_state)) * 0.01f);
        if (dx * dx + dz * dz < static_cast<real_t>(mc::KNOCKBACK_MIN_DIR_SQR)) {
            dx = real_t(0.01);
            dz = real_t(0);
        }
    }

    const real_t inv_len = real_t(1) / sqrt(dx * dx + dz * dz);
    const real_t kx = dx * inv_len * strength;
    const real_t kz = dz * inv_len * strength;

    const real_t new_vx = target.vx * real_t(0.5) - kx;
    const real_t new_vz = target.vz * real_t(0.5) - kz;
    const real_t new_vy = target.on_ground
        ? min_r(static_cast<real_t>(mc::KNOCKBACK_Y_CAP), target.vy * real_t(0.5) + strength)
        : target.vy;

    target.vx = new_vx;
    target.vy = new_vy;
    target.vz = new_vz;
}

// Check if attacker's look ray hits target's AABB within `cfg.attack_reach` (3.0 blocks).
// Matches AttackRange.defaultFor + ProjectileUtil.getEntityHitResult (pickRadius = 0.0f).
MCSIM_HD bool can_hit_target(const PlayerState& attacker,
                             const PlayerState& target,
                             const SimConfig& cfg,
                             real_t& out_hit_dist) {
    if (target.health <= 0.0f) return false;
    real_t vx, vy, vz;
    calculate_view_vector(attacker.pitch, attacker.yaw, vx, vy, vz);
    const real_t eye_x = attacker.x;
    const real_t eye_y = player_eye_y(attacker);
    const real_t eye_z = attacker.z;
    const AABB target_box = player_aabb(target);
    return ray_hits_aabb(target_box, eye_x, eye_y, eye_z, vx, vy, vz,
                         static_cast<real_t>(cfg.attack_reach), out_hit_dist);
}

// Exact Minecraft 26.4 Player.attack(Entity) + LivingEntity.hurtServer(...)
MCSIM_HD void resolve_attack(PlayerState& attacker,
                             PlayerState& target,
                             const PlayerAction& act,
                             const SimConfig& cfg,
                             uint64_t& rng_state,
                             StepEvent& attacker_evt,
                             StepEvent& target_evt) {
    if (act.attack == 0) return;
    if (attacker.health <= 0.0f) return;

    attacker_evt.flags |= mc::FLAG_SWUNG;

    real_t hit_dist = real_t(0);
    const bool hit = can_hit_target(attacker, target, cfg, hit_dist);

    // Even a missed swing resets attackStrengthTicker in Minecraft (Minecraft.startAttack -> resetAttackStrengthTicker)
    if (!hit) {
        attacker.attack_ticker = 0;
        return;
    }

    // 1. Attack strength scale (Player.getAttackStrengthScale(0.5f))
    const float scale = get_attack_strength_scale(attacker.attack_ticker,
                                                  cfg.weapon_attack_speed,
                                                  mc::ATTACK_STRENGTH_OFFSET);
    // baseDamageScaleFactor() = 0.2f + scale * scale * 0.8f
    float raw_damage = cfg.weapon_damage * (mc::ATTACK_BASE_SCALE_MIN + scale * scale * mc::ATTACK_BASE_SCALE_RANGE);

    // onAttack() -> resetOnlyAttackStrengthTicker()
    attacker.attack_ticker = 0;

    if (raw_damage <= 0.0f) return;

    const bool full_strength = (scale > mc::FULL_STRENGTH_THRESHOLD);

    // Sprint-hit knockback bonus check (Player.attack lines 307-319)
    const bool is_sprint_kb = (attacker.is_sprinting != 0) && full_strength;

    // Critical hit check (Player.canCriticalAttack):
    // fallDistance > 0 && !onGround && !isSprinting && fullStrength
    const bool is_crit = full_strength &&
                         (attacker.fall_distance > 0.0f) &&
                         (!attacker.on_ground) &&
                         (!attacker.is_sprinting);
    if (is_crit) {
        raw_damage *= mc::CRIT_DAMAGE_MULTIPLIER;
    }

    // 2. LivingEntity.hurtServer(target, raw_damage)
    bool hurt_succeeded = false;
    bool apply_default_kb = false;
    float damage_to_apply_raw = 0.0f;

    if (target.damage_cooldown > mc::DAMAGE_COOLDOWN_INVULN) {
        // Inside i-frames: only higher raw damage overrides by (raw_damage - last_hurt), NO default knockback!
        if (raw_damage <= target.last_hurt) {
            attacker_evt.flags |= mc::FLAG_BLOCKED_IFRAMES;
            hurt_succeeded = false;
        } else {
            damage_to_apply_raw = raw_damage - target.last_hurt;
            target.last_hurt = raw_damage;
            hurt_succeeded = true;
            apply_default_kb = false;
        }
    } else {
        target.last_hurt = raw_damage;
        target.damage_cooldown = mc::DAMAGE_COOLDOWN_MAX;
        target.hurt_time = mc::HURT_DURATION;
        damage_to_apply_raw = raw_damage;
        hurt_succeeded = true;
        apply_default_kb = true;
    }

    if (!hurt_succeeded) return;

    // 3. Apply post-armor damage (LivingEntity.actuallyHurt)
    const float final_dmg = compute_damage_after_armor_and_prot(damage_to_apply_raw, cfg);
    const float prev_hp = target.health;
    target.health = max_f(0.0f, target.health - final_dmg);
    const float actual_hp_lost = prev_hp - target.health;

    attacker_evt.damage_dealt += actual_hp_lost;
    target_evt.damage_taken   += actual_hp_lost;
    attacker_evt.flags |= mc::FLAG_LANDED_HIT;
    if (is_crit)      attacker_evt.flags |= mc::FLAG_WAS_CRIT;
    if (is_sprint_kb) attacker_evt.flags |= mc::FLAG_WAS_SPRINT_KB;

    if (target.health <= 0.0f) {
        attacker_evt.flags |= mc::FLAG_KILLED_OPPONENT;
        target_evt.flags   |= mc::FLAG_DIED;
    }

    // 4. Default Knockback (LivingEntity.dealDefaultKnockback)
    if (apply_default_kb) {
        const real_t kb_dx = attacker.x - target.x;
        const real_t kb_dz = attacker.z - target.z;
        apply_knockback(target,
                        static_cast<real_t>(mc::BASE_KNOCKBACK_STRENGTH),
                        kb_dx, kb_dz, cfg, rng_state);
    }

    // 5. Extra Sprint Knockback + Attacker Slowdown & Sprint Reset (Player.causeExtraKnockback)
    // Runs whenever hurtServer returned true AND extraKB > 0!
    if (is_sprint_kb) {
        const float rad = attacker.yaw * mc::DEG_TO_RAD;
        const real_t sx = static_cast<real_t>( sinf(rad));
        const real_t sz = static_cast<real_t>(-cosf(rad));
        apply_knockback(target,
                        static_cast<real_t>(mc::SPRINT_KNOCKBACK_BONUS),
                        sx, sz, cfg, rng_state);

        // Attacker horizontal slowdown (0.6x) & sprint reset (enables W-tap / S-tap!)
        attacker.vx *= static_cast<real_t>(mc::ATTACKER_SPRINT_SLOWDOWN);
        attacker.vz *= static_cast<real_t>(mc::ATTACKER_SPRINT_SLOWDOWN);
        attacker.is_sprinting = 0;
    }

    // 6. Attack food exhaustion (Player.attack line 424: causeFoodExhaustion(0.1f))
    add_exhaustion(attacker, mc::EXHAUSTION_ATTACK, cfg);
}

} // namespace mcsim
