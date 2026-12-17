#pragma once

#include <cmath>
#include "mcsim/constants.hpp"
#include "mcsim/config.hpp"
#include "mcsim/types.hpp"
#include "mcsim/math_utils.hpp"
#include "mcsim/physics.hpp"

namespace mcsim {

// ============================================================================
// Exact Minecraft 26.4 Combat: Melee, Shield, Axe Disable, Bow/Crossbow, Potions
// ============================================================================

// Mainhand weapon attribute stats (base damage + Strength II, attack speed), plus separate
// weapon enchantment bonus (Sharpness V) & axe flag for exact MC 26.4 Player.attack() math.
MCSIM_HD void get_slot_weapon_stats(uint8_t slot,
                                    int16_t strength_ticks,
                                    const SimConfig& cfg,
                                    float& out_base_damage,
                                    float& out_enchant_bonus,
                                    float& out_speed,
                                    bool& out_is_axe) {
    out_enchant_bonus = 0.0f;
    out_is_axe = false;
    if (cfg.kit_id == mc::KIT_SWORD) {
        out_base_damage = cfg.weapon_damage;
        out_speed       = cfg.weapon_attack_speed;
    } else if (cfg.kit_id == mc::KIT_AXE) {
        if (slot == 0) {
            out_base_damage = cfg.weapon_damage;
            out_speed       = cfg.weapon_attack_speed;
        } else if (slot == 1) {
            out_base_damage = mc::DIAMOND_AXE_DAMAGE;
            out_speed       = mc::DIAMOND_AXE_ATTACK_SPEED;
            out_is_axe      = true;
        } else {
            out_base_damage = mc::FIST_DAMAGE;
            out_speed       = mc::FIST_ATTACK_SPEED;
        }
    } else if (cfg.kit_id == mc::KIT_DIAPOT) {
        if (slot == 0) {
            out_base_damage   = mc::DIAMOND_SWORD_DAMAGE;   // 7.0f base
            out_enchant_bonus = mc::SHARPNESS_V_BONUS;      // +3.0f Sharpness V (scaled linearly by attack strength!)
            out_speed         = cfg.weapon_attack_speed;
        } else {
            out_base_damage = mc::FIST_DAMAGE;
            out_speed       = mc::FIST_ATTACK_SPEED;
        }
    } else { // KIT_MACE
        if (slot == 0) {
            out_base_damage   = mc::NETHERITE_SWORD_DAMAGE; // 8.0f base
            out_enchant_bonus = mc::SHARPNESS_V_BONUS;      // +3.0f Sharpness V
            out_speed         = cfg.weapon_attack_speed;    // 1.6f
        } else if (slot == 1) {
            out_base_damage   = mc::NETHERITE_AXE_DAMAGE;   // 10.0f base
            out_enchant_bonus = mc::SHARPNESS_V_BONUS;      // +3.0f Sharpness V
            out_speed         = mc::DIAMOND_AXE_ATTACK_SPEED; // 1.0f
            out_is_axe        = true;
        } else if (slot == 2 || slot == 3) {
            out_base_damage = mc::MACE_BASE_DAMAGE;  // 6.0f
            out_speed       = mc::MACE_ATTACK_SPEED; // 0.6f
        } else {
            out_base_damage = mc::FIST_DAMAGE;
            out_speed       = mc::FIST_ATTACK_SPEED;
        }
    }
    if (strength_ticks > 0) {
        out_base_damage += mc::STRENGTH_II_DAMAGE_BONUS;
    }
}

// Backwards-compatible wrapper used by observation builder
MCSIM_HD void get_active_weapon_stats(const PlayerState& p,
                                      const SimConfig& cfg,
                                      float& out_damage,
                                      float& out_speed,
                                      bool& out_is_axe) {
    float ench = 0.0f;
    get_slot_weapon_stats(p.selected_slot, p.strength_ticks, cfg, out_damage, ench, out_speed, out_is_axe);
    out_damage += ench;
}

// Player.getCurrentItemAttackStrengthDelay() & Player.getAttackStrengthScale(0.5f)
MCSIM_HD float get_attack_strength_scale(int32_t attack_ticker, float attack_speed, float adjust_ticks) {
    const float delay = 20.0f / attack_speed;
    return clamp_f((static_cast<float>(attack_ticker) + adjust_ticks) / delay, 0.0f, 1.0f);
}

// CombatRules.getDamageAfterAbsorb (with Breach armor effectiveness multiplier) + getDamageAfterMagicAbsorb
MCSIM_HD float compute_damage_after_armor_and_prot(float raw_damage,
                                                   const PlayerState& target,
                                                   const SimConfig& cfg,
                                                   float armor_eff_mult = 1.0f) {
    float armor     = cfg.armor_points;
    float toughness = cfg.armor_toughness;
    float epf       = cfg.protection_epf;
    if (cfg.kit_id == mc::KIT_MACE && target.wearing_elytra) {
        armor     = mc::NETHERITE_ARMOR_ELYTRA;
        toughness = mc::NETHERITE_TOUGHNESS_ELYTRA;
        epf       = mc::PROT_IV_ELYTRA_EPF;
    }

    const float f = mc::ARMOR_TOUGHNESS_BASE + toughness / mc::ARMOR_TOUGHNESS_DIV;
    const float g = clamp_f(armor - raw_damage / f,
                            armor * mc::ARMOR_MIN_RATIO,
                            mc::ARMOR_MAX_EFFECTIVE);
    const float armor_reduction = clamp_f((g / mc::ARMOR_PROTECTION_DIV) * armor_eff_mult, 0.0f, 1.0f);
    float dmg = raw_damage * (1.0f - armor_reduction);

    if (epf > 0.0f) {
        dmg *= (1.0f - clamp_f(epf, 0.0f, 20.0f) / 25.0f);
    }
    return dmg;
}

MCSIM_HD float compute_damage_after_armor_and_prot(float raw_damage, const SimConfig& cfg) {
    PlayerState dummy{};
    dummy.wearing_elytra = 0;
    return compute_damage_after_armor_and_prot(raw_damage, dummy, cfg, 1.0f);
}

// LivingEntity.knockback(double strength, double dx, double dz)
MCSIM_HD void apply_knockback(PlayerState& target,
                              real_t strength,
                              real_t dx, real_t dz,
                              const SimConfig& cfg,
                              uint64_t& rng_state) {
    const float kb_res = (cfg.kit_id == mc::KIT_MACE && target.wearing_elytra)
        ? mc::NETHERITE_KB_RES_ELYTRA
        : cfg.armor_kb_resistance;
    strength *= (real_t(1) - static_cast<real_t>(kb_res));
    if (strength <= real_t(0)) return;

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

// Check if defender is actively blocking an attack originating from (src_x, src_z)
// Exact BlocksAttacks: 5-tick raise delay + 180-degree front horizontal cone (dot > 0)
MCSIM_HD bool is_shield_blocking_from(const PlayerState& defender,
                                      real_t src_x, real_t src_z,
                                      const SimConfig& cfg) {
    if (!cfg.enable_shield) return false;
    if (cfg.kit_id == mc::KIT_MACE && defender.offhand_slot != 0) return false;
    if (defender.use_kind != mc::USE_SHIELD) return false;
    if (defender.use_ticks < mc::SHIELD_RAISE_DELAY_TICKS) return false;
    if (defender.shield_cooldown > 0) return false;

    const float rad = defender.yaw * mc::DEG_TO_RAD;
    const real_t fx = static_cast<real_t>(-sinf(rad));
    const real_t fz = static_cast<real_t>( cosf(rad));
    const real_t dx = src_x - defender.x;
    const real_t dz = src_z - defender.z;
    return (fx * dx + fz * dz) > real_t(0);
}

// Shared hurtServer core (i-frames + armor/prot + Breach + Absorption + Totem of Undying)
MCSIM_HD bool apply_hurt_server(PlayerState& target,
                                float raw_damage,
                                const SimConfig& cfg,
                                bool& out_apply_default_kb,
                                float& out_actual_hp_lost,
                                float armor_eff_mult = 1.0f,
                                bool* out_totem_popped = nullptr) {
    out_apply_default_kb = false;
    out_actual_hp_lost = 0.0f;
    if (out_totem_popped) *out_totem_popped = false;
    if (target.health <= 0.0f || raw_damage <= 0.0f) return false;

    float damage_to_apply_raw = 0.0f;
    if (target.damage_cooldown > mc::DAMAGE_COOLDOWN_INVULN) {
        if (raw_damage <= target.last_hurt) {
            return false;
        }
        damage_to_apply_raw = raw_damage - target.last_hurt;
        target.last_hurt = raw_damage;
        out_apply_default_kb = false;
    } else {
        target.last_hurt = raw_damage;
        target.damage_cooldown = mc::DAMAGE_COOLDOWN_MAX;
        target.hurt_time = mc::HURT_DURATION;
        damage_to_apply_raw = raw_damage;
        out_apply_default_kb = true;
    }

    float final_dmg = compute_damage_after_armor_and_prot(damage_to_apply_raw, target, cfg, armor_eff_mult);
    const float prev_eff = target.health + target.absorption;
    if (target.absorption > 0.0f) {
        const float absorbed = min_f(target.absorption, final_dmg);
        target.absorption -= absorbed;
        final_dmg -= absorbed;
    }
    if (final_dmg > 0.0f) {
        target.health = max_f(0.0f, target.health - final_dmg);
    }
    out_actual_hp_lost = max_f(0.0f, prev_eff - (target.health + target.absorption));

    // Exact LivingEntity.checkTotemDeathProtection
    if (target.health <= 0.0f && target.offhand_slot == 1 && target.totems > 0) {
        target.totems--;
        target.health = 1.0f;
        target.absorption = mc::TOTEM_ABSORPTION;
        target.absorption_ticks = mc::TOTEM_ABSORPTION_TICKS;
        target.regen_ticks = mc::TOTEM_REGEN_TICKS;
        target.speed_ticks = 0;
        target.strength_ticks = 0;
        if (target.totems == 0) target.offhand_slot = 0;
        if (out_totem_popped) *out_totem_popped = true;
    }
    return true;
}

// Check if attacker's look ray hits target's AABB within `cfg.attack_reach` (3.0 blocks).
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

// Exact Minecraft 26.4 Player.attack(Entity) + LivingEntity.hurtServer + Shield Block/Disable
// Supports exact MC 26.4 Same-Tick Attribute Swapping:
//   - Weapon attribute modifiers (base_dmg, atk_spd) and attack_ticker come from `attr_slot`
//     (the previously ticked mainhand item before end-of-tick `detectEquipmentUpdates`).
//   - Active item properties & enchantments (Sharpness V, Mace Smash/Density V, Breach IV, Axe
//     shield disable) come from `attacker.selected_slot` (the newly selected item).
MCSIM_HD void resolve_attack(PlayerState& attacker,
                             PlayerState& target,
                             const PlayerAction& act,
                             uint8_t attr_slot,
                             const SimConfig& cfg,
                             uint64_t& rng_state,
                             StepEvent& attacker_evt,
                             StepEvent& target_evt) {
    if (act.attack == 0) return;
    if (attacker.health <= 0.0f) return;
    // Cannot swing while actively using an item (blocking, drawing bow, loading crossbow, eating)
    if (attacker.use_kind != mc::USE_NONE) return;

    attacker_evt.flags |= mc::FLAG_SWUNG;

    real_t hit_dist = real_t(0);
    const bool hit = can_hit_target(attacker, target, cfg, hit_dist);

    if (!hit) {
        attacker.attack_ticker = 0;
        return;
    }

    // Read attribute modifiers (base_dmg, atk_spd) from previously ticked slot (attr_slot)
    float base_dmg = 0.0f, attr_ench_unused = 0.0f, atk_spd = 1.6f;
    bool attr_axe_unused = false;
    get_slot_weapon_stats(attr_slot, attacker.strength_ticks, cfg,
                          base_dmg, attr_ench_unused, atk_spd, attr_axe_unused);

    // Read active item enchantments & item type (Sharpness V, Axe, Mace) from current selected_slot
    float held_base_unused = 0.0f, enchant_bonus = 0.0f, held_spd_unused = 1.6f;
    bool is_axe = false;
    get_slot_weapon_stats(attacker.selected_slot, attacker.strength_ticks, cfg,
                          held_base_unused, enchant_bonus, held_spd_unused, is_axe);

    // 1. Exact Player.attack(): scale base damage quadratically, enchant bonus linearly
    const float scale = get_attack_strength_scale(attacker.attack_ticker, atk_spd, mc::ATTACK_STRENGTH_OFFSET);
    float raw_damage = base_dmg * (mc::ATTACK_BASE_SCALE_MIN + scale * scale * mc::ATTACK_BASE_SCALE_RANGE);
    const float scaled_enchant = enchant_bonus * scale;

    attacker.attack_ticker = 0;
    if (raw_damage <= 0.0f && scaled_enchant <= 0.0f) return;

    const bool is_mace_density = (cfg.kit_id == mc::KIT_MACE && attacker.selected_slot == 2);
    const bool is_mace_breach  = (cfg.kit_id == mc::KIT_MACE && attacker.selected_slot == 3);
    const bool is_mace_smash   = (is_mace_density || is_mace_breach) &&
                                 (attacker.fall_distance > mc::MACE_SMASH_FALL_THRESHOLD) &&
                                 (attacker.is_gliding == 0);

    // 2. Exact MaceItem.getAttackDamageBonus + Density V (added BEFORE critical hit multiplier!)
    if (is_mace_smash) {
        const float d = attacker.fall_distance;
        float smash_bonus = 0.0f;
        if (d <= 3.0f) {
            smash_bonus = 4.0f * d;
        } else if (d <= 8.0f) {
            smash_bonus = 12.0f + 2.0f * (d - 3.0f);
        } else {
            smash_bonus = 22.0f + 1.0f * (d - 8.0f);
        }
        if (is_mace_density) {
            smash_bonus += mc::MACE_DENSITY_V_PER_BLOCK * d;
        }
        raw_damage += smash_bonus;
    }

    // 3. Exact critical hit (1.5x applies to BOTH base weapon damage AND Mace smash bonus!)
    const bool full_strength = (scale > mc::FULL_STRENGTH_THRESHOLD);
    const bool is_sprint_kb  = (attacker.is_sprinting != 0) && full_strength;
    const bool is_crit       = full_strength &&
                               (attacker.fall_distance > 0.0f) &&
                               (!attacker.on_ground) &&
                               (!attacker.is_sprinting) &&
                               (!attacker.is_gliding);
    if (is_crit) {
        raw_damage *= mc::CRIT_DAMAGE_MULTIPLIER;
    }

    // 4. Weapon damage enchantments (Sharpness V) added AFTER crit, scaled linearly by attack strength
    raw_damage += scaled_enchant;

    // 2. Shield blocking & Axe 5-second shield disable (BlocksAttacks)
    if (is_shield_blocking_from(target, attacker.x, attacker.z, cfg)) {
        attacker_evt.flags |= mc::FLAG_BLOCKED_IFRAMES;
        target_evt.flags   |= mc::FLAG_SPECIAL_EVENT;
        if (is_axe) {
            target.shield_cooldown = (cfg.shield_disable_ticks > 0)
                ? cfg.shield_disable_ticks
                : mc::SHIELD_DISABLE_TICKS;
            target.use_kind        = mc::USE_NONE;
            target.use_ticks       = 0;
            attacker_evt.flags    |= mc::FLAG_SPECIAL_EVENT;
        }
        // Vanilla slight knockback recoil on melee attacker when blocked by shield
        apply_knockback(attacker, real_t(0.25), target.x - attacker.x, target.z - attacker.z, cfg, rng_state);
        return;
    }

    // 3. LivingEntity.hurtServer (with Breach IV armor bypass & Totem of Undying)
    bool apply_default_kb = false;
    bool totem_popped     = false;
    float actual_hp_lost  = 0.0f;
    const float armor_eff = is_mace_breach ? mc::MACE_BREACH_IV_ARMOR_MULT : 1.0f;
    if (!apply_hurt_server(target, raw_damage, cfg, apply_default_kb, actual_hp_lost, armor_eff, &totem_popped)) {
        attacker_evt.flags |= mc::FLAG_BLOCKED_IFRAMES;
        return;
    }

    attacker_evt.damage_dealt += actual_hp_lost;
    target_evt.damage_taken   += actual_hp_lost;
    attacker_evt.flags |= mc::FLAG_LANDED_HIT;
    if (is_crit || is_mace_smash) attacker_evt.flags |= mc::FLAG_WAS_CRIT;
    if (is_sprint_kb)             attacker_evt.flags |= mc::FLAG_WAS_SPRINT_KB;
    if (totem_popped)             target_evt.flags   |= mc::FLAG_SPECIAL_EVENT;

    // Exact MaceItem.hurtEnemy on successful smash: cancel fall damage, Wind Burst I bounce, AoE smash KB
    if (is_mace_smash) {
        attacker.fall_distance = 0.0f;
        attacker.vy = max_r(attacker.vy, real_t(0.01));
        attacker_evt.flags |= mc::FLAG_SPECIAL_EVENT;
        if (is_mace_density) {
            // Wind Burst I (~7.5 blocks) or Wind Burst II (~14 blocks) upward launch + safe fall origin
            const float wb_launch = (cfg.wind_burst_level >= 2)
                ? mc::MACE_WIND_BURST_II_LAUNCH_Y
                : mc::MACE_WIND_BURST_I_LAUNCH_Y;
            attacker.vy = static_cast<real_t>(wb_launch);
            attacker.ignore_fall_y = static_cast<float>(attacker.y);
        }
        // Extra horizontal knockback shockwave on target
        apply_knockback(target, real_t(0.75), attacker.x - target.x, attacker.z - target.z, cfg, rng_state);
    }

    if (target.health <= 0.0f) {
        attacker_evt.flags |= mc::FLAG_KILLED_OPPONENT;
        target_evt.flags   |= mc::FLAG_DIED;
    }

    // 4. Default Knockback
    if (apply_default_kb) {
        apply_knockback(target,
                        static_cast<real_t>(mc::BASE_KNOCKBACK_STRENGTH),
                        attacker.x - target.x, attacker.z - target.z, cfg, rng_state);
    }

    // 5. Extra Sprint Knockback + Attacker Slowdown & Sprint Reset
    if (is_sprint_kb) {
        const float rad = attacker.yaw * mc::DEG_TO_RAD;
        const real_t sx = static_cast<real_t>( sinf(rad));
        const real_t sz = static_cast<real_t>(-cosf(rad));
        apply_knockback(target,
                        static_cast<real_t>(mc::SPRINT_KNOCKBACK_BONUS),
                        sx, sz, cfg, rng_state);

        attacker.vx *= static_cast<real_t>(mc::ATTACKER_SPRINT_SLOWDOWN);
        attacker.vz *= static_cast<real_t>(mc::ATTACKER_SPRINT_SLOWDOWN);
        attacker.is_sprinting = 0;
    }

    // 6. Attack food exhaustion
    add_exhaustion(attacker, mc::EXHAUSTION_ATTACK, cfg);
}

// Convenience overload when no same-tick slot swap occurred (attr_slot == attacker.selected_slot)
MCSIM_HD void resolve_attack(PlayerState& attacker,
                             PlayerState& target,
                             const PlayerAction& act,
                             const SimConfig& cfg,
                             uint64_t& rng_state,
                             StepEvent& attacker_evt,
                             StepEvent& target_evt) {
    resolve_attack(attacker, target, act, attacker.selected_slot, cfg, rng_state, attacker_evt, target_evt);
}

// ============================================================================
// Projectiles, Item Switching, Bow/Crossbow, Shield, Potions & Food
// ============================================================================

MCSIM_HD void spawn_projectile(ProjectileState* projs,
                               const PlayerState& shooter,
                               uint8_t owner_id,
                               uint8_t kind,
                               float speed,
                               float pitch_offset_deg,
                               uint8_t is_crit) {
    // Pick first empty slot, or overwrite oldest projectile
    int32_t slot = 0;
    int16_t max_age = -1;
    for (int32_t k = 0; k < mc::MAX_PROJECTILES_PER_ARENA; ++k) {
        if (projs[k].kind == mc::PROJ_NONE) {
            slot = k;
            break;
        }
        if (projs[k].age > max_age) {
            max_age = projs[k].age;
            slot = k;
        }
    }

    const float pitch = clamp_f(shooter.pitch + pitch_offset_deg, -90.0f, 90.0f);
    real_t dx, dy, dz;
    calculate_view_vector(pitch, shooter.yaw, dx, dy, dz);

    ProjectileState pr{};
    pr.x       = shooter.x;
    pr.y       = player_eye_y(shooter) - real_t(0.1);
    pr.z       = shooter.z;
    // Exact MC Projectile.shootFromRotation: inherits 1.0x shooter velocity (vy=0 if on ground)
    pr.vx      = dx * static_cast<real_t>(speed) + shooter.vx;
    pr.vy      = dy * static_cast<real_t>(speed) + (shooter.on_ground ? real_t(0) : shooter.vy);
    pr.vz      = dz * static_cast<real_t>(speed) + shooter.vz;
    pr.owner   = owner_id;
    pr.kind    = kind;
    pr.is_crit = is_crit ? 1 : 0; // bit 0 = is_crit, bit 1 = left_owner (0 at spawn)
    pr.age     = 0;
    projs[slot] = pr;
}

// Exact BowItem.getPowerForTime(int chargeTicks)
MCSIM_HD float bow_power_for_time(int32_t charge_ticks) {
    float f = static_cast<float>(charge_ticks) / static_cast<float>(mc::BOW_FULL_CHARGE_TICKS);
    f = (f * f + f * 2.0f) / 3.0f;
    return min_f(f, 1.0f);
}

// Handle hotbar slot selection and right-click item use for Sword / Axe / DiaPot
MCSIM_HD void tick_item_use_and_slots(PlayerState& p,
                                      uint8_t owner_id,
                                      const PlayerAction& act,
                                      const SimConfig& cfg,
                                      ProjectileState* projs,
                                      StepEvent& evt) {
    if (cfg.kit_id == mc::KIT_SWORD) {
        p.selected_slot = 0;
        p.use_kind = mc::USE_NONE;
        p.use_ticks = 0;
        return;
    }

    const int max_slot = (cfg.kit_id == mc::KIT_AXE) ? 3 : ((cfg.kit_id == mc::KIT_DIAPOT) ? 4 : 7);
    if (act.item_slot >= 0 && act.item_slot <= max_slot && static_cast<uint8_t>(act.item_slot) != p.selected_slot) {
        p.selected_slot = static_cast<uint8_t>(act.item_slot);
        // Note: attack_ticker is reset at end-of-tick (exact MC 26.4 LivingEntity.detectEquipmentUpdates)
        // so same-tick hotbar swap + attack inherits the previous slot's attributes (Attribute Swapping).
        p.use_kind = mc::USE_NONE;
        p.use_ticks = 0;
    }

    if (cfg.kit_id == mc::KIT_MACE) {
        const uint8_t desired_off = (act.offhand_slot != 0 && p.totems > 0) ? 1 : 0;
        if (desired_off != p.offhand_slot) {
            p.offhand_slot = desired_off;
            if (p.offhand_slot == 1 && p.use_kind == mc::USE_SHIELD) {
                p.use_kind = mc::USE_NONE;
                p.use_ticks = 0;
            }
        }
    }

    const bool holding_use = (act.use_item != 0);

    if (cfg.kit_id == mc::KIT_AXE) {
        // Slots: 0=Sword, 1=Axe, 2=Crossbow, 3=Bow; Offhand=Shield
        if (p.selected_slot == 0 || p.selected_slot == 1) {
            if (holding_use && cfg.enable_shield && p.shield_cooldown == 0) {
                if (p.use_kind != mc::USE_SHIELD) {
                    p.use_kind = mc::USE_SHIELD;
                    p.use_ticks = 1;
                } else if (p.use_ticks < 200) {
                    p.use_ticks++;
                }
            } else {
                p.use_kind = mc::USE_NONE;
                p.use_ticks = 0;
            }
        } else if (p.selected_slot == 2) {
            // Crossbow: instant fire if loaded, else hold 25 ticks to load
            if (holding_use) {
                if (p.crossbow_loaded && p.item_cooldown == 0) {
                    spawn_projectile(projs, p, owner_id, mc::PROJ_ARROW, mc::CROSSBOW_ARROW_SPEED, 0.0f, 1);
                    p.crossbow_loaded = 0;
                    p.item_cooldown = 5;
                    p.use_kind = mc::USE_NONE;
                    p.use_ticks = 0;
                    evt.flags |= mc::FLAG_SWUNG;
                } else if (!p.crossbow_loaded && p.arrows > 0 && p.item_cooldown == 0) {
                    if (p.use_kind != mc::USE_CROSSBOW) {
                        p.use_kind = mc::USE_CROSSBOW;
                        p.use_ticks = 1;
                    } else {
                        p.use_ticks++;
                    }
                    if (p.use_ticks >= mc::CROSSBOW_CHARGE_TICKS) {
                        p.crossbow_loaded = 1;
                        p.arrows--;
                        p.item_cooldown = 4;
                        p.use_kind = mc::USE_NONE;
                        p.use_ticks = 0;
                    }
                }
            } else {
                p.use_kind = mc::USE_NONE;
                p.use_ticks = 0;
            }
        } else if (p.selected_slot == 3) {
            // Bow: hold to draw, release to fire
            if (holding_use && p.arrows > 0) {
                if (p.use_kind != mc::USE_BOW) {
                    p.use_kind = mc::USE_BOW;
                    p.use_ticks = 1;
                } else if (p.use_ticks < 200) {
                    p.use_ticks++;
                }
            } else {
                if (p.use_kind == mc::USE_BOW && p.arrows > 0) {
                    const float power = bow_power_for_time(p.use_ticks);
                    if (power >= mc::BOW_MIN_POWER) {
                        const uint8_t crit = (power >= 1.0f) ? 1 : 0;
                        spawn_projectile(projs, p, owner_id, mc::PROJ_ARROW, power * mc::BOW_MAX_SPEED, 0.0f, crit);
                        p.arrows--;
                        evt.flags |= mc::FLAG_SWUNG;
                    }
                }
                p.use_kind = mc::USE_NONE;
                p.use_ticks = 0;
            }
        }
    } else if (cfg.kit_id == mc::KIT_DIAPOT) {
        // Slots: 0=Sharp V Sword, 1=Splash Heal II, 2=Splash Speed II, 3=Splash Strength II, 4=Golden Carrots
        if (p.selected_slot >= 1 && p.selected_slot <= 3) {
            p.use_kind = mc::USE_NONE;
            p.use_ticks = 0;
            if (holding_use && p.item_cooldown == 0) {
                if (p.selected_slot == 1 && p.heal_pots > 0) {
                    spawn_projectile(projs, p, owner_id, mc::PROJ_SPLASH_HEAL2,
                                     mc::POTION_THROW_SPEED, mc::POTION_THROW_PITCH_OFFSET, 0);
                    p.heal_pots--;
                    p.item_cooldown = mc::POTION_THROW_COOLDOWN;
                } else if (p.selected_slot == 2 && p.speed_pots > 0) {
                    spawn_projectile(projs, p, owner_id, mc::PROJ_SPLASH_SPEED2,
                                     mc::POTION_THROW_SPEED, mc::POTION_THROW_PITCH_OFFSET, 0);
                    p.speed_pots--;
                    p.item_cooldown = mc::POTION_THROW_COOLDOWN;
                } else if (p.selected_slot == 3 && p.strength_pots > 0) {
                    spawn_projectile(projs, p, owner_id, mc::PROJ_SPLASH_STRENGTH2,
                                     mc::POTION_THROW_SPEED, mc::POTION_THROW_PITCH_OFFSET, 0);
                    p.strength_pots--;
                    p.item_cooldown = mc::POTION_THROW_COOLDOWN;
                }
            }
        } else if (p.selected_slot == 4) {
            // Golden Carrots (32-tick eat duration when hungry)
            if (holding_use && p.food_items > 0 && p.food_level < 20) {
                if (p.use_kind != mc::USE_EAT) {
                    p.use_kind = mc::USE_EAT;
                    p.use_ticks = 1;
                } else {
                    p.use_ticks++;
                }
                if (p.use_ticks >= mc::EAT_DURATION_TICKS) {
                    p.food_items--;
                    p.food_level = (p.food_level + mc::GOLDEN_CARROT_FOOD > 20)
                                   ? 20 : (p.food_level + mc::GOLDEN_CARROT_FOOD);
                    p.saturation = min_f(static_cast<float>(p.food_level), p.saturation + mc::GOLDEN_CARROT_SATURATION);
                    p.use_kind = mc::USE_NONE;
                    p.use_ticks = 0;
                    evt.flags |= mc::FLAG_SPECIAL_EVENT;
                }
            } else {
                p.use_kind = mc::USE_NONE;
                p.use_ticks = 0;
            }
        } else {
            p.use_kind = mc::USE_NONE;
            p.use_ticks = 0;
        }
    } else if (cfg.kit_id == mc::KIT_MACE) {
        // Slots: 0=Sword, 1=Axe, 2=Density V + Wind Burst Mace, 3=Breach IV Mace,
        //        4=Wind Charge, 5=Ender Pearl, 6=Golden Apple, 7=Elytra/Chestplate Swap
        if (p.selected_slot <= 3) {
            if (holding_use && cfg.enable_shield && p.offhand_slot == 0 && p.shield_cooldown == 0) {
                if (p.use_kind != mc::USE_SHIELD) {
                    p.use_kind = mc::USE_SHIELD;
                    p.use_ticks = 1;
                } else if (p.use_ticks < 200) {
                    p.use_ticks++;
                }
            } else {
                p.use_kind = mc::USE_NONE;
                p.use_ticks = 0;
            }
        } else if (p.selected_slot == 4) {
            p.use_kind = mc::USE_NONE;
            p.use_ticks = 0;
            if (cfg.enable_fireworks) {
                // Flight Duration 3 Firework Rocket boost while Elytra gliding
                if (holding_use && p.is_gliding && p.firework_ticks == 0 && p.wind_charges > 0 && p.wind_charge_cd == 0) {
                    p.firework_ticks = mc::FIREWORK_DURATION_3_TICKS;
                    p.wind_charges--;
                    if (cfg.static_shield_dummy && p.wind_charges < 16) {
                        p.wind_charges = 64;
                    }
                    p.wind_charge_cd = mc::FIREWORK_COOLDOWN_TICKS;
                    evt.flags |= mc::FLAG_SPECIAL_EVENT;
                }
            } else if (holding_use && p.wind_charges > 0 && p.wind_charge_cd == 0) {
                spawn_projectile(projs, p, owner_id, mc::PROJ_WIND_CHARGE, mc::WIND_CHARGE_SPEED, 0.0f, 0);
                p.wind_charges--;
                p.wind_charge_cd = mc::WIND_CHARGE_COOLDOWN;
            }
        } else if (p.selected_slot == 5) {
            p.use_kind = mc::USE_NONE;
            p.use_ticks = 0;
            if (holding_use && p.pearls > 0 && p.pearl_cd == 0) {
                spawn_projectile(projs, p, owner_id, mc::PROJ_ENDER_PEARL, mc::PEARL_THROW_SPEED, 0.0f, 0);
                p.pearls--;
                p.pearl_cd = mc::PEARL_COOLDOWN;
            }
        } else if (p.selected_slot == 6) {
            // Golden Apple: always edible (even at full hunger!) -> 32 ticks
            if (holding_use && p.food_items > 0) {
                if (p.use_kind != mc::USE_EAT) {
                    p.use_kind = mc::USE_EAT;
                    p.use_ticks = 1;
                } else {
                    p.use_ticks++;
                }
                if (p.use_ticks >= mc::EAT_DURATION_TICKS) {
                    p.food_items--;
                    p.food_level = (p.food_level + mc::GAPPLE_FOOD > 20) ? 20 : (p.food_level + mc::GAPPLE_FOOD);
                    p.saturation = min_f(static_cast<float>(p.food_level), p.saturation + mc::GAPPLE_SATURATION);
                    if (mc::GAPPLE_REGEN_TICKS > p.regen_ticks) p.regen_ticks = mc::GAPPLE_REGEN_TICKS;
                    p.absorption = max_f(p.absorption, mc::GAPPLE_ABSORPTION);
                    p.absorption_ticks = mc::GAPPLE_ABSORPTION_TICKS;
                    p.use_kind = mc::USE_NONE;
                    p.use_ticks = 0;
                    evt.flags |= mc::FLAG_SPECIAL_EVENT;
                }
            } else {
                p.use_kind = mc::USE_NONE;
                p.use_ticks = 0;
            }
        } else if (p.selected_slot == 7) {
            // Instant Chestplate <-> Elytra hot-swap on right-click (vanilla 1.19.4+ swap)
            p.use_kind = mc::USE_NONE;
            p.use_ticks = 0;
            if (holding_use && cfg.enable_elytra && p.item_cooldown == 0) {
                p.wearing_elytra = p.wearing_elytra ? 0 : 1;
                if (!p.wearing_elytra) {
                    p.is_gliding = 0; // Swapping to Netherite Chestplate ends glide -> arms Mace Smash!
                    p.firework_ticks = 0;
                }
                p.item_cooldown = 4;
            }
        }
    }
}

// Resolve Wind Charge explosion impulse (exact WindCharge radius 1.2, kb_mult 1.22, fall-origin reset)
MCSIM_HD void detonate_wind_charge(real_t ix, real_t iy, real_t iz,
                                   PlayerState& p0, PlayerState& p1,
                                   StepEvent& evt0, StepEvent& evt1) {
    PlayerState* players[2] = { &p0, &p1 };
    StepEvent*   evts[2]    = { &evt0, &evt1 };
    const real_t double_rad = static_cast<real_t>(mc::WIND_CHARGE_EXPLODE_RADIUS * 2.0f); // 2.4 blocks

    for (int i = 0; i < 2; ++i) {
        PlayerState& p = *players[i];
        if (p.health <= 0.0f) continue;
        // Exact vanilla ServerExplosion: exposure distance is measured to entity feet (p.x, p.y, p.z)
        const real_t fx = p.x - ix;
        const real_t fy = p.y - iy;
        const real_t fz = p.z - iz;
        const real_t dist_feet = sqrt(fx * fx + fy * fy + fz * fz);
        if (dist_feet >= double_rad) continue;

        const real_t exposure = real_t(1.0) - dist_feet / double_rad;
        // Direction from explosion center toward player center/eyes
        const real_t dx = p.x - ix;
        const real_t dy = (p.y + real_t(0.9)) - iy;
        const real_t dz = p.z - iz;
        const real_t dir_len = sqrt(dx * dx + dy * dy + dz * dz);
        real_t nx = (dir_len > real_t(1e-4)) ? (dx / dir_len) : real_t(0.0);
        real_t ny = (dir_len > real_t(1e-4)) ? (dy / dir_len) : real_t(1.0);
        real_t nz = (dir_len > real_t(1e-4)) ? (dz / dir_len) : real_t(0.0);

        const real_t impulse = exposure * static_cast<real_t>(mc::WIND_CHARGE_KB_MULT);
        p.vx += nx * impulse;
        // Exact MC ServerExplosion.pushFromExplosion: additive vertical velocity delta
        p.vy += ny * impulse;
        p.vz += nz * impulse;
        p.on_ground = 0;
        p.ignore_fall_y = static_cast<float>(p.y);
        evts[i]->flags |= mc::FLAG_SPECIAL_EVENT;
    }
}

// Resolve Ender Pearl teleport + fall-mitigated 5.0 damage
MCSIM_HD void detonate_ender_pearl(uint8_t owner,
                                   real_t cx, real_t cy, real_t cz,
                                   PlayerState& p0, PlayerState& p1,
                                   const SimConfig& cfg) {
    PlayerState& p = (owner == 0) ? p0 : p1;
    if (p.health <= 0.0f) return;
    const real_t hw = static_cast<real_t>(mc::PLAYER_HALF_WIDTH);
    p.x = clamp_r(cx, -static_cast<real_t>(cfg.arena_half_x) + hw, static_cast<real_t>(cfg.arena_half_x) - hw);
    p.y = clamp_r(cy, real_t(0), static_cast<real_t>(cfg.arena_height) - static_cast<real_t>(mc::PLAYER_HEIGHT_STANDING));
    p.z = clamp_r(cz, -static_cast<real_t>(cfg.arena_half_z) + hw, static_cast<real_t>(cfg.arena_half_z) - hw);
    p.fall_distance = 0.0f;
    p.is_gliding = 0;
    p.ignore_fall_y = -1.0e6f;
    // Vanilla 5.0 pearl damage reduced by Prot IV + Feather Falling IV
    const float total_epf = clamp_f(effective_prot_epf(p, cfg) + cfg.feather_falling_epf, 0.0f, 20.0f);
    apply_env_damage_with_totem(p, mc::PEARL_SELF_DAMAGE * (1.0f - total_epf / 25.0f));
}

// Resolve splash potion detonation on both players (exact ThrownSplashPotion.onHitAsPotion)
MCSIM_HD void detonate_splash_potion(const ProjectileState& pr,
                                     real_t ix, real_t iy, real_t iz,
                                     PlayerState& p0, PlayerState& p1,
                                     StepEvent& evt0, StepEvent& evt1) {
    PlayerState* players[2] = { &p0, &p1 };
    StepEvent*   evts[2]    = { &evt0, &evt1 };

    const AABB splash_box{
        ix - real_t(mc::POTION_SPLASH_RADIUS_XZ),
        iy - real_t(mc::POTION_SPLASH_RADIUS_Y),
        iz - real_t(mc::POTION_SPLASH_RADIUS_XZ),
        ix + real_t(mc::POTION_SPLASH_RADIUS_XZ),
        iy + real_t(mc::POTION_SPLASH_RADIUS_Y),
        iz + real_t(mc::POTION_SPLASH_RADIUS_XZ)
    };

    for (int i = 0; i < 2; ++i) {
        PlayerState& p = *players[i];
        if (p.health <= 0.0f) continue;
        const AABB pbox = player_aabb(p);
        if (!aabb_intersects(splash_box, pbox)) continue;

        const real_t dsq = aabb_distance_sqr_to_point(pbox, ix, iy, iz);
        if (dsq >= real_t(16.0)) continue;

        const float scale = (dsq < real_t(1e-4))
            ? 1.0f
            : max_f(0.0f, 1.0f - sqrtf(static_cast<float>(dsq)) / 4.0f);

        if (pr.kind == mc::PROJ_SPLASH_HEAL2) {
            const float prev = p.health;
            p.health = min_f(mc::MAX_HEALTH, p.health + mc::INSTANT_HEALTH_II_HEAL * scale);
            if (p.health > prev) evts[i]->flags |= mc::FLAG_SPECIAL_EVENT;
        } else if (pr.kind == mc::PROJ_SPLASH_SPEED2) {
            if (scale > 0.25f) {
                const int16_t dur = static_cast<int16_t>(mc::SPEED_II_DURATION_TICKS * scale);
                if (dur > p.speed_ticks) p.speed_ticks = dur;
                evts[i]->flags |= mc::FLAG_SPECIAL_EVENT;
            }
        } else if (pr.kind == mc::PROJ_SPLASH_STRENGTH2) {
            if (scale > 0.25f) {
                const int16_t dur = static_cast<int16_t>(mc::STRENGTH_II_DURATION_TICKS * scale);
                if (dur > p.strength_ticks) p.strength_ticks = dur;
                evts[i]->flags |= mc::FLAG_SPECIAL_EVENT;
            }
        }
    }
}

// Simulate all active projectiles for 1 tick (swept AABB collision, gravity 0.05, drag 0.99)
MCSIM_HD void tick_projectiles(ProjectileState* projs,
                               PlayerState& p0, PlayerState& p1,
                               StepEvent& evt0, StepEvent& evt1,
                               const SimConfig& cfg,
                               uint64_t& rng_state) {
    if (cfg.kit_id == mc::KIT_SWORD) return;

    PlayerState* players[2] = { &p0, &p1 };
    StepEvent*   evts[2]    = { &evt0, &evt1 };

    const real_t hx = static_cast<real_t>(cfg.arena_half_x);
    const real_t hz = static_cast<real_t>(cfg.arena_half_z);
    const real_t hh = static_cast<real_t>(cfg.arena_height);

    for (int32_t k = 0; k < mc::MAX_PROJECTILES_PER_ARENA; ++k) {
        ProjectileState& pr = projs[k];
        if (pr.kind == mc::PROJ_NONE) continue;

        pr.age++;
        if (pr.age > mc::PROJECTILE_MAX_AGE_TICKS) {
            pr.kind = mc::PROJ_NONE;
            continue;
        }

        const real_t speed = sqrt(pr.vx * pr.vx + pr.vy * pr.vy + pr.vz * pr.vz);
        const real_t dir_x = (speed > real_t(1e-6)) ? (pr.vx / speed) : real_t(0);
        const real_t dir_y = (speed > real_t(1e-6)) ? (pr.vy / speed) : real_t(-1);
        const real_t dir_z = (speed > real_t(1e-6)) ? (pr.vz / speed) : real_t(0);

        // 1. Check swept hit against players (exact MC Projectile.canHitEntity + leftOwner):
        //    - Wind Charges move at constant v_shooter + 1.5*dir and never self-detonate on owner mid-air
        //    - Other projectiles cannot hit owner until they have completely exited owner's AABB (left_owner bit)
        const bool left_owner = (pr.is_crit & 2) != 0;
        int hit_player = -1;
        real_t best_t = speed;
        for (int i = 0; i < 2; ++i) {
            if (i == static_cast<int>(pr.owner)) {
                if (pr.kind == mc::PROJ_WIND_CHARGE || !left_owner) continue;
            }
            if (players[i]->health <= 0.0f) continue;
            AABB box = player_aabb(*players[i]);
            // Vanilla ProjectileUtil inflate margin (~0.25 for arrows)
            const real_t margin = (pr.kind == mc::PROJ_ARROW) ? real_t(0.25) : real_t(0.15);
            box.min_x -= margin; box.max_x += margin;
            box.min_y -= margin; box.max_y += margin;
            box.min_z -= margin; box.max_z += margin;
            real_t t_hit = real_t(0);
            if (ray_hits_aabb(box, pr.x, pr.y, pr.z, dir_x, dir_y, dir_z, best_t, t_hit)) {
                best_t = t_hit;
                hit_player = i;
            }
        }

        if (hit_player >= 0) {
            const real_t ix = pr.x + dir_x * best_t;
            const real_t iy = pr.y + dir_y * best_t;
            const real_t iz = pr.z + dir_z * best_t;

            if (pr.kind == mc::PROJ_ARROW) {
                PlayerState& victim = *players[hit_player];
                StepEvent& v_evt = *evts[hit_player];
                StepEvent& s_evt = *evts[pr.owner];
                if (is_shield_blocking_from(victim, pr.x, pr.z, cfg)) {
                    v_evt.flags |= mc::FLAG_SPECIAL_EVENT;
                    s_evt.flags |= mc::FLAG_BLOCKED_IFRAMES;
                } else {
                    // Exact AbstractArrow.onHitEntity damage formula
                    float raw = ceilf(static_cast<float>(speed) * mc::ARROW_BASE_DAMAGE);
                    const bool arrow_crit = (pr.is_crit & 1) != 0;
                    if (arrow_crit) {
                        const int bonus_max = static_cast<int>(raw * 0.5f) + 2;
                        raw += static_cast<float>(static_cast<int>(rng_uniform(rng_state) * bonus_max));
                    }
                    bool apply_kb = false;
                    float hp_lost = 0.0f;
                    if (apply_hurt_server(victim, raw, cfg, apply_kb, hp_lost)) {
                        s_evt.damage_dealt += hp_lost;
                        v_evt.damage_taken += hp_lost;
                        s_evt.flags |= mc::FLAG_LANDED_HIT;
                        if (arrow_crit) s_evt.flags |= mc::FLAG_WAS_CRIT;
                        if (victim.health <= 0.0f) {
                            s_evt.flags |= mc::FLAG_KILLED_OPPONENT;
                            v_evt.flags |= mc::FLAG_DIED;
                        }
                        if (apply_kb) {
                            apply_knockback(victim, static_cast<real_t>(mc::BASE_KNOCKBACK_STRENGTH),
                                            -pr.vx, -pr.vz, cfg, rng_state);
                        }
                    } else {
                        s_evt.flags |= mc::FLAG_BLOCKED_IFRAMES;
                    }
                }
            } else if (pr.kind == mc::PROJ_WIND_CHARGE) {
                detonate_wind_charge(ix, iy, iz, p0, p1, evt0, evt1);
            } else if (pr.kind == mc::PROJ_ENDER_PEARL) {
                detonate_ender_pearl(pr.owner, ix, iy, iz, p0, p1, cfg);
            } else {
                detonate_splash_potion(pr, ix, iy, iz, p0, p1, evt0, evt1);
            }
            pr.kind = mc::PROJ_NONE;
            continue;
        }

        // 2. Advance position and check open sky / floor / wall impact
        const real_t nx = pr.x + pr.vx;
        const real_t ny = pr.y + pr.vy;
        const real_t nz = pr.z + pr.vz;

        // Open sky above arena: projectiles despawn cleanly instead of detonating on an invisible roof
        if (ny >= hh) {
            pr.kind = mc::PROJ_NONE;
            continue;
        }

        const bool hit_floor = (ny <= real_t(0));
        const bool hit_wall  = (nx <= -hx) || (nx >= hx) || (nz <= -hz) || (nz >= hz);
        if (hit_floor || hit_wall) {
            // Compute exact segment intersection fraction t in [0, 1] with floor/walls
            real_t t_imp = real_t(1.0);
            if (hit_floor && pr.vy < real_t(-1e-6)) {
                t_imp = min_r(t_imp, clamp_r((real_t(0) - pr.y) / pr.vy, real_t(0), real_t(1)));
            }
            if (nx <= -hx && pr.vx < real_t(-1e-6)) {
                t_imp = min_r(t_imp, clamp_r((-hx - pr.x) / pr.vx, real_t(0), real_t(1)));
            } else if (nx >= hx && pr.vx > real_t(1e-6)) {
                t_imp = min_r(t_imp, clamp_r((hx - pr.x) / pr.vx, real_t(0), real_t(1)));
            }
            if (nz <= -hz && pr.vz < real_t(-1e-6)) {
                t_imp = min_r(t_imp, clamp_r((-hz - pr.z) / pr.vz, real_t(0), real_t(1)));
            } else if (nz >= hz && pr.vz > real_t(1e-6)) {
                t_imp = min_r(t_imp, clamp_r((hz - pr.z) / pr.vz, real_t(0), real_t(1)));
            }
            real_t cx = clamp_r(pr.x + pr.vx * t_imp, -hx, hx);
            real_t cy = clamp_r(pr.y + pr.vy * t_imp, real_t(0), hh);
            real_t cz = clamp_r(pr.z + pr.vz * t_imp, -hz, hz);
            if (pr.kind == mc::PROJ_WIND_CHARGE) {
                // Exact AbstractWindCharge.onHitBlock: explode at hitLocation + normal * 0.25
                if (hit_floor && cy <= real_t(0.05)) cy += real_t(0.25);
                detonate_wind_charge(cx, cy, cz, p0, p1, evt0, evt1);
            } else if (pr.kind == mc::PROJ_ENDER_PEARL) {
                detonate_ender_pearl(pr.owner, cx, cy, cz, p0, p1, cfg);
            } else if (pr.kind != mc::PROJ_ARROW) {
                detonate_splash_potion(pr, cx, cy, cz, p0, p1, evt0, evt1);
            }
            pr.kind = mc::PROJ_NONE;
            continue;
        }

        pr.x = nx;
        pr.y = ny;
        pr.z = nz;

        // Exact MC Projectile.checkLeftOwner: mark left_owner once projectile exits owner's AABB
        if (!left_owner) {
            const AABB obox = player_aabb(*players[pr.owner]);
            const real_t m = real_t(0.15);
            const bool inside = (pr.x >= obox.min_x - m && pr.x <= obox.max_x + m &&
                                 pr.y >= obox.min_y - m && pr.y <= obox.max_y + m &&
                                 pr.z >= obox.min_z - m && pr.z <= obox.max_z + m);
            if (!inside) {
                pr.is_crit |= 2;
            }
        }
        real_t drag = static_cast<real_t>(mc::POTION_AIR_DRAG);
        real_t grav = static_cast<real_t>(mc::POTION_GRAVITY);
        if (pr.kind == mc::PROJ_ARROW) {
            drag = static_cast<real_t>(mc::ARROW_AIR_DRAG);
            grav = static_cast<real_t>(mc::ARROW_GRAVITY);
        } else if (pr.kind == mc::PROJ_WIND_CHARGE) {
            drag = real_t(1.0);
            grav = real_t(0.0);
        } else if (pr.kind == mc::PROJ_ENDER_PEARL) {
            drag = static_cast<real_t>(mc::PEARL_AIR_DRAG);
            grav = static_cast<real_t>(mc::PEARL_GRAVITY);
        }
        pr.vx *= drag;
        pr.vy  = pr.vy * drag - grav;
        pr.vz *= drag;
    }
}

} // namespace mcsim
