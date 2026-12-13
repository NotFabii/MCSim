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

// Active mainhand weapon base damage & attack speed (including Strength II)
MCSIM_HD void get_active_weapon_stats(const PlayerState& p,
                                      const SimConfig& cfg,
                                      float& out_damage,
                                      float& out_speed,
                                      bool& out_is_axe) {
    out_is_axe = false;
    if (cfg.kit_id == mc::KIT_SWORD || p.selected_slot == 0) {
        out_damage = cfg.weapon_damage;
        out_speed  = cfg.weapon_attack_speed;
    } else if (cfg.kit_id == mc::KIT_AXE && p.selected_slot == 1) {
        out_damage = mc::DIAMOND_AXE_DAMAGE;
        out_speed  = mc::DIAMOND_AXE_ATTACK_SPEED;
        out_is_axe = true;
    } else {
        out_damage = mc::FIST_DAMAGE;
        out_speed  = mc::FIST_ATTACK_SPEED;
    }
    if (p.strength_ticks > 0) {
        out_damage += mc::STRENGTH_II_DAMAGE_BONUS;
    }
}

// Player.getCurrentItemAttackStrengthDelay() & Player.getAttackStrengthScale(0.5f)
MCSIM_HD float get_attack_strength_scale(int32_t attack_ticker, float attack_speed, float adjust_ticks) {
    const float delay = 20.0f / attack_speed;
    return clamp_f((static_cast<float>(attack_ticker) + adjust_ticks) / delay, 0.0f, 1.0f);
}

// CombatRules.getDamageAfterAbsorb + CombatRules.getDamageAfterMagicAbsorb
MCSIM_HD float compute_damage_after_armor_and_prot(float raw_damage, const SimConfig& cfg) {
    const float f = mc::ARMOR_TOUGHNESS_BASE + cfg.armor_toughness / mc::ARMOR_TOUGHNESS_DIV;
    const float g = clamp_f(cfg.armor_points - raw_damage / f,
                            cfg.armor_points * mc::ARMOR_MIN_RATIO,
                            mc::ARMOR_MAX_EFFECTIVE);
    float dmg = raw_damage * (1.0f - g / mc::ARMOR_PROTECTION_DIV);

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

// Shared hurtServer core (i-frames + armor/prot damage)
MCSIM_HD bool apply_hurt_server(PlayerState& target,
                                float raw_damage,
                                const SimConfig& cfg,
                                bool& out_apply_default_kb,
                                float& out_actual_hp_lost) {
    out_apply_default_kb = false;
    out_actual_hp_lost = 0.0f;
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

    const float final_dmg = compute_damage_after_armor_and_prot(damage_to_apply_raw, cfg);
    const float prev_hp = target.health;
    target.health = max_f(0.0f, target.health - final_dmg);
    out_actual_hp_lost = prev_hp - target.health;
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
MCSIM_HD void resolve_attack(PlayerState& attacker,
                             PlayerState& target,
                             const PlayerAction& act,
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

    float base_dmg = 0.0f;
    float atk_spd  = 1.6f;
    bool is_axe    = false;
    get_active_weapon_stats(attacker, cfg, base_dmg, atk_spd, is_axe);

    // 1. Attack strength scale (Player.getAttackStrengthScale(0.5f))
    const float scale = get_attack_strength_scale(attacker.attack_ticker, atk_spd, mc::ATTACK_STRENGTH_OFFSET);
    float raw_damage = base_dmg * (mc::ATTACK_BASE_SCALE_MIN + scale * scale * mc::ATTACK_BASE_SCALE_RANGE);

    attacker.attack_ticker = 0;
    if (raw_damage <= 0.0f) return;

    const bool full_strength = (scale > mc::FULL_STRENGTH_THRESHOLD);
    const bool is_sprint_kb  = (attacker.is_sprinting != 0) && full_strength;
    const bool is_crit       = full_strength &&
                               (attacker.fall_distance > 0.0f) &&
                               (!attacker.on_ground) &&
                               (!attacker.is_sprinting);
    if (is_crit) {
        raw_damage *= mc::CRIT_DAMAGE_MULTIPLIER;
    }

    // 2. Shield blocking & Axe 5-second shield disable (BlocksAttacks)
    if (is_shield_blocking_from(target, attacker.x, attacker.z, cfg)) {
        attacker_evt.flags |= mc::FLAG_BLOCKED_IFRAMES;
        target_evt.flags   |= mc::FLAG_SPECIAL_EVENT;
        if (is_axe) {
            target.shield_cooldown = mc::SHIELD_DISABLE_TICKS;
            target.use_kind        = mc::USE_NONE;
            target.use_ticks       = 0;
            attacker_evt.flags    |= mc::FLAG_SPECIAL_EVENT;
        }
        // Vanilla slight knockback recoil on melee attacker when blocked by shield
        apply_knockback(attacker, real_t(0.25), target.x - attacker.x, target.z - attacker.z, cfg, rng_state);
        return;
    }

    // 3. LivingEntity.hurtServer
    bool apply_default_kb = false;
    float actual_hp_lost = 0.0f;
    if (!apply_hurt_server(target, raw_damage, cfg, apply_default_kb, actual_hp_lost)) {
        attacker_evt.flags |= mc::FLAG_BLOCKED_IFRAMES;
        return;
    }

    attacker_evt.damage_dealt += actual_hp_lost;
    target_evt.damage_taken   += actual_hp_lost;
    attacker_evt.flags |= mc::FLAG_LANDED_HIT;
    if (is_crit)      attacker_evt.flags |= mc::FLAG_WAS_CRIT;
    if (is_sprint_kb) attacker_evt.flags |= mc::FLAG_WAS_SPRINT_KB;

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
    pr.vx      = dx * static_cast<real_t>(speed) + shooter.vx * real_t(0.5);
    pr.vy      = dy * static_cast<real_t>(speed) + (shooter.on_ground ? real_t(0) : shooter.vy * real_t(0.5));
    pr.vz      = dz * static_cast<real_t>(speed) + shooter.vz * real_t(0.5);
    pr.owner   = owner_id;
    pr.kind    = kind;
    pr.is_crit = is_crit;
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

    const int max_slot = (cfg.kit_id == mc::KIT_AXE) ? 3 : 4;
    if (act.item_slot >= 0 && act.item_slot <= max_slot && static_cast<uint8_t>(act.item_slot) != p.selected_slot) {
        p.selected_slot = static_cast<uint8_t>(act.item_slot);
        p.attack_ticker = 0; // Vanilla resets attack strength on mainhand swap
        p.use_kind = mc::USE_NONE;
        p.use_ticks = 0;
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
    }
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

        // 1. Check swept hit against players (skip shooter for first 2 ticks)
        int hit_player = -1;
        real_t best_t = speed;
        for (int i = 0; i < 2; ++i) {
            if (i == static_cast<int>(pr.owner) && pr.age <= 2) continue;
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
                    if (pr.is_crit) {
                        const int bonus_max = static_cast<int>(raw * 0.5f) + 2;
                        raw += static_cast<float>(static_cast<int>(rng_uniform(rng_state) * bonus_max));
                    }
                    bool apply_kb = false;
                    float hp_lost = 0.0f;
                    if (apply_hurt_server(victim, raw, cfg, apply_kb, hp_lost)) {
                        s_evt.damage_dealt += hp_lost;
                        v_evt.damage_taken += hp_lost;
                        s_evt.flags |= mc::FLAG_LANDED_HIT;
                        if (pr.is_crit) s_evt.flags |= mc::FLAG_WAS_CRIT;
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
            } else {
                detonate_splash_potion(pr, ix, iy, iz, p0, p1, evt0, evt1);
            }
            pr.kind = mc::PROJ_NONE;
            continue;
        }

        // 2. Advance position and check floor / wall impact
        const real_t nx = pr.x + pr.vx;
        const real_t ny = pr.y + pr.vy;
        const real_t nz = pr.z + pr.vz;

        const bool hit_world = (ny <= real_t(0)) || (ny >= hh) ||
                               (nx <= -hx) || (nx >= hx) ||
                               (nz <= -hz) || (nz >= hz);
        if (hit_world) {
            if (pr.kind != mc::PROJ_ARROW) {
                const real_t cx = clamp_r(nx, -hx, hx);
                const real_t cy = clamp_r(ny, real_t(0), hh);
                const real_t cz = clamp_r(nz, -hz, hz);
                detonate_splash_potion(pr, cx, cy, cz, p0, p1, evt0, evt1);
            }
            pr.kind = mc::PROJ_NONE;
            continue;
        }

        pr.x = nx;
        pr.y = ny;
        pr.z = nz;
        const real_t drag = static_cast<real_t>((pr.kind == mc::PROJ_ARROW) ? mc::ARROW_AIR_DRAG : mc::POTION_AIR_DRAG);
        const real_t grav = static_cast<real_t>((pr.kind == mc::PROJ_ARROW) ? mc::ARROW_GRAVITY  : mc::POTION_GRAVITY);
        pr.vx *= drag;
        pr.vy  = pr.vy * drag - grav;
        pr.vz *= drag;
    }
}

} // namespace mcsim
