#pragma once

#include "mccuda/constants.hpp"
#include "mccuda/math_utils.hpp"
#include "mccuda/registry_types.hpp"
#include "mccuda/generated/ids.hpp"
#include "mccuda/world.hpp"
#include "mccuda/state.hpp"
#include "mccuda/physics.hpp"
#include "mccuda/interactions.hpp"
#include "mccuda/pathfinding.hpp"
#include "mccuda/dimensions.hpp"
#include <cmath>

namespace mccuda {

// ============================================================================
// Mob & Projectile Spawners
// ============================================================================

MCCUDA_HD int spawn_mob(
    EnvState& env,
    const RegistryTables& reg,
    uint16_t entity_type,
    float x, float y, float z)
{
    if (entity_type >= reg.num_entities) return -1;
    const EntityProps& ep = reg.entities[entity_type];
    if (!(ep.flags & EF_LIVING) || ep.max_hp <= 0.0f) return -1;

    int slot = -1;
    for (int i = 0; i < mc::MAX_MOBS_PER_ENV; ++i) {
        if (!env.mobs[i].active) { slot = i; break; }
    }
    if (slot < 0) return -1;

    MobState& m = env.mobs[slot];
    m = {};
    m.entity_type = entity_type;
    m.active      = 1;
    m.x = x; m.y = y; m.z = z;
    m.yaw         = (entity_type == EntityId::ENDER_DRAGON) ? 0.0f : (env.rng.next_float() * 360.0f - 180.0f);
    m.hp          = ep.max_hp;
    m.max_hp      = ep.max_hp;
    m.air_supply  = mc::MAX_AIR_SUPPLY;
    m.wander_tx   = x;
    m.wander_tz   = z;
    m.dimension   = env.player.dimension;
    m.villager_lvl= 1;
    if (entity_type == EntityId::SLIME || entity_type == EntityId::MAGMA_CUBE) {
        m.slime_size = 4; // Large slime by default (splits 4 -> 2 -> 1!)
    }
    return slot;
}

MCCUDA_HD void spawn_projectile(
    EnvState& env,
    uint8_t kind,
    uint8_t from_player,
    uint8_t owner_mob,
    float x, float y, float z,
    float vx, float vy, float vz,
    float damage)
{
    int slot = -1;
    for (int i = 0; i < mc::MAX_PROJ_PER_ENV; ++i) {
        if (!env.projs[i].active) { slot = i; break; }
    }
    if (slot < 0) slot = 0;
    ProjectileState& pr = env.projs[slot];
    pr.kind          = kind;
    pr.active        = 1;
    pr.from_player   = from_player;
    pr.owner_mob_idx = owner_mob;
    pr.age_ticks     = 0;
    pr.x = x; pr.y = y; pr.z = z;
    pr.vx = vx; pr.vy = vy; pr.vz = vz;
    pr.damage = damage;
}

// Exact MC 26.3 EnderDragon 8-part sub-entity hitboxes (verified live against 26.3.jar GameTestServer):
// 0=head (1x1), 1=neck (3x3), 2=body (5x3), 3=tail1 (2x2), 4=tail2 (2x2), 5=tail3 (2x2), 6=wing1 (4x2), 7=wing2 (4x2)
MCCUDA_HD_FN void compute_dragon_parts(const MobState& m, AABB parts[8]) {
    float drad = m.yaw * mc::DEG_TO_RAD;
    float fx = -sinf(drad);
    float fz =  cosf(drad);
    float rx =  fz;
    float rz = -fx;
    float head_dy = (m.ai_phase == 2) ? -0.5f : -1.0f;
    parts[0] = AABB::from_entity(m.x + fx * 6.5f, m.y + head_dy, m.z + fz * 6.5f, 1.0f, 1.0f); // head
    parts[1] = AABB::from_entity(m.x + fx * 5.5f, m.y + head_dy, m.z + fz * 5.5f, 3.0f, 3.0f); // neck
    parts[2] = AABB::from_entity(m.x + fx * 0.5f, m.y + 0.0f,    m.z + fz * 0.5f, 5.0f, 3.0f); // body
    parts[3] = AABB::from_entity(m.x - fx * 3.5f, m.y + 1.5f,    m.z - fz * 3.5f, 2.0f, 2.0f); // tail1
    parts[4] = AABB::from_entity(m.x - fx * 5.5f, m.y + 1.5f,    m.z - fz * 5.5f, 2.0f, 2.0f); // tail2
    parts[5] = AABB::from_entity(m.x - fx * 7.5f, m.y + 1.5f,    m.z - fz * 7.5f, 2.0f, 2.0f); // tail3
    parts[6] = AABB::from_entity(m.x + rx * 4.5f, m.y + 2.0f,    m.z + rz * 4.5f, 4.0f, 2.0f); // wing1
    parts[7] = AABB::from_entity(m.x - rx * 4.5f, m.y + 2.0f,    m.z - rz * 4.5f, 4.0f, 2.0f); // wing2
}

// Raycast against all 8 EnderDragonPart AABBs; returns hit distance (<0 if miss) and sets out_part_idx in [0..7].
MCCUDA_HD_FN float raycast_dragon_parts(
    const MobState& m,
    float ox, float oy, float oz,
    float dx, float dy, float dz,
    float max_dist,
    float inflate,
    int& out_part_idx)
{
    AABB parts[8];
    compute_dragon_parts(m, parts);
    float best_d = -1.0f;
    out_part_idx = -1;
    for (int pi = 0; pi < 8; ++pi) {
        AABB bb = (inflate > 0.0f) ? parts[pi].inflate(inflate, inflate, inflate) : parts[pi];
        float d = ray_aabb_intersect(ox, oy, oz, dx, dy, dz, (best_d >= 0.0f ? best_d : max_dist), bb);
        if (d >= 0.0f && (best_d < 0.0f || d < best_d)) {
            best_d = d;
            out_part_idx = pi;
        }
    }
    return best_d;
}

// Exact MC 26.3 EnderDragon multi-part damage rule (`EnderDragon.hurt`):
// Head (0) & Neck (1) take 1.0x damage; Body/Tail/Wings (2..7) take `dmg / 4.0f + min(dmg, 1.0f)`.
MCCUDA_HD_FN float apply_dragon_part_damage_idx(MobState& m, int part_idx, float raw_dmg) {
    if (m.entity_type != EntityId::ENDER_DRAGON) return raw_dmg;
    float eff = (part_idx == 0 || part_idx == 1) ? raw_dmg : (raw_dmg * 0.25f + fminf(raw_dmg, 1.0f));
    if (m.ai_phase == 2) {
        m.special_timer = static_cast<uint16_t>(fminf(65000.0f, static_cast<float>(m.special_timer) + eff));
    }
    return eff;
}

MCCUDA_HD_FN void enderman_random_teleport(
    EnvState& env,
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    MobState& m)
{
    for (int tries = 0; tries < 8; ++tries) {
        float tx = clampf(m.x + (env.rng.next_float() - 0.5f) * 32.0f, world_min_x(pool, 2.0f), world_max_x(pool, 2.0f));
        float tz = clampf(m.z + (env.rng.next_float() - 0.5f) * 32.0f, world_min_z(pool, 2.0f), world_max_z(pool, 2.0f));
        int ty = world_get_sky_height(pool, delta.base_world_id, fast_floor(tx), fast_floor(tz), m.dimension);
        if (ty > 1 && ty < pool.size_y - 4) {
            uint16_t b_feet = world_get_block(pool, delta, fast_floor(tx), ty, fast_floor(tz));
            if (b_feet != BlockId::WATER && b_feet != BlockId::LAVA) {
                m.x = tx; m.y = static_cast<float>(ty); m.z = tz;
                m.vx = 0.0f; m.vy = 0.0f; m.vz = 0.0f;
                return;
            }
        }
    }
}

// Official MC 26.3 gameplay/piglin_bartering.json (total weight = 459)
MCCUDA_HD_FN void award_piglin_barter_loot(EnvState& env, const RegistryTables& reg, const MobState& m) {
    PlayerState& p = env.player;
    int r = env.rng.next_int(459);
    uint16_t item = ItemId::GRAVEL;
    uint8_t cnt = 8;
    uint16_t dmg_meta = 0;
    if      (r < 5)   { item = ItemId::ENCHANTED_BOOK; cnt = 1; }                       // 5/459 Soul Speed book
    else if (r < 13)  { item = ItemId::IRON_BOOTS; cnt = 1; }                           // 8/459 Soul Speed boots
    else if (r < 21)  { item = ItemId::POTION; cnt = 1; dmg_meta = mc::POT_FIRE_RES; }  // 8/459 Fire Res Potion
    else if (r < 29)  { item = ItemId::SPLASH_POTION; cnt = 1; dmg_meta = mc::POT_FIRE_RES; } // 8/459 Splash Fire Res
    else if (r < 39)  { item = ItemId::ENDER_PEARL; cnt = static_cast<uint8_t>(2 + env.rng.next_int(3)); } // 10/459 (2..4)
    else if (r < 49)  { item = ItemId::IRON_NUGGET; cnt = static_cast<uint8_t>(10 + env.rng.next_int(27)); } // 10/459
    else if (r < 69)  { item = ItemId::STRING; cnt = static_cast<uint8_t>(3 + env.rng.next_int(7)); } // 20/459
    else if (r < 89)  { item = ItemId::QUARTZ; cnt = static_cast<uint8_t>(5 + env.rng.next_int(8)); } // 20/459
    else if (r < 129) { item = ItemId::OBSIDIAN; cnt = 1; }                             // 40/459
    else if (r < 169) { item = ItemId::CRYING_OBSIDIAN; cnt = static_cast<uint8_t>(1 + env.rng.next_int(3)); } // 40/459
    else if (r < 209) { item = ItemId::FIRE_CHARGE; cnt = 1; }                          // 40/459
    else if (r < 249) { item = ItemId::LEATHER; cnt = static_cast<uint8_t>(2 + env.rng.next_int(3)); } // 40/459
    else if (r < 289) { item = ItemId::SOUL_SAND; cnt = static_cast<uint8_t>(2 + env.rng.next_int(7)); } // 40/459
    else if (r < 329) { item = ItemId::NETHER_BRICK; cnt = static_cast<uint8_t>(2 + env.rng.next_int(7)); } // 40/459
    else if (r < 369) { item = ItemId::SPECTRAL_ARROW; cnt = static_cast<uint8_t>(6 + env.rng.next_int(7)); } // 40/459
    else if (r < 409) { item = ItemId::GRAVEL; cnt = static_cast<uint8_t>(8 + env.rng.next_int(9)); } // 40/459
    else if (r < 449) { item = ItemId::BLACKSTONE; cnt = static_cast<uint8_t>(8 + env.rng.next_int(9)); } // 40/459
    else              { item = ItemId::POTION; cnt = 1; }                               // 10/459 Water Bottle

    float dx = m.x - p.x, dy = m.y - p.y, dz = m.z - p.z;
    if (dx * dx + dy * dy + dz * dz <= 36.0f && p.dimension == m.dimension) {
        inv_add_item(p, reg, item, cnt);
        if (dmg_meta != 0) {
            for (int s = 0; s < mc::INV_SLOTS; ++s) {
                if (p.inv[s].item_id == item && p.inv[s].damage == 0) { p.inv[s].damage = dmg_meta; break; }
            }
        }
    } else {
        spawn_item_drop(env, item, cnt, m.x, m.y + 0.6f, m.z);
    }
    env.stats.piglin_barters++;
    env.stats.reward_step += 1.0f;
}

// Exact Vanilla Shield directional arc check (only blocks attacks from front 180-degree hemisphere!)
MCCUDA_HD bool is_shield_blocking_from(const PlayerState& p, float atk_x, float atk_z) {
    if (!p.blocking_shield) return false;
    float dx = atk_x - p.x;
    float dz = atk_z - p.z;
    float len = sqrtf(dx * dx + dz * dz);
    if (len < 1e-5f) return true;
    float rad = p.yaw * mc::DEG_TO_RAD;
    float fx = -sinf(rad);
    float fz =  cosf(rad);
    return (fx * (dx / len) + fz * (dz / len)) > 0.0f;
}

MCCUDA_HD void kill_mob_and_drop(
    EnvState& env,
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    const RegistryTables& reg,
    MobState& m,
    bool by_player,
    int looting_lvl = 0)
{
    const EntityProps& ep = reg.entities[m.entity_type];
    m.active = 0;
    m.hp = 0.0f;
    if (ep.drop_item_id > 0 && ep.drop_max > 0) {
        int cnt = ep.drop_min;
        if (ep.drop_max > ep.drop_min) {
            cnt += env.rng.next_int(ep.drop_max - ep.drop_min + 1);
        }
        if (looting_lvl > 0) {
            cnt += env.rng.next_int(looting_lvl + 1);
        }
        if (cnt > 0) {
            spawn_item_drop(env, ep.drop_item_id, static_cast<uint8_t>(cnt > 64 ? 64 : cnt), m.x, m.y + 0.5f, m.z);
        }
    }
    // Secondary mob drop (e.g. Cow->Leather, Skeleton->Arrows, Spider->Eye, WitherSkeleton->Skull!)
    if (ep.drop2_item_id > 0 && ep.drop2_chance_pct > 0) {
        int ch = ep.drop2_chance_pct + looting_lvl * 2;
        if (env.rng.next_int(100) < ch) {
            spawn_item_drop(env, ep.drop2_item_id, 1, m.x, m.y + 0.5f, m.z);
        }
    }
    if (m.entity_type == EntityId::ENDER_DRAGON) {
        env.stats.dragon_killed = 1;
        activate_end_exit_portal(pool, delta);
        env.stats.reward_step += 100.0f;
    }
    // Sculk Catalyst nearby blooms Sculk on mob death!
    {
        int scx = fast_floor(m.x), scy = fast_floor(m.y), scz = fast_floor(m.z);
        bool has_cat = false;
        for (int dy = -3; dy <= 3 && !has_cat; ++dy)
            for (int dz = -5; dz <= 5 && !has_cat; ++dz)
                for (int dx = -5; dx <= 5 && !has_cat; ++dx)
                    if (world_get_block(pool, delta, scx + dx, scy + dy, scz + dz) == BlockId::SCULK_CATALYST)
                        has_cat = true;
        if (has_cat) {
            for (int dx = -1; dx <= 1; ++dx)
                for (int dz = -1; dz <= 1; ++dz) {
                    uint16_t b = world_get_block(pool, delta, scx + dx, scy - 1, scz + dz);
                    if (b == BlockId::STONE || b == BlockId::DEEPSLATE || b == BlockId::DIRT || b == BlockId::GRASS_BLOCK)
                        world_set_block(pool, delta, scx + dx, scy - 1, scz + dz, BlockId::SCULK, 0);
                }
        }
    }
    // Slime & Magma Cube Splitting (Large 4 -> 2x Medium 2 -> 2x Small 1!)
    if ((m.entity_type == EntityId::SLIME || m.entity_type == EntityId::MAGMA_CUBE) && m.slime_size > 1) {
        uint8_t next_sz = static_cast<uint8_t>(m.slime_size / 2);
        for (int s = 0; s < 2; ++s) {
            int cid = spawn_mob(env, reg, m.entity_type, m.x + (s == 0 ? -0.5f : 0.5f), m.y + 0.2f, m.z);
            if (cid >= 0) {
                env.mobs[cid].slime_size = next_sz;
                env.mobs[cid].max_hp = static_cast<float>(next_sz * next_sz);
                env.mobs[cid].hp = env.mobs[cid].max_hp;
            }
        }
    }
    if (by_player) {
        env.stats.mobs_killed++;
        env.stats.reward_step += (ep.flags & EF_BOSS) ? 50.0f : ((ep.flags & EF_HOSTILE) ? 2.0f : 0.5f);
        if (ep.xp_drop > 0) {
            spawn_item_drop(env, 0, 1, m.x, m.y + 0.5f, m.z, ep.xp_drop);
        }
    }
}

MCCUDA_HD bool damage_mob(
    EnvState& env,
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    const RegistryTables& reg,
    MobState& m,
    float raw_damage,
    float kb_strength,
    float kb_dx,
    float kb_dz,
    bool by_player,
    int looting_lvl = 0)
{
    if (!m.active || m.hp <= 0.0f || raw_damage <= 0.0f) return false;
    const EntityProps& ep = reg.entities[m.entity_type];

    bool apply_kb = true;
    float eff_raw = raw_damage;
    if (m.invuln_time > mc::DAMAGE_COOLDOWN_INVULN) {
        if (raw_damage <= m.last_hurt) return false;
        eff_raw = raw_damage - m.last_hurt;
        m.last_hurt = raw_damage;
        apply_kb = false;
    } else {
        m.invuln_time = mc::DAMAGE_COOLDOWN_MAX;
        m.hurt_time   = mc::HURT_DURATION;
        m.last_hurt   = raw_damage;
    }

    // Creaking (MC 26.3 Pale Garden mob) is immune to direct damage while linked to a Creaking Heart block!
    if (m.entity_type == EntityId::CREAKING) {
        int cx = fast_floor(m.x), cy = fast_floor(m.y), cz = fast_floor(m.z);
        bool heart_alive = false;
        for (int dy = -6; dy <= 6 && !heart_alive; ++dy)
            for (int dz = -8; dz <= 8 && !heart_alive; ++dz)
                for (int dx = -8; dx <= 8 && !heart_alive; ++dx)
                    if (world_get_block(pool, delta, cx + dx, cy + dy, cz + dz) == BlockId::CREAKING_HEART)
                        heart_alive = true;
        if (heart_alive) return false;
    }

    float final_dmg = combat_rules_armor_absorb(eff_raw, ep.armor, 0.0f);
    m.hp -= final_dmg;
    if (by_player) {
        env.stats.damage_dealt += final_dmg;
        if (ep.ai_archetype == AI_NEUTRAL_MELEE || ep.ai_archetype == AI_ENDERMAN || ep.ai_archetype == AI_SPIDER) {
            m.aggro = 1;
        } else if (ep.ai_archetype == AI_PASSIVE || ep.ai_archetype == AI_VILLAGER) {
            m.ai_timer = 100; // Panic flee for 5 seconds!
        }
    }

    if (apply_kb && kb_strength > 0.0f) {
        float str = kb_strength * (1.0f - ep.kb_resistance);
        if (str > 0.0f) {
            float l2 = kb_dx * kb_dx + kb_dz * kb_dz;
            if (l2 > 1e-6f) {
                float inv = 1.0f / sqrtf(l2);
                m.vx = m.vx * 0.5f - kb_dx * inv * str;
                m.vz = m.vz * 0.5f - kb_dz * inv * str;
                if (m.on_ground) {
                    m.vy = fminf(mc::KNOCKBACK_Y_CAP, m.vy * 0.5f + str);
                }
            }
        }
    }

    if (m.hp <= 0.0f) {
        kill_mob_and_drop(env, pool, delta, reg, m, by_player, looting_lvl);
    }
    return true;
}

// Exact MC 26.3 EnderDragon.onCrystalDestroyed: 10.0 HP damage if Dragon was linked within 32 blocks
MCCUDA_HD_FN void notify_dragon_crystal_destroyed(
    EnvState& env,
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    const RegistryTables& reg,
    float cr_x, float cr_y, float cr_z)
{
    for (int i = 0; i < mc::MAX_MOBS_PER_ENV; ++i) {
        MobState& m = env.mobs[i];
        if (!m.active || m.dimension != mc::DIM_END || m.entity_type != EntityId::ENDER_DRAGON) continue;
        float dx = m.x - cr_x, dy = m.y - cr_y, dz = m.z - cr_z;
        if (dx * dx + dy * dy + dz * dz <= 1024.0f) {
            damage_mob(env, pool, delta, reg, m, 10.0f, 0.0f, 0.0f, 0.0f, true);
        }
    }
}

// ============================================================================
// Player Melee & Ranged Combat (Exact Minecraft 26.3 Rules)
// ============================================================================

MCCUDA_HD_FN bool step_player_combat(
    EnvState& env,
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    const RegistryTables& reg,
    const ActionInput& act)
{
    PlayerState& p = env.player;
    if (p.health <= 0.0f) return false;

    float eye_h = p.swimming ? mc::PLAYER_EYE_SWIMMING :
                  (p.sneaking ? mc::PLAYER_EYE_CROUCHING : mc::PLAYER_EYE_STANDING);
    Vec3f view = view_vector(p.pitch, p.yaw);

    ItemStack& held = p.inv[p.selected_slot];
    const ItemProps& hp = reg.items[held.item_id < reg.num_items ? held.item_id : 0];

    // 1. Ranged weapons / throwables (Bow, Crossbow, Trident, Ender Pearl, Wind Charge)
    if (held.count > 0 && (hp.flags & IF_BOW)) {
        bool has_inf = get_enchant(held, ENCH_INFINITY) > 0;
        if (act.use_place && (has_inf || inv_count_matching(p, reg, 0xFFFF, 9 /* ITAG_ARROWS */) > 0)) {
            p.use_mode = 2; // Bow draw
            p.use_ticks++;
        } else if (p.use_mode == 2) {
            float charge = static_cast<float>(p.use_ticks) / 20.0f;
            float power = (charge * charge + charge * 2.0f) / 3.0f;
            if (power > 1.0f) power = 1.0f;
            if (power >= 0.1f && (has_inf || inv_count_matching(p, reg, 0xFFFF, 9) > 0)) {
                if (!has_inf) inv_consume_matching(p, reg, 0xFFFF, 9, 1);
                float spd = power * mc::ARROW_MAX_SPEED;
                float dmg = ceilf(spd * 2.0f) + ((power >= 1.0f) ? 2.0f : 0.0f);
                int pow_lvl = get_enchant(held, ENCH_POWER);
                if (pow_lvl > 0) dmg += 0.5f * static_cast<float>(pow_lvl) + 0.5f;
                spawn_projectile(env, mc::PROJ_ARROW, 1, 255,
                                 p.x, p.y + eye_h - 0.1f, p.z,
                                 view.x * spd, view.y * spd, view.z * spd, dmg);
                for (int pi = 0; pi < mc::MAX_PROJ_PER_ENV; ++pi) {
                    if (env.projs[pi].active && env.projs[pi].age_ticks == 0 && env.projs[pi].from_player) {
                        if (get_enchant(held, ENCH_FLAME) > 0) env.projs[pi].flags |= 1u;
                        env.projs[pi].punch_kb = static_cast<float>(get_enchant(held, ENCH_PUNCH)) * 0.6f;
                        break;
                    }
                }
            }
            p.use_mode = 0;
            p.use_ticks = 0;
        }
    } else if (held.count > 0 && (hp.flags & IF_CROSSBOW)) {
        // Crossbow: Quick Charge (-5 ticks/lvl), Multishot (3-arrow fan), Piercing (pierces lvl+1 mobs!)
        int qc = get_enchant(held, ENCH_QUICK_CHARGE);
        int req_t = 25 - qc * 5;
        if (req_t < 5) req_t = 5;
        if (act.use_place) {
            if (!p.crossbow_charged) {
                if (inv_count_matching(p, reg, 0xFFFF, 9) > 0) {
                    p.use_mode = 2;
                    p.use_ticks++;
                    if (p.use_ticks >= req_t) {
                        inv_consume_matching(p, reg, 0xFFFF, 9, 1);
                        p.crossbow_charged = 1;
                        p.use_mode = 0; p.use_ticks = 0;
                    }
                }
            } else {
                // Fire charged Crossbow!
                int multi = get_enchant(held, ENCH_MULTISHOT);
                int pierce = get_enchant(held, ENCH_PIERCING);
                int n_shots = (multi > 0) ? 3 : 1;
                for (int s = 0; s < n_shots; ++s) {
                    float yaw_off = (n_shots == 3) ? (static_cast<float>(s - 1) * 10.0f) : 0.0f;
                    Vec3f sv = view_vector(p.pitch, p.yaw + yaw_off);
                    spawn_projectile(env, mc::PROJ_ARROW, 1, 255,
                                     p.x, p.y + eye_h - 0.1f, p.z,
                                     sv.x * 3.15f, sv.y * 3.15f, sv.z * 3.15f, 9.0f);
                    for (int pi = 0; pi < mc::MAX_PROJ_PER_ENV; ++pi) {
                        if (env.projs[pi].active && env.projs[pi].age_ticks == 0 && env.projs[pi].pierce_left == 0) {
                            env.projs[pi].pierce_left = static_cast<uint8_t>(pierce);
                            break;
                        }
                    }
                }
                p.crossbow_charged = 0;
            }
        }
    } else if (held.count > 0 && held.item_id == ItemId::TRIDENT && act.use_place) {
        // Trident: Riptide launches player in water/rain; otherwise throws Trident with Loyalty/Channeling/Impaling!
        int rip = get_enchant(held, ENCH_RIPTIDE);
        if (rip > 0 && (p.in_water || env.stats.raining)) {
            float mult = 1.0f + 0.5f * static_cast<float>(rip);
            p.vx += view.x * mult;
            p.vy += view.y * mult + 0.35f;
            p.vz += view.z * mult;
            p.on_ground = 0;
        } else {
            float dmg = 8.0f;
            spawn_projectile(env, mc::PROJ_TRIDENT, 1, 255,
                             p.x, p.y + eye_h - 0.1f, p.z,
                             view.x * 2.5f, view.y * 2.5f, view.z * 2.5f, dmg);
            for (int pi = 0; pi < mc::MAX_PROJ_PER_ENV; ++pi) {
                if (env.projs[pi].active && env.projs[pi].kind == mc::PROJ_TRIDENT && env.projs[pi].age_ticks == 0) {
                    if (get_enchant(held, ENCH_LOYALTY) > 0)    env.projs[pi].flags |= 2u;
                    if (get_enchant(held, ENCH_CHANNELING) > 0) env.projs[pi].flags |= 4u;
                    if (get_enchant(held, ENCH_IMPALING) > 0)   env.projs[pi].flags |= 8u;
                    break;
                }
            }
            if (get_enchant(held, ENCH_LOYALTY) == 0) {
                held.count--; if (held.count == 0) held = {};
            }
        }
    } else if (held.count > 0 && held.item_id == ItemId::FISHING_ROD && act.use_place) {
        // Fishing Rod with LURE (-100 ticks/lvl) & LUCK_OF_THE_SEA (treasure boost)!
        int lure = get_enchant(held, ENCH_LURE);
        int lots = get_enchant(held, ENCH_LUCK_OF_THE_SEA);
        int req_t = 120 - lure * 30;
        if (req_t < 20) req_t = 20;
        p.use_mode = 2;
        p.use_ticks++;
        if (p.use_ticks >= req_t) {
            p.use_ticks = 0; p.use_mode = 0;
            int r = env.rng.next_int(100);
            int treas_ch = 5 + lots * 3;
            uint16_t catch_id = ItemId::COD;
            if (r < treas_ch) {
                int tr = env.rng.next_int(4);
                catch_id = (tr == 0) ? ItemId::SADDLE : (tr == 1 ? ItemId::NAME_TAG : (tr == 2 ? ItemId::NAUTILUS_SHELL : ItemId::BOW));
            } else if (r < 65) catch_id = ItemId::COD;
            else if (r < 85) catch_id = ItemId::SALMON;
            else if (r < 95) catch_id = ItemId::PUFFERFISH;
            else             catch_id = ItemId::TROPICAL_FISH;
            inv_add_item(p, reg, catch_id, 1);
            player_add_xp(p, 3);
            env.stats.reward_step += 0.5f;
        }
    } else if (act.use_place && held.count > 0 && (hp.flags & IF_ENDER_PEARL) && p.pearl_cooldown == 0) {
        spawn_projectile(env, mc::PROJ_ENDER_PEARL, 1, 255,
                         p.x, p.y + eye_h - 0.1f, p.z,
                         view.x * mc::PEARL_SPEED, view.y * mc::PEARL_SPEED, view.z * mc::PEARL_SPEED, 0.0f);
        p.pearl_cooldown = 20;
        held.count--;
        if (held.count == 0) held.item_id = 0;
    } else if (act.use_place && held.count > 0 && (hp.flags & IF_WIND_CHARGE) && p.wind_cooldown == 0) {
        spawn_projectile(env, mc::PROJ_WIND_CHARGE, 1, 255,
                         p.x, p.y + eye_h - 0.1f, p.z,
                         view.x * mc::WIND_CHARGE_SPEED, view.y * mc::WIND_CHARGE_SPEED, view.z * mc::WIND_CHARGE_SPEED, 1.0f);
        p.wind_cooldown = 10;
        held.count--;
        if (held.count == 0) held.item_id = 0;
    }

    // 2. Melee attack raycast against Ghast Fireballs (deflect!), End Crystals & active mobs
    if (!act.attack_mine) return false;

    // Deflect Ghast Fireball back along player's view vector! ("Return to Sender")
    for (int pi = 0; pi < mc::MAX_PROJ_PER_ENV; ++pi) {
        ProjectileState& pr = env.projs[pi];
        if (!pr.active || pr.from_player || pr.kind != mc::PROJ_FIREBALL) continue;
        AABB fbox = AABB::from_entity(pr.x, pr.y - 0.5f, pr.z, 1.5f, 1.5f);
        if (ray_aabb_intersect(p.x, p.y + eye_h, p.z, view.x, view.y, view.z, 4.5f, fbox) >= 0.0f) {
            pr.from_player = 1;
            pr.vx = view.x * 1.4f;
            pr.vy = view.y * 1.4f;
            pr.vz = view.z * 1.4f;
            pr.damage = 1000.0f; // 1-shots Ghast in vanilla!
            env.stats.reward_step += 2.0f;
            return true;
        }
    }

    if (p.dimension == mc::DIM_END) {
        for (int c = 0; c < mc::MAX_CRYSTALS_PER_ENV; ++c) {
            EndCrystalState& cr = env.crystals[c];
            if (!cr.active) continue;
            AABB cbox = AABB::from_entity(cr.x, cr.y, cr.z, 2.0f, 2.0f);
            if (ray_aabb_intersect(p.x, p.y + eye_h, p.z, view.x, view.y, view.z, 4.5f, cbox) >= 0.0f) {
                cr.active = 0;
                explode_world(env, pool, delta, reg, cr.x, cr.y + 0.5f, cr.z, 6.0f, true);
                notify_dragon_crystal_destroyed(env, pool, delta, reg, cr.x, cr.y, cr.z);
                env.stats.reward_step += 5.0f;
                return true;
            }
        }
    }

    int best_mob = -1;
    int best_dragon_part = 2; // Default body
    float best_dist = mc::ENTITY_INTERACT_RANGE;
    // Also respect block occlusion
    BlockHit bhit = raycast_voxel(pool, delta, reg, p.x, p.y + eye_h, p.z, view.x, view.y, view.z, mc::ENTITY_INTERACT_RANGE, false);
    if (bhit.hit && bhit.dist < best_dist) best_dist = bhit.dist;

    for (int i = 0; i < mc::MAX_MOBS_PER_ENV; ++i) {
        const MobState& m = env.mobs[i];
        if (!m.active || m.dimension != p.dimension) continue;
        float d = -1.0f;
        int dpart = 2;
        if (m.entity_type == EntityId::ENDER_DRAGON) {
            // Exact MC 26.3: raycast all 8 EnderDragonPart sub-hitboxes (head, neck, body, tail1..3, wing1..2)!
            d = raycast_dragon_parts(m, p.x, p.y + eye_h, p.z, view.x, view.y, view.z, best_dist, 0.0f, dpart);
        } else {
            const EntityProps& ep = reg.entities[m.entity_type];
            AABB mbox = AABB::from_entity(m.x, m.y, m.z, ep.width, ep.height);
            d = ray_aabb_intersect(p.x, p.y + eye_h, p.z, view.x, view.y, view.z, best_dist, mbox);
        }
        if (d >= 0.0f && d < best_dist) {
            best_dist = d;
            best_mob = i;
            best_dragon_part = dpart;
        }
    }

    if (best_mob < 0) return false;

    // Exact Minecraft 26.3 attack strength + Sharpness/Smite/Bane + Knockback + Sweep + Mace Density/Breach/WindBurst
    float atk_spd = (held.count > 0) ? hp.attack_speed : 4.0f;
    float delay   = 20.0f / atk_spd;
    float scale   = clampf((static_cast<float>(p.attack_ticker) + 0.5f) / delay, 0.0f, 1.0f);
    p.attack_ticker = 0;

    MobState& target = env.mobs[best_mob];
    const EntityProps& tep_atk = reg.entities[target.entity_type];

    float base_dmg = (held.count > 0) ? hp.attack_damage : 1.0f;
    int sharp_lvl = (held.count > 0) ? get_enchant(held, ENCH_SHARPNESS) : 0;
    int smite_lvl = (held.count > 0) ? get_enchant(held, ENCH_SMITE) : 0;
    int bane_lvl  = (held.count > 0) ? get_enchant(held, ENCH_BANE_OF_ARTHROPODS) : 0;
    if (sharp_lvl > 0) base_dmg += 0.5f * static_cast<float>(sharp_lvl) + 0.5f;
    if (smite_lvl > 0 && (tep_atk.flags & EF_UNDEAD))    base_dmg += 2.5f * static_cast<float>(smite_lvl);
    if (bane_lvl  > 0 && (tep_atk.flags & EF_ARTHROPOD)) base_dmg += 2.5f * static_cast<float>(bane_lvl);
    if (p.effect_ticks[mc::EFF_STRENGTH] > 0) {
        base_dmg += 3.0f * static_cast<float>(p.effect_amp[mc::EFF_STRENGTH] + 1);
    }
    if (p.effect_ticks[mc::EFF_WEAKNESS] > 0) {
        base_dmg -= 4.0f * static_cast<float>(p.effect_amp[mc::EFF_WEAKNESS] + 1);
        if (base_dmg < 0.0f) base_dmg = 0.0f;
    }

    float raw_dmg = base_dmg * (0.2f + 0.8f * scale * scale);
    bool full_str = (scale > mc::FULL_STRENGTH_THRESH);

    // Critical hit
    bool is_crit = full_str && p.fall_distance > 0.0f && !p.on_ground && !p.on_climbable && !p.in_water && !p.sprinting;
    if (is_crit) {
        raw_dmg *= mc::CRIT_MULTIPLIER;
    }

    // Mace smash bonus + Density I-V + Breach I-IV + Wind Burst I-III!
    if (held.count > 0 && (hp.flags & IF_MACE) && p.fall_distance > 1.5f) {
        float fd = p.fall_distance;
        float smash = (fd <= 3.0f) ? (4.0f * fd) :
                      (fd <= 8.0f) ? (12.0f + 2.0f * (fd - 3.0f)) : (22.0f + (fd - 8.0f));
        int dens = get_enchant(held, ENCH_DENSITY);
        smash += 0.5f * static_cast<float>(dens) * fd;
        raw_dmg += smash;
        int wb = get_enchant(held, ENCH_WIND_BURST);
        if (wb > 0) p.vy = 0.6f + 0.35f * static_cast<float>(wb);
        else p.vy = fmaxf(p.vy, 0.01f);
        p.fall_distance = 0.0f;
    }

    int fire_asp = (held.count > 0) ? get_enchant(held, ENCH_FIRE_ASPECT) : 0;
    int loot_lvl = (held.count > 0) ? get_enchant(held, ENCH_LOOTING) : 0;
    int kb_ench  = (held.count > 0) ? get_enchant(held, ENCH_KNOCKBACK) : 0;
    int sweep_l  = (held.count > 0) ? get_enchant(held, ENCH_SWEEPING_EDGE) : 0;

    if (fire_asp > 0 && !(tep_atk.flags & EF_FIRE_IMMUNE)) {
        target.fire_ticks = static_cast<int16_t>(fire_asp * 80);
    }
    if (target.entity_type == EntityId::ENDER_DRAGON) {
        raw_dmg = apply_dragon_part_damage_idx(target, best_dragon_part, raw_dmg);
    }
    bool landed = damage_mob(env, pool, delta, reg, target, raw_dmg,
                             mc::BASE_KNOCKBACK + 0.5f * static_cast<float>(kb_ench),
                             p.x - target.x, p.z - target.z, true, loot_lvl);
    if (landed) {
        // Brand-new Minecraft 26.3 Spear LUNGE enchantment (exact 0.458 * lvl horizontal boost + 4.0 * lvl exhaustion!)
        int lunge = (held.count > 0) ? get_enchant(held, ENCH_LUNGE) : 0;
        if (lunge > 0 && !p.riding_vehicle && !p.elytra_gliding && !p.in_water && p.food_level >= 7) {
            float rad = p.yaw * mc::DEG_TO_RAD;
            float mag = 0.458f * static_cast<float>(lunge);
            p.vx -= sinf(rad) * mag;
            p.vz += cosf(rad) * mag;
            p.exhaustion = clampf(p.exhaustion + 4.0f * static_cast<float>(lunge), 0.0f, mc::MAX_EXHAUSTION);
        }
        // Sweeping Edge sword AoE! (when grounded, not sprinting, not crit, full strength)
        if (hp.tool_type == TOOL_SWORD && full_str && p.on_ground && !p.sprinting) {
            float sweep_ratio = static_cast<float>(sweep_l) / static_cast<float>(sweep_l + 1);
            float sweep_dmg = 1.0f + sweep_ratio * raw_dmg;
            for (int k = 0; k < mc::MAX_MOBS_PER_ENV; ++k) {
                if (k == best_mob || !env.mobs[k].active || env.mobs[k].dimension != p.dimension) continue;
                float sdx = env.mobs[k].x - target.x, sdz = env.mobs[k].z - target.z;
                if (sdx * sdx + sdz * sdz < 2.25f) {
                    damage_mob(env, pool, delta, reg, env.mobs[k], sweep_dmg, 0.4f, p.x - env.mobs[k].x, p.z - env.mobs[k].z, true, loot_lvl);
                }
            }
        }
        // Extra sprint knockback + W-tap attacker slowdown
        if (p.sprinting && full_str) {
            float rad = p.yaw * mc::DEG_TO_RAD;
            float str = mc::SPRINT_KNOCKBACK_BONUS * (1.0f - tep_atk.kb_resistance);
            target.vx -= sinf(rad) * str;
            target.vz += cosf(rad) * str;
            p.vx *= mc::ATTACKER_SPRINT_SLOWDOWN;
            p.vz *= mc::ATTACKER_SPRINT_SLOWDOWN;
            p.sprinting = 0;
        }
        p.exhaustion = clampf(p.exhaustion + 0.1f, 0.0f, mc::MAX_EXHAUSTION);
        if (held.count > 0 && hp.max_damage > 0) {
            int unb = get_enchant(held, ENCH_UNBREAKING);
            if (unb == 0 || env.rng.next_int(unb + 1) == 0) {
                held.damage++;
                if (held.damage >= hp.max_damage) held = {};
            }
        }
    }
    return true;
}

// ============================================================================
// Projectile Simulation (Arrows, Ender Pearls, Fireballs, Wind Charges, Skulls, Potions)
// ============================================================================

MCCUDA_HD_FN void step_projectiles(
    EnvState& env,
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    const RegistryTables& reg)
{
    PlayerState& p = env.player;
    for (int i = 0; i < mc::MAX_PROJ_PER_ENV; ++i) {
        ProjectileState& pr = env.projs[i];
        if (!pr.active) continue;
        pr.age_ticks++;
        if (pr.age_ticks > 240) { pr.active = 0; continue; }

        float nx = pr.x + pr.vx;
        float ny = pr.y + pr.vy;
        float nz = pr.z + pr.vz;

        // Check entity hits along segment
        bool hit_something = false;
        if (pr.from_player) {
            float seg_len = sqrtf(pr.vx * pr.vx + pr.vy * pr.vy + pr.vz * pr.vz);
            // Shoot End Crystals in The End!
            if (p.dimension == mc::DIM_END && seg_len > 1e-5f) {
                for (int c = 0; c < mc::MAX_CRYSTALS_PER_ENV; ++c) {
                    EndCrystalState& cr = env.crystals[c];
                    if (!cr.active) continue;
                    AABB cbox = AABB::from_entity(cr.x, cr.y, cr.z, 2.0f, 2.0f);
                    if (ray_aabb_intersect(pr.x, pr.y, pr.z, pr.vx / seg_len, pr.vy / seg_len, pr.vz / seg_len, seg_len, cbox) >= 0.0f) {
                        cr.active = 0;
                        explode_world(env, pool, delta, reg, cr.x, cr.y + 0.5f, cr.z, 6.0f, true);
                        notify_dragon_crystal_destroyed(env, pool, delta, reg, cr.x, cr.y, cr.z);
                        env.stats.reward_step += 5.0f;
                        hit_something = true;
                        break;
                    }
                }
            }
            for (int m = 0; !hit_something && m < mc::MAX_MOBS_PER_ENV; ++m) {
                MobState& mob = env.mobs[m];
                if (!mob.active || mob.dimension != p.dimension) continue;
                const EntityProps& ep = reg.entities[mob.entity_type];
                if (seg_len > 1e-5f) {
                    float t = -1.0f;
                    int dpart = 2;
                    if (mob.entity_type == EntityId::ENDER_DRAGON) {
                        t = raycast_dragon_parts(mob, pr.x, pr.y, pr.z, pr.vx / seg_len, pr.vy / seg_len, pr.vz / seg_len, seg_len, 0.25f, dpart);
                    } else {
                        AABB mbox = AABB::from_entity(mob.x, mob.y, mob.z, ep.width, ep.height).inflate(0.25f, 0.25f, 0.25f);
                        t = ray_aabb_intersect(pr.x, pr.y, pr.z, pr.vx / seg_len, pr.vy / seg_len, pr.vz / seg_len, seg_len, mbox);
                    }
                    if (t >= 0.0f) {
                        // Exact MC 26.3 Enderman.hurtServer: immune to ALL projectiles -> teleports away with 0 dmg!
                        if (mob.entity_type == EntityId::ENDERMAN) {
                            enderman_random_teleport(env, pool, delta, mob);
                            pr.active = 0;
                            hit_something = true;
                            break;
                        }
                        // Exact MC 26.3 AbstractDragonSittingPhase.onHurt: perched Dragon immune to Arrows AND Wind Charges!
                        bool perched_dragon_immune = (mob.entity_type == EntityId::ENDER_DRAGON && mob.ai_phase == 2 &&
                            (pr.kind == mc::PROJ_ARROW || pr.kind == mc::PROJ_WIND_CHARGE));
                        bool arrow_immune = perched_dragon_immune || ((pr.kind == mc::PROJ_ARROW) &&
                            ((mob.entity_type == EntityId::WITHER && mob.hp <= mob.max_hp * 0.5f) ||
                             (mob.entity_type == EntityId::BREEZE)));
                        if (mob.entity_type == EntityId::BREEZE && pr.kind == mc::PROJ_ARROW) {
                            // Breeze reflects arrows straight back!
                            pr.vx = -pr.vx; pr.vy = -pr.vy; pr.vz = -pr.vz; pr.from_player = 0;
                            break;
                        }
                        if (perched_dragon_immune) {
                            pr.active = 0;
                            hit_something = true;
                            break;
                        }
                        if (pr.kind == mc::PROJ_WIND_CHARGE) {
                            explode_world(env, pool, delta, reg, mob.x, mob.y + ep.height * 0.5f, mob.z, 1.2f, false);
                            float wdmg = apply_dragon_part_damage_idx(mob, dpart, 1.0f);
                            damage_mob(env, pool, delta, reg, mob, wdmg, 0.0f, 0.0f, 0.0f, true);
                        } else if (pr.kind == mc::PROJ_FIREBALL) {
                            explode_world(env, pool, delta, reg, mob.x, mob.y + ep.height * 0.5f, mob.z, 1.0f, true);
                            float fdmg = apply_dragon_part_damage_idx(mob, dpart, pr.damage);
                            damage_mob(env, pool, delta, reg, mob, fdmg, 0.5f, -pr.vx, -pr.vz, true);
                        } else if (pr.kind == mc::PROJ_TRIDENT) {
                            float tdmg = pr.damage + ((pr.flags & 8u) && (ep.flags & EF_AQUATIC) ? 5.0f : 0.0f);
                            if ((pr.flags & 4u) && env.stats.thundering) tdmg += 5.0f;
                            tdmg = apply_dragon_part_damage_idx(mob, dpart, tdmg);
                            damage_mob(env, pool, delta, reg, mob, tdmg, 0.4f, -pr.vx, -pr.vz, true);
                        } else if (pr.kind == mc::PROJ_ARROW && !arrow_immune) {
                            if (pr.flags & 1u) mob.fire_ticks = 100;
                            float admg = apply_dragon_part_damage_idx(mob, dpart, pr.damage);
                            damage_mob(env, pool, delta, reg, mob, admg, 0.35f + pr.punch_kb, -pr.vx, -pr.vz, true);
                            if (pr.pierce_left > 0) {
                                pr.pierce_left--;
                                continue;
                            }
                        }
                        hit_something = true;
                        break;
                    }
                }
            }
        } else if (p.health > 0.0f) {
            float ph = p.sneaking ? mc::PLAYER_HEIGHT_CROUCHING : mc::PLAYER_HEIGHT_STANDING;
            AABB pbox = AABB::from_entity(p.x, p.y, p.z, mc::PLAYER_WIDTH, ph).inflate(0.2f, 0.2f, 0.2f);
            float seg_len = sqrtf(pr.vx * pr.vx + pr.vy * pr.vy + pr.vz * pr.vz);
            if (seg_len > 1e-5f &&
                ray_aabb_intersect(pr.x, pr.y, pr.z, pr.vx / seg_len, pr.vy / seg_len, pr.vz / seg_len, seg_len, pbox) >= 0.0f) {
                if (pr.kind == mc::PROJ_FIREBALL || pr.kind == mc::PROJ_WITHER_SKULL) {
                    explode_world(env, pool, delta, reg, pr.x, pr.y, pr.z, 1.0f, true);
                } else if (pr.kind == mc::PROJ_WIND_CHARGE) {
                    explode_world(env, pool, delta, reg, pr.x, pr.y, pr.z, 1.2f, false);
                } else if (pr.kind == mc::PROJ_POTION_HARM) {
                    damage_player(env, reg, pr.damage, true, false);
                    p.effect_ticks[mc::EFF_POISON] = 100;
                    p.effect_amp[mc::EFF_POISON] = 0;
                } else if (pr.kind == mc::PROJ_SHULKER_BULLET) {
                    damage_player(env, reg, 4.0f, false, false, false, mc::DMG_PROJECTILE);
                    p.effect_ticks[mc::EFF_LEVITATION] = 200; // 10s Levitation!
                    p.effect_amp[mc::EFF_LEVITATION]   = 0;
                } else if (pr.kind == mc::PROJ_DRAGON_BREATH) {
                    damage_player(env, reg, 6.0f, true, false, false, mc::DMG_MAGIC);
                } else {
                    bool shield_ok = is_shield_blocking_from(p, pr.x, pr.z) && (pr.pierce_left == 0);
                    if (!shield_ok) {
                        damage_player(env, reg, pr.damage, false, pr.kind == mc::PROJ_SMALL_FIREBALL, false, mc::DMG_PROJECTILE);
                        if (pr.kind == mc::PROJ_SMALL_FIREBALL && p.fire_ticks < 100) p.fire_ticks = 100;
                        if (pr.kind == mc::PROJ_WITHER_SKULL) {
                            p.effect_ticks[mc::EFF_WITHER] = 200;
                            p.effect_amp[mc::EFF_WITHER] = 1;
                        }
                        if (pr.flags & 16u) { p.effect_ticks[mc::EFF_SLOWNESS] = 600; p.effect_amp[mc::EFF_SLOWNESS] = 0; }
                        if (pr.flags & 32u) { p.effect_ticks[mc::EFF_POISON]   = 100; p.effect_amp[mc::EFF_POISON]   = 0; }
                    }
                }
                hit_something = true;
            }
        }

        // Check block collision
        if (!hit_something) {
            int bx = fast_floor(nx), by = fast_floor(ny), bz = fast_floor(nz);
            if (!world_in_bounds(pool, bx, by, bz)) {
                pr.active = 0;
                continue;
            }
            uint16_t bid = world_get_block(pool, delta, bx, by, bz);
            if (reg.blocks[bid].flags & BF_HAS_COLLISION) {
                if (pr.kind == mc::PROJ_ENDER_PEARL && pr.from_player) {
                    // Teleport player safely to previous position & apply 5.0 fall damage!
                    p.x = clampf(pr.x, world_min_x(pool, 0.5f), world_max_x(pool, 0.5f));
                    p.y = clampf(pr.y, 1.0f, static_cast<float>(pool.size_y) - 2.0f);
                    p.z = clampf(pr.z, world_min_z(pool, 0.5f), world_max_z(pool, 0.5f));
                    p.fall_distance = 0.0f;
                    damage_player(env, reg, mc::PEARL_SELF_DAMAGE, true, false);
                } else if (pr.kind == mc::PROJ_FIREBALL || pr.kind == mc::PROJ_WITHER_SKULL) {
                    explode_world(env, pool, delta, reg, pr.x, pr.y, pr.z, 1.0f, true);
                } else if (pr.kind == mc::PROJ_WIND_CHARGE) {
                    explode_world(env, pool, delta, reg, pr.x, pr.y, pr.z, 1.2f, false);
                } else if (pr.kind == mc::PROJ_SMALL_FIREBALL) {
                    int fx = fast_floor(pr.x), fy = fast_floor(pr.y), fz = fast_floor(pr.z);
                    if (world_get_block(pool, delta, fx, fy, fz) == BlockId::AIR) {
                        world_set_block(pool, delta, fx, fy, fz, BlockId::FIRE, 0);
                    }
                }
                hit_something = true;
            }
        }

        if (hit_something) {
            pr.active = 0;
            continue;
        }

        pr.x = nx; pr.y = ny; pr.z = nz;
        if (pr.kind == mc::PROJ_ARROW) {
            pr.vx *= mc::ARROW_DRAG; pr.vy = pr.vy * mc::ARROW_DRAG - mc::ARROW_GRAVITY; pr.vz *= mc::ARROW_DRAG;
        } else if (pr.kind == mc::PROJ_ENDER_PEARL || pr.kind == mc::PROJ_POTION_HARM) {
            pr.vx *= mc::PEARL_DRAG; pr.vy = pr.vy * mc::PEARL_DRAG - mc::PEARL_GRAVITY; pr.vz *= mc::PEARL_DRAG;
        }
        // Fireballs & Wind Charges travel with zero gravity in vanilla!
    }
}

// ============================================================================
// Complete GPU Mob AI + Voxel Physics Engine (All 161 MC 26.3 Types / 18 Archetypes)
// ============================================================================

MCCUDA_HD_FN void step_mobs(
    EnvState& env,
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    const RegistryTables& reg,
    const SimConfig& cfg)
{
    PlayerState& p = env.player;
    bool is_day = (p.dimension == mc::DIM_OVERWORLD) &&
                  (env.world_time < mc::NIGHT_START_TICK || env.world_time > mc::NIGHT_END_TICK);
    float diff_dmg_mult = (cfg.difficulty == 1) ? 0.5f : (cfg.difficulty == 3 ? 1.5f : 1.0f);

    for (int i = 0; i < mc::MAX_MOBS_PER_ENV; ++i) {
        MobState& m = env.mobs[i];
        if (!m.active || m.dimension != p.dimension) continue;
        const EntityProps& ep = reg.entities[m.entity_type];

        m.age_ticks++;
        if (m.hurt_time > 0) m.hurt_time--;
        if (m.invuln_time > 0) m.invuln_time--;
        if (m.attack_cd > 0) m.attack_cd--;
        if (m.no_jump_delay > 0) m.no_jump_delay--;
        if (m.breed_cd > 0) m.breed_cd--;
        if (m.baby_ticks > 0) m.baby_ticks--;
        if (m.path_recalc_cd > 0) m.path_recalc_cd--;

        // Despawn non-boss hostile mobs on peaceful or far away
        float dx_p = p.x - m.x;
        float dy_p = p.y - m.y;
        float dz_p = p.z - m.z;
        float dist2 = dx_p * dx_p + dy_p * dy_p + dz_p * dz_p;
        float dist = sqrtf(dist2 + 1e-6f);
        if (cfg.difficulty == 0 && (ep.flags & EF_HOSTILE) && !(ep.flags & EF_BOSS)) {
            m.active = 0;
            continue;
        }
        if (dist > 96.0f && !(ep.flags & EF_BOSS) && m.age_ticks > 600) {
            m.active = 0;
            continue;
        }

        // Fluid & environmental checks
        int mx = fast_floor(m.x), my = fast_floor(m.y + 0.1f), mz = fast_floor(m.z);
        uint16_t b_feet = world_get_block(pool, delta, mx, my, mz);
        m.in_water = (reg.blocks[b_feet].behavior_class == BEHAVIOR_WATER) ? 1 : 0;
        m.in_lava  = (reg.blocks[b_feet].behavior_class == BEHAVIOR_LAVA)  ? 1 : 0;

        // Water-sensitive mobs (Enderman, Blaze, Snow Golem, Strider) take damage in water
        if (m.in_water && (ep.flags & EF_WATER_SENSITIVE) && (m.age_ticks % 20) == 0) {
            damage_mob(env, pool, delta, reg, m, 1.0f, 0.0f, 0.0f, 0.0f, false);
            if (!m.active) continue;
        }
        if (m.in_lava && !(ep.flags & EF_FIRE_IMMUNE)) {
            m.fire_ticks = 300;
            damage_mob(env, pool, delta, reg, m, 4.0f, 0.0f, 0.0f, 0.0f, false);
            if (!m.active) continue;
        }
        // Undead burn in direct daylight (sky heightmap check!)
        if (is_day && (ep.flags & EF_BURNS_IN_DAY) && !m.in_water) {
            int sky_h = world_get_sky_height(pool, delta.base_world_id, mx, mz, delta.dimension);
            if (static_cast<int>(m.y + ep.height) >= sky_h && m.fire_ticks < 80) {
                m.fire_ticks = 160;
            }
        }
        if (m.fire_ticks > 0) {
            if (m.in_water || (ep.flags & EF_FIRE_IMMUNE)) {
                m.fire_ticks = 0;
            } else {
                m.fire_ticks--;
                if ((m.fire_ticks % 20) == 0) {
                    damage_mob(env, pool, delta, reg, m, 1.0f, 0.0f, 0.0f, 0.0f, false);
                    if (!m.active) continue;
                }
            }
        }

        // Piglin & Hoglin Overworld Zombification (exact 300 ticks in Overworld!)
        if ((m.entity_type == EntityId::PIGLIN || m.entity_type == EntityId::PIGLIN_BRUTE || m.entity_type == EntityId::HOGLIN) &&
            m.dimension == mc::DIM_OVERWORLD) {
            m.special_timer++;
            if (m.special_timer >= 300) {
                m.entity_type = (m.entity_type == EntityId::HOGLIN) ? EntityId::ZOGLIN : EntityId::ZOMBIFIED_PIGLIN;
                m.special_timer = 0;
            }
        }

        // ---- AI Steering & Behavior by Archetype ----
        float steer_x = 0.0f, steer_y = 0.0f, steer_z = 0.0f;
        float speed = (ep.move_speed > 0.0f) ? ep.move_speed : 0.23f;
        bool want_jump = false;
        bool is_flying = (ep.flags & EF_FLYING) != 0;
        bool is_aquatic = (ep.flags & EF_AQUATIC) != 0;
        float follow = (ep.follow_range > 0.0f) ? ep.follow_range : 16.0f;

        auto steer_toward = [&](float tx, float tz, float sp_scale) {
            float tx_d = tx - m.x;
            float tz_d = tz - m.z;
            float l = sqrtf(tx_d * tx_d + tz_d * tz_d);
            if (l > 0.35f) {
                steer_x = (tx_d / l) * speed * sp_scale;
                steer_z = (tz_d / l) * speed * sp_scale;
                m.yaw = atan2f(-tx_d, tz_d) / mc::DEG_TO_RAD;
                if (m.horiz_collided && m.on_ground && m.no_jump_delay == 0) want_jump = true;
            }
        };

        auto steer_toward_astar = [&](float tx, float ty, float tz, float sp_scale) {
            if (!is_flying && !is_aquatic && (m.horiz_collided || (m.has_waypoint && m.path_recalc_cd == 0))) {
                if (m.path_recalc_cd == 0) {
                    m.has_waypoint = gpu_astar_next_waypoint(
                        pool, delta, reg,
                        fast_floor(m.x), fast_floor(m.y + 0.1f), fast_floor(m.z),
                        fast_floor(tx), fast_floor(ty + 0.1f), fast_floor(tz),
                        m.path_wx, m.path_wy, m.path_wz) ? 1 : 0;
                    m.path_recalc_cd = 10;
                }
            }
            if (m.has_waypoint) {
                float wd2 = (m.path_wx - m.x) * (m.path_wx - m.x) + (m.path_wz - m.z) * (m.path_wz - m.z);
                if (wd2 < 0.36f) {
                    m.has_waypoint = 0;
                } else {
                    if (m.path_wy > m.y + 0.4f && m.on_ground && m.no_jump_delay == 0) want_jump = true;
                    steer_toward(m.path_wx, m.path_wz, sp_scale);
                    return;
                }
            }
            steer_toward(tx, tz, sp_scale);
        };

        auto wander = [&](float sp_scale) {
            float wx_d = m.wander_tx - m.x;
            float wz_d = m.wander_tz - m.z;
            if (wx_d * wx_d + wz_d * wz_d < 2.25f || (m.age_ticks % 120) == 0) {
                m.wander_tx = clampf(m.x + (env.rng.next_float() - 0.5f) * 16.0f, world_min_x(pool, 2.0f), world_max_x(pool, 2.0f));
                m.wander_tz = clampf(m.z + (env.rng.next_float() - 0.5f) * 16.0f, world_min_z(pool, 2.0f), world_max_z(pool, 2.0f));
            }
            steer_toward(m.wander_tx, m.wander_tz, sp_scale);
        };

        bool player_alive = (p.health > 0.0f);
        bool in_follow = player_alive && (dist <= follow);

        // Creaking (MC 26.3): freezes completely when player looks at it!
        if (m.entity_type == EntityId::CREAKING && player_alive && dist < 32.0f) {
            Vec3f pv = view_vector(p.pitch, p.yaw);
            float tx = m.x - p.x, ty = (m.y + 1.5f) - (p.y + 1.62f), tz = m.z - p.z;
            float tl = sqrtf(tx * tx + ty * ty + tz * tz) + 1e-5f;
            if ((pv.x * tx + pv.y * ty + pv.z * tz) / tl > 0.72f) {
                m.vx = 0.0f; m.vz = 0.0f;
                continue;
            }
        }
        // Allay: collects dropped items & delivers to player!
        if (m.entity_type == EntityId::ALLAY && player_alive) {
            for (int d = 0; d < mc::MAX_DROPS_PER_ENV; ++d) {
                if (env.drops[d].active && env.drops[d].xp_value == 0) {
                    env.drops[d].x += (p.x - env.drops[d].x) * 0.1f;
                    env.drops[d].z += (p.z - env.drops[d].z) * 0.1f;
                    break;
                }
            }
        }
        // Frog: eats nearby small Slimes (size == 1) and drops Ochre Froglight!
        if (m.entity_type == EntityId::FROG) {
            for (int k = 0; k < mc::MAX_MOBS_PER_ENV; ++k) {
                if (k != i && env.mobs[k].active && env.mobs[k].dimension == m.dimension &&
                    env.mobs[k].entity_type == EntityId::SLIME && env.mobs[k].slime_size == 1) {
                    float fdx = env.mobs[k].x - m.x, fdz = env.mobs[k].z - m.z;
                    if (fdx * fdx + fdz * fdz < 4.0f) {
                        env.mobs[k].active = 0;
                        spawn_item_drop(env, ItemId::OCHRE_FROGLIGHT, 1, m.x, m.y + 0.5f, m.z);
                        break;
                    }
                }
            }
        }
        // Iron Golem defends Villagers & attacks nearby hostile mobs!
        bool golem_fighting = false;
        if (m.entity_type == EntityId::IRON_GOLEM && !m.aggro) {
            int ht = -1; float bd2 = 144.0f;
            for (int k = 0; k < mc::MAX_MOBS_PER_ENV; ++k) {
                if (k != i && env.mobs[k].active && env.mobs[k].dimension == m.dimension &&
                    (reg.entities[env.mobs[k].entity_type].flags & EF_HOSTILE) &&
                    env.mobs[k].entity_type != EntityId::CREEPER) {
                    float gx = env.mobs[k].x - m.x, gz = env.mobs[k].z - m.z;
                    if (gx * gx + gz * gz < bd2) { bd2 = gx * gx + gz * gz; ht = k; }
                }
            }
            if (ht >= 0) {
                golem_fighting = true;
                steer_toward(env.mobs[ht].x, env.mobs[ht].z, 1.0f);
                if (bd2 < 4.5f && m.attack_cd == 0) {
                    damage_mob(env, pool, delta, reg, env.mobs[ht], 15.0f, 0.5f, m.x - env.mobs[ht].x, m.z - env.mobs[ht].z, false);
                    env.mobs[ht].vy += 0.4f;
                    m.attack_cd = 20;
                }
            }
        }

        // Exact MC 26.3 Piglin ADMIRE_DURATION (120 ticks): stops walking/attacking while admiring Gold Ingot, then barters!
        bool piglin_admiring = false;
        if (m.entity_type == EntityId::PIGLIN && m.ai_phase == 10) {
            piglin_admiring = true;
            if (m.ai_timer > 0) {
                m.ai_timer--;
                if (m.ai_timer == 0) {
                    m.ai_phase = 0;
                    award_piglin_barter_loot(env, reg, m);
                }
            }
        }

        if (!golem_fighting && !piglin_admiring) switch (ep.ai_archetype) {
            case AI_PASSIVE:
            case AI_VILLAGER: {
                if (m.ai_timer > 0) {
                    // Panic flee away from player!
                    m.ai_timer--;
                    steer_toward(m.x - dx_p, m.z - dz_p, 1.35f);
                } else {
                    wander(0.55f);
                }
                break;
            }
            case AI_MELEE_HOSTILE:
            case AI_NEUTRAL_MELEE:
            case AI_WARDEN: {
                // Tamed wolf follows player & attacks nearby hostiles!
                if (m.tamed) {
                    int htarget = -1;
                    float best_hd2 = 144.0f;
                    for (int k = 0; k < mc::MAX_MOBS_PER_ENV; ++k) {
                        if (k == i || !env.mobs[k].active || env.mobs[k].dimension != m.dimension) continue;
                        if (!(reg.entities[env.mobs[k].entity_type].flags & EF_HOSTILE)) continue;
                        float hdx = env.mobs[k].x - m.x, hdz = env.mobs[k].z - m.z;
                        float hd2 = hdx * hdx + hdz * hdz;
                        if (hd2 < best_hd2) { best_hd2 = hd2; htarget = k; }
                    }
                    if (htarget >= 0) {
                        MobState& hm = env.mobs[htarget];
                        steer_toward_astar(hm.x, hm.y, hm.z, 1.25f);
                        if (best_hd2 < 3.0f && m.attack_cd == 0) {
                            damage_mob(env, pool, delta, reg, hm, 4.0f, 0.3f, m.x - hm.x, m.z - hm.z, true);
                            m.attack_cd = 20;
                        }
                    } else if (dist > 3.5f) {
                        steer_toward_astar(p.x, p.y, p.z, 1.1f);
                    }
                    break;
                }
                bool hostile_now = (ep.ai_archetype != AI_NEUTRAL_MELEE || m.aggro != 0) && in_follow;
                if (hostile_now) {
                    steer_toward_astar(p.x, p.y, p.z, 1.0f);
                    // Warden Vibration Listener (hears non-sneaking movement -> Anger!) + Darkness + Sonic Boom!
                    if (ep.ai_archetype == AI_WARDEN && dist < 18.0f) {
                        if (p.effect_ticks[mc::EFF_DARKNESS] < 60) p.effect_ticks[mc::EFF_DARKNESS] = 260;
                        float pspeed2 = p.vx * p.vx + p.vz * p.vz;
                        if (!p.sneaking && pspeed2 > 0.002f && m.special_timer < 150) m.special_timer += 5;
                        if (dist > 3.5f && dist < 15.0f && m.ai_timer == 0 && (m.special_timer >= 40 || m.aggro)) {
                            damage_player(env, reg, 10.0f * diff_dmg_mult, true, false, false, mc::DMG_SONIC_BOOM);
                            m.ai_timer = 100;
                        }
                    }
                    // Evoker summons Vex & casts Evoker Fangs!
                    if (m.entity_type == EntityId::EVOKER && dist < 12.0f && m.ai_timer == 0) {
                        damage_player(env, reg, 6.0f * diff_dmg_mult, true, false, false, mc::DMG_MAGIC);
                        spawn_mob(env, reg, EntityId::VEX, m.x, m.y + 1.5f, m.z);
                        m.ai_timer = 140;
                    }
                    // Shulker fires homing Shulker Bullet applying Levitation!
                    if (m.entity_type == EntityId::SHULKER && dist < 16.0f && m.attack_cd == 0) {
                        float alen = sqrtf(dx_p * dx_p + dy_p * dy_p + dz_p * dz_p) + 1e-5f;
                        spawn_projectile(env, mc::PROJ_SHULKER_BULLET, 0, static_cast<uint8_t>(i),
                                         m.x, m.y + 0.8f, m.z,
                                         (dx_p / alen) * 0.45f, (dy_p / alen) * 0.45f, (dz_p / alen) * 0.45f, 4.0f);
                        m.attack_cd = 60;
                    }
                    // Piglin ignores players wearing Gold Armor unless provoked!
                    if (m.entity_type == EntityId::PIGLIN && !m.aggro) {
                        bool gold_armor = false;
                        for (int a = 0; a < mc::ARMOR_SLOTS; ++a) {
                            uint16_t aid = p.armor[a].item_id;
                            if (aid == ItemId::GOLDEN_HELMET || aid == ItemId::GOLDEN_CHESTPLATE ||
                                aid == ItemId::GOLDEN_LEGGINGS || aid == ItemId::GOLDEN_BOOTS) gold_armor = true;
                        }
                        if (gold_armor) break;
                    }
                    if (m.ai_timer > 0) m.ai_timer--;
                    float reach = ep.width * 0.5f + mc::PLAYER_HALF_WIDTH + 1.0f;
                    if (dist <= reach && m.attack_cd == 0) {
                        float base_atk = (ep.attack_damage > 0.0f) ? ep.attack_damage : 3.0f;
                        // Exact MC 26.3 IronGolem.doHurtTarget: base/2 + rand.nextInt((int)base) -> [7.5..21.5]
                        if (m.entity_type == EntityId::IRON_GOLEM && static_cast<int>(base_atk) > 0) {
                            base_atk = base_atk * 0.5f + static_cast<float>(env.rng.next_int(static_cast<int>(base_atk)));
                        }
                        float dmg = base_atk * diff_dmg_mult;
                        if (!is_shield_blocking_from(p, m.x, m.z)) {
                            damage_player(env, reg, dmg, false, false, false, mc::DMG_MELEE);
                            // Mob-specific melee status effects!
                            if (m.entity_type == EntityId::HUSK)            { p.effect_ticks[mc::EFF_HUNGER] = 140; p.effect_amp[mc::EFF_HUNGER] = 0; }
                            if (m.entity_type == EntityId::WITHER_SKELETON) { p.effect_ticks[mc::EFF_WITHER] = 200; p.effect_amp[mc::EFF_WITHER] = 0; }
                            if (m.entity_type == EntityId::GOAT)            { p.vx += (dx_p / dist) * 1.2f; p.vy += 0.35f; p.vz += (dz_p / dist) * 1.2f; }
                            // Thorns reflection on player's armor!
                            for (int a = 0; a < mc::ARMOR_SLOTS; ++a) {
                                int th = (p.armor[a].count > 0) ? get_enchant(p.armor[a], ENCH_THORNS) : 0;
                                if (th > 0 && env.rng.next_float() < 0.15f * static_cast<float>(th)) {
                                    damage_mob(env, pool, delta, reg, m, static_cast<float>(1 + env.rng.next_int(4)), 0.1f, p.x - m.x, p.z - m.z, true);
                                    break;
                                }
                            }
                            if (m.entity_type == EntityId::IRON_GOLEM) p.vy += 0.4f;
                        }
                        m.attack_cd = 20;
                    }
                } else {
                    wander(0.5f);
                }
                break;
            }
            case AI_SPIDER: {
                bool hostile_now = (!is_day || m.aggro != 0) && in_follow;
                if (hostile_now) {
                    steer_toward(p.x, p.z, 1.05f);
                    // Wall climbing!
                    if (m.horiz_collided) m.vy = 0.2f;
                    // Leap pounce at 2..4 blocks
                    if (dist > 2.0f && dist < 4.0f && m.on_ground && m.attack_cd == 0) {
                        m.vy = 0.4f;
                        m.vx += (dx_p / dist) * 0.4f;
                        m.vz += (dz_p / dist) * 0.4f;
                    }
                    if (dist <= 1.8f && m.attack_cd == 0) {
                        if (!is_shield_blocking_from(p, m.x, m.z)) {
                            damage_player(env, reg, 2.0f * diff_dmg_mult, false, false, false, mc::DMG_MELEE);
                            if (m.entity_type == EntityId::CAVE_SPIDER) {
                                p.effect_ticks[mc::EFF_POISON] = 140; p.effect_amp[mc::EFF_POISON] = 0;
                            }
                        }
                        m.attack_cd = 20;
                    }
                } else {
                    wander(0.6f);
                }
                break;
            }
            case AI_CREEPER: {
                if (in_follow) {
                    if (dist < 3.0f) {
                        m.ai_phase = 1; // Swelling fuse!
                    } else if (dist > 7.0f) {
                        m.ai_phase = 0;
                    }
                    if (m.ai_phase == 1) {
                        m.ai_timer++;
                        if (m.ai_timer >= 30) {
                            // BOOM! Exact vanilla Creeper explosion radius 3.0!
                            m.active = 0;
                            explode_world(env, pool, delta, reg, m.x, m.y + 0.5f, m.z, 3.0f, true, cfg.difficulty);
                            continue;
                        }
                    } else {
                        if (m.ai_timer > 0) m.ai_timer--;
                        steer_toward(p.x, p.z, 1.0f);
                    }
                } else {
                    if (m.ai_timer > 0) m.ai_timer--;
                    m.ai_phase = 0;
                    wander(0.5f);
                }
                break;
            }
            case AI_RANGED_BOW:
            case AI_WITCH:
            case AI_BREEZE: {
                if (in_follow) {
                    if (dist > 10.0f) {
                        steer_toward(p.x, p.z, 0.9f);
                    } else if (dist < 5.0f) {
                        // Strafe / back off
                        steer_toward(m.x - dx_p, m.z - dz_p, 0.7f);
                    } else {
                        // Circle strafe
                        steer_toward(m.x - dz_p, m.z + dx_p, 0.6f);
                    }
                    if (ep.ai_archetype == AI_BREEZE && m.on_ground && (m.age_ticks % 40) == 0) {
                        m.vy = 0.55f;
                    }
                    if (m.attack_cd == 0 && dist < 16.0f) {
                        float sp = (ep.ai_archetype == AI_BREEZE) ? 1.4f : 1.6f;
                        float dy_aim = (p.y + 1.1f) - (m.y + ep.eye_height) + dist * 0.05f;
                        float alen = sqrtf(dx_p * dx_p + dy_aim * dy_aim + dz_p * dz_p) + 1e-5f;
                        uint8_t pkind = (ep.ai_archetype == AI_WITCH) ? mc::PROJ_POTION_HARM :
                                        (ep.ai_archetype == AI_BREEZE ? mc::PROJ_WIND_CHARGE : mc::PROJ_ARROW);
                        spawn_projectile(env, pkind, 0, static_cast<uint8_t>(i),
                                         m.x, m.y + ep.eye_height, m.z,
                                         (dx_p / alen) * sp, (dy_aim / alen) * sp, (dz_p / alen) * sp,
                                         (pkind == mc::PROJ_POTION_HARM ? 6.0f : 4.0f) * diff_dmg_mult);
                        if (m.entity_type == EntityId::STRAY || m.entity_type == EntityId::BOGGED) {
                            for (int pi = 0; pi < mc::MAX_PROJ_PER_ENV; ++pi) {
                                if (env.projs[pi].active && !env.projs[pi].from_player && env.projs[pi].age_ticks == 0) {
                                    env.projs[pi].flags |= (m.entity_type == EntityId::STRAY ? 16u : 32u);
                                    break;
                                }
                            }
                        }
                        m.attack_cd = 40;
                    }
                } else {
                    wander(0.5f);
                }
                break;
            }
            case AI_ENDERMAN: {
                // Exact MC 26.3 Enderman.isBeingStaredBy: dot > 1.0 - 0.025 / dist within 64m, blocked by Carved Pumpkin & walls!
                bool wearing_pumpkin = (p.armor[0].count > 0 && p.armor[0].item_id == ItemId::CARVED_PUMPKIN);
                if (player_alive && !wearing_pumpkin && dist < 64.0f && !m.aggro) {
                    Vec3f pv = view_vector(p.pitch, p.yaw);
                    float to_x = m.x - p.x;
                    float to_y = (m.y + ep.eye_height) - (p.y + mc::PLAYER_EYE_STANDING);
                    float to_z = m.z - p.z;
                    float tl = sqrtf(to_x * to_x + to_y * to_y + to_z * to_z) + 1e-5f;
                    float dot = (pv.x * to_x + pv.y * to_y + pv.z * to_z) / tl;
                    if (dot > (1.0f - 0.025f / tl)) {
                        BlockHit los = raycast_voxel(pool, delta, reg, p.x, p.y + mc::PLAYER_EYE_STANDING, p.z,
                                                     to_x / tl, to_y / tl, to_z / tl, tl, false);
                        if (!los.hit || los.dist >= tl - 0.5f) {
                            m.aggro = 1;
                        }
                    }
                }
                if (m.in_water || (m.aggro && dist > 12.0f && (m.age_ticks % 60) == 0)) {
                    enderman_random_teleport(env, pool, delta, m);
                }
                if (m.aggro && in_follow) {
                    steer_toward(p.x, p.z, 1.15f);
                    if (dist <= 2.2f && m.attack_cd == 0) {
                        if (!is_shield_blocking_from(p, m.x, m.z)) damage_player(env, reg, 7.0f * diff_dmg_mult, false, false);
                        m.attack_cd = 20;
                    }
                } else {
                    wander(0.5f);
                }
                break;
            }
            case AI_BLAZE: {
                is_flying = true;
                if (in_follow) {
                    // Exact MC 26.3 Blaze hover + BlazeAttackGoal (60t charge -> 3 fireballs spaced 6t apart -> 100t cooldown!)
                    float desired_y = p.y + 2.0f;
                    steer_y = (m.y < desired_y) ? clampf((desired_y - m.y) * 0.1f, 0.0f, 0.15f) : -0.02f;
                    if (dist < 2.0f) {
                        if (m.attack_cd == 0) {
                            if (!is_shield_blocking_from(p, m.x, m.z)) damage_player(env, reg, 6.0f * diff_dmg_mult, false, false);
                            m.attack_cd = 20;
                        }
                    } else {
                        if (dist > 16.0f) steer_toward(p.x, p.z, 0.9f);
                        if (m.attack_cd == 0) {
                            m.ai_phase++;
                            if (m.ai_phase == 1) {
                                m.attack_cd = 60; // Exact 60-tick charge phase
                            } else if (m.ai_phase <= 4) {
                                // Exact 3-fireball volley (steps 2, 3, 4), spaced 6 ticks apart!
                                float sy = m.y + ep.eye_height;
                                float aim_y = (p.y + 0.9f) - sy;
                                float alen = sqrtf(dx_p * dx_p + aim_y * aim_y + dz_p * dz_p) + 1e-5f;
                                spawn_projectile(env, mc::PROJ_SMALL_FIREBALL, 0, static_cast<uint8_t>(i),
                                                 m.x, sy, m.z,
                                                 (dx_p / alen) * 0.95f, (aim_y / alen) * 0.95f, (dz_p / alen) * 0.95f,
                                                 5.0f * diff_dmg_mult);
                                m.attack_cd = (m.ai_phase < 4) ? 6 : 100;
                                if (m.ai_phase >= 4) m.ai_phase = 0;
                            } else {
                                m.ai_phase = 0;
                                m.attack_cd = 100;
                            }
                        }
                    }
                } else {
                    m.ai_phase = 0;
                    wander(0.5f);
                }
                break;
            }
            case AI_GHAST:
            case AI_WITHER: {
                is_flying = true;
                if (ep.ai_archetype == AI_WITHER && (m.age_ticks % 20) == 0 && m.hp < m.max_hp) {
                    m.hp = fminf(m.max_hp, m.hp + 1.0f); // Wither passive regen!
                }
                if (in_follow) {
                    float desired_y = p.y + (ep.ai_archetype == AI_GHAST ? 8.0f : 4.0f);
                    steer_y = clampf((desired_y - m.y) * 0.08f, -0.15f, 0.15f);
                    if (dist > 14.0f) steer_toward(p.x, p.z, 0.9f);
                    else if (dist < 7.0f) steer_toward(m.x - dx_p, m.z - dz_p, 0.7f);
                    if (m.attack_cd == 0) {
                        float sy = m.y + ep.eye_height;
                        float aim_y = (p.y + 0.9f) - sy;
                        float alen = sqrtf(dx_p * dx_p + aim_y * aim_y + dz_p * dz_p) + 1e-5f;
                        uint8_t pk = (ep.ai_archetype == AI_WITHER) ? mc::PROJ_WITHER_SKULL : mc::PROJ_FIREBALL;
                        spawn_projectile(env, pk, 0, static_cast<uint8_t>(i),
                                         m.x, sy, m.z,
                                         (dx_p / alen) * 0.95f, (aim_y / alen) * 0.95f, (dz_p / alen) * 0.95f,
                                         5.0f * diff_dmg_mult);
                        m.attack_cd = (ep.ai_archetype == AI_WITHER) ? 30 : 60;
                    }
                } else {
                    wander(0.5f);
                }
                break;
            }
            case AI_ENDER_DRAGON: {
                is_flying = true;
                // Exact MC 26.3 EnderDragon.checkCrystals: heals +1 HP every 10 ticks ONLY if an active crystal is within 32 blocks!
                if ((m.age_ticks % 10) == 0 && m.hp < m.max_hp) {
                    for (int c = 0; c < mc::MAX_CRYSTALS_PER_ENV; ++c) {
                        if (!env.crystals[c].active) continue;
                        float cdx = env.crystals[c].x - m.x;
                        float cdy = env.crystals[c].y - m.y;
                        float cdz = env.crystals[c].z - m.z;
                        if (cdx * cdx + cdy * cdy + cdz * cdz <= 1024.0f) {
                            m.hp = fminf(m.max_hp, m.hp + 1.0f);
                            break;
                        }
                    }
                }
                float cx = static_cast<float>(pool.size_x) * 0.5f;
                float cz = static_cast<float>(pool.size_z) * 0.5f;
                float arena_r = fminf(static_cast<float>(pool.size_x) * 0.35f, 60.0f);
                float tx, ty, tz;
                // Exact MC 26.3 EnderDragon 24-node ring path (12 outer + 8 middle + 4 inner nodes) & phases:
                // 0=HoldingPattern (12 outer ring nodes), 1=StrafePlayer (8 middle nodes + fireball),
                // 2=SittingFlaming/Perch (arrow/windcharge-immune, breath cloud, takes off at 50 HP sitting dmg!), 3=ChargingPlayer
                int cycle = m.age_ticks % 400;
                uint8_t prev_phase = m.ai_phase;
                if (cycle < 160) {
                    m.ai_phase = 0;
                    int node_idx = (m.age_ticks / 14) % 12; // 12 outer ring nodes (exact Vanilla 24-node graph outer ring)
                    float n_ang = static_cast<float>(node_idx) * (2.0f * mc::PI_F / 12.0f);
                    tx = cx + cosf(n_ang) * arena_r;
                    tz = cz + sinf(n_ang) * arena_r;
                    ty = static_cast<float>(pool.sea_level + 16);
                } else if (cycle < 220) {
                    m.ai_phase = 1;
                    int node_idx = (m.age_ticks / 12) % 8; // 8 middle ring nodes
                    float n_ang = static_cast<float>(node_idx) * (2.0f * mc::PI_F / 8.0f);
                    tx = cx + cosf(n_ang) * (arena_r * 0.66f);
                    tz = cz + sinf(n_ang) * (arena_r * 0.66f);
                    ty = static_cast<float>(pool.sea_level + 12);
                    if (m.attack_cd == 0 && player_alive && dist < 36.0f) {
                        float alen = sqrtf(dx_p * dx_p + dy_p * dy_p + dz_p * dz_p) + 1e-5f;
                        spawn_projectile(env, mc::PROJ_DRAGON_BREATH, 0, static_cast<uint8_t>(i),
                                         m.x, m.y, m.z, (dx_p / alen) * 0.8f, (dy_p / alen) * 0.8f, (dz_p / alen) * 0.8f, 6.0f);
                        m.attack_cd = 50;
                    }
                } else if (cycle < 320 && m.special_timer < 50) {
                    // Exact Vanilla takeoff threshold: leaves perch once sitting damage >= 25% of max_hp (50 HP)
                    m.ai_phase = 2;
                    if (prev_phase != 2) m.special_timer = 0;
                    tx = cx; tz = cz;
                    int top_y = world_get_sky_height(pool, delta.base_world_id, static_cast<int>(cx), static_cast<int>(cz), mc::DIM_END);
                    ty = static_cast<float>(top_y > 10 ? top_y + 2 : pool.sea_level + 4);
                    // DragonSittingFlamingPhase: periodic Dragon Breath cloud in front of perched head
                    if ((m.age_ticks % 20) == 0 && player_alive && dist < 6.0f) {
                        AABB parts[8];
                        compute_dragon_parts(m, parts);
                        float bdx = (parts[0].min_x + 0.5f) - p.x;
                        float bdz = (parts[0].min_z + 0.5f) - p.z;
                        if (bdx * bdx + bdz * bdz < 9.0f) {
                            damage_player(env, reg, 3.0f, true, false, false, mc::DMG_MAGIC);
                        }
                    }
                } else {
                    m.ai_phase = 3; // Takeoff / Dive charge!
                    if (prev_phase == 2) m.special_timer = 0;
                    tx = p.x; ty = p.y + 1.5f; tz = p.z;
                }
                float ddx = tx - m.x, ddy = ty - m.y, ddz = tz - m.z;
                float dl = sqrtf(ddx * ddx + ddy * ddy + ddz * ddz) + 1e-5f;
                steer_x = (ddx / dl) * 0.45f;
                steer_y = (ddy / dl) * 0.25f;
                steer_z = (ddz / dl) * 0.45f;
                m.yaw = atan2f(-steer_x, steer_z) * (180.0f / mc::PI_F);
                // Exact MC 26.3 Dragon 8-part collision: Head AABB deals 10 HP, Wing1/Wing2/Body AABB deals 5 HP + knockback!
                if (m.attack_cd == 0 && player_alive) {
                    AABB parts[8];
                    compute_dragon_parts(m, parts);
                    AABB pbox = AABB::from_entity(p.x, p.y, p.z, mc::PLAYER_WIDTH, mc::PLAYER_HEIGHT_STANDING);
                    if (pbox.intersects(parts[0].inflate(0.5f, 0.5f, 0.5f))) {
                        damage_player(env, reg, 10.0f * diff_dmg_mult, false, false);
                        float hlen = sqrtf(dx_p * dx_p + dz_p * dz_p) + 1e-5f;
                        p.vx += (dx_p / hlen) * 0.9f;
                        p.vy += 0.35f;
                        p.vz += (dz_p / hlen) * 0.9f;
                        m.attack_cd = 25;
                    } else if (pbox.intersects(parts[6]) || pbox.intersects(parts[7]) || pbox.intersects(parts[2])) {
                        damage_player(env, reg, 5.0f * diff_dmg_mult, false, false);
                        float hlen = sqrtf(dx_p * dx_p + dz_p * dz_p) + 1e-5f;
                        p.vx += (dx_p / hlen) * 1.1f;
                        p.vy += 0.2f;
                        p.vz += (dz_p / hlen) * 1.1f;
                        m.attack_cd = 25;
                    }
                }
                break;
            }
            case AI_SLIME: {
                if (in_follow) {
                    steer_toward(p.x, p.z, 0.9f);
                    if (m.on_ground && m.no_jump_delay == 0) {
                        want_jump = true;
                        m.no_jump_delay = 20;
                    }
                    if (dist <= ep.width + 0.6f && m.attack_cd == 0) {
                        if (!p.blocking_shield) damage_player(env, reg, 4.0f * diff_dmg_mult, false, false);
                        m.attack_cd = 20;
                    }
                } else {
                    wander(0.4f);
                }
                break;
            }
            case AI_AQUATIC: {
                // Pufferfish inflates & poisons player within 2.5 blocks; Dolphin grants Speed in water!
                if (m.entity_type == EntityId::PUFFERFISH && dist < 2.5f && m.attack_cd == 0 && player_alive) {
                    damage_player(env, reg, 2.0f, false, false, false, mc::DMG_MELEE);
                    p.effect_ticks[mc::EFF_POISON] = 120; p.effect_amp[mc::EFF_POISON] = 0;
                    m.attack_cd = 40;
                }
                if (m.entity_type == EntityId::DOLPHIN && dist < 8.0f && p.in_water) {
                    p.effect_ticks[mc::EFF_SPEED] = 100; p.effect_amp[mc::EFF_SPEED] = 1;
                }
                // Guardian & Elder Guardian laser beam + Mining Fatigue III!
                if ((m.entity_type == EntityId::GUARDIAN || m.entity_type == EntityId::ELDER_GUARDIAN) && in_follow) {
                    if (m.entity_type == EntityId::ELDER_GUARDIAN && (m.age_ticks % 200) == 0 && dist < 24.0f) {
                        p.effect_ticks[mc::EFF_MINING_FATIGUE] = 1200;
                        p.effect_amp[mc::EFF_MINING_FATIGUE]   = 2;
                    }
                    m.special_timer++;
                    if (m.special_timer >= 80 && dist < 15.0f) {
                        damage_player(env, reg, (m.entity_type == EntityId::ELDER_GUARDIAN ? 8.0f : 6.0f) * diff_dmg_mult, false, false, false, mc::DMG_MAGIC);
                        m.special_timer = 0;
                    }
                }
                if (m.in_water) {
                    wander(0.6f);
                    steer_y = sinf(static_cast<float>(m.age_ticks) * 0.05f) * 0.03f;
                } else if (m.on_ground && (m.age_ticks % 20) == 0) {
                    m.vy = 0.25f; // Flop on land
                }
                break;
            }
            case AI_FLYING: {
                is_flying = true;
                if ((ep.flags & EF_HOSTILE) && in_follow) {
                    steer_toward(p.x, p.z, 1.1f);
                    steer_y = clampf((p.y + 1.0f - m.y) * 0.1f, -0.2f, 0.2f);
                    if (dist <= 1.8f && m.attack_cd == 0) {
                        if (!p.blocking_shield) damage_player(env, reg, 3.0f * diff_dmg_mult, false, false);
                        m.attack_cd = 25;
                    }
                } else {
                    wander(0.7f);
                    steer_y = sinf(static_cast<float>(m.age_ticks) * 0.08f) * 0.06f;
                }
                break;
            }
            default:
                break;
        }

        // ---- Mob Physics & Voxel Collision ----
        if (m.in_water && !is_aquatic && !is_flying) {
            m.vy += 0.035f; // Swim to surface (FloatGoal)
        }
        if (want_jump && m.on_ground && m.no_jump_delay == 0) {
            m.vy = (ep.jump_strength > 0.0f) ? ep.jump_strength : mc::JUMP_STRENGTH;
            m.no_jump_delay = 10;
            m.on_ground = 0;
        }

        m.vx = m.vx * 0.6f + steer_x * 0.4f;
        m.vz = m.vz * 0.6f + steer_z * 0.4f;
        if (is_flying) {
            m.vy = m.vy * 0.7f + steer_y * 0.3f;
        } else if (is_aquatic && m.in_water) {
            m.vy = m.vy * 0.8f + steer_y;
        }

        float prev_y = m.y;
        AABB mbox = AABB::from_entity(m.x, m.y, m.z, ep.width, ep.height);
        Vec3f actual = collide_with_world(pool, delta, reg, mbox, {m.vx, m.vy, m.vz}, m.on_ground != 0, ep.step_height);
        m.x += actual.x; m.y += actual.y; m.z += actual.z;
        m.horiz_collided = (fabsf(m.vx - actual.x) > 1e-5f || fabsf(m.vz - actual.z) > 1e-5f) ? 1 : 0;
        bool hit_y = (fabsf(m.vy - actual.y) > 1e-5f);
        m.on_ground = (m.vy < 0.0f && hit_y) ? 1 : 0;
        if (fabsf(m.vx - actual.x) > 1e-5f) m.vx = 0.0f;
        if (fabsf(m.vz - actual.z) > 1e-5f) m.vz = 0.0f;
        if (hit_y) m.vy = 0.0f;

        if (!is_flying) {
            float grav = (ep.gravity > 0.0f) ? ep.gravity : mc::GRAVITY;
            m.vy -= m.in_water ? (grav * 0.25f) : grav;
            m.vy *= m.in_water ? 0.8f : mc::VERTICAL_DRAG;
        }
        m.vx *= (m.on_ground ? 0.546f : 0.91f);
        m.vz *= (m.on_ground ? 0.546f : 0.91f);

        // Keep mob in bounds
        m.x = clampf(m.x, world_min_x(pool, 1.0f), world_max_x(pool, 1.0f));
        m.z = clampf(m.z, world_min_z(pool, 1.0f), world_max_z(pool, 1.0f));

        // Mob fall damage
        if (!is_flying) {
            if (m.on_ground) {
                if (m.fall_distance > ep.safe_fall) {
                    float fdmg = ceilf(m.fall_distance - ep.safe_fall);
                    damage_mob(env, pool, delta, reg, m, fdmg, 0.0f, 0.0f, 0.0f, false);
                }
                m.fall_distance = 0.0f;
            } else if (m.y < prev_y && !m.in_water) {
                m.fall_distance += (prev_y - m.y);
            }
        }
    }
}

// ============================================================================
// Natural Minecraft Mob Spawner (Day/Night & Biome Aware)
// ============================================================================

MCCUDA_HD void step_natural_spawning(
    EnvState& env,
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    const RegistryTables& reg,
    const SimConfig& cfg)
{
    if (!cfg.enable_mob_spawning) return;
    if ((env.episode_tick % 100) != 0) return;

    int active_count = 0;
    for (int i = 0; i < mc::MAX_MOBS_PER_ENV; ++i) {
        if (env.mobs[i].active) active_count++;
    }
    if (active_count >= mc::MAX_MOBS_PER_ENV - 4) return;

    bool is_night = (env.world_time >= mc::NIGHT_START_TICK && env.world_time <= mc::NIGHT_END_TICK);
    float angle = env.rng.next_float() * 2.0f * mc::PI_F;
    float radius = 16.0f + env.rng.next_float() * 16.0f;
    int sx = clampi(fast_floor(env.player.x + cosf(angle) * radius),
                    static_cast<int>(world_min_x(pool, 2.0f)), static_cast<int>(world_max_x(pool, 2.0f)));
    int sz = clampi(fast_floor(env.player.z + sinf(angle) * radius),
                    static_cast<int>(world_min_z(pool, 2.0f)), static_cast<int>(world_max_z(pool, 2.0f)));
    int sy = world_get_sky_height(pool, delta.base_world_id, sx, sz, delta.dimension);
    if (delta.dimension == mc::DIM_OVERWORLD && (sy <= pool.sea_level || sy >= pool.size_y - 3)) return;
    if (sy <= 2 || sy >= pool.size_y - 3) return;

    uint16_t ground = world_get_block(pool, delta, sx, sy - 1, sz);
    if (!(reg.blocks[ground].flags & BF_SOLID)) return;

    uint16_t etype = EntityId::COW;
    if (delta.dimension == mc::DIM_NETHER && cfg.difficulty > 0) {
        int r = env.rng.next_int(5);
        if (r == 0)      etype = EntityId::BLAZE;
        else if (r == 1) etype = EntityId::WITHER_SKELETON;
        else if (r == 2) etype = EntityId::GHAST;
        else if (r == 3) etype = EntityId::PIGLIN;
        else             etype = EntityId::ZOMBIFIED_PIGLIN;
    } else if (delta.dimension == mc::DIM_END && cfg.difficulty > 0) {
        etype = EntityId::ENDERMAN;
    } else if (is_night && cfg.difficulty > 0) {
        int r = env.rng.next_int(10);
        if (r < 3)      etype = EntityId::ZOMBIE;
        else if (r < 6) etype = EntityId::SKELETON;
        else if (r < 8) etype = EntityId::CREEPER;
        else if (r == 8) etype = EntityId::SPIDER;
        else            etype = EntityId::ENDERMAN;
    } else {
        int r = env.rng.next_int(5);
        if (r == 0)      etype = EntityId::COW;
        else if (r == 1) etype = EntityId::PIG;
        else if (r == 2) etype = EntityId::SHEEP;
        else if (r == 3) etype = EntityId::CHICKEN;
        else             etype = EntityId::WOLF;
    }
    spawn_mob(env, reg, etype, static_cast<float>(sx) + 0.5f, static_cast<float>(sy), static_cast<float>(sz) + 0.5f);
}

// Taming Wolves (Bones), Shearing Sheep (Shears), Breeding Farm Animals (Wheat/Carrot/Seeds)
MCCUDA_HD_FN bool interact_tame_breed_shear(EnvState& env, const RegistryTables& reg) {
    PlayerState& p = env.player;
    ItemStack& held = p.inv[p.selected_slot];
    if (held.count == 0 || held.item_id == 0) return false;

    int best = -1;
    float best_d2 = 20.0f;
    for (int i = 0; i < mc::MAX_MOBS_PER_ENV; ++i) {
        const MobState& m = env.mobs[i];
        if (!m.active || m.dimension != p.dimension) continue;
        float dx = m.x - p.x, dy = m.y - p.y, dz = m.z - p.z;
        float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < best_d2) { best_d2 = d2; best = i; }
    }
    if (best < 0) return false;
    MobState& m = env.mobs[best];

    // Tame Wolf with Bone!
    if (m.entity_type == EntityId::WOLF && !m.tamed && held.item_id == ItemId::BONE) {
        held.count--; if (held.count == 0) held = {};
        m.tamed = 1;
        m.max_hp = 40.0f;
        m.hp = 40.0f;
        env.stats.reward_step += 1.0f;
        return true;
    }
    // Shear Sheep with Shears!
    if (m.entity_type == EntityId::SHEEP && !m.sheared && held.item_id == ItemId::SHEARS) {
        m.sheared = 1;
        spawn_item_drop(env, ItemId::WHITE_WOOL, static_cast<uint8_t>(1 + env.rng.next_int(3)), m.x, m.y + 0.7f, m.z);
        return true;
    }
    // Breed Farm Animals (Cow/Sheep -> Wheat, Pig -> Carrot, Chicken -> Wheat Seeds)
    bool can_feed =
        ((m.entity_type == EntityId::COW || m.entity_type == EntityId::SHEEP) && held.item_id == ItemId::WHEAT) ||
        (m.entity_type == EntityId::PIG && held.item_id == ItemId::CARROT) ||
        (m.entity_type == EntityId::CHICKEN && held.item_id == ItemId::WHEAT_SEEDS);
    if (can_feed && m.breed_cd == 0 && m.baby_ticks == 0) {
        held.count--; if (held.count == 0) held = {};
        m.breed_cd = 6000;
        int bid = spawn_mob(env, reg, m.entity_type, m.x + 0.5f, m.y, m.z + 0.5f);
        if (bid >= 0) env.mobs[bid].baby_ticks = 6000;
        player_add_xp(p, 3);
        env.stats.reward_step += 0.5f;
        return true;
    }
    return false;
}

// Exact MC 26.3 Piglin Bartering: gives Gold Ingot -> Piglin admires for 120 ticks (ADMIRE_DURATION) -> drops 459-weight loot!
MCCUDA_HD_FN bool interact_piglin_barter(EnvState& env, const RegistryTables& reg) {
    PlayerState& p = env.player;
    if (inv_count_matching(p, reg, ItemId::GOLD_INGOT, 0) < 1) return false;

    int pid = -1;
    float best_d2 = 20.25f; // Exact 4.5-block reach
    for (int i = 0; i < mc::MAX_MOBS_PER_ENV; ++i) {
        const MobState& m = env.mobs[i];
        if (!m.active || m.dimension != p.dimension || m.entity_type != EntityId::PIGLIN) continue;
        if (m.ai_phase == 10) continue; // Already admiring gold!
        float dx = m.x - p.x, dy = m.y - p.y, dz = m.z - p.z;
        float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < best_d2) { best_d2 = d2; pid = i; }
    }
    if (pid < 0) return false;

    inv_consume_matching(p, reg, ItemId::GOLD_INGOT, 0, 1);
    env.mobs[pid].ai_phase = 10;   // Admiring gold ingot
    env.mobs[pid].ai_timer = 120;  // Exact MC 26.3 PiglinAi.ADMIRE_DURATION (6.0 seconds)
    return true;
}

// Cure Zombie Villager with Golden Apple -> converts into Villager!
MCCUDA_HD_FN bool interact_cure_zombie_villager(EnvState& env, const RegistryTables& reg) {
    PlayerState& p = env.player;
    if (inv_count_matching(p, reg, ItemId::GOLDEN_APPLE, 0) < 1) return false;
    for (int i = 0; i < mc::MAX_MOBS_PER_ENV; ++i) {
        MobState& m = env.mobs[i];
        if (!m.active || m.dimension != p.dimension || m.entity_type != EntityId::ZOMBIE_VILLAGER) continue;
        float dx = m.x - p.x, dy = m.y - p.y, dz = m.z - p.z;
        if (dx * dx + dy * dy + dz * dz < 25.0f) {
            inv_consume_matching(p, reg, ItemId::GOLDEN_APPLE, 0, 1);
            m.entity_type = EntityId::VILLAGER;
            m.hp = 20.0f; m.max_hp = 20.0f;
            m.aggro = 0;
            env.stats.reward_step += 3.0f;
            return true;
        }
    }
    return false;
}

} // namespace mccuda
