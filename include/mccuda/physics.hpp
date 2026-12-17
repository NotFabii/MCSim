#pragma once

#include "mccuda/constants.hpp"
#include "mccuda/math_utils.hpp"
#include "mccuda/registry_types.hpp"
#include "mccuda/generated/ids.hpp"
#include "mccuda/world.hpp"
#include "mccuda/state.hpp"
#include <cmath>

namespace mccuda {

// ============================================================================
// Exact Minecraft 26.3 Multi-Box VoxelShape Collision & Waterlogging
// ============================================================================

MCCUDA_HD bool block_is_waterlogged(const BlockProps& bp, uint8_t meta) {
    return (bp.behavior_class == BEHAVIOR_WATER) ||
           ((meta & 0x80u) != 0u &&
            (bp.shape_class == SHAPE_SLAB || bp.shape_class == SHAPE_STAIR ||
             bp.shape_class == SHAPE_FENCE || bp.behavior_class == BEHAVIOR_TRAPDOOR ||
             bp.behavior_class == BEHAVIOR_LADDER || bp.behavior_class == BEHAVIOR_CHEST));
}

MCCUDA_HD int get_block_collision_boxes(
    const BlockProps& bp,
    uint8_t meta,
    uint16_t bid,
    int bx, int by, int bz,
    AABB out[2])
{
    uint8_t smeta = meta & 0x7Fu; // Strip waterlogged bit 7
    float fx = static_cast<float>(bx);
    float fy = static_cast<float>(by);
    float fz = static_cast<float>(bz);

    // Snow Layers (1..8): exact SnowLayerBlock.SHAPES -> (layers - 1) * 0.125f!
    if (bid == BlockId::SNOW) {
        int layers = (smeta & 7u) + 1;
        if (layers <= 1) return 0;
        out[0] = {fx, fy, fz, fx + 1.0f, fy + static_cast<float>(layers - 1) * 0.125f, fz + 1.0f};
        return 1;
    }

    if (!(bp.flags & BF_HAS_COLLISION)) return 0;

    // Doors: thin 0.1875 slab along facing edge; open rotates 90 deg
    if (bp.behavior_class == BEHAVIOR_DOOR) {
        if (smeta & 1u) return 0; // Open door passable
        int dir = (smeta >> 1) & 3u;
        constexpr float T = 0.1875f;
        if (dir == 0)      out[0] = {fx, fy, fz, fx + T, fy + 1.0f, fz + 1.0f};
        else if (dir == 1) out[0] = {fx + 1.0f - T, fy, fz, fx + 1.0f, fy + 1.0f, fz + 1.0f};
        else if (dir == 2) out[0] = {fx, fy, fz, fx + 1.0f, fy + 1.0f, fz + T};
        else               out[0] = {fx, fy, fz + 1.0f - T, fx + 1.0f, fy + 1.0f, fz + 1.0f};
        return 1;
    }

    // Trapdoors: closed thin horizontal slab (bottom or top), open thin vertical slab
    if (bp.behavior_class == BEHAVIOR_TRAPDOOR) {
        if (smeta & 1u) return 0;
        constexpr float T = 0.1875f;
        if (smeta & 2u) out[0] = {fx, fy + 1.0f - T, fz, fx + 1.0f, fy + 1.0f, fz + 1.0f};
        else            out[0] = {fx, fy, fz, fx + 1.0f, fy + T, fz + 1.0f};
        return 1;
    }

    // Exact 2-box L-shaped Stairs! (meta[0..1]=facing: 0=+X,1=-X,2=+Z,3=-Z; meta[2]=top half)
    if (bp.shape_class == SHAPE_STAIR) {
        int dir = smeta & 3u;
        bool top = (smeta & 4u) != 0;
        if (!top) {
            out[0] = {fx, fy, fz, fx + 1.0f, fy + 0.5f, fz + 1.0f};
            if (dir == 0)      out[1] = {fx + 0.5f, fy + 0.5f, fz, fx + 1.0f, fy + 1.0f, fz + 1.0f};
            else if (dir == 1) out[1] = {fx, fy + 0.5f, fz, fx + 0.5f, fy + 1.0f, fz + 1.0f};
            else if (dir == 2) out[1] = {fx, fy + 0.5f, fz + 0.5f, fx + 1.0f, fy + 1.0f, fz + 1.0f};
            else               out[1] = {fx, fy + 0.5f, fz, fx + 1.0f, fy + 1.0f, fz + 0.5f};
        } else {
            out[0] = {fx, fy + 0.5f, fz, fx + 1.0f, fy + 1.0f, fz + 1.0f};
            if (dir == 0)      out[1] = {fx + 0.5f, fy, fz, fx + 1.0f, fy + 0.5f, fz + 1.0f};
            else if (dir == 1) out[1] = {fx, fy, fz, fx + 0.5f, fy + 0.5f, fz + 1.0f};
            else if (dir == 2) out[1] = {fx, fy, fz + 0.5f, fx + 1.0f, fy + 0.5f, fz + 1.0f};
            else               out[1] = {fx, fy, fz, fx + 1.0f, fy + 0.5f, fz + 0.5f};
        }
        return 2;
    }

    if (bp.shape_class == SHAPE_FULL) {
        out[0] = {fx, fy, fz, fx + 1.0f, fy + 1.0f, fz + 1.0f};
        return 1;
    }
    if (bp.shape_class == SHAPE_FENCE) {
        out[0] = {fx + 0.375f, fy, fz + 0.375f, fx + 0.625f, fy + 1.5f, fz + 0.625f};
        return 1;
    }
    if (bp.shape_class == SHAPE_SLAB) {
        int st = smeta & 3u;
        if (st == 2)      out[0] = {fx, fy, fz, fx + 1.0f, fy + 1.0f, fz + 1.0f};       // double slab
        else if (st == 1) out[0] = {fx, fy + 0.5f, fz, fx + 1.0f, fy + 1.0f, fz + 1.0f}; // top slab
        else              out[0] = {fx, fy, fz, fx + 1.0f, fy + 0.5f, fz + 1.0f};        // bottom slab
        return 1;
    }
    if (bp.shape_class == SHAPE_CACTUS) {
        out[0] = {fx + 0.0625f, fy, fz + 0.0625f, fx + 0.9375f, fy + 0.9375f, fz + 0.9375f};
        return 1;
    }
    out[0] = {
        fx + bp.bb_min_x, fy + bp.bb_min_y, fz + bp.bb_min_z,
        fx + bp.bb_max_x, fy + bp.bb_max_y, fz + bp.bb_max_z
    };
    return (out[0].max_x > out[0].min_x && out[0].max_y > out[0].min_y && out[0].max_z > out[0].min_z) ? 1 : 0;
}

MCCUDA_HD bool get_block_collision_box(
    const BlockProps& bp,
    uint8_t meta,
    int bx, int by, int bz,
    AABB& out_box)
{
    AABB boxes[2];
    int n = get_block_collision_boxes(bp, meta, BlockId::STONE, bx, by, bz, boxes);
    if (n <= 0) return false;
    out_box = boxes[0];
    return true;
}

// Sweep AABB along Y axis against all multi-box VoxelShapes (exact Shapes.collide)
MCCUDA_HD float sweep_axis_y(
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    const RegistryTables& reg,
    const AABB& box,
    float dy)
{
    if (fabsf(dy) < 1e-7f) return 0.0f;
    constexpr float EPS = 1e-6f;

    int x0 = fast_floor(box.min_x + EPS);
    int x1 = fast_floor(box.max_x - EPS);
    int z0 = fast_floor(box.min_z + EPS);
    int z1 = fast_floor(box.max_z - EPS);
    int y0 = fast_floor((dy < 0.0f ? box.min_y + dy : box.min_y) - 1.0f);
    int y1 = fast_floor((dy > 0.0f ? box.max_y + dy : box.max_y) + 1.0f);

    float res = dy;
    for (int by = y0; by <= y1; ++by) {
        for (int bz = z0; bz <= z1; ++bz) {
            for (int bx = x0; bx <= x1; ++bx) {
                uint8_t meta = 0;
                uint16_t bid = world_get_block_and_meta(pool, delta, bx, by, bz, &meta);
                if (bid == BlockId::AIR) continue;
                AABB bbs[2];
                int nb = get_block_collision_boxes(reg.blocks[bid], meta, bid, bx, by, bz, bbs);
                for (int bi = 0; bi < nb; ++bi) {
                    const AABB& bb = bbs[bi];
                    if (box.max_x > bb.min_x + EPS && box.min_x < bb.max_x - EPS &&
                        box.max_z > bb.min_z + EPS && box.min_z < bb.max_z - EPS) {
                        if (res > 0.0f && box.max_y <= bb.min_y + EPS) {
                            float d = bb.min_y - box.max_y;
                            if (d < res) res = d;
                        } else if (res < 0.0f && box.min_y >= bb.max_y - EPS) {
                            float d = bb.max_y - box.min_y;
                            if (d > res) res = d;
                        }
                    }
                }
            }
        }
    }
    return res;
}

MCCUDA_HD float sweep_axis_x(
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    const RegistryTables& reg,
    const AABB& box,
    float dx)
{
    if (fabsf(dx) < 1e-7f) return 0.0f;
    constexpr float EPS = 1e-6f;

    int y0 = fast_floor(box.min_y + EPS) - 1;
    int y1 = fast_floor(box.max_y - EPS);
    int z0 = fast_floor(box.min_z + EPS);
    int z1 = fast_floor(box.max_z - EPS);
    int x0 = fast_floor((dx < 0.0f ? box.min_x + dx : box.min_x) - 1.0f);
    int x1 = fast_floor((dx > 0.0f ? box.max_x + dx : box.max_x) + 1.0f);

    float res = dx;
    for (int by = y0; by <= y1; ++by) {
        for (int bz = z0; bz <= z1; ++bz) {
            for (int bx = x0; bx <= x1; ++bx) {
                uint8_t meta = 0;
                uint16_t bid = world_get_block_and_meta(pool, delta, bx, by, bz, &meta);
                if (bid == BlockId::AIR) continue;
                AABB bbs[2];
                int nb = get_block_collision_boxes(reg.blocks[bid], meta, bid, bx, by, bz, bbs);
                for (int bi = 0; bi < nb; ++bi) {
                    const AABB& bb = bbs[bi];
                    if (box.max_y > bb.min_y + EPS && box.min_y < bb.max_y - EPS &&
                        box.max_z > bb.min_z + EPS && box.min_z < bb.max_z - EPS) {
                        if (res > 0.0f && box.max_x <= bb.min_x + EPS) {
                            float d = bb.min_x - box.max_x;
                            if (d < res) res = d;
                        } else if (res < 0.0f && box.min_x >= bb.max_x - EPS) {
                            float d = bb.max_x - box.min_x;
                            if (d > res) res = d;
                        }
                    }
                }
            }
        }
    }
    return res;
}

MCCUDA_HD float sweep_axis_z(
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    const RegistryTables& reg,
    const AABB& box,
    float dz)
{
    if (fabsf(dz) < 1e-7f) return 0.0f;
    constexpr float EPS = 1e-6f;

    int y0 = fast_floor(box.min_y + EPS) - 1;
    int y1 = fast_floor(box.max_y - EPS);
    int x0 = fast_floor(box.min_x + EPS);
    int x1 = fast_floor(box.max_x - EPS);
    int z0 = fast_floor((dz < 0.0f ? box.min_z + dz : box.min_z) - 1.0f);
    int z1 = fast_floor((dz > 0.0f ? box.max_z + dz : box.max_z) + 1.0f);

    float res = dz;
    for (int by = y0; by <= y1; ++by) {
        for (int bz = z0; bz <= z1; ++bz) {
            for (int bx = x0; bx <= x1; ++bx) {
                uint8_t meta = 0;
                uint16_t bid = world_get_block_and_meta(pool, delta, bx, by, bz, &meta);
                if (bid == BlockId::AIR) continue;
                AABB bbs[2];
                int nb = get_block_collision_boxes(reg.blocks[bid], meta, bid, bx, by, bz, bbs);
                for (int bi = 0; bi < nb; ++bi) {
                    const AABB& bb = bbs[bi];
                    if (box.max_y > bb.min_y + EPS && box.min_y < bb.max_y - EPS &&
                        box.max_x > bb.min_x + EPS && box.min_x < bb.max_x - EPS) {
                        if (res > 0.0f && box.max_z <= bb.min_z + EPS) {
                            float d = bb.min_z - box.max_z;
                            if (d < res) res = d;
                        } else if (res < 0.0f && box.min_z >= bb.max_z - EPS) {
                            float d = bb.max_z - box.min_z;
                            if (d > res) res = d;
                        }
                    }
                }
            }
        }
    }
    return res;
}

MCCUDA_HD bool aabb_collides_world(
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    const RegistryTables& reg,
    const AABB& box)
{
    constexpr float EPS = 1e-5f;
    int x0 = fast_floor(box.min_x + EPS);
    int x1 = fast_floor(box.max_x - EPS);
    int y0 = fast_floor(box.min_y + EPS) - 1;
    int y1 = fast_floor(box.max_y - EPS);
    int z0 = fast_floor(box.min_z + EPS);
    int z1 = fast_floor(box.max_z - EPS);
    for (int by = y0; by <= y1; ++by) {
        for (int bz = z0; bz <= z1; ++bz) {
            for (int bx = x0; bx <= x1; ++bx) {
                uint8_t meta = 0;
                uint16_t bid = world_get_block_and_meta(pool, delta, bx, by, bz, &meta);
                if (bid == BlockId::AIR) continue;
                AABB bbs[2];
                int nb = get_block_collision_boxes(reg.blocks[bid], meta, bid, bx, by, bz, bbs);
                for (int bi = 0; bi < nb; ++bi) {
                    const AABB& bb = bbs[bi];
                    if (box.min_x + EPS < bb.max_x && box.max_x - EPS > bb.min_x &&
                        box.min_y + EPS < bb.max_y && box.max_y - EPS > bb.min_y &&
                        box.min_z + EPS < bb.max_z && box.max_z - EPS > bb.min_z) {
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

// Exact Entity.collideBoundingBox + Step-Up (Entity.collide)
MCCUDA_HD Vec3f collide_with_world(
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    const RegistryTables& reg,
    const AABB& box,
    Vec3f move,
    bool on_ground,
    float step_height)
{
    auto sweep_xyz = [&](const AABB& b, Vec3f m) -> Vec3f {
        float dy = sweep_axis_y(pool, delta, reg, b, m.y);
        AABB b1 = b.move(0.0f, dy, 0.0f);
        float dx, dz;
        if (fabsf(m.z) > fabsf(m.x)) {
            dz = sweep_axis_z(pool, delta, reg, b1, m.z);
            AABB b2 = b1.move(0.0f, 0.0f, dz);
            dx = sweep_axis_x(pool, delta, reg, b2, m.x);
        } else {
            dx = sweep_axis_x(pool, delta, reg, b1, m.x);
            AABB b2 = b1.move(dx, 0.0f, 0.0f);
            dz = sweep_axis_z(pool, delta, reg, b2, m.z);
        }
        return {dx, dy, dz};
    };

    Vec3f res = sweep_xyz(box, move);
    bool collided_x = fabsf(move.x - res.x) > 1e-5f;
    bool collided_z = fabsf(move.z - res.z) > 1e-5f;
    bool landed     = (move.y < 0.0f && fabsf(move.y - res.y) > 1e-5f);

    // Vanilla step-up (Entity.collide): if horizontally blocked and grounded/landing, try stepping up by step_height
    if (step_height > 0.0f && (on_ground || landed) && (collided_x || collided_z)) {
        Vec3f step_up = sweep_xyz(box, {move.x, step_height, move.z});
        // Also try lifting straight up first then moving horizontally
        float up_only = sweep_axis_y(pool, delta, reg, box, step_height);
        AABB lifted = box.move(0.0f, up_only, 0.0f);
        Vec3f step_alt = sweep_xyz(lifted, {move.x, 0.0f, move.z});
        step_alt.y = up_only;

        Vec3f best = (step_alt.x * step_alt.x + step_alt.z * step_alt.z >
                      step_up.x * step_up.x + step_up.z * step_up.z) ? step_alt : step_up;

        // Drop back down onto stepped surface
        AABB moved = box.move(best.x, best.y, best.z);
        best.y += sweep_axis_y(pool, delta, reg, moved, -best.y);

        if (best.x * best.x + best.z * best.z > res.x * res.x + res.z * res.z) {
            return best;
        }
    }
    return res;
}

// Exact Player.maybeBackOffFromEdge (prevents sneaking player from walking off ledges)
MCCUDA_HD void apply_sneak_edge_clamp(
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    const RegistryTables& reg,
    const AABB& box,
    float& dx,
    float& dz,
    float step_height)
{
    constexpr float STEP = 0.05f;
    float drop = -(step_height + 0.01f);
    while (dx != 0.0f && !aabb_collides_world(pool, delta, reg, box.move(dx, drop, 0.0f))) {
        if (fabsf(dx) <= STEP) { dx = 0.0f; break; }
        dx += (dx > 0.0f ? -STEP : STEP);
    }
    while (dz != 0.0f && !aabb_collides_world(pool, delta, reg, box.move(0.0f, drop, dz))) {
        if (fabsf(dz) <= STEP) { dz = 0.0f; break; }
        dz += (dz > 0.0f ? -STEP : STEP);
    }
    while (dx != 0.0f && dz != 0.0f && !aabb_collides_world(pool, delta, reg, box.move(dx, drop, dz))) {
        if (fabsf(dx) <= STEP) dx = 0.0f; else dx += (dx > 0.0f ? -STEP : STEP);
        if (fabsf(dz) <= STEP) dz = 0.0f; else dz += (dz > 0.0f ? -STEP : STEP);
    }
}

// ============================================================================
// CombatRules & Player Damage / Armor / Totem Helpers
// ============================================================================

MCCUDA_HD void compute_player_armor(
    const PlayerState& p,
    const RegistryTables& reg,
    float& out_armor,
    float& out_toughness,
    float& out_kb_res)
{
    out_armor = 0.0f;
    out_toughness = 0.0f;
    out_kb_res = 0.0f;
    for (int i = 0; i < mc::ARMOR_SLOTS; ++i) {
        uint16_t iid = p.armor[i].item_id;
        if (iid > 0 && iid < reg.num_items && p.armor[i].count > 0) {
            out_armor     += reg.items[iid].armor;
            out_toughness += reg.items[iid].armor_toughness;
            out_kb_res    += reg.items[iid].kb_resistance;
        }
    }
}

MCCUDA_HD float combat_rules_armor_absorb(float dmg, float armor, float toughness) {
    float f = mc::ARMOR_TOUGHNESS_BASE + toughness / mc::ARMOR_TOUGHNESS_DIV;
    float g = clampf(armor - dmg / f, armor * mc::ARMOR_MIN_RATIO, mc::ARMOR_MAX_EFFECTIVE);
    return dmg * (1.0f - g / mc::ARMOR_PROTECTION_DIV);
}

// Apply damage to player with exact MC 26.3 DamageType, Armor, ALL Protection EPFs
// (Protection, Fire/Blast/Projectile Prot, Feather Falling), Resistance, Absorption & Totem
MCCUDA_HD bool damage_player(
    EnvState& env,
    const RegistryTables& reg,
    float raw_damage,
    bool bypass_armor,
    bool is_fire,
    bool is_fall = false,
    uint8_t dmg_type = mc::DMG_MELEE)
{
    PlayerState& p = env.player;
    if (p.health <= 0.0f || raw_damage <= 0.0f) return false;
    if ((is_fire || dmg_type == mc::DMG_FIRE || dmg_type == mc::DMG_LAVA) &&
        p.effect_ticks[mc::EFF_FIRE_RES] > 0) return false;
    if (dmg_type == mc::DMG_SONIC_BOOM || dmg_type == mc::DMG_VOID ||
        dmg_type == mc::DMG_MAGIC || dmg_type == mc::DMG_WITHER) {
        bypass_armor = true;
    }

    float effective_raw = raw_damage;
    if (p.invuln_time > mc::DAMAGE_COOLDOWN_INVULN) {
        if (raw_damage <= p.last_hurt) return false;
        effective_raw = raw_damage - p.last_hurt;
        p.last_hurt = raw_damage;
    } else {
        p.invuln_time = mc::DAMAGE_COOLDOWN_MAX;
        p.hurt_time   = mc::HURT_DURATION;
        p.last_hurt   = raw_damage;
    }

    float dmg = effective_raw;
    if (!bypass_armor) {
        float armor, tough, kbres;
        compute_player_armor(p, reg, armor, tough, kbres);
        dmg = combat_rules_armor_absorb(dmg, armor, tough);
        // Exact Vanilla Armor.hurtArmor: max(1, floor(rawDamage / 4)) from pre-absorb damage
        int admg = static_cast<int>(effective_raw * 0.25f);
        if (admg < 1) admg = 1;
        for (int i = 0; i < mc::ARMOR_SLOTS; ++i) {
            uint16_t iid = p.armor[i].item_id;
            if (iid > 0 && p.armor[i].count > 0 && reg.items[iid].max_damage > 0) {
                int unb = get_enchant(p.armor[i], ENCH_UNBREAKING);
                if (unb == 0 || env.rng.next_float() >= (0.6f + 0.4f / static_cast<float>(unb + 1))) {
                    p.armor[i].damage += static_cast<uint16_t>(admg);
                    if (p.armor[i].damage >= reg.items[iid].max_damage) {
                        p.armor[i] = {};
                    }
                }
            }
        }
    }

    // Exact Minecraft 26.3 EPF across all 5 Protection enchantments (max 20 EPF = 80% reduction)
    if (dmg_type != mc::DMG_VOID && dmg_type != mc::DMG_SONIC_BOOM) {
        int epf = 0;
        for (int i = 0; i < mc::ARMOR_SLOTS; ++i) {
            if (p.armor[i].count == 0 || p.armor[i].item_id == 0) continue;
            epf += get_enchant(p.armor[i], ENCH_PROTECTION);
            if (is_fall || dmg_type == mc::DMG_FALL)
                epf += get_enchant(p.armor[i], ENCH_FEATHER_FALLING) * 3;
            if (is_fire || dmg_type == mc::DMG_FIRE || dmg_type == mc::DMG_LAVA)
                epf += get_enchant(p.armor[i], ENCH_FIRE_PROTECTION) * 2;
            if (dmg_type == mc::DMG_EXPLOSION)
                epf += get_enchant(p.armor[i], ENCH_BLAST_PROTECTION) * 2;
            if (dmg_type == mc::DMG_PROJECTILE)
                epf += get_enchant(p.armor[i], ENCH_PROJECTILE_PROTECTION) * 2;
        }
        if (epf > 20) epf = 20;
        if (epf > 0) {
            dmg *= (1.0f - static_cast<float>(epf) / 25.0f);
        }
    }

    // Resistance status effect (-20% per level)
    if (p.effect_ticks[mc::EFF_RESISTANCE] > 0) {
        float mult = 1.0f - 0.2f * static_cast<float>(p.effect_amp[mc::EFF_RESISTANCE] + 1);
        dmg *= (mult > 0.0f ? mult : 0.0f);
    }

    if (dmg <= 0.0f) return true;

    // Absorption hearts first
    if (p.absorption > 0.0f) {
        float absorb = (dmg < p.absorption) ? dmg : p.absorption;
        p.absorption -= absorb;
        dmg -= absorb;
    }

    p.health -= dmg;
    env.stats.damage_taken += dmg;
    p.exhaustion = clampf(p.exhaustion + 0.1f, 0.0f, mc::MAX_EXHAUSTION);

    // Totem of Undying check!
    if (p.health <= 0.0f) {
        bool popped = false;
        if (p.offhand.count > 0 && (reg.items[p.offhand.item_id].flags & IF_TOTEM)) {
            p.offhand.count--;
            if (p.offhand.count == 0) p.offhand.item_id = 0;
            popped = true;
        } else if (p.inv[p.selected_slot].count > 0 &&
                   (reg.items[p.inv[p.selected_slot].item_id].flags & IF_TOTEM)) {
            p.inv[p.selected_slot].count--;
            if (p.inv[p.selected_slot].count == 0) p.inv[p.selected_slot].item_id = 0;
            popped = true;
        }
        if (popped) {
            p.health = 1.0f;
            p.fire_ticks = 0;
            p.absorption = 8.0f;
            p.effect_ticks[mc::EFF_REGENERATION] = 900;
            p.effect_amp[mc::EFF_REGENERATION]   = 1;
            p.effect_ticks[mc::EFF_FIRE_RES]     = 800;
            p.effect_amp[mc::EFF_FIRE_RES]       = 0;
        } else {
            p.health = 0.0f;
            env.stats.done = 1; // Dead
        }
    }
    return true;
}

// ============================================================================
// Exact Minecraft 26.3 Player Physics Tick (Movement + Voxel Collision + Fluids + Vitals)
// ============================================================================

MCCUDA_HD_FN void step_player_physics(
    EnvState& env,
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    const RegistryTables& reg,
    const SimConfig& cfg,
    const ActionInput& act)
{
    PlayerState& p = env.player;
    if (p.health <= 0.0f) return;

    // 1. Apply aim rotation
    float dyaw   = clampf(act.delta_yaw, -cfg.max_turn_deg, cfg.max_turn_deg);
    float dpitch = clampf(act.delta_pitch, -cfg.max_turn_deg, cfg.max_turn_deg);
    p.yaw   = wrap_degrees(p.yaw + dyaw);
    p.pitch = clampf(p.pitch + dpitch, -90.0f, 90.0f);

    // 2. Tick timers
    if (p.no_jump_delay > 0) p.no_jump_delay--;
    if (!act.jump) p.no_jump_delay = 0;
    if (p.hurt_time > 0) p.hurt_time--;
    if (p.invuln_time > 0) p.invuln_time--;
    if (p.attack_ticker < 65000) p.attack_ticker++;
    if (p.shield_disable_ticks > 0) p.shield_disable_ticks--;
    if (p.pearl_cooldown > 0) p.pearl_cooldown--;
    if (p.wind_cooldown > 0) p.wind_cooldown--;
    if (p.firework_boost_ticks > 0) p.firework_boost_ticks--;

    // Elytra activation (press jump while airborne, falling, and wearing Elytra in chest slot!)
    bool wearing_elytra = (p.armor[1].count > 0 && p.armor[1].item_id == ItemId::ELYTRA && p.armor[1].damage < 431);
    if (wearing_elytra && act.jump && !p.on_ground && !p.in_water && !p.elytra_gliding && p.vy < 0.0f) {
        p.elytra_gliding = 1;
    }
    if (!wearing_elytra || p.on_ground || p.in_water) {
        p.elytra_gliding = 0;
    }

    // 3. Determine pose & dimensions
    bool want_sneak = (act.sneak != 0) && !p.swimming && !p.elytra_gliding;
    p.sneaking = want_sneak ? 1 : 0;
    float p_height = (p.swimming || p.elytra_gliding) ? mc::PLAYER_HEIGHT_SWIMMING :
                     (p.sneaking ? mc::PLAYER_HEIGHT_CROUCHING : mc::PLAYER_HEIGHT_STANDING);
    float eye_h    = (p.swimming || p.elytra_gliding) ? mc::PLAYER_EYE_SWIMMING :
                     (p.sneaking ? mc::PLAYER_EYE_CROUCHING : mc::PLAYER_EYE_STANDING);

    // Check if standing up would collide with ceiling -> stay crouched
    if (!p.sneaking && !p.swimming) {
        AABB stand_box = AABB::from_entity(p.x, p.y, p.z, mc::PLAYER_WIDTH, mc::PLAYER_HEIGHT_STANDING);
        if (aabb_collides_world(pool, delta, reg, stand_box)) {
            p.sneaking = 1;
            p_height = mc::PLAYER_HEIGHT_CROUCHING;
            eye_h    = mc::PLAYER_EYE_CROUCHING;
        }
    }

    // 4. Fluid & special-block occupancy queries
    int fx = fast_floor(p.x);
    int fy_feet = fast_floor(p.y + 0.05f);
    int fy_mid  = fast_floor(p.y + p_height * 0.5f);
    int fy_eye  = fast_floor(p.y + eye_h);
    int fz = fast_floor(p.z);

    uint8_t mf = 0, mm = 0, me = 0;
    uint16_t b_feet = world_get_block_and_meta(pool, delta, fx, fy_feet, fz, &mf);
    uint16_t b_mid  = world_get_block_and_meta(pool, delta, fx, fy_mid,  fz, &mm);
    uint16_t b_eye  = world_get_block_and_meta(pool, delta, fx, fy_eye,  fz, &me);
    uint16_t b_under = world_get_block(pool, delta, fx, fast_floor(p.y - 0.500001f), fz);
    uint16_t b_below_direct = world_get_block(pool, delta, fx, fast_floor(p.y - 0.05f), fz);

    const BlockProps& bp_feet  = reg.blocks[b_feet];
    const BlockProps& bp_mid   = reg.blocks[b_mid];
    const BlockProps& bp_eye   = reg.blocks[b_eye];
    const BlockProps& bp_under = reg.blocks[b_under];

    p.in_water      = (block_is_waterlogged(bp_feet, mf) || block_is_waterlogged(bp_mid, mm)) ? 1 : 0;
    p.in_lava       = (bp_feet.behavior_class == BEHAVIOR_LAVA  || bp_mid.behavior_class == BEHAVIOR_LAVA)  ? 1 : 0;
    p.eyes_in_water = block_is_waterlogged(bp_eye, me) ? 1 : 0;
    p.on_climbable  = ((bp_feet.flags | bp_mid.flags) & BF_CLIMBABLE) ? 1 : 0;
    p.stuck_cobweb  = (bp_feet.behavior_class == BEHAVIOR_COBWEB || bp_mid.behavior_class == BEHAVIOR_COBWEB) ? 1 : 0;

    if (p.in_water) {
        p.fire_ticks = 0;
        p.fall_distance = 0.0f;
    }

    // 5. Sprint logic (MC 26.3: requires forward > 0, food > 6, not sneaking, not using item, not horz collided)
    bool can_sprint = (!cfg.enable_hunger || p.food_level > mc::SPRINT_MIN_FOOD) &&
                      !p.sneaking && (p.use_mode == 0) && (act.forward > 0);
    if (act.sprint && can_sprint && !p.horizontal_collision) {
        p.sprinting = 1;
    } else if (!can_sprint || p.horizontal_collision) {
        p.sprinting = 0;
    }
    p.swimming = (p.in_water && p.sprinting && p.eyes_in_water) ? 1 : 0;

    // 6. Compute exact MC 26.3 input vector (LocalPlayer.modifyInputSpeedForSquareMovement)
    // Bytecode verbatim: unit = v / len; distToSquare = 1 / max(|unit.x|, |unit.y|);
    // scaled = unit * min(len * distToSquare, 1.0f) -> diagonal walk = 4.405 m/s vs straight = 4.317 m/s!
    float raw_fwd = static_cast<float>(clampi(act.forward, -1, 1));
    float raw_str = static_cast<float>(clampi(act.strafe, -1, 1));
    float in_len = sqrtf(raw_fwd * raw_fwd + raw_str * raw_str);
    if (in_len > 1.0f) {
        raw_fwd /= in_len;
        raw_str /= in_len;
    }
    float mult = mc::INPUT_SCALE;
    if (p.sneaking) {
        int ss = (p.armor[2].count > 0) ? get_enchant(p.armor[2], ENCH_SWIFT_SNEAK) : 0;
        mult *= (mc::SNEAKING_SPEED_MULT + 0.15f * static_cast<float>(ss));
    }
    if (p.use_mode != 0) mult *= mc::ITEM_USE_SPEED_MULT;

    float xxa = raw_str * mult;
    float zza = raw_fwd * mult;

    // Exact LocalPlayer.modifyInputSpeedForSquareMovement(Vec2)
    float cur_l = sqrtf(xxa * xxa + zza * zza);
    if (cur_l > 1e-7f) {
        float ux = xxa / cur_l;
        float uz = zza / cur_l;
        float max_u = fmaxf(fabsf(ux), fabsf(uz));
        float dist_to_sq = (max_u > 1e-7f) ? (1.0f / max_u) : 1.0f;
        float final_l = fminf(cur_l * dist_to_sq, 1.0f);
        xxa = ux * final_l;
        zza = uz * final_l;
    }

    // 7. Near-zero velocity clamp (LivingEntity.aiStep)
    if (p.vx * p.vx + p.vz * p.vz < mc::PLAYER_HORZ_STOP_SQR) {
        p.vx = 0.0f;
        p.vz = 0.0f;
    }
    if (fabsf(p.vy) < mc::ENTITY_VERT_STOP) {
        p.vy = 0.0f;
    }

    // 8. Jump / Fluid Swim Up (LivingEntity.aiStep)
    float jump_str = mc::JUMP_STRENGTH * bp_under.jump_factor;
    if (p.effect_ticks[mc::EFF_JUMP_BOOST] > 0) {
        jump_str += 0.1f * static_cast<float>(p.effect_amp[mc::EFF_JUMP_BOOST] + 1);
    }

    if (act.jump) {
        if (p.in_water || p.in_lava) {
            p.vy += mc::WATER_SWIM_UP_BOOST;
        } else if (p.on_ground && p.no_jump_delay == 0) {
            p.vy = fmaxf(jump_str, p.vy);
            if (p.sprinting) {
                float rad = p.yaw * mc::DEG_TO_RAD;
                p.vx -= sinf(rad) * mc::SPRINT_JUMP_BOOST;
                p.vz += cosf(rad) * mc::SPRINT_JUMP_BOOST;
                p.exhaustion = clampf(p.exhaustion + 0.2f, 0.0f, mc::MAX_EXHAUSTION);
            } else {
                p.exhaustion = clampf(p.exhaustion + 0.05f, 0.0f, mc::MAX_EXHAUSTION);
            }
            p.no_jump_delay = mc::JUMP_COOLDOWN_TICKS;
            // Exact MC 26.3 LivingEntity.jumpFromGround: does NOT clear on_ground here!
            // on_ground remains true during travelInAir() on the jump tick and is cleared by Entity.move().
        }
    }

    // Effective movement speed attribute + Soul Speed + Vehicle Speed
    float move_speed = mc::BASE_MOVEMENT_SPEED;
    if (p.sprinting) move_speed *= (1.0f + mc::SPRINT_SPEED_MULT);
    if (p.effect_ticks[mc::EFF_SPEED] > 0) {
        move_speed *= (1.0f + 0.2f * static_cast<float>(p.effect_amp[mc::EFF_SPEED] + 1));
    }
    if (p.effect_ticks[mc::EFF_SLOWNESS] > 0) {
        float m = 1.0f - 0.15f * static_cast<float>(p.effect_amp[mc::EFF_SLOWNESS] + 1);
        move_speed *= (m > 0.0f ? m : 0.0f);
    }
    // Soul Speed I-III on Soul Sand / Soul Soil
    if (bp_under.behavior_class == BEHAVIOR_SOUL_SAND || b_under == BlockId::SOUL_SOIL) {
        int ssp = (p.armor[3].count > 0) ? get_enchant(p.armor[3], ENCH_SOUL_SPEED) : 0;
        if (ssp > 0) move_speed *= (1.0f + 0.3f + 0.105f * static_cast<float>(ssp));
    }
    // Frost Walker I-II freezes water under boots into Frosted Ice!
    if (p.on_ground && p.armor[3].count > 0) {
        int fw = get_enchant(p.armor[3], ENCH_FROST_WALKER);
        if (fw > 0) {
            int rad = fw + 1;
            int by_w = fast_floor(p.y - 0.5f);
            for (int dx = -rad; dx <= rad; ++dx)
                for (int dz = -rad; dz <= rad; ++dz)
                    if (world_get_block(pool, delta, fx + dx, by_w, fz + dz) == BlockId::WATER &&
                        world_get_block(pool, delta, fx + dx, by_w + 1, fz + dz) == BlockId::AIR)
                        world_set_block(pool, delta, fx + dx, by_w, fz + dz, BlockId::FROSTED_ICE, 0);
        }
    }
    // Vehicle Riding (1 = Boat on water/ice, 2 = Minecart on rails)
    if (p.riding_vehicle == 1) {
        move_speed *= (p.in_water || bp_under.behavior_class == BEHAVIOR_ICE) ? 1.85f : 0.45f;
    } else if (p.riding_vehicle == 2) {
        if (b_feet == BlockId::POWERED_RAIL || b_feet == BlockId::RAIL) move_speed *= 1.8f;
    }

    // Rotate input by yaw (Entity.moveRelative)
    auto apply_relative_accel = [&](float accel) {
        float l2 = xxa * xxa + zza * zza;
        if (l2 < 1e-7f) return;
        float inv = (l2 > 1.0f) ? (accel / sqrtf(l2)) : accel;
        float sx = xxa * inv;
        float sz = zza * inv;
        float rad = p.yaw * mc::DEG_TO_RAD;
        float s = sinf(rad);
        float c = cosf(rad);
        p.vx += sx * c - sz * s;
        p.vz += sz * c + sx * s;
    };

    float prev_x = p.x, prev_y = p.y, prev_z = p.z;
    float prev_vy = p.vy;

    // 9. Travel branches: Elytra Fall-Flying / Water / Lava / Air+Ground
    if (p.elytra_gliding) {
        // Exact Minecraft LivingEntity.travelFallFlying aerodynamic lift & pitch-energy conversion!
        Vec3f look = view_vector(p.pitch, p.yaw);
        float pitch_rad = p.pitch * mc::DEG_TO_RAD;
        float look_h = sqrtf(look.x * look.x + look.z * look.z);
        float vel_h  = sqrtf(p.vx * p.vx + p.vz * p.vz);
        float cos_p  = cosf(pitch_rad);
        float cos_p2 = cos_p * cos_p;

        p.vy += mc::GRAVITY * (-1.0f + cos_p2 * 0.75f);
        if (p.vy < 0.0f && look_h > 0.0f) {
            float lift = p.vy * -0.1f * cos_p2;
            p.vy += lift;
            p.vx += look.x * lift / look_h;
            p.vz += look.z * lift / look_h;
        }
        if (pitch_rad < 0.0f && look_h > 0.0f) {
            float boost = vel_h * -sinf(pitch_rad) * 0.04f;
            p.vy += boost * 3.2f;
            p.vx -= look.x * boost / look_h;
            p.vz -= look.z * boost / look_h;
        }
        if (look_h > 0.0f) {
            p.vx += (look.x / look_h * vel_h - p.vx) * 0.1f;
            p.vz += (look.z / look_h * vel_h - p.vz) * 0.1f;
        }
        if (p.firework_boost_ticks > 0) {
            p.vx += look.x * 0.1f + (look.x * 1.5f - p.vx) * 0.5f;
            p.vy += look.y * 0.1f + (look.y * 1.5f - p.vy) * 0.5f;
            p.vz += look.z * 0.1f + (look.z * 1.5f - p.vz) * 0.5f;
        }
        p.vx *= 0.99f; p.vy *= 0.98f; p.vz *= 0.99f;

        float pre_h = sqrtf(p.vx * p.vx + p.vz * p.vz);
        AABB box = AABB::from_entity(p.x, p.y, p.z, mc::PLAYER_WIDTH, p_height);
        Vec3f actual = collide_with_world(pool, delta, reg, box, {p.vx, p.vy, p.vz}, false, 0.0f);
        p.x += actual.x; p.y += actual.y; p.z += actual.z;
        p.horizontal_collision = (fabsf(p.vx - actual.x) > 1e-5f || fabsf(p.vz - actual.z) > 1e-5f) ? 1 : 0;
        p.vertical_collision   = (fabsf(p.vy - actual.y) > 1e-5f) ? 1 : 0;
        p.on_ground            = (p.vy < 0.0f && p.vertical_collision) ? 1 : 0;

        // Kinetic wall crash damage (exact vanilla: (pre_h - post_h) * 10 - 3)
        if (p.horizontal_collision) {
            float post_h = sqrtf(actual.x * actual.x + actual.z * actual.z);
            float k_dmg = (pre_h - post_h) * 10.0f - 3.0f;
            if (k_dmg > 0.0f) damage_player(env, reg, k_dmg, false, false, false, mc::DMG_KINETIC);
            p.vx = 0.0f; p.vz = 0.0f;
        }
        if (p.on_ground) {
            p.elytra_gliding = 0;
            p.vy = 0.0f;
        }
        // Elytra durability wear (1 per 20 ticks, respecting Unbreaking)
        if ((env.episode_tick % 20) == 0 && p.armor[1].count > 0) {
            int unb = get_enchant(p.armor[1], ENCH_UNBREAKING);
            if (unb == 0 || env.rng.next_int(unb + 1) == 0) p.armor[1].damage++;
        }
    } else if (p.in_water) {
        int ds = (p.armor[3].count > 0) ? get_enchant(p.armor[3], ENCH_DEPTH_STRIDER) : 0;
        float ds_f = static_cast<float>(ds > 3 ? 3 : ds) / 3.0f;
        float drag_h = p.sprinting ? mc::WATER_SPRINT_DRAG_HORZ : mc::WATER_DRAG_HORZ;
        float w_accel = lerpf(ds_f, mc::WATER_ACCEL, move_speed);
        apply_relative_accel(w_accel);

        // Bubble Columns! (Soul Sand = upward lift, Magma = downward pull + air refill)
        if (b_below_direct == BlockId::SOUL_SAND) {
            p.vy = fminf(0.7f, p.vy + 0.06f);
            p.air_supply = mc::MAX_AIR_SUPPLY;
        } else if (b_below_direct == BlockId::MAGMA_BLOCK) {
            p.vy = fmaxf(-0.3f, p.vy - 0.03f);
            p.air_supply = mc::MAX_AIR_SUPPLY;
        }

        // Fluid flow vector push (flowing water meta > 0 pushes toward higher meta/lower level)
        uint8_t fmeta = 0;
        world_get_block_and_meta(pool, delta, fx, fy_feet, fz, &fmeta);
        if ((fmeta & 7u) > 0) {
            const int hdx[4] = {1, -1, 0, 0};
            const int hdz[4] = {0, 0, 1, -1};
            for (int d = 0; d < 4; ++d) {
                uint8_t nm = 0;
                uint16_t nb = world_get_block_and_meta(pool, delta, fx + hdx[d], fy_feet, fz + hdz[d], &nm);
                if (nb == BlockId::WATER && (nm & 7u) > (fmeta & 7u)) {
                    p.vx += static_cast<float>(hdx[d]) * 0.014f;
                    p.vz += static_cast<float>(hdz[d]) * 0.014f;
                }
            }
        }

        if (p.swimming) {
            Vec3f look = view_vector(p.pitch, p.yaw);
            p.vy += (look.y - p.vy) * 0.1f;
        }
        AABB box = AABB::from_entity(p.x, p.y, p.z, mc::PLAYER_WIDTH, p_height);
        Vec3f actual = collide_with_world(pool, delta, reg, box, {p.vx, p.vy, p.vz}, p.on_ground != 0, mc::STEP_HEIGHT);
        p.x += actual.x; p.y += actual.y; p.z += actual.z;
        p.horizontal_collision = (fabsf(p.vx - actual.x) > 1e-5f || fabsf(p.vz - actual.z) > 1e-5f) ? 1 : 0;
        p.vertical_collision   = (fabsf(p.vy - actual.y) > 1e-5f) ? 1 : 0;
        p.on_ground            = (p.vy < 0.0f && p.vertical_collision) ? 1 : 0;
        if (p.horizontal_collision && act.jump) p.vy = 0.3f; // Exit water onto shore!
        if (fabsf(p.vx - actual.x) > 1e-5f) p.vx = 0.0f;
        if (fabsf(p.vz - actual.z) > 1e-5f) p.vz = 0.0f;
        if (p.vertical_collision) p.vy = 0.0f;

        p.vx *= drag_h;
        p.vy *= mc::WATER_DRAG_VERT;
        p.vz *= drag_h;
        if (!p.swimming) p.vy -= mc::GRAVITY * mc::WATER_GRAVITY_FACTOR;
    } else if (p.in_lava) {
        apply_relative_accel(mc::LAVA_ACCEL);
        AABB box = AABB::from_entity(p.x, p.y, p.z, mc::PLAYER_WIDTH, p_height);
        Vec3f actual = collide_with_world(pool, delta, reg, box, {p.vx, p.vy, p.vz}, p.on_ground != 0, mc::STEP_HEIGHT);
        p.x += actual.x; p.y += actual.y; p.z += actual.z;
        p.horizontal_collision = (fabsf(p.vx - actual.x) > 1e-5f || fabsf(p.vz - actual.z) > 1e-5f) ? 1 : 0;
        p.vertical_collision   = (fabsf(p.vy - actual.y) > 1e-5f) ? 1 : 0;
        p.on_ground            = (p.vy < 0.0f && p.vertical_collision) ? 1 : 0;
        if (p.horizontal_collision && act.jump) p.vy = 0.3f;
        if (fabsf(p.vx - actual.x) > 1e-5f) p.vx = 0.0f;
        if (fabsf(p.vz - actual.z) > 1e-5f) p.vz = 0.0f;
        if (p.vertical_collision) p.vy = 0.0f;

        p.vx *= mc::LAVA_DRAG;
        p.vy *= mc::LAVA_DRAG;
        p.vz *= mc::LAVA_DRAG;
        p.vy -= mc::GRAVITY * mc::LAVA_GRAVITY_FACTOR;
    } else {
        // Exact LivingEntity.travelInAir
        float block_fric = p.on_ground ? bp_under.friction : 1.0f;
        float drag_h = block_fric * mc::AIR_DRAG_HORZ;
        float friction_inv = 0.21600002f / (block_fric * block_fric * block_fric);
        float accel = p.on_ground ? (move_speed * friction_inv)
                                  : (p.sprinting ? mc::AIR_SPRINT_FLYING_SPEED : mc::AIR_FLYING_SPEED);

        apply_relative_accel(accel);

        // Ladder / Vine climbing (LivingEntity.handleRelativeFrictionAndCalculateMovement)
        if (p.on_climbable) {
            p.vx = clampf(p.vx, -mc::LADDER_MAX_HORZ_SPEED, mc::LADDER_MAX_HORZ_SPEED);
            p.vz = clampf(p.vz, -mc::LADDER_MAX_HORZ_SPEED, mc::LADDER_MAX_HORZ_SPEED);
            p.fall_distance = 0.0f;
            if (p.vy < mc::LADDER_MAX_FALL_SPEED) p.vy = mc::LADDER_MAX_FALL_SPEED;
            if (p.sneaking && p.vy < 0.0f) p.vy = 0.0f;
            if (act.jump || p.horizontal_collision) p.vy = mc::LADDER_CLIMB_SPEED;
        }

        // Cobweb / Berry bush slowdown
        float mv_x = p.vx, mv_y = p.vy, mv_z = p.vz;
        if (p.stuck_cobweb) {
            mv_x *= mc::COBWEB_STUCK_XZ;
            mv_y *= mc::COBWEB_STUCK_Y;
            mv_z *= mc::COBWEB_STUCK_XZ;
            p.vx = 0.0f; p.vy = 0.0f; p.vz = 0.0f;
            p.fall_distance = 0.0f;
        } else if (bp_feet.behavior_class == BEHAVIOR_SWEET_BERRY) {
            mv_x *= mc::BERRY_STUCK_XZ;
            mv_y *= mc::BERRY_STUCK_Y;
            mv_z *= mc::BERRY_STUCK_XZ;
        }

        AABB box = AABB::from_entity(p.x, p.y, p.z, mc::PLAYER_WIDTH, p_height);

        // Sneak edge clamping (Player.maybeBackOffFromEdge)
        if (p.sneaking && p.on_ground && mv_y <= 0.0f) {
            apply_sneak_edge_clamp(pool, delta, reg, box, mv_x, mv_z, mc::STEP_HEIGHT);
        }

        Vec3f actual = collide_with_world(pool, delta, reg, box, {mv_x, mv_y, mv_z}, p.on_ground != 0, mc::STEP_HEIGHT);
        p.x += actual.x;
        p.y += actual.y;
        p.z += actual.z;

        bool hit_x = fabsf(mv_x - actual.x) > 1e-5f;
        bool hit_y = fabsf(mv_y - actual.y) > 1e-5f;
        bool hit_z = fabsf(mv_z - actual.z) > 1e-5f;
        p.horizontal_collision = (hit_x || hit_z) ? 1 : 0;
        p.vertical_collision   = hit_y ? 1 : 0;
        if (mv_y < 0.0f) {
            p.on_ground = hit_y ? 1 : 0;
        } else if (mv_y == 0.0f) {
            // Preserve exact ground state on zero-vy frames (e.g. immediately after teleport/respawn)
            AABB box_now = AABB::from_entity(p.x, p.y, p.z, mc::PLAYER_WIDTH, p_height);
            p.on_ground = (fabsf(sweep_axis_y(pool, delta, reg, box_now, -1e-3f)) < 1e-4f) ? 1 : 0;
        } else {
            p.on_ground = 0;
        }

        if (hit_x) p.vx = 0.0f;
        if (hit_z) p.vz = 0.0f;

        // Slime block bounce!
        uint16_t land_block = world_get_block(pool, delta, fast_floor(p.x), fast_floor(p.y - 0.05f), fast_floor(p.z));
        uint8_t land_beh = reg.blocks[land_block].behavior_class;
        if (hit_y) {
            if (p.on_ground && land_beh == BEHAVIOR_SLIME && !p.sneaking && prev_vy < -0.1f) {
                p.vy = -prev_vy;
                p.on_ground = 0;
                p.fall_distance = 0.0f;
            } else if (p.on_ground && land_beh == BEHAVIOR_BED && !p.sneaking && prev_vy < -0.1f) {
                p.vy = -prev_vy * 0.66f;
            } else {
                p.vy = 0.0f;
            }
        }

        // Soul Sand / Honey Block speed factor
        float sf = reg.blocks[land_block].speed_factor;
        if (p.on_ground && sf < 1.0f) {
            p.vx *= sf;
            p.vz *= sf;
        }

        // Gravity, Levitation, Slow Falling & Drag
        if (p.effect_ticks[mc::EFF_LEVITATION] > 0) {
            float target_vy = 0.05f * static_cast<float>(p.effect_amp[mc::EFF_LEVITATION] + 1);
            p.vy += (target_vy - p.vy) * 0.2f;
            p.fall_distance = 0.0f;
        } else {
            float grav = (p.effect_ticks[mc::EFF_SLOW_FALLING] > 0 && p.vy <= 0.0f) ? 0.01f : mc::GRAVITY;
            if (p.effect_ticks[mc::EFF_SLOW_FALLING] > 0) p.fall_distance = 0.0f;
            p.vy -= grav;
        }
        p.vy *= mc::VERTICAL_DRAG;
        p.vx *= drag_h;
        p.vz *= drag_h;
    }

    // Keep player inside world X/Z bounds (real +-30M World Border when streaming, or fixed box in unit tests)
    float min_x = world_min_x(pool, 0.5f);
    float max_x = world_max_x(pool, 0.5f);
    float min_z = world_min_z(pool, 0.5f);
    float max_z = world_max_z(pool, 0.5f);
    if (p.x < min_x) { p.x = min_x; p.vx = 0.0f; }
    if (p.x > max_x) { p.x = max_x; p.vx = 0.0f; }
    if (p.z < min_z) { p.z = min_z; p.vz = 0.0f; }
    if (p.z > max_z) { p.z = max_z; p.vz = 0.0f; }

    // 10. Fall Distance & Fall Damage (LivingEntity.checkFallDamage)
    float dy_moved = p.y - prev_y;
    if (dy_moved < 0.0f && !p.in_water && !p.on_climbable) {
        p.fall_distance -= dy_moved;
    } else if (dy_moved > 0.0f) {
        p.fall_distance = 0.0f;
    }
    if (p.on_ground) {
        if (p.fall_distance > mc::SAFE_FALL_DISTANCE) {
            uint16_t land_b = world_get_block(pool, delta, fast_floor(p.x), fast_floor(p.y - 0.05f), fast_floor(p.z));
            uint8_t lbeh = reg.blocks[land_b].behavior_class;
            float fmult = 1.0f;
            if (lbeh == BEHAVIOR_SLIME) fmult = 0.0f;
            else if (lbeh == BEHAVIOR_HAY || lbeh == BEHAVIOR_HONEY) fmult = 0.2f;
            else if (lbeh == BEHAVIOR_BED) fmult = 0.5f;

            // Exact MC 26.3 LivingEntity.calculateFallDamage: floor((fallDist + 1e-6 - safeFall - jumpBoost) * mult)
            float safe_fall = mc::SAFE_FALL_DISTANCE;
            if (p.effect_ticks[mc::EFF_JUMP_BOOST] > 0) {
                safe_fall += static_cast<float>(p.effect_amp[mc::EFF_JUMP_BOOST] + 1);
            }
            float fall_power = p.fall_distance + 1e-6f - safe_fall;
            float fall_dmg = (fall_power > 0.0f) ? floorf(fall_power * fmult) : 0.0f;
            if (fall_dmg > 0.0f) {
                damage_player(env, reg, fall_dmg, true, false, true);
            }
        }
        p.fall_distance = 0.0f;
    }

    // 11. Environmental Hazards (Drowning + Respiration, Lava, Fire, Powder Snow Freezing, Cactus, Magma, Suffocation, Void)
    if (p.eyes_in_water && p.effect_ticks[mc::EFF_WATER_BREATH] == 0) {
        int resp = (p.armor[0].count > 0) ? get_enchant(p.armor[0], ENCH_RESPIRATION) : 0;
        if (resp == 0 || env.rng.next_int(resp + 1) == 0) {
            p.air_supply--;
        }
        if (p.air_supply <= -20) {
            p.air_supply = 0;
            damage_player(env, reg, 2.0f, true, false, false, mc::DMG_DROWN);
        }
    } else {
        p.air_supply = clampi(p.air_supply + 4, 0, mc::MAX_AIR_SUPPLY);
    }

    // Powder Snow Freezing (140 ticks -> 1.0 freeze dmg every 40 ticks unless wearing Leather armor!)
    bool in_powder_snow = (bp_feet.behavior_class == BEHAVIOR_POWDER_SNOW || bp_mid.behavior_class == BEHAVIOR_POWDER_SNOW);
    bool wearing_leather = (p.armor[3].item_id == ItemId::LEATHER_BOOTS || p.armor[1].item_id == ItemId::LEATHER_CHESTPLATE);
    if (in_powder_snow && !wearing_leather) {
        if (p.freeze_ticks < 140) p.freeze_ticks++;
        if (p.freeze_ticks >= 140 && (env.episode_tick % 40) == 0) {
            damage_player(env, reg, 1.0f, true, false, false, mc::DMG_FREEZE);
        }
    } else if (p.freeze_ticks > 0) {
        p.freeze_ticks = static_cast<int16_t>(p.freeze_ticks > 2 ? p.freeze_ticks - 2 : 0);
    }

    if (p.in_lava) {
        if (p.fire_ticks < 300) p.fire_ticks = 300;
        damage_player(env, reg, 4.0f, false, true, false, mc::DMG_LAVA);
    }
    if (bp_feet.behavior_class == BEHAVIOR_FIRE || bp_feet.behavior_class == BEHAVIOR_CAMPFIRE) {
        if (p.fire_ticks < 160) p.fire_ticks = 160;
        damage_player(env, reg, 1.0f, false, true, false, mc::DMG_FIRE);
    }
    if (p.fire_ticks > 0) {
        // Fire Protection reduces burn duration!
        int fprot = 0;
        for (int i = 0; i < mc::ARMOR_SLOTS; ++i)
            if (p.armor[i].count > 0) fprot = (get_enchant(p.armor[i], ENCH_FIRE_PROTECTION) > fprot) ? get_enchant(p.armor[i], ENCH_FIRE_PROTECTION) : fprot;
        p.fire_ticks -= (1 + (fprot >= 3 ? 1 : 0));
        if (p.fire_ticks < 0) p.fire_ticks = 0;
        if (p.fire_ticks > 0 && (p.fire_ticks % 20) == 0) {
            damage_player(env, reg, 1.0f, true, true, false, mc::DMG_FIRE);
        }
    }
    if (reg.blocks[b_below_direct].behavior_class == BEHAVIOR_MAGMA && p.on_ground && !p.sneaking) {
        damage_player(env, reg, 1.0f, false, true, false, mc::DMG_FIRE);
    }
    if (bp_feet.behavior_class == BEHAVIOR_CACTUS || bp_mid.behavior_class == BEHAVIOR_CACTUS) {
        damage_player(env, reg, 1.0f, false, false, false, mc::DMG_MELEE);
    }
    if (bp_eye.flags & BF_FULL_CUBE) {
        damage_player(env, reg, 1.0f, true, false, false, mc::DMG_SUFFOCATE);
    }
    if (p.y < -4.0f) {
        damage_player(env, reg, 4.0f, true, false, false, mc::DMG_VOID);
    }

    // 12. Exhaustion from horizontal movement & FoodData tick
    if (cfg.enable_hunger) {
        float hdist = sqrtf((p.x - prev_x) * (p.x - prev_x) + (p.z - prev_z) * (p.z - prev_z));
        if (p.sprinting && p.on_ground) {
            p.exhaustion = clampf(p.exhaustion + hdist * 0.1f, 0.0f, mc::MAX_EXHAUSTION);
        } else if (p.swimming) {
            p.exhaustion = clampf(p.exhaustion + hdist * 0.01f, 0.0f, mc::MAX_EXHAUSTION);
        }

        if (p.exhaustion > mc::EXHAUSTION_THRESH) {
            p.exhaustion -= mc::EXHAUSTION_THRESH;
            if (p.saturation > 0.0f) {
                p.saturation = fmaxf(p.saturation - 1.0f, 0.0f);
            } else if (cfg.difficulty > 0) {
                p.food_level = static_cast<int8_t>(p.food_level > 0 ? p.food_level - 1 : 0);
            }
        }

        if (p.food_level >= 20 && p.saturation > 0.0f && p.health < p.max_health) {
            p.regen_timer++;
            if (p.regen_timer >= mc::FAST_REGEN_TICKS) {
                float heal = fminf(p.saturation, 6.0f) / 6.0f;
                p.health = fminf(p.max_health, p.health + heal);
                p.exhaustion = clampf(p.exhaustion + fminf(p.saturation, 6.0f), 0.0f, mc::MAX_EXHAUSTION);
                p.regen_timer = 0;
            }
        } else if (p.food_level >= 18 && p.health < p.max_health) {
            p.regen_timer++;
            if (p.regen_timer >= mc::SLOW_REGEN_TICKS) {
                p.health = fminf(p.max_health, p.health + 1.0f);
                p.exhaustion = clampf(p.exhaustion + 6.0f, 0.0f, mc::MAX_EXHAUSTION);
                p.regen_timer = 0;
            }
        } else if (p.food_level <= 0) {
            p.regen_timer++;
            if (p.regen_timer >= mc::STARVE_TICKS) {
                float min_hp = (cfg.difficulty == 3) ? 0.0f : (cfg.difficulty == 2 ? 1.0f : 10.0f);
                if (p.health > min_hp) {
                    damage_player(env, reg, 1.0f, true, false);
                }
                p.regen_timer = 0;
            }
        } else {
            p.regen_timer = 0;
        }
    }

    // 13. Status Effects Tick
    for (int e = 0; e < mc::EFF_NUM; ++e) {
        if (p.effect_ticks[e] > 0) {
            int amp = p.effect_amp[e];
            if (e == mc::EFF_REGENERATION) {
                int rate = 50 >> amp;
                if (rate < 1) rate = 1;
                if ((p.effect_ticks[e] % rate) == 0 && p.health < p.max_health) {
                    p.health = fminf(p.max_health, p.health + 1.0f);
                }
            } else if (e == mc::EFF_POISON) {
                int rate = 25 >> amp;
                if (rate < 1) rate = 1;
                if ((p.effect_ticks[e] % rate) == 0 && p.health > 1.0f) {
                    damage_player(env, reg, 1.0f, true, false, false, mc::DMG_MAGIC);
                }
            } else if (e == mc::EFF_WITHER) {
                int rate = 40 >> amp;
                if (rate < 1) rate = 1;
                if ((p.effect_ticks[e] % rate) == 0) {
                    damage_player(env, reg, 1.0f, true, false, false, mc::DMG_WITHER);
                }
            } else if (e == mc::EFF_HUNGER) {
                p.exhaustion = clampf(p.exhaustion + 0.005f * static_cast<float>(amp + 1), 0.0f, mc::MAX_EXHAUSTION);
            }
            p.effect_ticks[e]--;
        }
    }
}

} // namespace mccuda
