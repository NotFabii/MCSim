#pragma once

#include "mccuda/constants.hpp"
#include "mccuda/math_utils.hpp"
#include "mccuda/registry_types.hpp"
#include "mccuda/generated/ids.hpp"
#include "mccuda/world.hpp"
#include "mccuda/state.hpp"
#include "mccuda/physics.hpp"
#include "mccuda/redstone.hpp"
#include "mccuda/dimensions.hpp"
#include <cmath>

namespace mccuda {

// ============================================================================
// Exact DDA Voxel Raycast (Minecraft ClipContext, up to 4.5 blocks)
// ============================================================================

struct BlockHit {
    int16_t  bx, by, bz;
    int8_t   nx, ny, nz;
    float    dist;
    uint16_t block_id;
    uint8_t  hit;
};

MCCUDA_HD_FN BlockHit raycast_voxel(
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    const RegistryTables& reg,
    float ox, float oy, float oz,
    float dx, float dy, float dz,
    float max_dist,
    bool hit_fluids = false)
{
    BlockHit res{};
    res.dist = max_dist;

    int x = fast_floor(ox);
    int y = fast_floor(oy);
    int z = fast_floor(oz);

    int step_x = (dx > 0.0f) ? 1 : (dx < 0.0f ? -1 : 0);
    int step_y = (dy > 0.0f) ? 1 : (dy < 0.0f ? -1 : 0);
    int step_z = (dz > 0.0f) ? 1 : (dz < 0.0f ? -1 : 0);

    float t_delta_x = (step_x != 0) ? fabsf(1.0f / dx) : 1e30f;
    float t_delta_y = (step_y != 0) ? fabsf(1.0f / dy) : 1e30f;
    float t_delta_z = (step_z != 0) ? fabsf(1.0f / dz) : 1e30f;

    float next_x = (step_x > 0) ? (static_cast<float>(x + 1) - ox) : (ox - static_cast<float>(x));
    float next_y = (step_y > 0) ? (static_cast<float>(y + 1) - oy) : (oy - static_cast<float>(y));
    float next_z = (step_z > 0) ? (static_cast<float>(z + 1) - oz) : (oz - static_cast<float>(z));

    float t_max_x = (step_x != 0) ? next_x * t_delta_x : 1e30f;
    float t_max_y = (step_y != 0) ? next_y * t_delta_y : 1e30f;
    float t_max_z = (step_z != 0) ? next_z * t_delta_z : 1e30f;

    int8_t nx = 0, ny = 0, nz = 0;
    float t = 0.0f;

    for (int iter = 0; iter < 32; ++iter) {
        if (world_in_bounds(pool, x, y, z)) {
            uint8_t meta = 0;
            uint16_t bid = world_get_block_and_meta(pool, delta, x, y, z, &meta);
            const BlockProps& bp = reg.blocks[bid];
            bool selectable = !(bp.flags & BF_AIR) &&
                              (hit_fluids || !(bp.flags & BF_LIQUID));
            if (selectable) {
                res.bx = static_cast<int16_t>(x);
                res.by = static_cast<int16_t>(y);
                res.bz = static_cast<int16_t>(z);
                res.nx = nx; res.ny = ny; res.nz = nz;
                res.dist = t;
                res.block_id = bid;
                res.hit = 1;
                return res;
            }
        }
        if (t_max_x < t_max_y && t_max_x < t_max_z) {
            t = t_max_x;
            t_max_x += t_delta_x;
            x += step_x;
            nx = static_cast<int8_t>(-step_x); ny = 0; nz = 0;
        } else if (t_max_y < t_max_z) {
            t = t_max_y;
            t_max_y += t_delta_y;
            y += step_y;
            nx = 0; ny = static_cast<int8_t>(-step_y); nz = 0;
        } else {
            t = t_max_z;
            t_max_z += t_delta_z;
            z += step_z;
            nx = 0; ny = 0; nz = static_cast<int8_t>(-step_z);
        }
        if (t > max_dist) break;
    }
    return res;
}

// ============================================================================
// Inventory & Item Drop Helpers
// ============================================================================

MCCUDA_HD int inv_add_item(PlayerState& p, const RegistryTables& reg, uint16_t item_id, int count) {
    if (item_id == 0 || item_id >= reg.num_items || count <= 0) return count;
    int max_s = reg.items[item_id].max_stack;
    if (max_s < 1) max_s = 1;

    // 1. Merge into existing stacks
    for (int i = 0; i < mc::INV_SLOTS && count > 0; ++i) {
        if (p.inv[i].item_id == item_id && p.inv[i].count < max_s) {
            int add = max_s - p.inv[i].count;
            if (add > count) add = count;
            p.inv[i].count += static_cast<uint8_t>(add);
            count -= add;
        }
    }
    // 2. Fill empty slots
    for (int i = 0; i < mc::INV_SLOTS && count > 0; ++i) {
        if (p.inv[i].item_id == 0 || p.inv[i].count == 0) {
            int add = (count < max_s) ? count : max_s;
            p.inv[i].item_id = item_id;
            p.inv[i].count   = static_cast<uint8_t>(add);
            p.inv[i].damage  = 0;
            count -= add;
        }
    }
    return count; // Remaining unadded count
}

MCCUDA_HD int inv_count_matching(
    const PlayerState& p,
    const RegistryTables& reg,
    uint16_t item_id,
    uint8_t tag_bit)
{
    int total = 0;
    uint64_t bit = (1ULL << tag_bit);
    for (int i = 0; i < mc::INV_SLOTS; ++i) {
        if (p.inv[i].count == 0 || p.inv[i].item_id == 0) continue;
        if (item_id != 0xFFFF) {
            if (p.inv[i].item_id == item_id) total += p.inv[i].count;
        } else {
            if (reg.items[p.inv[i].item_id].tag_mask & bit) total += p.inv[i].count;
        }
    }
    return total;
}

MCCUDA_HD void inv_consume_matching(
    PlayerState& p,
    const RegistryTables& reg,
    uint16_t item_id,
    uint8_t tag_bit,
    int count)
{
    uint64_t bit = (1ULL << tag_bit);
    for (int i = 0; i < mc::INV_SLOTS && count > 0; ++i) {
        if (p.inv[i].count == 0 || p.inv[i].item_id == 0) continue;
        bool match = (item_id != 0xFFFF)
                     ? (p.inv[i].item_id == item_id)
                     : ((reg.items[p.inv[i].item_id].tag_mask & bit) != 0);
        if (!match) continue;
        int take = (p.inv[i].count < count) ? p.inv[i].count : count;
        p.inv[i].count -= static_cast<uint8_t>(take);
        if (p.inv[i].count == 0) {
            p.inv[i].item_id = 0;
            p.inv[i].damage  = 0;
        }
        count -= take;
    }
}

MCCUDA_HD void spawn_item_drop(
    EnvState& env,
    uint16_t item_id,
    uint8_t count,
    float x, float y, float z,
    uint16_t xp_val = 0)
{
    if (xp_val == 0 && (item_id == 0 || count == 0)) return;
    int slot = -1;
    uint16_t oldest_age = 0;
    int oldest_slot = 0;
    for (int i = 0; i < mc::MAX_DROPS_PER_ENV; ++i) {
        if (!env.drops[i].active) { slot = i; break; }
        if (env.drops[i].age_ticks >= oldest_age) {
            oldest_age = env.drops[i].age_ticks;
            oldest_slot = i;
        }
    }
    if (slot < 0) slot = oldest_slot;
    ItemDropState& d = env.drops[slot];
    d.item_id      = item_id;
    d.xp_value     = xp_val;
    d.count        = count;
    d.active       = 1;
    d.on_ground    = 0;
    d.pickup_delay = mc::ITEM_PICKUP_DELAY;
    d.age_ticks    = 0;
    d.x = x; d.y = y; d.z = z;
    d.vx = (env.rng.next_float() - 0.5f) * 0.2f;
    d.vy = 0.2f;
    d.vz = (env.rng.next_float() - 0.5f) * 0.2f;
}

MCCUDA_HD void player_add_xp(PlayerState& p, int xp) {
    if (xp <= 0) return;
    // Exact Mending enchantment: repairs damaged worn armor / held item at 2 durability per 1 XP!
    for (int i = 0; i < mc::ARMOR_SLOTS && xp > 0; ++i) {
        if (p.armor[i].count > 0 && p.armor[i].damage > 0 && get_enchant(p.armor[i], ENCH_MENDING) > 0) {
            int fix = (xp * 2 < p.armor[i].damage) ? (xp * 2) : p.armor[i].damage;
            p.armor[i].damage -= static_cast<uint16_t>(fix);
            xp -= (fix + 1) / 2;
        }
    }
    ItemStack& held = p.inv[p.selected_slot];
    if (xp > 0 && held.count > 0 && held.damage > 0 && get_enchant(held, ENCH_MENDING) > 0) {
        int fix = (xp * 2 < held.damage) ? (xp * 2) : held.damage;
        held.damage -= static_cast<uint16_t>(fix);
        xp -= (fix + 1) / 2;
    }
    if (xp <= 0) return;
    p.xp_points += xp;
    int lvl = 0;
    int rem = p.xp_points;
    while (lvl < 100) {
        int need = (lvl >= 30) ? (112 + (lvl - 30) * 9) :
                   (lvl >= 15) ? (37 + (lvl - 15) * 5) : (7 + lvl * 2);
        if (rem < need) break;
        rem -= need;
        lvl++;
    }
    p.xp_level = static_cast<int16_t>(lvl);
}

// Step all dropped items & XP orbs (gravity + collision + magnetic pickup)
MCCUDA_HD void step_item_drops(
    EnvState& env,
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    const RegistryTables& reg)
{
    PlayerState& p = env.player;
    for (int i = 0; i < mc::MAX_DROPS_PER_ENV; ++i) {
        ItemDropState& d = env.drops[i];
        if (!d.active) continue;

        d.age_ticks++;
        if (d.age_ticks >= mc::ITEM_DESPAWN_TICKS) {
            d.active = 0;
            continue;
        }
        if (d.pickup_delay > 0) d.pickup_delay--;

        // Gravity & voxel collision
        d.vy -= mc::ITEM_GRAVITY;
        AABB box = AABB::from_entity(d.x, d.y, d.z, 0.25f, 0.25f);
        Vec3f mv = collide_with_world(pool, delta, reg, box, {d.vx, d.vy, d.vz}, d.on_ground != 0, 0.0f);
        d.x += mv.x; d.y += mv.y; d.z += mv.z;
        d.on_ground = (d.vy < 0.0f && fabsf(d.vy - mv.y) > 1e-5f) ? 1 : 0;
        if (d.on_ground) {
            d.vy = 0.0f;
            d.vx *= 0.588f;
            d.vz *= 0.588f;
        } else {
            d.vx *= mc::ITEM_DRAG;
            d.vy *= mc::ITEM_DRAG;
            d.vz *= mc::ITEM_DRAG;
        }

        // Destroy in lava
        uint16_t cb = world_get_block(pool, delta, fast_floor(d.x), fast_floor(d.y), fast_floor(d.z));
        if (reg.blocks[cb].behavior_class == BEHAVIOR_LAVA) {
            d.active = 0;
            continue;
        }

        // Magnetic pickup by player
        if (d.pickup_delay == 0 && p.health > 0.0f) {
            float dx = p.x - d.x;
            float dy = (p.y + 0.9f) - d.y;
            float dz = p.z - d.z;
            float dist2 = dx * dx + dy * dy + dz * dz;
            if (dist2 < 2.25f) {
                if (d.xp_value > 0) {
                    player_add_xp(p, d.xp_value);
                    d.active = 0;
                } else {
                    int rem = inv_add_item(p, reg, d.item_id, d.count);
                    if (rem < d.count) {
                        env.stats.items_picked_up += static_cast<uint32_t>(d.count - rem);
                        env.stats.reward_step += 0.05f;
                    }
                    if (rem == 0) d.active = 0;
                    else d.count = static_cast<uint8_t>(rem);
                }
            }
        }
    }
}

// ============================================================================
// Exact Minecraft 26.3 Explosion Engine (ServerExplosion.getSeenPercent + 16x16x16 Rays)
// ============================================================================

MCCUDA_HD_FN float explosion_get_seen_percent(
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    const RegistryTables& reg,
    float cx, float cy, float cz,
    const AABB& box)
{
    // Verbatim Minecraft 26.3 ServerExplosion.getSeenPercent(Vec3, Entity)
    float w_x = box.max_x - box.min_x;
    float w_y = box.max_y - box.min_y;
    float w_z = box.max_z - box.min_z;
    float dx = 1.0f / (w_x * 2.0f + 1.0f);
    float dy = 1.0f / (w_y * 2.0f + 1.0f);
    float dz = 1.0f / (w_z * 2.0f + 1.0f);
    if (dx < 0.0f || dy < 0.0f || dz < 0.0f) return 0.0f;

    float x_off = (1.0f - floorf(1.0f / dx) * dx) * 0.5f;
    float z_off = (1.0f - floorf(1.0f / dz) * dz) * 0.5f;

    int seen = 0;
    int total = 0;
#pragma unroll 1
    for (float fx = 0.0f; fx <= 1.0001f; fx += dx) {
        float tx = box.min_x + fx * w_x + x_off;
#pragma unroll 1
        for (float fy = 0.0f; fy <= 1.0001f; fy += dy) {
            float ty = box.min_y + fy * w_y;
#pragma unroll 1
            for (float fz = 0.0f; fz <= 1.0001f; fz += dz) {
                float tz = box.min_z + fz * w_z + z_off;
                float rdx = tx - cx;
                float rdy = ty - cy;
                float rdz = tz - cz;
                float rlen = sqrtf(rdx * rdx + rdy * rdy + rdz * rdz);
                if (rlen < 1e-5f) {
                    seen++;
                } else {
                    BlockHit bh = raycast_voxel(
                        pool, delta, reg, cx, cy, cz,
                        rdx / rlen, rdy / rlen, rdz / rlen,
                        rlen, false);
                    if (!bh.hit || bh.dist >= rlen - 1e-3f) {
                        seen++;
                    }
                }
                total++;
            }
        }
    }
    return (total > 0) ? (static_cast<float>(seen) / static_cast<float>(total)) : 0.0f;
}

MCCUDA_HD_FN void explode_world(
    EnvState& env,
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    const RegistryTables& reg,
    float cx, float cy, float cz,
    float power,
    bool destroy_blocks,
    uint8_t difficulty = 2)
{
    // 1. Exact Vanilla MC 26.3 Order: hurtEntities() runs BEFORE blocks are destroyed!
    //    Uses ServerExplosion.getSeenPercent(center, entity) + exact feet distance + eye-Y knockback!
    float double_rad = power * 2.0f;

    // 1A. Player
    {
        PlayerState& p = env.player;
        if (p.dimension == delta.dimension && p.health > 0.0f) {
            float dx = p.x - cx;
            float dy_feet = p.y - cy;
            float dz = p.z - cz;
            float dist = sqrtf(dx * dx + dy_feet * dy_feet + dz * dz);
            if (dist <= double_rad) {
                float p_h = (p.swimming || p.elytra_gliding) ? mc::PLAYER_HEIGHT_SWIMMING :
                            (p.sneaking ? mc::PLAYER_HEIGHT_CROUCHING : mc::PLAYER_HEIGHT_STANDING);
                float eye_h = (p.swimming || p.elytra_gliding) ? mc::PLAYER_EYE_SWIMMING :
                              (p.sneaking ? mc::PLAYER_EYE_CROUCHING : mc::PLAYER_EYE_STANDING);
                AABB pbox = AABB::from_entity(p.x, p.y, p.z, mc::PLAYER_WIDTH, p_h);
                float seen = destroy_blocks ? explosion_get_seen_percent(pool, delta, reg, cx, cy, cz, pbox) : 1.0f;
                float impact = (1.0f - (dist / double_rad)) * seen;
                // Exact MC 26.3 ExplosionDamageCalculator.getEntityDamageAmount (float, no floor!)
                float dmg = (seen > 0.0f) ? ((impact * impact + impact) * 0.5f * 7.0f * double_rad + 1.0f) : 0.0f;
                // Exact MC 26.3 difficulty scaling for player explosion damage
                if (difficulty == 0) dmg = 0.0f;
                else if (difficulty == 1) dmg = fminf(dmg * 0.5f + 1.0f, dmg);
                else if (difficulty >= 3) dmg = dmg * 1.5f;

                if (destroy_blocks && dmg > 0.0f) {
                    damage_player(env, reg, dmg, false, false, false, mc::DMG_EXPLOSION);
                }

                // Exact Vanilla explosion knockback direction uses player eye Y
                float kx = p.x - cx;
                float ky = (p.y + eye_h) - cy;
                float kz = p.z - cz;
                float kdist = sqrtf(kx * kx + ky * ky + kz * kz);
                if (kdist > 1e-5f && impact > 0.0f) {
                    int bprot = 0;
                    for (int a = 0; a < mc::ARMOR_SLOTS; ++a)
                        if (p.armor[a].count > 0 && get_enchant(p.armor[a], ENCH_BLAST_PROTECTION) > bprot)
                            bprot = get_enchant(p.armor[a], ENCH_BLAST_PROTECTION);
                    float kb_red = fmaxf(0.0f, 1.0f - 0.15f * static_cast<float>(bprot));
                    float kb = impact * (destroy_blocks ? kb_red : 1.22f);
                    p.vx += (kx / kdist) * kb;
                    p.vy += (ky / kdist) * kb + (destroy_blocks ? 0.0f : 0.55f);
                    p.vz += (kz / kdist) * kb;
                }
            }
        }
    }

    // 1B. Mobs in the SAME dimension (with exact getSeenPercent + Ender Dragon head/body damage + kill credit!)
    for (int i = 0; i < mc::MAX_MOBS_PER_ENV; ++i) {
        MobState& m = env.mobs[i];
        if (!m.active || m.dimension != delta.dimension) continue;
        const EntityProps& ep = reg.entities[m.entity_type];
        float dx = m.x - cx;
        float dy = m.y - cy;
        float dz = m.z - cz;
        float dist = sqrtf(dx * dx + dy * dy + dz * dz);
        if (dist <= double_rad) {
            AABB mbox = AABB::from_entity(m.x, m.y, m.z, ep.width, ep.height);
            float seen = destroy_blocks ? explosion_get_seen_percent(pool, delta, reg, cx, cy, cz, mbox) : 1.0f;
            float impact = (1.0f - (dist / double_rad)) * seen;
            float dmg = (seen > 0.0f) ? ((impact * impact + impact) * 0.5f * 7.0f * double_rad + 1.0f) : 0.0f;
            if (destroy_blocks && dmg > 0.0f) {
                // Exact MC 26.3 EnderDragon.hurt: head/neck takes 1.0x, body/wings/tail takes dmg/4 + min(dmg, 1)
                if (m.entity_type == EntityId::ENDER_DRAGON) {
                    float drad = m.yaw * mc::DEG_TO_RAD;
                    float fx = -sinf(drad), fz = cosf(drad);
                    float hx = m.x + fx * 6.5f, hy = m.y - 1.0f, hz = m.z + fz * 6.5f;
                    float nx = m.x + fx * 5.5f, ny = m.y - 1.0f, nz = m.z + fz * 5.5f;
                    float hd = sqrtf((hx - cx) * (hx - cx) + (hy - cy) * (hy - cy) + (hz - cz) * (hz - cz));
                    float nd = sqrtf((nx - cx) * (nx - cx) + (ny - cy) * (ny - cy) + (nz - cz) * (nz - cz));
                    if (hd > 5.0f && nd > 5.0f && m.ai_phase != 2) {
                        dmg = dmg * 0.25f + fminf(dmg, 1.0f);
                    }
                    // Track perch damage for exact Vanilla 25% maxHealth (50 HP) takeoff threshold!
                    if (m.ai_phase == 2) {
                        m.special_timer = static_cast<uint16_t>(fminf(65000.0f, static_cast<float>(m.special_timer) + dmg));
                    }
                }
                m.hp -= dmg;
                m.hurt_time = mc::HURT_DURATION;
                env.stats.damage_dealt += dmg;
                if (m.hp <= 0.0f) {
                    m.active = 0;
                    m.hp = 0.0f;
                    env.stats.mobs_killed++;
                    if (m.entity_type == EntityId::ENDER_DRAGON) {
                        env.stats.dragon_killed = 1;
                        activate_end_exit_portal(pool, delta);
                        env.stats.reward_step += 100.0f;
                    }
                }
            }
            float ky = (m.y + ep.height * 0.5f) - cy;
            float kdist = sqrtf(dx * dx + ky * ky + dz * dz);
            if (kdist > 1e-5f && impact > 0.0f && m.entity_type != EntityId::ENDER_DRAGON) {
                m.vx += (dx / kdist) * impact;
                m.vy += (ky / kdist) * impact;
                m.vz += (dz / kdist) * impact;
            }
        }
    }

    // 2. Exact Vanilla 16x16x16 cube surface rays (1,352 rays, ServerExplosion.calculateExplodedPositions)
    if (destroy_blocks && power > 0.0f) {
        constexpr int GRID = 16;
        for (int ix = 0; ix < GRID; ++ix) {
            for (int iy = 0; iy < GRID; ++iy) {
                for (int iz = 0; iz < GRID; ++iz) {
                    if (ix != 0 && ix != GRID - 1 && iy != 0 && iy != GRID - 1 && iz != 0 && iz != GRID - 1) {
                        continue;
                    }
                    float rx = static_cast<float>(ix) / static_cast<float>(GRID - 1) * 2.0f - 1.0f;
                    float ry = static_cast<float>(iy) / static_cast<float>(GRID - 1) * 2.0f - 1.0f;
                    float rz = static_cast<float>(iz) / static_cast<float>(GRID - 1) * 2.0f - 1.0f;
                    float len = sqrtf(rx * rx + ry * ry + rz * rz);
                    if (len < 1e-6f) continue;
                    rx /= len; ry /= len; rz /= len;

                    float ray_power = power * (0.7f + env.rng.next_float() * 0.6f);
                    float px = cx, py = cy, pz = cz;
                    while (ray_power > 0.0f) {
                        int bx = fast_floor(px);
                        int by = fast_floor(py);
                        int bz = fast_floor(pz);
                        if (!world_in_bounds(pool, bx, by, bz)) break;

                        uint16_t bid = world_get_block(pool, delta, bx, by, bz);
                        const BlockProps& bp = reg.blocks[bid];
                        if (!(bp.flags & BF_AIR)) {
                            ray_power -= (bp.blast_resistance + 0.3f) * 0.3f;
                            if (ray_power > 0.0f && !(bp.flags & BF_INDESTRUCTIBLE) && !(bp.flags & BF_LIQUID)) {
                                if (bp.behavior_class == BEHAVIOR_TNT) {
                                    // Chain-ignite TNT!
                                    world_schedule_tick(delta, bx, by, bz, 10 + env.rng.next_int(20), BTICK_TNT);
                                } else {
                                    world_set_block(pool, delta, bx, by, bz, BlockId::AIR, 0);
                                    if (bp.drop_item_id > 0 && env.rng.next_float() < (1.0f / power)) {
                                        spawn_item_drop(env, bp.drop_item_id, 1,
                                                        static_cast<float>(bx) + 0.5f,
                                                        static_cast<float>(by) + 0.5f,
                                                        static_cast<float>(bz) + 0.5f);
                                    }
                                }
                            }
                        }
                        px += rx * 0.3f;
                        py += ry * 0.3f;
                        pz += rz * 0.3f;
                        ray_power -= 0.22500001f; // Exact vanilla 0.75 * 0.3
                    }
                }
            }
        }
    }
}

// ============================================================================
// Scheduled Block Ticks: Fluids (Water/Lava), Falling Sand/Gravel, TNT, Fire
// ============================================================================

MCCUDA_HD_FN void step_block_ticks(
    EnvState& env,
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    const RegistryTables& reg)
{
    for (int i = 0; i < mc::MAX_BLOCK_TICKS_PER_ENV; ++i) {
        ScheduledBlockTick& t = delta.tick_queue[i];
        if (!t.active) continue;
        if (t.delay_ticks > 0) {
            t.delay_ticks--;
            continue;
        }
        t.active = 0;
        int x = t.x, y = t.y, z = t.z;
        if (!world_in_bounds(pool, x, y, z)) continue;

        uint8_t meta = 0;
        uint16_t bid = world_get_block_and_meta(pool, delta, x, y, z, &meta);
        const BlockProps& bp = reg.blocks[bid];

        if (t.tick_kind == BTICK_FLUID && (bp.behavior_class == BEHAVIOR_WATER || bp.behavior_class == BEHAVIOR_LAVA)) {
            bool is_water = (bp.behavior_class == BEHAVIOR_WATER);
            bool in_nether = (delta.dimension == mc::DIM_NETHER);
            uint8_t max_dist = is_water ? mc::WATER_MAX_DIST : (in_nether ? mc::WATER_MAX_DIST : mc::LAVA_MAX_DIST);
            uint16_t delay = is_water ? 5 : (in_nether ? 10 : 30);
            uint8_t dist = meta & 0x7u;
            const int dxs[4] = {1, -1, 0, 0};
            const int dzs[4] = {0, 0, 1, -1};

            // 1. Exact Vanilla Infinite Water Source & Fluid Drainage / Recession!
            if (meta != mc::FLUID_SOURCE) {
                int src_neighbors = 0;
                int min_parent = 99;
                uint16_t above = world_get_block(pool, delta, x, y + 1, z);
                bool fed_from_above = (above == bid);
                for (int d = 0; d < 4; ++d) {
                    uint8_t nm = 0;
                    uint16_t nb = world_get_block_and_meta(pool, delta, x + dxs[d], y, z + dzs[d], &nm);
                    if (nb == bid) {
                        if (nm == mc::FLUID_SOURCE) src_neighbors++;
                        int nd = (nm == mc::FLUID_FALLING) ? 0 : static_cast<int>(nm & 7u);
                        if (nd < min_parent) min_parent = nd;
                    }
                }
                // Infinite water source: >=2 horizontal source blocks + solid/water below -> becomes SOURCE!
                if (is_water && src_neighbors >= 2) {
                    uint16_t bel = world_get_block(pool, delta, x, y - 1, z);
                    if ((reg.blocks[bel].flags & BF_SOLID) || bel == BlockId::WATER) {
                        world_set_block(pool, delta, x, y, z, BlockId::WATER, mc::FLUID_SOURCE);
                        meta = mc::FLUID_SOURCE;
                        dist = 0;
                    }
                }
                // Drain / recede if no upstream feeder!
                if (meta != mc::FLUID_SOURCE && !fed_from_above) {
                    int expected = min_parent + 1;
                    if (expected > max_dist) {
                        world_set_block(pool, delta, x, y, z, BlockId::AIR, 0);
                        world_notify_neighbors(pool, delta, reg, x, y, z);
                        continue;
                    } else if (expected != static_cast<int>(dist)) {
                        world_set_block(pool, delta, x, y, z, bid, static_cast<uint8_t>(expected));
                        world_notify_neighbors(pool, delta, reg, x, y, z);
                        dist = static_cast<uint8_t>(expected);
                        meta = dist;
                    }
                }
            }

            // 2. Flow down first
            if (y > 1) {
                uint8_t bmeta = 0;
                uint16_t below = world_get_block_and_meta(pool, delta, x, y - 1, z, &bmeta);
                const BlockProps& bbp = reg.blocks[below];
                if ((bbp.flags & BF_AIR) || ((bbp.flags & BF_REPLACEABLE) && !(bbp.flags & BF_LIQUID))) {
                    world_set_block(pool, delta, x, y - 1, z, bid, mc::FLUID_FALLING);
                    world_schedule_tick(delta, x, y - 1, z, delay, BTICK_FLUID);
                    continue;
                } else if (is_water && bbp.behavior_class == BEHAVIOR_LAVA) {
                    world_set_block(pool, delta, x, y - 1, z, (bmeta == 0) ? BlockId::OBSIDIAN : BlockId::COBBLESTONE, 0);
                    continue;
                } else if (!is_water && bbp.behavior_class == BEHAVIOR_WATER) {
                    world_set_block(pool, delta, x, y - 1, z, BlockId::STONE, 0);
                    continue;
                }
            }

            // 3. Flow horizontally if distance < max_dist
            if (dist < max_dist) {
                uint8_t next_dist = (meta == mc::FLUID_FALLING) ? 1 : static_cast<uint8_t>(dist + 1);
                for (int d = 0; d < 4; ++d) {
                    int nx = x + dxs[d], nz = z + dzs[d];
                    if (!world_in_bounds(pool, nx, y, nz)) continue;
                    uint8_t nmeta = 0;
                    uint16_t nb = world_get_block_and_meta(pool, delta, nx, y, nz, &nmeta);
                    const BlockProps& nbp = reg.blocks[nb];
                    if ((nbp.flags & BF_AIR) || ((nbp.flags & BF_REPLACEABLE) && !(nbp.flags & BF_LIQUID))) {
                        world_set_block(pool, delta, nx, y, nz, bid, next_dist);
                        world_schedule_tick(delta, nx, y, nz, delay, BTICK_FLUID);
                    } else if (is_water && nbp.behavior_class == BEHAVIOR_LAVA) {
                        world_set_block(pool, delta, nx, y, nz, (nmeta == 0) ? BlockId::OBSIDIAN : BlockId::COBBLESTONE, 0);
                    } else if (!is_water && nbp.behavior_class == BEHAVIOR_WATER) {
                        world_set_block(pool, delta, nx, y, nz, BlockId::COBBLESTONE, 0);
                    }
                }
            }
        } else if (t.tick_kind == BTICK_FALLING && bp.behavior_class == BEHAVIOR_FALLING) {
            // Sand / Gravel falls down one block per tick until resting on solid block
            if (y > 1) {
                uint16_t below = world_get_block(pool, delta, x, y - 1, z);
                const BlockProps& bbp = reg.blocks[below];
                if ((bbp.flags & BF_AIR) || (bbp.flags & BF_LIQUID) || (bbp.flags & BF_REPLACEABLE)) {
                    world_set_block(pool, delta, x, y, z, BlockId::AIR, 0);
                    world_set_block(pool, delta, x, y - 1, z, bid, meta);
                    world_schedule_tick(delta, x, y - 1, z, 1, BTICK_FALLING);
                    world_notify_neighbors(pool, delta, reg, x, y, z);
                }
            }
        } else if (t.tick_kind == BTICK_TNT && bp.behavior_class == BEHAVIOR_TNT) {
            world_set_block(pool, delta, x, y, z, BlockId::AIR, 0);
            explode_world(env, pool, delta, reg,
                          static_cast<float>(x) + 0.5f,
                          static_cast<float>(y) + 0.5f,
                          static_cast<float>(z) + 0.5f,
                          4.0f, true);
        } else if (t.tick_kind == BTICK_FIRE && bp.behavior_class == BEHAVIOR_FIRE) {
            // Fire burns out or spreads to adjacent flammable blocks
            if (env.rng.next_int(4) == 0) {
                world_set_block(pool, delta, x, y, z, BlockId::AIR, 0);
            } else {
                const int dxs[6] = {1, -1, 0, 0, 0, 0};
                const int dys[6] = {0, 0, 1, -1, 0, 0};
                const int dzs[6] = {0, 0, 0, 0, 1, -1};
                for (int d = 0; d < 6; ++d) {
                    int nx = x + dxs[d], ny = y + dys[d], nz = z + dzs[d];
                    uint16_t nb = world_get_block(pool, delta, nx, ny, nz);
                    if ((reg.blocks[nb].flags & BF_FLAMMABLE) && env.rng.next_int(8) == 0) {
                        world_set_block(pool, delta, nx, ny, nz, BlockId::FIRE, 0);
                        world_schedule_tick(delta, nx, ny, nz, 40, BTICK_FIRE);
                    }
                }
                world_schedule_tick(delta, x, y, z, 40, BTICK_FIRE);
            }
        } else if (t.tick_kind == BTICK_REDSTONE || t.tick_kind == BTICK_REPEATER || t.tick_kind == BTICK_BUTTON) {
            step_redstone_tick(env, pool, delta, reg, x, y, z, t.tick_kind);
        } else if (t.tick_kind == BTICK_CROP) {
            step_crop_tick(env, pool, delta, reg, x, y, z);
        }
    }
}

// ============================================================================
// Crafting (All 1,150 MC 26.3 Recipes) & Furnace Smelting (All 72 Recipes)
// ============================================================================

MCCUDA_HD_FN bool has_block_line_of_sight(
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    const RegistryTables& reg,
    const PlayerState& p,
    float tx, float ty, float tz)
{
    float ex = p.x, ey = p.y + mc::PLAYER_EYE_STANDING, ez = p.z;
    float dx = tx - ex, dy = ty - ey, dz = tz - ez;
    float len = sqrtf(dx * dx + dy * dy + dz * dz);
    if (len <= 1.6f) return true;
    BlockHit bh = raycast_voxel(pool, delta, reg, ex, ey, ez, dx / len, dy / len, dz / len, len, false);
    if (!bh.hit) return true;
    float bx = static_cast<float>(bh.bx) + 0.5f;
    float by = static_cast<float>(bh.by) + 0.5f;
    float bz = static_cast<float>(bh.bz) + 0.5f;
    float d2 = (bx - tx) * (bx - tx) + (by - ty) * (by - ty) + (bz - tz) * (bz - tz);
    return (d2 <= 1.2f) || (bh.dist >= len - 0.6f);
}

MCCUDA_HD_FN bool has_nearby_block_behavior(
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    const RegistryTables& reg,
    const PlayerState& p,
    uint8_t behavior,
    int radius = 4)
{
    int px = fast_floor(p.x);
    int py = fast_floor(p.y + 1.0f);
    int pz = fast_floor(p.z);
    float ey = p.y + mc::PLAYER_EYE_STANDING;
    for (int dy = -radius; dy <= radius; ++dy) {
        for (int dz = -radius; dz <= radius; ++dz) {
            for (int dx = -radius; dx <= radius; ++dx) {
                int bx = px + dx, by = py + dy, bz = pz + dz;
                if (!world_in_bounds(pool, bx, by, bz)) continue;
                uint16_t bid = world_get_block(pool, delta, bx, by, bz);
                if (reg.blocks[bid].behavior_class != behavior) continue;
                // Exact MC 26.3 4.5-block reach + unobstructed line of sight!
                float rdx = (bx + 0.5f) - p.x;
                float rdy = (by + 0.5f) - ey;
                float rdz = (bz + 0.5f) - p.z;
                if (rdx * rdx + rdy * rdy + rdz * rdz > 20.25f) continue;
                if (has_block_line_of_sight(pool, delta, reg, p, bx + 0.5f, by + 0.5f, bz + 0.5f)) {
                    return true;
                }
            }
        }
    }
    return false;
}

MCCUDA_HD bool try_craft_recipe(
    EnvState& env,
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    const RegistryTables& reg,
    int recipe_idx)
{
    if (recipe_idx < 0 || recipe_idx >= reg.num_recipes) return false;
    const CraftingRecipe& r = reg.recipes[recipe_idx];
    if (r.needs_table && !has_nearby_block_behavior(pool, delta, reg, env.player, BEHAVIOR_CRAFTING_TABLE, 4)) {
        return false;
    }

    // Verify all ingredients exist
    for (int i = 0; i < r.num_ingredients; ++i) {
        int have = inv_count_matching(env.player, reg, r.ing[i].item_id, r.ing[i].tag_bit);
        if (have < r.ing[i].count) return false;
    }

    // Consume ingredients & add output
    for (int i = 0; i < r.num_ingredients; ++i) {
        inv_consume_matching(env.player, reg, r.ing[i].item_id, r.ing[i].tag_bit, r.ing[i].count);
    }
    int rem = inv_add_item(env.player, reg, r.output_item_id, r.output_count);
    if (rem > 0) {
        spawn_item_drop(env, r.output_item_id, static_cast<uint8_t>(rem),
                        env.player.x, env.player.y + 0.5f, env.player.z);
    }
    env.stats.items_crafted += r.output_count;
    env.stats.reward_step += 0.25f;
    return true;
}

MCCUDA_HD int find_smelting_recipe(const RegistryTables& reg, uint16_t item_id) {
    if (item_id == 0 || item_id >= reg.num_items) return -1;
    uint64_t tmask = reg.items[item_id].tag_mask;
    for (int i = 0; i < reg.num_smelting; ++i) {
        const SmeltingRecipe& s = reg.smelting[i];
        if (s.input_item_id != 0xFFFF) {
            if (s.input_item_id == item_id) return i;
        } else if (tmask & (1ULL << s.input_tag_bit)) {
            return i;
        }
    }
    return -1;
}

MCCUDA_HD void tick_furnaces(EnvState& env, const RegistryTables& reg) {
    for (int i = 0; i < mc::MAX_FURNACES_PER_ENV; ++i) {
        FurnaceState& f = env.furnaces[i];
        if (!f.active) continue;

        if (f.burn_time > 0) f.burn_time--;

        int ridx = (f.input.count > 0) ? find_smelting_recipe(reg, f.input.item_id) : -1;
        if (ridx >= 0) {
            const SmeltingRecipe& sr = reg.smelting[ridx];
            bool can_output = (f.output.count == 0) ||
                              (f.output.item_id == sr.output_item_id &&
                               f.output.count < reg.items[sr.output_item_id].max_stack);

            if (can_output && f.burn_time == 0 && f.fuel.count > 0) {
                uint16_t ft = reg.items[f.fuel.item_id].fuel_ticks;
                if (ft > 0) {
                    f.burn_time = static_cast<int16_t>(ft);
                    f.burn_total = f.burn_time;
                    f.fuel.count--;
                    if (f.fuel.count == 0) f.fuel.item_id = 0;
                }
            }
            if (can_output && f.burn_time > 0) {
                f.cook_total = static_cast<int16_t>(sr.cook_time);
                f.cook_progress++;
                if (f.cook_progress >= f.cook_total) {
                    f.cook_progress = 0;
                    f.input.count--;
                    if (f.input.count == 0) f.input.item_id = 0;
                    if (f.output.count == 0) {
                        f.output.item_id = sr.output_item_id;
                        f.output.count = 1;
                    } else {
                        f.output.count++;
                    }
                    env.stats.items_smelted++;
                    env.stats.reward_step += 0.3f;
                }
            } else {
                f.cook_progress = 0;
            }
        } else {
            f.cook_progress = 0;
        }
    }
}

MCCUDA_HD_FN void interact_nearest_furnace(
    EnvState& env,
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    const RegistryTables& reg)
{
    PlayerState& p = env.player;
    float ey = p.y + mc::PLAYER_EYE_STANDING;
    for (int i = 0; i < mc::MAX_FURNACES_PER_ENV; ++i) {
        FurnaceState& f = env.furnaces[i];
        if (!f.active || f.dimension != p.dimension) continue;
        float tx = static_cast<float>(f.x) + 0.5f;
        float ty = static_cast<float>(f.y) + 0.5f;
        float tz = static_cast<float>(f.z) + 0.5f;
        float dx = tx - p.x, dy = ty - ey, dz = tz - p.z;
        if (dx * dx + dy * dy + dz * dz > 20.25f) continue; // Exact 4.5m reach
        if (!has_block_line_of_sight(pool, delta, reg, p, tx, ty, tz)) continue;

        // 1. Collect any finished output
        if (f.output.count > 0) {
            int rem = inv_add_item(p, reg, f.output.item_id, f.output.count);
            f.output.count = static_cast<uint8_t>(rem);
            if (rem == 0) f.output.item_id = 0;
            player_add_xp(p, 1);
        }
        // 2. Load smeltable item from inventory if input empty
        if (f.input.count == 0) {
            for (int s = 0; s < mc::INV_SLOTS; ++s) {
                if (p.inv[s].count > 0 && find_smelting_recipe(reg, p.inv[s].item_id) >= 0) {
                    f.input = p.inv[s];
                    p.inv[s] = {0, 0, 0, {0, 0, 0}};
                    break;
                }
            }
        }
        // 3. Load fuel from inventory if fuel empty
        if (f.fuel.count == 0) {
            for (int s = 0; s < mc::INV_SLOTS; ++s) {
                if (p.inv[s].count > 0 && reg.items[p.inv[s].item_id].fuel_ticks > 0) {
                    f.fuel = p.inv[s];
                    p.inv[s] = {0, 0, 0, {0, 0, 0}};
                    break;
                }
            }
        }
        return;
    }
}

// ============================================================================
// Exact Minecraft 26.3 Block Mining, Placing, Buckets, Eating & Armor Equip
// ============================================================================

MCCUDA_HD_FN void step_player_block_and_item_interactions(
    EnvState& env,
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    const RegistryTables& reg,
    const ActionInput& act,
    bool attacked_mob,
    uint8_t difficulty = 2)
{
    PlayerState& p = env.player;
    if (p.health <= 0.0f) return;

    // 1. Hotbar selection (Vanilla MC: switching slot resets attack cooldown & block mining progress)
    if (act.hotbar_slot >= 0 && act.hotbar_slot < mc::HOTBAR_SLOTS) {
        if (static_cast<uint8_t>(act.hotbar_slot) != p.selected_slot) {
            p.selected_slot = static_cast<uint8_t>(act.hotbar_slot);
            p.attack_ticker = 0;
            p.mine_progress = 0.0f;
            p.is_mining = 0;
        }
    }

    // 2. Crafting action
    if (act.craft_recipe >= 0) {
        try_craft_recipe(env, pool, delta, reg, act.craft_recipe);
    }

    // 3. Update look raycast cache
    float eye_h = p.swimming ? mc::PLAYER_EYE_SWIMMING :
                  (p.sneaking ? mc::PLAYER_EYE_CROUCHING : mc::PLAYER_EYE_STANDING);
    Vec3f view = view_vector(p.pitch, p.yaw);
    BlockHit hit = raycast_voxel(pool, delta, reg,
                                 p.x, p.y + eye_h, p.z,
                                 view.x, view.y, view.z,
                                 mc::BLOCK_INTERACT_RANGE, false);
    p.look_bx       = hit.bx;
    p.look_by       = hit.by;
    p.look_bz       = hit.bz;
    p.look_nx       = hit.nx;
    p.look_ny       = hit.ny;
    p.look_nz       = hit.nz;
    p.look_dist     = hit.dist;
    p.look_block_id = hit.block_id;
    p.look_hit      = hit.hit;

    ItemStack& held = p.inv[p.selected_slot];
    const ItemProps& hp = reg.items[held.item_id < reg.num_items ? held.item_id : 0];

    // 4. Interact action (furnace / door / lever / button / bed / auto-equip better armor)
    if (act.interact == mc::INTERACT_WORLD) {
        if (hit.hit) {
            uint8_t meta = 0;
            uint16_t bid = world_get_block_and_meta(pool, delta, hit.bx, hit.by, hit.bz, &meta);
            uint8_t beh = reg.blocks[bid].behavior_class;
            if (beh == BEHAVIOR_DOOR || beh == BEHAVIOR_TRAPDOOR) {
                world_set_block(pool, delta, hit.bx, hit.by, hit.bz, bid, meta ^ 1u);
            } else if (bid == BlockId::LEVER) {
                world_set_block(pool, delta, hit.bx, hit.by, hit.bz, bid, meta ^ 1u);
                world_notify_neighbors(pool, delta, reg, hit.bx, hit.by, hit.bz);
            } else if (bid == BlockId::STONE_BUTTON || bid == BlockId::OAK_BUTTON) {
                world_set_block(pool, delta, hit.bx, hit.by, hit.bz, bid, 1);
                world_notify_neighbors(pool, delta, reg, hit.bx, hit.by, hit.bz);
                world_schedule_tick(delta, hit.bx, hit.by, hit.bz, (bid == BlockId::STONE_BUTTON) ? 20 : 30, BTICK_BUTTON);
            } else if (beh == BEHAVIOR_BED) {
                // Vanilla Bed Explodes (power 5.0!) in Nether & The End (core speedrun mechanic!)
                if (p.dimension != mc::DIM_OVERWORLD) {
                    world_set_block(pool, delta, hit.bx, hit.by, hit.bz, BlockId::AIR, 0);
                    explode_world(env, pool, delta, reg, hit.bx + 0.5f, hit.by + 0.5f, hit.bz + 0.5f, 5.0f, true, difficulty);
                } else {
                    p.respawn_x = static_cast<float>(hit.bx) + 0.5f;
                    p.respawn_y = static_cast<float>(hit.by) + 1.0f;
                    p.respawn_z = static_cast<float>(hit.bz) + 0.5f;
                    p.has_bed_respawn = 1;
                    if (env.world_time >= mc::NIGHT_START_TICK && env.world_time <= mc::NIGHT_END_TICK) {
                        env.world_time = 0;
                    }
                }
            } else if (bid == BlockId::RESPAWN_ANCHOR) {
                // Respawn Anchor: charge with Glowstone in Nether; explodes in Overworld/End!
                if (held.item_id == ItemId::GLOWSTONE && held.count > 0 && p.anchor_charges < 4) {
                    held.count--; if (held.count == 0) held = {};
                    p.anchor_charges++;
                    p.anchor_x = hit.bx; p.anchor_y = hit.by; p.anchor_z = hit.bz;
                } else if (p.dimension != mc::DIM_NETHER && p.anchor_charges > 0) {
                    world_set_block(pool, delta, hit.bx, hit.by, hit.bz, BlockId::AIR, 0);
                    p.anchor_charges = 0;
                    explode_world(env, pool, delta, reg, hit.bx + 0.5f, hit.by + 0.5f, hit.bz + 0.5f, 5.0f, true, difficulty);
                }
            } else if (beh == BEHAVIOR_FURNACE) {
                interact_nearest_furnace(env, pool, delta, reg);
            }
        } else {
            interact_nearest_furnace(env, pool, delta, reg);
        }
        // Auto-equip armor from inventory if better than currently worn
        for (int s = 0; s < mc::INV_SLOTS; ++s) {
            uint16_t iid = p.inv[s].item_id;
            if (iid == 0 || p.inv[s].count == 0) continue;
            uint8_t eq = reg.items[iid].equip_slot;
            if (eq >= EQUIP_HEAD && eq <= EQUIP_FEET) {
                int aslot = eq - EQUIP_HEAD;
                float cur_a = (p.armor[aslot].count > 0) ? reg.items[p.armor[aslot].item_id].armor : -1.0f;
                if (reg.items[iid].armor > cur_a) {
                    ItemStack tmp = p.armor[aslot];
                    p.armor[aslot] = p.inv[s];
                    p.inv[s] = tmp;
                }
            }
        }
    }

    // 5. Exact Minecraft 26.3 Block Mining (with MultiPlayerGameMode.destroyDelay = 5 ticks + Sword/Shears overrides)
    if (act.attack_mine && !attacked_mob && hit.hit) {
        if (p.mine_delay > 0) {
            p.mine_delay--;
            p.is_mining = 0;
            p.mine_progress = 0.0f;
        } else {
        const BlockProps& bp = reg.blocks[hit.block_id];
        if (!(bp.flags & BF_INDESTRUCTIBLE) && bp.hardness >= 0.0f) {
            if (!p.is_mining || p.mine_x != hit.bx || p.mine_y != hit.by || p.mine_z != hit.bz) {
                p.is_mining = 1;
                p.mine_x = hit.bx; p.mine_y = hit.by; p.mine_z = hit.bz;
                p.mine_progress = 0.0f;
            }

            // Exact Player.getDestroySpeed & BlockStateBase.getDestroyProgress
            bool tool_match = (bp.tool_type != TOOL_NONE && hp.tool_type == bp.tool_type);
            bool is_sword = (held.count > 0 && hp.tool_type == TOOL_SWORD);
            bool is_shears = (held.count > 0 && held.item_id == ItemId::SHEARS);
            bool can_harvest = !(bp.flags & BF_REQ_TOOL) ||
                               (tool_match && hp.tool_tier >= bp.min_tier) ||
                               (hit.block_id == BlockId::COBWEB && (is_sword || is_shears));

            float speed = tool_match ? hp.tool_speed : 1.0f;
            if (hit.block_id == BlockId::COBWEB && (is_sword || is_shears)) {
                speed = 15.0f;
                tool_match = true;
            } else if (is_shears && (hit.block_id >= BlockId::WHITE_WOOL && hit.block_id <= BlockId::BLACK_WOOL)) {
                speed = 5.0f;
                tool_match = true;
            } else if (is_shears && (hit.block_id >= BlockId::OAK_LEAVES && hit.block_id <= BlockId::FLOWERING_AZALEA_LEAVES)) {
                speed = 15.0f;
                tool_match = true;
            }
            int eff_lvl = (held.count > 0) ? get_enchant(held, ENCH_EFFICIENCY) : 0;
            if (tool_match && eff_lvl > 0) {
                speed += static_cast<float>(eff_lvl * eff_lvl + 1);
            }
            if (p.effect_ticks[mc::EFF_HASTE] > 0) {
                speed *= (1.0f + 0.2f * static_cast<float>(p.effect_amp[mc::EFF_HASTE] + 1));
            }
            if (p.effect_ticks[mc::EFF_MINING_FATIGUE] > 0) {
                float pen = 0.3f;
                for (int a = 0; a < p.effect_amp[mc::EFF_MINING_FATIGUE]; ++a) pen *= 0.3f;
                speed *= pen;
            }
            bool has_aqua = (p.armor[0].count > 0 && get_enchant(p.armor[0], ENCH_AQUA_AFFINITY) > 0);
            if (p.eyes_in_water && !has_aqua) speed *= 0.2f;
            if (!p.on_ground)                 speed *= 0.2f;

            float denom = (bp.hardness == 0.0f) ? 1e-6f : (bp.hardness * (can_harvest ? 30.0f : 100.0f));
            float delta_prog = (bp.hardness == 0.0f) ? 1.0f : (speed / denom);
            p.mine_progress += delta_prog;

            if (p.mine_progress >= 1.0f - 1e-5f) {
                // Break block!
                world_set_block(pool, delta, hit.bx, hit.by, hit.bz, BlockId::AIR, 0);
                world_notify_neighbors(pool, delta, reg, hit.bx, hit.by, hit.bz);
                p.is_mining = 0;
                p.mine_progress = 0.0f;
                // Exact Vanilla destroyDelay = 5 ticks after breaking a non-instant block!
                p.mine_delay = (delta_prog < 1.0f) ? 5 : 0;
                p.exhaustion = clampf(p.exhaustion + 0.005f, 0.0f, mc::MAX_EXHAUSTION);
                env.stats.blocks_mined++;
                env.stats.reward_step += 0.05f;

                // Spawn drops if harvestable (with Silk Touch & Fortune I-III support!)
                if (can_harvest) {
                    int silk = (held.count > 0) ? get_enchant(held, ENCH_SILK_TOUCH) : 0;
                    int fort = (held.count > 0) ? get_enchant(held, ENCH_FORTUNE) : 0;
                    uint16_t drop_id = (silk > 0 && bp.block_item_id > 0) ? bp.block_item_id : bp.drop_item_id;
                    int cnt = (silk > 0) ? 1 : bp.drop_min;
                    if (silk == 0 && bp.drop_max > bp.drop_min) {
                        cnt += env.rng.next_int(bp.drop_max - bp.drop_min + 1);
                    }
                    // Exact Minecraft ore_drops Fortune formula: uniform bonus in [0..fort] when roll >= 1
                    if (silk == 0 && fort > 0 && (bp.flags & BF_ORE)) {
                        int bonus = env.rng.next_int(fort + 2) - 1;
                        if (bonus > 0) cnt *= (bonus + 1);
                    }
                    if (drop_id > 0 && cnt > 0) {
                        spawn_item_drop(env, drop_id, static_cast<uint8_t>(cnt > 64 ? 64 : cnt),
                                        static_cast<float>(hit.bx) + 0.5f,
                                        static_cast<float>(hit.by) + 0.5f,
                                        static_cast<float>(hit.bz) + 0.5f);
                    }
                    // Secondary drop (Gravel -> 10% Flint, Leaves -> 5% Sapling, Grass -> 12% Seeds)
                    if (silk == 0 && bp.drop2_item_id > 0 && bp.drop2_chance_pct > 0) {
                        if (env.rng.next_int(100) < bp.drop2_chance_pct) {
                            spawn_item_drop(env, bp.drop2_item_id, 1,
                                            static_cast<float>(hit.bx) + 0.5f,
                                            static_cast<float>(hit.by) + 0.5f,
                                            static_cast<float>(hit.bz) + 0.5f);
                        }
                    }
                    if (silk == 0 && (bp.flags & BF_ORE)) {
                        spawn_item_drop(env, 0, 1,
                                        static_cast<float>(hit.bx) + 0.5f,
                                        static_cast<float>(hit.by) + 0.5f,
                                        static_cast<float>(hit.bz) + 0.5f, 3);
                    }
                }

                // Tool durability wear (respecting Unbreaking I-III!)
                if (held.count > 0 && hp.max_damage > 0 && bp.hardness > 0.0f) {
                    int unb = get_enchant(held, ENCH_UNBREAKING);
                    if (unb == 0 || env.rng.next_int(unb + 1) == 0) {
                        held.damage++;
                        if (held.damage >= hp.max_damage) {
                            held = {};
                        }
                    }
                }
            }
        }
        } // end else (mine_delay == 0)
    } else {
        p.is_mining = 0;
        p.mine_progress = 0.0f;
        p.mine_delay = 0;
    }

    // 6. Item Use / Eating / Shield / Bucket / Flint & Steel / Block Placement
    p.blocking_shield = 0;
    if (act.use_place && held.count > 0) {
        // Shield blocking (offhand or mainhand)
        bool has_shield = (hp.flags & IF_SHIELD) ||
                          (p.offhand.count > 0 && (reg.items[p.offhand.item_id].flags & IF_SHIELD));
        if ((hp.flags & IF_FOOD) && (p.food_level < 20 || (hp.flags & IF_ALWAYS_EAT))) {
            p.use_mode = 1; // Eating
            p.use_ticks++;
            if (p.use_ticks >= mc::EAT_DURATION_TICKS) {
                int nf = p.food_level + hp.food_nutrition;
                p.food_level = static_cast<int8_t>(nf > 20 ? 20 : nf);
                p.saturation = fminf(p.saturation + hp.food_saturation, static_cast<float>(p.food_level));
                if (held.item_id == ItemId::GOLDEN_APPLE) {
                    p.absorption = fmaxf(p.absorption, 4.0f);
                    p.effect_ticks[mc::EFF_REGENERATION] = 100;
                    p.effect_amp[mc::EFF_REGENERATION] = 1;
                } else if (held.item_id == ItemId::ENCHANTED_GOLDEN_APPLE) {
                    p.absorption = fmaxf(p.absorption, 16.0f);
                    p.effect_ticks[mc::EFF_REGENERATION] = 400;
                    p.effect_amp[mc::EFF_REGENERATION] = 1;
                    p.effect_ticks[mc::EFF_RESISTANCE] = 6000;
                    p.effect_amp[mc::EFF_RESISTANCE] = 0;
                    p.effect_ticks[mc::EFF_FIRE_RES] = 6000;
                    p.effect_amp[mc::EFF_FIRE_RES] = 0;
                }
                held.count--;
                if (held.count == 0) held.item_id = 0;
                p.use_mode = 0;
                p.use_ticks = 0;
            }
        } else if (hp.flags & IF_BUCKET_EMPTY) {
            BlockHit fhit = raycast_voxel(pool, delta, reg, p.x, p.y + eye_h, p.z,
                                          view.x, view.y, view.z, mc::BLOCK_INTERACT_RANGE, true);
            if (fhit.hit) {
                uint8_t fmeta = 0;
                uint16_t fbid = world_get_block_and_meta(pool, delta, fhit.bx, fhit.by, fhit.bz, &fmeta);
                if (fmeta == mc::FLUID_SOURCE &&
                    (reg.blocks[fbid].behavior_class == BEHAVIOR_WATER || reg.blocks[fbid].behavior_class == BEHAVIOR_LAVA)) {
                    uint16_t new_bucket = (reg.blocks[fbid].behavior_class == BEHAVIOR_WATER)
                                          ? ItemId::WATER_BUCKET : ItemId::LAVA_BUCKET;
                    world_set_block(pool, delta, fhit.bx, fhit.by, fhit.bz, BlockId::AIR, 0);
                    world_notify_neighbors(pool, delta, reg, fhit.bx, fhit.by, fhit.bz);
                    held.item_id = new_bucket;
                }
            }
        } else if ((hp.flags & IF_BUCKET_WATER) || (hp.flags & IF_BUCKET_LAVA)) {
            if (hit.hit) {
                uint8_t hmeta = 0;
                uint16_t hbid = world_get_block_and_meta(pool, delta, hit.bx, hit.by, hit.bz, &hmeta);
                const BlockProps& hbp = reg.blocks[hbid];
                // Waterlogging: water bucket on slab/stair/fence/trapdoor waterlogs it!
                if ((hp.flags & IF_BUCKET_WATER) &&
                    (hbp.shape_class == SHAPE_SLAB || hbp.shape_class == SHAPE_STAIR ||
                     hbp.shape_class == SHAPE_FENCE || hbp.behavior_class == BEHAVIOR_TRAPDOOR)) {
                    world_set_block(pool, delta, hit.bx, hit.by, hit.bz, hbid, static_cast<uint8_t>(hmeta | 0x80u));
                    held.item_id = ItemId::BUCKET;
                } else if (hbid == BlockId::CAULDRON) {
                    // Fill cauldron with Water or Lava!
                    world_set_block(pool, delta, hit.bx, hit.by, hit.bz,
                                    (hp.flags & IF_BUCKET_WATER) ? BlockId::WATER_CAULDRON : BlockId::LAVA_CAULDRON, 3);
                    held.item_id = ItemId::BUCKET;
                } else {
                    int px = hit.bx + hit.nx, py = hit.by + hit.ny, pz = hit.bz + hit.nz;
                    if (world_in_bounds(pool, px, py, pz)) {
                        uint16_t fluid_b = (hp.flags & IF_BUCKET_WATER) ? BlockId::WATER : BlockId::LAVA;
                        world_set_block(pool, delta, px, py, pz, fluid_b, mc::FLUID_SOURCE);
                        uint16_t fdelay = (fluid_b == BlockId::WATER) ? 5 : ((delta.dimension == mc::DIM_NETHER) ? 10 : 30);
                        world_schedule_tick(delta, px, py, pz, fdelay, BTICK_FLUID);
                        held.item_id = ItemId::BUCKET;
                    }
                }
            }
        } else if (hp.flags & IF_FLINT_AND_STEEL) {
            if (hit.hit) {
                if (reg.blocks[hit.block_id].behavior_class == BEHAVIOR_TNT) {
                    world_schedule_tick(delta, hit.bx, hit.by, hit.bz, 80, BTICK_TNT);
                } else {
                    int px = hit.bx + hit.nx, py = hit.by + hit.ny, pz = hit.bz + hit.nz;
                    if (world_in_bounds(pool, px, py, pz) && world_get_block(pool, delta, px, py, pz) == BlockId::AIR) {
                        if (!try_ignite_nether_portal(pool, delta, px, py, pz)) {
                            world_set_block(pool, delta, px, py, pz, BlockId::FIRE, 0);
                            world_schedule_tick(delta, px, py, pz, 30, BTICK_FIRE);
                        }
                    }
                }
            }
        } else if (hp.tool_type == TOOL_HOE && hit.hit) {
            // Till Grass/Dirt into Farmland!
            if (hit.block_id == BlockId::GRASS_BLOCK || hit.block_id == BlockId::DIRT || hit.block_id == BlockId::DIRT_PATH) {
                if (world_get_block(pool, delta, hit.bx, hit.by + 1, hit.bz) == BlockId::AIR) {
                    world_set_block(pool, delta, hit.bx, hit.by, hit.bz, BlockId::FARMLAND, 0);
                }
            }
        } else if (held.item_id == ItemId::ENDER_EYE && hit.hit && hit.block_id == BlockId::END_PORTAL_FRAME) {
            uint8_t fmeta = 0;
            world_get_block_and_meta(pool, delta, hit.bx, hit.by, hit.bz, &fmeta);
            if ((fmeta & 0x04u) == 0u) {
                world_set_block(pool, delta, hit.bx, hit.by, hit.bz, BlockId::END_PORTAL_FRAME, static_cast<uint8_t>(fmeta | 0x04u));
                held.count--;
                if (held.count == 0) held = {};
                env.stats.reward_step += 0.5f;
                // Check if this completed a 12-frame End Portal ring!
                bool lit = false;
                for (int oz = -2; oz <= 2 && !lit; ++oz) {
                    for (int ox = -2; ox <= 2 && !lit; ++ox) {
                        int cx = hit.bx + ox, cy = hit.by, cz = hit.bz + oz;
                        bool all12 = true;
                        for (int k = -1; k <= 1 && all12; ++k) {
                            const int coords[4][2] = {{cx + k, cz - 2}, {cx + k, cz + 2}, {cx - 2, cz + k}, {cx + 2, cz + k}};
                            for (int side = 0; side < 4; ++side) {
                                uint8_t cm = 0;
                                uint16_t cb = world_get_block_and_meta(pool, delta, coords[side][0], cy, coords[side][1], &cm);
                                if (cb != BlockId::END_PORTAL_FRAME || (cm & 0x04u) == 0u) { all12 = false; break; }
                            }
                        }
                        if (all12) {
                            for (int dz = -1; dz <= 1; ++dz)
                                for (int dx = -1; dx <= 1; ++dx)
                                    world_set_block(pool, delta, cx + dx, cy, cz + dz, BlockId::END_PORTAL, 0);
                            env.stats.reward_step += 5.0f;
                            lit = true;
                        }
                    }
                }
            }
        } else if (held.item_id == ItemId::BONE_MEAL && hit.hit) {
            uint8_t cmeta = 0;
            uint16_t cb = world_get_block_and_meta(pool, delta, hit.bx, hit.by, hit.bz, &cmeta);
            if (reg.blocks[cb].behavior_class == BEHAVIOR_CROP && cmeta < 7) {
                uint8_t nm = static_cast<uint8_t>(cmeta + 3 > 7 ? 7 : cmeta + 3);
                world_set_block(pool, delta, hit.bx, hit.by, hit.bz, cb, nm);
                held.count--; if (held.count == 0) held = {};
            } else if (reg.blocks[cb].behavior_class == BEHAVIOR_SAPLING) {
                grow_sapling_into_tree(pool, delta, hit.bx, hit.by, hit.bz);
                held.count--; if (held.count == 0) held = {};
            }
        } else if (held.item_id == ItemId::POTION) {
            // Drink Potion! (instant 32-tick drink or direct effect)
            p.use_mode = 1;
            p.use_ticks++;
            if (p.use_ticks >= mc::EAT_DURATION_TICKS) {
                uint8_t pt = static_cast<uint8_t>(held.damage);
                if (pt == mc::POT_HEALING)     p.health = fminf(p.max_health, p.health + 4.0f);
                else if (pt == mc::POT_HEALING_II) p.health = fminf(p.max_health, p.health + 8.0f);
                else if (pt == mc::POT_STRENGTH)    { p.effect_ticks[mc::EFF_STRENGTH] = 3600; p.effect_amp[mc::EFF_STRENGTH] = 0; }
                else if (pt == mc::POT_STRENGTH_II) { p.effect_ticks[mc::EFF_STRENGTH] = 1800; p.effect_amp[mc::EFF_STRENGTH] = 1; }
                else if (pt == mc::POT_SPEED)       { p.effect_ticks[mc::EFF_SPEED]    = 3600; p.effect_amp[mc::EFF_SPEED]    = 0; }
                else if (pt == mc::POT_SPEED_II)    { p.effect_ticks[mc::EFF_SPEED]    = 1800; p.effect_amp[mc::EFF_SPEED]    = 1; }
                else if (pt == mc::POT_FIRE_RES)    { p.effect_ticks[mc::EFF_FIRE_RES] = 3600; p.effect_amp[mc::EFF_FIRE_RES] = 0; }
                else if (pt == mc::POT_REGEN)       { p.effect_ticks[mc::EFF_REGENERATION] = 900; p.effect_amp[mc::EFF_REGENERATION] = 0; }
                else if (pt == mc::POT_REGEN_II)    { p.effect_ticks[mc::EFF_REGENERATION] = 450; p.effect_amp[mc::EFF_REGENERATION] = 1; }
                else if (pt == mc::POT_SLOW_FALL)   { p.effect_ticks[mc::EFF_SLOW_FALLING] = 1800; p.effect_amp[mc::EFF_SLOW_FALLING] = 0; }
                held = make_stack(ItemId::GLASS_BOTTLE, 1);
                p.use_mode = 0; p.use_ticks = 0;
            }
        } else if (held.item_id == ItemId::FIREWORK_ROCKET && p.elytra_gliding && p.firework_boost_ticks == 0) {
            // Firework Rocket Elytra Boost!
            p.firework_boost_ticks = 30;
            held.count--; if (held.count == 0) held = {};
        } else if (hp.place_block_id != 0xFFFF && hit.hit) {
            // Place block adjacent to hit face (or replace replaceable block)
            int px = hit.bx, py = hit.by, pz = hit.bz;
            if (!(reg.blocks[hit.block_id].flags & BF_REPLACEABLE)) {
                px += hit.nx; py += hit.ny; pz += hit.nz;
            }
            if (world_in_bounds(pool, px, py, pz)) {
                uint16_t existing = world_get_block(pool, delta, px, py, pz);
                const BlockProps& ebp = reg.blocks[existing];
                if ((ebp.flags & BF_AIR) || (ebp.flags & BF_REPLACEABLE) || (ebp.flags & BF_LIQUID)) {
                    // Ensure placed solid block does not overlap player AABB
                    float ph = p.sneaking ? mc::PLAYER_HEIGHT_CROUCHING : mc::PLAYER_HEIGHT_STANDING;
                    AABB pbox = AABB::from_entity(p.x, p.y, p.z, mc::PLAYER_WIDTH, ph);
                    AABB bbox;
                    bool overlap = get_block_collision_box(reg.blocks[hp.place_block_id], 0, px, py, pz, bbox) &&
                                   pbox.intersects(bbox);
                    if (!overlap) {
                        world_set_block(pool, delta, px, py, pz, hp.place_block_id, 0);
                        world_notify_neighbors(pool, delta, reg, px, py, pz);
                        // Register placed furnace or brewing stand or crop growth tick
                        if (reg.blocks[hp.place_block_id].behavior_class == BEHAVIOR_FURNACE) {
                            for (int fi = 0; fi < mc::MAX_FURNACES_PER_ENV; ++fi) {
                                if (!env.furnaces[fi].active) {
                                    env.furnaces[fi] = {};
                                    env.furnaces[fi].x = static_cast<int16_t>(px);
                                    env.furnaces[fi].y = static_cast<int16_t>(py);
                                    env.furnaces[fi].z = static_cast<int16_t>(pz);
                                    env.furnaces[fi].active = 1;
                                    env.furnaces[fi].dimension = p.dimension;
                                    break;
                                }
                            }
                        } else if (hp.place_block_id == BlockId::BREWING_STAND) {
                            for (int bi = 0; bi < mc::MAX_BREWING_PER_ENV; ++bi) {
                                if (!env.brew_stands[bi].active) {
                                    env.brew_stands[bi] = {};
                                    env.brew_stands[bi].x = static_cast<int16_t>(px);
                                    env.brew_stands[bi].y = static_cast<int16_t>(py);
                                    env.brew_stands[bi].z = static_cast<int16_t>(pz);
                                    env.brew_stands[bi].active = 1;
                                    env.brew_stands[bi].dimension = p.dimension;
                                    break;
                                }
                            }
                        } else if (hp.place_block_id == BlockId::HOPPER) {
                            for (int hi = 0; hi < mc::MAX_HOPPERS_PER_ENV; ++hi) {
                                if (!env.hoppers[hi].active) {
                                    env.hoppers[hi] = {};
                                    env.hoppers[hi].x = static_cast<int16_t>(px);
                                    env.hoppers[hi].y = static_cast<int16_t>(py);
                                    env.hoppers[hi].z = static_cast<int16_t>(pz);
                                    env.hoppers[hi].dir_x = 0; env.hoppers[hi].dir_y = -1; env.hoppers[hi].dir_z = 0;
                                    env.hoppers[hi].active = 1;
                                    env.hoppers[hi].dimension = p.dimension;
                                    break;
                                }
                            }
                        } else if (reg.blocks[hp.place_block_id].behavior_class == BEHAVIOR_CROP ||
                                   reg.blocks[hp.place_block_id].behavior_class == BEHAVIOR_SAPLING) {
                            world_schedule_tick(delta, px, py, pz, 200, BTICK_CROP);
                        }
                        held.count--;
                        if (held.count == 0) held.item_id = 0;
                        env.stats.blocks_placed++;
                    }
                }
            }
        } else if (has_shield && p.shield_disable_ticks == 0) {
            p.use_mode = 3;
            p.use_ticks++;
            if (p.use_ticks >= mc::SHIELD_RAISE_DELAY) {
                p.blocking_shield = 1;
            }
        }
    } else if (!act.use_place && p.use_mode != 2) {
        p.use_mode = 0;
        p.use_ticks = 0;
    }
}

} // namespace mccuda
