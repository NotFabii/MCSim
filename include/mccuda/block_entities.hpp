#pragma once

#include "mccuda/constants.hpp"
#include "mccuda/math_utils.hpp"
#include "mccuda/registry_types.hpp"
#include "mccuda/generated/ids.hpp"
#include "mccuda/world.hpp"
#include "mccuda/state.hpp"
#include "mccuda/interactions.hpp"

namespace mccuda {

// ============================================================================
// Block Entities: Beacon (1-4 Tier Pyramid), Conduit, Composter, Spawner
// ============================================================================

MCCUDA_HD bool is_beacon_base_block(uint16_t bid) {
    return bid == BlockId::IRON_BLOCK || bid == BlockId::GOLD_BLOCK ||
           bid == BlockId::EMERALD_BLOCK || bid == BlockId::DIAMOND_BLOCK ||
           bid == BlockId::NETHERITE_BLOCK;
}

// Compute exact Minecraft Beacon pyramid tier (0..4) underneath (bx, by, bz)
MCCUDA_HD int compute_beacon_tier(
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    int bx, int by, int bz)
{
    int tier = 0;
    for (int lvl = 1; lvl <= 4; ++lvl) {
        int y = by - lvl;
        if (y < 0) break;
        bool ok = true;
        for (int dx = -lvl; dx <= lvl && ok; ++dx) {
            for (int dz = -lvl; dz <= lvl && ok; ++dz) {
                if (!is_beacon_base_block(world_get_block(pool, delta, bx + dx, y, bz + dz))) {
                    ok = false;
                }
            }
        }
        if (ok) tier = lvl;
        else break;
    }
    return tier;
}

// Count Prismarine frame blocks in 5x5x5 shell around Conduit (vanilla needs >= 16 blocks to activate!)
MCCUDA_HD int count_conduit_frame(
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    int cx, int cy, int cz)
{
    int cnt = 0;
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            for (int dz = -2; dz <= 2; ++dz) {
                int ax = abs(dx), ay = abs(dy), az = abs(dz);
                bool on_ring = ((ax == 2 && ay == 2 && az <= 2) ||
                                (ax == 2 && az == 2 && ay <= 2) ||
                                (ay == 2 && az == 2 && ax <= 2));
                if (!on_ring) continue;
                uint16_t b = world_get_block(pool, delta, cx + dx, cy + dy, cz + dz);
                if (b == BlockId::PRISMARINE || b == BlockId::PRISMARINE_BRICKS ||
                    b == BlockId::DARK_PRISMARINE || b == BlockId::SEA_LANTERN) {
                    cnt++;
                }
            }
        }
    }
    return cnt;
}

// Tick nearby Beacons, Conduits & Monster Spawners every 80 ticks (exact vanilla Beacon pulse!)
MCCUDA_HD_FN void step_block_entities(
    EnvState& env,
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    const RegistryTables& reg)
{
    if ((env.episode_tick % 80) != 0) return;
    PlayerState& p = env.player;
    int px = fast_floor(p.x), py = fast_floor(p.y + 1.0f), pz = fast_floor(p.z);

    // Scan local 17x9x17 area around player for active Beacons / Conduits / Spawners
    for (int dy = -4; dy <= 4; ++dy) {
        for (int dz = -8; dz <= 8; ++dz) {
            for (int dx = -8; dx <= 8; ++dx) {
                int x = px + dx, y = py + dy, z = pz + dz;
                if (!world_in_bounds(pool, x, y, z)) continue;
                uint16_t bid = world_get_block(pool, delta, x, y, z);

                if (bid == BlockId::BEACON) {
                    int tier = compute_beacon_tier(pool, delta, x, y, z);
                    if (tier > 0) {
                        uint16_t dur = static_cast<uint16_t>((9 + tier * 2) * 20);
                        uint8_t amp = (tier >= 4) ? 1 : 0;
                        p.effect_ticks[mc::EFF_SPEED] = dur; p.effect_amp[mc::EFF_SPEED] = amp;
                        p.effect_ticks[mc::EFF_HASTE] = dur; p.effect_amp[mc::EFF_HASTE] = amp;
                        if (tier >= 2) { p.effect_ticks[mc::EFF_RESISTANCE] = dur; p.effect_amp[mc::EFF_RESISTANCE] = 0; }
                        if (tier >= 3) { p.effect_ticks[mc::EFF_STRENGTH]   = dur; p.effect_amp[mc::EFF_STRENGTH]   = amp; }
                        if (tier >= 4) { p.effect_ticks[mc::EFF_REGENERATION] = dur; p.effect_amp[mc::EFF_REGENERATION] = 0; }
                    }
                } else if (bid == BlockId::CONDUIT) {
                    int frame = count_conduit_frame(pool, delta, x, y, z);
                    if (frame >= 16) {
                        p.effect_ticks[mc::EFF_WATER_BREATH] = 260;
                        p.effect_ticks[mc::EFF_HASTE] = 260;
                        // Full 42-block Conduit damages nearby hostile mobs!
                        if (frame >= 42) {
                            for (int m = 0; m < mc::MAX_MOBS_PER_ENV; ++m) {
                                MobState& mob = env.mobs[m];
                                if (!mob.active || mob.dimension != p.dimension) continue;
                                if (!(reg.entities[mob.entity_type].flags & EF_HOSTILE)) continue;
                                float mdx = mob.x - x, mdy = mob.y - y, mdz = mob.z - z;
                                if (mdx * mdx + mdy * mdy + mdz * mdz < 64.0f) {
                                    mob.hp -= 4.0f;
                                    if (mob.hp <= 0.0f) mob.active = 0;
                                }
                            }
                        }
                    }
                } else if (bid == BlockId::SPAWNER && (env.episode_tick % 320) == 0) {
                    // Monster Spawner spawns a hostile mob nearby when player is within 16 blocks!
                    int active_m = 0;
                    for (int m = 0; m < mc::MAX_MOBS_PER_ENV; ++m) if (env.mobs[m].active) active_m++;
                    if (active_m < mc::MAX_MOBS_PER_ENV - 2) {
                        uint16_t stype = (delta.dimension == mc::DIM_NETHER) ? EntityId::BLAZE : EntityId::ZOMBIE;
                        spawn_mob(env, reg, stype, x + 1.5f, static_cast<float>(y), z + 0.5f);
                    }
                }
            }
        }
    }
}

// Sculk Catalyst Bloom: converts nearby Stone/Deepslate/Dirt into Sculk when a mob dies within 8 blocks!
MCCUDA_HD void trigger_sculk_catalyst_bloom(
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    float mx, float my, float mz)
{
    int cx = fast_floor(mx), cy = fast_floor(my), cz = fast_floor(mz);
    bool has_cat = false;
    for (int dy = -4; dy <= 4 && !has_cat; ++dy)
        for (int dz = -6; dz <= 6 && !has_cat; ++dz)
            for (int dx = -6; dx <= 6 && !has_cat; ++dx)
                if (world_get_block(pool, delta, cx + dx, cy + dy, cz + dz) == BlockId::SCULK_CATALYST)
                    has_cat = true;
    if (!has_cat) return;
    for (int dx = -1; dx <= 1; ++dx)
        for (int dz = -1; dz <= 1; ++dz) {
            uint16_t b = world_get_block(pool, delta, cx + dx, cy - 1, cz + dz);
            if (b == BlockId::STONE || b == BlockId::DEEPSLATE || b == BlockId::DIRT || b == BlockId::GRASS_BLOCK) {
                world_set_block(pool, delta, cx + dx, cy - 1, cz + dz, BlockId::SCULK, 0);
            }
        }
}

// Village Raid Engine (Bad Omen + near Villager -> spawns Raid waves -> victory grants Hero of the Village!)
MCCUDA_HD_FN void step_village_raid(
    EnvState& env,
    const RegistryTables& reg)
{
    PlayerState& p = env.player;
    if (p.dimension != mc::DIM_OVERWORLD) return;

    // Trigger raid if player has Bad Omen near a Villager!
    if (!env.stats.raid_active && p.effect_ticks[mc::EFF_BAD_OMEN] > 0) {
        bool near_villager = false;
        for (int i = 0; i < mc::MAX_MOBS_PER_ENV; ++i) {
            const MobState& m = env.mobs[i];
            if (m.active && m.entity_type == EntityId::VILLAGER) {
                float dx = m.x - p.x, dz = m.z - p.z;
                if (dx * dx + dz * dz < 400.0f) { near_villager = true; break; }
            }
        }
        if (near_villager) {
            p.effect_ticks[mc::EFF_BAD_OMEN] = 0;
            env.stats.raid_active = 1;
            env.stats.raid_wave   = 1;
            spawn_mob(env, reg, EntityId::PILLAGER,   p.x + 8.0f, p.y, p.z + 4.0f);
            spawn_mob(env, reg, EntityId::VINDICATOR, p.x - 8.0f, p.y, p.z + 4.0f);
        }
    } else if (env.stats.raid_active) {
        int raiders = 0;
        for (int i = 0; i < mc::MAX_MOBS_PER_ENV; ++i) {
            const MobState& m = env.mobs[i];
            if (!m.active || m.dimension != mc::DIM_OVERWORLD) continue;
            if (m.entity_type == EntityId::PILLAGER || m.entity_type == EntityId::VINDICATOR ||
                m.entity_type == EntityId::EVOKER || m.entity_type == EntityId::RAVAGER) {
                raiders++;
            }
        }
        if (raiders == 0) {
            if (env.stats.raid_wave < 2) {
                env.stats.raid_wave++;
                spawn_mob(env, reg, EntityId::EVOKER,  p.x + 8.0f, p.y, p.z - 4.0f);
                spawn_mob(env, reg, EntityId::RAVAGER, p.x - 8.0f, p.y, p.z - 4.0f);
            } else {
                // RAID VICTORY -> Hero of the Village!
                env.stats.raid_active = 0;
                env.stats.raids_won++;
                p.effect_ticks[mc::EFF_HERO_VILLAGE] = 6000;
                p.effect_amp[mc::EFF_HERO_VILLAGE]   = 0;
                env.stats.reward_step += 25.0f;
            }
        }
    }
}

// Composter interaction: adds compostable item (levels 0..7 -> level 8 drops Bone Meal!)
MCCUDA_HD bool interact_composter(
    EnvState& env,
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    int x, int y, int z)
{
    uint8_t lvl = 0;
    uint16_t bid = world_get_block_and_meta(pool, delta, x, y, z, &lvl);
    if (bid != BlockId::COMPOSTER) return false;
    if (lvl >= 8) {
        world_set_block(pool, delta, x, y, z, BlockId::COMPOSTER, 0);
        spawn_item_drop(env, ItemId::BONE_MEAL, 1, x + 0.5f, y + 1.0f, z + 0.5f);
        return true;
    }
    ItemStack& held = env.player.inv[env.player.selected_slot];
    if (held.count == 0) return false;
    bool compostable = (held.item_id == ItemId::WHEAT_SEEDS || held.item_id == ItemId::WHEAT ||
                        held.item_id == ItemId::CARROT || held.item_id == ItemId::POTATO ||
                        held.item_id == ItemId::BREAD || held.item_id == ItemId::OAK_LEAVES ||
                        held.item_id == ItemId::OAK_SAPLING);
    if (!compostable) return false;
    held.count--; if (held.count == 0) held = {};
    uint8_t next_lvl = static_cast<uint8_t>(lvl + 1);
    world_set_block(pool, delta, x, y, z, BlockId::COMPOSTER, next_lvl);
    return true;
}

} // namespace mccuda
