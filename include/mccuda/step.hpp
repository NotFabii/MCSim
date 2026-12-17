#pragma once

#include "mccuda/constants.hpp"
#include "mccuda/math_utils.hpp"
#include "mccuda/registry_types.hpp"
#include "mccuda/generated/ids.hpp"
#include "mccuda/world.hpp"
#include "mccuda/state.hpp"
#include "mccuda/physics.hpp"
#include "mccuda/interactions.hpp"
#include "mccuda/mobs.hpp"
#include "mccuda/progression.hpp"
#include "mccuda/block_entities.hpp"
#include <cmath>

namespace mccuda {

// ============================================================================
// Environment Reset (In-Place GPU/CPU Reset, Zero Allocations)
// ============================================================================

MCCUDA_HD void reset_env(
    EnvState& env,
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    const RegistryTables& reg,
    const SimConfig& cfg,
    int env_id,
    uint64_t seed)
{
    env.rng = Xoroshiro128PP::from_seed(seed ^ (static_cast<uint64_t>(env_id) * 0x9E3779B97F4A7C15ULL));
    env.base_world_id = env_id % pool.num_worlds;
    env.world_time    = 1000; // Morning
    env.episode_tick  = 0;
    env.delta_count   = 0;
    env.stats         = {};

    // Clear sparse delta table & block tick queue
    for (int i = 0; i < mc::DELTA_TABLE_CAPACITY; ++i) {
        delta.entries[i].occupied = 0;
        delta.entries[i].key      = 0xFFFFFFFFu;
    }
    for (int i = 0; i < mc::MAX_BLOCK_TICKS_PER_ENV; ++i) {
        delta.tick_queue[i].active = 0;
    }

    // Clear mobs, drops, projectiles, furnaces, chests, brewing stands, crystals
    for (int i = 0; i < mc::MAX_MOBS_PER_ENV; ++i)     env.mobs[i]        = {};
    for (int i = 0; i < mc::MAX_DROPS_PER_ENV; ++i)    env.drops[i]       = {};
    for (int i = 0; i < mc::MAX_PROJ_PER_ENV; ++i)     env.projs[i]       = {};
    for (int i = 0; i < mc::MAX_FURNACES_PER_ENV; ++i) env.furnaces[i]    = {};
    for (int i = 0; i < mc::MAX_CHESTS_PER_ENV; ++i)   env.chests[i]      = {};
    for (int i = 0; i < mc::MAX_BREWING_PER_ENV; ++i)  env.brew_stands[i] = {};
    for (int i = 0; i < mc::MAX_HOPPERS_PER_ENV; ++i)  env.hoppers[i]     = {};
    for (int i = 0; i < mc::MAX_CRYSTALS_PER_ENV; ++i) env.crystals[i]    = {};

    env.world_origin_x = 0;
    env.world_origin_z = 0;
    env.weather_timer  = 6000 + env.rng.next_int(6000);
    init_structure_chests(env, pool);

    // Find safe spawn position near world center
    int sx = pool.size_x / 2;
    int sz = pool.size_z / 2;
    int sy = world_get_sky_height(pool, env.base_world_id, sx, sz, mc::DIM_OVERWORLD);
    if (sy < pool.sea_level) sy = pool.sea_level + 1;
    if (sy >= pool.size_y - 3) sy = pool.size_y - 4;

    PlayerState& p = env.player;
    p = {};
    p.x = static_cast<float>(sx) + 0.5f;
    p.y = static_cast<float>(sy) + 0.01f;
    p.z = static_cast<float>(sz) + 0.5f;
    p.yaw = env.rng.next_float() * 360.0f - 180.0f;
    p.pitch = 0.0f;
    p.on_ground = 1;
    p.health = mc::MAX_HEALTH;
    p.max_health = mc::MAX_HEALTH;
    p.air_supply = mc::MAX_AIR_SUPPLY;
    p.food_level = mc::DEFAULT_FOOD;
    p.saturation = mc::DEFAULT_SATURATION;
    p.attack_ticker = 100;

    // Spawn Villager + Iron Golem near the Village Blacksmith
    if (cfg.initial_mobs >= 2) {
        int vx = clampi(sx + 10, 6, pool.size_x - 10) + 3;
        int vz = clampi(sz + 8,  6, pool.size_z - 10) - 1;
        int vy = world_get_sky_height(pool, env.base_world_id, vx, vz, mc::DIM_OVERWORLD);
        if (vy > pool.sea_level && vy < pool.size_y - 3) {
            spawn_mob(env, reg, EntityId::VILLAGER,   static_cast<float>(vx) + 0.5f, static_cast<float>(vy), static_cast<float>(vz) + 0.5f);
            spawn_mob(env, reg, EntityId::IRON_GOLEM, static_cast<float>(vx) + 2.5f, static_cast<float>(vy), static_cast<float>(vz) + 0.5f);
        }
    }

    // Spawn initial passive & hostile mobs around world
    for (int m = 0; m < cfg.initial_mobs && m < mc::MAX_MOBS_PER_ENV; ++m) {
        float ang = env.rng.next_float() * 2.0f * mc::PI_F;
        float rad = 10.0f + env.rng.next_float() * 18.0f;
        int mx = clampi(fast_floor(p.x + cosf(ang) * rad), 3, pool.size_x - 4);
        int mz = clampi(fast_floor(p.z + sinf(ang) * rad), 3, pool.size_z - 4);
        int my = world_get_sky_height(pool, env.base_world_id, mx, mz, mc::DIM_OVERWORLD);
        if (my > pool.sea_level && my < pool.size_y - 3) {
            uint16_t et = EntityId::COW;
            int r = m % 6;
            if (r == 0)      et = EntityId::COW;
            else if (r == 1) et = EntityId::PIG;
            else if (r == 2) et = EntityId::SHEEP;
            else if (r == 3) et = EntityId::CHICKEN;
            else if (r == 4 && cfg.difficulty > 0) et = EntityId::ZOMBIE;
            else if (r == 5 && cfg.difficulty > 0) et = EntityId::SKELETON;
            spawn_mob(env, reg, et, static_cast<float>(mx) + 0.5f, static_cast<float>(my), static_cast<float>(mz) + 0.5f);
        }
    }
}

// ============================================================================
// Rich GPU RL Observation Builder (Player 64-d + Voxel 11x9x11 + 16 Nearest Entities)
// ============================================================================

MCCUDA_HD void build_observations(
    const EnvState& env,
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    const RegistryTables& reg,
    float*    out_player_obs,  // [OBS_PLAYER_DIM]
    int16_t*  out_voxel_obs,   // [OBS_VOXEL_COUNT]
    float*    out_entity_obs)  // [OBS_NEAREST_ENTITIES * OBS_ENTITY_FEAT_DIM]
{
    const PlayerState& p = env.player;

    if (out_player_obs) {
        for (int i = 0; i < mc::OBS_PLAYER_DIM; ++i) out_player_obs[i] = 0.0f;

        float armor, tough, kbres;
        compute_player_armor(p, reg, armor, tough, kbres);

        int idx = 0;
        out_player_obs[idx++] = p.x / static_cast<float>(pool.size_x);
        out_player_obs[idx++] = p.y / static_cast<float>(pool.size_y);
        out_player_obs[idx++] = p.z / static_cast<float>(pool.size_z);
        out_player_obs[idx++] = p.vx;
        out_player_obs[idx++] = p.vy;
        out_player_obs[idx++] = p.vz;
        out_player_obs[idx++] = sinf(p.yaw * mc::DEG_TO_RAD);
        out_player_obs[idx++] = cosf(p.yaw * mc::DEG_TO_RAD);
        out_player_obs[idx++] = p.pitch / 90.0f;
        out_player_obs[idx++] = p.health / p.max_health;
        out_player_obs[idx++] = p.absorption / 20.0f;
        out_player_obs[idx++] = static_cast<float>(p.food_level) / 20.0f;
        out_player_obs[idx++] = p.saturation / 20.0f;
        out_player_obs[idx++] = static_cast<float>(p.air_supply) / static_cast<float>(mc::MAX_AIR_SUPPLY);
        out_player_obs[idx++] = p.fire_ticks > 0 ? 1.0f : 0.0f;
        out_player_obs[idx++] = static_cast<float>(p.on_ground);
        out_player_obs[idx++] = static_cast<float>(p.in_water);
        out_player_obs[idx++] = static_cast<float>(p.in_lava);
        out_player_obs[idx++] = static_cast<float>(p.sprinting);
        out_player_obs[idx++] = static_cast<float>(p.sneaking);
        out_player_obs[idx++] = static_cast<float>(p.on_climbable);
        out_player_obs[idx++] = clampf(p.fall_distance / 20.0f, 0.0f, 1.0f);
        out_player_obs[idx++] = armor / 20.0f;
        out_player_obs[idx++] = tough / 12.0f;
        out_player_obs[idx++] = clampf(static_cast<float>(p.attack_ticker) / 20.0f, 0.0f, 1.0f);
        out_player_obs[idx++] = static_cast<float>(p.invuln_time) / 20.0f;
        out_player_obs[idx++] = static_cast<float>(env.world_time) / static_cast<float>(mc::TICKS_PER_DAY);
        out_player_obs[idx++] = static_cast<float>(p.xp_level) / 30.0f;
        out_player_obs[idx++] = static_cast<float>(p.selected_slot) / 8.0f;
        out_player_obs[idx++] = static_cast<float>(p.look_hit);
        out_player_obs[idx++] = p.look_dist / mc::BLOCK_INTERACT_RANGE;
        out_player_obs[idx++] = static_cast<float>(p.look_block_id) / static_cast<float>(reg.num_blocks);
        out_player_obs[idx++] = p.mine_progress;
        out_player_obs[idx++] = static_cast<float>(p.look_nx);
        out_player_obs[idx++] = static_cast<float>(p.look_ny);
        out_player_obs[idx++] = static_cast<float>(p.look_nz);

        // Held item properties (6 floats)
        const ItemStack& held = p.inv[p.selected_slot];
        const ItemProps& hp = reg.items[held.item_id < reg.num_items ? held.item_id : 0];
        out_player_obs[idx++] = static_cast<float>(held.item_id) / static_cast<float>(reg.num_items);
        out_player_obs[idx++] = static_cast<float>(held.count) / 64.0f;
        out_player_obs[idx++] = hp.attack_damage / 10.0f;
        out_player_obs[idx++] = hp.tool_speed / 12.0f;
        out_player_obs[idx++] = static_cast<float>(hp.tool_tier) / 5.0f;
        out_player_obs[idx++] = (hp.flags & IF_FOOD) ? 1.0f : 0.0f;

        // Key survival resource counts (12 floats: logs, planks, sticks, cobble, coal, iron_ore/raw, iron_ingot, diamond, food, arrows, crafting_table, furnace)
        out_player_obs[idx++] = fminf(1.0f, static_cast<float>(inv_count_matching(p, reg, 0xFFFF, 1 /*LOGS*/)) / 64.0f);
        out_player_obs[idx++] = fminf(1.0f, static_cast<float>(inv_count_matching(p, reg, 0xFFFF, 0 /*PLANKS*/)) / 64.0f);
        out_player_obs[idx++] = fminf(1.0f, static_cast<float>(inv_count_matching(p, reg, ItemId::STICK, 0)) / 64.0f);
        out_player_obs[idx++] = fminf(1.0f, static_cast<float>(inv_count_matching(p, reg, ItemId::COBBLESTONE, 0)) / 64.0f);
        out_player_obs[idx++] = fminf(1.0f, static_cast<float>(inv_count_matching(p, reg, ItemId::COAL, 0)) / 64.0f);
        out_player_obs[idx++] = fminf(1.0f, static_cast<float>(inv_count_matching(p, reg, ItemId::RAW_IRON, 0)) / 64.0f);
        out_player_obs[idx++] = fminf(1.0f, static_cast<float>(inv_count_matching(p, reg, ItemId::IRON_INGOT, 0)) / 64.0f);
        out_player_obs[idx++] = fminf(1.0f, static_cast<float>(inv_count_matching(p, reg, ItemId::DIAMOND, 0)) / 16.0f);
        out_player_obs[idx++] = fminf(1.0f, static_cast<float>(inv_count_matching(p, reg, ItemId::CRAFTING_TABLE, 0)) / 4.0f);
        out_player_obs[idx++] = fminf(1.0f, static_cast<float>(inv_count_matching(p, reg, ItemId::FURNACE, 0)) / 4.0f);
        out_player_obs[idx++] = fminf(1.0f, static_cast<float>(inv_count_matching(p, reg, 0xFFFF, 9 /*ARROWS*/)) / 64.0f);
        out_player_obs[idx++] = static_cast<float>(world_get_biome(pool, delta.base_world_id, fast_floor(p.x), fast_floor(p.z))) / 14.0f;

        // Remaining 10 floats: compact hotbar item IDs (0..8) + biome sky height delta
        for (int h = 0; h < mc::HOTBAR_SLOTS && idx < mc::OBS_PLAYER_DIM; ++h) {
            out_player_obs[idx++] = static_cast<float>(p.inv[h].item_id) / static_cast<float>(reg.num_items);
        }
        if (idx < mc::OBS_PLAYER_DIM) {
            out_player_obs[idx++] = static_cast<float>(p.dimension) * 0.5f;
        }
    }

    // Local 11x9x11 voxel observation centered on player
    if (out_voxel_obs) {
        int px = fast_floor(p.x);
        int py = fast_floor(p.y);
        int pz = fast_floor(p.z);
        int vi = 0;
        for (int dy = -mc::OBS_VOXEL_RY; dy <= mc::OBS_VOXEL_RY; ++dy) {
            for (int dz = -mc::OBS_VOXEL_RZ; dz <= mc::OBS_VOXEL_RZ; ++dz) {
                for (int dx = -mc::OBS_VOXEL_RX; dx <= mc::OBS_VOXEL_RX; ++dx) {
                    out_voxel_obs[vi++] = static_cast<int16_t>(world_get_block(pool, delta, px + dx, py + dy, pz + dz));
                }
            }
        }
    }

    // Nearest 16 mobs observation
    if (out_entity_obs) {
        for (int i = 0; i < mc::OBS_NEAREST_ENTITIES * mc::OBS_ENTITY_FEAT_DIM; ++i) {
            out_entity_obs[i] = 0.0f;
        }
        Vec3f view = view_vector(p.pitch, p.yaw);
        int out_k = 0;
        for (int i = 0; i < mc::MAX_MOBS_PER_ENV && out_k < mc::OBS_NEAREST_ENTITIES; ++i) {
            const MobState& m = env.mobs[i];
            if (!m.active || m.dimension != p.dimension) continue;
            float rx = m.x - p.x;
            float ry = m.y - p.y;
            float rz = m.z - p.z;
            float dist = sqrtf(rx * rx + ry * ry + rz * rz) + 1e-5f;
            if (dist > 48.0f) continue;

            const EntityProps& ep = reg.entities[m.entity_type];
            float* dst = out_entity_obs + out_k * mc::OBS_ENTITY_FEAT_DIM;
            dst[0]  = 1.0f; // present flag
            dst[1]  = static_cast<float>(m.entity_type) / static_cast<float>(reg.num_entities);
            dst[2]  = rx / 48.0f;
            dst[3]  = ry / 48.0f;
            dst[4]  = rz / 48.0f;
            dst[5]  = m.vx;
            dst[6]  = m.vy;
            dst[7]  = m.vz;
            dst[8]  = m.hp / (m.max_hp > 0.0f ? m.max_hp : 1.0f);
            dst[9]  = (ep.flags & EF_HOSTILE) ? 1.0f : 0.0f;
            dst[10] = dist / 48.0f;
            dst[11] = (rx * view.x + ry * view.y + rz * view.z) / dist; // aim alignment dot
            out_k++;
        }
    }
}

// ============================================================================
// Master Single-Tick Step Function (__host__ __device__ CPU/GPU Parity!)
// ============================================================================

MCCUDA_HD void step_env(
    EnvState& env,
    const BaseWorldPool& pool,
    WorldDeltaView delta,
    const RegistryTables& reg,
    const SimConfig& cfg,
    const ActionInput& act,
    int env_id,
    float*   out_player_obs,
    int16_t* out_voxel_obs,
    float*   out_entity_obs,
    float*   out_reward,
    uint8_t* out_done)
{
    const EnvStats prev_stats = env.stats;
    env.stats.reward_step = 0.0f;
    env.stats.done = 0;
    delta.dimension = env.player.dimension;

    // 1. Advance time of day & weather cycle
    if (cfg.enable_day_cycle) {
        env.world_time = (env.world_time + 1) % mc::TICKS_PER_DAY;
    }
    if (env.weather_timer > 0) {
        env.weather_timer--;
    } else {
        env.stats.raining ^= 1u;
        env.weather_timer = env.stats.raining ? (2400 + env.rng.next_int(3600)) : (6000 + env.rng.next_int(6000));
    }
    env.episode_tick++;

    // 2. Player physics, voxel collision, fluids, fall/fire/drowning damage, hunger, effects
    step_player_physics(env, pool, delta, reg, cfg, act);

    // 2B. Portal Detection & Dimension Teleportation (Overworld <-> Nether <-> The End)
    {
        PlayerState& p = env.player;
        if (p.portal_cooldown > 0) p.portal_cooldown--;
        uint16_t b_in = world_get_block(pool, delta, fast_floor(p.x), fast_floor(p.y + 0.5f), fast_floor(p.z));
        if (p.portal_cooldown == 0 && b_in == BlockId::NETHER_PORTAL) {
            p.portal_ticks++;
            if (p.portal_ticks >= 80) {
                uint8_t dst = (p.dimension == mc::DIM_OVERWORLD) ? mc::DIM_NETHER : mc::DIM_OVERWORLD;
                teleport_player_dimension(env, pool, delta, reg, dst);
                if (dst == mc::DIM_NETHER && cfg.difficulty > 0) {
                    spawn_mob(env, reg, EntityId::BLAZE,           p.x + 5.0f, p.y + 1.0f, p.z + 5.0f);
                    spawn_mob(env, reg, EntityId::WITHER_SKELETON, p.x - 4.0f, p.y,        p.z + 4.0f);
                }
            }
        } else if (p.portal_cooldown == 0 && b_in == BlockId::END_PORTAL) {
            uint8_t dst = (p.dimension == mc::DIM_END) ? mc::DIM_OVERWORLD : mc::DIM_END;
            teleport_player_dimension(env, pool, delta, reg, dst);
            if (dst == mc::DIM_END && !env.stats.dragon_killed) {
                bool has_dragon = false;
                for (int i = 0; i < mc::MAX_MOBS_PER_ENV; ++i)
                    if (env.mobs[i].active && env.mobs[i].dimension == mc::DIM_END && env.mobs[i].entity_type == EntityId::ENDER_DRAGON)
                        has_dragon = true;
                if (!has_dragon) {
                    spawn_mob(env, reg, EntityId::ENDER_DRAGON,
                              static_cast<float>(pool.size_x) * 0.5f,
                              static_cast<float>(pool.sea_level + 16),
                              static_cast<float>(pool.size_z) * 0.5f);
                }
            }
        } else {
            p.portal_ticks = 0;
        }
    }

    // 3. Player combat (melee attack + End Crystals + ranged bow/pearl/wind charge)
    bool attacked_mob = step_player_combat(env, pool, delta, reg, act);

    // 4. Block raycast, mining, placing, crafting, buckets, eating, doors, levers, buttons, furnaces
    step_player_block_and_item_interactions(env, pool, delta, reg, act, attacked_mob, cfg.difficulty);

    // 4B. Progression interactions (Enchanting, Anvil, Brewing, Trading, Taming, Chests, Smithing, Grindstone, Stonecutter, EnderChest, Barter, Vehicle, Cure)
    if (act.interact == mc::INTERACT_ENCHANT_T1)          interact_enchanting_table(env, pool, delta, reg, 1);
    else if (act.interact == mc::INTERACT_ENCHANT_T2)     interact_enchanting_table(env, pool, delta, reg, 2);
    else if (act.interact == mc::INTERACT_ENCHANT_T3)     interact_enchanting_table(env, pool, delta, reg, 3);
    else if (act.interact == mc::INTERACT_ANVIL_REPAIR)   interact_anvil(env, pool, delta, reg);
    else if (act.interact == mc::INTERACT_BREW_LOAD)      interact_brewing_stand(env, reg);
    else if (act.interact == mc::INTERACT_VILLAGER_TRADE) interact_villager_trade(env, reg);
    else if (act.interact == mc::INTERACT_TAME_BREED)     interact_tame_breed_shear(env, reg);
    else if (act.interact == mc::INTERACT_CHEST_LOOT)     interact_chest_loot(env, pool, delta, reg);
    else if (act.interact == mc::INTERACT_SMITHING)       interact_smithing_table(env, pool, delta, reg);
    else if (act.interact == mc::INTERACT_GRINDSTONE)     interact_grindstone(env, pool, delta);
    else if (act.interact == mc::INTERACT_STONECUTTER)    interact_stonecutter(env, pool, delta, reg);
    else if (act.interact == mc::INTERACT_ENDER_CHEST)    interact_ender_chest(env, pool, delta, reg);
    else if (act.interact == mc::INTERACT_BARTER_PIGLIN)  interact_piglin_barter(env, reg);
    else if (act.interact == mc::INTERACT_CURE_ZOMBIE)    interact_cure_zombie_villager(env, reg);
    else if (act.interact == mc::INTERACT_MOUNT_VEHICLE) {
        if (env.player.riding_vehicle != 0) env.player.riding_vehicle = 0;
        else env.player.riding_vehicle = env.player.in_water ? 1 : 2;
    }

    // 5. Tick active furnaces, brewing stands, hoppers, beacons/conduits, pressure plates, item drops & projectiles
    tick_furnaces(env, reg);
    tick_brewing_stands(env);
    tick_hoppers(env, pool, delta);
    step_block_entities(env, pool, delta, reg);
    step_village_raid(env, reg);
    step_pressure_plates(env, pool, delta, reg);
    step_item_drops(env, pool, delta, reg);
    step_projectiles(env, pool, delta, reg);

    // 6. Tick all mobs (3D A* pathfinding + AI + physics) & natural spawning
    step_mobs(env, pool, delta, reg, cfg);
    step_natural_spawning(env, pool, delta, reg, cfg);

    // 7. Scheduled block ticks & Random World Ticks (Grass spread, Leaf decay, Copper oxidation, Frosted Ice melt)
    if (cfg.enable_block_ticks) {
        step_block_ticks(env, pool, delta, reg);
        step_random_world_ticks(env, pool, delta, reg);
    }

    // 7B. Seamless Infinite World Chunk Streaming (when crossing window border, shift origin & stream into next base world!)
    if (env.player.dimension == mc::DIM_OVERWORLD && pool.num_worlds > 1) {
        int margin = 2;
        if (env.player.x <= static_cast<float>(margin)) {
            env.world_origin_x -= (pool.size_x - 8);
            env.player.x = static_cast<float>(pool.size_x - 6);
            env.base_world_id = (env.base_world_id + 1) % pool.num_worlds;
            env.player.y = static_cast<float>(world_get_sky_height(pool, env.base_world_id, fast_floor(env.player.x), fast_floor(env.player.z), 0)) + 0.1f;
        } else if (env.player.x >= static_cast<float>(pool.size_x - margin)) {
            env.world_origin_x += (pool.size_x - 8);
            env.player.x = 6.0f;
            env.base_world_id = (env.base_world_id + 1) % pool.num_worlds;
            env.player.y = static_cast<float>(world_get_sky_height(pool, env.base_world_id, fast_floor(env.player.x), fast_floor(env.player.z), 0)) + 0.1f;
        }
    }

    // 8. Check termination / truncation & apply configurable reward preset
    if (env.player.health <= 0.0f) {
        env.stats.done = 1;
        env.stats.reward_step -= 10.0f;
    } else if (cfg.max_episode_ticks > 0 && env.episode_tick >= cfg.max_episode_ticks) {
        env.stats.done = 2;
    }

    if (cfg.reward_preset != mc::REWARD_DEFAULT) {
        if (cfg.reward_preset == mc::REWARD_NONE) {
            env.stats.reward_step = 0.0f;
        } else {
            const float d_mined   = static_cast<float>(env.stats.blocks_mined      - prev_stats.blocks_mined);
            const float d_crafted = static_cast<float>(env.stats.items_crafted     - prev_stats.items_crafted);
            const float d_smelted = static_cast<float>(env.stats.items_smelted     - prev_stats.items_smelted);
            const float d_kills   = static_cast<float>(env.stats.mobs_killed       - prev_stats.mobs_killed);
            const float d_pickup  = static_cast<float>(env.stats.items_picked_up   - prev_stats.items_picked_up);
            const float d_portals = static_cast<float>(env.stats.portals_traversed - prev_stats.portals_traversed);
            const float d_barters = static_cast<float>(env.stats.piglin_barters    - prev_stats.piglin_barters);
            const float d_dragon  = static_cast<float>(env.stats.dragon_killed     - prev_stats.dragon_killed);
            const float d_dmg     = env.stats.damage_dealt - prev_stats.damage_dealt;
            const float death_pen = (env.stats.done == 1) ? -5.0f : 0.0f;

            if (cfg.reward_preset == mc::REWARD_WOOD_TO_IRON) {
                env.stats.reward_step = 0.15f * d_mined + 0.05f * d_pickup + 1.0f * d_crafted + 2.5f * d_smelted + death_pen;
            } else if (cfg.reward_preset == mc::REWARD_NETHER_BASTION) {
                env.stats.reward_step = 8.0f * d_portals + 3.0f * d_barters + 2.0f * d_kills + 0.1f * d_dmg + 0.1f * d_pickup + death_pen;
            } else if (cfg.reward_preset == mc::REWARD_ENDER_DRAGON) {
                env.stats.reward_step = 100.0f * d_dragon + 5.0f * d_portals + 0.25f * d_dmg + 1.0f * d_kills + death_pen;
            }
        }
    }

    if (out_reward) *out_reward = env.stats.reward_step;
    if (out_done)   *out_done   = env.stats.done;

    // 9. Auto-reset in-place on GPU if done
    if (env.stats.done != 0 && cfg.enable_auto_reset) {
        uint64_t next_seed = env.rng.next_u64();
        reset_env(env, pool, delta, reg, cfg, env_id, next_seed);
    }

    // 10. Build RL observations
    build_observations(env, pool, delta, reg, out_player_obs, out_voxel_obs, out_entity_obs);
}

} // namespace mccuda
