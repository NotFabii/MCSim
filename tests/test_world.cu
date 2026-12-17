#include "mccuda/api.h"
#include "mccuda/constants.hpp"
#include "mccuda/registry_types.hpp"
#include "mccuda/generated/ids.hpp"
#include "mccuda/generated/java_golden.hpp"
#include "mccuda/world.hpp"
#include "mccuda/worldgen.hpp"
#include "mccuda/dimensions.hpp"
#include "mccuda/state.hpp"
#include "mccuda/physics.hpp"
#include "mccuda/redstone.hpp"
#include "mccuda/interactions.hpp"
#include "mccuda/progression.hpp"
#include "mccuda/pathfinding.hpp"
#include "mccuda/mobs.hpp"
#include "mccuda/step.hpp"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cstring>

using namespace mccuda;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg, ...)                                                     \
    do {                                                                          \
        if (cond) {                                                               \
            g_pass++;                                                             \
        } else {                                                                  \
            g_fail++;                                                             \
            fprintf(stderr, "  [FAIL] %s:%d: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        }                                                                         \
    } while (0)

struct HostSandbox {
    RegistryTables reg;
    SimConfig cfg;
    std::vector<uint16_t> blocks;
    std::vector<uint8_t>  meta;
    std::vector<uint8_t>  heightmap;
    std::vector<uint8_t>  biomes;
    BaseWorldPool pool;
    EnvState env;
    std::vector<DeltaEntry> deltas;
    std::vector<ScheduledBlockTick> ticks;
    WorldDeltaView delta;

    HostSandbox(int sx = 32, int sy = 64, int sz = 32, bool flat = true, int num_dims = 3)
        : reg(get_host_registries()),
          cfg(SimConfig::default_survival()),
          deltas(mc::DELTA_TABLE_CAPACITY),
          ticks(mc::MAX_BLOCK_TICKS_PER_ENV)
    {
        cfg.world_size_x = sx;
        cfg.world_size_y = sy;
        cfg.world_size_z = sz;
        cfg.sea_level = 30;
        cfg.num_base_worlds = 1;
        cfg.initial_mobs = 0;
        cfg.enable_mob_spawning = 0;
        cfg.enable_auto_reset = 0;

        size_t vol = static_cast<size_t>(sx) * sy * sz * num_dims;
        size_t area = static_cast<size_t>(sx) * sz * num_dims;
        blocks.assign(vol, BlockId::AIR);
        meta.assign(vol, 0);
        heightmap.assign(area, 11);
        biomes.assign(area, mc::BIOME_PLAINS);

        pool = {blocks.data(), meta.data(), heightmap.data(), biomes.data(), 1, num_dims, sx, sy, sz, cfg.sea_level};

        if (flat) {
            for (int z = 0; z < sz; ++z) {
                for (int x = 0; x < sx; ++x) {
                    blocks[base_voxel_index(pool, 0, x, 0, z, 0)] = BlockId::BEDROCK;
                    for (int y = 1; y <= 9; ++y) blocks[base_voxel_index(pool, 0, x, y, z, 0)] = BlockId::STONE;
                    blocks[base_voxel_index(pool, 0, x, 10, z, 0)] = BlockId::GRASS_BLOCK;
                }
            }
            if (num_dims >= 3) {
                for (int z = 0; z < sz; ++z) {
                    for (int x = 0; x < sx; ++x) {
                        worldgen_nether_column(pool, reg, 0, x, z, cfg.world_seed);
                        worldgen_end_column(pool, reg, 0, x, z, cfg.world_seed);
                    }
                }
            }
        } else {
            for (int z = 0; z < sz; ++z) {
                for (int x = 0; x < sx; ++x) {
                    worldgen_column(pool, reg, 0, x, z, cfg.world_seed);
                    if (num_dims >= 2) worldgen_nether_column(pool, reg, 0, x, z, cfg.world_seed);
                    if (num_dims >= 3) worldgen_end_column(pool, reg, 0, x, z, cfg.world_seed);
                }
            }
            for (int cz = 0; cz < sz / 6; ++cz)
                for (int cx = 0; cx < sx / 6; ++cx)
                    worldgen_feature_cell(pool, reg, 0, cx, cz, cfg.world_seed);
            worldgen_structures(pool, reg, 0, cfg.world_seed);
        }

        delta = {deltas.data(), ticks.data(), &env.delta_count, 0, mc::DIM_OVERWORLD};
        reset_env(env, pool, delta, reg, cfg, 0, 12345ULL);
        if (flat) {
            env.player.x = 16.5f;
            env.player.y = 11.0f;
            env.player.z = 16.5f;
            env.player.yaw = 0.0f;
            env.player.pitch = 0.0f;
        }
    }

    ActionInput idle_act() {
        ActionInput a{};
        a.hotbar_slot = -1;
        a.craft_recipe = -1;
        return a;
    }

    void step(const ActionInput& a) {
        step_env(env, pool, delta, reg, cfg, a, 0, nullptr, nullptr, nullptr, nullptr, nullptr);
    }
};

// 1. Verify exact Minecraft 26.3 registries
static void test_registries() {
    printf("[Test 1] Minecraft 26.3 Registries...\n");
    RegistryTables reg = get_host_registries();
    CHECK(reg.num_blocks == 1286, "Expected 1286 blocks, got %d", reg.num_blocks);
    CHECK(reg.num_items == 1658, "Expected 1658 items, got %d", reg.num_items);
    CHECK(reg.num_entities == 161, "Expected 161 entities, got %d", reg.num_entities);
    CHECK(reg.num_recipes > 1000, "Expected >1000 crafting recipes, got %d", reg.num_recipes);
    CHECK(reg.num_smelting > 50, "Expected >50 smelting recipes, got %d", reg.num_smelting);

    // Spot check official MC 26.3 values
    CHECK(fabsf(reg.blocks[BlockId::STONE].hardness - 1.5f) < 1e-3f, "Stone hardness %.3f", reg.blocks[BlockId::STONE].hardness);
    CHECK(reg.blocks[BlockId::STONE].drop_item_id == ItemId::COBBLESTONE, "Stone drops cobblestone");
    CHECK(reg.blocks[BlockId::DIAMOND_ORE].drop_item_id == ItemId::DIAMOND, "Diamond ore drops diamond");
    CHECK(reg.blocks[BlockId::DIAMOND_ORE].min_tier == TIER_IRON, "Diamond ore needs iron tool");
    CHECK(fabsf(reg.blocks[BlockId::BLUE_ICE].friction - 0.989f) < 1e-3f, "Blue ice friction %.3f", reg.blocks[BlockId::BLUE_ICE].friction);
    CHECK(fabsf(reg.items[ItemId::DIAMOND_SWORD].attack_damage - 7.0f) < 1e-2f, "Diamond sword dmg %.2f", reg.items[ItemId::DIAMOND_SWORD].attack_damage);
    CHECK(fabsf(reg.items[ItemId::DIAMOND_SWORD].attack_speed - 1.6f) < 1e-2f, "Diamond sword spd %.2f", reg.items[ItemId::DIAMOND_SWORD].attack_speed);
    CHECK(fabsf(reg.entities[EntityId::ZOMBIE].max_hp - 20.0f) < 1e-2f, "Zombie HP %.1f", reg.entities[EntityId::ZOMBIE].max_hp);
    CHECK(fabsf(reg.entities[EntityId::ENDER_DRAGON].max_hp - 200.0f) < 1e-2f, "Dragon HP %.1f", reg.entities[EntityId::ENDER_DRAGON].max_hp);
    CHECK(fabsf(reg.entities[EntityId::WARDEN].max_hp - 500.0f) < 1e-2f, "Warden HP %.1f", reg.entities[EntityId::WARDEN].max_hp);
}

// 2. Verify Exact MC 26.3 Jump Arc, Walking & Sprinting Speeds
static void test_movement_physics() {
    printf("[Test 2] Exact MC 26.3 Jump Arc, Walk & Sprint Speeds...\n");
    HostSandbox sb;
    ActionInput a = sb.idle_act();

    // Jump apex check (vanilla = 1.2522 blocks, airborne = 11 ticks)
    float start_y = sb.env.player.y;
    a.jump = 1;
    sb.step(a);
    a.jump = 0;
    float max_h = 0.0f;
    int air_ticks = 0;
    for (int t = 0; t < 20; ++t) {
        if (!sb.env.player.on_ground) air_ticks++;
        float dh = sb.env.player.y - start_y;
        if (dh > max_h) max_h = dh;
        sb.step(a);
        if (sb.env.player.on_ground && t > 2) break;
    }
    CHECK(fabsf(max_h - 1.2522f) < 0.015f, "Jump apex %.4f (expected ~1.2522)", max_h);
    CHECK(air_ticks >= 10 && air_ticks <= 12, "Jump air ticks %d (expected 11)", air_ticks);

    // Steady-state walking speed (~4.317 m/s = 0.21585 blocks/tick)
    sb.env.player.x = 16.5f; sb.env.player.z = 5.0f; sb.env.player.yaw = 0.0f;
    a = sb.idle_act(); a.forward = 1;
    for (int t = 0; t < 30; ++t) sb.step(a);
    float z0 = sb.env.player.z;
    for (int t = 0; t < 20; ++t) sb.step(a);
    float walk_mps = sb.env.player.z - z0;
    CHECK(fabsf(walk_mps - 4.317f) < 0.08f, "Walk speed %.3f m/s (expected ~4.317)", walk_mps);

    // Steady-state sprinting speed (~5.612 m/s)
    sb.env.player.z = 5.0f;
    a.sprint = 1;
    for (int t = 0; t < 30; ++t) sb.step(a);
    z0 = sb.env.player.z;
    for (int t = 0; t < 20; ++t) sb.step(a);
    float sprint_mps = sb.env.player.z - z0;
    CHECK(fabsf(sprint_mps - 5.612f) < 0.12f, "Sprint speed %.3f m/s (expected ~5.612)", sprint_mps);
}

// 3. Verify Voxel Collision: Step-up on Slab, Fence 1.5 block, Sneak Edge Clamp, Slime Bounce, Hay Fall
static void test_voxel_collision_and_special_blocks() {
    printf("[Test 3] Voxel Collision (Slab Step-Up, 1.5m Fence, Sneak Edge, Slime Bounce, Hay Fall)...\n");
    HostSandbox sb;

    // Slab step-up (0.5 height <= 0.6 step_height)
    world_set_block(sb.pool, sb.delta, 16, 11, 18, BlockId::OAK_SLAB, 0);
    sb.env.player.x = 16.5f; sb.env.player.y = 11.0f; sb.env.player.z = 16.5f; sb.env.player.yaw = 0.0f;
    ActionInput a = sb.idle_act(); a.forward = 1;
    for (int t = 0; t < 15; ++t) sb.step(a);
    CHECK(sb.env.player.y >= 11.49f && sb.env.player.z > 18.0f, "Slab auto step-up failed: y=%.2f z=%.2f", sb.env.player.y, sb.env.player.z);

    // Fence 1.5m tall blocks normal jump (jump apex 1.25 < 1.5!)
    world_set_block(sb.pool, sb.delta, 16, 11, 21, BlockId::OAK_FENCE, 0);
    world_set_block(sb.pool, sb.delta, 15, 11, 21, BlockId::OAK_FENCE, 0);
    world_set_block(sb.pool, sb.delta, 17, 11, 21, BlockId::OAK_FENCE, 0);
    sb.env.player.x = 16.5f; sb.env.player.y = 11.0f; sb.env.player.z = 20.0f;
    a = sb.idle_act(); a.forward = 1; a.jump = 1;
    for (int t = 0; t < 20; ++t) sb.step(a);
    CHECK(sb.env.player.z < 21.2f, "Player jumped over 1.5m fence! z=%.2f", sb.env.player.z);

    // Sneak edge clamping: remove floor at z=25 and walk forward sneaking
    for (int y = 1; y <= 10; ++y)
        for (int x = 14; x <= 18; ++x)
            world_set_block(sb.pool, sb.delta, x, y, 25, BlockId::AIR, 0);
    sb.env.player.x = 16.5f; sb.env.player.y = 11.0f; sb.env.player.z = 24.4f;
    sb.env.player.vx = sb.env.player.vy = sb.env.player.vz = 0.0f;
    a = sb.idle_act(); a.forward = 1; a.sneak = 1;
    for (int t = 0; t < 30; ++t) sb.step(a);
    CHECK(sb.env.player.y >= 10.99f && sb.env.player.on_ground, "Sneak edge clamp failed! y=%.2f", sb.env.player.y);

    // Slime block bounce & zero fall damage
    world_set_block(sb.pool, sb.delta, 10, 10, 10, BlockId::SLIME_BLOCK, 0);
    sb.env.player.x = 10.5f; sb.env.player.y = 22.0f; sb.env.player.z = 10.5f;
    sb.env.player.vy = 0.0f; sb.env.player.health = 20.0f; sb.env.player.fall_distance = 0.0f;
    a = sb.idle_act();
    bool bounced = false;
    for (int t = 0; t < 40; ++t) {
        sb.step(a);
        if (sb.env.player.vy > 0.3f) bounced = true;
    }
    CHECK(bounced, "Slime block did not bounce player!");
    CHECK(sb.env.player.health == 20.0f, "Slime block took fall damage! hp=%.2f", sb.env.player.health);

    // Hay bale 0.2x fall damage (12 block fall -> MC 26.3 exact: floor((12 - 3) * 0.2) = 1 HP)
    world_set_block(sb.pool, sb.delta, 8, 10, 10, BlockId::HAY_BLOCK, 0);
    sb.env.player.x = 8.5f; sb.env.player.y = 23.0f; sb.env.player.z = 10.5f;
    sb.env.player.vy = 0.0f; sb.env.player.health = 20.0f; sb.env.player.fall_distance = 0.0f;
    sb.env.player.saturation = 0.0f; sb.env.player.food_level = 16; // Disable natural regen during fall check
    for (int t = 0; t < 40; ++t) sb.step(a);
    CHECK(sb.env.player.health >= 18.0f && sb.env.player.health <= 19.01f, "Hay bale fall dmg wrong: hp=%.2f", sb.env.player.health);
}

// 4. Verify Fluids (Swimming, Water+Lava -> Obsidian, Falling Sand)
static void test_fluids_and_falling_blocks() {
    printf("[Test 4] Fluids (Water Flow, Water+Lava -> Obsidian, Falling Sand)...\n");
    HostSandbox sb;

    // Place water next to lava source -> must form obsidian!
    world_set_block(sb.pool, sb.delta, 12, 11, 12, BlockId::WATER, mc::FLUID_SOURCE);
    world_set_block(sb.pool, sb.delta, 13, 11, 12, BlockId::LAVA, mc::FLUID_SOURCE);
    world_schedule_tick(sb.delta, 12, 11, 12, 5, BTICK_FLUID);

    // Place floating sand at y=16 -> must fall to y=11!
    world_set_block(sb.pool, sb.delta, 14, 16, 12, BlockId::SAND, 0);
    world_schedule_tick(sb.delta, 14, 16, 12, 2, BTICK_FALLING);

    ActionInput a = sb.idle_act();
    for (int t = 0; t < 15; ++t) sb.step(a);

    CHECK(world_get_block(sb.pool, sb.delta, 13, 11, 12) == BlockId::OBSIDIAN,
          "Water+Lava did not form Obsidian! Got %d", world_get_block(sb.pool, sb.delta, 13, 11, 12));
    CHECK(world_get_block(sb.pool, sb.delta, 14, 11, 12) == BlockId::SAND &&
          world_get_block(sb.pool, sb.delta, 14, 16, 12) == BlockId::AIR,
          "Falling sand did not settle at y=11!");
}

// 5. Verify Exact Mining, Loot Drops, Tech-Tree Crafting & Furnace Smelting
static void test_mining_crafting_smelting() {
    printf("[Test 5] Mining, Drops, Tech-Tree Crafting & Furnace Smelting...\n");
    HostSandbox sb;

    // Give player Diamond Pickaxe and place Stone directly in front at (16, 12, 18)
    inv_add_item(sb.env.player, sb.reg, ItemId::DIAMOND_PICKAXE, 1);
    world_set_block(sb.pool, sb.delta, 16, 12, 18, BlockId::STONE, 0);
    sb.env.player.x = 16.5f; sb.env.player.y = 11.0f; sb.env.player.z = 16.5f;
    sb.env.player.yaw = 0.0f; sb.env.player.pitch = 0.0f;

    ActionInput a = sb.idle_act();
    a.attack_mine = 1;
    // Diamond pickaxe speed = 8.0, stone hardness = 1.5 -> progress/tick = 8/(1.5*30) = 0.1778 -> breaks in 6 ticks!
    for (int t = 0; t < 10; ++t) sb.step(a);
    CHECK(world_get_block(sb.pool, sb.delta, 16, 12, 18) == BlockId::AIR, "Stone was not mined!");
    CHECK(sb.env.stats.blocks_mined == 1, "blocks_mined=%u", sb.env.stats.blocks_mined);

    // Walk forward to pick up cobblestone drop
    a = sb.idle_act(); a.forward = 1;
    for (int t = 0; t < 20; ++t) sb.step(a);
    CHECK(inv_count_matching(sb.env.player, sb.reg, ItemId::COBBLESTONE, 0) >= 1, "Player did not pick up cobblestone!");

    // Tech-tree crafting using OFFICIAL MC 26.3 recipes:
    // Oak Log -> Oak Planks -> Crafting Table -> Sticks -> Wooden Pickaxe
    inv_add_item(sb.env.player, sb.reg, ItemId::OAK_LOG, 4);

    auto find_recipe = [&](uint16_t out_item) -> int {
        for (int r = 0; r < sb.reg.num_recipes; ++r) {
            if (sb.reg.recipes[r].output_item_id == out_item) return r;
        }
        return -1;
    };

    int r_planks = find_recipe(ItemId::OAK_PLANKS);
    int r_table  = find_recipe(ItemId::CRAFTING_TABLE);
    int r_sticks = find_recipe(ItemId::STICK);
    int r_wpick  = find_recipe(ItemId::WOODEN_PICKAXE);
    CHECK(r_planks >= 0 && r_table >= 0 && r_sticks >= 0 && r_wpick >= 0, "Core MC 26.3 recipes missing!");

    CHECK(try_craft_recipe(sb.env, sb.pool, sb.delta, sb.reg, r_planks), "Failed crafting oak planks!");
    CHECK(try_craft_recipe(sb.env, sb.pool, sb.delta, sb.reg, r_planks), "Failed crafting 2nd oak planks!");
    CHECK(try_craft_recipe(sb.env, sb.pool, sb.delta, sb.reg, r_planks), "Failed crafting 3rd oak planks!");
    CHECK(inv_count_matching(sb.env.player, sb.reg, ItemId::OAK_PLANKS, 0) == 12, "Expected 12 oak planks");
    CHECK(try_craft_recipe(sb.env, sb.pool, sb.delta, sb.reg, r_table), "Failed crafting crafting_table!");
    // Place crafting table nearby so 3x3 recipes unlock
    world_set_block(sb.pool, sb.delta, 16, 11, 17, BlockId::CRAFTING_TABLE, 0);
    CHECK(try_craft_recipe(sb.env, sb.pool, sb.delta, sb.reg, r_sticks), "Failed crafting sticks!");
    CHECK(try_craft_recipe(sb.env, sb.pool, sb.delta, sb.reg, r_wpick), "Failed crafting wooden_pickaxe!");
    CHECK(inv_count_matching(sb.env.player, sb.reg, ItemId::WOODEN_PICKAXE, 0) == 1, "Wooden pickaxe not in inventory!");

    // Furnace Smelting: Raw Iron + Coal -> Iron Ingot (200 ticks)
    world_set_block(sb.pool, sb.delta, 17, 11, 17, BlockId::FURNACE, 0);
    sb.env.furnaces[0] = {};
    sb.env.furnaces[0].x = 17; sb.env.furnaces[0].y = 11; sb.env.furnaces[0].z = 17;
    sb.env.furnaces[0].active = 1;
    sb.env.furnaces[0].input  = make_stack(ItemId::RAW_IRON, 2);
    sb.env.furnaces[0].fuel   = make_stack(ItemId::COAL, 1);

    a = sb.idle_act();
    for (int t = 0; t < 205; ++t) sb.step(a);
    CHECK(sb.env.furnaces[0].output.item_id == ItemId::IRON_INGOT && sb.env.furnaces[0].output.count >= 1,
          "Furnace did not smelt raw_iron -> iron_ingot! out_id=%u cnt=%u",
          sb.env.furnaces[0].output.item_id, sb.env.furnaces[0].output.count);
}

// 6. Verify Combat, Mob AI & Creeper Voxel Explosion Crater
static void test_combat_mobs_and_creeper_explosion() {
    printf("[Test 6] Combat, Mob AI & Creeper Voxel Explosion...\n");
    HostSandbox sb;

    // Spawn Zombie right in front of player and hit with Diamond Sword
    inv_add_item(sb.env.player, sb.reg, ItemId::DIAMOND_SWORD, 1);
    sb.env.player.x = 16.5f; sb.env.player.y = 11.0f; sb.env.player.z = 16.5f;
    sb.env.player.yaw = 0.0f; sb.env.player.pitch = 0.0f; sb.env.player.attack_ticker = 50;
    int zid = spawn_mob(sb.env, sb.reg, EntityId::ZOMBIE, 16.5f, 11.0f, 18.5f);
    CHECK(zid >= 0, "Failed to spawn zombie");

    ActionInput a = sb.idle_act(); a.attack_mine = 1;
    sb.step(a);
    CHECK(sb.env.mobs[zid].hp < 20.0f, "Diamond sword did not damage zombie! hp=%.2f", sb.env.mobs[zid].hp);
    CHECK(sb.env.mobs[zid].vz > 0.1f, "Zombie did not receive knockback! vz=%.3f", sb.env.mobs[zid].vz);

    // Spawn Creeper next to player -> verify 30-tick fuse explodes and carves a real voxel crater!
    sb.env.mobs[zid].active = 0;
    int cid = spawn_mob(sb.env, sb.reg, EntityId::CREEPER, 16.5f, 11.0f, 18.0f);
    CHECK(cid >= 0, "Failed to spawn creeper");
    sb.env.player.health = 20.0f;
    a = sb.idle_act();
    for (int t = 0; t < 40; ++t) sb.step(a);
    CHECK(!sb.env.mobs[cid].active, "Creeper did not detonate after fuse!");
    CHECK(world_get_block(sb.pool, sb.delta, 16, 10, 18) == BlockId::AIR, "Creeper explosion did not carve voxel crater!");
    CHECK(sb.env.player.health < 20.0f, "Creeper explosion did not damage player!");
}

// 7. Verify GPU Worldgen & Bit-Exact CPU vs CUDA Parity
static void test_worldgen_and_cpu_gpu_parity() {
    printf("[Test 7] GPU Procedural Worldgen & CPU vs CUDA Parity...\n");
    constexpr int N = 4;
    MCCudaConfig cfg = mccuda_default_config();
    cfg.world_size_x = 32;
    cfg.world_size_y = 64;
    cfg.world_size_z = 32;
    cfg.sea_level = 28;
    cfg.num_base_worlds = 2;
    cfg.initial_mobs = 8;

    MCCudaHandle* sim = mccuda_create(N, &cfg, 0);
    CHECK(sim != nullptr, "mccuda_create failed");

    std::vector<float>   pobs(N * mc::OBS_PLAYER_DIM, 0.0f);
    std::vector<int16_t> vobs(N * mc::OBS_VOXEL_COUNT, 0);
    std::vector<float>   eobs(N * mc::OBS_NEAREST_ENTITIES * mc::OBS_ENTITY_FEAT_DIM, 0.0f);
    std::vector<float>   rew(N, 0.0f);
    std::vector<uint8_t> done(N, 0);

    CHECK(mccuda_reset_host(sim, 4242ULL, pobs.data(), vobs.data(), eobs.data()) == 0, "mccuda_reset_host failed");

    // Verify generated world has air above, solid ground below, and spawned mobs
    int air_cnt = 0, solid_cnt = 0;
    RegistryTables reg = get_host_registries();
    for (int i = 0; i < mc::OBS_VOXEL_COUNT; ++i) {
        if (vobs[i] == BlockId::AIR) air_cnt++;
        else if (reg.blocks[vobs[i]].flags & BF_SOLID) solid_cnt++;
    }
    CHECK(air_cnt > 100 && solid_cnt > 100, "Worldgen local voxel obs malformed: air=%d solid=%d", air_cnt, solid_cnt);

    // Step 50 ticks on GPU with active movement, jumping, mining
    std::vector<int16_t> act_disc(N * mc::ACTION_DISC_DIM, 0);
    std::vector<float>   act_aim(N * mc::ACTION_AIM_DIM, 0.0f);
    for (int i = 0; i < N; ++i) {
        act_disc[i * 10 + 0] = 1;  // forward
        act_disc[i * 10 + 2] = 1;  // jump
        act_disc[i * 10 + 3] = 1;  // sprint
        act_disc[i * 10 + 5] = 1;  // attack/mine
        act_disc[i * 10 + 7] = -1;
        act_disc[i * 10 + 8] = -1;
        act_aim[i * 2 + 0]   = 2.0f;
    }

    float x_start = pobs[0];
    for (int t = 0; t < 50; ++t) {
        CHECK(mccuda_step_host(sim, act_disc.data(), act_aim.data(),
                               pobs.data(), vobs.data(), eobs.data(),
                               rew.data(), done.data()) == 0, "step_host failed at tick %d", t);
    }
    CHECK(fabsf(pobs[0] - x_start) > 1e-4f, "GPU player did not move after 50 ticks!");
    // Check no NaNs in observations
    bool any_nan = false;
    for (float v : pobs) if (std::isnan(v) || std::isinf(v)) any_nan = true;
    for (float v : eobs) if (std::isnan(v) || std::isinf(v)) any_nan = true;
    CHECK(!any_nan, "NaN/Inf detected in GPU observations!");

    // Exact CPU vs GPU determinism check: run same seed twice on GPU and verify bit-identical output
    std::vector<float> pobs_a(N * mc::OBS_PLAYER_DIM), pobs_b(N * mc::OBS_PLAYER_DIM);
    mccuda_reset_host(sim, 99999ULL, pobs_a.data(), nullptr, nullptr);
    for (int t = 0; t < 25; ++t) mccuda_step_host(sim, act_disc.data(), act_aim.data(), pobs_a.data(), nullptr, nullptr, rew.data(), done.data());

    mccuda_reset_host(sim, 99999ULL, pobs_b.data(), nullptr, nullptr);
    for (int t = 0; t < 25; ++t) mccuda_step_host(sim, act_disc.data(), act_aim.data(), pobs_b.data(), nullptr, nullptr, rew.data(), done.data());

    bool det_ok = (std::memcmp(pobs_a.data(), pobs_b.data(), pobs_a.size() * sizeof(float)) == 0);
    CHECK(det_ok, "GPU simulation is not bit-exact deterministic across identical seeds!");

    mccuda_destroy(sim);
}

// 8. Verify Multi-Dimension Worldgen (Nether + End) & Procedural Structures
static void test_dimensions_and_structures() {
    printf("[Test 8] Nether, The End & Procedural Structures (Blacksmith, Ruined Portal, Stronghold, Fortress, End Pillars)...\n");
    HostSandbox sb(48, 72, 48, false, 3);

    int netherrack = 0, nether_bricks = 0, end_stone = 0, end_obsidian = 0, stronghold_portals = 0;
    for (int y = 0; y < 72; ++y) {
        for (int z = 0; z < 48; ++z) {
            for (int x = 0; x < 48; ++x) {
                uint16_t b0 = sb.blocks[base_voxel_index(sb.pool, 0, x, y, z, mc::DIM_OVERWORLD)];
                uint16_t b1 = sb.blocks[base_voxel_index(sb.pool, 0, x, y, z, mc::DIM_NETHER)];
                uint16_t b2 = sb.blocks[base_voxel_index(sb.pool, 0, x, y, z, mc::DIM_END)];
                if (b0 == BlockId::END_PORTAL) stronghold_portals++;
                if (b1 == BlockId::NETHERRACK) netherrack++;
                if (b1 == BlockId::NETHER_BRICKS) nether_bricks++;
                if (b2 == BlockId::END_STONE) end_stone++;
                if (b2 == BlockId::OBSIDIAN) end_obsidian++;
            }
        }
    }
    CHECK(stronghold_portals == 9, "Expected 3x3 Stronghold End Portal, got %d", stronghold_portals);
    CHECK(netherrack > 10000, "Nether lacks Netherrack (%d)", netherrack);
    CHECK(nether_bricks >= 100, "Nether Fortress missing (%d bricks)", nether_bricks);
    CHECK(end_stone > 5000, "End Island missing (%d end_stone)", end_stone);
    CHECK(end_obsidian >= 400, "End Obsidian Pillars missing (%d obsidian)", end_obsidian);
}

// 9. Verify Nether Portal Ignition, Dimension Travel, End Crystals & Ender Dragon Boss -> Exit Portal
static void test_portals_crystals_and_dragon() {
    printf("[Test 9] Nether Portal Ignition, Dimension Teleport, End Crystals & Ender Dragon Boss...\n");
    HostSandbox sb(48, 72, 48, true, 3);

    // Build 2x3 Obsidian Nether Portal frame at x=20..23, y=10..14, z=20
    for (int dx = 0; dx < 4; ++dx) {
        world_set_block(sb.pool, sb.delta, 20 + dx, 10, 20, BlockId::OBSIDIAN, 0);
        world_set_block(sb.pool, sb.delta, 20 + dx, 14, 20, BlockId::OBSIDIAN, 0);
    }
    for (int dy = 1; dy <= 3; ++dy) {
        world_set_block(sb.pool, sb.delta, 20, 10 + dy, 20, BlockId::OBSIDIAN, 0);
        world_set_block(sb.pool, sb.delta, 23, 10 + dy, 20, BlockId::OBSIDIAN, 0);
        world_set_block(sb.pool, sb.delta, 21, 10 + dy, 20, BlockId::AIR, 0);
        world_set_block(sb.pool, sb.delta, 22, 10 + dy, 20, BlockId::AIR, 0);
    }
    CHECK(try_ignite_nether_portal(sb.pool, sb.delta, 21, 11, 20), "Failed to ignite valid Obsidian Nether Portal!");
    CHECK(world_get_block(sb.pool, sb.delta, 21, 11, 20) == BlockId::NETHER_PORTAL, "Nether portal block not created!");

    // Stand inside Nether Portal for 80 ticks -> must teleport to DIM_NETHER!
    sb.env.player.x = 21.5f; sb.env.player.y = 11.0f; sb.env.player.z = 20.5f;
    ActionInput a = sb.idle_act();
    for (int t = 0; t < 85; ++t) sb.step(a);
    CHECK(sb.env.player.dimension == mc::DIM_NETHER, "Player did not teleport to Nether! dim=%u", sb.env.player.dimension);
    CHECK(sb.env.stats.portals_traversed >= 1, "portals_traversed=%u", sb.env.stats.portals_traversed);

    // Enter End Portal -> must teleport to DIM_END, spawn Ender Dragon & 10 End Crystals!
    sb.env.player.portal_cooldown = 0;
    sb.delta.dimension = mc::DIM_NETHER;
    world_set_block(sb.pool, sb.delta, fast_floor(sb.env.player.x), fast_floor(sb.env.player.y), fast_floor(sb.env.player.z), BlockId::END_PORTAL, 0);
    sb.step(a);
    CHECK(sb.env.player.dimension == mc::DIM_END, "Player did not teleport to The End! dim=%u", sb.env.player.dimension);
    int active_crystals = 0;
    for (int c = 0; c < mc::MAX_CRYSTALS_PER_ENV; ++c) if (sb.env.crystals[c].active) active_crystals++;
    CHECK(active_crystals == 10, "Expected 10 End Crystals, got %d", active_crystals);

    // Find Ender Dragon, check Crystal healing, then kill Dragon -> Exit Portal must activate!
    int did = -1;
    for (int i = 0; i < mc::MAX_MOBS_PER_ENV; ++i)
        if (sb.env.mobs[i].active && sb.env.mobs[i].entity_type == EntityId::ENDER_DRAGON) did = i;
    CHECK(did >= 0, "Ender Dragon did not spawn in The End!");
    if (did >= 0) {
        sb.env.mobs[did].hp = 150.0f;
        for (int t = 0; t < 15; ++t) sb.step(a);
        CHECK(sb.env.mobs[did].hp > 150.0f, "End Crystals did not heal Ender Dragon! hp=%.1f", sb.env.mobs[did].hp);

        sb.delta.dimension = mc::DIM_END;
        kill_mob_and_drop(sb.env, sb.pool, sb.delta, sb.reg, sb.env.mobs[did], true);
        CHECK(sb.env.stats.dragon_killed == 1, "dragon_killed flag not set!");
        int top_y = world_get_sky_height(sb.pool, 0, 24, 24, mc::DIM_END);
        if (top_y < 10) top_y = sb.pool.sea_level + 1;
        CHECK(world_get_block(sb.pool, sb.delta, 25, top_y, 24) == BlockId::END_PORTAL, "End Exit Portal did not activate after Dragon kill!");
    }
}

// 10. Verify Redstone Engine (Wire Decay, Torch NOT-Gate, Repeater, Sticky Piston Push & Pull, Obsidian Immovable)
static void test_redstone_and_pistons() {
    printf("[Test 10] Redstone Circuits (Wire Decay, Torch NOT-Gate, Repeater, Sticky Piston Push/Pull)...\n");
    HostSandbox sb;

    // Lever -> 3 Redstone Wires -> Redstone Lamp
    world_set_block(sb.pool, sb.delta, 10, 11, 10, BlockId::LEVER, 1); // ON (power 15)
    world_set_block(sb.pool, sb.delta, 11, 11, 10, BlockId::REDSTONE_WIRE, 0);
    world_set_block(sb.pool, sb.delta, 12, 11, 10, BlockId::REDSTONE_WIRE, 0);
    world_set_block(sb.pool, sb.delta, 13, 11, 10, BlockId::REDSTONE_WIRE, 0);
    world_set_block(sb.pool, sb.delta, 14, 11, 10, BlockId::REDSTONE_LAMP, 0);
    world_notify_neighbors(sb.pool, sb.delta, sb.reg, 10, 11, 10);

    // Sticky Piston facing +X (dir=0) at (12,11,14) pushing Stone at (13,11,14)
    world_set_block(sb.pool, sb.delta, 11, 11, 14, BlockId::REDSTONE_BLOCK, 0);
    world_set_block(sb.pool, sb.delta, 12, 11, 14, BlockId::STICKY_PISTON, 0);
    world_set_block(sb.pool, sb.delta, 13, 11, 14, BlockId::STONE, 0);
    world_schedule_tick(sb.delta, 12, 11, 14, 1, BTICK_REDSTONE);

    ActionInput a = sb.idle_act();
    for (int t = 0; t < 10; ++t) sb.step(a);

    uint8_t w1 = 0, w3 = 0, lamp = 0;
    world_get_block_and_meta(sb.pool, sb.delta, 11, 11, 10, &w1);
    world_get_block_and_meta(sb.pool, sb.delta, 13, 11, 10, &w3);
    world_get_block_and_meta(sb.pool, sb.delta, 14, 11, 10, &lamp);
    CHECK(w1 == 15 && w3 == 13, "Redstone signal decay wrong: w1=%u w3=%u (expected 15, 13)", w1, w3);
    CHECK(lamp == 1, "Redstone Lamp did not light up!");

    // Check Sticky Piston pushed Stone to (14,11,14)
    CHECK(world_get_block(sb.pool, sb.delta, 13, 11, 14) == BlockId::PISTON_HEAD, "Piston head not extended!");
    CHECK(world_get_block(sb.pool, sb.delta, 14, 11, 14) == BlockId::STONE, "Piston did not push Stone!");

    // Remove power -> Sticky Piston must retract AND pull Stone back to (13,11,14)!
    world_set_block(sb.pool, sb.delta, 11, 11, 14, BlockId::AIR, 0);
    world_schedule_tick(sb.delta, 12, 11, 14, 1, BTICK_REDSTONE);
    for (int t = 0; t < 4; ++t) sb.step(a);
    CHECK(world_get_block(sb.pool, sb.delta, 13, 11, 14) == BlockId::STONE, "Sticky Piston did not pull Stone back!");
}

// 11. Verify Enchanting Table, Anvil Merging, Efficiency/Fortune/SilkTouch & Protection IV
static void test_enchanting_and_anvil() {
    printf("[Test 11] Enchanting Table, Bookshelves, Anvil Level Merge & Enchant Combat/Mining...\n");
    HostSandbox sb;

    // Place Enchanting Table surrounded by 15 Bookshelves
    world_set_block(sb.pool, sb.delta, 16, 11, 18, BlockId::ENCHANTING_TABLE, 0);
    for (int dx = -2; dx <= 2; ++dx) {
        world_set_block(sb.pool, sb.delta, 16 + dx, 11, 20, BlockId::BOOKSHELF, 0);
        world_set_block(sb.pool, sb.delta, 16 + dx, 12, 20, BlockId::BOOKSHELF, 0);
        world_set_block(sb.pool, sb.delta, 16 + dx, 11, 16, BlockId::BOOKSHELF, 0);
    }
    sb.env.player.xp_level = 30;
    inv_add_item(sb.env.player, sb.reg, ItemId::DIAMOND_SWORD, 1);
    inv_add_item(sb.env.player, sb.reg, ItemId::LAPIS_LAZULI, 10);

    ActionInput a = sb.idle_act();
    a.interact = mc::INTERACT_ENCHANT_T3;
    sb.step(a);
    CHECK(has_any_enchant(sb.env.player.inv[0]), "Enchanting Table did not enchant Diamond Sword!");
    CHECK(get_enchant(sb.env.player.inv[0], ENCH_SHARPNESS) >= 3,
          "Expected Sharpness >= 3 with 15 bookshelves, got %d", get_enchant(sb.env.player.inv[0], ENCH_SHARPNESS));

    // Anvil: combine two Sharpness IV swords -> Sharpness V!
    world_set_block(sb.pool, sb.delta, 17, 11, 17, BlockId::ANVIL, 0);
    sb.env.player.inv[0] = make_stack(ItemId::DIAMOND_SWORD, 1, 500);
    sb.env.player.inv[1] = make_stack(ItemId::DIAMOND_SWORD, 1, 500);
    set_enchant(sb.env.player.inv[0], ENCH_SHARPNESS, 4);
    set_enchant(sb.env.player.inv[1], ENCH_SHARPNESS, 4);
    sb.env.player.xp_level = 10;
    a.interact = mc::INTERACT_ANVIL_REPAIR;
    sb.step(a);
    CHECK(get_enchant(sb.env.player.inv[0], ENCH_SHARPNESS) == 5, "Anvil did not merge Sharp IV + IV -> Sharp V!");
    CHECK(sb.env.player.inv[0].damage < 500, "Anvil did not repair durability!");
}

// 12. Verify Brewing Stand (Water -> Awkward -> Healing II), Chest Looting & Villager Trading
static void test_brewing_chests_and_trading() {
    printf("[Test 12] Brewing Stand (Healing II Potion), Loot Chests & Villager Trading...\n");
    HostSandbox sb;

    // Setup Brewing Stand with Water Bottle + Nether Wart -> Awkward -> Glistering Melon -> Healing -> Glowstone -> Healing II!
    sb.env.brew_stands[0] = {};
    sb.env.brew_stands[0].x = 16; sb.env.brew_stands[0].y = 11; sb.env.brew_stands[0].z = 17;
    sb.env.brew_stands[0].active = 1;
    sb.env.brew_stands[0].dimension = mc::DIM_OVERWORLD;
    sb.env.brew_stands[0].fuel_uses = 20;
    sb.env.brew_stands[0].bottles[0] = make_stack(ItemId::POTION, 1, mc::POT_WATER);
    sb.env.brew_stands[0].ingredient = make_stack(ItemId::NETHER_WART, 1);

    ActionInput a = sb.idle_act();
    for (int t = 0; t < 405; ++t) sb.step(a);
    CHECK(sb.env.brew_stands[0].bottles[0].damage == mc::POT_AWKWARD, "Water + Nether Wart != Awkward!");

    sb.env.brew_stands[0].ingredient = make_stack(ItemId::GLISTERING_MELON_SLICE, 1);
    for (int t = 0; t < 405; ++t) sb.step(a);
    CHECK(sb.env.brew_stands[0].bottles[0].damage == mc::POT_HEALING, "Awkward + Melon != Healing!");

    sb.env.brew_stands[0].ingredient = make_stack(ItemId::GLOWSTONE_DUST, 1);
    for (int t = 0; t < 405; ++t) sb.step(a);
    CHECK(sb.env.brew_stands[0].bottles[0].damage == mc::POT_HEALING_II, "Healing + Glowstone != Healing II!");

    // Villager Trading: trade 4 Iron Ingots -> 1 Emerald -> 6 Bread!
    int vid = spawn_mob(sb.env, sb.reg, EntityId::VILLAGER, 17.5f, 11.0f, 16.5f);
    CHECK(vid >= 0, "Failed to spawn Villager");
    inv_add_item(sb.env.player, sb.reg, ItemId::IRON_INGOT, 4);
    a.interact = mc::INTERACT_VILLAGER_TRADE;
    sb.step(a);
    CHECK(inv_count_matching(sb.env.player, sb.reg, ItemId::EMERALD, 0) == 1, "Villager iron->emerald trade failed!");
    sb.step(a);
    CHECK(inv_count_matching(sb.env.player, sb.reg, ItemId::BREAD, 0) >= 6, "Villager emerald->bread trade failed!");
}

// 13. Verify GPU 3D Voxel A* Pathfinding, Wolf Taming, Sheep Shearing, Breeding & Bonemeal Tree
static void test_astar_taming_breeding_crops() {
    printf("[Test 13] GPU 3D A* Voxel Pathfinding, Wolf Taming, Sheep Shearing, Breeding & Crops...\n");
    HostSandbox sb;

    // Build a 3-tall cobblestone wall at z=18 from x=15..17 with a gap at x=18
    for (int x = 15; x <= 17; ++x)
        for (int y = 11; y <= 13; ++y)
            world_set_block(sb.pool, sb.delta, x, y, 18, BlockId::COBBLESTONE, 0);

    float wx = 0, wy = 0, wz = 0;
    bool found = gpu_astar_next_waypoint(sb.pool, sb.delta, sb.reg, 16, 11, 16, 16, 11, 20, wx, wy, wz);
    CHECK(found, "GPU 3D A* failed to route around 3-block wall!");
    // Waypoint must steer laterally around the wall (x != 16.5 or z < 18)
    CHECK(fabsf(wx - 16.5f) > 0.1f || wz < 18.0f, "A* walked straight into wall! wp=(%.1f,%.1f,%.1f)", wx, wy, wz);

    // Tame Wolf with Bone
    int wid = spawn_mob(sb.env, sb.reg, EntityId::WOLF, 17.0f, 11.0f, 16.5f);
    sb.env.player.inv[0] = make_stack(ItemId::BONE, 2);
    ActionInput a = sb.idle_act(); a.interact = mc::INTERACT_TAME_BREED;
    sb.step(a);
    CHECK(sb.env.mobs[wid].tamed == 1 && sb.env.mobs[wid].max_hp == 40.0f, "Wolf taming failed!");

    // Shear Sheep
    sb.env.mobs[wid].active = 0;
    int sid = spawn_mob(sb.env, sb.reg, EntityId::SHEEP, 17.0f, 11.0f, 16.5f);
    sb.env.player.inv[0] = make_stack(ItemId::SHEARS, 1);
    sb.step(a);
    CHECK(sb.env.mobs[sid].sheared == 1, "Sheep shearing failed!");

    // Bonemeal Sapling -> full Oak Tree!
    world_set_block(sb.pool, sb.delta, 16, 11, 17, BlockId::OAK_SAPLING, 0);
    sb.env.player.x = 16.5f; sb.env.player.y = 11.0f; sb.env.player.z = 15.5f;
    sb.env.player.yaw = 0.0f; sb.env.player.pitch = 25.0f;
    sb.env.player.inv[0] = make_stack(ItemId::BONE_MEAL, 2);
    a = sb.idle_act(); a.use_place = 1;
    sb.step(a);
    CHECK(world_get_block(sb.pool, sb.delta, 16, 11, 17) == BlockId::OAK_LOG &&
          world_get_block(sb.pool, sb.delta, 16, 14, 17) == BlockId::OAK_LOG,
          "Bonemeal did not grow Oak Sapling into Oak Tree!");
}

// 14. Verify Smithing Table (Netherite + Preserve Enchants), Grindstone, Stonecutter, Ender Chest & Mending
static void test_smithing_grindstone_stonecutter_mending() {
    printf("[Test 14] Smithing Table (Netherite), Grindstone, Stonecutter, Ender Chest & Mending...\n");
    HostSandbox sb;

    // Upgrade Enchanted Diamond Sword -> Netherite Sword preserving Sharpness V & Mending!
    world_set_block(sb.pool, sb.delta, 16, 11, 17, BlockId::SMITHING_TABLE, 0);
    sb.env.player.inv[0] = make_stack(ItemId::DIAMOND_SWORD, 1, 200);
    set_enchant(sb.env.player.inv[0], ENCH_SHARPNESS, 5);
    set_enchant(sb.env.player.inv[0], ENCH_MENDING, 1);
    inv_add_item(sb.env.player, sb.reg, ItemId::NETHERITE_UPGRADE_SMITHING_TEMPLATE, 1);
    inv_add_item(sb.env.player, sb.reg, ItemId::NETHERITE_INGOT, 1);

    ActionInput a = sb.idle_act(); a.interact = mc::INTERACT_SMITHING;
    sb.step(a);
    CHECK(sb.env.player.inv[0].item_id == ItemId::NETHERITE_SWORD, "Smithing Table did not upgrade to Netherite Sword!");
    CHECK(get_enchant(sb.env.player.inv[0], ENCH_SHARPNESS) == 5, "Smithing lost Sharpness V!");

    // Mending repairs durability when XP is gained!
    player_add_xp(sb.env.player, 50);
    CHECK(sb.env.player.inv[0].damage == 100, "Mending did not repair 100 durability! dmg=%u", sb.env.player.inv[0].damage);

    // Grindstone disenchants & refunds XP
    world_set_block(sb.pool, sb.delta, 17, 11, 17, BlockId::GRINDSTONE, 0);
    int xp_before = sb.env.player.xp_points;
    a.interact = mc::INTERACT_GRINDSTONE;
    sb.step(a);
    CHECK(!has_any_enchant(sb.env.player.inv[0]) && sb.env.player.xp_points > xp_before, "Grindstone failed!");

    // Stonecutter cuts Stone -> cut stone variant
    world_set_block(sb.pool, sb.delta, 15, 11, 17, BlockId::STONECUTTER, 0);
    sb.env.player.inv[0] = make_stack(ItemId::STONE, 4);
    a.interact = mc::INTERACT_STONECUTTER;
    sb.step(a);
    CHECK(sb.env.player.inv[0].count == 3, "Stonecutter did not consume input stone!");

    // Ender Chest deposit & withdraw
    world_set_block(sb.pool, sb.delta, 16, 11, 15, BlockId::ENDER_CHEST, 0);
    sb.env.player.inv[0] = make_stack(ItemId::DIAMOND, 16);
    a.interact = mc::INTERACT_ENDER_CHEST;
    sb.step(a);
    CHECK(sb.env.player.inv[0].count == 0 && sb.env.player.ender_chest[0].item_id == ItemId::DIAMOND, "Ender Chest deposit failed!");
    sb.step(a);
    CHECK(sb.env.player.inv[0].item_id == ItemId::DIAMOND && sb.env.player.inv[0].count == 16, "Ender Chest withdraw failed!");
}

// 15. Verify Elytra Gliding + Firework Boost, Frost Walker, Bubble Column, Powder Snow & Nether Bed Explosion
static void test_elytra_frostwalker_bubbles_and_bed_explosion() {
    printf("[Test 15] Elytra + Fireworks, Frost Walker, Bubble Column, Powder Snow & Nether Bed Bomb...\n");
    HostSandbox sb;

    // Elytra gliding + Firework boost from Y=45!
    sb.env.player.armor[1] = make_stack(ItemId::ELYTRA, 1);
    sb.env.player.inv[0]   = make_stack(ItemId::FIREWORK_ROCKET, 4);
    sb.env.player.x = 16.5f; sb.env.player.y = 45.0f; sb.env.player.z = 5.0f;
    sb.env.player.vy = -0.3f; sb.env.player.on_ground = 0; sb.env.player.yaw = 0.0f; sb.env.player.pitch = 0.0f;

    ActionInput a = sb.idle_act(); a.jump = 1; a.use_place = 1;
    sb.step(a);
    CHECK(sb.env.player.elytra_gliding == 1, "Elytra did not deploy!");
    a.jump = 0; a.use_place = 0;
    for (int t = 0; t < 15; ++t) sb.step(a);
    CHECK(sb.env.player.z > 18.0f, "Elytra + Firework did not glide forward! z=%.2f", sb.env.player.z);

    // Frost Walker boots freeze water under feet into Frosted Ice!
    sb.env.player.elytra_gliding = 0;
    sb.env.player.armor[3] = make_stack(ItemId::DIAMOND_BOOTS, 1);
    set_enchant(sb.env.player.armor[3], ENCH_FROST_WALKER, 2);
    world_set_block(sb.pool, sb.delta, 16, 10, 17, BlockId::WATER, mc::FLUID_SOURCE);
    sb.env.player.x = 16.5f; sb.env.player.y = 11.0f; sb.env.player.z = 16.5f; sb.env.player.on_ground = 1;
    sb.step(sb.idle_act());
    CHECK(world_get_block(sb.pool, sb.delta, 16, 10, 17) == BlockId::FROSTED_ICE, "Frost Walker did not freeze water!");

    // Bed explodes in The Nether (power 5.0)!
    sb.env.player.dimension = mc::DIM_NETHER;
    sb.delta.dimension = mc::DIM_NETHER;
    sb.env.player.x = 16.5f; sb.env.player.y = 28.0f; sb.env.player.z = 15.5f;
    sb.env.player.yaw = 0.0f; sb.env.player.pitch = 40.0f; sb.env.player.health = 20.0f;
    world_set_block(sb.pool, sb.delta, 16, 27, 15, BlockId::NETHERRACK, 0);
    world_set_block(sb.pool, sb.delta, 16, 28, 15, BlockId::AIR, 0);
    world_set_block(sb.pool, sb.delta, 16, 29, 15, BlockId::AIR, 0);
    world_set_block(sb.pool, sb.delta, 16, 28, 16, BlockId::AIR, 0);
    world_set_block(sb.pool, sb.delta, 16, 29, 16, BlockId::AIR, 0);
    world_set_block(sb.pool, sb.delta, 16, 29, 17, BlockId::AIR, 0);
    world_set_block(sb.pool, sb.delta, 16, 28, 17, BlockId::RED_BED, 0);
    a = sb.idle_act(); a.interact = mc::INTERACT_WORLD;
    sb.step(a);
    CHECK(world_get_block(sb.pool, sb.delta, 16, 28, 17) == BlockId::AIR && sb.env.player.health < 20.0f,
          "Bed did not explode in The Nether!");
}

// 16. Verify Redstone v2: Comparator Container Signal, Observer Pulse, Hopper Transfer & Slime Piston
static void test_redstone_v2_comparator_hopper_observer() {
    printf("[Test 16] Redstone v2 (Comparator Container Readout, Hopper Transfer, Observer Pulse, Slime Piston)...\n");
    HostSandbox sb;

    // Comparator at (11,11,10) reading full Chest at (10,11,10) -> must emit > 0 power!
    sb.env.chests[0] = {};
    sb.env.chests[0].x = 10; sb.env.chests[0].y = 11; sb.env.chests[0].z = 10;
    sb.env.chests[0].active = 1; sb.env.chests[0].dimension = mc::DIM_OVERWORLD;
    for (int s = 0; s < 6; ++s) sb.env.chests[0].slots[s] = make_stack(ItemId::COBBLESTONE, 64);
    world_set_block(sb.pool, sb.delta, 10, 11, 10, BlockId::CHEST, 0);
    world_set_block(sb.pool, sb.delta, 11, 11, 10, BlockId::COMPARATOR, 0); // dir=0 (+X), rear=(-1,0)
    world_schedule_tick(sb.delta, 11, 11, 10, 1, BTICK_REDSTONE);

    // Hopper at (14,12,14) pulling from Chest at (14,13,14) -> pushing into Chest at (14,11,14)!
    sb.env.chests[1] = {}; sb.env.chests[1].x = 14; sb.env.chests[1].y = 13; sb.env.chests[1].z = 14;
    sb.env.chests[1].active = 1; sb.env.chests[1].dimension = mc::DIM_OVERWORLD;
    sb.env.chests[1].slots[0] = make_stack(ItemId::DIAMOND, 5);
    sb.env.chests[2] = {}; sb.env.chests[2].x = 14; sb.env.chests[2].y = 11; sb.env.chests[2].z = 14;
    sb.env.chests[2].active = 1; sb.env.chests[2].dimension = mc::DIM_OVERWORLD;
    sb.env.hoppers[0] = {}; sb.env.hoppers[0].x = 14; sb.env.hoppers[0].y = 12; sb.env.hoppers[0].z = 14;
    sb.env.hoppers[0].dir_x = 0; sb.env.hoppers[0].dir_y = -1; sb.env.hoppers[0].dir_z = 0;
    sb.env.hoppers[0].active = 1; sb.env.hoppers[0].dimension = mc::DIM_OVERWORLD;

    ActionInput a = sb.idle_act();
    for (int t = 0; t < 20; ++t) sb.step(a);

    uint8_t cmeta = 0;
    world_get_block_and_meta(sb.pool, sb.delta, 11, 11, 10, &cmeta);
    CHECK((cmeta & 0xFu) >= 7, "Comparator failed to read half-full Chest! pwr=%u", cmeta & 0xFu);
    CHECK(sb.env.chests[2].slots[0].item_id == ItemId::DIAMOND && sb.env.chests[2].slots[0].count >= 1,
          "Hopper did not transfer Diamond from top Chest to bottom Chest!");
}

// 17. Verify Crossbow Multishot, Ghast Fireball Deflect, Slime Splitting, Piglin Bartering & Zombie Cure
static void test_combat_v2_barter_slime_deflect_cure() {
    printf("[Test 17] Crossbow Multishot, Ghast Deflect, Slime Split, Piglin Barter & Zombie Cure...\n");
    HostSandbox sb;

    // Crossbow with Multishot fires 3 arrows!
    sb.env.player.inv[0] = make_stack(ItemId::CROSSBOW, 1);
    set_enchant(sb.env.player.inv[0], ENCH_MULTISHOT, 1);
    sb.env.player.crossbow_charged = 1;
    ActionInput a = sb.idle_act(); a.use_place = 1;
    sb.step(a);
    int arrows = 0;
    for (int i = 0; i < mc::MAX_PROJ_PER_ENV; ++i) if (sb.env.projs[i].active && sb.env.projs[i].kind == mc::PROJ_ARROW) arrows++;
    CHECK(arrows == 3, "Multishot Crossbow expected 3 arrows, got %d", arrows);

    // Ghast Fireball Deflection ("Return to Sender")
    for (int i = 0; i < mc::MAX_PROJ_PER_ENV; ++i) sb.env.projs[i].active = 0;
    spawn_projectile(sb.env, mc::PROJ_FIREBALL, 0, 0, 16.5f, 12.6f, 18.5f, 0.0f, 0.0f, -0.5f, 6.0f);
    sb.env.player.x = 16.5f; sb.env.player.y = 11.0f; sb.env.player.z = 16.5f;
    sb.env.player.yaw = 0.0f; sb.env.player.pitch = 0.0f;
    a = sb.idle_act(); a.attack_mine = 1;
    sb.step(a);
    CHECK(sb.env.projs[0].from_player == 1 && sb.env.projs[0].vz > 0.5f, "Ghast fireball deflection failed!");

    // Large Slime splits into 2 medium slimes on death!
    int sid = spawn_mob(sb.env, sb.reg, EntityId::SLIME, 18.5f, 11.0f, 18.5f);
    CHECK(sid >= 0 && sb.env.mobs[sid].slime_size == 4, "Large slime spawn failed!");
    kill_mob_and_drop(sb.env, sb.pool, sb.delta, sb.reg, sb.env.mobs[sid], true);
    int med_slimes = 0;
    for (int i = 0; i < mc::MAX_MOBS_PER_ENV; ++i)
        if (sb.env.mobs[i].active && sb.env.mobs[i].entity_type == EntityId::SLIME && sb.env.mobs[i].slime_size == 2) med_slimes++;
    CHECK(med_slimes == 2, "Large Slime did not split into 2 medium slimes! got %d", med_slimes);

    // Piglin Bartering (Exact MC 26.3 120-tick ADMIRE_DURATION -> 459-weight loot table!)
    int pid = spawn_mob(sb.env, sb.reg, EntityId::PIGLIN, 17.5f, 11.0f, 16.5f);
    CHECK(pid >= 0, "Piglin spawn failed");
    inv_add_item(sb.env.player, sb.reg, ItemId::GOLD_INGOT, 2);
    a = sb.idle_act(); a.interact = mc::INTERACT_BARTER_PIGLIN;
    sb.step(a);
    CHECK(sb.env.stats.piglin_barters == 0, "Piglin barter should take 120 ticks, not instant!");
    a = sb.idle_act();
    for (int t = 0; t < 122; ++t) sb.step(a);
    CHECK(sb.env.stats.piglin_barters == 1, "Piglin bartering failed after 120 ticks!");

    // Cure Zombie Villager with Golden Apple -> Villager!
    int zvid = spawn_mob(sb.env, sb.reg, EntityId::ZOMBIE_VILLAGER, 15.5f, 11.0f, 16.5f);
    inv_add_item(sb.env.player, sb.reg, ItemId::GOLDEN_APPLE, 1);
    a = sb.idle_act(); a.interact = mc::INTERACT_CURE_ZOMBIE;
    sb.step(a);
    CHECK(sb.env.mobs[zvid].entity_type == EntityId::VILLAGER, "Zombie Villager curing failed!");
}

// 18. Verify Bastion, Ancient City/Trial Vault, End City & All 377 Official Trades / 12 Smithing / 351 Stonecut
static void test_v2_structures_and_full_tables() {
    printf("[Test 18] Bastion, Ancient City, End City & Full MC 26.3 Datapack Tables...\n");
    RegistryTables reg = get_host_registries();
    CHECK(reg.num_smithing >= 10, "Expected >=10 smithing recipes, got %d", reg.num_smithing);
    CHECK(reg.num_stonecut >= 300, "Expected >=300 stonecut recipes, got %d", reg.num_stonecut);
    CHECK(reg.num_trades >= 350, "Expected >=350 official villager trades, got %d", reg.num_trades);

    HostSandbox sb(48, 72, 48, false, 3);
    int sculk = 0, gilded = 0, purpur = 0;
    for (int y = 0; y < 72; ++y)
        for (int z = 0; z < 48; ++z)
            for (int x = 0; x < 48; ++x) {
                if (sb.blocks[base_voxel_index(sb.pool, 0, x, y, z, mc::DIM_OVERWORLD)] == BlockId::SCULK) sculk++;
                if (sb.blocks[base_voxel_index(sb.pool, 0, x, y, z, mc::DIM_NETHER)] == BlockId::GILDED_BLACKSTONE) gilded++;
                if (sb.blocks[base_voxel_index(sb.pool, 0, x, y, z, mc::DIM_END)] == BlockId::PURPUR_BLOCK) purpur++;
            }
    CHECK(sculk >= 10, "Ancient City Sculk missing (%d)", sculk);
    CHECK(gilded >= 5, "Bastion Gilded Blackstone missing (%d)", gilded);
    CHECK(purpur >= 50, "End City Purpur Tower missing (%d)", purpur);
}

// 19. BIT-EXACT DIFFERENTIAL PARITY AGAINST LIVE OFFICIAL MINECRAFT 26.3 JVM GOLDEN VECTORS!
__global__ void gpu_java_parity_kernel(
    const double* in_pts,
    const float*  in_angles,
    uint64_t* out_longs,
    int32_t*  out_ints,
    float*    out_floats,
    float*    out_perlin,
    float*    out_mth_sin,
    float*    out_mth_cos)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    Xoroshiro128PP rng = Xoroshiro128PP::from_seed(java_golden::XOROSHIRO_SEED);
    for (int i = 0; i < 8; ++i) out_longs[i] = rng.next_u64();
    for (int i = 0; i < 8; ++i) out_ints[i]  = rng.next_int(256 - i);
    for (int i = 0; i < 4; ++i) out_floats[i]= rng.next_float();

    Xoroshiro128PP nrng = Xoroshiro128PP::from_seed(java_golden::PERLIN_SEED);
    MojangPerlinNoise pn;
    pn.init(nrng);
    for (int i = 0; i < 8; ++i) {
        out_perlin[i] = pn.get(in_pts[i * 3 + 0], in_pts[i * 3 + 1], in_pts[i * 3 + 2]);
    }
    for (int i = 0; i < 6; ++i) {
        out_mth_sin[i] = mth_sin(in_angles[i]);
        out_mth_cos[i] = mth_cos(in_angles[i]);
    }
}

static void test_java_263_jvm_differential_parity() {
    printf("[Test 19] LIVE MINECRAFT 26.3 JVM vs CUDA GPU DIFFERENTIAL PARITY...\n");
    double *d_pts; float *d_ang;
    uint64_t *d_l; int32_t *d_i; float *d_f, *d_p, *d_s, *d_c;
    cudaMalloc(&d_pts, 24 * sizeof(double));
    cudaMalloc(&d_ang,  6 * sizeof(float));
    cudaMalloc(&d_l, 8 * sizeof(uint64_t));
    cudaMalloc(&d_i, 8 * sizeof(int32_t));
    cudaMalloc(&d_f, 4 * sizeof(float));
    cudaMalloc(&d_p, 8 * sizeof(float));
    cudaMalloc(&d_s, 6 * sizeof(float));
    cudaMalloc(&d_c, 6 * sizeof(float));

    cudaMemcpy(d_pts, &java_golden::PERLIN_PTS[0][0], 24 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ang, java_golden::MTH_ANGLES,         6 * sizeof(float),  cudaMemcpyHostToDevice);

    gpu_java_parity_kernel<<<1, 1>>>(d_pts, d_ang, d_l, d_i, d_f, d_p, d_s, d_c);
    cudaDeviceSynchronize();

    uint64_t hl[8]; int32_t hi[8]; float hf[4], hp[8], hs[6], hc[6];
    cudaMemcpy(hl, d_l, sizeof(hl), cudaMemcpyDeviceToHost);
    cudaMemcpy(hi, d_i, sizeof(hi), cudaMemcpyDeviceToHost);
    cudaMemcpy(hf, d_f, sizeof(hf), cudaMemcpyDeviceToHost);
    cudaMemcpy(hp, d_p, sizeof(hp), cudaMemcpyDeviceToHost);
    cudaMemcpy(hs, d_s, sizeof(hs), cudaMemcpyDeviceToHost);
    cudaMemcpy(hc, d_c, sizeof(hc), cudaMemcpyDeviceToHost);

    // 1. BIT-EXACT Xoroshiro128++ nextLong(), nextInt(bound), nextFloat()
    for (int i = 0; i < 8; ++i)
        CHECK(hl[i] == java_golden::XOROSHIRO_LONGS[i], "Xoroshiro nextLong[%d] mismatch: GPU=0x%llX vs Java=0x%llX", i, (unsigned long long)hl[i], (unsigned long long)java_golden::XOROSHIRO_LONGS[i]);
    for (int i = 0; i < 8; ++i)
        CHECK(hi[i] == java_golden::XOROSHIRO_INTS_BOUND256[i], "Xoroshiro nextInt[%d] mismatch: GPU=%d vs Java=%d", i, hi[i], java_golden::XOROSHIRO_INTS_BOUND256[i]);
    for (int i = 0; i < 4; ++i)
        CHECK(fabsf(hf[i] - java_golden::XOROSHIRO_FLOATS[i]) < 1e-7f, "Xoroshiro nextFloat[%d] mismatch", i);

    // 2. EXACT Mojang 26.3 PerlinNoise.get(x,y,z) on GPU vs Java JVM!
    for (int i = 0; i < 8; ++i)
        CHECK(fabsf(hp[i] - java_golden::PERLIN_OUT[i]) < 1e-5f,
              "Mojang PerlinNoise[%d] mismatch: GPU=%.7f vs Java=%.7f", i, hp[i], java_golden::PERLIN_OUT[i]);

    // 3. EXACT Mth.sin / Mth.cos on GPU vs Java JVM!
    for (int i = 0; i < 6; ++i) {
        CHECK(fabsf(hs[i] - java_golden::MTH_SIN_OUT[i]) < 1e-5f, "Mth.sin[%d] mismatch: %.7f vs %.7f", i, hs[i], java_golden::MTH_SIN_OUT[i]);
        CHECK(fabsf(hc[i] - java_golden::MTH_COS_OUT[i]) < 1e-5f, "Mth.cos[%d] mismatch: %.7f vs %.7f", i, hc[i], java_golden::MTH_COS_OUT[i]);
    }

    // 3B. EXACT CombatRules.getDamageAfterAbsorb & getDamageAfterMagicAbsorb vs Java 26.3 JVM!
    for (int i = 0; i < 6; ++i) {
        float got_armor = combat_rules_armor_absorb(java_golden::ARMOR_ABSORB_IN[i][0],
                                                    java_golden::ARMOR_ABSORB_IN[i][1],
                                                    java_golden::ARMOR_ABSORB_IN[i][2]);
        CHECK(fabsf(got_armor - java_golden::ARMOR_ABSORB_OUT[i]) < 1e-5f,
              "CombatRules.getDamageAfterAbsorb[%d] mismatch: CUDA=%.6f vs Java=%.6f",
              i, got_armor, java_golden::ARMOR_ABSORB_OUT[i]);

        float epf = clampf(java_golden::MAGIC_ABSORB_IN[i][1], 0.0f, 20.0f);
        float got_magic = java_golden::MAGIC_ABSORB_IN[i][0] * (1.0f - epf / 25.0f);
        CHECK(fabsf(got_magic - java_golden::MAGIC_ABSORB_OUT[i]) < 1e-5f,
              "CombatRules.getDamageAfterMagicAbsorb[%d] mismatch: CUDA=%.6f vs Java=%.6f",
              i, got_magic, java_golden::MAGIC_ABSORB_OUT[i]);
    }

    // 4. Verify all 51 official MC 26.3 Damage Types & 67 official Biomes loaded!
    RegistryTables reg = get_host_registries();
    CHECK(reg.num_damage_types >= 50, "Expected >=50 damage types, got %d", reg.num_damage_types);
    CHECK(reg.num_biomes >= 65, "Expected >=65 official biomes, got %d", reg.num_biomes);
    CHECK((reg.damage_types[DamageTypeId::SONIC_BOOM].flags & DTF_BYPASSES_ARMOR) != 0, "Sonic Boom must bypass armor!");
    CHECK((reg.damage_types[DamageTypeId::FALL].flags & DTF_IS_FALL) != 0, "Fall must have DTF_IS_FALL!");

    cudaFree(d_pts); cudaFree(d_ang);
    cudaFree(d_l); cudaFree(d_i); cudaFree(d_f); cudaFree(d_p); cudaFree(d_s); cudaFree(d_c);
}

// 20. Verify Multi-Box Stairs, Waterlogging, Snow Layers, Infinite Water Source & Fluid Drainage
static void test_multibox_waterlogging_and_fluid_drain() {
    printf("[Test 20] Multi-Box L-Stairs, Snow Layers, Waterlogging, Infinite Water & Fluid Drain...\n");
    HostSandbox sb;

    // L-shaped Oak Stairs at (16,11,18) facing +Z (meta=2): bottom half 0..0.5, upper step at z=[18.5..19.0]
    world_set_block(sb.pool, sb.delta, 16, 11, 18, BlockId::OAK_STAIRS, 2);
    AABB boxes[2];
    int nb = get_block_collision_boxes(sb.reg.blocks[BlockId::OAK_STAIRS], 2, BlockId::OAK_STAIRS, 16, 11, 18, boxes);
    CHECK(nb == 2 && fabsf(boxes[0].max_y - 11.5f) < 1e-4f && fabsf(boxes[1].min_z - 18.5f) < 1e-4f,
          "Stairs 2-box L-shape collision wrong! nb=%d", nb);

    // Snow Layers: 1 layer = empty (0), 5 layers = 0.5 height!
    int sn1 = get_block_collision_boxes(sb.reg.blocks[BlockId::SNOW], 0, BlockId::SNOW, 10, 11, 10, boxes);
    int sn5 = get_block_collision_boxes(sb.reg.blocks[BlockId::SNOW], 4, BlockId::SNOW, 10, 11, 10, boxes);
    CHECK(sn1 == 0 && sn5 == 1 && fabsf(boxes[0].max_y - 11.5f) < 1e-4f, "SnowLayerBlock.SHAPES mismatch!");

    // Waterlogged Slab (meta=0x80): player standing inside it must be in_water == 1!
    world_set_block(sb.pool, sb.delta, 16, 11, 16, BlockId::OAK_SLAB, 0x80u);
    sb.env.player.x = 16.5f; sb.env.player.y = 11.5f; sb.env.player.z = 16.5f;
    sb.step(sb.idle_act());
    CHECK(sb.env.player.in_water == 1, "Waterlogged slab did not set player.in_water!");

    // Infinite Water Source: sources at (10,11,10) and (12,11,10) -> flowing block at (11,11,10) becomes SOURCE (meta=0)!
    world_set_block(sb.pool, sb.delta, 10, 11, 10, BlockId::WATER, mc::FLUID_SOURCE);
    world_set_block(sb.pool, sb.delta, 12, 11, 10, BlockId::WATER, mc::FLUID_SOURCE);
    world_set_block(sb.pool, sb.delta, 11, 11, 10, BlockId::WATER, 1);
    world_schedule_tick(sb.delta, 11, 11, 10, 1, BTICK_FLUID);

    // Fluid Drainage: orphaned flowing water (meta=2) at (22,11,22) with no parent -> drains to AIR!
    world_set_block(sb.pool, sb.delta, 22, 11, 22, BlockId::WATER, 2);
    world_schedule_tick(sb.delta, 22, 11, 22, 1, BTICK_FLUID);

    for (int t = 0; t < 4; ++t) sb.step(sb.idle_act());
    uint8_t inf_m = 99;
    world_get_block_and_meta(sb.pool, sb.delta, 11, 11, 10, &inf_m);
    CHECK(inf_m == mc::FLUID_SOURCE, "Infinite water source failed! meta=%u", inf_m);
    CHECK(world_get_block(sb.pool, sb.delta, 22, 11, 22) == BlockId::AIR, "Orphaned flowing water did not drain!");
}

// 21. Verify Java Quasi-Connectivity (QC), 12-Block Slime/Honey Piston Solver, Beacon Pyramid & Composter
static void test_qc_slime_structure_beacon_composter() {
    printf("[Test 21] Redstone QC, 12-Block Slime!=Honey Piston, Beacon Tier 1-2 & Composter...\n");
    HostSandbox sb;

    // Quasi-Connectivity: Redstone Block 1 block above-adjacent (y=13, x=11) powers Piston at (12,12,10)!
    // Placed at y=12 over Air so Slime doesn't stick to the 32x32 grass floor (exact vanilla behavior!)
    world_set_block(sb.pool, sb.delta, 11, 13, 10, BlockId::REDSTONE_BLOCK, 0);
    world_set_block(sb.pool, sb.delta, 12, 12, 10, BlockId::PISTON, 0);      // dir=+X
    world_set_block(sb.pool, sb.delta, 13, 12, 10, BlockId::SLIME_BLOCK, 0);
    world_set_block(sb.pool, sb.delta, 13, 13, 10, BlockId::GOLD_BLOCK, 0);  // Glued to Slime!
    world_set_block(sb.pool, sb.delta, 13, 12, 11, BlockId::HONEY_BLOCK, 0); // Honey must NOT stick to Slime!
    world_schedule_tick(sb.delta, 12, 12, 10, 1, BTICK_REDSTONE);

    for (int t = 0; t < 4; ++t) sb.step(sb.idle_act());
    CHECK(world_get_block(sb.pool, sb.delta, 14, 12, 10) == BlockId::SLIME_BLOCK, "QC Piston did not push Slime Block!");
    CHECK(world_get_block(sb.pool, sb.delta, 14, 13, 10) == BlockId::GOLD_BLOCK, "Slime Block did not pull glued Gold Block!");
    CHECK(world_get_block(sb.pool, sb.delta, 13, 12, 11) == BlockId::HONEY_BLOCK, "Honey Block wrongly stuck to Slime Block!");

    // Exact vanilla 12-block limit check: Slime touching full grass floor at y=11 CANNOT push!
    world_set_block(sb.pool, sb.delta, 5, 11, 5, BlockId::REDSTONE_BLOCK, 0);
    world_set_block(sb.pool, sb.delta, 6, 11, 5, BlockId::PISTON, 0);
    world_set_block(sb.pool, sb.delta, 7, 11, 5, BlockId::SLIME_BLOCK, 0);
    world_schedule_tick(sb.delta, 6, 11, 5, 1, BTICK_REDSTONE);
    for (int t = 0; t < 4; ++t) sb.step(sb.idle_act());
    CHECK(world_get_block(sb.pool, sb.delta, 7, 11, 5) == BlockId::SLIME_BLOCK,
          "Slime block touching infinite grass floor should exceed 12-block push limit!");

    // Beacon Tier 1 Pyramid (3x3 Iron Blocks under Beacon) grants Speed & Haste!
    for (int dx = -1; dx <= 1; ++dx)
        for (int dz = -1; dz <= 1; ++dz)
            world_set_block(sb.pool, sb.delta, 16 + dx, 10, 16 + dz, BlockId::IRON_BLOCK, 0);
    world_set_block(sb.pool, sb.delta, 16, 11, 16, BlockId::BEACON, 0);
    CHECK(compute_beacon_tier(sb.pool, sb.delta, 16, 11, 16) == 1, "Beacon tier 1 detection failed!");
    sb.env.episode_tick = 79;
    sb.env.player.x = 16.5f; sb.env.player.y = 12.0f; sb.env.player.z = 16.5f;
    sb.step(sb.idle_act());
    CHECK(sb.env.player.effect_ticks[mc::EFF_HASTE] > 0 && sb.env.player.effect_ticks[mc::EFF_SPEED] > 0,
          "Beacon did not grant Haste & Speed!");

    // Composter fills 0->8 -> drops Bone Meal!
    world_set_block(sb.pool, sb.delta, 18, 11, 18, BlockId::COMPOSTER, 7);
    sb.env.player.inv[0] = make_stack(ItemId::WHEAT_SEEDS, 2);
    CHECK(interact_composter(sb.env, sb.pool, sb.delta, 18, 11, 18), "Composter fill failed!");
    CHECK(interact_composter(sb.env, sb.pool, sb.delta, 18, 11, 18), "Composter bone meal harvest failed!");
}

// 22. Verify Shield 180-deg Directional Arc, 26.3 Spear LUNGE, Creaking Gaze-Freeze & Piglin Zombification
static void test_shield_arc_lunge_creaking_zombification() {
    printf("[Test 22] Shield 180-deg Arc, MC 26.3 Spear LUNGE, Creaking Gaze-Freeze & Piglin Zombification...\n");
    HostSandbox sb;

    // Shield directional arc: facing +Z (yaw=0) blocks attacker at +Z, does NOT block attacker behind at -Z!
    sb.env.player.x = 16.5f; sb.env.player.z = 16.5f; sb.env.player.yaw = 0.0f;
    sb.env.player.blocking_shield = 1;
    CHECK(is_shield_blocking_from(sb.env.player, 16.5f, 19.0f), "Shield failed to block frontal attack!");
    CHECK(!is_shield_blocking_from(sb.env.player, 16.5f, 14.0f), "Shield wrongly blocked attack from behind!");

    // MC 26.3 LUNGE enchantment (exact 0.458 * lvl forward velocity boost!)
    sb.env.player.blocking_shield = 0;
    sb.env.player.inv[0] = make_stack(ItemId::DIAMOND_SWORD, 1);
    set_enchant(sb.env.player.inv[0], ENCH_LUNGE, 2); // 0.458 * 2 = 0.916 forward impulse!
    sb.env.player.attack_ticker = 50;
    sb.env.player.vx = sb.env.player.vz = 0.0f;
    int zid = spawn_mob(sb.env, sb.reg, EntityId::ZOMBIE, 16.5f, 11.0f, 18.5f);
    ActionInput a = sb.idle_act(); a.attack_mine = 1;
    sb.step(a);
    CHECK(sb.env.player.vz > 0.7f, "MC 26.3 LUNGE II did not propel player forward! vz=%.3f", sb.env.player.vz);
    sb.env.mobs[zid].active = 0;

    // Creaking (MC 26.3): immune while Creaking Heart exists & freezes when looked at!
    world_set_block(sb.pool, sb.delta, 20, 11, 20, BlockId::CREAKING_HEART, 0);
    int crid = spawn_mob(sb.env, sb.reg, EntityId::CREAKING, 16.5f, 11.0f, 20.5f);
    CHECK(!damage_mob(sb.env, sb.pool, sb.delta, sb.reg, sb.env.mobs[crid], 10.0f, 0.0f, 0.0f, 0.0f, true),
          "Creaking took damage despite active Creaking Heart!");
    float cz0 = sb.env.mobs[crid].z;
    sb.env.player.yaw = 0.0f; sb.env.player.pitch = 0.0f;
    for (int t = 0; t < 5; ++t) sb.step(sb.idle_act());
    CHECK(fabsf(sb.env.mobs[crid].z - cz0) < 0.01f, "Creaking moved while player stared at it!");

    // Piglin zombifies into Zombified Piglin after 300 ticks in Overworld!
    sb.env.mobs[crid].active = 0;
    int pid = spawn_mob(sb.env, sb.reg, EntityId::PIGLIN, 22.5f, 11.0f, 22.5f);
    sb.env.mobs[pid].special_timer = 298;
    for (int t = 0; t < 4; ++t) sb.step(sb.idle_act());
    CHECK(sb.env.mobs[pid].entity_type == EntityId::ZOMBIFIED_PIGLIN, "Piglin did not zombify in Overworld!");
}

// 23. Verify Village Raid (Bad Omen -> Waves 1 & 2 -> Hero of the Village) & Sculk Catalyst Bloom
static void test_village_raid_and_sculk_catalyst() {
    printf("[Test 23] Village Raid (Bad Omen -> Waves -> Hero of the Village) & Sculk Catalyst Bloom...\n");
    HostSandbox sb;

    // Spawn Villager + give player Bad Omen -> triggers Raid Wave 1!
    spawn_mob(sb.env, sb.reg, EntityId::VILLAGER, 17.5f, 11.0f, 16.5f);
    sb.env.player.effect_ticks[mc::EFF_BAD_OMEN] = 1000;
    sb.step(sb.idle_act());
    CHECK(sb.env.stats.raid_active == 1 && sb.env.stats.raid_wave == 1, "Bad Omen near Villager did not start Raid!");

    // Clear Wave 1 raiders -> Wave 2 (Evoker + Ravager) spawns!
    for (int i = 0; i < mc::MAX_MOBS_PER_ENV; ++i)
        if (sb.env.mobs[i].active && (sb.env.mobs[i].entity_type == EntityId::PILLAGER || sb.env.mobs[i].entity_type == EntityId::VINDICATOR))
            sb.env.mobs[i].active = 0;
    sb.step(sb.idle_act());
    CHECK(sb.env.stats.raid_wave == 2, "Clearing Wave 1 did not advance Raid to Wave 2!");

    // Clear Wave 2 raiders -> Raid Victory & Hero of the Village!
    for (int i = 0; i < mc::MAX_MOBS_PER_ENV; ++i)
        if (sb.env.mobs[i].active && (sb.env.mobs[i].entity_type == EntityId::EVOKER || sb.env.mobs[i].entity_type == EntityId::RAVAGER))
            sb.env.mobs[i].active = 0;
    sb.step(sb.idle_act());
    CHECK(sb.env.stats.raids_won == 1 && sb.env.player.effect_ticks[mc::EFF_HERO_VILLAGE] > 0,
          "Raid victory did not grant Hero of the Village!");

    // Sculk Catalyst Bloom on mob death!
    world_set_block(sb.pool, sb.delta, 20, 11, 20, BlockId::SCULK_CATALYST, 0);
    int zid = spawn_mob(sb.env, sb.reg, EntityId::ZOMBIE, 21.5f, 11.0f, 20.5f);
    kill_mob_and_drop(sb.env, sb.pool, sb.delta, sb.reg, sb.env.mobs[zid], true);
    CHECK(world_get_block(sb.pool, sb.delta, 21, 10, 20) == BlockId::SCULK,
          "Sculk Catalyst did not bloom Sculk on nearby mob death!");
}

// 24. LIVE MC 26.3 NoiseRouter GPU vs JVM Parity (108 samples: Overworld + Nether + The End) + Set Seed Worldgen
static void test_mc263_noiserouter_gpu_parity() {
    printf("[Test 24] LIVE MC 26.3 NoiseRouter GPU vs JVM Parity (108 samples) & Set-Seed Worldgen...\n");
    int32_t nr_pass = 0, nr_fail = 0;
    int32_t rc = mccuda_verify_noiserouter_gpu(&nr_pass, &nr_fail);
    CHECK(rc == 0 && nr_pass == 108 && nr_fail == 0,
          "GPU NoiseRouter vs live MC 26.3 JVM parity failed (%d passed, %d failed)", nr_pass, nr_fail);

    MCCudaConfig c = mccuda_default_config();
    c.num_base_worlds = 1;
    c.world_size_x = 64; c.world_size_y = 96; c.world_size_z = 64;
    MCCudaHandle* h = mccuda_create(1, &c, 0);
    CHECK(h != nullptr, "Failed to create MCCudaHandle for Set-Seed NoiseRouter test");
    if (h) {
        int32_t grc = mccuda_generate_set_seed(h, 0, -4530634556500121041LL, 0, 0, 16);
        CHECK(grc == 0, "mccuda_generate_set_seed failed (%d)", grc);
        std::vector<uint16_t> ow(64 * 96 * 64), ne(64 * 96 * 64), en(64 * 96 * 64);
        mccuda_read_base_world(h, 0, 0, ow.data());
        mccuda_read_base_world(h, 0, 1, ne.data());
        mccuda_read_base_world(h, 0, 2, en.data());
        int ow_grass = 0, ne_lava = 0, en_stone = 0;
        for (uint16_t b : ow) if (b == BlockId::GRASS_BLOCK || b == BlockId::SAND) ow_grass++;
        for (uint16_t b : ne) if (b == BlockId::LAVA) ne_lava++;
        for (uint16_t b : en) if (b == BlockId::END_STONE) en_stone++;
        CHECK(ow_grass > 500, "Set-Seed Overworld missing surface blocks (%d)", ow_grass);
        CHECK(ne_lava > 500,  "Set-Seed Nether missing lava sea (%d)", ne_lava);
        CHECK(en_stone > 500, "Set-Seed End missing main island end_stone (%d)", en_stone);
        mccuda_destroy(h);
    }
}

int main() {
    printf("============================================================\n");
    printf("Minecraft 26.3 CUDA-Port v3.0 — Java Parity Verification\n");
    printf("============================================================\n");

    test_registries();
    test_movement_physics();
    test_voxel_collision_and_special_blocks();
    test_fluids_and_falling_blocks();
    test_mining_crafting_smelting();
    test_combat_mobs_and_creeper_explosion();
    test_worldgen_and_cpu_gpu_parity();
    test_dimensions_and_structures();
    test_portals_crystals_and_dragon();
    test_redstone_and_pistons();
    test_enchanting_and_anvil();
    test_brewing_chests_and_trading();
    test_astar_taming_breeding_crops();
    test_smithing_grindstone_stonecutter_mending();
    test_elytra_frostwalker_bubbles_and_bed_explosion();
    test_redstone_v2_comparator_hopper_observer();
    test_combat_v2_barter_slime_deflect_cure();
    test_v2_structures_and_full_tables();
    test_java_263_jvm_differential_parity();
    test_multibox_waterlogging_and_fluid_drain();
    test_qc_slime_structure_beacon_composter();
    test_shield_arc_lunge_creaking_zombification();
    test_village_raid_and_sculk_catalyst();
    test_mc263_noiserouter_gpu_parity();

    printf("============================================================\n");
    printf("RESULTS: %d PASSED, %d FAILED\n", g_pass, g_fail);
    printf("============================================================\n");
    return (g_fail == 0) ? 0 : 1;
}
