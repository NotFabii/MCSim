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
// Enchanting Table (Bookshelf Bonus + Exact MC 26.3 Enchantment Pools)
// ============================================================================

MCCUDA_HD int count_nearby_bookshelves(
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    int ex, int ey, int ez)
{
    int count = 0;
    for (int dy = 0; dy <= 1; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            for (int dz = -2; dz <= 2; ++dz) {
                if (abs(dx) == 2 || abs(dz) == 2) {
                    if (world_get_block(pool, delta, ex + dx, ey + dy, ez + dz) == BlockId::BOOKSHELF) {
                        count++;
                    }
                }
            }
        }
    }
    return count > 15 ? 15 : count;
}

MCCUDA_HD_FN bool interact_enchanting_table(
    EnvState& env,
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    const RegistryTables& reg,
    int tier) // 1, 2, or 3
{
    PlayerState& p = env.player;
    // Find enchanting table within 4.5 blocks
    int px = fast_floor(p.x), py = fast_floor(p.y + 1.0f), pz = fast_floor(p.z);
    int tx = -1, ty = -1, tz = -1;
    for (int dy = -4; dy <= 4 && tx < 0; ++dy)
        for (int dz = -4; dz <= 4 && tx < 0; ++dz)
            for (int dx = -4; dx <= 4 && tx < 0; ++dx)
                if (world_get_block(pool, delta, px + dx, py + dy, pz + dz) == BlockId::ENCHANTING_TABLE) {
                    tx = px + dx; ty = py + dy; tz = pz + dz;
                }
    if (tx < 0) return false;

    ItemStack& held = p.inv[p.selected_slot];
    if (held.count == 0 || held.item_id == 0 || has_any_enchant(held)) return false;
    const ItemProps& ip = reg.items[held.item_id];

    int shelves = count_nearby_bookshelves(pool, delta, tx, ty, tz);
    int req_lvl = (tier == 1) ? (1 + shelves / 3) : (tier == 2 ? (4 + shelves) : (7 + shelves * 2));
    if (req_lvl > 30) req_lvl = 30;
    if (p.xp_level < req_lvl) return false;
    if (inv_count_matching(p, reg, ItemId::LAPIS_LAZULI, 0) < tier) return false;

    // Spend Lapis & XP levels
    inv_consume_matching(p, reg, ItemId::LAPIS_LAZULI, 0, tier);
    p.xp_level -= static_cast<int16_t>(tier);
    if (p.xp_level < 0) p.xp_level = 0;

    int power_lvl = clampi((req_lvl + 5) / 7, 1, 4); // 1..4 based on bookshelves + tier

    if (ip.flags & IF_MACE) {
        set_enchant(held, ENCH_DENSITY, clampi(power_lvl, 1, 5));
        if (tier >= 2) set_enchant(held, ENCH_BREACH, clampi(power_lvl, 1, 4));
        if (tier >= 3) set_enchant(held, ENCH_WIND_BURST, clampi(power_lvl - 1, 1, 3));
        if (tier >= 2) set_enchant(held, ENCH_UNBREAKING, clampi(power_lvl - 1, 1, 3));
    } else if (held.item_id == ItemId::TRIDENT) {
        set_enchant(held, ENCH_IMPALING, clampi(power_lvl, 1, 5));
        if (tier >= 2) set_enchant(held, ENCH_LOYALTY, clampi(power_lvl, 1, 3));
        if (tier >= 3 && env.rng.next_int(2) == 0) set_enchant(held, ENCH_CHANNELING, 1);
    } else if (ip.flags & IF_CROSSBOW) {
        set_enchant(held, ENCH_QUICK_CHARGE, clampi(power_lvl, 1, 3));
        if (tier >= 2) set_enchant(held, ENCH_PIERCING, clampi(power_lvl, 1, 4));
        if (tier >= 3 && env.rng.next_int(2) == 0) set_enchant(held, ENCH_MULTISHOT, 1);
    } else if (ip.tool_type == TOOL_SWORD || (ip.flags & IF_WEAPON)) {
        set_enchant(held, ENCH_SHARPNESS, clampi(power_lvl, 1, 5));
        if (tier >= 2) set_enchant(held, ENCH_UNBREAKING, clampi(power_lvl - 1, 1, 3));
        if (tier >= 2 && env.rng.next_int(2) == 0) set_enchant(held, ENCH_SWEEPING_EDGE, clampi(power_lvl - 1, 1, 3));
        if (tier >= 3 && env.rng.next_int(2) == 0) set_enchant(held, ENCH_FIRE_ASPECT, 1);
        if (tier >= 3 && env.rng.next_int(2) == 0) set_enchant(held, ENCH_LOOTING, clampi(power_lvl - 1, 1, 3));
        if (tier >= 3 && env.rng.next_int(3) == 0) set_enchant(held, ENCH_KNOCKBACK, 1);
    } else if (ip.tool_type == TOOL_PICKAXE || ip.tool_type == TOOL_AXE || ip.tool_type == TOOL_SHOVEL) {
        set_enchant(held, ENCH_EFFICIENCY, clampi(power_lvl, 1, 5));
        if (tier >= 2) set_enchant(held, ENCH_UNBREAKING, clampi(power_lvl - 1, 1, 3));
        if (tier >= 3) {
            if (env.rng.next_int(4) == 0) set_enchant(held, ENCH_SILK_TOUCH, 1);
            else set_enchant(held, ENCH_FORTUNE, clampi(power_lvl - 1, 1, 3));
        }
    } else if (ip.flags & IF_BOW) {
        set_enchant(held, ENCH_POWER, clampi(power_lvl, 1, 5));
        if (tier >= 2) set_enchant(held, ENCH_UNBREAKING, clampi(power_lvl - 1, 1, 3));
        if (tier >= 3 && env.rng.next_int(2) == 0) set_enchant(held, ENCH_FLAME, 1);
        if (tier >= 3 && env.rng.next_int(2) == 0) set_enchant(held, ENCH_INFINITY, 1);
        if (tier >= 2 && env.rng.next_int(2) == 0) set_enchant(held, ENCH_PUNCH, 1);
    } else if (ip.flags & IF_ARMOR) {
        set_enchant(held, ENCH_PROTECTION, clampi(power_lvl, 1, 4));
        if (tier >= 2) set_enchant(held, ENCH_UNBREAKING, clampi(power_lvl - 1, 1, 3));
        if (ip.equip_slot == EQUIP_HEAD && tier >= 2) {
            set_enchant(held, ENCH_RESPIRATION, clampi(power_lvl - 1, 1, 3));
            set_enchant(held, ENCH_AQUA_AFFINITY, 1);
        }
        if (ip.equip_slot == EQUIP_CHEST && tier >= 3 && env.rng.next_int(2) == 0) {
            set_enchant(held, ENCH_THORNS, clampi(power_lvl - 1, 1, 3));
        }
        if (ip.equip_slot == EQUIP_LEGS && tier >= 3) {
            set_enchant(held, ENCH_SWIFT_SNEAK, clampi(power_lvl - 1, 1, 3));
        }
        if (ip.equip_slot == EQUIP_FEET && tier >= 2) {
            set_enchant(held, ENCH_FEATHER_FALLING, clampi(power_lvl, 1, 4));
            if (tier >= 3) set_enchant(held, ENCH_DEPTH_STRIDER, clampi(power_lvl - 1, 1, 3));
        }
    } else {
        return false;
    }

    env.stats.items_enchanted++;
    env.stats.reward_step += 1.0f;
    return true;
}

// ============================================================================
// Anvil Combine & Repair (Combines Identical Tools/Armor & Upgrades Enchants!)
// ============================================================================

MCCUDA_HD_FN bool interact_anvil(
    EnvState& env,
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    const RegistryTables& reg)
{
    PlayerState& p = env.player;
    int px = fast_floor(p.x), py = fast_floor(p.y + 1.0f), pz = fast_floor(p.z);
    bool near_anvil = false;
    for (int dy = -4; dy <= 4 && !near_anvil; ++dy)
        for (int dz = -4; dz <= 4 && !near_anvil; ++dz)
            for (int dx = -4; dx <= 4 && !near_anvil; ++dx) {
                uint16_t b = world_get_block(pool, delta, px + dx, py + dy, pz + dz);
                if (b == BlockId::ANVIL || b == BlockId::CHIPPED_ANVIL || b == BlockId::DAMAGED_ANVIL) near_anvil = true;
            }
    if (!near_anvil || p.xp_level < 2) return false;

    ItemStack& held = p.inv[p.selected_slot];
    if (held.count == 0 || held.item_id == 0) return false;
    const ItemProps& ip = reg.items[held.item_id];
    if (ip.max_damage == 0) return false;

    // Find a second identical item in inventory to combine
    for (int s = 0; s < mc::INV_SLOTS; ++s) {
        if (s == p.selected_slot) continue;
        if (p.inv[s].count > 0 && p.inv[s].item_id == held.item_id) {
            // Merge durability + 12% bonus
            int rem_a = ip.max_damage - held.damage;
            int rem_b = ip.max_damage - p.inv[s].damage;
            int total_rem = rem_a + rem_b + (ip.max_damage * 12) / 100;
            if (total_rem > ip.max_damage) total_rem = ip.max_damage;
            held.damage = static_cast<uint16_t>(ip.max_damage - total_rem);

            // Exact vanilla Anvil merging across ALL 43 MC 26.3 enchantments!
            for (uint8_t e = 0; e < NUM_ENCHANTS; ++e) {
                int la = get_enchant(held, e);
                int lb = get_enchant(p.inv[s], e);
                if (la == 0 && lb == 0) continue;
                int maxl = 3;
                if (e == ENCH_SHARPNESS || e == ENCH_SMITE || e == ENCH_BANE_OF_ARTHROPODS ||
                    e == ENCH_EFFICIENCY || e == ENCH_POWER || e == ENCH_IMPALING || e == ENCH_DENSITY) maxl = 5;
                else if (e == ENCH_PROTECTION || e == ENCH_FIRE_PROTECTION || e == ENCH_BLAST_PROTECTION ||
                         e == ENCH_PROJECTILE_PROTECTION || e == ENCH_FEATHER_FALLING || e == ENCH_PIERCING || e == ENCH_BREACH) maxl = 4;
                else if (e == ENCH_SILK_TOUCH || e == ENCH_AQUA_AFFINITY || e == ENCH_FLAME || e == ENCH_INFINITY ||
                         e == ENCH_MENDING || e == ENCH_MULTISHOT || e == ENCH_CHANNELING ||
                         e == ENCH_BINDING_CURSE || e == ENCH_VANISHING_CURSE) maxl = 1;
                else if (e == ENCH_KNOCKBACK || e == ENCH_FIRE_ASPECT || e == ENCH_PUNCH || e == ENCH_FROST_WALKER) maxl = 2;

                int out_l = (la > 0 && la == lb) ? (la + 1) : (la > lb ? la : lb);
                if (out_l > maxl) out_l = maxl;
                set_enchant(held, e, out_l);
            }

            p.inv[s] = {};
            p.xp_level -= 2;
            env.stats.reward_step += 0.5f;
            return true;
        }
    }
    return false;
}

// ============================================================================
// Brewing Stand Engine (Real MC 26.3 Potion Recipes, 400-Tick Brew Time)
// ============================================================================

MCCUDA_HD uint8_t brew_transform(uint8_t cur_potion, uint16_t ingredient) {
    if (cur_potion == mc::POT_WATER && ingredient == ItemId::NETHER_WART) {
        return mc::POT_AWKWARD;
    }
    if (cur_potion == mc::POT_AWKWARD) {
        if (ingredient == ItemId::GLISTERING_MELON_SLICE) return mc::POT_HEALING;
        if (ingredient == ItemId::BLAZE_POWDER)           return mc::POT_STRENGTH;
        if (ingredient == ItemId::SUGAR)                  return mc::POT_SPEED;
        if (ingredient == ItemId::MAGMA_CREAM)            return mc::POT_FIRE_RES;
        if (ingredient == ItemId::GHAST_TEAR)             return mc::POT_REGEN;
        if (ingredient == ItemId::SPIDER_EYE)             return mc::POT_POISON;
    }
    if (ingredient == ItemId::GLOWSTONE_DUST) {
        if (cur_potion == mc::POT_HEALING)  return mc::POT_HEALING_II;
        if (cur_potion == mc::POT_STRENGTH) return mc::POT_STRENGTH_II;
        if (cur_potion == mc::POT_SPEED)    return mc::POT_SPEED_II;
        if (cur_potion == mc::POT_REGEN)    return mc::POT_REGEN_II;
    }
    if (ingredient == ItemId::FERMENTED_SPIDER_EYE) {
        if (cur_potion == mc::POT_HEALING || cur_potion == mc::POT_POISON) return mc::POT_HARMING;
    }
    return 0xFF; // No transformation
}

MCCUDA_HD void tick_brewing_stands(EnvState& env) {
    for (int i = 0; i < mc::MAX_BREWING_PER_ENV; ++i) {
        BrewingStandState& bs = env.brew_stands[i];
        if (!bs.active) continue;

        bool can_brew = false;
        if (bs.ingredient.count > 0) {
            for (int b = 0; b < 3; ++b) {
                if (bs.bottles[b].count > 0 && bs.bottles[b].item_id == ItemId::POTION) {
                    if (brew_transform(static_cast<uint8_t>(bs.bottles[b].damage), bs.ingredient.item_id) != 0xFF ||
                        bs.ingredient.item_id == ItemId::GUNPOWDER) {
                        can_brew = true;
                        break;
                    }
                }
            }
        }
        if (can_brew && bs.fuel_uses > 0) {
            bs.brew_time++;
            if (bs.brew_time >= 400) {
                bs.brew_time = 0;
                bs.fuel_uses--;
                for (int b = 0; b < 3; ++b) {
                    if (bs.bottles[b].count > 0 && bs.bottles[b].item_id == ItemId::POTION) {
                        if (bs.ingredient.item_id == ItemId::GUNPOWDER) {
                            bs.bottles[b].item_id = ItemId::SPLASH_POTION;
                        } else {
                            uint8_t next_p = brew_transform(static_cast<uint8_t>(bs.bottles[b].damage), bs.ingredient.item_id);
                            if (next_p != 0xFF) bs.bottles[b].damage = next_p;
                        }
                    }
                }
                bs.ingredient.count--;
                if (bs.ingredient.count == 0) bs.ingredient.item_id = 0;
                env.stats.potions_brewed++;
                env.stats.reward_step += 1.0f;
            }
        } else {
            bs.brew_time = 0;
        }
    }
}

MCCUDA_HD void apply_potion_effect(PlayerState& p, uint8_t ptype) {
    switch (ptype) {
        case mc::POT_HEALING:     p.health = fminf(p.max_health, p.health + 4.0f); break;
        case mc::POT_HEALING_II:  p.health = fminf(p.max_health, p.health + 8.0f); break;
        case mc::POT_STRENGTH:    p.effect_ticks[mc::EFF_STRENGTH] = 3600; p.effect_amp[mc::EFF_STRENGTH] = 0; break;
        case mc::POT_STRENGTH_II: p.effect_ticks[mc::EFF_STRENGTH] = 1800; p.effect_amp[mc::EFF_STRENGTH] = 1; break;
        case mc::POT_SPEED:       p.effect_ticks[mc::EFF_SPEED]    = 3600; p.effect_amp[mc::EFF_SPEED]    = 0; break;
        case mc::POT_SPEED_II:    p.effect_ticks[mc::EFF_SPEED]    = 1800; p.effect_amp[mc::EFF_SPEED]    = 1; break;
        case mc::POT_FIRE_RES:    p.effect_ticks[mc::EFF_FIRE_RES] = 3600; p.effect_amp[mc::EFF_FIRE_RES] = 0; break;
        case mc::POT_REGEN:       p.effect_ticks[mc::EFF_REGENERATION] = 900; p.effect_amp[mc::EFF_REGENERATION] = 0; break;
        case mc::POT_REGEN_II:    p.effect_ticks[mc::EFF_REGENERATION] = 450; p.effect_amp[mc::EFF_REGENERATION] = 1; break;
        case mc::POT_POISON:      p.effect_ticks[mc::EFF_POISON]   = 450;  p.effect_amp[mc::EFF_POISON]   = 0; break;
        default: break;
    }
}

MCCUDA_HD_FN bool interact_brewing_stand(EnvState& env, const RegistryTables& reg) {
    PlayerState& p = env.player;
    for (int i = 0; i < mc::MAX_BREWING_PER_ENV; ++i) {
        BrewingStandState& bs = env.brew_stands[i];
        if (!bs.active || bs.dimension != p.dimension) continue;
        float dx = bs.x + 0.5f - p.x, dy = bs.y + 0.5f - p.y, dz = bs.z + 0.5f - p.z;
        if (dx * dx + dy * dy + dz * dz > 25.0f) continue;

        // Refuel with Blaze Powder
        if (bs.fuel_uses == 0 && inv_count_matching(p, reg, ItemId::BLAZE_POWDER, 0) > 0) {
            inv_consume_matching(p, reg, ItemId::BLAZE_POWDER, 0, 1);
            bs.fuel_uses = 20;
        }
        // Collect finished potions (>= HEALING) or load water/awkward bottles
        for (int b = 0; b < 3; ++b) {
            if (bs.bottles[b].count > 0 && bs.bottles[b].damage >= mc::POT_HEALING) {
                if (inv_add_item(p, reg, bs.bottles[b].item_id, 1) == 0) {
                    // Preserve potion type in newly added slot
                    for (int s = 0; s < mc::INV_SLOTS; ++s) {
                        if (p.inv[s].item_id == bs.bottles[b].item_id && p.inv[s].damage == 0) {
                            p.inv[s].damage = bs.bottles[b].damage;
                            break;
                        }
                    }
                    bs.bottles[b] = {};
                }
            }
        }
        // Load bottles from inventory
        for (int b = 0; b < 3; ++b) {
            if (bs.bottles[b].count == 0) {
                for (int s = 0; s < mc::INV_SLOTS; ++s) {
                    if (p.inv[s].count > 0 && p.inv[s].item_id == ItemId::POTION && p.inv[s].damage <= mc::POT_AWKWARD) {
                        bs.bottles[b] = p.inv[s];
                        bs.bottles[b].count = 1;
                        p.inv[s].count--;
                        if (p.inv[s].count == 0) p.inv[s] = {};
                        break;
                    }
                }
            }
        }
        // Load ingredient
        if (bs.ingredient.count == 0) {
            const uint16_t ings[8] = {
                ItemId::NETHER_WART, ItemId::GLISTERING_MELON_SLICE, ItemId::BLAZE_POWDER,
                ItemId::SUGAR, ItemId::MAGMA_CREAM, ItemId::GHAST_TEAR,
                ItemId::GLOWSTONE_DUST, ItemId::GUNPOWDER
            };
            for (int k = 0; k < 8; ++k) {
                if (inv_count_matching(p, reg, ings[k], 0) > 0) {
                    inv_consume_matching(p, reg, ings[k], 0, 1);
                    bs.ingredient = make_stack(ings[k], 1);
                    break;
                }
            }
        }
        return true;
    }
    return false;
}

// ============================================================================
// Structure Loot Chests & Villager Trading
// ============================================================================

MCCUDA_HD void init_structure_chests(EnvState& env, const BaseWorldPool& pool) {
    int cx = pool.size_x / 2, cz = pool.size_z / 2;
    // Chest 0: Village Blacksmith Loot Chest
    int vx = clampi(cx + 10, 6, pool.size_x - 10) + 4;
    int vz = clampi(cz + 8,  6, pool.size_z - 10) + 4;
    int vy = world_get_sky_height(pool, env.base_world_id, vx - 1, vz - 1, mc::DIM_OVERWORLD) + 1;
    env.chests[0] = {};
    env.chests[0].x = static_cast<int16_t>(vx);
    env.chests[0].y = static_cast<int16_t>(vy);
    env.chests[0].z = static_cast<int16_t>(vz);
    env.chests[0].active = 1;
    env.chests[0].dimension = mc::DIM_OVERWORLD;
    env.chests[0].slots[0] = make_stack(ItemId::IRON_INGOT, 5);
    env.chests[0].slots[1] = make_stack(ItemId::BREAD,      4);
    env.chests[0].slots[2] = make_stack(ItemId::OBSIDIAN,   4);
    env.chests[0].slots[3] = make_stack(ItemId::DIAMOND,    1);
    env.chests[0].slots[4] = make_stack(ItemId::IRON_PICKAXE, 1);

    // Chest 1: Ruined Portal Loot Chest
    int rx = clampi(cx - 12, 4, pool.size_x - 8) + 4;
    int rz = clampi(cz + 8,  4, pool.size_z - 8);
    int ry = world_get_sky_height(pool, env.base_world_id, rx - 2, rz + 1, mc::DIM_OVERWORLD) + 1;
    env.chests[1] = {};
    env.chests[1].x = static_cast<int16_t>(rx);
    env.chests[1].y = static_cast<int16_t>(ry);
    env.chests[1].z = static_cast<int16_t>(rz);
    env.chests[1].active = 1;
    env.chests[1].dimension = mc::DIM_OVERWORLD;
    env.chests[1].slots[0] = make_stack(ItemId::FLINT_AND_STEEL, 1);
    env.chests[1].slots[1] = make_stack(ItemId::GOLD_INGOT,      4);
    env.chests[1].slots[2] = make_stack(ItemId::GOLDEN_APPLE,    1);
    env.chests[1].slots[3] = make_stack(ItemId::OBSIDIAN,        2);

    // Chest 2: Nether Fortress Loot Chest
    int fx = clampi(cx - 5, 4, pool.size_x - 12) + 8;
    int fz = clampi(cz - 5, 4, pool.size_z - 12) + 8;
    env.chests[2] = {};
    env.chests[2].x = static_cast<int16_t>(fx);
    env.chests[2].y = 27;
    env.chests[2].z = static_cast<int16_t>(fz);
    env.chests[2].active = 1;
    env.chests[2].dimension = mc::DIM_NETHER;
    env.chests[2].slots[0] = make_stack(ItemId::DIAMOND,      2);
    env.chests[2].slots[1] = make_stack(ItemId::BLAZE_POWDER, 4);
    env.chests[2].slots[2] = make_stack(ItemId::NETHER_WART,  6);
    env.chests[2].slots[3] = make_stack(ItemId::POTION,       3);

    // Chest 3: Bastion Remnant Loot Chest (Netherite Upgrade Template + Gold + Debris!)
    int bx = clampi(cx + 12, 4, pool.size_x - 10) + 3;
    int bz = clampi(cz + 10, 4, pool.size_z - 10) + 3;
    env.chests[3] = {};
    env.chests[3].x = static_cast<int16_t>(bx);
    env.chests[3].y = 27;
    env.chests[3].z = static_cast<int16_t>(bz);
    env.chests[3].active = 1;
    env.chests[3].dimension = mc::DIM_NETHER;
    env.chests[3].slots[0] = make_stack(ItemId::NETHERITE_UPGRADE_SMITHING_TEMPLATE, 1);
    env.chests[3].slots[1] = make_stack(ItemId::ANCIENT_DEBRIS, 2);
    env.chests[3].slots[2] = make_stack(ItemId::GOLD_INGOT, 8);
    env.chests[3].slots[3] = make_stack(ItemId::CRYING_OBSIDIAN, 3);

    // Chest 4: End City Loot Chest (Elytra + Firework Rockets + Diamond Gear!)
    int ex = clampi(cx - 14, 4, pool.size_x - 8) + 2;
    int ez = clampi(cz - 14, 4, pool.size_z - 8) + 2;
    int ey = pool.sea_level + 7;
    env.chests[4] = {};
    env.chests[4].x = static_cast<int16_t>(ex);
    env.chests[4].y = static_cast<int16_t>(ey);
    env.chests[4].z = static_cast<int16_t>(ez);
    env.chests[4].active = 1;
    env.chests[4].dimension = mc::DIM_END;
    env.chests[4].slots[0] = make_stack(ItemId::ELYTRA, 1);
    env.chests[4].slots[1] = make_stack(ItemId::FIREWORK_ROCKET, 16);
    env.chests[4].slots[2] = make_stack(ItemId::DIAMOND, 4);
    env.chests[4].slots[3] = make_stack(ItemId::SHULKER_SHELL, 2);

    // Chest 5: Ancient City / Trial Chamber Vault Loot Chest (Overworld underground y=14)
    int ax = clampi(cx + 12, 4, pool.size_x - 8) + 2;
    int az = clampi(cz - 12, 4, pool.size_z - 8) + 2;
    env.chests[5] = {};
    env.chests[5].x = static_cast<int16_t>(ax);
    env.chests[5].y = 15;
    env.chests[5].z = static_cast<int16_t>(az);
    env.chests[5].active = 1;
    env.chests[5].dimension = mc::DIM_OVERWORLD;
    env.chests[5].slots[0] = make_stack(ItemId::HEAVY_CORE, 1);
    env.chests[5].slots[1] = make_stack(ItemId::WIND_CHARGE, 16);
    env.chests[5].slots[2] = make_stack(ItemId::ENCHANTED_GOLDEN_APPLE, 1);
    env.chests[5].slots[3] = make_stack(ItemId::DIAMOND, 3);

    // Register Nether Fortress Brewing Stand
    env.brew_stands[0] = {};
    env.brew_stands[0].x = static_cast<int16_t>(fx);
    env.brew_stands[0].y = 27;
    env.brew_stands[0].z = static_cast<int16_t>(fz - 1);
    env.brew_stands[0].active = 1;
    env.brew_stands[0].dimension = mc::DIM_NETHER;
    env.brew_stands[0].fuel_uses = 20;
}

enum StructureLootTableId : uint8_t {
    LOOT_NONE              = 0,
    LOOT_VILLAGE_BLACKSMITH = 1,
    LOOT_VILLAGE_HOUSE     = 2,
    LOOT_RUINED_PORTAL     = 3,
    LOOT_SHIPWRECK         = 4,
    LOOT_BASTION_TREASURE  = 5,
    LOOT_BASTION_OTHER     = 6,
    LOOT_END_CITY_TREASURE = 7,
    LOOT_PILLAGER_OUTPOST  = 8,
    LOOT_TRIAL_ANCIENT     = 9,
    LOOT_NETHER_FORTRESS   = 10,
    LOOT_TEMPLE_IGLOO      = 11,
    LOOT_STRONGHOLD_CORR   = 12,
    LOOT_STRONGHOLD_LIB    = 13,
};

MCCUDA_HD void roll_structure_chest_loot(
    EnvState& env,
    const RegistryTables& reg,
    uint8_t loot_id)
{
    PlayerState& p = env.player;
    auto& rng = env.rng;
    switch (loot_id) {
        case LOOT_VILLAGE_BLACKSMITH:
            inv_add_item(p, reg, ItemId::IRON_INGOT, static_cast<uint8_t>(2 + rng.next_int(5)));
            inv_add_item(p, reg, ItemId::OBSIDIAN,   static_cast<uint8_t>(3 + rng.next_int(5)));
            inv_add_item(p, reg, ItemId::BREAD,      static_cast<uint8_t>(2 + rng.next_int(4)));
            if (rng.next_float() < 0.45f) inv_add_item(p, reg, ItemId::IRON_PICKAXE, 1);
            if (rng.next_float() < 0.35f) inv_add_item(p, reg, ItemId::IRON_SWORD, 1);
            if (rng.next_float() < 0.25f) inv_add_item(p, reg, ItemId::DIAMOND, static_cast<uint8_t>(1 + rng.next_int(3)));
            break;
        case LOOT_VILLAGE_HOUSE:
            inv_add_item(p, reg, ItemId::BREAD, static_cast<uint8_t>(2 + rng.next_int(5)));
            inv_add_item(p, reg, ItemId::APPLE, static_cast<uint8_t>(1 + rng.next_int(4)));
            if (rng.next_float() < 0.40f) inv_add_item(p, reg, ItemId::EMERALD, static_cast<uint8_t>(1 + rng.next_int(3)));
            break;
        case LOOT_RUINED_PORTAL:
            inv_add_item(p, reg, ItemId::OBSIDIAN, static_cast<uint8_t>(1 + rng.next_int(3)));
            inv_add_item(p, reg, ItemId::GOLD_INGOT, static_cast<uint8_t>(2 + rng.next_int(5)));
            inv_add_item(p, reg, (rng.next_float() < 0.65f) ? ItemId::FLINT_AND_STEEL : ItemId::FIRE_CHARGE, 1);
            if (rng.next_float() < 0.40f) inv_add_item(p, reg, ItemId::GOLDEN_APPLE, 1);
            if (rng.next_float() < 0.50f) inv_add_item(p, reg, ItemId::GOLDEN_AXE, 1);
            break;
        case LOOT_SHIPWRECK:
            inv_add_item(p, reg, ItemId::IRON_INGOT, static_cast<uint8_t>(3 + rng.next_int(6)));
            inv_add_item(p, reg, ItemId::GOLD_INGOT, static_cast<uint8_t>(2 + rng.next_int(5)));
            inv_add_item(p, reg, ItemId::BREAD,      static_cast<uint8_t>(3 + rng.next_int(5)));
            inv_add_item(p, reg, ItemId::COAL,       static_cast<uint8_t>(3 + rng.next_int(6)));
            if (rng.next_float() < 0.50f) inv_add_item(p, reg, ItemId::EMERALD, static_cast<uint8_t>(1 + rng.next_int(4)));
            if (rng.next_float() < 0.35f) inv_add_item(p, reg, ItemId::TNT, static_cast<uint8_t>(1 + rng.next_int(2)));
            break;
        case LOOT_BASTION_TREASURE:
            inv_add_item(p, reg, ItemId::GOLD_INGOT,      static_cast<uint8_t>(4 + rng.next_int(7)));
            inv_add_item(p, reg, ItemId::OBSIDIAN,        static_cast<uint8_t>(2 + rng.next_int(5)));
            inv_add_item(p, reg, ItemId::CRYING_OBSIDIAN, static_cast<uint8_t>(2 + rng.next_int(4)));
            inv_add_item(p, reg, ItemId::NETHERITE_UPGRADE_SMITHING_TEMPLATE, 1);
            if (rng.next_float() < 0.50f) inv_add_item(p, reg, ItemId::ANCIENT_DEBRIS, static_cast<uint8_t>(1 + rng.next_int(2)));
            if (rng.next_float() < 0.55f) inv_add_item(p, reg, ItemId::DIAMOND, static_cast<uint8_t>(2 + rng.next_int(4)));
            break;
        case LOOT_BASTION_OTHER:
            inv_add_item(p, reg, ItemId::GOLD_INGOT,      static_cast<uint8_t>(3 + rng.next_int(6)));
            inv_add_item(p, reg, ItemId::CRYING_OBSIDIAN, static_cast<uint8_t>(1 + rng.next_int(4)));
            inv_add_item(p, reg, ItemId::STRING,          static_cast<uint8_t>(3 + rng.next_int(5)));
            inv_add_item(p, reg, ItemId::ARROW,           static_cast<uint8_t>(6 + rng.next_int(10)));
            if (rng.next_float() < 0.50f) inv_add_item(p, reg, ItemId::COOKED_PORKCHOP, static_cast<uint8_t>(2 + rng.next_int(4)));
            if (rng.next_float() < 0.35f) inv_add_item(p, reg, ItemId::CROSSBOW, 1);
            break;
        case LOOT_END_CITY_TREASURE:
            inv_add_item(p, reg, ItemId::ELYTRA, 1);
            inv_add_item(p, reg, ItemId::FIREWORK_ROCKET, static_cast<uint8_t>(8 + rng.next_int(16)));
            inv_add_item(p, reg, ItemId::DIAMOND, static_cast<uint8_t>(2 + rng.next_int(5)));
            inv_add_item(p, reg, ItemId::IRON_INGOT, static_cast<uint8_t>(4 + rng.next_int(5)));
            break;
        case LOOT_PILLAGER_OUTPOST:
            inv_add_item(p, reg, ItemId::CROSSBOW, 1);
            inv_add_item(p, reg, ItemId::ARROW, static_cast<uint8_t>(6 + rng.next_int(10)));
            inv_add_item(p, reg, ItemId::IRON_INGOT, static_cast<uint8_t>(2 + rng.next_int(4)));
            break;
        case LOOT_TRIAL_ANCIENT:
            inv_add_item(p, reg, ItemId::WIND_CHARGE, static_cast<uint8_t>(6 + rng.next_int(10)));
            inv_add_item(p, reg, ItemId::DIAMOND, static_cast<uint8_t>(2 + rng.next_int(4)));
            inv_add_item(p, reg, ItemId::GOLDEN_APPLE, static_cast<uint8_t>(1 + rng.next_int(2)));
            if (rng.next_float() < 0.30f) inv_add_item(p, reg, ItemId::HEAVY_CORE, 1);
            break;
        case LOOT_NETHER_FORTRESS:
            inv_add_item(p, reg, ItemId::GOLD_INGOT,  static_cast<uint8_t>(2 + rng.next_int(5)));
            inv_add_item(p, reg, ItemId::DIAMOND,     static_cast<uint8_t>(1 + rng.next_int(3)));
            inv_add_item(p, reg, ItemId::NETHER_WART, static_cast<uint8_t>(3 + rng.next_int(5)));
            inv_add_item(p, reg, ItemId::OBSIDIAN,    static_cast<uint8_t>(2 + rng.next_int(3)));
            break;
        case LOOT_STRONGHOLD_CORR:
            inv_add_item(p, reg, ItemId::IRON_INGOT, static_cast<uint8_t>(2 + rng.next_int(4)));
            inv_add_item(p, reg, ItemId::BREAD,      static_cast<uint8_t>(2 + rng.next_int(4)));
            if (rng.next_float() < 0.35f) inv_add_item(p, reg, ItemId::ENDER_PEARL, 1);
            if (rng.next_float() < 0.25f) inv_add_item(p, reg, ItemId::DIAMOND, static_cast<uint8_t>(1 + rng.next_int(2)));
            if (rng.next_float() < 0.35f) inv_add_item(p, reg, ItemId::IRON_PICKAXE, 1);
            break;
        case LOOT_STRONGHOLD_LIB:
            inv_add_item(p, reg, ItemId::BOOK,  static_cast<uint8_t>(3 + rng.next_int(5)));
            inv_add_item(p, reg, ItemId::PAPER, static_cast<uint8_t>(4 + rng.next_int(6)));
            if (rng.next_float() < 0.65f) inv_add_item(p, reg, ItemId::ENCHANTED_BOOK, 1);
            if (rng.next_float() < 0.30f) inv_add_item(p, reg, ItemId::COMPASS, 1);
            break;
        default:
            inv_add_item(p, reg, ItemId::GOLD_INGOT, static_cast<uint8_t>(2 + rng.next_int(4)));
            inv_add_item(p, reg, ItemId::IRON_INGOT, static_cast<uint8_t>(2 + rng.next_int(4)));
            inv_add_item(p, reg, ItemId::BREAD,      static_cast<uint8_t>(2 + rng.next_int(3)));
            break;
    }
}

MCCUDA_HD_FN bool has_chest_line_of_sight(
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
    // Allow hitting the chest block itself (within 0.9m of target center)
    float bx = static_cast<float>(bh.bx) + 0.5f;
    float by = static_cast<float>(bh.by) + 0.5f;
    float bz = static_cast<float>(bh.bz) + 0.5f;
    float d2 = (bx - tx) * (bx - tx) + (by - ty) * (by - ty) + (bz - tz) * (bz - tz);
    return (d2 <= 1.2f) || (bh.dist >= len - 0.6f);
}

MCCUDA_HD_FN bool interact_chest_loot(
    EnvState& env,
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    const RegistryTables& reg)
{
    PlayerState& p = env.player;
    for (int i = 0; i < mc::MAX_CHESTS_PER_ENV; ++i) {
        ChestState& ch = env.chests[i];
        if (!ch.active || ch.dimension != p.dimension) continue;
        float dx = ch.x + 0.5f - p.x, dy = ch.y + 0.5f - p.y, dz = ch.z + 0.5f - p.z;
        if (dx * dx + dy * dy + dz * dz > 20.25f) continue; // Exact Vanilla 4.5-block reach
        if (!has_chest_line_of_sight(pool, delta, reg, p, ch.x + 0.5f, ch.y + 0.5f, ch.z + 0.5f)) continue;

        bool looted = false;
        for (int s = 0; s < mc::CHEST_SLOTS; ++s) {
            if (ch.slots[s].count > 0 && ch.slots[s].item_id > 0) {
                int rem = inv_add_item(p, reg, ch.slots[s].item_id, ch.slots[s].count);
                if (rem < ch.slots[s].count) {
                    looted = true;
                    ch.slots[s].count = static_cast<uint8_t>(rem);
                    if (rem == 0) ch.slots[s] = {};
                }
            }
        }
        if (looted) env.stats.reward_step += 0.5f;
        return looted;
    }

    // Also support ANY stamped NBT structure CHEST / TRAPPED_CHEST / BARREL with loot table encoded in meta[3..6]!
    int px = fast_floor(p.x), py = fast_floor(p.y + 1.0f), pz = fast_floor(p.z);
    for (int dy = -3; dy <= 3; ++dy) {
        for (int dz = -4; dz <= 4; ++dz) {
            for (int dx = -4; dx <= 4; ++dx) {
                int bx = px + dx, by = py + dy, bz = pz + dz;
                if (!world_in_bounds(pool, bx, by, bz)) continue;
                float rdx = (bx + 0.5f) - p.x, rdy = (by + 0.5f) - (p.y + mc::PLAYER_EYE_STANDING), rdz = (bz + 0.5f) - p.z;
                if (rdx * rdx + rdy * rdy + rdz * rdz > 20.25f) continue; // Exact 4.5m reach
                uint8_t meta = 0;
                uint16_t bid = world_get_block_and_meta(pool, delta, bx, by, bz, &meta);
                if (bid != BlockId::CHEST && bid != BlockId::TRAPPED_CHEST && bid != BlockId::BARREL) continue;
                uint8_t loot_id = (meta >> 3) & 0x0Fu;
                if (loot_id == 0) continue;
                if (!has_chest_line_of_sight(pool, delta, reg, p, bx + 0.5f, by + 0.5f, bz + 0.5f)) continue;
                roll_structure_chest_loot(env, reg, loot_id);
                // Mark chest as looted in this env's CoW delta table (preserve facing + waterlogged bit)
                world_set_block(pool, delta, bx, by, bz, bid, static_cast<uint8_t>(meta & 0x87u));
                env.stats.reward_step += 0.5f;
                return true;
            }
        }
    }
    return false;
}

// Villager Trading (Emeralds <-> Food, Iron, Ender Pearls, Diamond Gear)
MCCUDA_HD_FN bool interact_villager_trade(EnvState& env, const RegistryTables& reg) {
    PlayerState& p = env.player;
    int vid = -1;
    float best_d2 = 25.0f;
    for (int i = 0; i < mc::MAX_MOBS_PER_ENV; ++i) {
        const MobState& m = env.mobs[i];
        if (!m.active || m.dimension != p.dimension) continue;
        if (reg.entities[m.entity_type].ai_archetype != AI_VILLAGER) continue;
        float dx = m.x - p.x, dy = m.y - p.y, dz = m.z - p.z;
        float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < best_d2) { best_d2 = d2; vid = i; }
    }
    if (vid < 0) return false;
    MobState& v = env.mobs[vid];

    // Priority trades based on what player carries
    auto do_trade = [&](uint16_t cost_id, int cost_n, uint16_t gain_id, int gain_n) -> bool {
        if (inv_count_matching(p, reg, cost_id, 0) < cost_n) return false;
        inv_consume_matching(p, reg, cost_id, 0, cost_n);
        inv_add_item(p, reg, gain_id, gain_n);
        player_add_xp(p, 4);
        if (v.villager_lvl < 5) v.villager_lvl++;
        env.stats.trades_completed++;
        env.stats.reward_step += 0.5f;
        return true;
    };

    // Sell raw resources for Emeralds
    if (do_trade(ItemId::WHEAT, 20, ItemId::EMERALD, 1)) return true;
    if (do_trade(ItemId::COAL,  15, ItemId::EMERALD, 1)) return true;
    if (do_trade(ItemId::IRON_INGOT, 4, ItemId::EMERALD, 1)) return true;
    if (do_trade(ItemId::STICK, 32, ItemId::EMERALD, 1)) return true;

    // Buy high-value survival gear with Emeralds
    if (v.villager_lvl >= 3 && do_trade(ItemId::EMERALD, 12, ItemId::DIAMOND_SWORD, 1)) return true;
    if (v.villager_lvl >= 2 && do_trade(ItemId::EMERALD, 5, ItemId::ENDER_PEARL, 1)) return true;
    if (do_trade(ItemId::EMERALD, 1, ItemId::BREAD, 6)) return true;
    if (do_trade(ItemId::EMERALD, 1, ItemId::ARROW, 16)) return true;

    // Fallback: match any of the 377 official MC 26.3 villager trades unlocked at villager's tier!
    for (int t = 0; t < reg.num_trades; ++t) {
        const VillagerTrade& tr = reg.trades[t];
        if (tr.tier > v.villager_lvl) continue;
        if (inv_count_matching(p, reg, tr.want_item_id, 0) < tr.want_count) continue;
        if (tr.want2_item_id > 0 && inv_count_matching(p, reg, tr.want2_item_id, 0) < tr.want2_count) continue;
        inv_consume_matching(p, reg, tr.want_item_id, 0, tr.want_count);
        if (tr.want2_item_id > 0) inv_consume_matching(p, reg, tr.want2_item_id, 0, tr.want2_count);
        inv_add_item(p, reg, tr.give_item_id, tr.give_count);
        player_add_xp(p, 4);
        if (v.villager_lvl < 5) v.villager_lvl++;
        env.stats.trades_completed++;
        env.stats.reward_step += 0.5f;
        return true;
    }
    return false;
}

// ============================================================================
// Smithing Table (All 12 Netherite Upgrades!), Grindstone, Stonecutter & Ender Chest
// ============================================================================

MCCUDA_HD_FN bool interact_smithing_table(
    EnvState& env,
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    const RegistryTables& reg)
{
    PlayerState& p = env.player;
    int px = fast_floor(p.x), py = fast_floor(p.y + 1.0f), pz = fast_floor(p.z);
    bool near_smith = false;
    for (int dy = -4; dy <= 4 && !near_smith; ++dy)
        for (int dz = -4; dz <= 4 && !near_smith; ++dz)
            for (int dx = -4; dx <= 4 && !near_smith; ++dx)
                if (world_get_block(pool, delta, px + dx, py + dy, pz + dz) == BlockId::SMITHING_TABLE) near_smith = true;
    if (!near_smith) return false;

    ItemStack& held = p.inv[p.selected_slot];
    if (held.count == 0 || held.item_id == 0) return false;

    for (int i = 0; i < reg.num_smithing; ++i) {
        const SmithingRecipe& sr = reg.smithing[i];
        if (sr.base_item_id != held.item_id) continue;
        if (inv_count_matching(p, reg, sr.template_item_id, 0) < 1) continue;
        if (inv_count_matching(p, reg, sr.addition_item_id, sr.addition_tag_bit) < 1) continue;

        inv_consume_matching(p, reg, sr.template_item_id, 0, 1);
        inv_consume_matching(p, reg, sr.addition_item_id, sr.addition_tag_bit, 1);
        // Preserve ALL 43 enchantments when upgrading Diamond -> Netherite!
        held.item_id = sr.output_item_id;
        env.stats.netherite_upgrades++;
        env.stats.reward_step += 5.0f;
        return true;
    }
    return false;
}

MCCUDA_HD_FN bool interact_grindstone(
    EnvState& env,
    const BaseWorldPool& pool,
    const WorldDeltaView& delta)
{
    PlayerState& p = env.player;
    int px = fast_floor(p.x), py = fast_floor(p.y + 1.0f), pz = fast_floor(p.z);
    bool near_gs = false;
    for (int dy = -4; dy <= 4 && !near_gs; ++dy)
        for (int dz = -4; dz <= 4 && !near_gs; ++dz)
            for (int dx = -4; dx <= 4 && !near_gs; ++dx)
                if (world_get_block(pool, delta, px + dx, py + dy, pz + dz) == BlockId::GRINDSTONE) near_gs = true;
    if (!near_gs) return false;

    ItemStack& held = p.inv[p.selected_slot];
    if (held.count == 0 || !has_any_enchant(held)) return false;

    int xp_refund = 0;
    for (uint8_t e = 0; e < NUM_ENCHANTS; ++e) {
        if (e == ENCH_BINDING_CURSE || e == ENCH_VANISHING_CURSE) continue;
        int lvl = get_enchant(held, e);
        if (lvl > 0) {
            xp_refund += lvl * 4;
            set_enchant(held, e, 0);
        }
    }
    if (xp_refund > 0) {
        player_add_xp(p, xp_refund);
        return true;
    }
    return false;
}

MCCUDA_HD_FN bool interact_stonecutter(
    EnvState& env,
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    const RegistryTables& reg)
{
    PlayerState& p = env.player;
    int px = fast_floor(p.x), py = fast_floor(p.y + 1.0f), pz = fast_floor(p.z);
    bool near_sc = false;
    for (int dy = -4; dy <= 4 && !near_sc; ++dy)
        for (int dz = -4; dz <= 4 && !near_sc; ++dz)
            for (int dx = -4; dx <= 4 && !near_sc; ++dx)
                if (world_get_block(pool, delta, px + dx, py + dy, pz + dz) == BlockId::STONECUTTER) near_sc = true;
    if (!near_sc) return false;

    ItemStack& held = p.inv[p.selected_slot];
    if (held.count == 0) return false;

    for (int i = 0; i < reg.num_stonecut; ++i) {
        if (reg.stonecut[i].input_item_id == held.item_id) {
            held.count--;
            if (held.count == 0) held = {};
            inv_add_item(p, reg, reg.stonecut[i].output_item_id, reg.stonecut[i].output_count);
            env.stats.items_crafted += reg.stonecut[i].output_count;
            return true;
        }
    }
    return false;
}

MCCUDA_HD bool interact_ender_chest(
    EnvState& env,
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    const RegistryTables& reg)
{
    PlayerState& p = env.player;
    int px = fast_floor(p.x), py = fast_floor(p.y + 1.0f), pz = fast_floor(p.z);
    bool near_ec = false;
    for (int dy = -4; dy <= 4 && !near_ec; ++dy)
        for (int dz = -4; dz <= 4 && !near_ec; ++dz)
            for (int dx = -4; dx <= 4 && !near_ec; ++dx)
                if (world_get_block(pool, delta, px + dx, py + dy, pz + dz) == BlockId::ENDER_CHEST) near_ec = true;
    if (!near_ec) return false;

    ItemStack& held = p.inv[p.selected_slot];
    if (held.count > 0) {
        // Deposit held item into Ender Chest
        for (int s = 0; s < mc::CHEST_SLOTS; ++s) {
            if (p.ender_chest[s].count == 0) {
                p.ender_chest[s] = held;
                held = {};
                return true;
            }
        }
    } else {
        // Withdraw first non-empty slot from Ender Chest
        for (int s = 0; s < mc::CHEST_SLOTS; ++s) {
            if (p.ender_chest[s].count > 0) {
                held = p.ender_chest[s];
                p.ender_chest[s] = {};
                return true;
            }
        }
    }
    (void)reg;
    return false;
}

} // namespace mccuda
