#pragma once

#include <cstdint>

namespace mccuda {

// ============================================================================
// Tool Types, Tiers & Block Behavior Classes (Minecraft 26.3)
// ============================================================================

enum ToolType : uint8_t {
    TOOL_NONE    = 0,
    TOOL_PICKAXE = 1,
    TOOL_AXE     = 2,
    TOOL_SHOVEL  = 3,
    TOOL_HOE     = 4,
    TOOL_SWORD   = 5,
    TOOL_SHEARS  = 6,
};

enum ToolTier : uint8_t {
    TIER_HAND      = 0,
    TIER_WOOD      = 1,
    TIER_GOLD      = 1, // Same harvest level as wood, faster speed
    TIER_STONE     = 2,
    TIER_IRON      = 3,
    TIER_DIAMOND   = 4,
    TIER_NETHERITE = 5,
};

enum ShapeClass : uint8_t {
    SHAPE_EMPTY      = 0,
    SHAPE_FULL       = 1,
    SHAPE_SLAB       = 2,
    SHAPE_STAIR      = 3,
    SHAPE_FENCE      = 4, // 1.5 block collision height
    SHAPE_CARPET     = 5,
    SHAPE_FLUID      = 6,
    SHAPE_CLIMBABLE  = 7,
    SHAPE_COBWEB     = 8,
    SHAPE_CACTUS     = 9,
    SHAPE_DOOR       = 10,
    SHAPE_CUSTOM_BOX = 11,
};

enum BlockBehavior : uint8_t {
    BEHAVIOR_NONE           = 0,
    BEHAVIOR_WATER          = 1,
    BEHAVIOR_LAVA           = 2,
    BEHAVIOR_FALLING        = 3,  // Sand, Gravel, Concrete Powder, Anvil
    BEHAVIOR_FIRE           = 4,
    BEHAVIOR_CACTUS         = 5,
    BEHAVIOR_MAGMA          = 6,
    BEHAVIOR_SLIME          = 7,  // Bounces & negates fall damage
    BEHAVIOR_HONEY          = 8,  // 0.2x fall damage, wall slide
    BEHAVIOR_HAY            = 9,  // 0.2x fall damage
    BEHAVIOR_COBWEB         = 10, // Stuck speed multiplier (0.25, 0.05, 0.25)
    BEHAVIOR_TNT            = 11,
    BEHAVIOR_CRAFTING_TABLE = 12,
    BEHAVIOR_FURNACE        = 13,
    BEHAVIOR_CHEST          = 14,
    BEHAVIOR_BED            = 15, // 0.5x fall damage + bounce
    BEHAVIOR_NETHER_PORTAL  = 16,
    BEHAVIOR_END_PORTAL     = 17,
    BEHAVIOR_CROP           = 18,
    BEHAVIOR_DOOR           = 19,
    BEHAVIOR_TRAPDOOR       = 20,
    BEHAVIOR_SWEET_BERRY    = 21,
    BEHAVIOR_POWDER_SNOW    = 22,
    BEHAVIOR_CAMPFIRE       = 23,
    BEHAVIOR_SOUL_SAND      = 24,
    BEHAVIOR_ICE            = 25,
    BEHAVIOR_LADDER         = 26,
    BEHAVIOR_SCAFFOLDING    = 27,
    BEHAVIOR_SAPLING        = 28,
    BEHAVIOR_REDSTONE_WIRE  = 29,
    BEHAVIOR_REDSTONE_TORCH = 30,
    BEHAVIOR_LEVER_BUTTON   = 31,
};

// Block property bitflags
constexpr uint32_t BF_AIR            = 1u << 0;
constexpr uint32_t BF_SOLID          = 1u << 1;
constexpr uint32_t BF_LIQUID         = 1u << 2;
constexpr uint32_t BF_REPLACEABLE    = 1u << 3;
constexpr uint32_t BF_FLAMMABLE      = 1u << 4;
constexpr uint32_t BF_HAS_COLLISION  = 1u << 5;
constexpr uint32_t BF_FULL_CUBE      = 1u << 6;
constexpr uint32_t BF_REQ_TOOL       = 1u << 7;
constexpr uint32_t BF_CLIMBABLE      = 1u << 8;
constexpr uint32_t BF_LOG            = 1u << 9;
constexpr uint32_t BF_PLANKS         = 1u << 10;
constexpr uint32_t BF_LEAVES         = 1u << 11;
constexpr uint32_t BF_ORE            = 1u << 12;
constexpr uint32_t BF_INTERACTABLE   = 1u << 13;
constexpr uint32_t BF_SKY_BLOCKING   = 1u << 14;
constexpr uint32_t BF_INDESTRUCTIBLE = 1u << 15;

// Item property bitflags
constexpr uint32_t IF_FOOD            = 1u << 0;
constexpr uint32_t IF_ALWAYS_EAT      = 1u << 1;
constexpr uint32_t IF_BLOCK           = 1u << 2;
constexpr uint32_t IF_WEAPON          = 1u << 3;
constexpr uint32_t IF_ARMOR           = 1u << 4;
constexpr uint32_t IF_BUCKET_EMPTY    = 1u << 5;
constexpr uint32_t IF_BUCKET_WATER    = 1u << 6;
constexpr uint32_t IF_BUCKET_LAVA     = 1u << 7;
constexpr uint32_t IF_BOW             = 1u << 8;
constexpr uint32_t IF_CROSSBOW        = 1u << 9;
constexpr uint32_t IF_SHIELD          = 1u << 10;
constexpr uint32_t IF_ENDER_PEARL     = 1u << 11;
constexpr uint32_t IF_WIND_CHARGE     = 1u << 12;
constexpr uint32_t IF_FLINT_AND_STEEL = 1u << 13;
constexpr uint32_t IF_MACE            = 1u << 14;
constexpr uint32_t IF_TOTEM           = 1u << 15;
constexpr uint32_t IF_ELYTRA          = 1u << 16;
constexpr uint32_t IF_POTION          = 1u << 17;
constexpr uint32_t IF_FUEL            = 1u << 18;
constexpr uint32_t IF_ARROW           = 1u << 19;

// Common item tag bitmask (64-bit) for GPU crafting & smelting recipes
constexpr uint64_t ITAG_PLANKS                = 1ULL << 0;
constexpr uint64_t ITAG_LOGS                  = 1ULL << 1;
constexpr uint64_t ITAG_STONE_TOOL_MATERIALS  = 1ULL << 2;
constexpr uint64_t ITAG_STONE_CRAFTING        = 1ULL << 3;
constexpr uint64_t ITAG_COALS                 = 1ULL << 4;
constexpr uint64_t ITAG_WOOL                  = 1ULL << 5;
constexpr uint64_t ITAG_WOODEN_SLABS          = 1ULL << 6;
constexpr uint64_t ITAG_SAND                  = 1ULL << 7;
constexpr uint64_t ITAG_SMELTS_TO_GLASS       = 1ULL << 8;
constexpr uint64_t ITAG_ARROWS                = 1ULL << 9;
constexpr uint64_t ITAG_FISHES                = 1ULL << 10;
constexpr uint64_t ITAG_OAK_LOGS              = 1ULL << 11;
constexpr uint64_t ITAG_SPRUCE_LOGS           = 1ULL << 12;
constexpr uint64_t ITAG_BIRCH_LOGS            = 1ULL << 13;
constexpr uint64_t ITAG_JUNGLE_LOGS           = 1ULL << 14;
constexpr uint64_t ITAG_ACACIA_LOGS           = 1ULL << 15;
constexpr uint64_t ITAG_DARK_OAK_LOGS         = 1ULL << 16;
constexpr uint64_t ITAG_MANGROVE_LOGS         = 1ULL << 17;
constexpr uint64_t ITAG_CHERRY_LOGS           = 1ULL << 18;
constexpr uint64_t ITAG_PALE_OAK_LOGS         = 1ULL << 19;
constexpr uint64_t ITAG_CRIMSON_STEMS         = 1ULL << 20;
constexpr uint64_t ITAG_WARPED_STEMS          = 1ULL << 21;
constexpr uint64_t ITAG_LEAVES                = 1ULL << 22;
constexpr uint64_t ITAG_DIRT                  = 1ULL << 23;
constexpr uint64_t ITAG_TERRACOTTA            = 1ULL << 24;
constexpr uint64_t ITAG_FLOWERS               = 1ULL << 25;
constexpr uint64_t ITAG_SAPLINGS              = 1ULL << 26;
constexpr uint64_t ITAG_MEAT                  = 1ULL << 27;
constexpr uint64_t ITAG_BUTTONS               = 1ULL << 28;
constexpr uint64_t ITAG_RAILS                 = 1ULL << 29;
constexpr uint64_t ITAG_BAMBOO_BLOCKS         = 1ULL << 30;
constexpr uint64_t ITAG_IRON_TOOL_MATERIALS   = 1ULL << 31;
constexpr uint64_t ITAG_WOODEN_TOOL_MATERIALS = 1ULL << 32;
constexpr uint64_t ITAG_GOLD_TOOL_MATERIALS   = 1ULL << 33;
constexpr uint64_t ITAG_DIAMOND_TOOL_MATERIALS= 1ULL << 34;
constexpr uint64_t ITAG_COPPER_TOOL_MATERIALS = 1ULL << 35;
constexpr uint64_t ITAG_SOUL_FIRE_BASE_BLOCKS   = 1ULL << 36;
constexpr uint64_t ITAG_METAL_NUGGETS           = 1ULL << 37;
constexpr uint64_t ITAG_EGGS                    = 1ULL << 38;
constexpr uint64_t ITAG_NETHERITE_TOOL_MATS     = 1ULL << 39;

// All 43 Official Minecraft 26.3 Enchantment IDs (3 bits each inside uint64_t ench[3])
enum EnchId : uint8_t {
    ENCH_AQUA_AFFINITY         = 0,
    ENCH_BANE_OF_ARTHROPODS    = 1,
    ENCH_BINDING_CURSE         = 2,
    ENCH_BLAST_PROTECTION      = 3,
    ENCH_BREACH                = 4,
    ENCH_CHANNELING            = 5,
    ENCH_DENSITY               = 6,
    ENCH_DEPTH_STRIDER         = 7,
    ENCH_EFFICIENCY            = 8,
    ENCH_FEATHER_FALLING       = 9,
    ENCH_FIRE_ASPECT           = 10,
    ENCH_FIRE_PROTECTION       = 11,
    ENCH_FLAME                 = 12,
    ENCH_FORTUNE               = 13,
    ENCH_FROST_WALKER          = 14,
    ENCH_IMPALING              = 15,
    ENCH_INFINITY              = 16,
    ENCH_KNOCKBACK             = 17,
    ENCH_LOOTING               = 18,
    ENCH_LOYALTY               = 19,
    ENCH_LUCK_OF_THE_SEA       = 20,
    ENCH_LUNGE                 = 21,
    ENCH_LURE                  = 22,
    ENCH_MENDING               = 23,
    ENCH_MULTISHOT             = 24,
    ENCH_PIERCING              = 25,
    ENCH_POWER                 = 26,
    ENCH_PROJECTILE_PROTECTION = 27,
    ENCH_PROTECTION            = 28,
    ENCH_PUNCH                 = 29,
    ENCH_QUICK_CHARGE          = 30,
    ENCH_RESPIRATION           = 31,
    ENCH_RIPTIDE               = 32,
    ENCH_SHARPNESS             = 33,
    ENCH_SILK_TOUCH            = 34,
    ENCH_SMITE                 = 35,
    ENCH_SOUL_SPEED            = 36,
    ENCH_SWEEPING_EDGE         = 37,
    ENCH_SWIFT_SNEAK           = 38,
    ENCH_THORNS                = 39,
    ENCH_UNBREAKING            = 40,
    ENCH_VANISHING_CURSE       = 41,
    ENCH_WIND_BURST            = 42,
    NUM_ENCHANTS               = 43,
};

enum EquipSlot : uint8_t {
    EQUIP_NONE    = 0,
    EQUIP_HEAD    = 1,
    EQUIP_CHEST   = 2,
    EQUIP_LEGS    = 3,
    EQUIP_FEET    = 4,
    EQUIP_OFFHAND = 5,
};

enum MobCategory : uint8_t {
    CAT_MONSTER  = 0,
    CAT_CREATURE = 1,
    CAT_AMBIENT  = 2,
    CAT_WATER    = 3,
    CAT_MISC     = 4,
};

enum AIArchetype : uint8_t {
    AI_NONE          = 0,
    AI_PASSIVE       = 1,  // Cow, Pig, Sheep, Chicken, Horse, Rabbit, etc.
    AI_MELEE_HOSTILE = 2,  // Zombie, Husk, Drowned, Wither Skeleton, Vindicator, Piglin Brute
    AI_SPIDER        = 3,  // Spider, Cave Spider (wall climbing, pounce, neutral in day)
    AI_RANGED_BOW    = 4,  // Skeleton, Stray, Bogged, Pillager, Piglin
    AI_CREEPER       = 5,  // Creeper (fuse swell 30 ticks, cancel >7 blocks, explode radius 3.0)
    AI_ENDERMAN      = 6,  // Enderman (gaze aggro, water damage, random teleport)
    AI_BLAZE         = 7,  // Blaze (hovering, burst fireballs)
    AI_GHAST         = 8,  // Ghast (flying, large explosive fireballs)
    AI_AQUATIC       = 9,  // Cod, Salmon, Squid, Dolphin, Guardian
    AI_FLYING        = 10, // Bat, Phantom, Bee, Vex, Allay
    AI_NEUTRAL_MELEE = 11, // Wolf, Zombified Piglin, Polar Bear, Goat, Panda, Iron Golem
    AI_SLIME         = 12, // Slime, Magma Cube (hopping melee)
    AI_ENDER_DRAGON  = 13, // Ender Dragon (circle, perch, strafe, breath)
    AI_WITHER        = 14, // Wither (flying 3-head skull barrage)
    AI_WARDEN        = 15, // Warden (high HP, heavy melee + sonic boom)
    AI_VILLAGER      = 16, // Villager, Wandering Trader
    AI_BREEZE        = 17, // Breeze (wind charge leaping ranged)
    AI_WITCH         = 18, // Witch (ranged potions + self-heal)
};

constexpr uint32_t EF_LIVING           = 1u << 0;
constexpr uint32_t EF_FIRE_IMMUNE      = 1u << 1;
constexpr uint32_t EF_UNDEAD           = 1u << 2;
constexpr uint32_t EF_ARTHROPOD        = 1u << 3;
constexpr uint32_t EF_AQUATIC          = 1u << 4;
constexpr uint32_t EF_FLYING           = 1u << 5;
constexpr uint32_t EF_BOSS             = 1u << 6;
constexpr uint32_t EF_HOSTILE          = 1u << 7;
constexpr uint32_t EF_PASSIVE          = 1u << 8;
constexpr uint32_t EF_BURNS_IN_DAY     = 1u << 9;
constexpr uint32_t EF_CAN_CLIMB        = 1u << 10;
constexpr uint32_t EF_WATER_SENSITIVE  = 1u << 11;

// ============================================================================
// POD Registry Structures (Cache-Aligned for GPU L1/L2)
// ============================================================================

// Official Minecraft 26.3 Damage Type tag bitflags (extracted from data/minecraft/tags/damage_type/)
constexpr uint32_t DTF_BYPASSES_ARMOR      = 1u << 0;
constexpr uint32_t DTF_BYPASSES_SHIELD     = 1u << 1;
constexpr uint32_t DTF_BYPASSES_ENCHANTS   = 1u << 2;
constexpr uint32_t DTF_BYPASSES_INVULN     = 1u << 3;
constexpr uint32_t DTF_BYPASSES_RESISTANCE = 1u << 4;
constexpr uint32_t DTF_BYPASSES_COOLDOWN   = 1u << 5;
constexpr uint32_t DTF_IS_FIRE             = 1u << 6;
constexpr uint32_t DTF_IS_EXPLOSION        = 1u << 7;
constexpr uint32_t DTF_IS_FALL             = 1u << 8;
constexpr uint32_t DTF_IS_PROJECTILE       = 1u << 9;
constexpr uint32_t DTF_IS_DROWNING         = 1u << 10;
constexpr uint32_t DTF_IS_FREEZING         = 1u << 11;
constexpr uint32_t DTF_IS_LIGHTNING        = 1u << 12;
constexpr uint32_t DTF_NO_KNOCKBACK        = 1u << 13;
constexpr uint32_t DTF_DAMAGES_HELMET      = 1u << 14;
constexpr uint32_t DTF_WITCH_RESISTANT     = 1u << 15;

struct DamageTypeProps {
    float    exhaustion;
    uint32_t flags;
};

struct BiomeProps {
    float    temperature;
    float    downfall;
    uint16_t passive_mob_id;
    uint16_t hostile_mob_id;
    uint8_t  has_precipitation;
    uint8_t  is_nether;
    uint8_t  is_end;
    uint8_t  _pad;
};

struct BlockProps {
    float    hardness;
    float    blast_resistance;
    float    friction;
    float    speed_factor;
    float    jump_factor;
    float    bb_min_x, bb_min_y, bb_min_z;
    float    bb_max_x, bb_max_y, bb_max_z;
    uint32_t flags;
    uint16_t drop_item_id;
    uint16_t drop2_item_id;
    uint16_t block_item_id;
    uint8_t  drop_min;
    uint8_t  drop_max;
    uint8_t  drop2_chance_pct; // 0..100% secondary drop (e.g. Gravel->10% Flint, Leaves->5% Sapling)
    uint8_t  tool_type;
    uint8_t  min_tier;
    uint8_t  shape_class;
    uint8_t  behavior_class;
    uint8_t  _pad;
};

struct ItemProps {
    float    attack_damage;
    float    attack_speed;
    float    armor;
    float    armor_toughness;
    float    kb_resistance;
    float    tool_speed;
    float    food_saturation;
    uint32_t flags;
    uint32_t _pad_flags;
    uint64_t tag_mask;
    uint16_t place_block_id; // 0xFFFF if none
    uint16_t max_damage;
    uint16_t fuel_ticks;
    uint8_t  max_stack;
    uint8_t  tool_type;
    uint8_t  tool_tier;
    uint8_t  equip_slot;
    uint8_t  food_nutrition;
    uint8_t  _pad;
};

struct EntityProps {
    float    width;
    float    height;
    float    eye_height;
    float    max_hp;
    float    move_speed;
    float    attack_damage;
    float    follow_range;
    float    armor;
    float    kb_resistance;
    float    fly_speed;
    float    jump_strength;
    float    gravity;
    float    step_height;
    float    safe_fall;
    uint32_t flags;
    uint16_t drop_item_id;
    uint16_t drop2_item_id;
    uint16_t xp_drop;
    uint8_t  drop_min;
    uint8_t  drop_max;
    uint8_t  drop2_chance_pct;
    uint8_t  category;
    uint8_t  ai_archetype;
    uint8_t  _pad;
};

// Compact GPU Crafting Recipe (up to 4 distinct ingredient slots covers >99% of MC recipes)
struct RecipeIngredient {
    uint16_t item_id;   // 0xFFFF means match by tag_bit instead
    uint8_t  tag_bit;   // 0..31 into ItemProps::tag_mask
    uint8_t  count;     // Required item count
};

struct CraftingRecipe {
    RecipeIngredient ing[4];
    uint16_t output_item_id;
    uint8_t  output_count;
    uint8_t  num_ingredients;
    uint8_t  needs_table; // 0 = 2x2 player grid OK, 1 = 3x3 crafting table required
    uint8_t  _pad[3];
};

struct SmeltingRecipe {
    uint16_t input_item_id; // 0xFFFF means match by tag_bit
    uint16_t output_item_id;
    uint16_t cook_time;     // Default 200 ticks
    uint8_t  input_tag_bit;
    uint8_t  _pad;
    float    experience;
};

struct SmithingRecipe {
    uint16_t template_item_id;
    uint16_t base_item_id;
    uint16_t addition_item_id; // 0xFFFF means match by addition_tag_bit
    uint16_t output_item_id;
    uint8_t  addition_tag_bit;
    uint8_t  _pad[3];
};

struct StonecutRecipe {
    uint16_t input_item_id;
    uint16_t output_item_id;
    uint8_t  output_count;
    uint8_t  _pad[3];
};

struct VillagerTrade {
    uint16_t want_item_id;
    uint16_t want2_item_id; // 0 if unused
    uint16_t give_item_id;
    uint8_t  want_count;
    uint8_t  want2_count;
    uint8_t  give_count;
    uint8_t  max_uses;
    uint8_t  tier;          // 1..5
    uint8_t  _pad;
};

struct RegistryTables {
    const BlockProps*      blocks;
    const ItemProps*       items;
    const EntityProps*     entities;
    const CraftingRecipe*  recipes;
    const SmeltingRecipe*  smelting;
    const SmithingRecipe*  smithing;
    const StonecutRecipe*  stonecut;
    const VillagerTrade*   trades;
    const DamageTypeProps* damage_types;
    const BiomeProps*      biomes;
    int32_t num_blocks;
    int32_t num_items;
    int32_t num_entities;
    int32_t num_recipes;
    int32_t num_smelting;
    int32_t num_smithing;
    int32_t num_stonecut;
    int32_t num_trades;
    int32_t num_damage_types;
    int32_t num_biomes;
};

// Host registry accessors (defined in generated_registries.cpp)
RegistryTables get_host_registries();

} // namespace mccuda
