import json
import os
import re
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
GEN_INC = ROOT / "include" / "mccuda" / "generated"
SRC_DIR = ROOT / "src"
MC_JAR = Path(os.environ.get("APPDATA", "")) / ".minecraft" / "versions" / "26.3" / "26.3.jar"
DUMP_JSON = TOOLS / "mc263_dump.json"


def sanitize_ident(name: str) -> str:
    s = name.replace("minecraft:", "").upper()
    s = re.sub(r"[^A-Z0-9_]", "_", s)
    if s[0].isdigit():
        s = "_" + s
    return s


def load_tags(zf: zipfile.ZipFile, kind: str) -> dict[str, set[str]]:
    prefix = f"data/minecraft/tags/{kind}/"
    raw = {}
    for n in zf.namelist():
        if n.startswith(prefix) and n.endswith(".json"):
            tag_name = "minecraft:" + n[len(prefix):-5]
            try:
                obj = json.loads(zf.read(n).decode("utf-8"))
                vals = []
                for v in obj.get("values", []):
                    if isinstance(v, str):
                        vals.append(v)
                    elif isinstance(v, dict) and "id" in v:
                        vals.append(v["id"])
                raw[tag_name] = vals
            except Exception:
                pass

    resolved = {}

    def resolve(tag: str, seen=None) -> set[str]:
        if tag in resolved:
            return resolved[tag]
        if seen is None:
            seen = set()
        if tag in seen:
            return set()
        seen.add(tag)
        out = set()
        for entry in raw.get(tag, []):
            if entry.startswith("#"):
                out |= resolve(entry[1:], seen)
            else:
                out.add(entry)
        resolved[tag] = out
        return out

    for t in list(raw.keys()):
        resolve(t)
    return resolved


def parse_loot_table_drop(obj: dict, item_name_to_id: dict[str, int]):
    """Extract primary non-silk-touch survival drop item and min/max count."""
    pools = obj.get("pools", [])
    if not pools:
        return 0, 0, 0

    def extract_entry(entry):
        etype = entry.get("type", "")
        if etype == "minecraft:alternatives":
            children = entry.get("children", [])
            # Prefer last non-silk-touch child
            for ch in reversed(children):
                cond = ch.get("condition") or ch.get("conditions")
                cstr = json.dumps(cond) if cond else ""
                if "silk_touch" in cstr:
                    continue
                res = extract_entry(ch)
                if res[0] != 0 or res[1] > 0:
                    return res
            if children:
                return extract_entry(children[-1])
        elif etype == "minecraft:item":
            name = entry.get("name", "")
            iid = item_name_to_id.get(name, 0)
            dmin, dmax = 1, 1
            mods = entry.get("functions") or entry.get("modifier") or []
            if isinstance(mods, dict):
                mods = [mods]
            for fn in mods:
                if not isinstance(fn, dict):
                    continue
                if fn.get("function") == "minecraft:set_count":
                    cnt = fn.get("count")
                    if isinstance(cnt, (int, float)):
                        dmin = dmax = max(1, int(cnt))
                    elif isinstance(cnt, dict):
                        dmin = max(0, int(cnt.get("min", 1)))
                        dmax = max(dmin, int(cnt.get("max", dmin)))
            return iid, dmin, dmax
        return 0, 0, 0

    for pool in pools:
        for entry in pool.get("entries", []):
            res = extract_entry(entry)
            if res[0] != 0:
                return res
    return 0, 0, 0


def classify_block(b, block_tags):
    name = b["name"]
    cls = b["class"]
    short = name.replace("minecraft:", "")

    # Shape class
    if b["air"]:
        shape = "SHAPE_EMPTY"
    elif b["liquid"]:
        shape = "SHAPE_FLUID"
    elif "Web" in cls or short == "cobweb":
        shape = "SHAPE_COBWEB"
    elif "Cactus" in cls:
        shape = "SHAPE_CACTUS"
    elif "Fence" in cls or "Wall" in cls:
        shape = "SHAPE_FENCE"
    elif "Slab" in cls:
        shape = "SHAPE_SLAB"
    elif "Stair" in cls:
        shape = "SHAPE_STAIR"
    elif "Carpet" in cls or "SnowLayer" in cls:
        shape = "SHAPE_CARPET"
    elif "Door" in cls:
        shape = "SHAPE_DOOR"
    elif name in block_tags.get("minecraft:climbable", set()):
        shape = "SHAPE_CLIMBABLE"
    elif not b["hasCollision"]:
        shape = "SHAPE_EMPTY"
    elif b["fullCube"]:
        shape = "SHAPE_FULL"
    else:
        shape = "SHAPE_CUSTOM_BOX"

    # Behavior class
    beh = "BEHAVIOR_NONE"
    if short == "water":
        beh = "BEHAVIOR_WATER"
    elif short == "lava":
        beh = "BEHAVIOR_LAVA"
    elif "Falling" in cls or "Sand" in cls or short in ("sand", "red_sand", "gravel") or "concrete_powder" in short:
        beh = "BEHAVIOR_FALLING"
    elif short in ("fire", "soul_fire"):
        beh = "BEHAVIOR_FIRE"
    elif short == "cactus":
        beh = "BEHAVIOR_CACTUS"
    elif short == "magma_block":
        beh = "BEHAVIOR_MAGMA"
    elif short == "slime_block":
        beh = "BEHAVIOR_SLIME"
    elif short == "honey_block":
        beh = "BEHAVIOR_HONEY"
    elif short == "hay_block":
        beh = "BEHAVIOR_HAY"
    elif short == "cobweb":
        beh = "BEHAVIOR_COBWEB"
    elif short == "tnt":
        beh = "BEHAVIOR_TNT"
    elif short == "crafting_table":
        beh = "BEHAVIOR_CRAFTING_TABLE"
    elif short in ("furnace", "blast_furnace", "smoker"):
        beh = "BEHAVIOR_FURNACE"
    elif short in ("chest", "trapped_chest", "barrel", "ender_chest"):
        beh = "BEHAVIOR_CHEST"
    elif short.endswith("_bed"):
        beh = "BEHAVIOR_BED"
    elif short == "nether_portal":
        beh = "BEHAVIOR_NETHER_PORTAL"
    elif short == "end_portal":
        beh = "BEHAVIOR_END_PORTAL"
    elif "Crop" in cls or short in ("wheat", "carrots", "potatoes", "beetroots"):
        beh = "BEHAVIOR_CROP"
    elif "TrapDoor" in cls:
        beh = "BEHAVIOR_TRAPDOOR"
    elif "Door" in cls:
        beh = "BEHAVIOR_DOOR"
    elif short == "sweet_berry_bush":
        beh = "BEHAVIOR_SWEET_BERRY"
    elif short == "powder_snow":
        beh = "BEHAVIOR_POWDER_SNOW"
    elif short in ("campfire", "soul_campfire"):
        beh = "BEHAVIOR_CAMPFIRE"
    elif short == "soul_sand":
        beh = "BEHAVIOR_SOUL_SAND"
    elif short in ("ice", "packed_ice", "blue_ice", "frosted_ice"):
        beh = "BEHAVIOR_ICE"
    elif short == "ladder":
        beh = "BEHAVIOR_LADDER"
    elif short == "scaffolding":
        beh = "BEHAVIOR_SCAFFOLDING"
    elif short.endswith("_sapling"):
        beh = "BEHAVIOR_SAPLING"
    elif short == "redstone_wire":
        beh = "BEHAVIOR_REDSTONE_WIRE"
    elif short in ("redstone_torch", "redstone_wall_torch"):
        beh = "BEHAVIOR_REDSTONE_TORCH"
    elif short == "lever" or short.endswith("_button"):
        beh = "BEHAVIOR_LEVER_BUTTON"

    # Tool & min tier
    tool = "TOOL_NONE"
    if name in block_tags.get("minecraft:mineable/pickaxe", set()):
        tool = "TOOL_PICKAXE"
    elif name in block_tags.get("minecraft:mineable/axe", set()):
        tool = "TOOL_AXE"
    elif name in block_tags.get("minecraft:mineable/shovel", set()):
        tool = "TOOL_SHOVEL"
    elif name in block_tags.get("minecraft:mineable/hoe", set()):
        tool = "TOOL_HOE"
    elif short == "cobweb" or "leaves" in short:
        tool = "TOOL_SHEARS"

    tier = "TIER_HAND"
    if name in block_tags.get("minecraft:needs_diamond_tool", set()):
        tier = "TIER_DIAMOND"
    elif name in block_tags.get("minecraft:needs_iron_tool", set()):
        tier = "TIER_IRON"
    elif name in block_tags.get("minecraft:needs_stone_tool", set()):
        tier = "TIER_STONE"
    elif b["reqTool"]:
        tier = "TIER_WOOD"

    flags = []
    if b["air"]: flags.append("BF_AIR")
    if b["solid"]: flags.append("BF_SOLID")
    if b["liquid"]: flags.append("BF_LIQUID")
    if b["replaceable"]: flags.append("BF_REPLACEABLE")
    if b["flammable"]: flags.append("BF_FLAMMABLE")
    if b["hasCollision"]: flags.append("BF_HAS_COLLISION")
    if b["fullCube"]: flags.append("BF_FULL_CUBE")
    if b["reqTool"]: flags.append("BF_REQ_TOOL")
    if name in block_tags.get("minecraft:climbable", set()): flags.append("BF_CLIMBABLE")
    if name in block_tags.get("minecraft:logs", set()): flags.append("BF_LOG")
    if name in block_tags.get("minecraft:planks", set()): flags.append("BF_PLANKS")
    if name in block_tags.get("minecraft:leaves", set()): flags.append("BF_LEAVES")
    if "_ore" in short or short == "ancient_debris": flags.append("BF_ORE")
    if beh in ("BEHAVIOR_CRAFTING_TABLE", "BEHAVIOR_FURNACE", "BEHAVIOR_CHEST", "BEHAVIOR_BED", "BEHAVIOR_DOOR", "BEHAVIOR_TRAPDOOR", "BEHAVIOR_LEVER_BUTTON"):
        flags.append("BF_INTERACTABLE")
    if b["fullCube"] and "glass" not in short and "leaves" not in short and short != "ice":
        flags.append("BF_SKY_BLOCKING")
    if b["hardness"] < 0.0:
        flags.append("BF_INDESTRUCTIBLE")

    return shape, beh, tool, tier, (" | ".join(flags) if flags else "0")


ITEM_TAG_MAP = [
    ("minecraft:planks", "ITAG_PLANKS", 0),
    ("minecraft:logs", "ITAG_LOGS", 1),
    ("minecraft:stone_tool_materials", "ITAG_STONE_TOOL_MATERIALS", 2),
    ("minecraft:stone_crafting_materials", "ITAG_STONE_CRAFTING", 3),
    ("minecraft:coals", "ITAG_COALS", 4),
    ("minecraft:wool", "ITAG_WOOL", 5),
    ("minecraft:wooden_slabs", "ITAG_WOODEN_SLABS", 6),
    ("minecraft:sand", "ITAG_SAND", 7),
    ("minecraft:smelts_to_glass", "ITAG_SMELTS_TO_GLASS", 8),
    ("minecraft:arrows", "ITAG_ARROWS", 9),
    ("minecraft:fishes", "ITAG_FISHES", 10),
    ("minecraft:oak_logs", "ITAG_OAK_LOGS", 11),
    ("minecraft:spruce_logs", "ITAG_SPRUCE_LOGS", 12),
    ("minecraft:birch_logs", "ITAG_BIRCH_LOGS", 13),
    ("minecraft:jungle_logs", "ITAG_JUNGLE_LOGS", 14),
    ("minecraft:acacia_logs", "ITAG_ACACIA_LOGS", 15),
    ("minecraft:dark_oak_logs", "ITAG_DARK_OAK_LOGS", 16),
    ("minecraft:mangrove_logs", "ITAG_MANGROVE_LOGS", 17),
    ("minecraft:cherry_logs", "ITAG_CHERRY_LOGS", 18),
    ("minecraft:pale_oak_logs", "ITAG_PALE_OAK_LOGS", 19),
    ("minecraft:crimson_stems", "ITAG_CRIMSON_STEMS", 20),
    ("minecraft:warped_stems", "ITAG_WARPED_STEMS", 21),
    ("minecraft:leaves", "ITAG_LEAVES", 22),
    ("minecraft:dirt", "ITAG_DIRT", 23),
    ("minecraft:terracotta", "ITAG_TERRACOTTA", 24),
    ("minecraft:flowers", "ITAG_FLOWERS", 25),
    ("minecraft:saplings", "ITAG_SAPLINGS", 26),
    ("minecraft:meat", "ITAG_MEAT", 27),
    ("minecraft:buttons", "ITAG_BUTTONS", 28),
    ("minecraft:rails", "ITAG_RAILS", 29),
    ("minecraft:bamboo_blocks", "ITAG_BAMBOO_BLOCKS", 30),
    ("minecraft:iron_tool_materials", "ITAG_IRON_TOOL_MATERIALS", 31),
    ("minecraft:wooden_tool_materials", "ITAG_WOODEN_TOOL_MATERIALS", 32),
    ("minecraft:gold_tool_materials", "ITAG_GOLD_TOOL_MATERIALS", 33),
    ("minecraft:diamond_tool_materials", "ITAG_DIAMOND_TOOL_MATERIALS", 34),
    ("minecraft:copper_tool_materials", "ITAG_COPPER_TOOL_MATERIALS", 35),
    ("minecraft:soul_fire_base_blocks", "ITAG_SOUL_FIRE_BASE_BLOCKS", 36),
    ("minecraft:metal_nuggets", "ITAG_METAL_NUGGETS", 37),
    ("minecraft:eggs", "ITAG_EGGS", 38),
    ("minecraft:netherite_tool_materials", "ITAG_NETHERITE_TOOL_MATS", 39),
]
TAG_TO_BIT = {t: bit for t, _, bit in ITEM_TAG_MAP}


def classify_item(it, item_tags):
    name = it["name"]
    short = name.replace("minecraft:", "")

    tool_type = "TOOL_NONE"
    if short.endswith("_pickaxe"): tool_type = "TOOL_PICKAXE"
    elif short.endswith("_axe"): tool_type = "TOOL_AXE"
    elif short.endswith("_shovel"): tool_type = "TOOL_SHOVEL"
    elif short.endswith("_hoe"): tool_type = "TOOL_HOE"
    elif short.endswith("_sword"): tool_type = "TOOL_SWORD"
    elif short == "shears": tool_type = "TOOL_SHEARS"

    tool_tier = "TIER_HAND"
    if short.startswith("wooden_"): tool_tier = "TIER_WOOD"
    elif short.startswith("golden_"): tool_tier = "TIER_GOLD"
    elif short.startswith("stone_"): tool_tier = "TIER_STONE"
    elif short.startswith("iron_") or short.startswith("copper_"): tool_tier = "TIER_IRON"
    elif short.startswith("diamond_"): tool_tier = "TIER_DIAMOND"
    elif short.startswith("netherite_"): tool_tier = "TIER_NETHERITE"

    eq_map = {
        "head": "EQUIP_HEAD",
        "chest": "EQUIP_CHEST",
        "legs": "EQUIP_LEGS",
        "feet": "EQUIP_FEET",
        "offhand": "EQUIP_OFFHAND",
    }
    eq = eq_map.get(it["equipSlot"], "EQUIP_NONE")

    fuel = 0
    if short == "lava_bucket": fuel = 20000
    elif short == "coal_block": fuel = 16000
    elif short == "dried_kelp_block": fuel = 4000
    elif short == "blaze_rod": fuel = 2400
    elif short in ("coal", "charcoal"): fuel = 1600
    elif name in item_tags.get("minecraft:logs", set()) or name in item_tags.get("minecraft:planks", set()): fuel = 300
    elif short in ("crafting_table", "chest", "barrel", "bookshelf"): fuel = 300
    elif short == "stick" or name in item_tags.get("minecraft:saplings", set()) or name in item_tags.get("minecraft:wool", set()): fuel = 100
    elif short == "bamboo": fuel = 50

    flags = []
    if it["foodNut"] > 0: flags.append("IF_FOOD")
    if it["alwaysEat"]: flags.append("IF_ALWAYS_EAT")
    if it["placeBlockId"] >= 0: flags.append("IF_BLOCK")
    if it["atkDmg"] > 0.0: flags.append("IF_WEAPON")
    if it["armor"] > 0.0: flags.append("IF_ARMOR")
    if short == "bucket": flags.append("IF_BUCKET_EMPTY")
    if short == "water_bucket": flags.append("IF_BUCKET_WATER")
    if short == "lava_bucket": flags.append("IF_BUCKET_LAVA")
    if short == "bow": flags.append("IF_BOW")
    if short == "crossbow": flags.append("IF_CROSSBOW")
    if short == "shield": flags.append("IF_SHIELD")
    if short == "ender_pearl": flags.append("IF_ENDER_PEARL")
    if short == "wind_charge": flags.append("IF_WIND_CHARGE")
    if short == "flint_and_steel": flags.append("IF_FLINT_AND_STEEL")
    if short == "mace": flags.append("IF_MACE")
    if short == "totem_of_undying": flags.append("IF_TOTEM")
    if short == "elytra": flags.append("IF_ELYTRA")
    if "potion" in short: flags.append("IF_POTION")
    if fuel > 0: flags.append("IF_FUEL")
    if name in item_tags.get("minecraft:arrows", set()): flags.append("IF_ARROW")

    tmask = []
    for tname, cname, _ in ITEM_TAG_MAP:
        if name in item_tags.get(tname, set()):
            tmask.append(cname)

    return tool_type, tool_tier, eq, fuel, (" | ".join(flags) if flags else "0"), (" | ".join(tmask) if tmask else "0")


def classify_entity(e, item_name_to_id):
    name = e["name"]
    short = name.replace("minecraft:", "")
    cat_map = {
        "monster": "CAT_MONSTER",
        "creature": "CAT_CREATURE",
        "ambient": "CAT_AMBIENT",
        "water_creature": "CAT_WATER",
        "water_ambient": "CAT_WATER",
        "underground_water_creature": "CAT_WATER",
        "axolotls": "CAT_WATER",
    }
    cat = cat_map.get(e["category"], "CAT_MISC")

    ai = "AI_NONE"
    flags = []
    if e["living"]: flags.append("EF_LIVING")
    if e["fireImmune"]: flags.append("EF_FIRE_IMMUNE")

    undead = {"zombie", "zombie_villager", "husk", "drowned", "skeleton", "stray", "bogged", "wither_skeleton", "phantom", "zombified_piglin", "zoglin", "wither", "skeleton_horse", "zombie_horse", "parched", "camel_husk"}
    arthropod = {"spider", "cave_spider", "silverfish", "endermite", "bee"}
    burns_day = {"zombie", "zombie_villager", "skeleton", "stray", "bogged", "phantom", "drowned"}
    water_sens = {"enderman", "blaze", "strider", "snow_golem"}

    if short in undead: flags.append("EF_UNDEAD")
    if short in arthropod: flags.append("EF_ARTHROPOD")
    if short in burns_day: flags.append("EF_BURNS_IN_DAY")
    if short in water_sens: flags.append("EF_WATER_SENSITIVE")
    if short in ("spider", "cave_spider"): flags.append("EF_CAN_CLIMB")

    if not e["living"] or short == "player" or short == "armor_stand":
        ai = "AI_NONE"
    elif short == "ender_dragon":
        ai = "AI_ENDER_DRAGON"; flags += ["EF_BOSS", "EF_FLYING", "EF_HOSTILE"]
    elif short == "wither":
        ai = "AI_WITHER"; flags += ["EF_BOSS", "EF_FLYING", "EF_HOSTILE"]
    elif short == "warden":
        ai = "AI_WARDEN"; flags += ["EF_BOSS", "EF_HOSTILE"]
    elif short == "creeper":
        ai = "AI_CREEPER"; flags.append("EF_HOSTILE")
    elif short == "enderman":
        ai = "AI_ENDERMAN"; flags.append("EF_HOSTILE")
    elif short in ("spider", "cave_spider"):
        ai = "AI_SPIDER"; flags.append("EF_HOSTILE")
    elif short in ("skeleton", "stray", "bogged", "pillager", "parched"):
        ai = "AI_RANGED_BOW"; flags.append("EF_HOSTILE")
    elif short == "blaze":
        ai = "AI_BLAZE"; flags += ["EF_HOSTILE", "EF_FLYING"]
    elif short == "ghast":
        ai = "AI_GHAST"; flags += ["EF_HOSTILE", "EF_FLYING"]
    elif short == "breeze":
        ai = "AI_BREEZE"; flags.append("EF_HOSTILE")
    elif short == "witch":
        ai = "AI_WITCH"; flags.append("EF_HOSTILE")
    elif short in ("slime", "magma_cube"):
        ai = "AI_SLIME"; flags.append("EF_HOSTILE")
    elif short in ("villager", "wandering_trader"):
        ai = "AI_VILLAGER"; flags.append("EF_PASSIVE")
    elif short in ("wolf", "zombified_piglin", "iron_golem", "polar_bear", "panda", "goat", "llama", "trader_llama", "piglin", "dolphin", "bee"):
        ai = "AI_NEUTRAL_MELEE"
    elif cat == "CAT_WATER" or short in ("guardian", "elder_guardian", "drowned", "squid", "glow_squid", "turtle", "axolotl", "nautilus"):
        ai = "AI_AQUATIC"; flags.append("EF_AQUATIC")
        if short in ("guardian", "elder_guardian", "drowned"):
            flags.append("EF_HOSTILE")
    elif short in ("bat", "phantom", "vex", "allay", "parrot", "happy_ghast"):
        ai = "AI_FLYING"; flags.append("EF_FLYING")
        if short in ("phantom", "vex"):
            flags.append("EF_HOSTILE")
    elif cat == "CAT_MONSTER":
        ai = "AI_MELEE_HOSTILE"; flags.append("EF_HOSTILE")
    else:
        ai = "AI_PASSIVE"; flags.append("EF_PASSIVE")

    # Representative survival drops & XP
    drop_table = {
        "cow": ("minecraft:beef", 1, 3, 2),
        "mooshroom": ("minecraft:beef", 1, 3, 2),
        "pig": ("minecraft:porkchop", 1, 3, 2),
        "sheep": ("minecraft:mutton", 1, 2, 2),
        "chicken": ("minecraft:chicken", 1, 1, 2),
        "rabbit": ("minecraft:rabbit", 0, 1, 2),
        "cod": ("minecraft:cod", 1, 1, 1),
        "salmon": ("minecraft:salmon", 1, 1, 1),
        "squid": ("minecraft:ink_sac", 1, 3, 2),
        "zombie": ("minecraft:rotten_flesh", 0, 2, 5),
        "husk": ("minecraft:rotten_flesh", 0, 2, 5),
        "drowned": ("minecraft:rotten_flesh", 0, 2, 5),
        "skeleton": ("minecraft:bone", 0, 2, 5),
        "stray": ("minecraft:arrow", 0, 2, 5),
        "creeper": ("minecraft:gunpowder", 0, 2, 5),
        "spider": ("minecraft:string", 0, 2, 5),
        "cave_spider": ("minecraft:string", 0, 2, 5),
        "enderman": ("minecraft:ender_pearl", 0, 1, 5),
        "blaze": ("minecraft:blaze_rod", 0, 1, 10),
        "ghast": ("minecraft:ghast_tear", 0, 1, 5),
        "slime": ("minecraft:slime_ball", 0, 2, 2),
        "magma_cube": ("minecraft:magma_cream", 0, 1, 2),
        "wither_skeleton": ("minecraft:coal", 0, 1, 5),
        "iron_golem": ("minecraft:iron_ingot", 3, 5, 0),
        "breeze": ("minecraft:breeze_rod", 1, 2, 10),
        "witch": ("minecraft:redstone", 1, 2, 5),
        "ender_dragon": ("minecraft:dragon_egg", 1, 1, 500),
        "wither": ("minecraft:nether_star", 1, 1, 50),
        "warden": ("minecraft:sculk_catalyst", 1, 1, 5),
    }
    if short in drop_table:
        dn, dmin, dmax, xp = drop_table[short]
        did = item_name_to_id.get(dn, 0)
    else:
        did, dmin, dmax, xp = 0, 0, 0, (5 if "EF_HOSTILE" in flags else 1 if "EF_PASSIVE" in flags else 0)

    return cat, ai, did, dmin, dmax, xp, (" | ".join(sorted(set(flags))) if flags else "0")


def parse_ingredient(val, item_name_to_id):
    """Return (item_id_or_0xFFFF, tag_bit) or None."""
    if isinstance(val, list):
        val = val[0] if val else None
    if isinstance(val, dict):
        val = val.get("item") or ("#" + val["tag"] if "tag" in val else None)
    if not isinstance(val, str):
        return None
    if val.startswith("#"):
        tname = val[1:]
        if tname in TAG_TO_BIT:
            return (0xFFFF, TAG_TO_BIT[tname])
        return None
    if val in item_name_to_id:
        return (item_name_to_id[val], 0)
    return None


def main():
    dump = json.loads(DUMP_JSON.read_text(encoding="utf-8"))
    blocks = dump["blocks"]
    items = dump["items"]
    entities = dump["entities"]

    item_name_to_id = {it["name"]: it["id"] for it in items}

    with zipfile.ZipFile(MC_JAR, "r") as zf:
        block_tags = load_tags(zf, "block")
        item_tags = load_tags(zf, "item")
        dmg_tags = load_tags(zf, "damage_type")
        ent_name_to_id = {e["name"]: e["id"] for e in entities}

        # Parse ALL 52 official MC 26.3 Damage Types
        damage_types = []
        dt_tag_bits = [
            ("minecraft:bypasses_armor", "DTF_BYPASSES_ARMOR"),
            ("minecraft:bypasses_shield", "DTF_BYPASSES_SHIELD"),
            ("minecraft:bypasses_enchantments", "DTF_BYPASSES_ENCHANTS"),
            ("minecraft:bypasses_invulnerability", "DTF_BYPASSES_INVULN"),
            ("minecraft:bypasses_resistance", "DTF_BYPASSES_RESISTANCE"),
            ("minecraft:bypasses_cooldown", "DTF_BYPASSES_COOLDOWN"),
            ("minecraft:is_fire", "DTF_IS_FIRE"),
            ("minecraft:is_explosion", "DTF_IS_EXPLOSION"),
            ("minecraft:is_fall", "DTF_IS_FALL"),
            ("minecraft:is_projectile", "DTF_IS_PROJECTILE"),
            ("minecraft:is_drowning", "DTF_IS_DROWNING"),
            ("minecraft:is_freezing", "DTF_IS_FREEZING"),
            ("minecraft:is_lightning", "DTF_IS_LIGHTNING"),
            ("minecraft:no_knockback", "DTF_NO_KNOCKBACK"),
            ("minecraft:damages_helmet", "DTF_DAMAGES_HELMET"),
            ("minecraft:witch_resistant_to", "DTF_WITCH_RESISTANT"),
        ]
        for n in sorted(zf.namelist()):
            if not n.startswith("data/minecraft/damage_type/") or not n.endswith(".json"):
                continue
            dt_short = n[len("data/minecraft/damage_type/"):-5]
            dt_full = "minecraft:" + dt_short
            obj = json.loads(zf.read(n).decode("utf-8"))
            exh = float(obj.get("exhaustion", 0.0))
            fl = [cname for tname, cname in dt_tag_bits if dt_full in dmg_tags.get(tname, set())]
            damage_types.append((dt_short, exh, " | ".join(fl) if fl else "0"))

        # Parse ALL 68 official MC 26.3 Biomes
        biomes_list = []
        for n in sorted(zf.namelist()):
            if not n.startswith("data/minecraft/worldgen/biome/") or not n.endswith(".json"):
                continue
            b_short = n[len("data/minecraft/worldgen/biome/"):-5]
            obj = json.loads(zf.read(n).decode("utf-8"))
            temp = float(obj.get("temperature", 0.5))
            downfall = float(obj.get("downfall", 0.5))
            precip = 1 if obj.get("has_precipitation", True) else 0
            is_nether = 1 if any(k in b_short for k in ("nether", "soul_sand", "crimson", "warped", "basalt")) else 0
            is_end = 1 if "end" in b_short else 0
            spawns = obj.get("attributes", {}).get("minecraft:gameplay/natural_mob_spawns", {}).get("argument", {}).get("spawns_by_category", {})
            pmob = ent_name_to_id.get(spawns.get("creature", [{}])[0].get("type", ""), ent_name_to_id.get("minecraft:cow", 0)) if spawns.get("creature") else 0
            hmob = ent_name_to_id.get(spawns.get("monster", [{}])[0].get("type", ""), ent_name_to_id.get("minecraft:zombie", 0)) if spawns.get("monster") else 0
            biomes_list.append((b_short, temp, downfall, pmob, hmob, precip, is_nether, is_end))

        # Parse block loot tables
        block_drops = {}
        for b in blocks:
            short = b["name"].replace("minecraft:", "")
            lt_path = f"data/minecraft/loot_table/blocks/{short}.json"
            if lt_path in zf.namelist():
                try:
                    obj = json.loads(zf.read(lt_path).decode("utf-8"))
                    did, dmin, dmax = parse_loot_table_drop(obj, item_name_to_id)
                    block_drops[b["id"]] = (did, dmin, dmax)
                except Exception:
                    pass

        # Parse entity loot tables from 26.3.jar (all 109 entity loot tables!)
        entity_drops = {}
        for e in entities:
            short = e["name"].replace("minecraft:", "")
            elt_path = f"data/minecraft/loot_table/entities/{short}.json"
            if elt_path in zf.namelist():
                try:
                    obj = json.loads(zf.read(elt_path).decode("utf-8"))
                    did, dmin, dmax = parse_loot_table_drop(obj, item_name_to_id)
                    if did > 0:
                        entity_drops[e["id"]] = (did, max(0, dmin), max(1, dmax))
                except Exception:
                    pass

        # Parse crafting, smelting, smithing & stonecutting recipes
        crafting_recipes = []
        smelting_recipes = []
        smithing_recipes = []
        stonecut_recipes = []
        seen_craft = set()
        seen_smelt = set()
        seen_smith = set()
        seen_stone = set()

        for n in sorted(zf.namelist()):
            if not n.startswith("data/minecraft/recipe/") or not n.endswith(".json"):
                continue
            try:
                r = json.loads(zf.read(n).decode("utf-8"))
            except Exception:
                continue
            rtype = r.get("type", "")
            res = r.get("result", {})
            if isinstance(res, str):
                out_name, out_cnt = res, 1
            elif isinstance(res, dict):
                out_name = res.get("id", "")
                out_cnt = int(res.get("count", 1))
            else:
                continue
            out_id = item_name_to_id.get(out_name)
            if out_id is None:
                continue

            if rtype == "minecraft:crafting_shaped":
                pat = r.get("pattern", [])
                key = r.get("key", {})
                h = len(pat)
                w = max((len(row) for row in pat), default=0)
                needs_table = 1 if (h > 2 or w > 2) else 0
                counts = Counter()
                ok = True
                for row in pat:
                    for ch in row:
                        if ch == " ":
                            continue
                        if ch not in key:
                            ok = False; break
                        parsed = parse_ingredient(key[ch], item_name_to_id)
                        if parsed is None:
                            ok = False; break
                        counts[parsed] += 1
                    if not ok:
                        break
                if ok and 1 <= len(counts) <= 4:
                    ings = sorted(counts.items())
                    sig = (out_id, out_cnt, needs_table, tuple(ings))
                    if sig not in seen_craft:
                        seen_craft.add(sig)
                        crafting_recipes.append((ings, out_id, out_cnt, needs_table))

            elif rtype == "minecraft:crafting_shapeless":
                ing_list = r.get("ingredients", [])
                needs_table = 1 if len(ing_list) > 4 else 0
                counts = Counter()
                ok = True
                for ing in ing_list:
                    parsed = parse_ingredient(ing, item_name_to_id)
                    if parsed is None:
                        ok = False; break
                    counts[parsed] += 1
                if ok and 1 <= len(counts) <= 4:
                    ings = sorted(counts.items())
                    sig = (out_id, out_cnt, needs_table, tuple(ings))
                    if sig not in seen_craft:
                        seen_craft.add(sig)
                        crafting_recipes.append((ings, out_id, out_cnt, needs_table))

            elif rtype in ("minecraft:smelting", "minecraft:blasting", "minecraft:smoking", "minecraft:campfire_cooking"):
                parsed = parse_ingredient(r.get("ingredient"), item_name_to_id)
                if parsed is not None:
                    cook = int(r.get("cookingtime", 200))
                    xp = float(r.get("experience", 0.0))
                    sig = (parsed[0], parsed[1], out_id)
                    if sig not in seen_smelt:
                        seen_smelt.add(sig)
                        smelting_recipes.append((parsed[0], parsed[1], out_id, cook, xp))

            elif rtype == "minecraft:smithing_transform":
                pt = parse_ingredient(r.get("template"), item_name_to_id)
                pb = parse_ingredient(r.get("base"), item_name_to_id)
                pa = parse_ingredient(r.get("addition"), item_name_to_id)
                if pt and pb and pa and pt[0] != 0xFFFF and pb[0] != 0xFFFF:
                    sig = (pt[0], pb[0], pa[0], pa[1], out_id)
                    if sig not in seen_smith:
                        seen_smith.add(sig)
                        smithing_recipes.append((pt[0], pb[0], pa[0], pa[1], out_id))

            elif rtype == "minecraft:stonecutting":
                pi = parse_ingredient(r.get("ingredient"), item_name_to_id)
                if pi and pi[0] != 0xFFFF:
                    sig = (pi[0], out_id, out_cnt)
                    if sig not in seen_stone:
                        seen_stone.add(sig)
                        stonecut_recipes.append((pi[0], out_id, min(out_cnt, 64)))

        # Parse all 391 official MC 26.3 villager trades!
        villager_trades = []
        seen_trades = set()
        for n in sorted(zf.namelist()):
            if not n.startswith("data/minecraft/villager_trade/") or not n.endswith(".json"):
                continue
            try:
                tr = json.loads(zf.read(n).decode("utf-8"))
                wants = tr.get("wants", {})
                wants2 = tr.get("additional_wants", {})
                gives = tr.get("gives", {})
                w1_id = item_name_to_id.get(wants.get("id", ""), 0)
                w1_cnt = int(wants.get("count", 1))
                w2_id = item_name_to_id.get(wants2.get("id", ""), 0) if isinstance(wants2, dict) else 0
                w2_cnt = int(wants2.get("count", 0)) if w2_id > 0 else 0
                g_id = item_name_to_id.get(gives.get("id", ""), 0)
                g_cnt = int(gives.get("count", 1))
                max_uses = min(255, int(tr.get("max_uses", 12)))
                tier = 1
                if "/2/" in n or "_2" in n or "apprentice" in n: tier = 2
                elif "/3/" in n or "_3" in n or "journeyman" in n: tier = 3
                elif "/4/" in n or "_4" in n or "expert" in n: tier = 4
                elif "/5/" in n or "_5" in n or "master" in n: tier = 5
                if w1_id > 0 and g_id > 0:
                    sig = (w1_id, w1_cnt, w2_id, w2_cnt, g_id, g_cnt)
                    if sig not in seen_trades:
                        seen_trades.add(sig)
                        villager_trades.append((w1_id, w2_id, g_id, min(w1_cnt, 64), min(w2_cnt, 64), min(g_cnt, 64), max_uses, tier))
            except Exception:
                pass

    GEN_INC.mkdir(parents=True, exist_ok=True)
    SRC_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Generate include/mccuda/generated/ids.hpp
    lines = [
        "#pragma once",
        "// AUTO-GENERATED from official Minecraft 26.3 live registries.",
        "#include <cstdint>",
        "",
        "namespace mccuda {",
        f"constexpr int MC_VERSION_MAJOR = 26;",
        f"constexpr int MC_VERSION_MINOR = 3;",
        f"constexpr int NUM_BLOCKS       = {len(blocks)};",
        f"constexpr int NUM_ITEMS        = {len(items)};",
        f"constexpr int NUM_ENTITY_TYPES = {len(entities)};",
        f"constexpr int NUM_CRAFT_RECIPES = {len(crafting_recipes)};",
        f"constexpr int NUM_SMELT_RECIPES = {len(smelting_recipes)};",
        f"constexpr int NUM_SMITH_RECIPES = {len(smithing_recipes)};",
        f"constexpr int NUM_STONE_RECIPES = {len(stonecut_recipes)};",
        f"constexpr int NUM_VILLAGER_TRADES = {len(villager_trades)};",
        f"constexpr int NUM_DAMAGE_TYPES = {len(damage_types)};",
        f"constexpr int NUM_BIOMES       = {len(biomes_list)};",
        "",
        "namespace BlockId {",
    ]
    for b in blocks:
        lines.append(f"    constexpr uint16_t {sanitize_ident(b['name'])} = {b['id']};")
    lines.append("} // namespace BlockId")
    lines.append("")
    lines.append("namespace ItemId {")
    for it in items:
        lines.append(f"    constexpr uint16_t {sanitize_ident(it['name'])} = {it['id']};")
    lines.append("} // namespace ItemId")
    lines.append("")
    lines.append("namespace EntityId {")
    for e in entities:
        lines.append(f"    constexpr uint16_t {sanitize_ident(e['name'])} = {e['id']};")
    lines.append("} // namespace EntityId")
    lines.append("")
    lines.append("namespace DamageTypeId {")
    for idx, (dt_s, _, _) in enumerate(damage_types):
        lines.append(f"    constexpr uint16_t {sanitize_ident(dt_s)} = {idx};")
    lines.append("} // namespace DamageTypeId")
    lines.append("")
    lines.append("namespace OfficialBiomeId {")
    for idx, (b_s, *_rest) in enumerate(biomes_list):
        lines.append(f"    constexpr uint16_t {sanitize_ident(b_s)} = {idx};")
    lines.append("} // namespace OfficialBiomeId")
    lines.append("")
    lines.append("} // namespace mccuda")
    (GEN_INC / "ids.hpp").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 2. Generate src/generated_registries.cpp
    cpp = [
        "// AUTO-GENERATED from official Minecraft 26.3 live registries + data/minecraft/.",
        "#include \"mccuda/registry_types.hpp\"",
        "#include \"mccuda/generated/ids.hpp\"",
        "",
        "namespace mccuda {",
        "",
        f"static const BlockProps g_blocks[{len(blocks)}] = {{",
    ]
    block_drop2 = {
        "minecraft:gravel": ("minecraft:flint", 10),
        "minecraft:oak_leaves": ("minecraft:oak_sapling", 5),
        "minecraft:birch_leaves": ("minecraft:birch_sapling", 5),
        "minecraft:spruce_leaves": ("minecraft:spruce_sapling", 5),
        "minecraft:jungle_leaves": ("minecraft:jungle_sapling", 3),
        "minecraft:acacia_leaves": ("minecraft:acacia_sapling", 5),
        "minecraft:dark_oak_leaves": ("minecraft:dark_oak_sapling", 5),
        "minecraft:cherry_leaves": ("minecraft:cherry_sapling", 5),
        "minecraft:short_grass": ("minecraft:wheat_seeds", 12),
        "minecraft:wheat": ("minecraft:wheat_seeds", 100),
    }
    for b in blocks:
        shape, beh, tool, tier, fl = classify_block(b, block_tags)
        did, dmin, dmax = block_drops.get(b["id"], (b["itemId"] if b["itemId"] > 0 else 0, 1 if b["itemId"] > 0 else 0, 1 if b["itemId"] > 0 else 0))
        d2n, d2p = block_drop2.get(b["name"], ("", 0))
        d2id = item_name_to_id.get(d2n, 0) if d2n else 0
        bb = b["bb"]
        cpp.append(
            f"    {{{b['hardness']:.4f}f,{b['blast']:.4f}f,{b['friction']:.4f}f,{b['speedFactor']:.4f}f,{b['jumpFactor']:.4f}f,"
            f"{bb[0]:.4f}f,{bb[1]:.4f}f,{bb[2]:.4f}f,{bb[3]:.4f}f,{bb[4]:.4f}f,{bb[5]:.4f}f,"
            f"({fl}),{did},{d2id},{b['itemId']},{dmin},{dmax},{d2p},{tool},{tier},{shape},{beh},0}},"
        )
    cpp.append("};")
    cpp.append("")

    cpp.append(f"static const ItemProps g_items[{len(items)}] = {{")
    for it in items:
        ttype, ttier, eq, fuel, fl, tmask = classify_item(it, item_tags)
        pb = it["placeBlockId"] if it["placeBlockId"] >= 0 else 0xFFFF
        # Base attack damage/speed in MC: Player base is 1.0 dmg, 4.0 speed; item modifiers add to it
        atk_d = 1.0 + it["atkDmg"]
        atk_s = 4.0 + it["atkSpd"]
        if atk_s < 0.1:
            atk_s = 0.1
        cpp.append(
            f"    {{{atk_d:.4f}f,{atk_s:.4f}f,{it['armor']:.4f}f,{it['toughness']:.4f}f,{it['kbRes']:.4f}f,"
            f"{it['toolSpeed']:.4f}f,{it['foodSat']:.4f}f,({fl}),0,({tmask}),{pb},{it['maxDamage']},{fuel},"
            f"{it['maxStack']},{ttype},{ttier},{eq},{it['foodNut']},0}},"
        )
    cpp.append("};")
    cpp.append("")

    ent_drop2 = {
        "minecraft:cow": ("minecraft:leather", 67),
        "minecraft:chicken": ("minecraft:feather", 75),
        "minecraft:sheep": ("minecraft:white_wool", 100),
        "minecraft:skeleton": ("minecraft:arrow", 75),
        "minecraft:spider": ("minecraft:spider_eye", 33),
        "minecraft:cave_spider": ("minecraft:spider_eye", 33),
        "minecraft:wither_skeleton": ("minecraft:wither_skeleton_skull", 3),
        "minecraft:iron_golem": ("minecraft:poppy", 75),
        "minecraft:drowned": ("minecraft:copper_ingot", 11),
        "minecraft:zombie": ("minecraft:iron_ingot", 3),
    }
    cpp.append(f"static const EntityProps g_entities[{len(entities)}] = {{")
    for e in entities:
        cat, ai, did, dmin, dmax, xp, fl = classify_entity(e, item_name_to_id)
        if did == 0 and e["id"] in entity_drops:
            did, dmin, dmax = entity_drops[e["id"]]
        d2n, d2p = ent_drop2.get(e["name"], ("", 0))
        d2id = item_name_to_id.get(d2n, 0) if d2n else 0
        cpp.append(
            f"    {{{e['width']:.4f}f,{e['height']:.4f}f,{e['eyeHeight']:.4f}f,"
            f"{e['maxHp']:.4f}f,{e['moveSpd']:.4f}f,{e['atkDmg']:.4f}f,{e['followRange']:.4f}f,"
            f"{e['armor']:.4f}f,{e['kbRes']:.4f}f,{e['flySpd']:.4f}f,{e['jumpStr']:.4f}f,"
            f"{e['gravity']:.4f}f,{e['stepHeight']:.4f}f,{e['safeFall']:.4f}f,"
            f"({fl}),{did},{d2id},{xp},{dmin},{dmax},{d2p},{cat},{ai},0}},"
        )
    cpp.append("};")
    cpp.append("")

    cpp.append(f"static const CraftingRecipe g_recipes[{len(crafting_recipes)}] = {{")
    for ings, out_id, out_cnt, needs_table in crafting_recipes:
        slots = []
        for idx in range(4):
            if idx < len(ings):
                (iid, tbit), cnt = ings[idx]
                slots.append(f"{{{iid},{tbit},{min(cnt, 255)}}}")
            else:
                slots.append("{0,0,0}")
        cpp.append(f"    {{{{{','.join(slots)}}},{out_id},{min(out_cnt, 255)},{len(ings)},{needs_table},{{0,0,0}}}},")
    cpp.append("};")
    cpp.append("")

    cpp.append(f"static const SmeltingRecipe g_smelting[{len(smelting_recipes)}] = {{")
    for iid, tbit, out_id, cook, xp in smelting_recipes:
        cpp.append(f"    {{{iid},{out_id},{cook},{tbit},0,{xp:.4f}f}},")
    cpp.append("};")
    cpp.append("")

    cpp.append(f"static const SmithingRecipe g_smithing[{len(smithing_recipes)}] = {{")
    for tid, bid, aid, atbit, oid in smithing_recipes:
        cpp.append(f"    {{{tid},{bid},{aid},{oid},{atbit},{{0,0,0}}}},")
    cpp.append("};")
    cpp.append("")

    cpp.append(f"static const StonecutRecipe g_stonecut[{len(stonecut_recipes)}] = {{")
    for iid, oid, ocnt in stonecut_recipes:
        cpp.append(f"    {{{iid},{oid},{ocnt},{{0,0,0}}}},")
    cpp.append("};")
    cpp.append("")

    cpp.append(f"static const VillagerTrade g_trades[{len(villager_trades)}] = {{")
    for w1, w2, g, wc1, wc2, gc, mu, tr in villager_trades:
        cpp.append(f"    {{{w1},{w2},{g},{wc1},{wc2},{gc},{mu},{tr},0}},")
    cpp.append("};")
    cpp.append("")

    cpp.append(f"static const DamageTypeProps g_damage_types[{len(damage_types)}] = {{")
    for _, exh, fl in damage_types:
        cpp.append(f"    {{{exh:.4f}f,({fl})}},")
    cpp.append("};")
    cpp.append("")

    cpp.append(f"static const BiomeProps g_biomes[{len(biomes_list)}] = {{")
    for _, temp, df, pm, hm, pr, isn, ise in biomes_list:
        cpp.append(f"    {{{temp:.4f}f,{df:.4f}f,{pm},{hm},{pr},{isn},{ise},0}},")
    cpp.append("};")
    cpp.append("")

    cpp.append("RegistryTables get_host_registries() {")
    cpp.append("    return RegistryTables{")
    cpp.append(f"        g_blocks, g_items, g_entities, g_recipes, g_smelting, g_smithing, g_stonecut, g_trades, g_damage_types, g_biomes,")
    cpp.append(f"        {len(blocks)}, {len(items)}, {len(entities)}, {len(crafting_recipes)}, {len(smelting_recipes)}, {len(smithing_recipes)}, {len(stonecut_recipes)}, {len(villager_trades)}, {len(damage_types)}, {len(biomes_list)}")
    cpp.append("    };")
    cpp.append("}")
    cpp.append("")
    cpp.append("} // namespace mccuda")
    (SRC_DIR / "generated_registries.cpp").write_text("\n".join(cpp) + "\n", encoding="utf-8")

    print(f"Generated C++/CUDA tables: {len(blocks)} blocks, {len(items)} items, {len(entities)} entities, "
          f"{len(crafting_recipes)} crafting, {len(smelting_recipes)} smelting, {len(smithing_recipes)} smithing, "
          f"{len(stonecut_recipes)} stonecut, {len(villager_trades)} trades, {len(damage_types)} damage_types, {len(biomes_list)} biomes!")


if __name__ == "__main__":
    main()
