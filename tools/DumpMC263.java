import net.minecraft.SharedConstants;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Holder;
import net.minecraft.core.HolderLookup;
import net.minecraft.core.component.DataComponentInitializers;
import net.minecraft.core.component.DataComponents;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.data.registries.VanillaRegistries;
import net.minecraft.resources.Identifier;
import net.minecraft.server.Bootstrap;
import net.minecraft.world.entity.EntityDimensions;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.ai.attributes.Attribute;
import net.minecraft.world.entity.ai.attributes.AttributeSupplier;
import net.minecraft.world.entity.ai.attributes.Attributes;
import net.minecraft.world.entity.ai.attributes.DefaultAttributes;
import net.minecraft.world.food.FoodProperties;
import net.minecraft.world.item.BlockItem;
import net.minecraft.world.item.Item;
import net.minecraft.world.item.component.ItemAttributeModifiers;
import net.minecraft.world.item.component.Tool;
import net.minecraft.world.item.equipment.Equippable;
import net.minecraft.world.level.EmptyBlockGetter;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.shapes.VoxelShape;

import java.io.BufferedWriter;
import java.io.FileWriter;
import java.nio.charset.StandardCharsets;
import java.util.List;

public class DumpMC263 {
    private static String esc(String s) {
        if (s == null) return "";
        return s.replace("\\", "\\\\").replace("\"", "\\\"");
    }

    private static double getAttr(AttributeSupplier sup, Holder<Attribute> attr, double def) {
        if (sup != null && sup.hasAttribute(attr)) {
            return sup.getBaseValue(attr);
        }
        return def;
    }

    public static void main(String[] args) throws Exception {
        String outPath = args.length > 0 ? args[0] : "mc263_dump.json";
        SharedConstants.tryDetectVersion();
        Bootstrap.bootStrap();
        HolderLookup.Provider lookup = VanillaRegistries.createWorldLookup();
        for (DataComponentInitializers.PendingComponents<?> pc : BuiltInRegistries.DATA_COMPONENT_INITIALIZERS.build(lookup)) {
            pc.apply();
        }

        try (BufferedWriter w = new BufferedWriter(new FileWriter(outPath, StandardCharsets.UTF_8))) {
            w.write("{\n");
            w.write("  \"version\": \"" + esc(SharedConstants.getCurrentVersion().name()) + "\",\n");

            // 1. BLOCKS
            w.write("  \"blocks\": [\n");
            int blockCount = BuiltInRegistries.BLOCK.size();
            for (int i = 0; i < blockCount; i++) {
                Block b = BuiltInRegistries.BLOCK.byId(i);
                Identifier key = BuiltInRegistries.BLOCK.getKey(b);
                BlockState st = b.defaultBlockState();
                float destroyTime = 0.0f;
                try { destroyTime = st.getDestroySpeed(EmptyBlockGetter.INSTANCE, BlockPos.ZERO); } catch (Throwable ignored) {}
                float blastRes = b.getExplosionResistance();
                float friction = b.getFriction();
                float speedFactor = b.getSpeedFactor();
                float jumpFactor = b.getJumpFactor();
                boolean reqTool = st.requiresCorrectToolForDrops();
                boolean isAir = st.isAir();
                boolean isLiquid = st.liquid();
                boolean isSolid = st.isSolid();
                boolean canBeReplaced = false;
                try { canBeReplaced = st.canBeReplaced(); } catch (Throwable ignored) {}
                boolean ignitedByLava = st.ignitedByLava();
                int itemId = Item.getId(Item.byBlock(b));

                boolean hasCollision = false;
                boolean isFullCube = false;
                double minX = 0, minY = 0, minZ = 0, maxX = 0, maxY = 0, maxZ = 0;
                try {
                    VoxelShape shape = st.getCollisionShape(EmptyBlockGetter.INSTANCE, BlockPos.ZERO);
                    if (!shape.isEmpty()) {
                        hasCollision = true;
                        AABB bb = shape.bounds();
                        minX = bb.minX; minY = bb.minY; minZ = bb.minZ;
                        maxX = bb.maxX; maxY = bb.maxY; maxZ = bb.maxZ;
                        isFullCube = (minX == 0.0 && minY == 0.0 && minZ == 0.0 &&
                                      maxX == 1.0 && maxY == 1.0 && maxZ == 1.0);
                    }
                } catch (Throwable ignored) {}

                String cls = b.getClass().getSimpleName();
                w.write(String.format(java.util.Locale.US,
                    "    {\"id\":%d,\"name\":\"%s\",\"class\":\"%s\",\"hardness\":%.4f,\"blast\":%.4f,\"friction\":%.4f,\"speedFactor\":%.4f,\"jumpFactor\":%.4f,\"reqTool\":%b,\"air\":%b,\"liquid\":%b,\"solid\":%b,\"replaceable\":%b,\"flammable\":%b,\"hasCollision\":%b,\"fullCube\":%b,\"bb\":[%.4f,%.4f,%.4f,%.4f,%.4f,%.4f],\"itemId\":%d}%s\n",
                    i, esc(key.toString()), esc(cls), destroyTime, blastRes, friction, speedFactor, jumpFactor,
                    reqTool, isAir, isLiquid, isSolid, canBeReplaced, ignitedByLava, hasCollision, isFullCube,
                    minX, minY, minZ, maxX, maxY, maxZ, itemId, (i + 1 < blockCount ? "," : "")
                ));
            }
            w.write("  ],\n");

            // 2. ITEMS
            w.write("  \"items\": [\n");
            int itemCount = BuiltInRegistries.ITEM.size();
            for (int i = 0; i < itemCount; i++) {
                Item item = BuiltInRegistries.ITEM.byId(i);
                Identifier key = BuiltInRegistries.ITEM.getKey(item);
                int maxStack = item.getDefaultMaxStackSize();
                Integer maxDmgObj = item.components().get(DataComponents.MAX_DAMAGE);
                int maxDmg = maxDmgObj != null ? maxDmgObj : 0;

                double atkDmg = 0.0, atkSpd = 0.0, armor = 0.0, toughness = 0.0, kbRes = 0.0;
                ItemAttributeModifiers mods = item.components().get(DataComponents.ATTRIBUTE_MODIFIERS);
                if (mods != null) {
                    for (ItemAttributeModifiers.Entry e : mods.modifiers()) {
                        if (e.attribute().equals(Attributes.ATTACK_DAMAGE)) atkDmg += e.modifier().amount();
                        else if (e.attribute().equals(Attributes.ATTACK_SPEED)) atkSpd += e.modifier().amount();
                        else if (e.attribute().equals(Attributes.ARMOR)) armor += e.modifier().amount();
                        else if (e.attribute().equals(Attributes.ARMOR_TOUGHNESS)) toughness += e.modifier().amount();
                        else if (e.attribute().equals(Attributes.KNOCKBACK_RESISTANCE)) kbRes += e.modifier().amount();
                    }
                }

                String equipSlot = "none";
                Equippable eq = item.components().get(DataComponents.EQUIPPABLE);
                if (eq != null) equipSlot = eq.slot().getName();

                int foodNut = 0;
                float foodSat = 0.0f;
                boolean canAlwaysEat = false;
                FoodProperties food = item.components().get(DataComponents.FOOD);
                if (food != null) {
                    foodNut = food.nutrition();
                    foodSat = food.saturation();
                    canAlwaysEat = food.canAlwaysEat();
                }

                float toolSpeed = 1.0f;
                int toolDmgPerBlock = 0;
                Tool tool = item.components().get(DataComponents.TOOL);
                if (tool != null) {
                    toolSpeed = tool.defaultMiningSpeed();
                    for (Tool.Rule r : tool.rules()) {
                        if (r.speed().isPresent() && r.speed().get() > toolSpeed) {
                            toolSpeed = r.speed().get();
                        }
                    }
                    toolDmgPerBlock = tool.damagePerBlock();
                }

                int placeBlockId = -1;
                if (item instanceof BlockItem bi) {
                    placeBlockId = BuiltInRegistries.BLOCK.getId(bi.getBlock());
                }

                String cls = item.getClass().getSimpleName();
                w.write(String.format(java.util.Locale.US,
                    "    {\"id\":%d,\"name\":\"%s\",\"class\":\"%s\",\"maxStack\":%d,\"maxDamage\":%d,\"atkDmg\":%.4f,\"atkSpd\":%.4f,\"armor\":%.4f,\"toughness\":%.4f,\"kbRes\":%.4f,\"equipSlot\":\"%s\",\"foodNut\":%d,\"foodSat\":%.4f,\"alwaysEat\":%b,\"toolSpeed\":%.4f,\"toolDmg\":%d,\"placeBlockId\":%d}%s\n",
                    i, esc(key.toString()), esc(cls), maxStack, maxDmg, atkDmg, atkSpd, armor, toughness, kbRes,
                    esc(equipSlot), foodNut, foodSat, canAlwaysEat, toolSpeed, toolDmgPerBlock, placeBlockId,
                    (i + 1 < itemCount ? "," : "")
                ));
            }
            w.write("  ],\n");

            // 3. ENTITIES / MOBS
            w.write("  \"entities\": [\n");
            int entCount = BuiltInRegistries.ENTITY_TYPE.size();
            for (int i = 0; i < entCount; i++) {
                EntityType<?> et = BuiltInRegistries.ENTITY_TYPE.byId(i);
                Identifier key = BuiltInRegistries.ENTITY_TYPE.getKey(et);
                EntityDimensions dims = et.getDimensions();
                boolean hasLiving = DefaultAttributes.hasSupplier(et);
                AttributeSupplier sup = null;
                if (hasLiving) {
                    @SuppressWarnings("unchecked")
                    EntityType<? extends LivingEntity> let = (EntityType<? extends LivingEntity>) et;
                    sup = DefaultAttributes.getSupplier(let);
                }
                double maxHp = getAttr(sup, Attributes.MAX_HEALTH, 0.0);
                double moveSpd = getAttr(sup, Attributes.MOVEMENT_SPEED, 0.0);
                double atkDmg = getAttr(sup, Attributes.ATTACK_DAMAGE, 0.0);
                double follow = getAttr(sup, Attributes.FOLLOW_RANGE, 16.0);
                double armor = getAttr(sup, Attributes.ARMOR, 0.0);
                double kbRes = getAttr(sup, Attributes.KNOCKBACK_RESISTANCE, 0.0);
                double flySpd = getAttr(sup, Attributes.FLYING_SPEED, 0.0);
                double jumpStr = getAttr(sup, Attributes.JUMP_STRENGTH, 0.42);
                double gravity = getAttr(sup, Attributes.GRAVITY, 0.08);
                double stepH = getAttr(sup, Attributes.STEP_HEIGHT, 0.6);
                double safeFall = getAttr(sup, Attributes.SAFE_FALL_DISTANCE, 3.0);

                w.write(String.format(java.util.Locale.US,
                    "    {\"id\":%d,\"name\":\"%s\",\"category\":\"%s\",\"width\":%.4f,\"height\":%.4f,\"eyeHeight\":%.4f,\"fireImmune\":%b,\"living\":%b,\"maxHp\":%.4f,\"moveSpd\":%.4f,\"atkDmg\":%.4f,\"followRange\":%.4f,\"armor\":%.4f,\"kbRes\":%.4f,\"flySpd\":%.4f,\"jumpStr\":%.4f,\"gravity\":%.4f,\"stepHeight\":%.4f,\"safeFall\":%.4f}%s\n",
                    i, esc(key.toString()), esc(et.getCategory().getName()),
                    dims.width(), dims.height(), dims.eyeHeight(), et.fireImmune(), hasLiving,
                    maxHp, moveSpd, atkDmg, follow, armor, kbRes, flySpd, jumpStr, gravity, stepH, safeFall,
                    (i + 1 < entCount ? "," : "")
                ));
            }
            w.write("  ]\n");
            w.write("}\n");
        }
        System.out.println("Dumped MC " + SharedConstants.getCurrentVersion().name()
            + ": " + BuiltInRegistries.BLOCK.size() + " blocks, "
            + BuiltInRegistries.ITEM.size() + " items, "
            + BuiltInRegistries.ENTITY_TYPE.size() + " entities -> " + outPath);
    }
}
