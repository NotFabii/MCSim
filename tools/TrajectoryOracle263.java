import com.mojang.authlib.GameProfile;
import net.minecraft.SharedConstants;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Holder;
import net.minecraft.gametest.framework.GameTestServer;
import net.minecraft.server.Bootstrap;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.packs.repository.PackRepository;
import net.minecraft.server.packs.repository.ServerPacksSource;
import net.minecraft.world.Difficulty;
import net.minecraft.world.damagesource.DamageSource;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.EntitySpawnReason;
import net.minecraft.world.entity.EntityTypes;
import net.minecraft.world.entity.EquipmentSlot;
import net.minecraft.world.entity.animal.golem.IronGolem;
import net.minecraft.world.entity.boss.enderdragon.EnderDragon;
import net.minecraft.world.entity.boss.enderdragon.EnderDragonPart;
import net.minecraft.world.entity.boss.enderdragon.phases.EnderDragonPhase;
import net.minecraft.world.entity.monster.Blaze;
import net.minecraft.world.entity.monster.Enderman;
import net.minecraft.world.entity.monster.piglin.Piglin;
import net.minecraft.world.entity.monster.piglin.PiglinAi;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.entity.projectile.arrow.Arrow;
import net.minecraft.world.entity.projectile.hurtingprojectile.windcharge.WindCharge;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;
import net.minecraft.world.level.Explosion;
import net.minecraft.world.level.GameType;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.ServerExplosion;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.storage.LevelStorageSource;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec2;
import net.minecraft.world.phys.Vec3;

import java.io.BufferedWriter;
import java.io.FileWriter;
import java.lang.reflect.Method;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;
import java.util.Optional;
import java.util.UUID;

/**
 * Live Headless Minecraft 26.3 Multi-Tick Trajectory Oracle.
 *
 * Boots a real headless Mojang 26.3 GameTestServer (Overworld + The End ServerLevels),
 * runs real Player.tick()/travel()/collide(), ServerExplosion.explode(), EnderDragon 8-part
 * hitboxes & phases, and Blaze/Enderman/IronGolem/Piglin directly inside official 26.3.jar,
 * and exports tick-by-tick golden trajectories for differential Sim-to-Real proof against MCSim.
 */
public class TrajectoryOracle263 {

    static class SimPlayer extends Player {
        public SimPlayer(Level level, GameProfile profile) {
            super(level, profile);
            this.getAbilities().invulnerable = false;
            this.getAbilities().mayfly = false;
            this.getAbilities().flying = false;
        }

        @Override
        public GameType gameMode() {
            return GameType.SURVIVAL;
        }

        @Override
        public boolean isEffectiveAi() {
            return true;
        }

        @Override
        public boolean isLocalPlayer() {
            return true;
        }
    }

    private static Method modSquareMethod;
    private static java.lang.reflect.Field invulnField;

    private static void clearInvuln(Entity e) throws Exception {
        if (invulnField == null) {
            invulnField = Entity.class.getDeclaredField("invulnerableTime");
            invulnField.setAccessible(true);
        }
        invulnField.setInt(e, 0);
    }

    private static void applyPlayerInputs(SimPlayer p, int fwd, int strafe, boolean jump, boolean sprint, boolean sneak) throws Exception {
        p.setShiftKeyDown(sneak);
        if (sprint && fwd > 0 && !sneak) {
            p.setSprinting(true);
        } else if (fwd <= 0 || sneak) {
            p.setSprinting(false);
        }
        float rawX = (float) strafe;
        float rawZ = (float) fwd;
        float xxa = 0.0f;
        float zza = 0.0f;
        if (rawX != 0.0f || rawZ != 0.0f) {
            // Exact LocalPlayer.modifyInput() pipeline: scale by 0.98f, sneak 0.3f, then modifyInputSpeedForSquareMovement.
            // Divide by 0.98f to cancel LivingEntity.aiStep()'s server-side 0.98f decay so travel() gets the exact LocalPlayer vector!
            Vec2 v = new Vec2(rawX, rawZ).normalized().scale(0.98f);
            if (sneak) {
                v = v.scale(0.3f);
            }
            v = (Vec2) modSquareMethod.invoke(null, v);
            xxa = v.x / 0.98f;
            zza = v.y / 0.98f;
        }
        p.xxa = xxa;
        p.yya = 0.0f;
        p.zza = zza;
        p.setJumping(jump);
    }

    private static void fillBox(ServerLevel lvl, int x0, int y0, int z0, int x1, int y1, int z1, Block b) {
        var st = b.defaultBlockState();
        for (int y = y0; y <= y1; y++) {
            for (int z = z0; z <= z1; z++) {
                for (int x = x0; x <= x1; x++) {
                    lvl.setBlock(new BlockPos(x, y, z), st, 2);
                }
            }
        }
    }

    private static void resetPlayerAt(SimPlayer p, double x, double y, double z, float yaw, float pitch) throws Exception {
        p.setPos(x, y, z);
        p.setDeltaMovement(0.0, -0.0784000015258789, 0.0);
        p.setYRot(yaw);
        p.setYHeadRot(yaw);
        p.setXRot(pitch);
        p.setHealth(20.0f);
        p.resetFallDistance();
        p.setSprinting(false);
        p.setShiftKeyDown(false);
        p.setOnGround(true);
        clearInvuln(p);
    }

    public static void main(String[] args) throws Exception {
        String outPath = args.length > 0 ? args[0] : "trajectory_golden_263.json";

        SharedConstants.tryDetectVersion();
        Bootstrap.bootStrap();

        Class<?> lpCls = Class.forName("net.minecraft.client.player.LocalPlayer");
        modSquareMethod = lpCls.getDeclaredMethod("modifyInputSpeedForSquareMovement", Vec2.class);
        modSquareMethod.setAccessible(true);

        Path tmpDir = Files.createTempDirectory("mc263_oracle_");
        GameTestServer server = null;
        try {
            LevelStorageSource storage = LevelStorageSource.createDefault(tmpDir);
            LevelStorageSource.LevelStorageAccess access = storage.validateAndCreateAccess("oracle_world");
            PackRepository packRepo = ServerPacksSource.createPackRepository(access);
            server = GameTestServer.create(Thread.currentThread(), access, packRepo, Optional.empty(), false, 1);

            Method initMethod = MinecraftServer.class.getDeclaredMethod("initServer");
            initMethod.setAccessible(true);
            boolean ok = (boolean) initMethod.invoke(server);
            if (!ok) {
                throw new IllegalStateException("GameTestServer.initServer() returned false");
            }
            server.setDifficulty(Difficulty.NORMAL, true);

            ServerLevel overworld = server.overworld();
            ServerLevel theEnd = server.getLevel(Level.END);
            if (theEnd == null) {
                theEnd = overworld;
            }

            // Build clean 64x48x64 test arena in Overworld at origin (0..63, 54..100, 0..63)
            // Floor top is y=64.0 (blocks y=54..63 are STONE, y=64..95 are AIR)
            fillBox(overworld, 0, 54, 0, 63, 63, 63, Blocks.STONE);
            fillBox(overworld, 0, 64, 0, 63, 95, 63, Blocks.AIR);

            SimPlayer player = new SimPlayer(overworld, new GameProfile(UUID.randomUUID(), "OracleBot"));
            overworld.addFreshEntity(player);

            StringBuilder sb = new StringBuilder(65536);
            sb.append("{\n");
            sb.append("  \"mc_version\": \"").append(SharedConstants.getCurrentVersion().name()).append("\",\n");
            sb.append("  \"server_class\": \"GameTestServer\",\n");

            // =========================================================================
            // TRAJECTORY 1: 500-Tick Continuous Multi-Mechanic Movement & Collision
            // =========================================================================
            // Arena layout relative to base (x=0, y_floor=64, z=0):
            //   - x=16, z=2..60: main runway
            //   - Slab at (16, 64, 34..37) -> step-up to y=64.5
            //   - Fence wall at (14..18, 64, 42) -> blocks movement
            //   - Soul Sand strip at x=24, y=63, z=2..30
            //   - Ice strip at x=32, y=63, z=2..55
            //   - Hay Bale pad at (40, 63, 16)
            //   - Slime Block pad at (44, 63, 16)
            fillBox(overworld, 16, 64, 34, 16, 64, 37, Blocks.STONE_SLAB);
            fillBox(overworld, 14, 64, 42, 18, 64, 42, Blocks.OAK_FENCE);
            fillBox(overworld, 24, 63, 2, 24, 63, 30, Blocks.SOUL_SAND);
            fillBox(overworld, 32, 63, 2, 32, 63, 55, Blocks.ICE);
            overworld.setBlock(new BlockPos(40, 63, 16), Blocks.HAY_BLOCK.defaultBlockState(), 2);
            overworld.setBlock(new BlockPos(44, 63, 16), Blocks.SLIME_BLOCK.defaultBlockState(), 2);

            sb.append("  \"trajectories\": {\n");

            // 1A: 260-tick continuous Walk -> Sprint -> Diagonal -> SprintJump -> Sneak on unobstructed flat Stone!
            // (Start at x=4.5, z=4.5; fence is at x=14..18, z=42; move +Z then +X/+Z keeping x<14 by moving -X/+Z!)
            resetPlayerAt(player, 10.5, 64.0, 4.5, 0.0f, 0.0f);
            sb.append("    \"flat_260t\": [\n");
            for (int t = 0; t < 260; t++) {
                int fwd = 0, strafe = 0;
                boolean jump = false, sprint = false, sneak = false;
                if (t < 60) {
                    fwd = 1; // Walk +Z
                } else if (t < 120) {
                    fwd = 1; sprint = true; // Sprint +Z
                } else if (t == 120) {
                    fwd = 0; // 1 tick stop to cleanly exit sprint (exact Vanilla!)
                } else if (t < 180) {
                    fwd = 1; strafe = -1; // Diagonal walk (-X/+Z, stays clear of x=14..18 fence!)
                } else if (t < 210) {
                    fwd = 1; sprint = true; jump = (t == 180 || t == 195); // Sprint-jump arc
                } else {
                    fwd = 1; sneak = true; // Sneak
                }
                applyPlayerInputs(player, fwd, strafe, jump, sprint, sneak);
                player.tick();
                Vec3 dm = player.getDeltaMovement();
                sb.append(String.format(Locale.US,
                    "      {\"t\":%d,\"x\":%.6f,\"y\":%.6f,\"z\":%.6f,\"vx\":%.6f,\"vy\":%.6f,\"vz\":%.6f,\"g\":%d,\"hp\":%.3f}%s\n",
                    t, player.getX() - 10.5, player.getY() - 64.0, player.getZ() - 4.5,
                    dm.x, dm.y, dm.z, player.onGround() ? 1 : 0, player.getHealth(),
                    (t + 1 < 260) ? "," : ""));
            }
            sb.append("    ],\n");

            // 1B: 120-tick Ice runway
            resetPlayerAt(player, 32.5, 64.0, 4.5, 0.0f, 0.0f);
            sb.append("    \"ice_120t\": [\n");
            for (int t = 0; t < 120; t++) {
                applyPlayerInputs(player, 1, 0, false, false, false);
                player.tick();
                Vec3 dm = player.getDeltaMovement();
                sb.append(String.format(Locale.US,
                    "      {\"t\":%d,\"x\":%.6f,\"y\":%.6f,\"z\":%.6f,\"vx\":%.6f,\"vy\":%.6f,\"vz\":%.6f,\"g\":%d}%s\n",
                    t, player.getX() - 32.5, player.getY() - 64.0, player.getZ() - 4.5,
                    dm.x, dm.y, dm.z, player.onGround() ? 1 : 0, (t + 1 < 120) ? "," : ""));
            }
            sb.append("    ],\n");

            // 1C: 60-tick Soul Sand runway (settle 2 idle ticks onto 0.875-tall Soul Sand first!)
            resetPlayerAt(player, 24.5, 64.0, 4.5, 0.0f, 0.0f);
            for (int s = 0; s < 2; s++) {
                applyPlayerInputs(player, 0, 0, false, false, false);
                player.tick();
            }
            sb.append("    \"soulsand_60t\": [\n");
            for (int t = 0; t < 60; t++) {
                applyPlayerInputs(player, 1, 0, false, false, false);
                player.tick();
                Vec3 dm = player.getDeltaMovement();
                sb.append(String.format(Locale.US,
                    "      {\"t\":%d,\"x\":%.6f,\"y\":%.6f,\"z\":%.6f,\"vx\":%.6f,\"vy\":%.6f,\"vz\":%.6f,\"g\":%d}%s\n",
                    t, player.getX() - 24.5, player.getY() - 64.0, player.getZ() - 4.5,
                    dm.x, dm.y, dm.z, player.onGround() ? 1 : 0, (t + 1 < 60) ? "," : ""));
            }
            sb.append("    ],\n");

            // 1D: 60-tick Slab Step-Up + Fence Collision (start z=32.5 -> step up slab z=34..37 -> hit fence z=42)
            resetPlayerAt(player, 16.5, 64.0, 32.5, 0.0f, 0.0f);
            sb.append("    \"slab_fence_60t\": [\n");
            for (int t = 0; t < 60; t++) {
                applyPlayerInputs(player, 1, 0, t >= 40, false, false);
                player.tick();
                sb.append(String.format(Locale.US,
                    "      {\"t\":%d,\"y\":%.6f,\"z\":%.6f,\"g\":%d}%s\n",
                    t, player.getY() - 64.0, player.getZ() - 32.5, player.onGround() ? 1 : 0,
                    (t + 1 < 60) ? "," : ""));
            }
            sb.append("    ],\n");

            // 1E: Fall Damage (Stone 3.5m, 4.0m, 10.0m, Hay 10.0m, Slime 10.0m)
            double[] fallHeights = {3.5, 4.0, 10.0, 10.0, 10.0};
            double[] fallXs      = {8.5, 8.5,  8.5, 40.5, 44.5};
            String[] fallNames   = {"stone_3_5m", "stone_4_0m", "stone_10_0m", "hay_10_0m", "slime_10_0m"};
            sb.append("    \"falls\": {\n");
            for (int fi = 0; fi < fallHeights.length; fi++) {
                // Use real server-side Villager (max_hp=20, armor=0, exact LivingEntity.calculateFallDamage + Block.fallOn!)
                // Note: do NOT call setNoAi(true) because noAi skips travel()/gravity!
                var fp = EntityTypes.VILLAGER.create(overworld, EntitySpawnReason.COMMAND);
                fp.setPos(fallXs[fi], 64.0 + fallHeights[fi], 16.5);
                fp.setDeltaMovement(Vec3.ZERO);
                fp.setOnGround(false);
                overworld.addFreshEntity(fp);
                double maxVy = 0.0;
                for (int t = 0; t < 35; t++) {
                    fp.setPos(fallXs[fi], fp.getY(), 16.5); // Keep centered over 1x1 Hay/Slime pad while falling
                    fp.tick();
                    if (fp.getDeltaMovement().y > maxVy) maxVy = fp.getDeltaMovement().y;
                }
                double dmg = 20.0 - fp.getHealth();
                sb.append(String.format(Locale.US,
                    "      \"%s\": {\"dmg\": %.3f, \"max_rebound_vy\": %.6f}%s\n",
                    fallNames[fi], dmg, maxVy, (fi + 1 < fallHeights.length) ? "," : ""));
                fp.discard();
            }
            sb.append("    }\n");
            sb.append("  },\n");

            // =========================================================================
            // TRAJECTORY 2: Real ServerExplosion (Open 2m, 1m Obsidian Shield, Full Wall, Easy/Normal/Hard)
            // =========================================================================
            fillBox(overworld, 10, 54, 10, 22, 63, 22, Blocks.OBSIDIAN);
            fillBox(overworld, 10, 64, 10, 22, 72, 22, Blocks.AIR);

            // 2A: Open End-style Bed Explosion (power=5.0) at (16.5, 64.5, 19.5), player at (16.5, 64.0, 17.5)
            SimPlayer pOpen = new SimPlayer(overworld, new GameProfile(UUID.randomUUID(), "ExpOpen"));
            overworld.addFreshEntity(pOpen);
            resetPlayerAt(pOpen, 16.5, 64.0, 17.5, 0.0f, 0.0f);
            float seenOpen = ServerExplosion.getSeenPercent(new Vec3(16.5, 64.5, 19.5), pOpen);
            ServerExplosion expOpen = new ServerExplosion(overworld, null, null, null, new Vec3(16.5, 64.5, 19.5), 5.0f, true, Explosion.BlockInteraction.DESTROY);
            expOpen.explode();
            double dmgOpen = 20.0 - pOpen.getHealth();
            boolean killedOpen = !pOpen.isAlive() || pOpen.getHealth() <= 0.0f || dmgOpen >= 20.0;
            Vec3 kbOpen = pOpen.getDeltaMovement();
            pOpen.discard();

            // 2B: One-Cycle Bed on pedestal y=65 (center 16.5, 65.5, 19.5) behind 1m Obsidian shield at (15..17, 64, 18), player at (16.5, 64.0, 17.2)
            fillBox(overworld, 10, 64, 10, 22, 72, 22, Blocks.AIR);
            overworld.setBlock(new BlockPos(16, 64, 19), Blocks.OBSIDIAN.defaultBlockState(), 2);
            fillBox(overworld, 15, 64, 18, 17, 64, 18, Blocks.OBSIDIAN);
            SimPlayer pProbe = new SimPlayer(overworld, new GameProfile(UUID.randomUUID(), "ExpProbe"));
            overworld.addFreshEntity(pProbe);
            resetPlayerAt(pProbe, 16.5, 64.0, 17.2, 0.0f, 0.0f);
            float seenShield = ServerExplosion.getSeenPercent(new Vec3(16.5, 65.5, 19.5), pProbe);
            pProbe.discard();
            // Measure Easy, Normal, Hard on exact same One-Cycle shield geometry with fresh alive SimPlayers!
            double[] diffDmgs = new double[3];
            Difficulty[] diffs = {Difficulty.EASY, Difficulty.NORMAL, Difficulty.HARD};
            Vec3 kbShieldNorm = Vec3.ZERO;
            for (int di = 0; di < 3; di++) {
                server.setDifficulty(diffs[di], true);
                SimPlayer pd = new SimPlayer(overworld, new GameProfile(UUID.randomUUID(), "ExpDiff" + di));
                overworld.addFreshEntity(pd);
                resetPlayerAt(pd, 16.5, 64.0, 17.2, 0.0f, 0.0f);
                ServerExplosion e = new ServerExplosion(overworld, null, null, null, new Vec3(16.5, 65.5, 19.5), 5.0f, false, Explosion.BlockInteraction.KEEP);
                e.explode();
                diffDmgs[di] = 20.0 - pd.getHealth();
                if (di == 1) kbShieldNorm = pd.getDeltaMovement();
                pd.discard();
            }
            server.setDifficulty(Difficulty.NORMAL, true);

            // 2C: Full blast shield (explosion at 16.5, 64.5, 19.5 behind 3-wide Obsidian at 15..17, 64, 18, player at 16.5, 64.0, 17.5)
            SimPlayer pFull = new SimPlayer(overworld, new GameProfile(UUID.randomUUID(), "ExpFull"));
            overworld.addFreshEntity(pFull);
            resetPlayerAt(pFull, 16.5, 64.0, 17.5, 0.0f, 0.0f);
            float seenFull = ServerExplosion.getSeenPercent(new Vec3(16.5, 64.5, 19.5), pFull);
            pFull.discard();

            sb.append("  \"explosions_live\": {\n");
            sb.append(String.format(Locale.US, "    \"open_seen\": %.6f, \"open_killed\": %s, \"open_kb_y\": %.6f, \"open_kb_z\": %.6f,\n",
                seenOpen, killedOpen ? "true" : "false", kbOpen.y, kbOpen.z));
            sb.append(String.format(Locale.US, "    \"shield_seen\": %.6f, \"shield_dmg_easy\": %.3f, \"shield_dmg_normal\": %.3f, \"shield_dmg_hard\": %.3f,\n",
                seenShield, diffDmgs[0], diffDmgs[1], diffDmgs[2]));
            sb.append(String.format(Locale.US, "    \"shield_kb_y\": %.6f, \"shield_kb_z\": %.6f,\n", kbShieldNorm.y, kbShieldNorm.z));
            sb.append(String.format(Locale.US, "    \"full_wall_seen\": %.6f\n", seenFull));
            sb.append("  },\n");

            // =========================================================================
            // TRAJECTORY 3: Real EnderDragon 8-Part Hitboxes, Part Damage & Sitting Immunity
            // =========================================================================
            EnderDragon dragon = EntityTypes.ENDER_DRAGON.create(theEnd, EntitySpawnReason.COMMAND);
            dragon.setPos(0.0, 80.0, 0.0);
            dragon.setYRot(0.0f);
            theEnd.addFreshEntity(dragon);
            dragon.aiStep();

            EnderDragonPart[] parts = dragon.getSubEntities();
            sb.append("  \"dragon_live\": {\n");
            sb.append(String.format(Locale.US, "    \"max_hp\": %.1f, \"num_parts\": %d,\n", dragon.getMaxHealth(), parts.length));
            sb.append("    \"parts\": [\n");
            for (int pi = 0; pi < parts.length; pi++) {
                EnderDragonPart pt = parts[pi];
                AABB bb = pt.getBoundingBox();
                sb.append(String.format(Locale.US,
                    "      {\"name\":\"%s\",\"w\":%.2f,\"h\":%.2f,\"dx\":%.4f,\"dy\":%.4f,\"dz\":%.4f}%s\n",
                    pt.name, bb.getXsize(), bb.getYsize(),
                    pt.getX() - dragon.getX(), pt.getY() - dragon.getY(), pt.getZ() - dragon.getZ(),
                    (pi + 1 < parts.length) ? "," : ""));
            }
            sb.append("    ],\n");

            // Real head vs body melee damage on live EnderDragons (fresh dragon per hit to avoid i-frame!)
            DamageSource playerAtk = theEnd.damageSources().playerAttack(player);
            dragon.setHealth(200.0f);
            dragon.hurt(theEnd, dragon.head, playerAtk, 7.0f);
            float headDmg = 200.0f - dragon.getHealth();

            EnderDragon dragon2 = EntityTypes.ENDER_DRAGON.create(theEnd, EntitySpawnReason.COMMAND);
            dragon2.setPos(0.0, 80.0, 0.0);
            theEnd.addFreshEntity(dragon2);
            dragon2.aiStep();
            dragon2.hurt(theEnd, dragon2.getSubEntities()[2], playerAtk, 7.0f);
            float bodyDmg = 200.0f - dragon2.getHealth();
            dragon2.discard();

            // Real perched sitting phase arrow & wind-charge immunity
            EnderDragon dragon3 = EntityTypes.ENDER_DRAGON.create(theEnd, EntitySpawnReason.COMMAND);
            dragon3.setPos(0.0, 80.0, 0.0);
            theEnd.addFreshEntity(dragon3);
            dragon3.getPhaseManager().setPhase(EnderDragonPhase.SITTING_FLAMING);
            Arrow testArrow = new Arrow(theEnd, 0.0, 80.0, 0.0, new ItemStack(Items.ARROW), null);
            dragon3.hurt(theEnd, dragon3.head, theEnd.damageSources().arrow(testArrow, player), 10.0f);
            float perchArrowDmg = 200.0f - dragon3.getHealth();

            WindCharge testWc = new WindCharge(EntityTypes.WIND_CHARGE, theEnd);
            dragon3.hurt(theEnd, dragon3.head, theEnd.damageSources().windCharge(testWc, player), 5.0f);
            float perchWcDmg = 200.0f - dragon3.getHealth();
            dragon3.discard();

            sb.append(String.format(Locale.US,
                "    \"head_dmg_from_7\": %.4f, \"body_dmg_from_7\": %.4f, \"perch_arrow_dmg\": %.4f, \"perch_windcharge_dmg\": %.4f\n",
                headDmg, bodyDmg, perchArrowDmg, perchWcDmg));
            sb.append("  },\n");

            // =========================================================================
            // TRAJECTORY 4: Real Speedrun Mobs (Blaze, Enderman, IronGolem, Piglin)
            // =========================================================================
            Enderman eman = EntityTypes.ENDERMAN.create(overworld, EntitySpawnReason.COMMAND);
            eman.setPos(30.5, 64.0, 30.5);
            overworld.addFreshEntity(eman);
            Arrow emanArrow = new Arrow(overworld, 28.5, 65.0, 30.5, new ItemStack(Items.ARROW), null);
            boolean emanHitByArrow = eman.hurtServer(overworld, overworld.damageSources().arrow(emanArrow, player), 9.0f);
            float emanHpAfterArrow = eman.getHealth();

            Blaze blaze = EntityTypes.BLAZE.create(overworld, EntitySpawnReason.COMMAND);
            blaze.setPos(34.5, 64.0, 30.5);
            overworld.addFreshEntity(blaze);

            IronGolem golem = EntityTypes.IRON_GOLEM.create(overworld, EntitySpawnReason.COMMAND);
            golem.setPos(38.5, 64.0, 30.5);
            overworld.addFreshEntity(golem);

            // Piglin safe gold armor check
            player.setItemSlot(EquipmentSlot.FEET, ItemStack.EMPTY);
            boolean piglinSafeNoGold = PiglinAi.isWearingSafeArmor(player);
            player.setItemSlot(EquipmentSlot.FEET, new ItemStack(Items.GOLDEN_BOOTS));
            boolean piglinSafeGoldBoots = PiglinAi.isWearingSafeArmor(player);

            sb.append("  \"mobs_live\": {\n");
            sb.append(String.format(Locale.US,
                "    \"enderman_max_hp\": %.1f, \"enderman_arrow_hit\": %s, \"enderman_hp_after_arrow\": %.1f,\n",
                eman.getMaxHealth(), emanHitByArrow ? "true" : "false", emanHpAfterArrow));
            sb.append(String.format(Locale.US,
                "    \"blaze_max_hp\": %.1f, \"golem_max_hp\": %.1f, \"golem_kb_res\": %.2f,\n",
                blaze.getMaxHealth(), golem.getMaxHealth(), golem.getAttributeValue(net.minecraft.world.entity.ai.attributes.Attributes.KNOCKBACK_RESISTANCE)));
            sb.append(String.format(Locale.US,
                "    \"piglin_safe_no_gold\": %s, \"piglin_safe_gold_boots\": %s\n",
                piglinSafeNoGold ? "true" : "false", piglinSafeGoldBoots ? "true" : "false"));
            sb.append("  }\n");
            sb.append("}\n");

            try (BufferedWriter w = new BufferedWriter(new FileWriter(outPath, StandardCharsets.UTF_8))) {
                w.write(sb.toString());
            }
            System.out.println("SUCCESS: Wrote live MC 26.3 GameTestServer trajectory oracle -> " + outPath);
        } finally {
            if (server != null) {
                try { server.halt(false); } catch (Throwable ignored) {}
            }
        }
    }
}
