import net.minecraft.SharedConstants;
import net.minecraft.core.Holder;
import net.minecraft.server.Bootstrap;
import net.minecraft.util.Mth;
import net.minecraft.world.damagesource.CombatRules;
import net.minecraft.world.damagesource.DamageScaling;
import net.minecraft.world.damagesource.DamageSource;
import net.minecraft.world.damagesource.DamageType;
import net.minecraft.world.level.levelgen.XoroshiroRandomSource;
import net.minecraft.world.level.levelgen.synth.PerlinNoise;

import java.io.BufferedWriter;
import java.io.FileWriter;
import java.nio.charset.StandardCharsets;
import java.util.Locale;

public class GenerateJavaGolden {
    public static void main(String[] args) throws Exception {
        String outPath = args.length > 0 ? args[0] : "java_golden.hpp";
        SharedConstants.tryDetectVersion();
        Bootstrap.bootStrap();

        try (BufferedWriter w = new BufferedWriter(new FileWriter(outPath, StandardCharsets.UTF_8))) {
            w.write("#pragma once\n");
            w.write("// AUTO-GENERATED GOLDEN REFERENCE VECTORS FROM OFFICIAL MINECRAFT 26.3 JVM!\n");
            w.write("#include <cstdint>\n\n");
            w.write("namespace mccuda {\nnamespace java_golden {\n\n");

            // 1. XoroshiroRandomSource(26300263L) golden sequence
            XoroshiroRandomSource rng = new XoroshiroRandomSource(26300263L);
            w.write("constexpr uint64_t XOROSHIRO_SEED = 26300263ULL;\n");
            w.write("constexpr uint64_t XOROSHIRO_LONGS[8] = {\n");
            for (int i = 0; i < 8; i++) {
                w.write(String.format(Locale.US, "    0x%016XULL%s\n", rng.nextLong(), i < 7 ? "," : ""));
            }
            w.write("};\n");
            w.write("constexpr int32_t XOROSHIRO_INTS_BOUND256[8] = { ");
            for (int i = 0; i < 8; i++) {
                w.write(rng.nextInt(256 - i) + (i < 7 ? ", " : ""));
            }
            w.write(" };\n");
            w.write("constexpr float XOROSHIRO_FLOATS[4] = { ");
            for (int i = 0; i < 4; i++) {
                w.write(String.format(Locale.US, "%.9ff%s", rng.nextFloat(), i < 3 ? ", " : ""));
            }
            w.write(" };\n\n");

            // 2. Mojang 26.3 PerlinNoise(XoroshiroRandomSource(1337L)) golden 3D samples
            XoroshiroRandomSource nrng = new XoroshiroRandomSource(1337L);
            PerlinNoise pn = new PerlinNoise(nrng);
            double[][] pts = {
                {0.25, 0.5, 0.75},
                {12.3, -4.7, 88.1},
                {-105.4, 33.2, 19.9},
                {0.0, 0.0, 0.0},
                {3.14159, 2.71828, 1.41421},
                {-0.5, 64.25, -0.5},
                {512.125, -32.5, 1024.75},
                {7.7, 7.7, 7.7}
            };
            w.write("constexpr uint64_t PERLIN_SEED = 1337ULL;\n");
            w.write("constexpr double PERLIN_PTS[8][3] = {\n");
            for (int i = 0; i < 8; i++) {
                w.write(String.format(Locale.US, "    {%.6f, %.6f, %.6f}%s\n", pts[i][0], pts[i][1], pts[i][2], i < 7 ? "," : ""));
            }
            w.write("};\n");
            w.write("constexpr float PERLIN_OUT[8] = {\n    ");
            for (int i = 0; i < 8; i++) {
                float val = pn.get(pts[i][0], pts[i][1], pts[i][2]);
                w.write(String.format(Locale.US, "%.8ff%s", val, i < 7 ? ", " : ""));
            }
            w.write("\n};\n\n");

            // 3. CombatRules.getDamageAfterMagicAbsorb golden samples
            float[][] magicCases = {
                {10.0f, 0.0f}, {10.0f, 4.0f}, {10.0f, 16.0f}, {10.0f, 20.0f}, {10.0f, 30.0f}, {7.5f, 12.0f}
            };
            w.write("constexpr float MAGIC_ABSORB_IN[6][2] = {\n");
            for (int i = 0; i < 6; i++) {
                w.write(String.format(Locale.US, "    {%.4ff, %.4ff}%s\n", magicCases[i][0], magicCases[i][1], i < 5 ? "," : ""));
            }
            w.write("};\n");
            w.write("constexpr float MAGIC_ABSORB_OUT[6] = { ");
            for (int i = 0; i < 6; i++) {
                float out = CombatRules.getDamageAfterMagicAbsorb(magicCases[i][0], magicCases[i][1]);
                w.write(String.format(Locale.US, "%.8ff%s", out, i < 5 ? ", " : ""));
            }
            w.write(" };\n\n");

            // 4. CombatRules.getDamageAfterAbsorb golden samples (dmg, armor, toughness)
            float[][] armorCases = {
                {7.0f, 20.0f, 8.0f},   // Diamond Sword vs Full Diamond
                {10.5f, 20.0f, 8.0f},  // Diamond Sword Crit vs Full Diamond
                {8.0f, 20.0f, 12.0f},  // Netherite Sword vs Full Netherite
                {20.0f, 15.0f, 0.0f},  // Heavy Hit vs Full Iron
                {30.0f, 20.0f, 12.0f}, // Warden Melee vs Full Netherite
                {4.0f, 7.0f, 0.0f}     // Zombie Hit vs Leather
            };
            w.write("constexpr float ARMOR_ABSORB_IN[6][3] = {\n");
            for (int i = 0; i < 6; i++) {
                w.write(String.format(Locale.US, "    {%.4ff, %.4ff, %.4ff}%s\n", armorCases[i][0], armorCases[i][1], armorCases[i][2], i < 5 ? "," : ""));
            }
            w.write("};\n");
            DamageSource dummySrc = new DamageSource(Holder.direct(new DamageType("generic", DamageScaling.ALWAYS, 0.0f)));
            w.write("constexpr float ARMOR_ABSORB_OUT[6] = { ");
            for (int i = 0; i < 6; i++) {
                float out = CombatRules.getDamageAfterAbsorb(null, armorCases[i][0], dummySrc, armorCases[i][1], armorCases[i][2]);
                w.write(String.format(Locale.US, "%.8ff%s", out, i < 5 ? ", " : ""));
            }
            w.write(" };\n\n");

            // 5. Mth.sin / Mth.cos golden samples
            float[] angles = {0.0f, 0.5f, 1.0f, 1.5707964f, 3.1415927f, -2.3f};
            w.write("constexpr float MTH_ANGLES[6] = { 0.0f, 0.5f, 1.0f, 1.5707964f, 3.1415927f, -2.3f };\n");
            w.write("constexpr float MTH_SIN_OUT[6] = { ");
            for (int i = 0; i < 6; i++) w.write(String.format(Locale.US, "%.8ff%s", Mth.sin(angles[i]), i < 5 ? ", " : ""));
            w.write(" };\n");
            w.write("constexpr float MTH_COS_OUT[6] = { ");
            for (int i = 0; i < 6; i++) w.write(String.format(Locale.US, "%.8ff%s", Mth.cos(angles[i]), i < 5 ? ", " : ""));
            w.write(" };\n\n");

            w.write("} // namespace java_golden\n} // namespace mccuda\n");
        }
        System.out.println("Generated expanded official Minecraft 26.3 JVM golden vectors -> " + outPath);
    }
}
