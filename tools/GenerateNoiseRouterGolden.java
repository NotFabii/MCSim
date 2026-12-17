import net.minecraft.SharedConstants;
import net.minecraft.core.HolderGetter;
import net.minecraft.core.HolderLookup;
import net.minecraft.core.registries.Registries;
import net.minecraft.data.registries.VanillaRegistries;
import net.minecraft.server.Bootstrap;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.levelgen.NoiseRouter;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.synth.NormalNoise;

import java.io.BufferedWriter;
import java.io.FileWriter;
import java.nio.charset.StandardCharsets;
import java.util.Locale;

public class GenerateNoiseRouterGolden {
    public static void main(String[] args) throws Exception {
        String outPath = args.length > 0 ? args[0] : "noiserouter_golden.hpp";
        SharedConstants.tryDetectVersion();
        Bootstrap.bootStrap();
        HolderLookup.Provider lookup = VanillaRegistries.createWorldLookup();
        HolderGetter<NormalNoise> noises = lookup.lookupOrThrow(Registries.NOISE);
        HolderGetter<NoiseGeneratorSettings> settings = lookup.lookupOrThrow(Registries.NOISE_SETTINGS);

        long seed = -4530634556500121041L;
        NoiseGeneratorSettings owSet = settings.getOrThrow(NoiseGeneratorSettings.OVERWORLD).value();
        NoiseGeneratorSettings neSet = settings.getOrThrow(NoiseGeneratorSettings.NETHER).value();
        NoiseGeneratorSettings enSet = settings.getOrThrow(NoiseGeneratorSettings.END).value();

        RandomState owRS = RandomState.create(noises, seed, owSet);
        RandomState neRS = RandomState.create(noises, seed, neSet);
        RandomState enRS = RandomState.create(noises, seed, enSet);

        NoiseRouter owR = owSet.noiseRouter();
        NoiseRouter neR = neSet.noiseRouter();
        NoiseRouter enR = enSet.noiseRouter();

        int[][] owPts = {
            {0, 64, 0},
            {16, 72, -32},
            {-128, 40, 256},
            {512, 96, -400},
            {32, 0, 48},
            {-64, -32, -64},
            {200, 120, 150},
            {-300, 60, 80},
            {1024, 68, -512},
            {7, 50, 13},
            {-19, 85, 41},
            {64, 24, 64}
        };
        int[][] nePts = {
            {0, 64, 0},
            {32, 32, 48},
            {-64, 96, 128},
            {120, 48, -80},
            {16, 16, 16},
            {-40, 110, -40}
        };
        int[][] enPts = {
            {0, 60, 0},
            {48, 56, -32},
            {128, 64, 0},
            {1200, 60, -800},
            {-1500, 56, 1100},
            {24, 32, 24}
        };

        try (BufferedWriter w = new BufferedWriter(new FileWriter(outPath, StandardCharsets.UTF_8))) {
            w.write("#pragma once\n");
            w.write("// AUTO-GENERATED LIVE MC 26.3 JVM NoiseRouter GOLDEN VECTORS (Overworld + Nether + The End)\n");
            w.write("#include <cstdint>\n\n");
            w.write("namespace mccuda {\nnamespace nr_golden {\n\n");
            w.write(String.format(Locale.US, "constexpr int64_t TEST_SEED = %dLL;\n\n", seed));

            w.write("struct OwSample { int x, y, z; float cont, eros, ridge, temp, veg, depth, final_d; };\n");
            w.write("constexpr int NUM_OW_SAMPLES = " + owPts.length + ";\n");
            w.write("constexpr OwSample OW_SAMPLES[NUM_OW_SAMPLES] = {\n");
            for (int i = 0; i < owPts.length; i++) {
                int x = owPts[i][0], y = owPts[i][1], z = owPts[i][2];
                float c = owRS.sampleBlockValueUncached(owR.continents(), x, y, z);
                float e = owRS.sampleBlockValueUncached(owR.erosion(), x, y, z);
                float r = owRS.sampleBlockValueUncached(owR.ridges(), x, y, z);
                float t = owRS.sampleBlockValueUncached(owR.temperature(), x, y, z);
                float v = owRS.sampleBlockValueUncached(owR.vegetation(), x, y, z);
                float dp = owRS.sampleBlockValueUncached(owR.depth(), x, y, z);
                float fd = owRS.sampleBlockValueUncached(owR.finalDensity(), x, y, z);
                w.write(String.format(Locale.US,
                    "    {%d, %d, %d, %.7ff, %.7ff, %.7ff, %.7ff, %.7ff, %.7ff, %.7ff}%s\n",
                    x, y, z, c, e, r, t, v, dp, fd, i + 1 < owPts.length ? "," : ""));
            }
            w.write("};\n\n");

            w.write("struct DimSample { int x, y, z; float final_d, extra; };\n");
            w.write("constexpr int NUM_NE_SAMPLES = " + nePts.length + ";\n");
            w.write("constexpr DimSample NE_SAMPLES[NUM_NE_SAMPLES] = {\n");
            for (int i = 0; i < nePts.length; i++) {
                int x = nePts[i][0], y = nePts[i][1], z = nePts[i][2];
                float fd = neRS.sampleBlockValueUncached(neR.finalDensity(), x, y, z);
                float tp = neRS.sampleBlockValueUncached(neR.temperature(), x, y, z);
                w.write(String.format(Locale.US,
                    "    {%d, %d, %d, %.7ff, %.7ff}%s\n",
                    x, y, z, fd, tp, i + 1 < nePts.length ? "," : ""));
            }
            w.write("};\n\n");

            w.write("constexpr int NUM_EN_SAMPLES = " + enPts.length + ";\n");
            w.write("constexpr DimSample EN_SAMPLES[NUM_EN_SAMPLES] = {\n");
            for (int i = 0; i < enPts.length; i++) {
                int x = enPts[i][0], y = enPts[i][1], z = enPts[i][2];
                float fd = enRS.sampleBlockValueUncached(enR.finalDensity(), x, y, z);
                float isl = enRS.sampleBlockValueUncached(enR.erosion(), x, y, z);
                w.write(String.format(Locale.US,
                    "    {%d, %d, %d, %.7ff, %.7ff}%s\n",
                    x, y, z, fd, isl, i + 1 < enPts.length ? "," : ""));
            }
            w.write("};\n\n");
            w.write("} // namespace nr_golden\n} // namespace mccuda\n");
        }
        System.out.println("Wrote live MC 26.3 NoiseRouter golden vectors -> " + outPath);
    }
}
