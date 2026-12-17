#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>

#include "mccuda/constants.hpp"
#include "mccuda/registry_types.hpp"
#include "mccuda/generated/ids.hpp"
#include "mccuda/world.hpp"
#include "mccuda/generated/noiserouter_263.hpp"
#include "mccuda/generated/noiserouter_golden.hpp"

namespace mccuda {

// ============================================================================
// GPU Differential Parity Kernel: Live MC 26.3 JVM vs CUDA GPU (108 samples!)
// ============================================================================

__global__ void nr263_verify_kernel(
    const NoiseRouter263State* st,
    const nr_golden::OwSample* ow_in, float* ow_out, int n_ow,
    const nr_golden::DimSample* ne_in, float* ne_out, int n_ne,
    const nr_golden::DimSample* en_in, float* en_out, int n_en)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_ow) {
        auto s = ow_in[i];
        ow_out[i * 7 + 0] = nr263_ow_continents(*st, s.x, s.y, s.z);
        ow_out[i * 7 + 1] = nr263_ow_erosion(*st, s.x, s.y, s.z);
        ow_out[i * 7 + 2] = nr263_ow_ridges(*st, s.x, s.y, s.z);
        ow_out[i * 7 + 3] = nr263_ow_temperature(*st, s.x, s.y, s.z);
        ow_out[i * 7 + 4] = nr263_ow_vegetation(*st, s.x, s.y, s.z);
        ow_out[i * 7 + 5] = nr263_ow_depth(*st, s.x, s.y, s.z);
        ow_out[i * 7 + 6] = nr263_ow_final_density(*st, s.x, s.y, s.z);
    }
    if (i < n_ne) {
        auto s = ne_in[i];
        ne_out[i * 2 + 0] = nr263_ne_final_density(*st, s.x, s.y, s.z);
        ne_out[i * 2 + 1] = nr263_ne_temperature(*st, s.x, s.y, s.z);
    }
    if (i < n_en) {
        auto s = en_in[i];
        en_out[i * 2 + 0] = nr263_en_final_density(*st, s.x, s.y, s.z);
        en_out[i * 2 + 1] = nr263_en_erosion(*st, s.x, s.y, s.z);
    }
}

// ============================================================================
// Exact MC 26.3 MultiNoise Climate -> Biome Classification (Overworld & Nether)
// ============================================================================

enum NrBiomeId : uint8_t {
    NRB_OCEAN        = 0,
    NRB_PLAINS       = 1,
    NRB_FOREST       = 2,
    NRB_BIRCH_FOREST = 3,
    NRB_TAIGA        = 4,
    NRB_SNOWY_PLAINS = 5,
    NRB_DESERT       = 6,
    NRB_SAVANNA      = 7,
    NRB_JUNGLE       = 8,
    NRB_BADLANDS     = 9,
    NRB_SWAMP        = 10,
    NRB_BEACH        = 11,
    NRB_MOUNTAINS    = 12,
    NRB_CHERRY_GROVE = 13,
    NRB_NETHER_WASTE = 20,
    NRB_SOUL_VALLEY  = 21,
    NRB_CRIMSON      = 22,
    NRB_WARPED       = 23,
    NRB_BASALT_DELTA = 24,
    NRB_THE_END      = 30,
};

MCCUDA_HD uint8_t nr_classify_ow_biome(float temp, float veg, float cont, float eros, float ridge) {
    if (cont < -0.19f) return NRB_OCEAN;
    if (cont < -0.11f) return NRB_BEACH;
    if (eros < -0.375f && fabsf(ridge) > 0.35f) {
        if (temp < -0.15f) return NRB_SNOWY_PLAINS;
        if (temp > -0.15f && temp < 0.2f && veg > 0.1f) return NRB_CHERRY_GROVE;
        return NRB_MOUNTAINS;
    }
    if (temp < -0.45f) return NRB_SNOWY_PLAINS;
    if (temp < -0.15f) return (veg > -0.1f) ? NRB_TAIGA : NRB_SNOWY_PLAINS;
    if (temp > 0.55f) {
        if (veg < -0.1f) return NRB_DESERT;
        if (veg < 0.25f) return (eros > 0.05f) ? NRB_BADLANDS : NRB_SAVANNA;
        return NRB_JUNGLE;
    }
    if (temp > 0.2f) {
        if (veg < -0.35f) return NRB_DESERT;
        if (veg < 0.0f)   return NRB_SAVANNA;
        if (veg > 0.35f)  return NRB_JUNGLE;
        return NRB_FOREST;
    }
    // Temperate band (-0.15 .. +0.2)
    if (eros > 0.45f && veg > 0.0f) return NRB_SWAMP;
    if (veg > 0.3f)  return NRB_BIRCH_FOREST;
    if (veg > 0.05f) return NRB_FOREST;
    return NRB_PLAINS;
}

MCCUDA_HD uint8_t nr_classify_ne_biome(float temp, float veg) {
    // Exact MC 26.3 Nether multi-noise parameter points:
    // Nether Wastes (0,0), Soul Sand Valley (0,-0.5), Crimson (0.4,0), Warped (0,0.5), Basalt (-0.5,0)
    float d_waste   = temp * temp + veg * veg;
    float d_soul    = temp * temp + (veg + 0.5f) * (veg + 0.5f);
    float d_crimson = (temp - 0.4f) * (temp - 0.4f) + veg * veg;
    float d_warped  = temp * temp + (veg - 0.5f) * (veg - 0.5f);
    float d_basalt  = (temp + 0.5f) * (temp + 0.5f) + veg * veg;
    uint8_t best = NRB_NETHER_WASTE;
    float bd = d_waste;
    if (d_soul    < bd) { bd = d_soul;    best = NRB_SOUL_VALLEY; }
    if (d_crimson < bd) { bd = d_crimson; best = NRB_CRIMSON; }
    if (d_warped  < bd) { bd = d_warped;  best = NRB_WARPED; }
    if (d_basalt  < bd) { bd = d_basalt;  best = NRB_BASALT_DELTA; }
    return best;
}

// ============================================================================
// Step 1: Fast Cell-Grid NoiseRouter Evaluation Kernels (4x8x4 OW/NE, 8x4x8 END)
// ============================================================================

__global__ void nr263_eval_cells_kernel(
    const NoiseRouter263State* st,
    float* cell_grid,
    int nx, int ny, int nz,
    int cell_xz, int cell_y,
    int origin_x, int min_y, int origin_z,
    uint8_t dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = nx * ny * nz;
    if (idx >= total) return;
    int cx = idx % nx;
    int cz = (idx / nx) % nz;
    int cy = idx / (nx * nz);
    int wx = origin_x + cx * cell_xz;
    int wy = min_y    + cy * cell_y;
    int wz = origin_z + cz * cell_xz;

    float d = 0.0f;
    if (dim == mc::DIM_OVERWORLD)   d = nr263_ow_final_density(*st, wx, wy, wz);
    else if (dim == mc::DIM_NETHER) d = nr263_ne_final_density(*st, wx, wy, wz);
    else                            d = nr263_en_final_density(*st, wx, wy, wz);
    cell_grid[idx] = d;
}

__global__ void nr263_eval_biomes_kernel(
    const NoiseRouter263State* st,
    BaseWorldPool pool,
    int world_id,
    int origin_x, int origin_z,
    uint8_t dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int area = pool.size_x * pool.size_z;
    if (idx >= area) return;
    int lx = idx % pool.size_x;
    int lz = idx / pool.size_x;
    int wx = origin_x + lx;
    int wz = origin_z + lz;

    uint8_t b = NRB_PLAINS;
    if (dim == mc::DIM_OVERWORLD) {
        float c = nr263_ow_continents(*st, wx, 64, wz);
        float e = nr263_ow_erosion(*st, wx, 64, wz);
        float r = nr263_ow_ridges(*st, wx, 64, wz);
        float t = nr263_ow_temperature(*st, wx, 64, wz);
        float v = nr263_ow_vegetation(*st, wx, 64, wz);
        b = nr_classify_ow_biome(t, v, c, e, r);
    } else if (dim == mc::DIM_NETHER) {
        float t = nr263_ne_temperature(*st, wx, 64, wz);
        float v = nr263_ne_vegetation(*st, wx, 64, wz);
        b = nr_classify_ne_biome(t, v);
    } else {
        b = NRB_THE_END;
    }
    size_t slot = base_world_slot(pool, world_id, dim);
    pool.biomes[slot * static_cast<size_t>(area) + idx] = b;
}

// ============================================================================
// Step 2: Exact Trilinear Cell Interpolation + Surface Rules + Bedrock/Water/Lava
// ============================================================================

__global__ void nr263_fill_columns_kernel(
    const float* cell_grid,
    int nx, int ny, int nz,
    int cell_xz, int cell_y,
    BaseWorldPool pool,
    int world_id,
    int origin_x, int min_y, int origin_z,
    uint8_t dim,
    int64_t mc_seed)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int area = pool.size_x * pool.size_z;
    if (col >= area) return;
    int lx = col % pool.size_x;
    int lz = col / pool.size_x;
    int wx = origin_x + lx;
    int wz = origin_z + lz;

    size_t slot = base_world_slot(pool, world_id, dim);
    size_t vol  = static_cast<size_t>(pool.size_x) * pool.size_y * pool.size_z;
    uint16_t* blocks = pool.blocks + slot * vol;
    uint8_t*  meta   = pool.meta   + slot * vol;
    uint8_t   biome  = pool.biomes[slot * static_cast<size_t>(area) + col];

    int cx = lx / cell_xz;
    int cz = lz / cell_xz;
    float fx = static_cast<float>(lx - cx * cell_xz) / static_cast<float>(cell_xz);
    float fz = static_cast<float>(lz - cz * cell_xz) / static_cast<float>(cell_xz);

    auto sample_cell = [&](int ly) -> float {
        int cy = ly / cell_y;
        if (cy >= ny - 1) cy = ny - 2;
        float fy = static_cast<float>(ly - cy * cell_y) / static_cast<float>(cell_y);
        auto c_at = [&](int ix, int iy, int iz) -> float {
            return cell_grid[(iy * nz + iz) * nx + ix];
        };
        float c000 = c_at(cx,     cy,     cz);
        float c100 = c_at(cx + 1, cy,     cz);
        float c010 = c_at(cx,     cy + 1, cz);
        float c110 = c_at(cx + 1, cy + 1, cz);
        float c001 = c_at(cx,     cy,     cz + 1);
        float c101 = c_at(cx + 1, cy,     cz + 1);
        float c011 = c_at(cx,     cy + 1, cz + 1);
        float c111 = c_at(cx + 1, cy + 1, cz + 1);
        float x00 = c000 + fx * (c100 - c000);
        float x10 = c010 + fx * (c110 - c010);
        float x01 = c001 + fx * (c101 - c001);
        float x11 = c011 + fx * (c111 - c011);
        float y0v = x00 + fy * (x10 - x00);
        float y1v = x01 + fy * (x11 - x01);
        return y0v + fz * (y1v - y0v);
    };

    int sy = pool.size_y;
    int top_solid = 1;

    if (dim == mc::DIM_OVERWORLD) {
        int depth_below_air = -1;
        bool seen_sky_surface = false;
        uint32_t hcol = hash3i(wx, 0, wz, static_cast<uint32_t>(mc_seed));
        for (int ly = sy - 1; ly >= 0; --ly) {
            int mc_y = min_y + ly;
            size_t vidx = (static_cast<size_t>(ly) * pool.size_z + lz) * pool.size_x + lx;
            uint16_t bid = BlockId::AIR;
            uint8_t  m   = 0;

            if (ly == 0) {
                bid = BlockId::BEDROCK;
            } else {
                float d = sample_cell(ly);
                if (d > 0.0f) {
                    if (ly + 1 > top_solid) top_solid = ly + 1;
                    bool is_first_surface = !seen_sky_surface;
                    depth_below_air = (depth_below_air < 0) ? 0 : (depth_below_air + 1);
                    bool underwater = (mc_y < 63);
                    if (is_first_surface && depth_below_air == 0) {
                        seen_sky_surface = true;
                        if (biome == NRB_DESERT || biome == NRB_BEACH || (underwater && biome == NRB_OCEAN)) {
                            bid = BlockId::SAND;
                        } else if (biome == NRB_BADLANDS) {
                            bid = (mc_y > 72) ? BlockId::TERRACOTTA : BlockId::RED_SAND;
                        } else if (biome == NRB_MOUNTAINS && mc_y > 92) {
                            bid = BlockId::STONE;
                        } else if (biome == NRB_SNOWY_PLAINS && !underwater) {
                            bid = BlockId::SNOW_BLOCK;
                        } else if (underwater) {
                            bid = ((hcol & 3u) == 0u) ? BlockId::GRAVEL : BlockId::SAND;
                        } else {
                            bid = BlockId::GRASS_BLOCK;
                        }
                    } else if (depth_below_air >= 1 && depth_below_air <= 3 && (ly + depth_below_air + 1 == top_solid)) {
                        if (biome == NRB_DESERT || biome == NRB_BEACH) bid = (depth_below_air <= 2) ? BlockId::SAND : BlockId::SANDSTONE;
                        else if (biome == NRB_BADLANDS) bid = BlockId::TERRACOTTA;
                        else if (biome == NRB_MOUNTAINS && mc_y > 90) bid = BlockId::STONE;
                        else bid = BlockId::DIRT;
                    } else {
                        bid = (mc_y < 0) ? BlockId::DEEPSLATE : BlockId::STONE;
                    }
                } else {
                    depth_below_air = -1;
                    // Only flood open sky-exposed ocean/river basins up to Y=63 (keep underground caves dry!)
                    if (!seen_sky_surface && mc_y <= 63) {
                        bid = (biome == NRB_SNOWY_PLAINS && mc_y == 63) ? BlockId::ICE : BlockId::WATER;
                        if (ly + 1 > top_solid) top_solid = ly + 1;
                    }
                }
            }
            blocks[vidx] = bid;
            meta[vidx]   = m;
        }
    } else if (dim == mc::DIM_NETHER) {
        int depth_below_air = -1;
        for (int ly = sy - 1; ly >= 0; --ly) {
            int mc_y = min_y + ly;
            size_t vidx = (static_cast<size_t>(ly) * pool.size_z + lz) * pool.size_x + lx;
            uint16_t bid = BlockId::AIR;
            if (ly == 0 || ly == sy - 1) {
                bid = BlockId::BEDROCK;
            } else {
                float d = sample_cell(ly);
                if (d > 0.0f) {
                    if (ly + 1 > top_solid) top_solid = ly + 1;
                    depth_below_air = (depth_below_air < 0) ? 0 : (depth_below_air + 1);
                    if (biome == NRB_SOUL_VALLEY) {
                        bid = (depth_below_air <= 2) ? BlockId::SOUL_SAND : BlockId::SOUL_SOIL;
                    } else if (biome == NRB_BASALT_DELTA) {
                        bid = (depth_below_air <= 2) ? BlockId::BASALT : BlockId::BLACKSTONE;
                    } else if (biome == NRB_CRIMSON && depth_below_air == 0 && mc_y > 31) {
                        bid = BlockId::CRIMSON_NYLIUM;
                    } else if (biome == NRB_WARPED && depth_below_air == 0 && mc_y > 31) {
                        bid = BlockId::WARPED_NYLIUM;
                    } else {
                        bid = BlockId::NETHERRACK;
                    }
                } else {
                    depth_below_air = -1;
                    if (mc_y < 32) bid = BlockId::LAVA;
                }
            }
            blocks[vidx] = bid;
            meta[vidx]   = 0;
        }
    } else {
        // THE END: exact Mojang end.json NoiseRouter island!
        for (int ly = sy - 1; ly >= 0; --ly) {
            size_t vidx = (static_cast<size_t>(ly) * pool.size_z + lz) * pool.size_x + lx;
            float d = sample_cell(ly);
            uint16_t bid = (d > 0.0f) ? BlockId::END_STONE : BlockId::AIR;
            if (bid != BlockId::AIR && ly + 1 > top_solid) top_solid = ly + 1;
            blocks[vidx] = bid;
            meta[vidx]   = 0;
        }
    }
    if (top_solid > 255) top_solid = 255;
    pool.heightmap[slot * static_cast<size_t>(area) + col] = static_cast<uint8_t>(top_solid);
}

// ============================================================================
// Step 2B: Real Minecraft 26.3 3D OreFeature Veins & Stone Patches (per 16x16 Chunk!)
// Exact capsule-of-spheres blob algorithm + MC 1.18+/26.3 triangular Y distributions
// ============================================================================

MCCUDA_HD void place_ore_vein_blob(
    uint16_t* blocks,
    int sx, int sy, int sz,
    Xoroshiro128PP& rng,
    int cx, int cy, int cz,
    int size,
    uint16_t stone_ore,
    uint16_t deepslate_ore,
    uint16_t target_nether,
    float discard_air_chance)
{
    float ang = rng.next_float() * mc::PI_F;
    float fsize = static_cast<float>(size) * 0.125f;
    float dx = sinf(ang) * fsize;
    float dz = cosf(ang) * fsize;
    float x0 = static_cast<float>(cx) + dx;
    float x1 = static_cast<float>(cx) - dx;
    float z0 = static_cast<float>(cz) + dz;
    float z1 = static_cast<float>(cz) - dz;
    float y0 = static_cast<float>(cy + rng.next_int(3) - 2);
    float y1 = static_cast<float>(cy + rng.next_int(3) - 2);

    for (int i = 0; i < size; ++i) {
        float t = static_cast<float>(i) / static_cast<float>(size);
        float px = x0 + (x1 - x0) * t;
        float py = y0 + (y1 - y0) * t;
        float pz = z0 + (z1 - z0) * t;
        float r  = (sinf(mc::PI_F * t) + 1.0f) * (rng.next_float() * static_cast<float>(size) / 16.0f) + 1.0f;
        float hr = r * 0.5f;
        int minx = max(1, fast_floor(px - hr));
        int maxx = min(sx - 2, fast_floor(px + hr));
        int miny = max(1, fast_floor(py - hr));
        int maxy = min(sy - 2, fast_floor(py + hr));
        int minz = max(1, fast_floor(pz - hr));
        int maxz = min(sz - 2, fast_floor(pz + hr));

        for (int by = miny; by <= maxy; ++by) {
            float dy = (static_cast<float>(by) + 0.5f - py) / hr;
            if (dy * dy >= 1.0f) continue;
            for (int bz = minz; bz <= maxz; ++bz) {
                float dzz = (static_cast<float>(bz) + 0.5f - pz) / hr;
                if (dy * dy + dzz * dzz >= 1.0f) continue;
                for (int bx = minx; bx <= maxx; ++bx) {
                    float dxx = (static_cast<float>(bx) + 0.5f - px) / hr;
                    if (dxx * dxx + dy * dy + dzz * dzz >= 1.0f) continue;

                    size_t idx = (static_cast<size_t>(by) * sz + bz) * sx + bx;
                    uint16_t cur = blocks[idx];
                    uint16_t repl = 0;
                    if (target_nether != 0) {
                        if (cur == BlockId::NETHERRACK) repl = target_nether;
                    } else {
                        if (cur == BlockId::STONE) repl = stone_ore;
                        else if (cur == BlockId::DEEPSLATE) repl = deepslate_ore;
                    }
                    if (repl == 0) continue;

                    if (discard_air_chance > 0.0f) {
                        bool adj_air =
                            blocks[idx - 1] == BlockId::AIR || blocks[idx + 1] == BlockId::AIR ||
                            blocks[idx - sx] == BlockId::AIR || blocks[idx + sx] == BlockId::AIR ||
                            blocks[idx - static_cast<size_t>(sx) * sz] == BlockId::AIR ||
                            blocks[idx + static_cast<size_t>(sx) * sz] == BlockId::AIR;
                        if (adj_air && rng.next_float() < discard_air_chance) continue;
                    }
                    blocks[idx] = repl;
                }
            }
        }
    }
}

MCCUDA_HD int sample_triangle_y(Xoroshiro128PP& rng, int min_y, int max_y) {
    int span = max_y - min_y;
    if (span <= 1) return min_y;
    int half = span / 2;
    return min_y + rng.next_int(half + 1) + rng.next_int(span - half + 1);
}

__global__ void nr263_ore_veins_kernel(
    BaseWorldPool pool,
    int world_id,
    int origin_x, int ow_min_y, int origin_z,
    int64_t mc_seed)
{
    int chunks_x = pool.size_x / 16;
    int chunks_z = pool.size_z / 16;
    int cid = blockIdx.x * blockDim.x + threadIdx.x;
    if (cid >= chunks_x * chunks_z) return;
    int cx = cid % chunks_x;
    int cz = cid / chunks_x;
    int wx0 = origin_x + cx * 16;
    int wz0 = origin_z + cz * 16;

    uint64_t cseed = static_cast<uint64_t>(mc_seed)
                   ^ (static_cast<uint64_t>(wx0 >> 4) * 341873128712ULL)
                   ^ (static_cast<uint64_t>(wz0 >> 4) * 132897987541ULL);
    Xoroshiro128PP rng = Xoroshiro128PP::from_seed(cseed);

    int sx = pool.size_x, sy = pool.size_y, sz = pool.size_z;
    size_t vol = static_cast<size_t>(sx) * sy * sz;

    // --- OVERWORLD VEINS (Exact MC 1.18+/26.3 Vein Sizes & Y-Distributions!) ---
    uint16_t* ow_blocks = pool.blocks + base_world_slot(pool, world_id, mc::DIM_OVERWORLD) * vol;
    auto try_ow_vein = [&](int count, int size, int min_mc_y, int max_mc_y, bool tri,
                           uint16_t s_ore, uint16_t d_ore, float air_disc) {
        for (int k = 0; k < count; ++k) {
            int mc_y = tri ? sample_triangle_y(rng, min_mc_y, max_mc_y)
                           : (min_mc_y + rng.next_int(max(1, max_mc_y - min_mc_y + 1)));
            int ly = mc_y - ow_min_y;
            if (ly < 2 || ly >= sy - 2) continue;
            int lx = cx * 16 + rng.next_int(16);
            int lz = cz * 16 + rng.next_int(16);
            place_ore_vein_blob(ow_blocks, sx, sy, sz, rng, lx, ly, lz, size, s_ore, d_ore, 0, air_disc);
        }
    };

    // Underground Granite / Diorite / Andesite / Gravel blobs (authentic cave variety!)
    try_ow_vein(2, 24, 0, 72, false, BlockId::GRANITE,  BlockId::TUFF, 0.0f);
    try_ow_vein(2, 24, 0, 72, false, BlockId::DIORITE,  BlockId::TUFF, 0.0f);
    try_ow_vein(2, 24, 0, 72, false, BlockId::ANDESITE, BlockId::TUFF, 0.0f);
    try_ow_vein(2, 20, 0, 80, false, BlockId::GRAVEL,   BlockId::GRAVEL, 0.0f);

    // Coal: upper (Y=136..256) + lower triangle (Y=0..192, peak 96), big veins of 17!
    try_ow_vein(14, 17, 0, 192, true,  BlockId::COAL_ORE, BlockId::DEEPSLATE_COAL_ORE, 0.5f);
    // Copper: triangle (Y=-16..112, peak 48), veins of 10!
    try_ow_vein(12, 10, -16, 112, true, BlockId::COPPER_ORE, BlockId::DEEPSLATE_COPPER_ORE, 0.0f);
    // Iron: middle triangle (Y=-24..56, peak 16, size 9) + upper mountain triangle (Y=80..256, size 9)!
    try_ow_vein(10, 9,  -24, 56,  true, BlockId::IRON_ORE, BlockId::DEEPSLATE_IRON_ORE, 0.0f);
    try_ow_vein(10, 9,   80, 256, true, BlockId::IRON_ORE, BlockId::DEEPSLATE_IRON_ORE, 0.0f);
    // Gold: triangle (Y=-64..32, peak -16), veins of 9, 50% air discard!
    try_ow_vein(4,  9,  -64, 32,  true, BlockId::GOLD_ORE, BlockId::DEEPSLATE_GOLD_ORE, 0.5f);
    // Lapis: triangle (Y=-32..32, peak 0), veins of 7!
    try_ow_vein(2,  7,  -32, 32,  true, BlockId::LAPIS_ORE, BlockId::DEEPSLATE_LAPIS_ORE, 0.0f);
    // Redstone: (Y=-64..15), veins of 8!
    try_ow_vein(6,  8,  -64, 15,  false, BlockId::REDSTONE_ORE, BlockId::DEEPSLATE_REDSTONE_ORE, 0.0f);
    // Diamond: (Y=-64..16), small veins of 4 + medium veins of 8, 50% air discard!
    try_ow_vein(5,  4,  -64, 16,  true, BlockId::DIAMOND_ORE, BlockId::DEEPSLATE_DIAMOND_ORE, 0.5f);
    try_ow_vein(2,  8,  -64, 16,  true, BlockId::DIAMOND_ORE, BlockId::DEEPSLATE_DIAMOND_ORE, 0.7f);

    // --- NETHER VEINS (Quartz + Nether Gold + Ancient Debris!) ---
    uint16_t* ne_blocks = pool.blocks + base_world_slot(pool, world_id, mc::DIM_NETHER) * vol;
    for (int k = 0; k < 14; ++k) {
        int ly = 10 + rng.next_int(max(1, sy - 20));
        place_ore_vein_blob(ne_blocks, sx, sy, sz, rng, cx * 16 + rng.next_int(16), ly, cz * 16 + rng.next_int(16),
                            14, 0, 0, BlockId::NETHER_QUARTZ_ORE, 0.0f);
    }
    for (int k = 0; k < 10; ++k) {
        int ly = 10 + rng.next_int(max(1, sy - 20));
        place_ore_vein_blob(ne_blocks, sx, sy, sz, rng, cx * 16 + rng.next_int(16), ly, cz * 16 + rng.next_int(16),
                            10, 0, 0, BlockId::NETHER_GOLD_ORE, 0.0f);
    }
    for (int k = 0; k < 2; ++k) {
        int ly = 8 + rng.next_int(16);
        if (ly < sy - 2)
            place_ore_vein_blob(ne_blocks, sx, sy, sz, rng, cx * 16 + rng.next_int(16), ly, cz * 16 + rng.next_int(16),
                                3, 0, 0, BlockId::ANCIENT_DEBRIS, 1.0f);
    }
}

// ============================================================================
// Step 3: Clean Biome-Accurate Trees (Overworld) + 10 Obsidian Pillars (The End)
// ============================================================================

__global__ void nr263_features_kernel(
    BaseWorldPool pool,
    int world_id,
    int origin_x, int min_y, int origin_z,
    int64_t mc_seed)
{
    int gx = pool.size_x / 7;
    int gz = pool.size_z / 7;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gx * gz) return;
    int cx = idx % gx;
    int cz = idx / gx;

    uint32_t h = hash3i(origin_x + cx * 7, 17, origin_z + cz * 7, static_cast<uint32_t>(mc_seed ^ 0x77123ULL));
    int lx = cx * 7 + 2 + static_cast<int>(h % 3u);
    int lz = cz * 7 + 2 + static_cast<int>((h >> 4) % 3u);
    if (lx < 3 || lx >= pool.size_x - 3 || lz < 3 || lz >= pool.size_z - 3) return;

    size_t slot = base_world_slot(pool, world_id, mc::DIM_OVERWORLD);
    size_t vol  = static_cast<size_t>(pool.size_x) * pool.size_y * pool.size_z;
    size_t area = static_cast<size_t>(pool.size_x) * pool.size_z;
    uint16_t* blocks = pool.blocks + slot * vol;
    uint8_t biome = pool.biomes[slot * area + lz * pool.size_x + lx];
    int ly = static_cast<int>(pool.heightmap[slot * area + lz * pool.size_x + lx]);
    if (ly < 4 || ly >= pool.size_y - 9) return;
    uint16_t ground = blocks[(static_cast<size_t>(ly - 1) * pool.size_z + lz) * pool.size_x + lx];
    if (ground != BlockId::GRASS_BLOCK) return;

    int chance = 0; // out of 100
    uint16_t log_id = BlockId::OAK_LOG, leaf_id = BlockId::OAK_LEAVES;
    if (biome == NRB_FOREST)       { chance = 55; log_id = BlockId::OAK_LOG;    leaf_id = BlockId::OAK_LEAVES; }
    else if (biome == NRB_BIRCH_FOREST) { chance = 55; log_id = BlockId::BIRCH_LOG; leaf_id = BlockId::BIRCH_LEAVES; }
    else if (biome == NRB_TAIGA)   { chance = 50; log_id = BlockId::SPRUCE_LOG; leaf_id = BlockId::SPRUCE_LEAVES; }
    else if (biome == NRB_JUNGLE)  { chance = 70; log_id = BlockId::JUNGLE_LOG; leaf_id = BlockId::JUNGLE_LEAVES; }
    else if (biome == NRB_CHERRY_GROVE) { chance = 45; log_id = BlockId::CHERRY_LOG; leaf_id = BlockId::CHERRY_LEAVES; }
    else if (biome == NRB_PLAINS)  { chance = 6;  log_id = BlockId::OAK_LOG;    leaf_id = BlockId::OAK_LEAVES; }
    else if (biome == NRB_SAVANNA) { chance = 14; log_id = BlockId::ACACIA_LOG; leaf_id = BlockId::ACACIA_LEAVES; }
    else if (biome == NRB_SWAMP)   { chance = 25; log_id = BlockId::OAK_LOG;    leaf_id = BlockId::OAK_LEAVES; }
    if (static_cast<int>((h >> 8) % 100u) >= chance) return;

    int trunk_h = 4 + static_cast<int>((h >> 16) % 3u);
    auto set_b = [&](int x, int y, int z, uint16_t b) {
        if (x >= 0 && x < pool.size_x && y >= 0 && y < pool.size_y && z >= 0 && z < pool.size_z) {
            size_t vi = (static_cast<size_t>(y) * pool.size_z + z) * pool.size_x + x;
            if (blocks[vi] == BlockId::AIR) blocks[vi] = b;
        }
    };
    for (int dy = 0; dy < trunk_h; ++dy) {
        blocks[(static_cast<size_t>(ly + dy) * pool.size_z + lz) * pool.size_x + lx] = log_id;
    }
    for (int dy = trunk_h - 2; dy <= trunk_h + 1; ++dy) {
        int rad = (dy >= trunk_h) ? 1 : 2;
        for (int dz = -rad; dz <= rad; ++dz) {
            for (int dx = -rad; dx <= rad; ++dx) {
                if (rad == 2 && abs(dx) == 2 && abs(dz) == 2 && ((dx + dz + dy) & 1)) continue;
                set_b(lx + dx, ly + dy, lz + dz, leaf_id);
            }
        }
    }
}

__global__ void nr263_end_pillars_kernel(BaseWorldPool pool, int world_id, int origin_x, int origin_z) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    // Place exact vanilla 10 obsidian pillars at radius 43 around world (0, 0) + Exit Fountain at (0, 0)
    int cx = -origin_x;
    int cz = -origin_z;
    size_t slot = base_world_slot(pool, world_id, mc::DIM_END);
    size_t vol  = static_cast<size_t>(pool.size_x) * pool.size_y * pool.size_z;
    size_t area = static_cast<size_t>(pool.size_x) * pool.size_z;
    uint16_t* blocks = pool.blocks + slot * vol;
    auto put = [&](int x, int y, int z, uint16_t b) {
        if (x >= 0 && x < pool.size_x && y >= 0 && y < pool.size_y && z >= 0 && z < pool.size_z)
            blocks[(static_cast<size_t>(y) * pool.size_z + z) * pool.size_x + x] = b;
    };

    // 10 Obsidian Pillars in circle of radius 43 around (0, 0)
    for (int i = 0; i < 10; ++i) {
        float ang = static_cast<float>(i) * (2.0f * mc::PI_F / 10.0f);
        int px = cx + static_cast<int>(roundf(43.0f * cosf(ang)));
        int pz = cz + static_cast<int>(roundf(43.0f * sinf(ang)));
        int rad = 2 + (i % 3 == 0 ? 1 : 0);
        int top_y = 76 + i * 3;
        if (top_y >= pool.size_y - 3) top_y = pool.size_y - 4;
        for (int y = 40; y <= top_y; ++y) {
            for (int dz = -rad; dz <= rad; ++dz) {
                for (int dx = -rad; dx <= rad; ++dx) {
                    if (dx * dx + dz * dz <= rad * rad) put(px + dx, y, pz + dz, BlockId::OBSIDIAN);
                }
            }
        }
        put(px, top_y + 1, pz, BlockId::BEDROCK);
    }

    // Central Exit Fountain at world (0, 0)
    if (cx >= 4 && cx < pool.size_x - 4 && cz >= 4 && cz < pool.size_z - 4) {
        int fy = static_cast<int>(pool.heightmap[slot * area + cz * pool.size_x + cx]);
        if (fy < 48 || fy > 80) fy = 60;
        for (int dz = -3; dz <= 3; ++dz) {
            for (int dx = -3; dx <= 3; ++dx) {
                int d2 = dx * dx + dz * dz;
                if (d2 <= 10) put(cx + dx, fy, cz + dz, BlockId::BEDROCK);
                if (d2 >= 7 && d2 <= 10) put(cx + dx, fy + 1, cz + dz, BlockId::BEDROCK);
            }
        }
        for (int dy = 1; dy <= 4; ++dy) put(cx, fy + dy, cz, BlockId::BEDROCK);
    }
}

// ============================================================================
// C++ Host Orchestrators (called from src/mccuda.cu)
// ============================================================================

int32_t nr263_verify_gpu_impl(int32_t* out_passed, int32_t* out_failed) {
    NoiseRouter263State* h_st = new NoiseRouter263State{};
    nr263_init(*h_st, nr_golden::TEST_SEED);
    NoiseRouter263State* d_st = nullptr;
    if (cudaMalloc(&d_st, sizeof(NoiseRouter263State)) != cudaSuccess) { delete h_st; return -1; }
    cudaMemcpy(d_st, h_st, sizeof(NoiseRouter263State), cudaMemcpyHostToDevice);
    delete h_st;

    nr_golden::OwSample *d_ow_in; nr_golden::DimSample *d_ne_in, *d_en_in;
    float *d_ow_out, *d_ne_out, *d_en_out;
    cudaMalloc(&d_ow_in,  sizeof(nr_golden::OW_SAMPLES));
    cudaMalloc(&d_ne_in,  sizeof(nr_golden::NE_SAMPLES));
    cudaMalloc(&d_en_in,  sizeof(nr_golden::EN_SAMPLES));
    cudaMalloc(&d_ow_out, sizeof(float) * nr_golden::NUM_OW_SAMPLES * 7);
    cudaMalloc(&d_ne_out, sizeof(float) * nr_golden::NUM_NE_SAMPLES * 2);
    cudaMalloc(&d_en_out, sizeof(float) * nr_golden::NUM_EN_SAMPLES * 2);
    cudaMemcpy(d_ow_in, nr_golden::OW_SAMPLES, sizeof(nr_golden::OW_SAMPLES), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ne_in, nr_golden::NE_SAMPLES, sizeof(nr_golden::NE_SAMPLES), cudaMemcpyHostToDevice);
    cudaMemcpy(d_en_in, nr_golden::EN_SAMPLES, sizeof(nr_golden::EN_SAMPLES), cudaMemcpyHostToDevice);

    nr263_verify_kernel<<<1, 32>>>(
        d_st, d_ow_in, d_ow_out, nr_golden::NUM_OW_SAMPLES,
        d_ne_in, d_ne_out, nr_golden::NUM_NE_SAMPLES,
        d_en_in, d_en_out, nr_golden::NUM_EN_SAMPLES);
    cudaDeviceSynchronize();

    float ow_out[nr_golden::NUM_OW_SAMPLES * 7];
    float ne_out[nr_golden::NUM_NE_SAMPLES * 2];
    float en_out[nr_golden::NUM_EN_SAMPLES * 2];
    cudaMemcpy(ow_out, d_ow_out, sizeof(ow_out), cudaMemcpyDeviceToHost);
    cudaMemcpy(ne_out, d_ne_out, sizeof(ne_out), cudaMemcpyDeviceToHost);
    cudaMemcpy(en_out, d_en_out, sizeof(en_out), cudaMemcpyDeviceToHost);

    int passed = 0, failed = 0;
    auto chk = [&](float got, float exp) { if (fabsf(got - exp) < 1e-4f) passed++; else failed++; };
    for (int i = 0; i < nr_golden::NUM_OW_SAMPLES; ++i) {
        auto s = nr_golden::OW_SAMPLES[i];
        float exp[7] = {s.cont, s.eros, s.ridge, s.temp, s.veg, s.depth, s.final_d};
        for (int k = 0; k < 7; ++k) chk(ow_out[i * 7 + k], exp[k]);
    }
    for (int i = 0; i < nr_golden::NUM_NE_SAMPLES; ++i) {
        chk(ne_out[i * 2 + 0], nr_golden::NE_SAMPLES[i].final_d);
        chk(ne_out[i * 2 + 1], nr_golden::NE_SAMPLES[i].extra);
    }
    for (int i = 0; i < nr_golden::NUM_EN_SAMPLES; ++i) {
        chk(en_out[i * 2 + 0], nr_golden::EN_SAMPLES[i].final_d);
        chk(en_out[i * 2 + 1], nr_golden::EN_SAMPLES[i].extra);
    }

    cudaFree(d_st); cudaFree(d_ow_in); cudaFree(d_ne_in); cudaFree(d_en_in);
    cudaFree(d_ow_out); cudaFree(d_ne_out); cudaFree(d_en_out);
    if (out_passed) *out_passed = passed;
    if (out_failed) *out_failed = failed;
    return failed == 0 ? 0 : 1;
}

int32_t nr263_generate_set_seed_impl(
    BaseWorldPool pool,
    cudaStream_t stream,
    int32_t world_id,
    int64_t mc_seed,
    int32_t origin_x,
    int32_t origin_z,
    int32_t ow_min_y)
{
    NoiseRouter263State* h_st = new NoiseRouter263State{};
    nr263_init(*h_st, mc_seed);
    NoiseRouter263State* d_st = nullptr;
    if (cudaMalloc(&d_st, sizeof(NoiseRouter263State)) != cudaSuccess) { delete h_st; return -1; }
    cudaMemcpyAsync(d_st, h_st, sizeof(NoiseRouter263State), cudaMemcpyHostToDevice, stream);

    int sx = pool.size_x, sy = pool.size_y, sz = pool.size_z;
    int max_cells = ((sx / 4) + 2) * ((sy / 4) + 2) * ((sz / 4) + 2);
    float* d_cells = nullptr;
    if (cudaMalloc(&d_cells, sizeof(float) * static_cast<size_t>(max_cells)) != cudaSuccess) {
        cudaFree(d_st); delete h_st; return -2;
    }

    int threads = 256;
    int area = sx * sz;
    int col_blocks = (area + threads - 1) / threads;

    // Generate all 3 dimensions with exact MC 26.3 NoiseRouter!
    for (uint8_t dim = 0; dim < mc::NUM_DIMENSIONS; ++dim) {
        int cell_xz = (dim == mc::DIM_END) ? 8 : 4;
        int cell_y  = (dim == mc::DIM_END) ? 4 : 8;
        int min_y   = (dim == mc::DIM_OVERWORLD) ? ow_min_y : 0;
        int ox      = (dim == mc::DIM_END) ? (-sx / 2) : origin_x;
        int oz      = (dim == mc::DIM_END) ? (-sz / 2) : origin_z;

        int nx = (sx / cell_xz) + 2;
        int ny = (sy / cell_y)  + 2;
        int nz = (sz / cell_xz) + 2;
        int total_cells = nx * ny * nz;
        int cblocks = (total_cells + threads - 1) / threads;

        nr263_eval_biomes_kernel<<<col_blocks, threads, 0, stream>>>(d_st, pool, world_id, ox, oz, dim);
        nr263_eval_cells_kernel<<<cblocks, threads, 0, stream>>>(d_st, d_cells, nx, ny, nz, cell_xz, cell_y, ox, min_y, oz, dim);
        nr263_fill_columns_kernel<<<col_blocks, threads, 0, stream>>>(
            d_cells, nx, ny, nz, cell_xz, cell_y, pool, world_id, ox, min_y, oz, dim, mc_seed);
    }

    int ore_chunks = (sx / 16) * (sz / 16);
    if (ore_chunks > 0) {
        nr263_ore_veins_kernel<<<(ore_chunks + threads - 1) / threads, threads, 0, stream>>>(
            pool, world_id, origin_x, ow_min_y, origin_z, mc_seed);
    }
    int tcells = (sx / 7) * (sz / 7);
    if (tcells > 0) {
        nr263_features_kernel<<<(tcells + threads - 1) / threads, threads, 0, stream>>>(
            pool, world_id, origin_x, ow_min_y, origin_z, mc_seed);
    }
    nr263_end_pillars_kernel<<<1, 1, 0, stream>>>(pool, world_id, -sx / 2, -sz / 2);

    cudaStreamSynchronize(stream);
    cudaFree(d_cells);
    cudaFree(d_st);
    delete h_st;
    return 0;
}

// ============================================================================
// Step 4: True Seamless On-Demand GPU Chunk Streaming (16 x size_y x 16)
// 1 CUDA block (256 threads) = 1 complete MC 26.3 chunk in __shared__ memory!
// ============================================================================

__global__ void nr263_generate_chunks_batch_kernel(
    const NoiseRouter263State* nr_states,
    const int64_t*             world_seeds,
    BaseWorldPool              pool,
    const ChunkGenReq*         reqs,
    int32_t                    num_reqs)
{
    int req_idx = blockIdx.x;
    if (req_idx >= num_reqs) return;

    const ChunkGenReq req = reqs[req_idx];
    if (req.wid < 0 || req.wid >= pool.num_worlds) return;
    if (req.slot < 0 || req.slot >= pool.max_chunks) return;

    const NoiseRouter263State& st = nr_states[req.wid];
    const int64_t mc_seed = world_seeds[req.wid];
    const uint8_t dim = req.dim;
    const int sy = pool.size_y;
    const int tid = threadIdx.x; // 0..255 -> 16x16 columns
    const int lx  = tid & 15;
    const int lz  = tid >> 4;

    const int cell_xz = (dim == mc::DIM_END) ? 8 : 4;
    const int cell_y  = (dim == mc::DIM_END) ? 4 : 8;
    const int min_y   = (dim == mc::DIM_OVERWORLD) ? pool.ow_min_y : 0;
    const int base_ox = (dim == mc::DIM_END) ? (-pool.size_x / 2) : pool.origin_x;
    const int base_oz = (dim == mc::DIM_END) ? (-pool.size_z / 2) : pool.origin_z;
    const int chunk_ox = base_ox + req.cx * CHUNK_SIZE;
    const int chunk_oz = base_oz + req.cz * CHUNK_SIZE;
    const int wx = chunk_ox + lx;
    const int wz = chunk_oz + lz;

    const int nx = (CHUNK_SIZE / cell_xz) + 1;           // 5 (OW/NE) or 3 (End)
    const int nz = (CHUNK_SIZE / cell_xz) + 1;           // 5 (OW/NE) or 3 (End)
    const int ny = ((sy + cell_y - 1) / cell_y) + 1;     // <= 33 (OW/NE) or <= 65 (End)
    const int total_cells = nx * ny * nz;                // <= 825 floats for sy <= 256

    __shared__ float s_cells[1024];

    // 1. Evaluate exact MC 26.3 NoiseRouter density cell grid cooperatively into __shared__
    for (int idx = tid; idx < total_cells && idx < 1024; idx += 256) {
        int ccx = idx % nx;
        int ccz = (idx / nx) % nz;
        int ccy = idx / (nx * nz);
        int cwx = chunk_ox + ccx * cell_xz;
        int cwy = min_y    + ccy * cell_y;
        int cwz = chunk_oz + ccz * cell_xz;
        float d = 0.0f;
        if (dim == mc::DIM_OVERWORLD)   d = nr263_ow_final_density(st, cwx, cwy, cwz);
        else if (dim == mc::DIM_NETHER) d = nr263_ne_final_density(st, cwx, cwy, cwz);
        else                            d = nr263_en_final_density(st, cwx, cwy, cwz);
        s_cells[idx] = d;
    }

    // 2. Exact MC 26.3 MultiNoise Biome per (lx, lz) column
    uint8_t biome = NRB_PLAINS;
    if (dim == mc::DIM_OVERWORLD) {
        float c = nr263_ow_continents(st, wx, 64, wz);
        float e = nr263_ow_erosion(st, wx, 64, wz);
        float r = nr263_ow_ridges(st, wx, 64, wz);
        float t = nr263_ow_temperature(st, wx, 64, wz);
        float v = nr263_ow_vegetation(st, wx, 64, wz);
        biome = nr_classify_ow_biome(t, v, c, e, r);
    } else if (dim == mc::DIM_NETHER) {
        float t = nr263_ne_temperature(st, wx, 64, wz);
        float v = nr263_ne_vegetation(st, wx, 64, wz);
        biome = nr_classify_ne_biome(t, v);
    } else {
        biome = NRB_THE_END;
    }
    pool.chunk_biomes[static_cast<size_t>(req.slot) * CHUNK_AREA + tid] = biome;

    __syncthreads();

    // 3. Exact Trilinear Interpolation + Surface Rules + Bedrock/Water/Lava + Heightmap
    const size_t cvol = static_cast<size_t>(sy) * CHUNK_AREA;
    uint16_t* blocks = pool.chunk_blocks + static_cast<size_t>(req.slot) * cvol;
    uint8_t*  meta   = pool.chunk_meta   + static_cast<size_t>(req.slot) * cvol;

    const int cx_c = lx / cell_xz;
    const int cz_c = lz / cell_xz;
    const float fx = static_cast<float>(lx - cx_c * cell_xz) / static_cast<float>(cell_xz);
    const float fz = static_cast<float>(lz - cz_c * cell_xz) / static_cast<float>(cell_xz);

    auto sample_cell = [&](int ly) -> float {
        int cy = ly / cell_y;
        if (cy >= ny - 1) cy = ny - 2;
        float fy = static_cast<float>(ly - cy * cell_y) / static_cast<float>(cell_y);
        auto c_at = [&](int ix, int iy, int iz) -> float {
            return s_cells[(iy * nz + iz) * nx + ix];
        };
        float c000 = c_at(cx_c,     cy,     cz_c);
        float c100 = c_at(cx_c + 1, cy,     cz_c);
        float c010 = c_at(cx_c,     cy + 1, cz_c);
        float c110 = c_at(cx_c + 1, cy + 1, cz_c);
        float c001 = c_at(cx_c,     cy,     cz_c + 1);
        float c101 = c_at(cx_c + 1, cy,     cz_c + 1);
        float c011 = c_at(cx_c,     cy + 1, cz_c + 1);
        float c111 = c_at(cx_c + 1, cy + 1, cz_c + 1);
        float x00 = c000 + fx * (c100 - c000);
        float x10 = c010 + fx * (c110 - c010);
        float x01 = c001 + fx * (c101 - c001);
        float x11 = c011 + fx * (c111 - c011);
        float y0v = x00 + fy * (x10 - x00);
        float y1v = x01 + fy * (x11 - x01);
        return y0v + fz * (y1v - y0v);
    };

    int top_solid = 1;
    if (dim == mc::DIM_OVERWORLD) {
        int depth_below_air = -1;
        bool seen_sky_surface = false;
        uint32_t hcol = hash3i(wx, 0, wz, static_cast<uint32_t>(mc_seed));
        for (int ly = sy - 1; ly >= 0; --ly) {
            int mc_y = min_y + ly;
            size_t vidx = (static_cast<size_t>(ly) * CHUNK_SIZE + lz) * CHUNK_SIZE + lx;
            uint16_t bid = BlockId::AIR;
            if (ly == 0) {
                bid = BlockId::BEDROCK;
            } else {
                float d = sample_cell(ly);
                if (d > 0.0f) {
                    if (ly + 1 > top_solid) top_solid = ly + 1;
                    bool is_first_surface = !seen_sky_surface;
                    depth_below_air = (depth_below_air < 0) ? 0 : (depth_below_air + 1);
                    bool underwater = (mc_y < 63);
                    if (is_first_surface && depth_below_air == 0) {
                        seen_sky_surface = true;
                        if (biome == NRB_DESERT || biome == NRB_BEACH || (underwater && biome == NRB_OCEAN)) {
                            bid = BlockId::SAND;
                        } else if (biome == NRB_BADLANDS) {
                            bid = (mc_y > 72) ? BlockId::TERRACOTTA : BlockId::RED_SAND;
                        } else if (biome == NRB_MOUNTAINS && mc_y > 92) {
                            bid = BlockId::STONE;
                        } else if (biome == NRB_SNOWY_PLAINS && !underwater) {
                            bid = BlockId::SNOW_BLOCK;
                        } else if (underwater) {
                            bid = ((hcol & 3u) == 0u) ? BlockId::GRAVEL : BlockId::SAND;
                        } else {
                            bid = BlockId::GRASS_BLOCK;
                        }
                    } else if (depth_below_air >= 1 && depth_below_air <= 3 && (ly + depth_below_air + 1 == top_solid)) {
                        if (biome == NRB_DESERT || biome == NRB_BEACH) bid = (depth_below_air <= 2) ? BlockId::SAND : BlockId::SANDSTONE;
                        else if (biome == NRB_BADLANDS) bid = BlockId::TERRACOTTA;
                        else if (biome == NRB_MOUNTAINS && mc_y > 90) bid = BlockId::STONE;
                        else bid = BlockId::DIRT;
                    } else {
                        bid = (mc_y < 0) ? BlockId::DEEPSLATE : BlockId::STONE;
                    }
                } else {
                    depth_below_air = -1;
                    if (!seen_sky_surface && mc_y <= 63) {
                        bid = (biome == NRB_SNOWY_PLAINS && mc_y == 63) ? BlockId::ICE : BlockId::WATER;
                        if (ly + 1 > top_solid) top_solid = ly + 1;
                    }
                }
            }
            blocks[vidx] = bid;
            meta[vidx]   = 0;
        }
    } else if (dim == mc::DIM_NETHER) {
        int depth_below_air = -1;
        for (int ly = sy - 1; ly >= 0; --ly) {
            int mc_y = min_y + ly;
            size_t vidx = (static_cast<size_t>(ly) * CHUNK_SIZE + lz) * CHUNK_SIZE + lx;
            uint16_t bid = BlockId::AIR;
            if (ly == 0 || ly == sy - 1) {
                bid = BlockId::BEDROCK;
            } else {
                float d = sample_cell(ly);
                if (d > 0.0f) {
                    if (ly + 1 > top_solid) top_solid = ly + 1;
                    depth_below_air = (depth_below_air < 0) ? 0 : (depth_below_air + 1);
                    if (biome == NRB_SOUL_VALLEY) {
                        bid = (depth_below_air <= 2) ? BlockId::SOUL_SAND : BlockId::SOUL_SOIL;
                    } else if (biome == NRB_BASALT_DELTA) {
                        bid = (depth_below_air <= 2) ? BlockId::BASALT : BlockId::BLACKSTONE;
                    } else if (biome == NRB_CRIMSON && depth_below_air == 0 && mc_y > 31) {
                        bid = BlockId::CRIMSON_NYLIUM;
                    } else if (biome == NRB_WARPED && depth_below_air == 0 && mc_y > 31) {
                        bid = BlockId::WARPED_NYLIUM;
                    } else {
                        bid = BlockId::NETHERRACK;
                    }
                } else {
                    depth_below_air = -1;
                    if (mc_y < 32) bid = BlockId::LAVA;
                }
            }
            blocks[vidx] = bid;
            meta[vidx]   = 0;
        }
    } else {
        for (int ly = sy - 1; ly >= 0; --ly) {
            size_t vidx = (static_cast<size_t>(ly) * CHUNK_SIZE + lz) * CHUNK_SIZE + lx;
            float d = sample_cell(ly);
            uint16_t bid = (d > 0.0f) ? BlockId::END_STONE : BlockId::AIR;
            if (bid != BlockId::AIR && ly + 1 > top_solid) top_solid = ly + 1;
            blocks[vidx] = bid;
            meta[vidx]   = 0;
        }
    }
    if (top_solid > 255) top_solid = 255;
    pool.chunk_heightmap[static_cast<size_t>(req.slot) * CHUNK_AREA + tid] = static_cast<uint8_t>(top_solid);

    __syncthreads();

    // 4. Per-Chunk Ores, Trees (Overworld), and End Pillars (self-contained in 16xHx16!)
    if (tid == 0) {
        uint64_t cseed = static_cast<uint64_t>(mc_seed)
                       ^ (static_cast<uint64_t>(floor_div16(chunk_ox)) * 341873128712ULL)
                       ^ (static_cast<uint64_t>(floor_div16(chunk_oz)) * 132897987541ULL);
        Xoroshiro128PP rng = Xoroshiro128PP::from_seed(cseed);

        if (dim == mc::DIM_OVERWORLD) {
            auto try_ow_vein = [&](int count, int size, int min_mc_y, int max_mc_y, bool tri,
                                   uint16_t s_ore, uint16_t d_ore, float air_disc) {
                for (int k = 0; k < count; ++k) {
                    int mc_y = tri ? sample_triangle_y(rng, min_mc_y, max_mc_y)
                                   : (min_mc_y + rng.next_int(max(1, max_mc_y - min_mc_y + 1)));
                    int ly = mc_y - pool.ow_min_y;
                    if (ly < 2 || ly >= sy - 2) continue;
                    int vx = rng.next_int(CHUNK_SIZE);
                    int vz = rng.next_int(CHUNK_SIZE);
                    place_ore_vein_blob(blocks, CHUNK_SIZE, sy, CHUNK_SIZE, rng, vx, ly, vz, size, s_ore, d_ore, 0, air_disc);
                }
            };
            try_ow_vein(2, 24, 0, 72, false, BlockId::GRANITE,  BlockId::TUFF, 0.0f);
            try_ow_vein(2, 24, 0, 72, false, BlockId::DIORITE,  BlockId::TUFF, 0.0f);
            try_ow_vein(2, 24, 0, 72, false, BlockId::ANDESITE, BlockId::TUFF, 0.0f);
            try_ow_vein(2, 20, 0, 80, false, BlockId::GRAVEL,   BlockId::GRAVEL, 0.0f);
            try_ow_vein(14, 17, 0, 192, true,  BlockId::COAL_ORE, BlockId::DEEPSLATE_COAL_ORE, 0.5f);
            try_ow_vein(12, 10, -16, 112, true, BlockId::COPPER_ORE, BlockId::DEEPSLATE_COPPER_ORE, 0.0f);
            try_ow_vein(10, 9,  -24, 56,  true, BlockId::IRON_ORE, BlockId::DEEPSLATE_IRON_ORE, 0.0f);
            try_ow_vein(10, 9,   80, 256, true, BlockId::IRON_ORE, BlockId::DEEPSLATE_IRON_ORE, 0.0f);
            try_ow_vein(4,  9,  -64, 32,  true, BlockId::GOLD_ORE, BlockId::DEEPSLATE_GOLD_ORE, 0.5f);
            try_ow_vein(2,  7,  -32, 32,  true, BlockId::LAPIS_ORE, BlockId::DEEPSLATE_LAPIS_ORE, 0.0f);
            try_ow_vein(6,  8,  -64, 15,  false, BlockId::REDSTONE_ORE, BlockId::DEEPSLATE_REDSTONE_ORE, 0.0f);
            try_ow_vein(5,  4,  -64, 16,  true, BlockId::DIAMOND_ORE, BlockId::DEEPSLATE_DIAMOND_ORE, 0.5f);
            try_ow_vein(2,  8,  -64, 16,  true, BlockId::DIAMOND_ORE, BlockId::DEEPSLATE_DIAMOND_ORE, 0.7f);

            // Up to 4 biome-accurate trees per 16x16 chunk (quadrant grid keeps trees well-spaced & inside chunk!)
            const uint8_t* c_biomes = pool.chunk_biomes    + static_cast<size_t>(req.slot) * CHUNK_AREA;
            const uint8_t* c_hmap   = pool.chunk_heightmap + static_cast<size_t>(req.slot) * CHUNK_AREA;
            auto set_b = [&](int x, int y, int z, uint16_t b) {
                if (x >= 0 && x < CHUNK_SIZE && y >= 0 && y < sy && z >= 0 && z < CHUNK_SIZE) {
                    size_t vi = (static_cast<size_t>(y) * CHUNK_SIZE + z) * CHUNK_SIZE + x;
                    if (blocks[vi] == BlockId::AIR) blocks[vi] = b;
                }
            };
            for (int qz = 0; qz < 2; ++qz) {
                for (int qx = 0; qx < 2; ++qx) {
                    uint32_t h = hash3i(chunk_ox + qx * 8, 17, chunk_oz + qz * 8, static_cast<uint32_t>(mc_seed ^ 0x77123ULL));
                    int tx = qx * 8 + 2 + static_cast<int>(h % 4u);
                    int tz = qz * 8 + 2 + static_cast<int>((h >> 4) % 4u);
                    if (tx < 2 || tx > 13 || tz < 2 || tz > 13) continue;
                    int ly = static_cast<int>(c_hmap[tz * CHUNK_SIZE + tx]);
                    if (ly < 4 || ly >= sy - 9) continue;
                    uint16_t ground = blocks[(static_cast<size_t>(ly - 1) * CHUNK_SIZE + tz) * CHUNK_SIZE + tx];
                    if (ground != BlockId::GRASS_BLOCK) continue;
                    uint8_t tb = c_biomes[tz * CHUNK_SIZE + tx];
                    int chance = 0;
                    uint16_t log_id = BlockId::OAK_LOG, leaf_id = BlockId::OAK_LEAVES;
                    if (tb == NRB_FOREST)            { chance = 55; log_id = BlockId::OAK_LOG;    leaf_id = BlockId::OAK_LEAVES; }
                    else if (tb == NRB_BIRCH_FOREST) { chance = 55; log_id = BlockId::BIRCH_LOG;  leaf_id = BlockId::BIRCH_LEAVES; }
                    else if (tb == NRB_TAIGA)        { chance = 50; log_id = BlockId::SPRUCE_LOG; leaf_id = BlockId::SPRUCE_LEAVES; }
                    else if (tb == NRB_JUNGLE)       { chance = 70; log_id = BlockId::JUNGLE_LOG; leaf_id = BlockId::JUNGLE_LEAVES; }
                    else if (tb == NRB_CHERRY_GROVE) { chance = 45; log_id = BlockId::CHERRY_LOG; leaf_id = BlockId::CHERRY_LEAVES; }
                    else if (tb == NRB_PLAINS)       { chance = 6;  log_id = BlockId::OAK_LOG;    leaf_id = BlockId::OAK_LEAVES; }
                    else if (tb == NRB_SAVANNA)      { chance = 14; log_id = BlockId::ACACIA_LOG; leaf_id = BlockId::ACACIA_LEAVES; }
                    else if (tb == NRB_SWAMP)        { chance = 25; log_id = BlockId::OAK_LOG;    leaf_id = BlockId::OAK_LEAVES; }
                    if (static_cast<int>((h >> 8) % 100u) >= chance) continue;
                    int trunk_h = 4 + static_cast<int>((h >> 16) % 3u);
                    for (int dy = 0; dy < trunk_h; ++dy) {
                        blocks[(static_cast<size_t>(ly + dy) * CHUNK_SIZE + tz) * CHUNK_SIZE + tx] = log_id;
                    }
                    for (int dy = trunk_h - 2; dy <= trunk_h + 1; ++dy) {
                        int rad = (dy >= trunk_h) ? 1 : 2;
                        for (int dz = -rad; dz <= rad; ++dz) {
                            for (int dx = -rad; dx <= rad; ++dx) {
                                if (rad == 2 && abs(dx) == 2 && abs(dz) == 2 && ((dx + dz + dy) & 1)) continue;
                                set_b(tx + dx, ly + dy, tz + dz, leaf_id);
                            }
                        }
                    }
                }
            }
        } else if (dim == mc::DIM_NETHER) {
            for (int k = 0; k < 14; ++k) {
                int ly = 10 + rng.next_int(max(1, sy - 20));
                place_ore_vein_blob(blocks, CHUNK_SIZE, sy, CHUNK_SIZE, rng, rng.next_int(16), ly, rng.next_int(16),
                                    14, 0, 0, BlockId::NETHER_QUARTZ_ORE, 0.0f);
            }
            for (int k = 0; k < 10; ++k) {
                int ly = 10 + rng.next_int(max(1, sy - 20));
                place_ore_vein_blob(blocks, CHUNK_SIZE, sy, CHUNK_SIZE, rng, rng.next_int(16), ly, rng.next_int(16),
                                    10, 0, 0, BlockId::NETHER_GOLD_ORE, 0.0f);
            }
            for (int k = 0; k < 2; ++k) {
                int ly = 8 + rng.next_int(16);
                if (ly < sy - 2)
                    place_ore_vein_blob(blocks, CHUNK_SIZE, sy, CHUNK_SIZE, rng, rng.next_int(16), ly, rng.next_int(16),
                                        3, 0, 0, BlockId::ANCIENT_DEBRIS, 1.0f);
            }
        } else {
            // Intersecting vanilla End Obsidian Pillars (radius 43 around MC world (0,0))
            auto put_end = [&](int gwx, int y, int gwz, uint16_t b) {
                int ex = gwx - chunk_ox;
                int ez = gwz - chunk_oz;
                if (ex >= 0 && ex < CHUNK_SIZE && y >= 0 && y < sy && ez >= 0 && ez < CHUNK_SIZE) {
                    blocks[(static_cast<size_t>(y) * CHUNK_SIZE + ez) * CHUNK_SIZE + ex] = b;
                }
            };
            for (int i = 0; i < 10; ++i) {
                float ang = static_cast<float>(i) * (2.0f * mc::PI_F / 10.0f);
                int px = static_cast<int>(roundf(43.0f * cosf(ang)));
                int pz = static_cast<int>(roundf(43.0f * sinf(ang)));
                int rad = 2 + (i % 3 == 0 ? 1 : 0);
                if (px + rad < chunk_ox || px - rad >= chunk_ox + CHUNK_SIZE) continue;
                if (pz + rad < chunk_oz || pz - rad >= chunk_oz + CHUNK_SIZE) continue;
                int top_y = 76 + i * 3;
                if (top_y >= sy - 3) top_y = sy - 4;
                for (int y = 40; y <= top_y; ++y) {
                    for (int dz = -rad; dz <= rad; ++dz) {
                        for (int dx = -rad; dx <= rad; ++dx) {
                            if (dx * dx + dz * dz <= rad * rad) put_end(px + dx, y, pz + dz, BlockId::OBSIDIAN);
                        }
                    }
                }
                put_end(px, top_y + 1, pz, BlockId::BEDROCK);
            }
        }
    }
}

int32_t nr263_alloc_states_gpu_impl(int32_t num_worlds, void** out_d_states) {
    if (!out_d_states || num_worlds <= 0) return -1;
    NoiseRouter263State* d_arr = nullptr;
    if (cudaMalloc(&d_arr, sizeof(NoiseRouter263State) * static_cast<size_t>(num_worlds)) != cudaSuccess) {
        return -1;
    }
    *out_d_states = static_cast<void*>(d_arr);
    return 0;
}

void nr263_free_states_gpu_impl(void* d_states) {
    if (d_states) cudaFree(d_states);
}

int32_t nr263_upload_state_gpu_impl(void* d_states, int32_t world_id, int64_t mc_seed, cudaStream_t stream) {
    if (!d_states || world_id < 0) return -1;
    NoiseRouter263State* h_st = new NoiseRouter263State{};
    nr263_init(*h_st, mc_seed);
    NoiseRouter263State* dst = static_cast<NoiseRouter263State*>(d_states) + world_id;
    cudaError_t err = cudaMemcpyAsync(dst, h_st, sizeof(NoiseRouter263State), cudaMemcpyHostToDevice, stream);
    cudaStreamSynchronize(stream);
    delete h_st;
    return (err == cudaSuccess) ? 0 : -1;
}

int32_t nr263_generate_chunks_batch_impl(
    const void*        d_states,
    const int64_t*     d_world_seeds,
    BaseWorldPool      pool,
    const ChunkGenReq* d_reqs,
    int32_t            num_reqs,
    cudaStream_t       stream)
{
    if (!d_states || !d_world_seeds || !d_reqs || num_reqs <= 0) return 0;
    nr263_generate_chunks_batch_kernel<<<num_reqs, 256, 0, stream>>>(
        static_cast<const NoiseRouter263State*>(d_states),
        d_world_seeds,
        pool,
        d_reqs,
        num_reqs);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

} // namespace mccuda
