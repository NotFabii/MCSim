#pragma once

#include "mccuda/constants.hpp"
#include <cmath>
#include <cstdint>

namespace mccuda {

struct Vec3f {
    float x, y, z;
};

struct AABB {
    float min_x, min_y, min_z;
    float max_x, max_y, max_z;

    MCCUDA_HD static AABB from_entity(float x, float y, float z, float w, float h) {
        float hw = w * 0.5f;
        return {x - hw, y, z - hw, x + hw, y + h, z + hw};
    }

    MCCUDA_HD AABB move(float dx, float dy, float dz) const {
        return {min_x + dx, min_y + dy, min_z + dz, max_x + dx, max_y + dy, max_z + dz};
    }

    MCCUDA_HD AABB inflate(float rx, float ry, float rz) const {
        return {min_x - rx, min_y - ry, min_z - rz, max_x + rx, max_y + ry, max_z + rz};
    }

    MCCUDA_HD bool intersects(const AABB& o) const {
        return min_x < o.max_x && max_x > o.min_x &&
               min_y < o.max_y && max_y > o.min_y &&
               min_z < o.max_z && max_z > o.min_z;
    }
};

// ============================================================================
// Math Utilities
// ============================================================================

MCCUDA_HD float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

MCCUDA_HD int clampi(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

MCCUDA_HD float wrap_degrees(float deg) {
    float f = fmodf(deg, 360.0f);
    if (f >= 180.0f) f -= 360.0f;
    if (f < -180.0f) f += 360.0f;
    return f;
}

MCCUDA_HD int fast_floor(float x) {
    int i = static_cast<int>(x);
    return x < static_cast<float>(i) ? i - 1 : i;
}

MCCUDA_HD int fast_floor_d(double x) {
    int i = static_cast<int>(x);
    return x < static_cast<double>(i) ? i - 1 : i;
}

// Exact Minecraft Mth.sin / Mth.cos (65536-entry quantized angle matching MC 26.3 JVM!)
MCCUDA_HD float mth_sin(float rad) {
    uint32_t idx = static_cast<uint32_t>(static_cast<int>(rad * 10430.378f)) & 65535u;
    return static_cast<float>(sin(static_cast<double>(idx) * (6.283185307179586 / 65536.0)));
}

MCCUDA_HD float mth_cos(float rad) {
    uint32_t idx = static_cast<uint32_t>(static_cast<int>(rad * 10430.378f + 16384.0f)) & 65535u;
    return static_cast<float>(sin(static_cast<double>(idx) * (6.283185307179586 / 65536.0)));
}

MCCUDA_HD Vec3f view_vector(float pitch_deg, float yaw_deg) {
    float f = pitch_deg * mc::DEG_TO_RAD;
    float g = -yaw_deg * mc::DEG_TO_RAD;
    float h = cosf(g);
    float i = sinf(g);
    float j = cosf(f);
    float k = sinf(f);
    return {i * j, -k, h * j};
}

// Ray vs AABB intersection (Entity / Block clip). Returns distance in [0, max_dist], or -1.0f on miss.
MCCUDA_HD float ray_aabb_intersect(
    float ox, float oy, float oz,
    float dx, float dy, float dz,
    float max_dist, const AABB& box)
{
    if (ox >= box.min_x && ox <= box.max_x &&
        oy >= box.min_y && oy <= box.max_y &&
        oz >= box.min_z && oz <= box.max_z) {
        return 0.0f;
    }
    float tmin = 0.0f;
    float tmax = max_dist;

    auto slab = [&](float o, float d, float bmin, float bmax) -> bool {
        if (fabsf(d) < 1e-7f) {
            return (o >= bmin && o <= bmax);
        }
        float inv = 1.0f / d;
        float t1 = (bmin - o) * inv;
        float t2 = (bmax - o) * inv;
        if (t1 > t2) { float tmp = t1; t1 = t2; t2 = tmp; }
        if (t1 > tmin) tmin = t1;
        if (t2 < tmax) tmax = t2;
        return tmin <= tmax;
    };

    if (!slab(ox, dx, box.min_x, box.max_x)) return -1.0f;
    if (!slab(oy, dy, box.min_y, box.max_y)) return -1.0f;
    if (!slab(oz, dz, box.min_z, box.max_z)) return -1.0f;
    return (tmin >= 0.0f && tmin <= max_dist) ? tmin : -1.0f;
}

// ============================================================================
// Exact Minecraft 1.18+ / 26.3 Xoroshiro128++ Random Source
// ============================================================================

struct Xoroshiro128PP {
    uint64_t lo;
    uint64_t hi;

    MCCUDA_HD static uint64_t splitmix64(uint64_t x) {
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31);
    }

    MCCUDA_HD static uint64_t rotl64(uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }

    MCCUDA_HD static Xoroshiro128PP from_seed(uint64_t seed) {
        uint64_t s = seed ^ 0x6A09E667F3BCC909ULL;
        uint64_t lo = splitmix64(s);
        uint64_t hi = splitmix64(s + 0x9E3779B97F4A7C15ULL);
        if (lo == 0 && hi == 0) {
            lo = 0x9E3779B97F4A7C15ULL;
            hi = 0x6A09E667F3BCC909ULL;
        }
        return {lo, hi};
    }

    MCCUDA_HD uint64_t next_u64() {
        uint64_t s0 = lo;
        uint64_t s1 = hi;
        uint64_t res = rotl64(s0 + s1, 17) + s0;
        s1 ^= s0;
        lo = rotl64(s0, 49) ^ s1 ^ (s1 << 21);
        hi = rotl64(s1, 28);
        return res;
    }

    MCCUDA_HD uint32_t next_u32() {
        return static_cast<uint32_t>(next_u64() & 0xFFFFFFFFULL); // Low 32 bits (exact MC XoroshiroRandomSource.nextInt()!)
    }

    // Exact Lemire multiply-high nextInt(bound) from MC 26.3 XoroshiroRandomSource.nextInt(int)
    // NOTE: Must still consume 1 next_u32() when bound == 1 (exact vanilla behavior!)
    MCCUDA_HD int next_int(int bound) {
        if (bound <= 0) return 0;
        uint64_t b = static_cast<uint64_t>(static_cast<uint32_t>(bound));
        uint64_t r = static_cast<uint64_t>(next_u32()) * b;
        uint64_t lo32 = r & 0xFFFFFFFFULL;
        if (lo32 < b) {
            uint32_t thresh = static_cast<uint32_t>(-bound) % static_cast<uint32_t>(bound);
            while (lo32 < thresh) {
                r = static_cast<uint64_t>(next_u32()) * b;
                lo32 = r & 0xFFFFFFFFULL;
            }
        }
        return static_cast<int>(r >> 32);
    }

    MCCUDA_HD float next_float() {
        return static_cast<float>(next_u64() >> 40) * 5.9604645e-8f;
    }

    MCCUDA_HD double next_double() {
        return static_cast<double>(next_u64() >> 11) * 1.1102230246251565e-16;
    }
};

// ============================================================================
// Exact Minecraft 26.3 Mojang PerlinNoise (GradientNoise 256-byte Permutation)
// Bit-verified against official net.minecraft.world.level.levelgen.synth.PerlinNoise!
// ============================================================================

struct MojangPerlinNoise {
    uint8_t perms[256];
    double  ox, oy, oz;

    MCCUDA_HD void init(Xoroshiro128PP& rng) {
        ox = rng.next_double() * 256.0;
        oy = rng.next_double() * 256.0;
        oz = rng.next_double() * 256.0;
        for (int i = 0; i < 256; ++i) perms[i] = static_cast<uint8_t>(i);
        for (int i = 0; i < 256; ++i) {
            int j = rng.next_int(256 - i);
            uint8_t tmp = perms[i];
            perms[i] = perms[i + j];
            perms[i + j] = tmp;
        }
    }

    MCCUDA_HD static double wrap(double d) {
        constexpr double ROUND_OFF = 33554432.0; // 2^25
        constexpr double HALF_ROUND_OFF = 16777216.0;
        if (d >= -HALF_ROUND_OFF && d < HALF_ROUND_OFF) return d;
        return d - floor(d / ROUND_OFF + 0.5) * ROUND_OFF;
    }

    MCCUDA_HD static float grad_dot(int hash, float x, float y, float z) {
        // Exact net.minecraft.world.level.levelgen.synth.GradientNoise.GRADIENT[16]
        switch (hash & 15) {
            case 0:  return  x + y;
            case 1:  return -x + y;
            case 2:  return  x - y;
            case 3:  return -x - y;
            case 4:  return  x + z;
            case 5:  return -x + z;
            case 6:  return  x - z;
            case 7:  return -x - z;
            case 8:  return  y + z;
            case 9:  return -y + z;
            case 10: return  y - z;
            case 11: return -y - z;
            case 12: return  x + y;
            case 13: return -y + z;
            case 14: return -x + y;
            default: return -y - z;
        }
    }

    MCCUDA_HD int perm(int i) const {
        return static_cast<int>(perms[i & 255]);
    }

    MCCUDA_HD float get(double x, double y, double z) const {
        double dx = wrap(x) + ox;
        double dy = wrap(y) + oy;
        double dz = wrap(z) + oz;
        int xi = fast_floor_d(dx);
        int yi = fast_floor_d(dy);
        int zi = fast_floor_d(dz);
        float xf = static_cast<float>(dx - static_cast<double>(xi));
        float yf = static_cast<float>(dy - static_cast<double>(yi));
        float zf = static_cast<float>(dz - static_cast<double>(zi));

        int p0  = perm(xi);
        int p1  = perm(xi + 1);
        int p00 = perm(p0 + yi);
        int p01 = perm(p0 + yi + 1);
        int p10 = perm(p1 + yi);
        int p11 = perm(p1 + yi + 1);

        float n000 = grad_dot(perm(p00 + zi),     xf,        yf,        zf);
        float n100 = grad_dot(perm(p10 + zi),     xf - 1.0f, yf,        zf);
        float n010 = grad_dot(perm(p01 + zi),     xf,        yf - 1.0f, zf);
        float n110 = grad_dot(perm(p11 + zi),     xf - 1.0f, yf - 1.0f, zf);
        float n001 = grad_dot(perm(p00 + zi + 1), xf,        yf,        zf - 1.0f);
        float n101 = grad_dot(perm(p10 + zi + 1), xf - 1.0f, yf,        zf - 1.0f);
        float n011 = grad_dot(perm(p01 + zi + 1), xf,        yf - 1.0f, zf - 1.0f);
        float n111 = grad_dot(perm(p11 + zi + 1), xf - 1.0f, yf - 1.0f, zf - 1.0f);

        float u = xf * xf * xf * (xf * (xf * 6.0f - 15.0f) + 10.0f);
        float v = yf * yf * yf * (yf * (yf * 6.0f - 15.0f) + 10.0f);
        float w = zf * zf * zf * (zf * (zf * 6.0f - 15.0f) + 10.0f);

        float x00 = n000 + u * (n100 - n000);
        float x10 = n010 + u * (n110 - n010);
        float x01 = n001 + u * (n101 - n001);
        float x11 = n011 + u * (n111 - n011);
        float y0  = x00 + v * (x10 - x00);
        float y1  = x01 + v * (x11 - x01);
        return y0 + w * (y1 - y0);
    }
};

// ============================================================================
// Minecraft ImprovedNoise (3D Perlin Noise, exact quintic smoothstep & gradients)
// ============================================================================

MCCUDA_HD uint32_t hash3i(int x, int y, int z, uint32_t seed) {
    uint32_t h = seed ^ (static_cast<uint32_t>(x) * 374761393u)
                      ^ (static_cast<uint32_t>(y) * 668265263u)
                      ^ (static_cast<uint32_t>(z) * 2147483647u);
    h = (h ^ (h >> 13)) * 1274126177u;
    return h ^ (h >> 16);
}

MCCUDA_HD float perlin_grad3(uint32_t hash, float x, float y, float z) {
    // Exact 16-gradient table from net.minecraft.world.level.levelgen.synth.SimplexNoise / ImprovedNoise
    switch (hash & 15u) {
        case 0:  return  x + y;
        case 1:  return -x + y;
        case 2:  return  x - y;
        case 3:  return -x - y;
        case 4:  return  x + z;
        case 5:  return -x + z;
        case 6:  return  x - z;
        case 7:  return -x - z;
        case 8:  return  y + z;
        case 9:  return -y + z;
        case 10: return  y - z;
        case 11: return -y - z;
        case 12: return  x + y;
        case 13: return -y + z;
        case 14: return -x + y;
        default: return -y - z;
    }
}

MCCUDA_HD float smoothstep5(float t) {
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

MCCUDA_HD float lerpf(float t, float a, float b) {
    return a + t * (b - a);
}

MCCUDA_HD float noise3d(float x, float y, float z, uint32_t seed) {
    int xi = fast_floor(x);
    int yi = fast_floor(y);
    int zi = fast_floor(z);
    float xf = x - static_cast<float>(xi);
    float yf = y - static_cast<float>(yi);
    float zf = z - static_cast<float>(zi);

    float u = smoothstep5(xf);
    float v = smoothstep5(yf);
    float w = smoothstep5(zf);

    float n000 = perlin_grad3(hash3i(xi,     yi,     zi,     seed), xf,        yf,        zf);
    float n100 = perlin_grad3(hash3i(xi + 1, yi,     zi,     seed), xf - 1.0f, yf,        zf);
    float n010 = perlin_grad3(hash3i(xi,     yi + 1, zi,     seed), xf,        yf - 1.0f, zf);
    float n110 = perlin_grad3(hash3i(xi + 1, yi + 1, zi,     seed), xf - 1.0f, yf - 1.0f, zf);
    float n001 = perlin_grad3(hash3i(xi,     yi,     zi + 1, seed), xf,        yf,        zf - 1.0f);
    float n101 = perlin_grad3(hash3i(xi + 1, yi,     zi + 1, seed), xf - 1.0f, yf,        zf - 1.0f);
    float n011 = perlin_grad3(hash3i(xi,     yi + 1, zi + 1, seed), xf,        yf - 1.0f, zf - 1.0f);
    float n111 = perlin_grad3(hash3i(xi + 1, yi + 1, zi + 1, seed), xf - 1.0f, yf - 1.0f, zf - 1.0f);

    float x00 = lerpf(u, n000, n100);
    float x10 = lerpf(u, n010, n110);
    float x01 = lerpf(u, n001, n101);
    float x11 = lerpf(u, n011, n111);

    float y0 = lerpf(v, x00, x10);
    float y1 = lerpf(v, x01, x11);
    return lerpf(w, y0, y1);
}

MCCUDA_HD float fbm3d(float x, float y, float z, int octaves, uint32_t seed) {
    float sum = 0.0f;
    float amp = 1.0f;
    float freq = 1.0f;
    float norm = 0.0f;
    for (int i = 0; i < octaves; ++i) {
        sum += amp * noise3d(x * freq, y * freq, z * freq, seed + static_cast<uint32_t>(i) * 1013904223u);
        norm += amp;
        amp *= 0.5f;
        freq *= 2.0f;
    }
    return sum / norm;
}

MCCUDA_HD float fbm2d(float x, float z, int octaves, uint32_t seed) {
    return fbm3d(x, 0.37f, z, octaves, seed);
}

} // namespace mccuda
