#pragma once

#include "mccuda/math_utils.hpp"
#include <cmath>
#include <cstdint>

namespace mccuda {

// ============================================================================
// Exact Minecraft 26.3 LegacyRandomSource (48-bit Java LCG) & MD5 Hash Seeding
// ============================================================================

struct LegacyRandomSource {
    uint64_t seed;

    static constexpr uint64_t MULT = 0x5DEECE66DULL;
    static constexpr uint64_t ADD  = 0xBULL;
    static constexpr uint64_t MASK = (1ULL << 48) - 1ULL;

    MCCUDA_HD static LegacyRandomSource from_seed(int64_t s) {
        return { (static_cast<uint64_t>(s) ^ MULT) & MASK };
    }

    MCCUDA_HD uint32_t next_bits(int bits) {
        seed = (seed * MULT + ADD) & MASK;
        return static_cast<uint32_t>(seed >> (48 - bits));
    }

    MCCUDA_HD int32_t next_int() {
        return static_cast<int32_t>(next_bits(32));
    }

    MCCUDA_HD int32_t next_int(int32_t bound) {
        if (bound <= 0) return 0;
        if ((bound & (bound - 1)) == 0) {
            return static_cast<int32_t>((static_cast<int64_t>(bound) * static_cast<int64_t>(next_bits(31))) >> 31);
        }
        int32_t bits, val;
        do {
            bits = static_cast<int32_t>(next_bits(31));
            val = bits % bound;
        } while (bits - val + (bound - 1) < 0);
        return val;
    }

    MCCUDA_HD int64_t next_long() {
        int32_t hi = next_int();
        int32_t lo = next_int();
        return (static_cast<int64_t>(hi) << 32) + static_cast<int64_t>(lo);
    }

    MCCUDA_HD double next_double() {
        uint64_t hi = static_cast<uint64_t>(next_bits(26));
        uint64_t lo = static_cast<uint64_t>(next_bits(27));
        return static_cast<double>((hi << 27) + lo) * 1.1102230246251565e-16;
    }

    MCCUDA_HD void consume(int count) {
        for (int i = 0; i < count; ++i) (void)next_bits(32);
    }
};

// RFC 1321 MD5 for exact MC 26.3 RandomSupport.seedFromHashOf(String)
namespace detail {

MCCUDA_HD uint32_t md5_rotl(uint32_t x, uint32_t c) {
    return (x << c) | (x >> (32u - c));
}

MCCUDA_HD void md5_seed128(const char* str, uint64_t& out_lo, uint64_t& out_hi) {
    static constexpr uint32_t K[64] = {
        0xd76aa478u,0xe8c7b756u,0x242070dbu,0xc1bdceeeu,0xf57c0fafu,0x4787c62au,0xa8304613u,0xfd469501u,
        0x698098d8u,0x8b44f7afu,0xffff5bb1u,0x895cd7beu,0x6b901122u,0xfd987193u,0xa679438eu,0x49b40821u,
        0xf61e2562u,0xc040b340u,0x265e5a51u,0xe9b6c7aau,0xd62f105du,0x02441453u,0xd8a1e681u,0xe7d3fbc8u,
        0x21e1cde6u,0xc33707d6u,0xf4d50d87u,0x455a14edu,0xa9e3e905u,0xfcefa3f8u,0x676f02d9u,0x8d2a4c8au,
        0xfffa3942u,0x8771f681u,0x6d9d6122u,0xfde5380cu,0xa4beea44u,0x4bdecfa9u,0xf6bb4b60u,0xbebfbc70u,
        0x289b7ec6u,0xeaa127fau,0xd4ef3085u,0x04881d05u,0xd9d4d039u,0xe6db99e5u,0x1fa27cf8u,0xc4ac5665u,
        0xf4292244u,0x432aff97u,0xab9423a7u,0xfc93a039u,0x655b59c3u,0x8f0ccc92u,0xffeff47du,0x85845dd1u,
        0x6fa87e4fu,0xfe2ce6e0u,0xa3014314u,0x4e0811a1u,0xf7537e82u,0xbd3af235u,0x2ad7d2bbu,0xeb86d391u
    };
    static constexpr uint32_t S[64] = {
        7,12,17,22,7,12,17,22,7,12,17,22,7,12,17,22,
        5, 9,14,20,5, 9,14,20,5, 9,14,20,5, 9,14,20,
        4,11,16,23,4,11,16,23,4,11,16,23,4,11,16,23,
        6,10,15,21,6,10,15,21,6,10,15,21,6,10,15,21
    };

    uint8_t buf[128];
    for (int i = 0; i < 128; ++i) buf[i] = 0;
    int len = 0;
    while (str[len] != '\0' && len < 110) {
        buf[len] = static_cast<uint8_t>(str[len]);
        len++;
    }
    buf[len] = 0x80u;
    int blocks = (len + 9 <= 64) ? 1 : 2;
    uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;
    int off = blocks * 64 - 8;
    for (int i = 0; i < 8; ++i) buf[off + i] = static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFFu);

    uint32_t a0 = 0x67452301u, b0 = 0xefcdab89u, c0 = 0x98badcfeu, d0 = 0x10325476u;
    for (int blk = 0; blk < blocks; ++blk) {
        uint32_t M[16];
        for (int i = 0; i < 16; ++i) {
            int p = blk * 64 + i * 4;
            M[i] = static_cast<uint32_t>(buf[p])
                 | (static_cast<uint32_t>(buf[p + 1]) << 8)
                 | (static_cast<uint32_t>(buf[p + 2]) << 16)
                 | (static_cast<uint32_t>(buf[p + 3]) << 24);
        }
        uint32_t A = a0, B = b0, C = c0, D = d0;
        for (uint32_t i = 0; i < 64; ++i) {
            uint32_t F, g;
            if (i < 16)      { F = (B & C) | ((~B) & D); g = i; }
            else if (i < 32) { F = (D & B) | ((~D) & C); g = (5u * i + 1u) & 15u; }
            else if (i < 48) { F = B ^ C ^ D;            g = (3u * i + 5u) & 15u; }
            else             { F = C ^ (B | (~D));       g = (7u * i) & 15u; }
            F = F + A + K[i] + M[g];
            A = D; D = C; C = B;
            B = B + md5_rotl(F, S[i]);
        }
        a0 += A; b0 += B; c0 += C; d0 += D;
    }

    uint8_t dig[16];
    uint32_t st[4] = {a0, b0, c0, d0};
    for (int i = 0; i < 4; ++i) {
        dig[i * 4 + 0] = static_cast<uint8_t>(st[i] & 0xFFu);
        dig[i * 4 + 1] = static_cast<uint8_t>((st[i] >> 8) & 0xFFu);
        dig[i * 4 + 2] = static_cast<uint8_t>((st[i] >> 16) & 0xFFu);
        dig[i * 4 + 3] = static_cast<uint8_t>((st[i] >> 24) & 0xFFu);
    }
    out_lo = 0; out_hi = 0;
    for (int i = 0; i < 8; ++i) {
        out_lo = (out_lo << 8) | static_cast<uint64_t>(dig[i]);
        out_hi = (out_hi << 8) | static_cast<uint64_t>(dig[8 + i]);
    }
}

MCCUDA_HD int32_t java_string_hash(const char* s) {
    uint32_t h = 0;
    for (int i = 0; s[i] != '\0'; ++i) {
        h = h * 31u + static_cast<uint8_t>(s[i]);
    }
    return static_cast<int32_t>(h);
}

MCCUDA_HD void format_octave_key(int octave_idx, char out[24]) {
    const char* pfx = "octave_";
    int k = 0;
    while (pfx[k]) { out[k] = pfx[k]; k++; }
    if (octave_idx < 0) { out[k++] = '-'; octave_idx = -octave_idx; }
    char tmp[12];
    int n = 0;
    if (octave_idx == 0) tmp[n++] = '0';
    else {
        while (octave_idx > 0) { tmp[n++] = static_cast<char>('0' + (octave_idx % 10)); octave_idx /= 10; }
    }
    while (n > 0) out[k++] = tmp[--n];
    out[k] = '\0';
}

} // namespace detail

struct XoroshiroPositional {
    uint64_t seed_lo;
    uint64_t seed_hi;

    MCCUDA_HD static XoroshiroPositional fork(Xoroshiro128PP& rng) {
        uint64_t lo = rng.next_u64();
        uint64_t hi = rng.next_u64();
        return {lo, hi};
    }

    MCCUDA_HD Xoroshiro128PP from_hash(const char* s) const {
        uint64_t hlo, hhi;
        detail::md5_seed128(s, hlo, hhi);
        uint64_t lo = seed_lo ^ hlo;
        uint64_t hi = seed_hi ^ hhi;
        if (lo == 0 && hi == 0) {
            lo = 0x9E3779B97F4A7C15ULL;
            hi = 0x6A09E667F3BCC909ULL;
        }
        return {lo, hi};
    }
};

struct LegacyPositional {
    int64_t seed;

    MCCUDA_HD static LegacyPositional fork(LegacyRandomSource& rng) {
        return { rng.next_long() };
    }

    MCCUDA_HD LegacyRandomSource from_hash(const char* s) const {
        int64_t h = static_cast<int64_t>(detail::java_string_hash(s));
        return LegacyRandomSource::from_seed(h ^ seed);
    }
};

template <typename RNG>
MCCUDA_HD void init_perlin_from_rng(MojangPerlinNoise& p, RNG& rng, double offset_scale = 256.0) {
    p.ox = rng.next_double() * offset_scale;
    p.oy = rng.next_double() * offset_scale;
    p.oz = rng.next_double() * offset_scale;
    for (int i = 0; i < 256; ++i) p.perms[i] = static_cast<uint8_t>(i);
    for (int i = 0; i < 256; ++i) {
        int j = rng.next_int(256 - i);
        uint8_t tmp = p.perms[i];
        p.perms[i] = p.perms[i + j];
        p.perms[i + j] = tmp;
    }
}

// ============================================================================
// Exact Minecraft 26.3 SmearedPerlinNoise (used by BlendedNoise / old_blended_noise)
// ============================================================================

struct MojangSmearedPerlin {
    MojangPerlinNoise base;
    double fudge_y_scale;

    template <typename RNG>
    MCCUDA_HD void init(RNG& rng, double fudge_scale) {
        init_perlin_from_rng(base, rng, 256.0);
        fudge_y_scale = fudge_scale;
    }

    MCCUDA_HD float get(double x, double y, double z) const {
        double dx = MojangPerlinNoise::wrap(x) + base.ox;
        double dy = MojangPerlinNoise::wrap(y) + base.oy;
        double dz = MojangPerlinNoise::wrap(z) + base.oz;
        int xi = fast_floor_d(dx);
        int yi = fast_floor_d(dy);
        int zi = fast_floor_d(dz);
        float xf = static_cast<float>(dx - static_cast<double>(xi));
        double yd = dy - static_cast<double>(yi);
        float zf = static_cast<float>(dz - static_cast<double>(zi));

        double d = (y >= 0.0 && y < yd) ? y : yd;
        double fy = floor(d / fudge_y_scale + 1.0000000116860974e-7) * fudge_y_scale;
        float yf_grad = static_cast<float>(yd - fy);
        float yf_fade = static_cast<float>(yd);

        int p0  = base.perm(xi);
        int p1  = base.perm(xi + 1);
        int p00 = base.perm(p0 + yi);
        int p01 = base.perm(p0 + yi + 1);
        int p10 = base.perm(p1 + yi);
        int p11 = base.perm(p1 + yi + 1);

        float n000 = MojangPerlinNoise::grad_dot(base.perm(p00 + zi),     xf,        yf_grad,        zf);
        float n100 = MojangPerlinNoise::grad_dot(base.perm(p10 + zi),     xf - 1.0f, yf_grad,        zf);
        float n010 = MojangPerlinNoise::grad_dot(base.perm(p01 + zi),     xf,        yf_grad - 1.0f, zf);
        float n110 = MojangPerlinNoise::grad_dot(base.perm(p11 + zi),     xf - 1.0f, yf_grad - 1.0f, zf);
        float n001 = MojangPerlinNoise::grad_dot(base.perm(p00 + zi + 1), xf,        yf_grad,        zf - 1.0f);
        float n101 = MojangPerlinNoise::grad_dot(base.perm(p10 + zi + 1), xf - 1.0f, yf_grad,        zf - 1.0f);
        float n011 = MojangPerlinNoise::grad_dot(base.perm(p01 + zi + 1), xf,        yf_grad - 1.0f, zf - 1.0f);
        float n111 = MojangPerlinNoise::grad_dot(base.perm(p11 + zi + 1), xf - 1.0f, yf_grad - 1.0f, zf - 1.0f);

        float u = xf * xf * xf * (xf * (xf * 6.0f - 15.0f) + 10.0f);
        float v = yf_fade * yf_fade * yf_fade * (yf_fade * (yf_fade * 6.0f - 15.0f) + 10.0f);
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
// Exact Minecraft 26.3 NormalNoise (NoiseStack of paired PerlinNoise layers)
// ============================================================================

struct NormalNoiseState {
    static constexpr int MAX_LAYERS = 20;
    MojangPerlinNoise layers[MAX_LAYERS];
    double freqs[MAX_LAYERS];
    float  amps[MAX_LAYERS];
    int    num_layers;

    template <typename RNG, typename POS>
    MCCUDA_HD void init_generic(
        RNG& rng,
        int base_octave,
        double base_amp,
        int octave_count,
        const double* mods,
        int num_mods,
        int norm_mode = 0) // 0=ENABLED, 1=LEGACY, 2=DISABLED
    {
        constexpr double INPUT_FACTOR = 1.0181268882175227;
        double freq = pow(2.0, static_cast<double>(base_octave));
        double amp = base_amp;
        if (norm_mode != 2) {
            amp *= pow(0.5, static_cast<double>(-(octave_count - 1))) /
                   (pow(0.5, static_cast<double>(-octave_count)) - 1.0);
        }

        int oct_idx[12];
        double oct_freq[12];
        double oct_amp[12];
        int n_oct = 0;
        double sum_abs_amp = 0.0;
        double sum_sq_dev = 0.0;
        for (int i = 0; i < octave_count && n_oct < 10; ++i) {
            double m = (num_mods == 0) ? 1.0 : mods[i];
            if (m != 0.0) {
                double a = amp * m;
                oct_idx[n_oct]  = base_octave + i;
                oct_freq[n_oct] = freq;
                oct_amp[n_oct]  = a;
                n_oct++;
                double aa = fabs(a);
                sum_abs_amp += aa;
                double d = 0.2702247831245211 * aa;
                sum_sq_dev += d * d;
            }
            freq *= 2.0;
            amp *= 0.5;
        }

        double est_dev = sqrt(sum_sq_dev);
        double norm_factor = (est_dev == 0.0) ? 0.0 : ((sum_abs_amp * (1.0 / 3.0)) / (est_dev * sqrt(2.0)));
        if (norm_mode == 1 && norm_factor != 0.0) {
            int first_nz = 2147483647, last_nz = -2147483648;
            for (int i = 0; i < octave_count; ++i) {
                double m = (num_mods == 0) ? 1.0 : mods[i];
                if (m != 0.0) {
                    if (i < first_nz) first_nz = i;
                    if (i > last_nz)  last_nz = i;
                }
            }
            double exp_dev = 0.1 * (1.0 + 1.0 / static_cast<double>(last_nz - first_nz + 1));
            norm_factor = (base_amp * 0.5 * (1.0 / 3.0)) / exp_dev;
        }

        POS f1 = POS::fork(rng);
        POS f2 = POS::fork(rng);
        num_layers = 0;
        char key[24];
        for (int i = 0; i < n_oct && num_layers + 2 <= MAX_LAYERS; ++i) {
            detail::format_octave_key(oct_idx[i], key);
            auto r1 = f1.from_hash(key);
            auto r2 = f2.from_hash(key);
            float fa = static_cast<float>(norm_factor * oct_amp[i]);

            init_perlin_from_rng(layers[num_layers], r1, 256.0);
            freqs[num_layers] = oct_freq[i];
            amps[num_layers]  = fa;
            num_layers++;

            init_perlin_from_rng(layers[num_layers], r2, 256.0);
            freqs[num_layers] = oct_freq[i] * INPUT_FACTOR;
            amps[num_layers]  = fa;
            num_layers++;
        }
    }

    // Exact NormalNoise.createForLegacyNetherBiome (used by nether/temperature & nether/vegetation!)
    MCCUDA_HD void init_legacy_nether_biome(
        LegacyRandomSource& rng,
        int base_octave,
        double base_amp,
        int octave_count,
        const double* mods,
        int num_mods)
    {
        constexpr double INPUT_FACTOR = 1.0181268882175227;
        // Compute normalizationFactor identically to NormalNoise constructor
        double freq0 = pow(2.0, static_cast<double>(base_octave));
        double amp0 = base_amp * pow(0.5, static_cast<double>(-(octave_count - 1))) /
                      (pow(0.5, static_cast<double>(-octave_count)) - 1.0);
        double sum_abs = 0.0, sum_sq = 0.0;
        for (int i = 0; i < octave_count; ++i) {
            double m = (num_mods == 0) ? 1.0 : mods[i];
            if (m != 0.0) {
                double aa = fabs(amp0 * m);
                sum_abs += aa;
                double d = 0.2702247831245211 * aa;
                sum_sq += d * d;
            }
            freq0 *= 2.0;
            amp0 *= 0.5;
        }
        double est_dev = sqrt(sum_sq);
        double norm_factor = (est_dev == 0.0) ? 0.0 : ((sum_abs * (1.0 / 3.0)) / (est_dev * sqrt(2.0)));
        float stack_scale = static_cast<float>(norm_factor * base_amp);

        num_layers = 0;
        for (int pass = 0; pass < 2; ++pass) {
            double pass_freq_mul = (pass == 0) ? 1.0 : INPUT_FACTOR;
            int neg_first = -base_octave;
            MojangPerlinNoise tmp_octs[10];
            bool present[10];
            for (int i = 0; i < octave_count; ++i) present[i] = false;

            MojangPerlinNoise p0;
            init_perlin_from_rng(p0, rng, 256.0);
            if (neg_first >= 0 && neg_first < octave_count) {
                double m = (num_mods == 0) ? 1.0 : mods[neg_first];
                if (m != 0.0) { tmp_octs[neg_first] = p0; present[neg_first] = true; }
            }
            for (int i = neg_first - 1; i >= 0; --i) {
                if (i < octave_count) {
                    double m = (num_mods == 0) ? 1.0 : mods[i];
                    if (m != 0.0) {
                        init_perlin_from_rng(tmp_octs[i], rng, 256.0);
                        present[i] = true;
                    } else {
                        rng.consume(262);
                    }
                } else {
                    rng.consume(262);
                }
            }

            double f = pow(2.0, static_cast<double>(-neg_first));
            double a = pow(2.0, static_cast<double>(octave_count - 1)) /
                       (pow(2.0, static_cast<double>(octave_count)) - 1.0);
            for (int i = 0; i < octave_count && num_layers < MAX_LAYERS; ++i) {
                if (present[i]) {
                    double m = (num_mods == 0) ? 1.0 : mods[i];
                    layers[num_layers] = tmp_octs[i];
                    freqs[num_layers]  = f * pass_freq_mul;
                    amps[num_layers]   = static_cast<float>(a * m) * stack_scale;
                    num_layers++;
                }
                f *= 2.0;
                a *= 0.5;
            }
        }
    }

    MCCUDA_HD_FN float get(double x, double y, double z) const {
        float sum = 0.0f;
        for (int i = 0; i < num_layers; ++i) {
            double f = freqs[i];
            sum += layers[i].get(x * f, y * f, z * f) * amps[i];
        }
        return sum;
    }
};

// ============================================================================
// Exact Minecraft 26.3 BlendedNoise (minecraft:old_blended_noise)
// ============================================================================

struct BlendedNoiseState {
    MojangSmearedPerlin min_limit[16];
    MojangSmearedPerlin max_limit[16];
    MojangSmearedPerlin main_noise[8];
    double xz_mult, y_mult;
    double xz_factor, y_factor;
    double min_freqs[16];
    float  min_amps[16];
    double main_freqs[8];
    float  main_amps[8];

    template <typename RNG>
    MCCUDA_HD void init(RNG& rng, double xz_scale, double y_scale, double xz_fac, double y_fac, double smear_mult) {
        xz_mult   = 684.412 * xz_scale;
        y_mult    = 684.412 * y_scale;
        xz_factor = xz_fac;
        y_factor  = y_fac;
        double smear_lim  = y_mult * smear_mult;
        double smear_main = smear_lim / y_factor;

        auto build_fbm = [&](MojangSmearedPerlin* dst, double* freqs, float* amps, int count, double sm, double factor) {
            double f = 1.0;
            double a = factor / (pow(2.0, static_cast<double>(count)) - 1.0);
            for (int i = 0; i < count; ++i) {
                dst[i].init(rng, sm * f);
                freqs[i] = f;
                amps[i]  = static_cast<float>(a);
                f *= 0.5;
                a *= 2.0;
            }
        };

        double dummy_f[16]; float dummy_a[16];
        build_fbm(min_limit,  min_freqs,  min_amps,  16, smear_lim,  0.9999847412109375);
        build_fbm(max_limit,  dummy_f,    dummy_a,   16, smear_lim,  0.9999847412109375);
        build_fbm(main_noise, main_freqs, main_amps,  8, smear_main, 12.75);
    }

    MCCUDA_HD_FN float sample(int x, int y, int z) const {
        double mx = static_cast<double>(x) * (xz_mult / xz_factor);
        double my = static_cast<double>(y) * (y_mult  / y_factor);
        double mz = static_cast<double>(z) * (xz_mult / xz_factor);
        float msum = 0.0f;
        for (int i = 0; i < 8; ++i) {
            double f = main_freqs[i];
            msum += main_noise[i].get(mx * f, my * f, mz * f) * main_amps[i];
        }
        float t = clampf(msum + 0.5f, 0.0f, 1.0f);

        double lx = static_cast<double>(x) * xz_mult;
        double ly = static_cast<double>(y) * y_mult;
        double lz = static_cast<double>(z) * xz_mult;
        float lo = 0.0f, hi = 0.0f;
        if (t < 1.0f) {
            for (int i = 0; i < 16; ++i) {
                double f = min_freqs[i];
                lo += min_limit[i].get(lx * f, ly * f, lz * f) * min_amps[i];
            }
        }
        if (t > 0.0f) {
            for (int i = 0; i < 16; ++i) {
                double f = min_freqs[i];
                hi += max_limit[i].get(lx * f, ly * f, lz * f) * min_amps[i];
            }
        }
        return lo + t * (hi - lo);
    }
};

// ============================================================================
// Exact Minecraft 26.3 SimplexNoise & EndIslandFunction (end_outer_islands)
// ============================================================================

struct EndIslandState {
    uint8_t perms[256];
    double ox, oy, oz;

    MCCUDA_HD void init(int64_t world_seed) {
        LegacyRandomSource rng = LegacyRandomSource::from_seed(world_seed);
        rng.consume(17292);
        // SimplexNoise(rng, zeroOffset=true) still consumes 3 nextDouble() calls in GradientNoise!
        (void)rng.next_double();
        (void)rng.next_double();
        (void)rng.next_double();
        ox = 0.0; oy = 0.0; oz = 0.0;
        for (int i = 0; i < 256; ++i) perms[i] = static_cast<uint8_t>(i);
        for (int i = 0; i < 256; ++i) {
            int j = rng.next_int(256 - i);
            uint8_t tmp = perms[i];
            perms[i] = perms[i + j];
            perms[i + j] = tmp;
        }
    }

    MCCUDA_HD int perm(int i) const { return static_cast<int>(perms[i & 255]); }

    MCCUDA_HD static double grad_dot2(int gi, double x, double y) {
        static constexpr int8_t G[16][2] = {
            {1,1},{-1,1},{1,-1},{-1,-1},{1,0},{-1,0},{1,0},{-1,0},
            {0,1},{0,-1},{0,1},{0,-1},{1,1},{0,-1},{-1,1},{0,-1}
        };
        return static_cast<double>(G[gi][0]) * x + static_cast<double>(G[gi][1]) * y;
    }

    MCCUDA_HD float simplex2d(double x, double y) const {
        constexpr double SQRT3 = 1.7320508075688772;
        constexpr double F2 = 0.5 * (SQRT3 - 1.0);
        constexpr double G2 = (3.0 - SQRT3) / 6.0;
        double s = (x + y) * F2;
        int i = fast_floor_d(x + s);
        int j = fast_floor_d(y + s);
        double t = static_cast<double>(i + j) * G2;
        double x0 = x - (static_cast<double>(i) - t);
        double y0 = y - (static_cast<double>(j) - t);
        int i1 = (x0 > y0) ? 1 : 0;
        int j1 = (x0 > y0) ? 0 : 1;
        double x1 = x0 - static_cast<double>(i1) + G2;
        double y1 = y0 - static_cast<double>(j1) + G2;
        double x2 = x0 - 1.0 + 2.0 * G2;
        double y2 = y0 - 1.0 + 2.0 * G2;

        int ii = i & 255, jj = j & 255;
        int gi0 = perm(ii + perm(jj)) % 12;
        int gi1 = perm(ii + i1 + perm(jj + j1)) % 12;
        int gi2 = perm(ii + 1 + perm(jj + 1)) % 12;

        auto corner = [](int gi, double cx, double cy) -> double {
            double r = 0.5 - cx * cx - cy * cy;
            if (r < 0.0) return 0.0;
            r *= r;
            return r * r * grad_dot2(gi, cx, cy);
        };
        return static_cast<float>(70.0 * (corner(gi0, x0, y0) + corner(gi1, x1, y1) + corner(gi2, x2, y2)));
    }

    MCCUDA_HD_FN float sample(int x, int z) const {
        int gx = x / 8;
        int gz = z / 8;
        int hx = gx / 2;
        int hz = gz / 2;
        int rx = gx % 2;
        int rz = gz % 2;
        float best = -100.0f;
        for (int dx = -12; dx <= 12; ++dx) {
            for (int dz = -12; dz <= 12; ++dz) {
                int64_t cx = static_cast<int64_t>(hx + dx);
                int64_t cz = static_cast<int64_t>(hz + dz);
                if (cx * cx + cz * cz > 4096LL && simplex2d(static_cast<double>(cx), static_cast<double>(cz)) < -0.9f) {
                    float f = fmodf(fabsf(static_cast<float>(cx)) * 3439.0f + fabsf(static_cast<float>(cz)) * 147.0f, 13.0f) + 9.0f;
                    float ox_ = static_cast<float>(rx - dx * 2);
                    float oz_ = static_cast<float>(rz - dz * 2);
                    float h = 100.0f - sqrtf(ox_ * ox_ + oz_ * oz_) * f;
                    h = clampf(h, -100.0f, 80.0f);
                    if (h > best) best = h;
                }
            }
        }
        return (best - 8.0f) / 128.0f;
    }
};

// ============================================================================
// Exact Minecraft 26.3 DensityFunction Primitive Helpers & CubicSpline
// ============================================================================

MCCUDA_HD float df_squeeze(float v) {
    float c = clampf(v, -1.0f, 1.0f);
    return c * 0.5f - (c * c * c) / 24.0f;
}

MCCUDA_HD float df_gradient(int coord, int from_c, int to_c, float from_v, float to_v) {
    float t = static_cast<float>(coord - from_c) / static_cast<float>(to_c - from_c);
    t = clampf(t, 0.0f, 1.0f);
    return from_v + t * (to_v - from_v);
}

MCCUDA_HD float df_cubic_spline(
    float x,
    int n,
    const float* locs,
    const float* vals,
    const float* derivs)
{
    if (n <= 0) return 0.0f;
    if (n == 1) return vals[0];
    if (x < locs[0]) {
        return vals[0] + derivs[0] * (x - locs[0]);
    }
    if (x >= locs[n - 1]) {
        return vals[n - 1] + derivs[n - 1] * (x - locs[n - 1]);
    }
    int i = 0;
    while (i + 1 < n - 1 && x >= locs[i + 1]) i++;
    float x0 = locs[i], x1 = locs[i + 1];
    float y0 = vals[i], y1 = vals[i + 1];
    float d0 = derivs[i], d1 = derivs[i + 1];
    float dx = x1 - x0;
    float t  = (x - x0) / dx;
    float p  = d0 * dx - (y1 - y0);
    float q  = -d1 * dx + (y1 - y0);
    return (y0 + t * (y1 - y0)) + t * (1.0f - t) * (p + t * (q - p));
}

struct NrSplineNode {
    uint8_t  coord_id;   // 0=continents, 1=erosion, 2=ridges, 3=ridges_folded
    uint8_t  num_pts;
    uint16_t start_pt;
};

struct NrSplinePt {
    float   loc;
    float   val;         // constant value if child_node < 0
    float   deriv;
    int16_t child_node;  // >= 0 means nested NrSplineNode index
    int16_t _pad;
};

// Iterative (zero-recursion!) exact MC 26.3 nested CubicSpline evaluator (max depth 5)
MCCUDA_HD_FN float eval_nr_spline(
    int root_node,
    const float coords[4],
    const NrSplineNode* nodes,
    const NrSplinePt* pts)
{
    struct Frame {
        int   node_idx;
        int   stage;   // 0=enter, 1=have y0 need y1, 2=extrapolate_lo/hi
        int   seg;     // segment index i
        float c;
        float y0;
    };
    Frame st[8];
    int sp = 0;
    st[sp++] = {root_node, 0, 0, 0.0f, 0.0f};
    float ret = 0.0f;

    while (sp > 0) {
        Frame& f = st[sp - 1];
        const NrSplineNode& nd = nodes[f.node_idx];
        int n = nd.num_pts;
        int base = nd.start_pt;
        if (f.stage == 0) {
            float c = coords[nd.coord_id];
            f.c = c;
            if (n <= 1) {
                const NrSplinePt& p0 = pts[base];
                if (p0.child_node < 0) { ret = p0.val; sp--; continue; }
                f.stage = 3; // pass-through child
                st[sp++] = {p0.child_node, 0, 0, 0.0f, 0.0f};
                continue;
            }
            if (c < pts[base].loc) {
                const NrSplinePt& p0 = pts[base];
                if (p0.child_node < 0) {
                    ret = p0.val + p0.deriv * (c - p0.loc);
                    sp--; continue;
                }
                f.stage = 2; f.seg = 0;
                st[sp++] = {p0.child_node, 0, 0, 0.0f, 0.0f};
                continue;
            }
            if (c >= pts[base + n - 1].loc) {
                const NrSplinePt& pn = pts[base + n - 1];
                if (pn.child_node < 0) {
                    ret = pn.val + pn.deriv * (c - pn.loc);
                    sp--; continue;
                }
                f.stage = 2; f.seg = n - 1;
                st[sp++] = {pn.child_node, 0, 0, 0.0f, 0.0f};
                continue;
            }
            int i = 0;
            while (i + 1 < n - 1 && c >= pts[base + i + 1].loc) i++;
            f.seg = i;
            const NrSplinePt& p0 = pts[base + i];
            const NrSplinePt& p1 = pts[base + i + 1];
            if (p0.child_node < 0 && p1.child_node < 0) {
                float dx = p1.loc - p0.loc;
                float t = (c - p0.loc) / dx;
                float pv = p0.deriv * dx - (p1.val - p0.val);
                float qv = -p1.deriv * dx + (p1.val - p0.val);
                ret = (p0.val + t * (p1.val - p0.val)) + t * (1.0f - t) * (pv + t * (qv - pv));
                sp--; continue;
            }
            if (p0.child_node < 0) {
                f.y0 = p0.val;
                f.stage = 1;
                st[sp++] = {p1.child_node, 0, 0, 0.0f, 0.0f};
                continue;
            }
            f.stage = 4; // waiting for y0
            st[sp++] = {p0.child_node, 0, 0, 0.0f, 0.0f};
        } else if (f.stage == 2) {
            const NrSplinePt& pe = pts[base + f.seg];
            ret = ret + pe.deriv * (f.c - pe.loc);
            sp--;
        } else if (f.stage == 3) {
            sp--;
        } else if (f.stage == 4) {
            f.y0 = ret;
            const NrSplinePt& p1 = pts[base + f.seg + 1];
            if (p1.child_node < 0) {
                const NrSplinePt& p0 = pts[base + f.seg];
                float dx = p1.loc - p0.loc;
                float t = (f.c - p0.loc) / dx;
                float pv = p0.deriv * dx - (p1.val - f.y0);
                float qv = -p1.deriv * dx + (p1.val - f.y0);
                ret = (f.y0 + t * (p1.val - f.y0)) + t * (1.0f - t) * (pv + t * (qv - pv));
                sp--;
            } else {
                f.stage = 1;
                st[sp++] = {p1.child_node, 0, 0, 0.0f, 0.0f};
            }
        } else { // stage == 1: ret is y1
            const NrSplinePt& p0 = pts[base + f.seg];
            const NrSplinePt& p1 = pts[base + f.seg + 1];
            float y0 = f.y0, y1 = ret;
            float dx = p1.loc - p0.loc;
            float t = (f.c - p0.loc) / dx;
            float pv = p0.deriv * dx - (y1 - y0);
            float qv = -p1.deriv * dx + (y1 - y0);
            ret = (y0 + t * (y1 - y0)) + t * (1.0f - t) * (pv + t * (qv - pv));
            sp--;
        }
    }
    return ret;
}

} // namespace mccuda
