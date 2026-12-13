#pragma once

#include <cmath>
#include <cstdint>
#include "mcsim/constants.hpp"
#include "mcsim/types.hpp"

namespace mcsim {

// ============================================================================
// Math, PRNG, Angle Normalization, and Exact MC AABB Raycast Utilities
// ============================================================================

MCSIM_HD float clamp_f(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

MCSIM_HD real_t clamp_r(real_t v, real_t lo, real_t hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

MCSIM_HD float abs_f(float v) {
    return v < 0.0f ? -v : v;
}

MCSIM_HD real_t abs_r(real_t v) {
    return v < real_t(0) ? -v : v;
}

MCSIM_HD float min_f(float a, float b) { return a < b ? a : b; }
MCSIM_HD float max_f(float a, float b) { return a > b ? a : b; }
MCSIM_HD real_t min_r(real_t a, real_t b) { return a < b ? a : b; }
MCSIM_HD real_t max_r(real_t a, real_t b) { return a > b ? a : b; }

// Fast, high-quality 64-bit SplitMix64 / XorShift64* PRNG for per-arena RNG on GPU.
MCSIM_HD uint64_t rng_next_u64(uint64_t& state) {
    uint64_t x = state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    state = x;
    return x * 2685821657736338717ULL;
}

MCSIM_HD uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Uniform float in [0, 1)
MCSIM_HD float rng_uniform(uint64_t& state) {
    return static_cast<float>(rng_next_u64(state) >> 40) * (1.0f / 16777216.0f);
}

// Uniform float in [lo, hi)
MCSIM_HD float rng_range(uint64_t& state, float lo, float hi) {
    return lo + (hi - lo) * rng_uniform(state);
}

// Wrap degrees into [-180, 180)
MCSIM_HD float wrap_degrees(float deg) {
    float f = fmodf(deg, 360.0f);
    if (f >= 180.0f) f -= 360.0f;
    if (f < -180.0f) f += 360.0f;
    return f;
}

// Exact Minecraft Entity.calculateViewVector(pitch, yaw):
//   rx = pitch * DEG_TO_RAD
//   ry = -yaw  * DEG_TO_RAD
//   vx = sin(ry) * cos(rx)
//   vy = -sin(rx)
//   vz = cos(ry) * cos(rx)
MCSIM_HD void calculate_view_vector(float pitch_deg, float yaw_deg,
                                    real_t& out_x, real_t& out_y, real_t& out_z) {
    const float rx = pitch_deg * mc::DEG_TO_RAD;
    const float ry = -yaw_deg * mc::DEG_TO_RAD;
    const float cos_ry = cosf(ry);
    const float sin_ry = sinf(ry);
    const float cos_rx = cosf(rx);
    const float sin_rx = sinf(rx);
    out_x = static_cast<real_t>(sin_ry * cos_rx);
    out_y = static_cast<real_t>(-sin_rx);
    out_z = static_cast<real_t>(cos_ry * cos_rx);
}

struct AABB {
    real_t min_x, min_y, min_z;
    real_t max_x, max_y, max_z;
};

MCSIM_HD AABB player_aabb(const PlayerState& p) {
    const real_t hw = static_cast<real_t>(mc::PLAYER_HALF_WIDTH);
    const real_t h  = static_cast<real_t>(p.is_crouching ? mc::PLAYER_HEIGHT_CROUCHING
                                                         : mc::PLAYER_HEIGHT_STANDING);
    return AABB{p.x - hw, p.y, p.z - hw, p.x + hw, p.y + h, p.z + hw};
}

MCSIM_HD real_t player_eye_y(const PlayerState& p) {
    return p.y + static_cast<real_t>(p.is_crouching ? mc::PLAYER_EYE_CROUCHING
                                                    : mc::PLAYER_EYE_STANDING);
}

MCSIM_HD bool aabb_intersects(const AABB& a, const AABB& b) {
    return (a.min_x < b.max_x && a.max_x > b.min_x) &&
           (a.min_y < b.max_y && a.max_y > b.min_y) &&
           (a.min_z < b.max_z && a.max_z > b.min_z);
}

MCSIM_HD bool aabb_contains(const AABB& b, real_t px, real_t py, real_t pz) {
    return px >= b.min_x && px < b.max_x &&
           py >= b.min_y && py < b.max_y &&
           pz >= b.min_z && pz < b.max_z;
}

// Exact net.minecraft.world.phys.AABB.distanceToSqr(Vec3)
MCSIM_HD real_t aabb_distance_sqr_to_point(const AABB& b, real_t px, real_t py, real_t pz) {
    const real_t dx = max_r(max_r(b.min_x - px, px - b.max_x), real_t(0));
    const real_t dy = max_r(max_r(b.min_y - py, py - b.max_y), real_t(0));
    const real_t dz = max_r(max_r(b.min_z - pz, pz - b.max_z), real_t(0));
    return dx * dx + dy * dy + dz * dz;
}

// Exact slab ray-segment intersection matching Minecraft AABB.clip(start, end)
// + ProjectileUtil.getEntityHitResult (including canBePickedFromInside = true).
// Returns true if segment [origin, origin + dir * max_dist] hits box `b`,
// writing the hit distance `out_dist` (0 if origin is inside `b`).
MCSIM_HD bool ray_hits_aabb(const AABB& b,
                            real_t ox, real_t oy, real_t oz,
                            real_t dx, real_t dy, real_t dz,
                            real_t max_dist,
                            real_t& out_dist) {
    if (aabb_contains(b, ox, oy, oz)) {
        out_dist = real_t(0);
        return true;
    }

    const real_t sx = dx * max_dist;
    const real_t sy = dy * max_dist;
    const real_t sz = dz * max_dist;

    real_t tmin = real_t(0);
    real_t tmax = real_t(1);

    // X slab
    if (abs_r(sx) < real_t(1e-7)) {
        if (ox < b.min_x || ox > b.max_x) return false;
    } else {
        const real_t inv = real_t(1) / sx;
        real_t t0 = (b.min_x - ox) * inv;
        real_t t1 = (b.max_x - ox) * inv;
        if (t0 > t1) { real_t tmp = t0; t0 = t1; t1 = tmp; }
        tmin = max_r(tmin, t0);
        tmax = min_r(tmax, t1);
        if (tmin > tmax) return false;
    }

    // Y slab
    if (abs_r(sy) < real_t(1e-7)) {
        if (oy < b.min_y || oy > b.max_y) return false;
    } else {
        const real_t inv = real_t(1) / sy;
        real_t t0 = (b.min_y - oy) * inv;
        real_t t1 = (b.max_y - oy) * inv;
        if (t0 > t1) { real_t tmp = t0; t0 = t1; t1 = tmp; }
        tmin = max_r(tmin, t0);
        tmax = min_r(tmax, t1);
        if (tmin > tmax) return false;
    }

    // Z slab
    if (abs_r(sz) < real_t(1e-7)) {
        if (oz < b.min_z || oz > b.max_z) return false;
    } else {
        const real_t inv = real_t(1) / sz;
        real_t t0 = (b.min_z - oz) * inv;
        real_t t1 = (b.max_z - oz) * inv;
        if (t0 > t1) { real_t tmp = t0; t0 = t1; t1 = tmp; }
        tmin = max_r(tmin, t0);
        tmax = min_r(tmax, t1);
        if (tmin > tmax) return false;
    }

    out_dist = tmin * max_dist;
    return true;
}

} // namespace mcsim
