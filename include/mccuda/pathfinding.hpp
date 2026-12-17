#pragma once

#include "mccuda/constants.hpp"
#include "mccuda/math_utils.hpp"
#include "mccuda/registry_types.hpp"
#include "mccuda/generated/ids.hpp"
#include "mccuda/world.hpp"

namespace mccuda {

// ============================================================================
// Bounded Zero-Allocation GPU 3D Voxel A* Pathfinder
// Navigates walls, 1-block step-ups, safe drop-downs, and avoids lava/fire/cactus
// ============================================================================

MCCUDA_HD bool is_voxel_walkable(
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    const RegistryTables& reg,
    int x, int y, int z)
{
    if (!world_in_bounds(pool, x, y, z) || y < 1 || y >= pool.size_y - 2) return false;
    uint16_t b_below = world_get_block(pool, delta, x, y - 1, z);
    uint16_t b_feet  = world_get_block(pool, delta, x, y,     z);
    uint16_t b_head  = world_get_block(pool, delta, x, y + 1, z);

    const BlockProps& p_below = reg.blocks[b_below];
    const BlockProps& p_feet  = reg.blocks[b_feet];
    const BlockProps& p_head  = reg.blocks[b_head];

    // Must have solid non-hazardous floor (and not a 1.5m fence)
    if (!(p_below.flags & BF_HAS_COLLISION) || p_below.shape_class == SHAPE_FENCE) return false;
    if (p_below.behavior_class == BEHAVIOR_LAVA || p_below.behavior_class == BEHAVIOR_MAGMA ||
        p_below.behavior_class == BEHAVIOR_CACTUS || p_below.behavior_class == BEHAVIOR_FIRE) return false;

    // Feet & head must be passable and non-hazardous
    uint8_t meta_f = 0;
    world_get_block_and_meta(pool, delta, x, y, z, &meta_f);
    bool feet_open = !(p_feet.flags & BF_HAS_COLLISION) ||
                     (p_feet.behavior_class == BEHAVIOR_DOOR && (meta_f & 1u));
    if (!feet_open || (p_head.flags & BF_HAS_COLLISION)) return false;
    if (p_feet.behavior_class == BEHAVIOR_LAVA || p_feet.behavior_class == BEHAVIOR_FIRE ||
        p_feet.behavior_class == BEHAVIOR_CACTUS || p_feet.behavior_class == BEHAVIOR_SWEET_BERRY) return false;

    return true;
}

struct AStarNode {
    int16_t x, y, z;
    int16_t g;
    int16_t f;
    int8_t  parent;
    uint8_t closed;
};

// Computes next immediate 3D waypoint toward (gx, gy, gz) using fixed-memory GPU A*
MCCUDA_HD_FN bool gpu_astar_next_waypoint(
    const BaseWorldPool& pool,
    const WorldDeltaView& delta,
    const RegistryTables& reg,
    int sx, int sy, int sz,
    int gx, int gy, int gz,
    float& out_wx, float& out_wy, float& out_wz)
{
    constexpr int MAX_NODES = 48;
    AStarNode nodes[MAX_NODES];
    int count = 0;

    auto heuristic = [&](int x, int y, int z) -> int16_t {
        return static_cast<int16_t>(abs(gx - x) + abs(gy - y) + abs(gz - z));
    };

    nodes[count++] = {
        static_cast<int16_t>(sx), static_cast<int16_t>(sy), static_cast<int16_t>(sz),
        0, heuristic(sx, sy, sz), -1, 0
    };

    int best_idx = 0;
    int16_t best_h = nodes[0].f;

    const int dxs[4] = {1, -1, 0, 0};
    const int dzs[4] = {0, 0, 1, -1};

    for (int iter = 0; iter < 32; ++iter) {
        // Pick lowest f open node
        int cur = -1;
        int16_t min_f = 30000;
        for (int i = 0; i < count; ++i) {
            if (!nodes[i].closed && nodes[i].f < min_f) {
                min_f = nodes[i].f;
                cur = i;
            }
        }
        if (cur < 0) break;
        nodes[cur].closed = 1;

        int cx = nodes[cur].x, cy = nodes[cur].y, cz = nodes[cur].z;
        int16_t ch = heuristic(cx, cy, cz);
        if (ch < best_h) {
            best_h = ch;
            best_idx = cur;
        }
        if (ch <= 1) {
            best_idx = cur;
            break;
        }

        // Expand 4 cardinal neighbors with dy in {0, +1 step-up, -1/-2 safe drop}
        for (int d = 0; d < 4; ++d) {
            int nx = cx + dxs[d];
            int nz = cz + dzs[d];
            int ny = -1;
            const int dy_try[4] = {0, 1, -1, -2};
            for (int k = 0; k < 4; ++k) {
                int ty = cy + dy_try[k];
                if (is_voxel_walkable(pool, delta, reg, nx, ty, nz)) {
                    // For step-up, verify headroom above current pos
                    if (dy_try[k] == 1 && (reg.blocks[world_get_block(pool, delta, cx, cy + 2, cz)].flags & BF_HAS_COLLISION)) {
                        continue;
                    }
                    ny = ty;
                    break;
                }
            }
            if (ny < 0) continue;

            int16_t ng = static_cast<int16_t>(nodes[cur].g + 1);
            int existing = -1;
            for (int i = 0; i < count; ++i) {
                if (nodes[i].x == nx && nodes[i].y == ny && nodes[i].z == nz) {
                    existing = i;
                    break;
                }
            }
            if (existing >= 0) {
                if (ng < nodes[existing].g) {
                    nodes[existing].g = ng;
                    nodes[existing].f = static_cast<int16_t>(ng + heuristic(nx, ny, nz));
                    nodes[existing].parent = static_cast<int8_t>(cur);
                    nodes[existing].closed = 0;
                }
            } else if (count < MAX_NODES) {
                nodes[count++] = {
                    static_cast<int16_t>(nx), static_cast<int16_t>(ny), static_cast<int16_t>(nz),
                    ng, static_cast<int16_t>(ng + heuristic(nx, ny, nz)),
                    static_cast<int8_t>(cur), 0
                };
            }
        }
    }

    if (best_idx <= 0) return false;

    // Backtrack to the first step after start (sx, sy, sz)
    int step_idx = best_idx;
    for (int guard = 0; guard < MAX_NODES; ++guard) {
        int p = nodes[step_idx].parent;
        if (p <= 0) break;
        step_idx = p;
    }

    out_wx = static_cast<float>(nodes[step_idx].x) + 0.5f;
    out_wy = static_cast<float>(nodes[step_idx].y);
    out_wz = static_cast<float>(nodes[step_idx].z) + 0.5f;
    return true;
}

} // namespace mccuda
