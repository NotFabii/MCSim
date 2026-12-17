#define MCSIM_BUILD_DLL

#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <new>

#include "mcsim/constants.hpp"
#include "mcsim/config.hpp"
#include "mcsim/types.hpp"
#include "mcsim/math_utils.hpp"
#include "mcsim/physics.hpp"
#include "mcsim/combat.hpp"
#include "mcsim/step.hpp"
#include "mcsim/api.h"

namespace {

constexpr int BLOCK_SIZE = 256;

static_assert(sizeof(MCSimConfigC) == sizeof(mcsim::SimConfig),
              "MCSimConfigC ABI mismatch with mcsim::SimConfig");

inline mcsim::SimConfig to_cpp_config(const MCSimConfigC* c) {
    if (!c) return mcsim::default_sword_config();
    mcsim::SimConfig out;
    std::memcpy(&out, c, sizeof(out));
    return out;
}

inline int grid_for(int32_t n) {
    return (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
}

__global__ void kernel_init_rng(uint64_t* rng_state, int32_t num_envs, uint64_t base_seed) {
    const int32_t env_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (env_id >= num_envs) return;
    uint64_t s = mcsim::splitmix64(base_seed ^ (static_cast<uint64_t>(env_id) * 0x9e3779b97f4a7c15ULL + 1ULL));
    if (s == 0ULL) s = 0x2545F4914F6CDD1DULL;
    rng_state[env_id] = s;
}

__global__ void kernel_reset(mcsim::ArenaSoA soa,
                             const uint8_t* mask,
                             mcsim::SimConfig cfg,
                             float* obs_out) {
    const int32_t env_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (env_id >= soa.num_envs) return;

    if (!mask || mask[env_id] != 0) {
        mcsim::reset_arena_impl(soa, env_id, cfg);
    }

    if (obs_out) {
        const mcsim::PlayerState p0 = mcsim::load_player(soa, env_id, 0);
        const mcsim::PlayerState p1 = mcsim::load_player(soa, env_id, 1);
        float* base = obs_out + static_cast<size_t>(env_id) * 2 * mcsim::mc::OBS_DIM;
        mcsim::write_player_obs(p0, p1, 0, nullptr, cfg, base);
        mcsim::write_player_obs(p1, p0, 1, nullptr, cfg, base + mcsim::mc::OBS_DIM);
    }
}

__global__ void kernel_extract_obs(mcsim::ArenaSoA soa,
                                   mcsim::SimConfig cfg,
                                   float* obs_out) {
    const int32_t env_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (env_id >= soa.num_envs) return;

    const mcsim::PlayerState p0 = mcsim::load_player(soa, env_id, 0);
    const mcsim::PlayerState p1 = mcsim::load_player(soa, env_id, 1);
    mcsim::ProjectileState projs[mcsim::mc::MAX_PROJECTILES_PER_ARENA];
    if (cfg.kit_id != mcsim::mc::KIT_SWORD) {
        for (int32_t k = 0; k < mcsim::mc::MAX_PROJECTILES_PER_ARENA; ++k) {
            projs[k] = mcsim::load_proj(soa, env_id, k);
        }
    }
    const mcsim::ProjectileState* p_ptr = (cfg.kit_id != mcsim::mc::KIT_SWORD) ? projs : nullptr;
    float* base = obs_out + static_cast<size_t>(env_id) * 2 * mcsim::mc::OBS_DIM;
    mcsim::write_player_obs(p0, p1, 0, p_ptr, cfg, base);
    mcsim::write_player_obs(p1, p0, 1, p_ptr, cfg, base + mcsim::mc::OBS_DIM);
}

__device__ __forceinline__ mcsim::PlayerAction decode_action(const int8_t* disc, const float* aim, int32_t slot) {
    const int8_t* d = disc + static_cast<size_t>(slot) * mcsim::mc::DISCRETE_ACTION_DIM;
    const float*  a = aim  + static_cast<size_t>(slot) * mcsim::mc::AIM_ACTION_DIM;
    mcsim::PlayerAction out;
    out.forward     = d[0];
    out.strafe      = d[1];
    out.jump        = d[2];
    out.sprint      = d[3];
    out.sneak       = d[4];
    out.attack      = d[5];
    out.use_item     = d[6];
    out.item_slot    = d[7];
    out.offhand_slot = d[8];
    out.delta_yaw    = a[0];
    out.delta_pitch  = a[1];
    return out;
}

__global__ void kernel_step(mcsim::ArenaSoA soa,
                            const int8_t* actions_discrete,
                            const float*  actions_aim,
                            mcsim::SimConfig cfg,
                            float*   obs_out,
                            float*   dmg_dealt_out,
                            float*   dmg_taken_out,
                            uint8_t* hit_flags_out,
                            uint8_t* dones_out) {
    const int32_t env_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (env_id >= soa.num_envs) return;

    const mcsim::PlayerAction act0 = decode_action(actions_discrete, actions_aim, env_id * 2 + 0);
    const mcsim::PlayerAction act1 = decode_action(actions_discrete, actions_aim, env_id * 2 + 1);

    mcsim::step_arena_impl(soa, env_id, act0, act1, cfg,
                           obs_out, dmg_dealt_out, dmg_taken_out, hit_flags_out, dones_out);
}

__global__ void kernel_pack_states(mcsim::ArenaSoA soa,
                                   MCSimPlayerStateC* states_out,
                                   int32_t* ticks_out) {
    const int32_t env_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (env_id >= soa.num_envs) return;

    for (int p = 0; p < 2; ++p) {
        const mcsim::PlayerState s = mcsim::load_player(soa, env_id, p);
        MCSimPlayerStateC& o = states_out[env_id * 2 + p];
        o.x               = static_cast<float>(s.x);
        o.y               = static_cast<float>(s.y);
        o.z               = static_cast<float>(s.z);
        o.vx              = static_cast<float>(s.vx);
        o.vy              = static_cast<float>(s.vy);
        o.vz              = static_cast<float>(s.vz);
        o.yaw             = s.yaw;
        o.pitch           = s.pitch;
        o.health          = s.health;
        o.fall_distance   = s.fall_distance;
        o.last_hurt       = s.last_hurt;
        o.saturation      = s.saturation;
        o.exhaustion      = s.exhaustion;
        o.attack_ticker   = s.attack_ticker;
        o.hurt_time       = s.hurt_time;
        o.damage_cooldown = s.damage_cooldown;
        o.no_jump_delay   = s.no_jump_delay;
        o.food_level      = s.food_level;
        o.food_tick_timer = s.food_tick_timer;
        o.on_ground       = s.on_ground;
        o.is_sprinting    = s.is_sprinting;
        o.is_crouching    = s.is_crouching;
        o.horiz_collision = s.horiz_collision;
        o.selected_slot   = s.selected_slot;
        o.use_kind        = s.use_kind;
        o.crossbow_loaded = s.crossbow_loaded;
        o.item_cooldown   = s.item_cooldown;
        o.use_ticks       = s.use_ticks;
        o.shield_cooldown = s.shield_cooldown;
        o.arrows          = s.arrows;
        o.heal_pots       = s.heal_pots;
        o.speed_pots      = s.speed_pots;
        o.strength_pots   = s.strength_pots;
        o.food_items      = s.food_items;
        o.speed_ticks     = s.speed_ticks;
        o.strength_ticks  = s.strength_ticks;
        o.absorption      = s.absorption;
        o.ignore_fall_y   = s.ignore_fall_y;
        o.regen_ticks     = s.regen_ticks;
        o.absorption_ticks= s.absorption_ticks;
        o.wind_charges    = s.wind_charges;
        o.pearls          = s.pearls;
        o.totems          = s.totems;
        o.is_gliding      = s.is_gliding;
        o.wearing_elytra  = s.wearing_elytra;
        o.offhand_slot    = s.offhand_slot;
        o.wind_charge_cd  = s.wind_charge_cd;
        o.pearl_cd        = s.pearl_cd;
        o.prev_jump       = s.prev_jump;
        o.firework_ticks  = s.firework_ticks;
    }
    if (ticks_out) {
        ticks_out[env_id] = soa.tick_count[env_id];
    }
}

__global__ void kernel_unpack_states(mcsim::ArenaSoA soa,
                                     const MCSimPlayerStateC* states_in,
                                     const int32_t* ticks_in) {
    const int32_t env_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (env_id >= soa.num_envs) return;

    for (int p = 0; p < 2; ++p) {
        const MCSimPlayerStateC& in = states_in[env_id * 2 + p];
        mcsim::PlayerState s{};
        s.x               = static_cast<mcsim::real_t>(in.x);
        s.y               = static_cast<mcsim::real_t>(in.y);
        s.z               = static_cast<mcsim::real_t>(in.z);
        s.vx              = static_cast<mcsim::real_t>(in.vx);
        s.vy              = static_cast<mcsim::real_t>(in.vy);
        s.vz              = static_cast<mcsim::real_t>(in.vz);
        s.yaw             = in.yaw;
        s.pitch           = in.pitch;
        s.health          = in.health;
        s.fall_distance   = in.fall_distance;
        s.last_hurt       = in.last_hurt;
        s.saturation      = in.saturation;
        s.exhaustion      = in.exhaustion;
        s.attack_ticker   = in.attack_ticker;
        s.hurt_time       = in.hurt_time;
        s.damage_cooldown = in.damage_cooldown;
        s.no_jump_delay   = in.no_jump_delay;
        s.food_level      = in.food_level;
        s.food_tick_timer = in.food_tick_timer;
        s.on_ground       = in.on_ground;
        s.is_sprinting    = in.is_sprinting;
        s.is_crouching    = in.is_crouching;
        s.horiz_collision = in.horiz_collision;
        s.selected_slot   = in.selected_slot;
        s.use_kind        = in.use_kind;
        s.crossbow_loaded = in.crossbow_loaded;
        s.item_cooldown   = in.item_cooldown;
        s.use_ticks       = in.use_ticks;
        s.shield_cooldown = in.shield_cooldown;
        s.arrows          = in.arrows;
        s.heal_pots       = in.heal_pots;
        s.speed_pots      = in.speed_pots;
        s.strength_pots   = in.strength_pots;
        s.food_items      = in.food_items;
        s.speed_ticks     = in.speed_ticks;
        s.strength_ticks  = in.strength_ticks;
        s.absorption      = in.absorption;
        s.ignore_fall_y   = in.ignore_fall_y;
        s.regen_ticks     = in.regen_ticks;
        s.absorption_ticks= in.absorption_ticks;
        s.wind_charges    = in.wind_charges;
        s.pearls          = in.pearls;
        s.totems          = in.totems;
        s.is_gliding      = in.is_gliding;
        s.wearing_elytra  = in.wearing_elytra;
        s.offhand_slot    = in.offhand_slot;
        s.wind_charge_cd  = in.wind_charge_cd;
        s.pearl_cd        = in.pearl_cd;
        s.prev_jump       = in.prev_jump;
        s.firework_ticks  = in.firework_ticks;
        mcsim::store_player(soa, env_id, p, s);
    }
    if (ticks_in) {
        soa.tick_count[env_id] = ticks_in[env_id];
    }
    soa.done_state[env_id] = mcsim::mc::DONE_RUNNING;
}

__global__ void kernel_pack_projectiles(mcsim::ArenaSoA soa, MCSimProjectileC* proj_out) {
    const int32_t env_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (env_id >= soa.num_envs) return;

    for (int32_t k = 0; k < mcsim::mc::MAX_PROJECTILES_PER_ARENA; ++k) {
        const mcsim::ProjectileState pr = mcsim::load_proj(soa, env_id, k);
        MCSimProjectileC& o = proj_out[env_id * mcsim::mc::MAX_PROJECTILES_PER_ARENA + k];
        o.x       = static_cast<float>(pr.x);
        o.y       = static_cast<float>(pr.y);
        o.z       = static_cast<float>(pr.z);
        o.vx      = static_cast<float>(pr.vx);
        o.vy      = static_cast<float>(pr.vy);
        o.vz      = static_cast<float>(pr.vz);
        o.owner   = pr.owner;
        o.kind    = pr.kind;
        o.is_crit = pr.is_crit;
        o.age     = pr.age;
    }
}

template <typename T>
bool alloc_dev(T*& ptr, size_t count) {
    return cudaMalloc(reinterpret_cast<void**>(&ptr), count * sizeof(T)) == cudaSuccess;
}

} // namespace

struct MCSimHandle {
    int32_t          device_id   = 0;
    cudaStream_t     stream      = nullptr;
    bool             owns_stream = true;
    mcsim::SimConfig cfg{};
    mcsim::ArenaSoA  soa{};

    // Persistent device staging buffers for host-side convenience API
    int8_t*            d_act_disc  = nullptr;
    float*             d_act_aim   = nullptr;
    float*             d_obs       = nullptr;
    float*             d_dmg_dealt = nullptr;
    float*             d_dmg_taken = nullptr;
    uint8_t*           d_hit_flags = nullptr;
    uint8_t*           d_dones     = nullptr;
    MCSimPlayerStateC* d_states    = nullptr;
    MCSimProjectileC*  d_projs     = nullptr;
    int32_t*           d_ticks     = nullptr;
};

extern "C" {

int32_t mcsim_obs_dim(void)             { return mcsim::mc::OBS_DIM; }
int32_t mcsim_discrete_action_dim(void) { return mcsim::mc::DISCRETE_ACTION_DIM; }
int32_t mcsim_aim_action_dim(void)      { return mcsim::mc::AIM_ACTION_DIM; }
int32_t mcsim_max_projectiles(void)     { return mcsim::mc::MAX_PROJECTILES_PER_ARENA; }

void mcsim_default_config(MCSimConfigC* out_cfg) {
    if (!out_cfg) return;
    mcsim::SimConfig cfg = mcsim::default_sword_config();
    std::memcpy(out_cfg, &cfg, sizeof(cfg));
}

void mcsim_axe_config(MCSimConfigC* out_cfg) {
    if (!out_cfg) return;
    mcsim::SimConfig cfg = mcsim::default_axe_config();
    std::memcpy(out_cfg, &cfg, sizeof(cfg));
}

void mcsim_diapot_config(MCSimConfigC* out_cfg) {
    if (!out_cfg) return;
    mcsim::SimConfig cfg = mcsim::default_diapot_config();
    std::memcpy(out_cfg, &cfg, sizeof(cfg));
}

void mcsim_mace_config(MCSimConfigC* out_cfg) {
    if (!out_cfg) return;
    mcsim::SimConfig cfg = mcsim::default_mace_config();
    std::memcpy(out_cfg, &cfg, sizeof(cfg));
}

void mcsim_stun_showcase_config(MCSimConfigC* out_cfg) {
    if (!out_cfg) return;
    mcsim::SimConfig cfg = mcsim::default_stun_showcase_config();
    std::memcpy(out_cfg, &cfg, sizeof(cfg));
}

MCSimHandle* mcsim_create(int32_t num_envs, const MCSimConfigC* cfg, int32_t device_id) {
    if (num_envs <= 0) return nullptr;
    if (cudaSetDevice(device_id) != cudaSuccess) return nullptr;

    auto* h = new (std::nothrow) MCSimHandle();
    if (!h) return nullptr;

    h->device_id    = device_id;
    h->cfg          = to_cpp_config(cfg);
    h->soa.num_envs = num_envs;

    if (cudaStreamCreate(&h->stream) != cudaSuccess) {
        delete h;
        return nullptr;
    }

    const size_t ne = static_cast<size_t>(num_envs);
    const size_t np = ne * 2;
    const size_t npr = ne * mcsim::mc::MAX_PROJECTILES_PER_ARENA;

    bool ok = true;
    ok = ok && alloc_dev(h->soa.x, np);
    ok = ok && alloc_dev(h->soa.y, np);
    ok = ok && alloc_dev(h->soa.z, np);
    ok = ok && alloc_dev(h->soa.vx, np);
    ok = ok && alloc_dev(h->soa.vy, np);
    ok = ok && alloc_dev(h->soa.vz, np);
    ok = ok && alloc_dev(h->soa.yaw, np);
    ok = ok && alloc_dev(h->soa.pitch, np);
    ok = ok && alloc_dev(h->soa.health, np);
    ok = ok && alloc_dev(h->soa.fall_distance, np);
    ok = ok && alloc_dev(h->soa.last_hurt, np);
    ok = ok && alloc_dev(h->soa.saturation, np);
    ok = ok && alloc_dev(h->soa.exhaustion, np);
    ok = ok && alloc_dev(h->soa.attack_ticker, np);
    ok = ok && alloc_dev(h->soa.hurt_time, np);
    ok = ok && alloc_dev(h->soa.damage_cooldown, np);
    ok = ok && alloc_dev(h->soa.no_jump_delay, np);
    ok = ok && alloc_dev(h->soa.food_level, np);
    ok = ok && alloc_dev(h->soa.food_tick_timer, np);
    ok = ok && alloc_dev(h->soa.on_ground, np);
    ok = ok && alloc_dev(h->soa.is_sprinting, np);
    ok = ok && alloc_dev(h->soa.is_crouching, np);
    ok = ok && alloc_dev(h->soa.horiz_collision, np);

    ok = ok && alloc_dev(h->soa.selected_slot, np);
    ok = ok && alloc_dev(h->soa.use_kind, np);
    ok = ok && alloc_dev(h->soa.crossbow_loaded, np);
    ok = ok && alloc_dev(h->soa.item_cooldown, np);
    ok = ok && alloc_dev(h->soa.use_ticks, np);
    ok = ok && alloc_dev(h->soa.shield_cooldown, np);
    ok = ok && alloc_dev(h->soa.arrows, np);
    ok = ok && alloc_dev(h->soa.heal_pots, np);
    ok = ok && alloc_dev(h->soa.speed_pots, np);
    ok = ok && alloc_dev(h->soa.strength_pots, np);
    ok = ok && alloc_dev(h->soa.food_items, np);
    ok = ok && alloc_dev(h->soa.speed_ticks, np);
    ok = ok && alloc_dev(h->soa.strength_ticks, np);
    ok = ok && alloc_dev(h->soa.absorption, np);
    ok = ok && alloc_dev(h->soa.ignore_fall_y, np);
    ok = ok && alloc_dev(h->soa.regen_ticks, np);
    ok = ok && alloc_dev(h->soa.absorption_ticks, np);
    ok = ok && alloc_dev(h->soa.wind_charges, np);
    ok = ok && alloc_dev(h->soa.pearls, np);
    ok = ok && alloc_dev(h->soa.totems, np);
    ok = ok && alloc_dev(h->soa.is_gliding, np);
    ok = ok && alloc_dev(h->soa.wearing_elytra, np);
    ok = ok && alloc_dev(h->soa.offhand_slot, np);
    ok = ok && alloc_dev(h->soa.wind_charge_cd, np);
    ok = ok && alloc_dev(h->soa.pearl_cd, np);
    ok = ok && alloc_dev(h->soa.prev_jump, np);
    ok = ok && alloc_dev(h->soa.firework_ticks, np);

    ok = ok && alloc_dev(h->soa.proj_x, npr);
    ok = ok && alloc_dev(h->soa.proj_y, npr);
    ok = ok && alloc_dev(h->soa.proj_z, npr);
    ok = ok && alloc_dev(h->soa.proj_vx, npr);
    ok = ok && alloc_dev(h->soa.proj_vy, npr);
    ok = ok && alloc_dev(h->soa.proj_vz, npr);
    ok = ok && alloc_dev(h->soa.proj_owner, npr);
    ok = ok && alloc_dev(h->soa.proj_kind, npr);
    ok = ok && alloc_dev(h->soa.proj_is_crit, npr);
    ok = ok && alloc_dev(h->soa.proj_age, npr);

    ok = ok && alloc_dev(h->soa.tick_count, ne);
    ok = ok && alloc_dev(h->soa.rng_state, ne);
    ok = ok && alloc_dev(h->soa.done_state, ne);

    if (!ok) {
        mcsim_destroy(h);
        return nullptr;
    }

    kernel_init_rng<<<grid_for(num_envs), BLOCK_SIZE, 0, h->stream>>>(
        h->soa.rng_state, num_envs, h->cfg.seed);
    kernel_reset<<<grid_for(num_envs), BLOCK_SIZE, 0, h->stream>>>(
        h->soa, nullptr, h->cfg, nullptr);
    if (cudaStreamSynchronize(h->stream) != cudaSuccess) {
        mcsim_destroy(h);
        return nullptr;
    }

    return h;
}

void mcsim_destroy(MCSimHandle* h) {
    if (!h) return;
    cudaSetDevice(h->device_id);

    cudaFree(h->soa.x);               cudaFree(h->soa.y);               cudaFree(h->soa.z);
    cudaFree(h->soa.vx);              cudaFree(h->soa.vy);              cudaFree(h->soa.vz);
    cudaFree(h->soa.yaw);             cudaFree(h->soa.pitch);           cudaFree(h->soa.health);
    cudaFree(h->soa.fall_distance);   cudaFree(h->soa.last_hurt);       cudaFree(h->soa.saturation);
    cudaFree(h->soa.exhaustion);      cudaFree(h->soa.attack_ticker);   cudaFree(h->soa.hurt_time);
    cudaFree(h->soa.damage_cooldown); cudaFree(h->soa.no_jump_delay);   cudaFree(h->soa.food_level);
    cudaFree(h->soa.food_tick_timer); cudaFree(h->soa.on_ground);       cudaFree(h->soa.is_sprinting);
    cudaFree(h->soa.is_crouching);    cudaFree(h->soa.horiz_collision);

    cudaFree(h->soa.selected_slot);   cudaFree(h->soa.use_kind);        cudaFree(h->soa.crossbow_loaded);
    cudaFree(h->soa.item_cooldown);   cudaFree(h->soa.use_ticks);       cudaFree(h->soa.shield_cooldown);
    cudaFree(h->soa.arrows);          cudaFree(h->soa.heal_pots);       cudaFree(h->soa.speed_pots);
    cudaFree(h->soa.strength_pots);   cudaFree(h->soa.food_items);      cudaFree(h->soa.speed_ticks);
    cudaFree(h->soa.strength_ticks);  cudaFree(h->soa.absorption);      cudaFree(h->soa.ignore_fall_y);
    cudaFree(h->soa.regen_ticks);     cudaFree(h->soa.absorption_ticks);cudaFree(h->soa.wind_charges);
    cudaFree(h->soa.pearls);          cudaFree(h->soa.totems);          cudaFree(h->soa.is_gliding);
    cudaFree(h->soa.wearing_elytra);  cudaFree(h->soa.offhand_slot);    cudaFree(h->soa.wind_charge_cd);
    cudaFree(h->soa.pearl_cd);        cudaFree(h->soa.prev_jump);       cudaFree(h->soa.firework_ticks);

    cudaFree(h->soa.proj_x);          cudaFree(h->soa.proj_y);          cudaFree(h->soa.proj_z);
    cudaFree(h->soa.proj_vx);         cudaFree(h->soa.proj_vy);         cudaFree(h->soa.proj_vz);
    cudaFree(h->soa.proj_owner);      cudaFree(h->soa.proj_kind);       cudaFree(h->soa.proj_is_crit);
    cudaFree(h->soa.proj_age);

    cudaFree(h->soa.tick_count);      cudaFree(h->soa.rng_state);       cudaFree(h->soa.done_state);

    cudaFree(h->d_act_disc);          cudaFree(h->d_act_aim);           cudaFree(h->d_obs);
    cudaFree(h->d_dmg_dealt);         cudaFree(h->d_dmg_taken);         cudaFree(h->d_hit_flags);
    cudaFree(h->d_dones);             cudaFree(h->d_states);            cudaFree(h->d_projs);
    cudaFree(h->d_ticks);

    if (h->stream && h->owns_stream) cudaStreamDestroy(h->stream);
    delete h;
}

static bool ensure_host_staging(MCSimHandle* h) {
    if (h->d_act_disc) return true;
    const size_t ne = static_cast<size_t>(h->soa.num_envs);
    const size_t np = ne * 2;
    bool ok = true;
    ok = ok && alloc_dev(h->d_act_disc,  np * mcsim::mc::DISCRETE_ACTION_DIM);
    ok = ok && alloc_dev(h->d_act_aim,   np * mcsim::mc::AIM_ACTION_DIM);
    ok = ok && alloc_dev(h->d_obs,       np * mcsim::mc::OBS_DIM);
    ok = ok && alloc_dev(h->d_dmg_dealt, np);
    ok = ok && alloc_dev(h->d_dmg_taken, np);
    ok = ok && alloc_dev(h->d_hit_flags, np);
    ok = ok && alloc_dev(h->d_dones,     ne);
    return ok;
}

int32_t mcsim_reset_gpu(MCSimHandle* h, const uint8_t* mask_gpu, float* obs_gpu) {
    if (!h) return -1;
    cudaSetDevice(h->device_id);
    kernel_reset<<<grid_for(h->soa.num_envs), BLOCK_SIZE, 0, h->stream>>>(
        h->soa, mask_gpu, h->cfg, obs_gpu);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int32_t mcsim_reset_host(MCSimHandle* h, float* obs_host) {
    if (!h) return -1;
    cudaSetDevice(h->device_id);
    if (obs_host && !ensure_host_staging(h)) return -3;

    kernel_reset<<<grid_for(h->soa.num_envs), BLOCK_SIZE, 0, h->stream>>>(
        h->soa, nullptr, h->cfg, obs_host ? h->d_obs : nullptr);

    if (obs_host) {
        const size_t bytes = static_cast<size_t>(h->soa.num_envs) * 2 * mcsim::mc::OBS_DIM * sizeof(float);
        if (cudaMemcpyAsync(obs_host, h->d_obs, bytes, cudaMemcpyDeviceToHost, h->stream) != cudaSuccess)
            return -4;
    }
    return (cudaStreamSynchronize(h->stream) == cudaSuccess) ? 0 : -5;
}

int32_t mcsim_step_gpu(MCSimHandle*  h,
                       const int8_t* actions_discrete_gpu,
                       const float*  actions_aim_gpu,
                       float*        obs_gpu,
                       float*        dmg_dealt_gpu,
                       float*        dmg_taken_gpu,
                       uint8_t*      hit_flags_gpu,
                       uint8_t*      dones_gpu) {
    if (!h || !actions_discrete_gpu || !actions_aim_gpu) return -1;
    cudaSetDevice(h->device_id);
    kernel_step<<<grid_for(h->soa.num_envs), BLOCK_SIZE, 0, h->stream>>>(
        h->soa, actions_discrete_gpu, actions_aim_gpu, h->cfg,
        obs_gpu, dmg_dealt_gpu, dmg_taken_gpu, hit_flags_gpu, dones_gpu);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int32_t mcsim_step_host(MCSimHandle*  h,
                        const int8_t* actions_discrete_host,
                        const float*  actions_aim_host,
                        float*        obs_host,
                        float*        dmg_dealt_host,
                        float*        dmg_taken_host,
                        uint8_t*      hit_flags_host,
                        uint8_t*      dones_host) {
    if (!h || !actions_discrete_host || !actions_aim_host) return -1;
    cudaSetDevice(h->device_id);
    if (!ensure_host_staging(h)) return -3;

    const size_t ne = static_cast<size_t>(h->soa.num_envs);
    const size_t np = ne * 2;

    cudaMemcpyAsync(h->d_act_disc, actions_discrete_host,
                    np * mcsim::mc::DISCRETE_ACTION_DIM * sizeof(int8_t),
                    cudaMemcpyHostToDevice, h->stream);
    cudaMemcpyAsync(h->d_act_aim, actions_aim_host,
                    np * mcsim::mc::AIM_ACTION_DIM * sizeof(float),
                    cudaMemcpyHostToDevice, h->stream);

    kernel_step<<<grid_for(h->soa.num_envs), BLOCK_SIZE, 0, h->stream>>>(
        h->soa, h->d_act_disc, h->d_act_aim, h->cfg,
        obs_host       ? h->d_obs       : nullptr,
        dmg_dealt_host ? h->d_dmg_dealt : nullptr,
        dmg_taken_host ? h->d_dmg_taken : nullptr,
        hit_flags_host ? h->d_hit_flags : nullptr,
        dones_host     ? h->d_dones     : nullptr);

    if (obs_host) {
        cudaMemcpyAsync(obs_host, h->d_obs, np * mcsim::mc::OBS_DIM * sizeof(float),
                        cudaMemcpyDeviceToHost, h->stream);
    }
    if (dmg_dealt_host) {
        cudaMemcpyAsync(dmg_dealt_host, h->d_dmg_dealt, np * sizeof(float),
                        cudaMemcpyDeviceToHost, h->stream);
    }
    if (dmg_taken_host) {
        cudaMemcpyAsync(dmg_taken_host, h->d_dmg_taken, np * sizeof(float),
                        cudaMemcpyDeviceToHost, h->stream);
    }
    if (hit_flags_host) {
        cudaMemcpyAsync(hit_flags_host, h->d_hit_flags, np * sizeof(uint8_t),
                        cudaMemcpyDeviceToHost, h->stream);
    }
    if (dones_host) {
        cudaMemcpyAsync(dones_host, h->d_dones, ne * sizeof(uint8_t),
                        cudaMemcpyDeviceToHost, h->stream);
    }
    return (cudaStreamSynchronize(h->stream) == cudaSuccess) ? 0 : -5;
}

int32_t mcsim_get_obs_gpu(MCSimHandle* h, float* obs_gpu) {
    if (!h || !obs_gpu) return -1;
    cudaSetDevice(h->device_id);
    kernel_extract_obs<<<grid_for(h->soa.num_envs), BLOCK_SIZE, 0, h->stream>>>(
        h->soa, h->cfg, obs_gpu);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int32_t mcsim_get_obs_host(MCSimHandle* h, float* obs_host) {
    if (!h || !obs_host) return -1;
    cudaSetDevice(h->device_id);
    if (!ensure_host_staging(h)) return -3;
    kernel_extract_obs<<<grid_for(h->soa.num_envs), BLOCK_SIZE, 0, h->stream>>>(
        h->soa, h->cfg, h->d_obs);
    const size_t bytes = static_cast<size_t>(h->soa.num_envs) * 2 * mcsim::mc::OBS_DIM * sizeof(float);
    cudaMemcpyAsync(obs_host, h->d_obs, bytes, cudaMemcpyDeviceToHost, h->stream);
    return (cudaStreamSynchronize(h->stream) == cudaSuccess) ? 0 : -5;
}

int32_t mcsim_get_states_host(MCSimHandle* h, MCSimPlayerStateC* states_host, int32_t* ticks_host) {
    if (!h || !states_host) return -1;
    cudaSetDevice(h->device_id);
    const size_t ne = static_cast<size_t>(h->soa.num_envs);
    if (!h->d_states && !alloc_dev(h->d_states, ne * 2)) return -3;
    if (ticks_host && !h->d_ticks && !alloc_dev(h->d_ticks, ne)) return -3;

    kernel_pack_states<<<grid_for(h->soa.num_envs), BLOCK_SIZE, 0, h->stream>>>(
        h->soa, h->d_states, ticks_host ? h->d_ticks : nullptr);

    cudaMemcpyAsync(states_host, h->d_states, ne * 2 * sizeof(MCSimPlayerStateC),
                    cudaMemcpyDeviceToHost, h->stream);
    if (ticks_host) {
        cudaMemcpyAsync(ticks_host, h->d_ticks, ne * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, h->stream);
    }
    return (cudaStreamSynchronize(h->stream) == cudaSuccess) ? 0 : -5;
}

int32_t mcsim_set_states_host(MCSimHandle* h, const MCSimPlayerStateC* states_host, const int32_t* ticks_host) {
    if (!h || !states_host) return -1;
    cudaSetDevice(h->device_id);
    const size_t ne = static_cast<size_t>(h->soa.num_envs);
    if (!h->d_states && !alloc_dev(h->d_states, ne * 2)) return -3;
    if (ticks_host && !h->d_ticks && !alloc_dev(h->d_ticks, ne)) return -3;

    cudaMemcpyAsync(h->d_states, states_host, ne * 2 * sizeof(MCSimPlayerStateC),
                    cudaMemcpyHostToDevice, h->stream);
    if (ticks_host) {
        cudaMemcpyAsync(h->d_ticks, ticks_host, ne * sizeof(int32_t),
                        cudaMemcpyHostToDevice, h->stream);
    }

    kernel_unpack_states<<<grid_for(h->soa.num_envs), BLOCK_SIZE, 0, h->stream>>>(
        h->soa, h->d_states, ticks_host ? h->d_ticks : nullptr);
    return (cudaStreamSynchronize(h->stream) == cudaSuccess) ? 0 : -5;
}

int32_t mcsim_get_projectiles_host(MCSimHandle* h, MCSimProjectileC* proj_host) {
    if (!h || !proj_host) return -1;
    cudaSetDevice(h->device_id);
    const size_t npr = static_cast<size_t>(h->soa.num_envs) * mcsim::mc::MAX_PROJECTILES_PER_ARENA;
    if (!h->d_projs && !alloc_dev(h->d_projs, npr)) return -3;

    kernel_pack_projectiles<<<grid_for(h->soa.num_envs), BLOCK_SIZE, 0, h->stream>>>(
        h->soa, h->d_projs);
    cudaMemcpyAsync(proj_host, h->d_projs, npr * sizeof(MCSimProjectileC),
                    cudaMemcpyDeviceToHost, h->stream);
    return (cudaStreamSynchronize(h->stream) == cudaSuccess) ? 0 : -5;
}

int32_t mcsim_sync(MCSimHandle* h) {
    if (!h) return -1;
    cudaSetDevice(h->device_id);
    return (cudaStreamSynchronize(h->stream) == cudaSuccess) ? 0 : -2;
}

int32_t mcsim_set_stream(MCSimHandle* h, void* cuda_stream) {
    if (!h) return -1;
    cudaSetDevice(h->device_id);
    if (h->stream && h->owns_stream) {
        cudaStreamSynchronize(h->stream);
        cudaStreamDestroy(h->stream);
    }
    if (cuda_stream) {
        h->stream = reinterpret_cast<cudaStream_t>(cuda_stream);
        h->owns_stream = false;
        return 0;
    }
    h->owns_stream = true;
    return (cudaStreamCreate(&h->stream) == cudaSuccess) ? 0 : -2;
}

} // extern "C"
