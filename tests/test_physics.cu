#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "mcsim/constants.hpp"
#include "mcsim/config.hpp"
#include "mcsim/types.hpp"
#include "mcsim/math_utils.hpp"
#include "mcsim/physics.hpp"
#include "mcsim/combat.hpp"
#include "mcsim/step.hpp"
#include "mcsim/api.h"

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        std::exit(1); \
    } \
} while (0)

#define CHECK_NEAR(a, b, eps, msg) do { \
    double _va = static_cast<double>(a); \
    double _vb = static_cast<double>(b); \
    if (std::fabs(_va - _vb) > (eps)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: %s (got %.8f, expected %.8f, diff %.8f > %.8f)\n", \
                     __FILE__, __LINE__, msg, _va, _vb, std::fabs(_va - _vb), (double)(eps)); \
        std::exit(1); \
    } \
} while (0)

static mcsim::PlayerState make_player(float x, float y, float z, float yaw, float pitch = 0.0f) {
    mcsim::PlayerState p{};
    p.x = x; p.y = y; p.z = z;
    p.yaw = yaw; p.pitch = pitch;
    p.health = 20.0f;
    p.attack_ticker = 20;
    p.food_level = 20;
    p.saturation = 5.0f;
    p.on_ground = 1;
    return p;
}

static void test_walk_and_sprint_speed() {
    auto cfg = mcsim::default_sword_config();
    cfg.arena_half_x = 1000.0f;
    cfg.arena_half_z = 1000.0f;
    cfg.enable_natural_regen = 0;

    // 1. Walking speed steady state:
    // v_t = (v_{t-1} + 0.1 * 0.98) * 0.546 => v_inf = 0.098 * 0.546 / (1 - 0.546) = 0.117859 blocks/tick?
    // Wait: movement happens BEFORE drag! So displacement per tick = v_before_drag = v_inf + 0.098
    // => displacement_inf = 0.098 / (1 - 0.546) = 0.21585903 blocks/tick = 4.31718 m/s!
    auto p = make_player(0, 0, 0, 0);
    mcsim::PlayerAction act{};
    act.forward = 1;
    for (int i = 0; i < 100; ++i) mcsim::tick_player_movement(p, act, cfg);
    float z_before = static_cast<float>(p.z);
    mcsim::tick_player_movement(p, act, cfg);
    float walk_bpt = static_cast<float>(p.z) - z_before;
    CHECK_NEAR(walk_bpt * 20.0f, 4.31718f, 1e-3f, "Vanilla walk speed must be 4.317 m/s");

    // 2. Sprinting speed steady state:
    // displacement_inf = 0.13 * 0.98 / (1 - 0.546) = 0.28061674 blocks/tick = 5.61233 m/s!
    p = make_player(0, 0, 0, 0);
    act.sprint = 1;
    for (int i = 0; i < 100; ++i) mcsim::tick_player_movement(p, act, cfg);
    z_before = static_cast<float>(p.z);
    mcsim::tick_player_movement(p, act, cfg);
    float sprint_bpt = static_cast<float>(p.z) - z_before;
    CHECK_NEAR(sprint_bpt * 20.0f, 5.61233f, 1e-3f, "Vanilla sprint speed must be 5.612 m/s");

    // 3. Sneaking speed: 0.3x walk speed => ~1.295 m/s
    p = make_player(0, 0, 0, 0);
    act.sprint = 0;
    act.sneak = 1;
    for (int i = 0; i < 100; ++i) mcsim::tick_player_movement(p, act, cfg);
    z_before = static_cast<float>(p.z);
    mcsim::tick_player_movement(p, act, cfg);
    float sneak_bpt = static_cast<float>(p.z) - z_before;
    CHECK_NEAR(sneak_bpt * 20.0f, 4.31718f * 0.3f, 1e-3f, "Vanilla sneak speed must be 1.295 m/s");

    // 4. Diagonal movement (1.21.5+ / 26.4 modifyInputSpeedForSquareMovement):
    // W+A has unit vector (1/sqrt2, 1/sqrt2) * min(0.98 * sqrt2, 1.0) = magnitude 1.0 (not 0.98!)
    p = make_player(0, 0, 0, 0);
    mcsim::PlayerAction diag{};
    diag.forward = 1;
    diag.strafe  = 1;
    for (int i = 0; i < 100; ++i) mcsim::tick_player_movement(p, diag, cfg);
    float x0 = static_cast<float>(p.x), z0 = static_cast<float>(p.z);
    mcsim::tick_player_movement(p, diag, cfg);
    float dx = static_cast<float>(p.x) - x0;
    float dz = static_cast<float>(p.z) - z0;
    float diag_speed_mps = std::sqrt(dx * dx + dz * dz) * 20.0f;
    // 0.1 / (1 - 0.546) * 20 = 4.405286 m/s (classic MC 2% diagonal boost!)
    CHECK_NEAR(diag_speed_mps, 4.40529f, 1e-3f, "Diagonal walk speed with square movement clamp");

    std::printf("[PASS] test_walk_and_sprint_speed (walk=%.3f m/s, sprint=%.3f m/s, diag=%.3f m/s)\n",
                walk_bpt * 20.0f, sprint_bpt * 20.0f, diag_speed_mps);
}

static void test_jump_arc_and_sprint_jump() {
    auto cfg = mcsim::default_sword_config();
    cfg.enable_natural_regen = 0;

    auto p = make_player(0, 0, 0, 0);
    mcsim::PlayerAction act{};
    act.jump = 1;

    float max_y = 0.0f;
    int airborne_ticks = 0;
    for (int t = 0; t < 20; ++t) {
        mcsim::tick_player_movement(p, act, cfg);
        act.jump = 0; // release space after tick 0
        if (static_cast<float>(p.y) > max_y) max_y = static_cast<float>(p.y);
        if (!p.on_ground) airborne_ticks++;
        if (t > 0 && p.on_ground) break;
    }
    // Exact vanilla jump apex height is 1.252203 blocks, lasting 11 airborne ticks (lands on tick 12)
    CHECK_NEAR(max_y, 1.252203f, 1e-3f, "Vanilla jump apex height must be 1.2522 blocks");
    CHECK(airborne_ticks == 11, "Vanilla jump must be airborne for 11 ticks");

    // Sprint jump horizontal boost (+0.2 in facing direction)
    p = make_player(0, 0, 0, 0);
    mcsim::PlayerAction sj{};
    sj.forward = 1;
    sj.sprint  = 1;
    sj.jump    = 1;
    mcsim::tick_player_movement(p, sj, cfg);
    // Tick 0 displacement on ground before drag: 0.2 (sprint jump) + 0.13 * 0.98 = 0.3274 blocks
    CHECK_NEAR(p.z, 0.3274f, 1e-3f, "Sprint-jump first-tick displacement");

    std::printf("[PASS] test_jump_arc_and_sprint_jump (apex=%.4f blocks, air_ticks=%d)\n",
                max_y, airborne_ticks);
}

static void test_diamond_sword_armor_and_crits() {
    auto cfg = mcsim::default_sword_config();
    cfg.enable_natural_regen = 0;

    // 1. Full charged normal Diamond Sword hit vs Full Diamond Armor (20 armor, 8 toughness):
    // raw = 7.0f; f = 2 + 8/4 = 4.0f; g = 20 - 7/4 = 18.25; final = 7 * (1 - 18.25/25) = 1.89f
    float norm_dmg = mcsim::compute_damage_after_armor_and_prot(7.0f, cfg);
    CHECK_NEAR(norm_dmg, 1.89f, 1e-5f, "Diamond sword normal hit vs full diamond armor must be 1.89 HP");

    // 2. Full charged Critical hit:
    // raw = 10.5f; g = 20 - 10.5/4 = 17.375; final = 10.5 * (1 - 17.375/25) = 3.2025f
    float crit_dmg = mcsim::compute_damage_after_armor_and_prot(10.5f, cfg);
    CHECK_NEAR(crit_dmg, 3.2025f, 1e-5f, "Diamond sword crit vs full diamond armor must be 3.2025 HP");

    // 3. Live combat check: falling non-sprinting attacker lands a crit
    // At y = 0.5 (eye = 2.12), pitch = +15 deg aims straight through target's upper body at z = 2.5
    auto attacker = make_player(0, 0.5f, 0, 0, 15.0f);
    attacker.on_ground = 0;
    attacker.fall_distance = 0.2f;
    attacker.is_sprinting = 0;
    attacker.attack_ticker = 13; // > 12.5 delay -> scale = 1.0

    auto target = make_player(0, 0, 2.5f, 180, 0);
    mcsim::PlayerAction swing{};
    swing.attack = 1;
    uint64_t rng = 12345ULL;
    mcsim::StepEvent e_att{}, e_tgt{};
    mcsim::resolve_attack(attacker, target, swing, cfg, rng, e_att, e_tgt);

    CHECK((e_att.flags & mcsim::mc::FLAG_WAS_CRIT) != 0, "Falling non-sprinting attack must be a crit");
    CHECK_NEAR(e_att.damage_dealt, 3.2025f, 1e-4f, "Crit damage dealt must equal 3.2025 HP");
    CHECK_NEAR(target.health, 20.0f - 3.2025f, 1e-4f, "Target HP after crit");
    CHECK(target.damage_cooldown == 20, "Target damage_cooldown set to 20");
    CHECK(attacker.attack_ticker == 0, "Attacker cooldown reset to 0");

    // 4. Verify sprinting prevents crit (even while falling!) and deals sprint KB instead
    attacker = make_player(0, 0.5f, 0, 0, 15.0f);
    attacker.on_ground = 0;
    attacker.fall_distance = 0.2f;
    attacker.is_sprinting = 1;
    attacker.vz = 0.3f;
    attacker.attack_ticker = 13;
    target = make_player(0, 0, 2.5f, 180, 0);
    e_att = {}; e_tgt = {};
    mcsim::resolve_attack(attacker, target, swing, cfg, rng, e_att, e_tgt);

    CHECK((e_att.flags & mcsim::mc::FLAG_WAS_CRIT) == 0, "Sprinting attack cannot be a crit in 1.9+/26.4");
    CHECK((e_att.flags & mcsim::mc::FLAG_WAS_SPRINT_KB) != 0, "Sprinting full attack must deal sprint KB");
    CHECK_NEAR(e_att.damage_dealt, 1.89f, 1e-4f, "Sprinting hit deals normal 1.89 HP");
    CHECK(attacker.is_sprinting == 0, "Sprint hit must reset attacker sprinting (W-tap mechanic!)");
    CHECK_NEAR(attacker.vz, 0.3f * 0.6f, 1e-5f, "Sprint hit must multiply attacker horiz vel by 0.6");
    // Target velocity after double knockback (0.4 default + 0.5 sprint):
    // After default KB: vz = 0/2 - (-1)*0.4 = +0.4
    // After extra KB:   vz = 0.4/2 - (-1)*0.5 = +0.7!
    CHECK_NEAR(target.vz, 0.7f, 1e-4f, "Target Z velocity after sprint hit double-KB must be 0.7");
    CHECK_NEAR(target.vy, 0.4f, 1e-4f, "Target Y velocity capped at 0.4");

    std::printf("[PASS] test_diamond_sword_armor_and_crits (normal=%.2f, crit=%.4f, sprint_kb_vz=%.3f)\n",
                norm_dmg, crit_dmg, static_cast<float>(target.vz));
}

static void test_iframes_and_damage_diff_override() {
    auto cfg = mcsim::default_sword_config();
    cfg.enable_natural_regen = 0;

    auto a = make_player(0, 0, 0, 0, 0);
    auto b = make_player(0, 0, 2.0f, 180, 0);
    mcsim::PlayerAction swing{};
    swing.attack = 1;
    uint64_t rng = 99ULL;

    // Hit 1: Normal 7.0 raw damage -> sets damage_cooldown = 20, last_hurt = 7.0
    mcsim::StepEvent ea{}, eb{};
    mcsim::resolve_attack(a, b, swing, cfg, rng, ea, eb);
    CHECK_NEAR(ea.damage_dealt, 1.89f, 1e-4f, "First hit deals 1.89");

    // Hit 2 immediately during i-frames (damage_cooldown = 20 > 10) with SAME damage (7.0) -> blocked!
    a.attack_ticker = 20;
    ea = {}; eb = {};
    mcsim::resolve_attack(a, b, swing, cfg, rng, ea, eb);
    CHECK((ea.flags & mcsim::mc::FLAG_BLOCKED_IFRAMES) != 0, "Equal damage during i-frames must be blocked");
    CHECK_NEAR(ea.damage_dealt, 0.0f, 1e-6f, "Blocked hit deals 0 damage");

    // Hit 3 during i-frames with HIGHER damage (crit 10.5 raw > 7.0 last_hurt) -> deals diff 3.5 raw, NO default KB!
    a.attack_ticker = 20;
    a.on_ground = 0;
    a.fall_distance = 0.3f;
    float prev_vz = static_cast<float>(b.vz);
    ea = {}; eb = {};
    mcsim::resolve_attack(a, b, swing, cfg, rng, ea, eb);
    // Diff raw = 10.5 - 7.0 = 3.5; g = 20 - 3.5/4 = 19.125; dmg = 3.5 * (1 - 19.125/25) = 0.8225
    CHECK_NEAR(ea.damage_dealt, 0.8225f, 1e-4f, "Higher damage during i-frames deals diff after armor");
    CHECK_NEAR(b.vz, prev_vz, 1e-6f, "Damage-diff override must NOT apply default knockback");

    std::printf("[PASS] test_iframes_and_damage_diff_override\n");
}

static void test_reach_raycast() {
    auto cfg = mcsim::default_sword_config();
    auto a = make_player(0, 0, 0, 0, 0); // Eye at (0, 1.62, 0), looking +Z
    mcsim::real_t dist = 0;

    // Target box has min_z = z - 0.3. At z = 3.29, min_z = 2.99 <= 3.0 -> HIT!
    auto b_in = make_player(0, 0, 3.29f, 180, 0);
    CHECK(mcsim::can_hit_target(a, b_in, cfg, dist), "Target at 2.99 edge distance must be hittable");
    CHECK_NEAR(dist, 2.99f, 1e-4f, "Exact hit distance");

    // At z = 3.31, min_z = 3.01 > 3.0 -> MISS!
    auto b_out = make_player(0, 0, 3.31f, 180, 0);
    CHECK(!mcsim::can_hit_target(a, b_out, cfg, dist), "Target at 3.01 edge distance must miss");

    // Aiming 45 deg off -> MISS!
    a.yaw = 45.0f;
    CHECK(!mcsim::can_hit_target(a, b_in, cfg, dist), "Aiming away from hitbox must miss");

    std::printf("[PASS] test_reach_raycast\n");
}

static void test_cpu_vs_gpu_parity() {
    constexpr int32_t N = 512;
    constexpr int32_t STEPS = 150;

    MCSimConfigC cfg_c{};
    mcsim_default_config(&cfg_c);
    cfg_c.auto_reset = 1;
    cfg_c.seed = 2026ULL;

    MCSimHandle* sim = mcsim_create(N, &cfg_c, 0);
    CHECK(sim != nullptr, "mcsim_create succeeded");

    // Pull initial states from GPU to mirror identically on CPU
    std::vector<MCSimPlayerStateC> init_states(N * 2);
    std::vector<int32_t> init_ticks(N);
    CHECK(mcsim_get_states_host(sim, init_states.data(), init_ticks.data()) == 0, "get_states");

    // Allocate CPU SoA
    mcsim::SimConfig cfg{};
    std::memcpy(&cfg, &cfg_c, sizeof(cfg));
    mcsim::ArenaSoA cpu{};
    cpu.num_envs = N;
    std::vector<mcsim::real_t> x(N*2), y(N*2), z(N*2), vx(N*2), vy(N*2), vz(N*2);
    std::vector<float> yaw(N*2), pitch(N*2), hp(N*2), fd(N*2), lh(N*2), sat(N*2), exh(N*2);
    std::vector<int32_t> at(N*2), ht(N*2), dc(N*2), nj(N*2), fl(N*2), ft(N*2), tc(N);
    std::vector<uint8_t> og(N*2), sp(N*2), cr(N*2), hc(N*2), ds(N);
    std::vector<uint8_t> ss(N*2), uk(N*2), xl(N*2), ic(N*2);
    std::vector<int16_t> ut(N*2), sc(N*2), ar(N*2), hp_p(N*2), sp_p(N*2), st_p(N*2), fi(N*2), spd_t(N*2), str_t(N*2);
    std::vector<float> absp(N*2), ify(N*2);
    std::vector<int16_t> rt(N*2), at_t(N*2), wc(N*2), prl(N*2), tot(N*2);
    std::vector<uint8_t> ig(N*2), we(N*2), oh(N*2), wcd(N*2), pcd(N*2), pj(N*2);
    std::vector<int16_t> fw(N*2);
    constexpr int32_t MP = mcsim::mc::MAX_PROJECTILES_PER_ARENA;
    std::vector<mcsim::real_t> px(N*MP), py(N*MP), pz(N*MP), pvx(N*MP), pvy(N*MP), pvz(N*MP);
    std::vector<uint8_t> po(N*MP), pk(N*MP), pc(N*MP);
    std::vector<int16_t> pa(N*MP);
    std::vector<uint64_t> rng(N);

    cpu.x = x.data(); cpu.y = y.data(); cpu.z = z.data();
    cpu.vx = vx.data(); cpu.vy = vy.data(); cpu.vz = vz.data();
    cpu.yaw = yaw.data(); cpu.pitch = pitch.data(); cpu.health = hp.data();
    cpu.fall_distance = fd.data(); cpu.last_hurt = lh.data();
    cpu.saturation = sat.data(); cpu.exhaustion = exh.data();
    cpu.attack_ticker = at.data(); cpu.hurt_time = ht.data();
    cpu.damage_cooldown = dc.data(); cpu.no_jump_delay = nj.data();
    cpu.food_level = fl.data(); cpu.food_tick_timer = ft.data();
    cpu.on_ground = og.data(); cpu.is_sprinting = sp.data();
    cpu.is_crouching = cr.data(); cpu.horiz_collision = hc.data();
    cpu.selected_slot = ss.data(); cpu.use_kind = uk.data();
    cpu.crossbow_loaded = xl.data(); cpu.item_cooldown = ic.data();
    cpu.use_ticks = ut.data(); cpu.shield_cooldown = sc.data();
    cpu.arrows = ar.data(); cpu.heal_pots = hp_p.data();
    cpu.speed_pots = sp_p.data(); cpu.strength_pots = st_p.data();
    cpu.food_items = fi.data(); cpu.speed_ticks = spd_t.data();
    cpu.strength_ticks = str_t.data();
    cpu.absorption = absp.data(); cpu.ignore_fall_y = ify.data();
    cpu.regen_ticks = rt.data(); cpu.absorption_ticks = at_t.data();
    cpu.wind_charges = wc.data(); cpu.pearls = prl.data(); cpu.totems = tot.data();
    cpu.is_gliding = ig.data(); cpu.wearing_elytra = we.data();
    cpu.offhand_slot = oh.data(); cpu.wind_charge_cd = wcd.data();
    cpu.pearl_cd = pcd.data(); cpu.prev_jump = pj.data();
    cpu.firework_ticks = fw.data();
    cpu.proj_x = px.data(); cpu.proj_y = py.data(); cpu.proj_z = pz.data();
    cpu.proj_vx = pvx.data(); cpu.proj_vy = pvy.data(); cpu.proj_vz = pvz.data();
    cpu.proj_owner = po.data(); cpu.proj_kind = pk.data();
    cpu.proj_is_crit = pc.data(); cpu.proj_age = pa.data();
    cpu.tick_count = tc.data(); cpu.rng_state = rng.data(); cpu.done_state = ds.data();

    for (int32_t e = 0; e < N; ++e) {
        uint64_t s = mcsim::splitmix64(cfg.seed ^ (static_cast<uint64_t>(e) * 0x9e3779b97f4a7c15ULL + 1ULL));
        if (s == 0ULL) s = 0x2545F4914F6CDD1DULL;
        cpu.rng_state[e] = s;
        mcsim::reset_arena_impl(cpu, e, cfg);
    }

    // Check initial reset parity
    for (int32_t e = 0; e < N; ++e) {
        for (int p = 0; p < 2; ++p) {
            auto ps = mcsim::load_player(cpu, e, p);
            const auto& gs = init_states[e * 2 + p];
            CHECK_NEAR(ps.x, gs.x, 1e-4f, "Reset parity x");
            CHECK_NEAR(ps.z, gs.z, 1e-4f, "Reset parity z");
            CHECK_NEAR(ps.yaw, gs.yaw, 1e-3f, "Reset parity yaw");
        }
    }

    // Step both CPU and GPU with identical aggressive PvP actions
    std::vector<int8_t>  act_disc(N * 2 * mcsim::mc::DISCRETE_ACTION_DIM);
    std::vector<float>   act_aim(N * 2 * mcsim::mc::AIM_ACTION_DIM);
    std::vector<float>   gpu_obs(N * 2 * mcsim::mc::OBS_DIM);
    std::vector<float>   cpu_obs(N * 2 * mcsim::mc::OBS_DIM);
    std::vector<float>   gpu_dealt(N * 2), cpu_dealt(N * 2);
    std::vector<uint8_t> gpu_flags(N * 2), cpu_flags(N * 2);
    std::vector<uint8_t> gpu_dones(N), cpu_dones(N);

    uint64_t action_rng = 77777ULL;
    int total_hits = 0;
    int total_crits = 0;
    int total_kills = 0;

    for (int32_t step = 0; step < STEPS; ++step) {
        for (int32_t e = 0; e < N; ++e) {
            for (int p = 0; p < 2; ++p) {
                int slot = e * 2 + p;
                int8_t* d = act_disc.data() + slot * mcsim::mc::DISCRETE_ACTION_DIM;
                float*  a = act_aim.data()  + slot * mcsim::mc::AIM_ACTION_DIM;
                uint64_t r = mcsim::rng_next_u64(action_rng);
                d[0] = 1;
                d[1] = static_cast<int8_t>((r & 3ULL) == 0 ? 1 : ((r & 3ULL) == 1 ? -1 : 0));
                d[2] = static_cast<int8_t>(((r >> 2) & 7ULL) == 0 ? 1 : 0);
                d[3] = static_cast<int8_t>(((r >> 5) & 1ULL));
                d[4] = 0;
                d[5] = static_cast<int8_t>((step % 13 == 0) ? 1 : 0);
                d[6] = 0;
                d[7] = -1;
                d[8] = -1;
                a[0] = static_cast<float>(static_cast<int>((r >> 8) & 15ULL) - 7) * 0.5f;
                a[1] = 0.0f;
            }
        }

        CHECK(mcsim_step_host(sim, act_disc.data(), act_aim.data(),
                              gpu_obs.data(), gpu_dealt.data(), nullptr,
                              gpu_flags.data(), gpu_dones.data()) == 0, "mcsim_step_host");

        for (int32_t e = 0; e < N; ++e) {
            mcsim::PlayerAction a0{}, a1{};
            auto load_a = [&](int slot, mcsim::PlayerAction& out) {
                int8_t* d = act_disc.data() + slot * mcsim::mc::DISCRETE_ACTION_DIM;
                float*  a = act_aim.data()  + slot * mcsim::mc::AIM_ACTION_DIM;
                out.forward = d[0]; out.strafe = d[1]; out.jump = d[2];
                out.sprint = d[3]; out.sneak = d[4]; out.attack = d[5];
                out.use_item = d[6]; out.item_slot = d[7]; out.offhand_slot = d[8];
                out.delta_yaw = a[0]; out.delta_pitch = a[1];
            };
            load_a(e * 2 + 0, a0);
            load_a(e * 2 + 1, a1);
            mcsim::step_arena_impl(cpu, e, a0, a1, cfg,
                                   cpu_obs.data(), cpu_dealt.data(), nullptr,
                                   cpu_flags.data(), cpu_dones.data());
            for (int p = 0; p < 2; ++p) {
                uint8_t f = gpu_flags[e * 2 + p];
                if (f & mcsim::mc::FLAG_LANDED_HIT) total_hits++;
                if (f & mcsim::mc::FLAG_WAS_CRIT)   total_crits++;
                if (f & mcsim::mc::FLAG_KILLED_OPPONENT) total_kills++;
            }
        }
    }

    // Compare final states between CPU reference and CUDA kernel
    std::vector<MCSimPlayerStateC> final_gpu(N * 2);
    CHECK(mcsim_get_states_host(sim, final_gpu.data(), nullptr) == 0, "final get_states");

    float max_pos_err = 0.0f;
    float max_hp_err  = 0.0f;
    for (int32_t e = 0; e < N; ++e) {
        for (int p = 0; p < 2; ++p) {
            auto cp = mcsim::load_player(cpu, e, p);
            const auto& gp = final_gpu[e * 2 + p];
            float pe = std::fabs(static_cast<float>(cp.x) - gp.x) +
                       std::fabs(static_cast<float>(cp.y) - gp.y) +
                       std::fabs(static_cast<float>(cp.z) - gp.z);
            float he = std::fabs(cp.health - gp.health);
            if (pe > max_pos_err) max_pos_err = pe;
            if (he > max_hp_err)  max_hp_err  = he;
        }
    }
    CHECK(max_pos_err < 1e-3f, "CPU vs GPU position parity over 150 ticks");
    CHECK(max_hp_err  < 1e-3f, "CPU vs GPU health parity over 150 ticks");

    // Verify obs has zero NaNs / Infs
    for (size_t i = 0; i < gpu_obs.size(); ++i) {
        CHECK(std::isfinite(gpu_obs[i]), "Observation must be finite (no NaN/Inf)");
    }

    mcsim_destroy(sim);
    std::printf("[PASS] test_cpu_vs_gpu_parity (%d envs x %d steps: max_pos_err=%.2e, max_hp_err=%.2e, hits=%d, crits=%d, kills=%d)\n",
                N, STEPS, max_pos_err, max_hp_err, total_hits, total_crits, total_kills);
}

static void test_axe_kit_shield_bow_crossbow() {
    auto cfg = mcsim::default_axe_config();
    cfg.enable_natural_regen = 0;

    // 1. Shield 5-tick raise delay & Axe 100-tick shield disable
    auto a = make_player(0, 0, 0, 0, 0);
    auto b = make_player(0, 0, 2.2f, 180, 0);
    a.selected_slot = 1; // Diamond Axe
    a.attack_ticker = 25;
    b.selected_slot = 0;
    b.use_kind = mcsim::mc::USE_SHIELD;
    b.use_ticks = 4; // Only 4 ticks -> NOT blocking yet!
    CHECK(!mcsim::is_shield_blocking_from(b, a.x, a.z, cfg), "Shield must NOT block before 5-tick raise delay");

    b.use_ticks = 5; // 5 ticks -> NOW blocking!
    CHECK(mcsim::is_shield_blocking_from(b, a.x, a.z, cfg), "Shield must block at 5 ticks from front");

    mcsim::PlayerAction swing{};
    swing.attack = 1;
    uint64_t rng = 123ULL;
    mcsim::StepEvent ea{}, eb{};
    mcsim::resolve_attack(a, b, swing, cfg, rng, ea, eb);
    CHECK_NEAR(ea.damage_dealt, 0.0f, 1e-6f, "Blocked axe swing deals 0 damage");
    CHECK(b.shield_cooldown == 100, "Axe must disable blocking shield for 100 ticks (5s)");
    CHECK(b.use_kind == mcsim::mc::USE_NONE, "Disabled shield stops active blocking");
    CHECK((ea.flags & mcsim::mc::FLAG_SPECIAL_EVENT) != 0, "Axe attacker gets shield-disable event flag");

    // 2. Crossbow 25-tick charge, slot-swap persistence, and 3.15 arrow shot
    mcsim::ProjectileState projs[mcsim::mc::MAX_PROJECTILES_PER_ARENA]{};
    auto shooter = make_player(0, 0, 0, 0, 0);
    auto target  = make_player(0, 0, 7.0f, 180, 0);
    shooter.arrows = 6;
    mcsim::PlayerAction xbow_act{};
    xbow_act.item_slot = 2;
    xbow_act.use_item = 1;
    for (int t = 0; t < 25; ++t) {
        mcsim::StepEvent e{};
        mcsim::tick_item_use_and_slots(shooter, 0, xbow_act, cfg, projs, e);
        xbow_act.item_slot = -1;
    }
    CHECK(shooter.crossbow_loaded == 1, "Crossbow must be loaded after 25 ticks");
    CHECK(shooter.arrows == 5, "Crossbow load consumes 1 arrow");
    // Swap to Sword and back -> crossbow stays loaded!
    mcsim::PlayerAction swap_sw{}; swap_sw.item_slot = 0;
    mcsim::StepEvent e_sw{};
    mcsim::tick_item_use_and_slots(shooter, 0, swap_sw, cfg, projs, e_sw);
    CHECK(shooter.crossbow_loaded == 1, "Crossbow stays loaded across slot swaps");
    shooter.item_cooldown = 0;
    mcsim::PlayerAction fire_xb{}; fire_xb.item_slot = 2; fire_xb.use_item = 1;
    mcsim::tick_item_use_and_slots(shooter, 0, fire_xb, cfg, projs, e_sw);
    CHECK(shooter.crossbow_loaded == 0, "Crossbow fires loaded arrow on right-click");
    CHECK(projs[0].kind == mcsim::mc::PROJ_ARROW, "Arrow projectile spawned");
    CHECK_NEAR(projs[0].vz, 3.15f, 1e-3f, "Crossbow arrow launch velocity must be 3.15 bpt");

    // Fly arrow into target
    bool arrow_hit = false;
    for (int t = 0; t < 10; ++t) {
        mcsim::StepEvent es{}, et{};
        mcsim::tick_projectiles(projs, shooter, target, es, et, cfg, rng);
        if (es.damage_dealt > 0.0f) { arrow_hit = true; break; }
    }
    CHECK(arrow_hit, "Crossbow arrow must hit target and deal damage");
    std::printf("[PASS] test_axe_kit_shield_bow_crossbow (target HP after crossbow=%.2f)\n", target.health);
}

static void test_diapot_kit_potions_prot4_sharp5() {
    auto cfg = mcsim::default_diapot_config();

    // 1. Sharpness V (10.0) + Strength II (+6.0) = 16.0 raw vs Full Diamond + Protection IV (EPF 16):
    // Armor: g = 20 - 16/4 = 16.0 -> 16 * (1 - 16/25) = 5.76
    // Prot IV: 5.76 * (1 - 16/25) = 5.76 * 0.36 = 2.0736 HP!
    float expected = 16.0f * (1.0f - 16.0f / 25.0f) * (1.0f - 16.0f / 25.0f);
    float actual = mcsim::compute_damage_after_armor_and_prot(16.0f, cfg);
    CHECK_NEAR(actual, expected, 1e-5f, "Sharp V + Strength II vs Prot IV Diamond must be 2.0736 HP");

    // 2. Splash Potion of Healing II thrown downward heals player cleanly
    mcsim::ProjectileState projs[mcsim::mc::MAX_PROJECTILES_PER_ARENA]{};
    auto p0 = make_player(0, 0, 0, 0, 85.0f); // Looking down at feet
    auto p1 = make_player(0, 0, 10.0f, 180, 0);
    p0.health = 10.0f;
    p0.heal_pots = 28;
    mcsim::PlayerAction pot_act{};
    pot_act.item_slot = 1; // Splash Heal II
    pot_act.use_item = 1;
    mcsim::StepEvent e0{}, e1{};
    mcsim::tick_item_use_and_slots(p0, 0, pot_act, cfg, projs, e0);
    CHECK(p0.heal_pots == 27, "Throwing Splash Heal II decrements count");
    CHECK(projs[0].kind == mcsim::mc::PROJ_SPLASH_HEAL2, "Splash Heal II projectile spawned");
    uint64_t rng = 55ULL;
    for (int t = 0; t < 20; ++t) {
        mcsim::tick_projectiles(projs, p0, p1, e0, e1, cfg, rng);
        if (projs[0].kind == mcsim::mc::PROJ_NONE) break;
    }
    CHECK(p0.health > 16.5f && p0.health <= 18.01f, "Splash Heal II at feet heals ~7-8 HP");
    CHECK_NEAR(p1.health, 20.0f, 1e-5f, "Distant opponent unaffected by self-splash");

    // 3. Speed II (+40% movement speed)
    auto sp = make_player(0, 0, 0, 0, 0);
    sp.speed_ticks = 200;
    cfg.arena_half_x = 1000.0f; cfg.arena_half_z = 1000.0f; cfg.enable_natural_regen = 0;
    mcsim::PlayerAction walk{}; walk.forward = 1;
    for (int i = 0; i < 80; ++i) mcsim::tick_player_movement(sp, walk, cfg);
    float zb = static_cast<float>(sp.z);
    mcsim::tick_player_movement(sp, walk, cfg);
    float speed2_mps = (static_cast<float>(sp.z) - zb) * 20.0f;
    CHECK_NEAR(speed2_mps, 4.31718f * 1.4f, 1e-2f, "Speed II walk speed must be 1.4x vanilla walk speed");

    std::printf("[PASS] test_diapot_kit_potions_prot4_sharp5 (prot4_hit=%.4f, healed_hp=%.2f, speed2=%.2f m/s)\n",
                actual, p0.health, speed2_mps);
}

static void test_mace_kit_elytra_smash_windcharge_totem() {
    auto cfg = mcsim::default_mace_config();

    // 1. Wind Charge launch + fall-damage cancellation
    mcsim::ProjectileState projs[mcsim::mc::MAX_PROJECTILES_PER_ARENA]{};
    auto p0 = make_player(0, 0, 0, 0, 88.0f);
    auto p1 = make_player(0, 0, 12.0f, 180, 0);
    p0.wind_charges = 64; p0.wearing_elytra = 1; p0.ignore_fall_y = -1.0e6f;
    p1.wearing_elytra = 0; p1.totems = 2; p1.offhand_slot = 1; p1.ignore_fall_y = -1.0e6f;
    mcsim::PlayerAction wc_act{}; wc_act.item_slot = 4; wc_act.use_item = 1; wc_act.jump = 1;
    mcsim::StepEvent e0{}, e1{};
    mcsim::tick_item_use_and_slots(p0, 0, wc_act, cfg, projs, e0);
    CHECK(p0.wind_charges == 63, "Throwing Wind Charge decrements count");
    uint64_t rng = 99ULL;
    for (int t = 0; t < 10; ++t) {
        mcsim::tick_projectiles(projs, p0, p1, e0, e1, cfg, rng);
        if (projs[0].kind == mcsim::mc::PROJ_NONE) break;
    }
    CHECK(p0.vy > 0.65f, "Wind Charge under feet launches player strongly upward");

    // 2. Elytra glide aerodynamics: deploy on rising-edge jump while falling & sustain horizontal glide
    auto fly = make_player(0, 20.0f, 0, 0, 10.0f);
    fly.on_ground = 0; fly.vy = -0.2f; fly.wearing_elytra = 1; fly.prev_jump = 0; fly.ignore_fall_y = -1.0e6f;
    mcsim::PlayerAction deploy{}; deploy.jump = 1;
    mcsim::tick_player_movement(fly, deploy, cfg);
    CHECK(fly.is_gliding == 1, "Rising-edge jump while falling with Elytra starts gliding");
    mcsim::PlayerAction glide{};
    for (int t = 0; t < 35; ++t) mcsim::tick_player_movement(fly, glide, cfg);
    CHECK(fly.is_gliding == 1 && fly.vz > 0.4f && fly.y > 10.0f, "Elytra glide converts descent into forward speed");

    // 3. Density V + Wind Burst I Mace Smash -> pops Totem of Undying on fatal nuke + bounces attacker!
    auto att = make_player(0, 1.0f, 9.8f, 0, 35.0f);
    att.on_ground = 0; att.fall_distance = 22.0f; att.is_gliding = 0; att.selected_slot = 2; // Density V Mace
    att.attack_ticker = 40; att.wearing_elytra = 0; att.ignore_fall_y = -1.0e6f;
    auto def = make_player(0, 0.0f, 12.0f, 180, 0);
    def.wearing_elytra = 0; def.totems = 2; def.offhand_slot = 1; def.health = 20.0f; def.ignore_fall_y = -1.0e6f;
    mcsim::PlayerAction smash{}; smash.attack = 1;
    e0 = {}; e1 = {};
    mcsim::resolve_attack(att, def, smash, cfg, rng, e0, e1);
    CHECK((e0.flags & mcsim::mc::FLAG_LANDED_HIT) != 0, "Density V Mace smash must land");
    CHECK(def.totems == 1 && def.health == 1.0f && def.absorption >= 7.9f, "Fatal Density V smash must pop Totem!");
    CHECK(att.fall_distance == 0.0f && att.vy >= 0.80f, "Wind Burst I must reset fall distance and bounce attacker!");

    // 4. Breach IV Mace bypasses 60% armor vs Prot IV Netherite
    float normal_dmg = mcsim::compute_damage_after_armor_and_prot(20.0f, def, cfg, 1.0f);
    float breach_dmg = mcsim::compute_damage_after_armor_and_prot(20.0f, def, cfg, mcsim::mc::MACE_BREACH_IV_ARMOR_MULT);
    CHECK(breach_dmg > normal_dmg * 1.9f, "Breach IV must deal ~2x+ more damage through Prot IV Netherite");

    // 5. Mid-air Wind Charge regression test: firing downward while falling MUST NOT self-detonate mid-air!
    mcsim::ProjectileState air_projs[mcsim::mc::MAX_PROJECTILES_PER_ARENA]{};
    auto air_p = make_player(0, 20.0f, 0, 0, 88.0f);
    air_p.on_ground = 0; air_p.vy = -1.2f; air_p.wind_charges = 10; air_p.ignore_fall_y = -1.0e6f;
    auto far_opp = make_player(0, 0.0f, 20.0f, 180, 0);
    mcsim::PlayerAction fire_down{}; fire_down.item_slot = 4; fire_down.use_item = 1;
    mcsim::PlayerAction idle_act{};
    e0 = {}; e1 = {};
    mcsim::tick_item_use_and_slots(air_p, 0, fire_down, cfg, air_projs, e0);
    CHECK(air_projs[0].kind == mcsim::mc::PROJ_WIND_CHARGE, "Mid-air Wind Charge spawned");
    for (int t = 0; t < 10; ++t) {
        mcsim::tick_player_movement(air_p, idle_act, cfg);
        mcsim::tick_projectiles(air_projs, air_p, far_opp, e0, e1, cfg, rng);
        if (air_projs[0].kind == mcsim::mc::PROJ_NONE) break;
    }
    CHECK(air_p.vy < -0.5f && air_p.y > 5.0f, "Mid-air Wind Charge must NOT explode on thrower's hitbox or launch mid-air!");
    CHECK(air_projs[0].kind == mcsim::mc::PROJ_NONE, "Downward Wind Charge must travel to floor y=0 and detonate there");

    std::printf("[PASS] test_mace_kit_elytra_smash_windcharge_totem (wc_vy=%.2f, glide_vz=%.2f, smash_dmg=%.1f, totem_left=%d, breach=%.2f vs %.2f, air_vy=%.2f)\n",
                static_cast<float>(p0.vy), static_cast<float>(fly.vz), e0.damage_dealt, def.totems, breach_dmg, normal_dmg, static_cast<float>(air_p.vy));
}

static void test_mace_crit_after_smash_and_attribute_swapping() {
    auto cfg = mcsim::default_mace_config();
    cfg.enable_natural_regen = 0;
    uint64_t rng = 777ULL;

    // 1. Exact MC 26.4 Crit-After-Smash: (base + smash_bonus) * 1.5x when full cooldown + falling + not sprinting!
    // Fall = 6.0m with Density V Mace: smash_bonus = (12 + 2*3) + 2.5*6 = 33.0
    // Full-CD crit raw = (6.0 + 33.0) * 1.5 = 58.50 vs 0%-CD spam raw = 6.0*(0.2 + 0.015^2*0.8) + 33.0 = 34.201
    auto att_full = make_player(0, 1.0f, 0.0f, 0, 20.0f);
    att_full.on_ground = 0; att_full.fall_distance = 6.0f; att_full.is_gliding = 0;
    att_full.selected_slot = 2; att_full.attack_ticker = 40; // full CD
    auto def_full = make_player(0, 0.0f, 2.0f, 180, 0);
    def_full.wearing_elytra = 0; def_full.totems = 0; def_full.health = 20.0f;
    mcsim::PlayerAction swing{}; swing.attack = 1;
    mcsim::StepEvent ea{}, eb{};
    mcsim::resolve_attack(att_full, def_full, swing, 2, cfg, rng, ea, eb);
    float expected_crit_hp = mcsim::compute_damage_after_armor_and_prot(58.5f, def_full, cfg, 1.0f);
    CHECK_NEAR(ea.damage_dealt, expected_crit_hp, 1e-4f, "Full-CD Crit Mace Smash must apply 1.5x to (base + smash)!");

    auto att_spam = make_player(0, 1.0f, 0.0f, 0, 20.0f);
    att_spam.on_ground = 0; att_spam.fall_distance = 6.0f; att_spam.is_gliding = 0;
    att_spam.selected_slot = 2; att_spam.attack_ticker = 0; // 0%-CD spam
    auto def_spam = make_player(0, 0.0f, 2.0f, 180, 0);
    def_spam.wearing_elytra = 0; def_spam.totems = 0; def_spam.health = 20.0f;
    ea = {}; eb = {};
    mcsim::resolve_attack(att_spam, def_spam, swing, 2, cfg, rng, ea, eb);
    CHECK(expected_crit_hp > ea.damage_dealt * 1.9f, "Full-CD Crit Smash must deal massively more post-armor HP than 0%-CD spam!");

    // 2. Exact MC 26.4 Sharpness V linear scaling & post-crit addition (Sharp V Netherite Sword: base=8.0, ench=3.0)
    // Full-CD crit raw = 8.0 * 1.5 + 3.0 * 1.0 = 15.0 (NOT 11.0 * 1.5 = 16.5!)
    auto sw_att = make_player(0, 1.0f, 0.0f, 0, 20.0f);
    sw_att.on_ground = 0; sw_att.fall_distance = 0.5f; sw_att.selected_slot = 0; sw_att.attack_ticker = 20;
    auto sw_def = make_player(0, 0.0f, 2.0f, 180, 0);
    sw_def.wearing_elytra = 0; sw_def.totems = 0; sw_def.health = 20.0f;
    ea = {}; eb = {};
    mcsim::resolve_attack(sw_att, sw_def, swing, 0, cfg, rng, ea, eb);
    float expected_sharp_crit = mcsim::compute_damage_after_armor_and_prot(15.0f, sw_def, cfg, 1.0f);
    CHECK_NEAR(ea.damage_dealt, expected_sharp_crit, 1e-4f, "Sharpness V must NOT be multiplied by 1.5x crit (8*1.5 + 3 = 15.0)!");

    // 3. Exact MC 26.4 Same-Tick Attribute Swapping (Sword 1.6 atk_spd charged -> swap to Breach IV Mace + attack in same tick!)
    // Uses Sword's base_dmg=8.0 & atk_spd=1.6 (scale=1.0 at 14 ticks!) with Breach IV's 0.4x armor effectiveness!
    auto swap_att = make_player(0, 0.0f, 0.0f, 0, 0.0f);
    swap_att.selected_slot = 3; // newly swapped to Breach IV Mace
    swap_att.attack_ticker = 14; // full charge for Sword (delay=12.5t), only 43% for Mace (delay=33.3t)!
    auto swap_def = make_player(0, 0.0f, 2.0f, 180, 0);
    swap_def.wearing_elytra = 0; swap_def.totems = 0; swap_def.health = 20.0f;
    ea = {}; eb = {};
    mcsim::resolve_attack(swap_att, swap_def, swing, 0 /* prev_slot = Sword */, cfg, rng, ea, eb);
    float expected_attr_swap = mcsim::compute_damage_after_armor_and_prot(8.0f, swap_def, cfg, mcsim::mc::MACE_BREACH_IV_ARMOR_MULT);
    CHECK_NEAR(ea.damage_dealt, expected_attr_swap, 1e-4f, "Same-tick Sword->Breach Mace attribute swap must use Sword 8.0 full-charge + Breach IV!");

    std::printf("[PASS] test_mace_crit_after_smash_and_attribute_swapping (crit_smash=%.2f vs spam=%.2f HP, sharp5_crit=%.2f, attr_swap=%.2f HP)\n",
                expected_crit_hp, ea.damage_dealt > 0 ? mcsim::compute_damage_after_armor_and_prot(34.201f, def_spam, cfg, 1.0f) : 0.0f,
                expected_sharp_crit, expected_attr_swap);
}

static void test_stun_showcase_firework_wb2_dummy() {
    MCSimConfigC cfg_c{};
    mcsim_stun_showcase_config(&cfg_c);
    CHECK(cfg_c.shield_disable_ticks == 10, "Showcase shield disable must be 10 ticks (0.5s)");
    CHECK(cfg_c.wind_burst_level == 2, "Showcase Wind Burst must be level 2");
    CHECK(cfg_c.enable_fireworks == 1, "Showcase fireworks must be enabled");
    CHECK(cfg_c.static_shield_dummy == 1, "Showcase static shield dummy must be enabled");

    auto cfg = mcsim::default_stun_showcase_config();
    uint64_t rng = 1234ULL;

    // 1. Firework Duration 3 Elytra climb
    mcsim::ProjectileState projs[mcsim::mc::MAX_PROJECTILES_PER_ARENA]{};
    auto p = make_player(0, 5.0f, 12.0f, 180.0f, -55.0f);
    p.on_ground = 0; p.wearing_elytra = 1; p.is_gliding = 1; p.wind_charges = 64;
    mcsim::PlayerAction fw_act{}; fw_act.item_slot = 4; fw_act.use_item = 1;
    mcsim::StepEvent e0{}, e1{};
    mcsim::tick_item_use_and_slots(p, 0, fw_act, cfg, projs, e0);
    CHECK(p.firework_ticks == mcsim::mc::FIREWORK_DURATION_3_TICKS, "Duration-3 firework sets 44 boost ticks");
    mcsim::PlayerAction glide_act{}; glide_act.item_slot = 4;
    for (int t = 0; t < 44; ++t) {
        mcsim::tick_player_movement(p, glide_act, cfg);
    }
    CHECK(p.y > 30.0f && p.firework_ticks == 0, "Duration-3 firework must climb high (>30m) and burn out at 44 ticks");

    // 2. 0.5s (10-tick) Axe Shield Disable + Wind Burst II Mace Smash
    auto att = make_player(0, 1.0f, 2.0f, 180.0f, 25.0f);
    att.on_ground = 0; att.fall_distance = 18.0f; att.is_gliding = 0; att.wearing_elytra = 0;
    att.selected_slot = 1; att.attack_ticker = 40; // Axe
    auto dummy = make_player(0, 0.0f, 0.0f, 0.0f, 0.0f);
    dummy.wearing_elytra = 0; dummy.offhand_slot = 0;
    dummy.use_kind = mcsim::mc::USE_SHIELD; dummy.use_ticks = mcsim::mc::SHIELD_RAISE_DELAY_TICKS;
    mcsim::PlayerAction atk{}; atk.attack = 1;
    e0 = {}; e1 = {};
    mcsim::resolve_attack(att, dummy, atk, 1, cfg, rng, e0, e1);
    CHECK(dummy.shield_cooldown == 10, "Axe must disable showcase dummy shield for exactly 10 ticks (0.5s)");

    // Next tick: swap to Density V + Wind Burst II Mace and smash!
    att.selected_slot = 2; att.attack_ticker = 40;
    e0 = {}; e1 = {};
    mcsim::resolve_attack(att, dummy, atk, 2, cfg, rng, e0, e1);
    CHECK((e0.flags & mcsim::mc::FLAG_LANDED_HIT) != 0, "Wind Burst II Mace smash must land after shield disable");
    CHECK(att.vy >= 1.50f && att.fall_distance == 0.0f, "Wind Burst II must launch attacker strongly upward (vy >= 1.50)!");

    // 3. GPU Static Shield Dummy stays immobile at (0,0,0), faces P0, and stays immortal
    MCSimHandle* sim = mcsim_create(4, &cfg_c, 0);
    CHECK(sim != nullptr, "mcsim_create showcase succeeded");
    std::vector<int8_t> ad(4 * 2 * mcsim::mc::DISCRETE_ACTION_DIM, 0);
    std::vector<float>  aa(4 * 2 * mcsim::mc::AIM_ACTION_DIM, 0.0f);
    for (int step = 0; step < 30; ++step) {
        CHECK(mcsim_step_host(sim, ad.data(), aa.data(), nullptr, nullptr, nullptr, nullptr, nullptr) == 0, "showcase step");
    }
    std::vector<MCSimPlayerStateC> st(8);
    CHECK(mcsim_get_states_host(sim, st.data(), nullptr) == 0, "showcase get_states");
    CHECK_NEAR(st[1].x, 0.0f, 1e-4f, "Static dummy X anchored at 0");
    CHECK_NEAR(st[1].z, 0.0f, 1e-4f, "Static dummy Z anchored at 0");
    CHECK(st[1].use_kind == mcsim::mc::USE_SHIELD && st[1].use_ticks >= 5, "Static dummy holds shield raised");
    mcsim_destroy(sim);

    std::printf("[PASS] test_stun_showcase_firework_wb2_dummy (fw_climb_y=%.1f, shield_cd=%d, wb2_vy=%.2f)\n",
                static_cast<float>(p.y), dummy.shield_cooldown, static_cast<float>(att.vy));
}

int main() {
    test_walk_and_sprint_speed();
    test_jump_arc_and_sprint_jump();
    test_diamond_sword_armor_and_crits();
    test_iframes_and_damage_diff_override();
    test_reach_raycast();
    test_axe_kit_shield_bow_crossbow();
    test_diapot_kit_potions_prot4_sharp5();
    test_mace_kit_elytra_smash_windcharge_totem();
    test_mace_crit_after_smash_and_attribute_swapping();
    test_stun_showcase_firework_wb2_dummy();
    test_cpu_vs_gpu_parity();
    std::printf("\nALL MCSIM PHYSICS & CUDA PARITY TESTS PASSED!\n");
    return 0;
}
