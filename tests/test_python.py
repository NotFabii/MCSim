import ctypes
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

from mcsim import (
    DONE_TERMINATED,
    FLAG_LANDED_HIT,
    FLAG_SPECIAL_EVENT,
    FLAG_WAS_SPRINT_KB,
    MCSim,
    SimConfig,
)
from mcsim.bindings import load_library


def test_ctypes_smoke() -> None:
    """Zero-dependency Python ctypes verification of mcsim_cuda.dll."""
    lib = load_library()
    obs_dim = lib.mcsim_obs_dim()
    disc_dim = lib.mcsim_discrete_action_dim()
    aim_dim = lib.mcsim_aim_action_dim()
    assert obs_dim == 108, f"Expected obs_dim=108, got {obs_dim}"
    assert disc_dim == 9, f"Expected disc_dim=9, got {disc_dim}"
    assert aim_dim == 2

    cfg = SimConfig.default_sword()
    assert abs(cfg.weapon_damage - 7.0) < 1e-6
    assert abs(cfg.armor_points - 20.0) < 1e-6
    assert abs(cfg.armor_toughness - 8.0) < 1e-6
    assert abs(cfg.attack_reach - 3.0) < 1e-6

    n = 64
    sim = lib.mcsim_create(n, ctypes.byref(cfg), 0)
    assert sim, "mcsim_create returned NULL"

    obs_buf  = (ctypes.c_float * (n * 2 * obs_dim))()
    disc_buf = (ctypes.c_int8 * (n * 2 * disc_dim))()
    aim_buf  = (ctypes.c_float * (n * 2 * aim_dim))()
    dmg_buf  = (ctypes.c_float * (n * 2))()
    flg_buf  = (ctypes.c_uint8 * (n * 2))()
    done_buf = (ctypes.c_uint8 * n)()

    assert lib.mcsim_reset_host(sim, ctypes.addressof(obs_buf)) == 0
    for i in range(n * 2 * obs_dim):
        assert math.isfinite(obs_buf[i])

    total_hits = 0
    total_dmg = 0.0
    for _ in range(200):
        for slot in range(n * 2):
            base_o = slot * obs_dim
            base_d = slot * disc_dim
            base_a = slot * aim_dim
            yaw_err_deg = math.degrees(math.atan2(obs_buf[base_o + 27], obs_buf[base_o + 28]))
            pitch_err = obs_buf[base_o + 29] * 90.0
            aim_buf[base_a + 0] = max(-30.0, min(30.0, yaw_err_deg))
            aim_buf[base_a + 1] = max(-20.0, min(20.0, pitch_err))
            disc_buf[base_d + 0] = 1
            disc_buf[base_d + 3] = 1
            disc_buf[base_d + 5] = 1 if (obs_buf[base_o + 39] > 0.5 and obs_buf[base_o + 13] >= 0.92) else 0
            disc_buf[base_d + 7] = -1

        rc = lib.mcsim_step_host(
            sim,
            ctypes.addressof(disc_buf),
            ctypes.addressof(aim_buf),
            ctypes.addressof(obs_buf),
            ctypes.addressof(dmg_buf),
            0,
            ctypes.addressof(flg_buf),
            ctypes.addressof(done_buf),
        )
        assert rc == 0
        for slot in range(n * 2):
            if flg_buf[slot] & FLAG_LANDED_HIT:
                total_hits += 1
            total_dmg += dmg_buf[slot]

    lib.mcsim_destroy(sim)
    assert total_hits > 100, f"Expected real hits in ctypes rollout, got {total_hits}"
    print(f"[PASS] test_ctypes_smoke: 64 envs x 200 ticks -> hits={total_hits}, dmg={total_dmg:.1f} HP")


def test_numpy_all_kits() -> None:
    try:
        import numpy as np
        from mcsim.scripted_bots import scripted_axe_policy, scripted_diapot_policy, scripted_mace_policy, scripted_wtap_policy
    except ImportError:
        print("[SKIP] test_numpy_all_kits (numpy not installed)")
        return

    for name, cfg_fn, policy_fn in [
        ("Sword",  SimConfig.default_sword,  scripted_wtap_policy),
        ("Axe",    SimConfig.default_axe,    scripted_axe_policy),
        ("DiaPot", SimConfig.default_diapot, scripted_diapot_policy),
        ("Mace",   SimConfig.default_mace,   scripted_mace_policy),
    ]:
        cfg = cfg_fn()
        cfg.seed = 1337
        cfg.max_ticks = 800
        with MCSim(num_envs=128, config=cfg) as sim:
            obs = sim.reset_numpy()
            assert obs.shape == (128, 2, 108)
            assert np.all(np.isfinite(obs))

            total_hits = 0
            total_special = 0
            total_kills = 0
            total_dmg = 0.0

            for _ in range(350):
                disc, aim = policy_fn(obs)
                out = sim.step_numpy(disc, aim)
                obs = out.obs
                assert np.all(np.isfinite(obs))
                total_hits += int(np.sum((out.hit_flags & FLAG_LANDED_HIT) != 0))
                total_special += int(np.sum((out.hit_flags & FLAG_SPECIAL_EVENT) != 0))
                total_kills += int(np.sum(out.dones == DONE_TERMINATED))
                total_dmg += float(np.sum(out.damage_dealt))

            states, ticks = sim.get_states()
            projs = sim.get_projectiles()
            assert len(states) == 256
            assert len(projs) == 128 * 6
            assert ticks.shape == (128,)
            sim.set_states(states, ticks)

            assert total_hits > 100, f"{name}: expected >100 hits, got {total_hits}"
            if name in ("Axe", "DiaPot", "Mace"):
                assert total_special > 50, f"{name}: expected >50 kit special events, got {total_special}"
            print(
                f"[PASS] test_numpy_{name.lower()}: 128 envs x 350 ticks -> "
                f"hits={total_hits}, special={total_special}, kills={total_kills}, dmg={total_dmg:.1f} HP"
            )


if __name__ == "__main__":
    test_ctypes_smoke()
    test_numpy_all_kits()
