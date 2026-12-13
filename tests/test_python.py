import ctypes
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

from mcsim import (
    DONE_TERMINATED,
    FLAG_LANDED_HIT,
    FLAG_WAS_SPRINT_KB,
    MCSim,
    SimConfig,
)
from mcsim.bindings import load_library


def test_ctypes_smoke() -> None:
    """Zero-dependency Python ctypes verification of mcsim_cuda.dll."""
    lib = load_library()
    assert lib.mcsim_obs_dim() == 44
    assert lib.mcsim_discrete_action_dim() == 7
    assert lib.mcsim_aim_action_dim() == 2

    cfg = SimConfig.default_sword()
    assert abs(cfg.weapon_damage - 7.0) < 1e-6
    assert abs(cfg.armor_points - 20.0) < 1e-6
    assert abs(cfg.armor_toughness - 8.0) < 1e-6
    assert abs(cfg.attack_reach - 3.0) < 1e-6

    n = 64
    sim = lib.mcsim_create(n, ctypes.byref(cfg), 0)
    assert sim, "mcsim_create returned NULL"

    obs_buf  = (ctypes.c_float * (n * 2 * 44))()
    disc_buf = (ctypes.c_int8 * (n * 2 * 7))()
    aim_buf  = (ctypes.c_float * (n * 2 * 2))()
    dmg_buf  = (ctypes.c_float * (n * 2))()
    flg_buf  = (ctypes.c_uint8 * (n * 2))()
    done_buf = (ctypes.c_uint8 * n)()

    assert lib.mcsim_reset_host(sim, ctypes.addressof(obs_buf)) == 0
    for i in range(n * 2 * 44):
        assert math.isfinite(obs_buf[i])

    # Run 200 ticks with both players sprinting forward and swinging every 13 ticks
    total_hits = 0
    total_dmg = 0.0
    for tick in range(200):
        for slot in range(n * 2):
            base_o = slot * 44
            base_d = slot * 7
            base_a = slot * 2
            yaw_err_deg = math.degrees(math.atan2(obs_buf[base_o + 27], obs_buf[base_o + 28]))
            pitch_err = obs_buf[base_o + 29] * 90.0
            aim_buf[base_a + 0] = max(-30.0, min(30.0, yaw_err_deg))
            aim_buf[base_a + 1] = max(-20.0, min(20.0, pitch_err))
            disc_buf[base_d + 0] = 1
            disc_buf[base_d + 3] = 1
            disc_buf[base_d + 5] = 1 if (obs_buf[base_o + 39] > 0.5 and obs_buf[base_o + 13] >= 0.92) else 0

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


def test_numpy_duels() -> None:
    try:
        import numpy as np
        from mcsim.scripted_bots import scripted_wtap_policy
    except ImportError:
        print("[SKIP] test_numpy_duels (numpy not installed)")
        return

    cfg = SimConfig.default_sword()
    cfg.seed = 1337
    cfg.max_ticks = 600

    with MCSim(num_envs=256, config=cfg) as sim:
        obs = sim.reset_numpy()
        assert obs.shape == (256, 2, 44)
        assert np.all(np.isfinite(obs))

        total_hits = 0
        total_sprint_kb = 0
        total_kills = 0
        total_dmg = 0.0

        for _ in range(400):
            disc, aim = scripted_wtap_policy(obs)
            out = sim.step_numpy(disc, aim)
            obs = out.obs
            assert np.all(np.isfinite(obs))
            total_hits += int(np.sum((out.hit_flags & FLAG_LANDED_HIT) != 0))
            total_sprint_kb += int(np.sum((out.hit_flags & FLAG_WAS_SPRINT_KB) != 0))
            total_kills += int(np.sum(out.dones == DONE_TERMINATED))
            total_dmg += float(np.sum(out.damage_dealt))

        states, ticks = sim.get_states()
        assert len(states) == 512
        assert ticks.shape == (256,)
        sim.set_states(states, ticks)

        assert total_hits > 500
        assert total_sprint_kb > 100
        assert total_kills > 10
        print(
            f"[PASS] test_numpy_duels: 256 envs x 400 ticks -> "
            f"hits={total_hits}, sprint_kb={total_sprint_kb}, "
            f"kills={total_kills}, dmg={total_dmg:.1f} HP"
        )


if __name__ == "__main__":
    test_ctypes_smoke()
    test_numpy_duels()
