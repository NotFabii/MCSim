"""Verification test for MCSim Two-Mode Python API (PvP Arena + Full-World CUDA-Port)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import numpy as np
import torch

from mcsim import MCSim, PvPSim, SimConfig, WorldConfig, WorldSim


def test_pvp_mode() -> None:
    assert PvPSim is MCSim
    sim = PvPSim(num_envs=64, config=SimConfig.default_sword(), device_id=0)
    obs = sim.reset_torch()
    assert obs.shape == (64, 2, sim.obs_dim) and obs.is_cuda
    disc = torch.zeros((64, 2, 9), dtype=torch.int8, device="cuda")
    aim = torch.zeros((64, 2, 2), dtype=torch.float32, device="cuda")
    out = sim.step_torch(disc, aim)
    assert out.obs.shape == (64, 2, sim.obs_dim)
    assert torch.all(torch.isfinite(out.obs))
    sim.close()
    print("[PASS] MCSim Mode 1 (PvP Arena) Python CUDA test")


def test_world_mode() -> None:
    cfg = WorldConfig.default_survival()
    cfg.world_size_x = 64
    cfg.world_size_y = 96
    cfg.world_size_z = 64
    cfg.num_base_worlds = 4
    cfg.initial_mobs = 6
    cfg.difficulty = 2
    cfg.max_episode_ticks = 600
    cfg.world_seed = 1337
    cfg.reward_preset = 0
    cfg.worldgen_mode = 0  # Official MC 26.3 NoiseRouter default!

    sim = WorldSim(num_envs=64, config=cfg, device_id=0)
    sim.set_cuda_stream(torch.cuda.current_stream(0).cuda_stream)

    assert sim.num_blocks > 1000
    assert sim.num_items > 1500
    assert sim.num_entities > 150
    assert sim.stats_dim == 16

    res = sim.reset_torch(seed=1337)
    assert res.player_obs.shape == (64, 64) and res.player_obs.is_cuda
    assert res.voxel_obs.shape == (64, 9, 11, 11) and res.voxel_obs.is_cuda
    assert res.entity_obs.shape == (64, 16, 12) and res.entity_obs.is_cuda
    assert torch.all(torch.isfinite(res.player_obs))
    assert torch.all(torch.isfinite(res.entity_obs))

    act_disc = torch.zeros((64, 10), dtype=torch.int16, device="cuda")
    act_disc[:, 0] = 1   # forward
    act_disc[:, 5] = 1   # attack/mine
    act_disc[:, 8] = -1  # no craft
    act_aim = torch.zeros((64, 2), dtype=torch.float32, device="cuda")

    for _ in range(10):
        out = sim.step_torch(act_disc, act_aim)
        assert out.player_obs.shape == (64, 64)
        assert out.voxel_obs.shape == (64, 9, 11, 11)
        assert out.entity_obs.shape == (64, 16, 12)
        assert out.rewards.shape == (64,)
        assert out.dones.shape == (64,)
        assert torch.all(torch.isfinite(out.player_obs))
        assert torch.all(torch.isfinite(out.rewards))

    # Test selective masked GPU reset
    x_before = out.player_obs[:, 0].clone()
    mask = torch.zeros((64,), dtype=torch.uint8, device="cuda")
    mask[:32] = 1
    res_m = sim.reset_torch(seed=9999, mask=mask)
    assert torch.allclose(res_m.player_obs[32:, 0], x_before[32:])

    # Test GPU episode telemetry stats & craftability mask
    stats = sim.get_stats_torch()
    assert stats.shape == (64, 16) and stats.is_cuda and torch.all(torch.isfinite(stats))
    craft_ids = torch.tensor([-1, 709, 968, 222], dtype=torch.int16, device="cuda")
    cmask = sim.get_craft_mask_torch(craft_ids)
    assert cmask.shape == (64, 4) and cmask.is_cuda
    assert torch.all(cmask[:, 0] == 1)  # no-op always valid

    # Also test NumPy step path
    np_disc = np.zeros((64, 10), dtype=np.int16)
    np_disc[:, 8] = -1
    np_aim = np.zeros((64, 2), dtype=np.float32)
    np_out = sim.step_numpy(np_disc, np_aim)
    assert np_out.player_obs.shape == (64, 64)
    assert np.all(np.isfinite(np_out.player_obs))

    sim.close()
    print(f"[PASS] MCSim Mode 2 (WorldSim) Python CUDA + MaskedReset + Stats + CraftMask + NumPy test (blocks={sim.num_blocks}, items={sim.num_items}, entities={sim.num_entities})")


if __name__ == "__main__":
    test_pvp_mode()
    test_world_mode()
    print("ALL TWO-MODE MCSIM PYTHON TESTS PASSED!")
