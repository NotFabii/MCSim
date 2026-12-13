<p align="center">
  <img src="docs/logo.png" alt="MCGym Logo" width="140" />
</p>

# MCSim — CUDA-Accelerated Modern Minecraft PvP Simulator

**GPU-resident CUDA simulator for Modern Minecraft PvP Reinforcement Learning.**

`MCSim` is an ultra-fast, GPU-resident CUDA simulator for **Modern Minecraft Java Edition PvP (`26.4` / 1.21+)** designed for massive-scale self-play Reinforcement Learning. Every movement, hit-registration, armor, knockback, and cooldown equation is audited directly against official Minecraft Java Edition `26.4` bytecode (`javap -c -p`) and executed in parallel on NVIDIA GPUs in warp-coalesced Structure-of-Arrays (SoA) memory with **zero host-device transfers per step**.

> **Current Kit:** 1v1 **Sword PvP** (Full Diamond Armor + Diamond Sword). Built to grow modularly with the RLGym & Minecraft PvP RL community!

---

## Performance (NVIDIA RTX 4060, 8 GB VRAM, CUDA 12.8, FP32)

| Parallel 1v1 Arenas | Full Step + 44-dim Obs + Telemetry | Player-Steps / sec | Speedup vs 20 TPS | Physics-Only (Tick-Skip) |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 40.57M env-steps/s | 81.13M / s | 2.03M× | 94.90M env-steps/s |
| 4,096 | 76.89M env-steps/s | 153.77M / s | 3.84M× | 350.29M env-steps/s |
| **16,384** | **115.76M env-steps/s** | **231.53M / s** | **5.79M×** | 948.26M env-steps/s |
| **65,536** | 107.92M env-steps/s | 215.84M / s | 5.40M× | **1,752.48M env-steps/s** |
| 262,144 | 112.84M env-steps/s | 225.67M / s | 5.64M× | 566.66M env-steps/s |

At 16,384 parallel arenas on a single RTX 4060, `MCSim` simulates **~67 days of continuous Minecraft 1v1 Sword PvP every second**.

---

## Bytecode-Accurate Minecraft 26.4 Sword Mechanics

Audited directly from `minecraft-26.4-client.jar` (see [docs/PHYSICS_SPEC.md](docs/PHYSICS_SPEC.md) for every formula and Mojang class reference):

- **Exact Movement Physics (20 TPS)**:
  - Walking (`4.317 m/s`), Sprinting (`5.612 m/s`), Sneaking (`1.295 m/s`), and modern 1.21.5+/26.4 `modifyInputSpeedForSquareMovement` diagonal normalization (`4.405 m/s`).
  - Exact jump arc (`1.2522` blocks apex, `11` airborne ticks), `noJumpDelay` (10 ticks), sprint-jump `+0.2` horizontal boost, gravity (`0.08`), ground/air drag (`0.546` / `0.91`), vertical drag (`0.98`), and `Player` velocity near-zero clamping (`< 9e-6`).
  - Vanilla player-player body pushing (`Entity.push`).
- **Exact Sword Combat**:
  - 3.0-block survival reach (`AttackRange` + `ProjectileUtil.getEntityHitResult` + `AABB.clip`) against `0.6 × 1.8` (standing) / `0.6 × 1.5` (crouching) hitboxes.
  - Diamond Sword (`7.0` base damage, `1.6` attack speed → `12.5` ticks cooldown) with exact `0.2 + 0.8 * scale²` scaling (`getAttackStrengthScale(0.5f)`).
  - Critical hits (`1.5×`, requires falling, airborne, non-sprinting, `scale > 0.9`).
  - Full Diamond Armor (`20` armor, `8` toughness) via `CombatRules.getDamageAfterAbsorb`: **`1.89` HP** normal hit, **`3.2025` HP** crit.
  - Invulnerability frames (`damageCooldownTime = 20`, invulnerable while `> 10`) including higher-damage diff overrides without default knockback.
  - **Double-Knockback Sprint Hits & W-Tap / S-Tap Reset**: `0.4` default knockback + `0.5` extra sprint knockback + attacker `0.6×` horizontal slowdown + automatic `setSprinting(false)`.
  - Configurable `FoodData` natural regeneration & exhaustion (`enable_natural_regen`).
- **Self-Play Fairness**:
  - Randomized 50/50 same-tick attack resolution order (`randomize_attack_order`) so Player 0 has zero first-mover bias.
  - Symmetric 44-float egocentric observations for both players (`[num_envs, 2, 44]`).
  - In-place GPU auto-reset on kill/truncation.

---

## Quickstart

### 1. Build (Windows — CUDA 12.x + VS 2022)
```powershell
.\build.ps1
.\build\mcsim_test_physics.exe
.\build\mcsim_benchmark.exe
```

### 2. Build (Linux / CMake)
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/mcsim_benchmark
```

### 3. Zero-Copy PyTorch CUDA Usage
```python
import torch
from mcsim import MCSim, SimConfig

cfg = SimConfig.default_sword()
sim = MCSim(num_envs=16384, config=cfg, device_id=0)

obs = sim.reset_torch()  # CUDA float32 tensor [16384, 2, 44]

# Allocate GPU action tensors once
act_disc = torch.zeros((16384, 2, 7), dtype=torch.int8, device="cuda")
act_aim  = torch.zeros((16384, 2, 2), dtype=torch.float32, device="cuda")

for _ in range(1000):
    # Policy runs directly on GPU -> writes act_disc, act_aim in VRAM
    out = sim.step_torch(act_disc, act_aim)
    # out.obs          [16384, 2, 44] float32 (CUDA)
    # out.damage_dealt [16384, 2]     float32 (CUDA)
    # out.damage_taken [16384, 2]     float32 (CUDA)
    # out.hit_flags    [16384, 2]     uint8   (CUDA)
    # out.dones        [16384]        uint8   (CUDA)
```

### 4. Action & Observation Layout

- **`actions_discrete` (`int8[N, 2, 7]`)**: `[forward (-1/0/+1), strafe (-1/0/+1), jump (0/1), sprint (0/1), sneak (0/1), attack (0/1), reserved]`
- **`actions_aim` (`float32[N, 2, 2]`)**: `[delta_yaw_deg, delta_pitch_deg]` (clamped by `max_turn_deg_per_tick`)
- **`obs` (`float32[N, 2, 44]`)**: 20 self features (normalized position, local velocity, yaw sin/cos, pitch, ground/sprint/crouch, HP, attack cooldown, hurt/i-frames, fall distance, jump delay, food/saturation) + 24 opponent & arena features (local relative position & velocity, distance, yaw/pitch aim error, opponent facing dot, opponent combat state, eye-to-AABB distance, raycast aim-on-target flag, normalized wall distances).

---

## Architecture

```text
MCSim/
├── include/mcsim/
│   ├── constants.hpp   # Exact Minecraft 26.4 constants
│   ├── config.hpp      # C-ABI SimConfig (arena, kit, regen, toggles)
│   ├── types.hpp       # Warp-coalesced ArenaSoA [player * num_envs + env_id]
│   ├── math_utils.hpp  # __host__ __device__ MC trig, AABB raycast, PRNG
│   ├── physics.hpp     # __host__ __device__ movement, collision, push, FoodData
│   ├── combat.hpp      # __host__ __device__ reach, cooldowns, crits, armor, KB
│   ├── step.hpp        # __host__ __device__ full tick, auto-reset, obs builder
│   └── api.h           # Clean extern "C" ABI (zero-copy GPU & host API)
├── src/
│   ├── mcsim_cuda.cu   # CUDA kernels & C API implementation
│   └── benchmark.cu    # Multi-batch GPU throughput benchmark
├── python/mcsim/       # Zero-copy PyTorch CUDA & NumPy Python wrapper
├── tests/              # Physics verification, CPU vs CUDA parity & Python tests
└── docs/
    └── PHYSICS_SPEC.md # Full bytecode-verified Minecraft 26.4 physics spec
```

---

## Roadmap

- [x] **v0.1 — Sword PvP CUDA Simulator**: Bytecode-accurate MC 26.4 Diamond Sword + Diamond Armor physics, CPU/GPU parity tests, >115M env-steps/s on RTX 4060.
- [x] **v0.2 — Ultra-Fast GPU Learner ([MCGym-PPO](https://github.com/NotFabii/MCGym-PPO))**: Pure-GPU CUDA-Graphed PPO + Historical Self-Play (PFSP) + scripted W-Tapper benchmark (~500k+ agent-steps/s on RTX 4060, 100% winrate vs. Scripted W-Tapper).
- [x] **v0.3 — Live 3D Visualizer ([MCViser](https://github.com/NotFabii/MCViser))**: Browser-based 3D WebGL visualizer with built-in copyright-free voxel assets, natural acoustic foley SFX, drag-and-drop `.zip` Resource Pack hot-swapping, and read-only local Minecraft asset streaming.
- [x] **v0.4 — Axe & DiaPot Kits (MCTiers Standard)**: Full CUDA support for **Axe & Shield** (Diamond Sword + Diamond Axe, 5-tick shield raise delay, 5s Axe shield disable, Crossbow + Bow + 6 arrows) and **DiaPot** (Prot IV Diamond Armor, Sharp V Sword, Splash Healing II / Speed II / Strength II projectiles, Golden Carrots) across `MCSim`, `MCGym-PPO`, and `MCViser`.
- [ ] **v0.5 — Sim-to-Real Deployment & More Kits**: ONNX / TorchScript deployment into real Minecraft 26.4 (Fabric client mod / Azalea bot / Minestom server NPC) + NethPot / SMP / Mace / Crystal PvP.

Contributions from the **RLGym** and **Minecraft PvP** communities are very welcome! See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT — see [LICENSE](LICENSE).
