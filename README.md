<p align="center">
  <img src="docs/logo.png" alt="MCGym Logo" width="140" />
</p>

# MCSim — Two-Mode CUDA-Accelerated Minecraft Simulator

**GPU-resident, bytecode-verified CUDA simulator for Modern Minecraft Reinforcement Learning — shipping both an ultra-fast PvP Arena engine and a Full-World Minecraft 26.3 CUDA-Port.**

`MCSim` bundles **two purpose-built CUDA engines** inside one unified Python & C-ABI package so you never pay for world mechanics you don't need:

| Mode | Python Class | Native Library | Use Case | Peak Throughput (RTX 4060) |
| :--- | :--- | :--- | :--- | :--- |
| **Mode 1: PvP Arena** | `mcsim.MCSim` (`mcsim.PvPSim`) | `mcsim_cuda.dll` | Ultra-fast 1v1 PvP arenas (`sword`, `axe`, `diapot`, `mace`, `stun_showcase`) | **115.8M env-steps/s** (231.5M agent-steps/s) |
| **Mode 2: Full-World CUDA-Port** | `mcsim.WorldSim` (`mcsim.MCCudaEnv`) | `mccuda.dll` | Full survival, speedrunning, crafting, mobs, fluids, redstone, Overworld + Nether + End (MC 26.3) | **843k world-steps/s** (`42,149×` RT) @ 4,096 worlds |

Every movement equation, collision box, explosion ray-grid, mining timer, Ender Dragon sub-hitbox, mob state machine, and terrain `NoiseRouter` is verified directly against **official Minecraft Java Edition bytecode and a live headless Minecraft 26.3 `GameTestServer`**, running on NVIDIA GPUs with **zero host-device transfers per step** and shared PyTorch CUDA streams.

---

## Live Sim-to-Real Parity Proof (vs. Headless Minecraft 26.3 `GameTestServer`)

`MCSim` Mode 2 is verified tick-by-tick against Mojang's official headless `GameTestServer` booted directly from `26.3.jar` ([TrajectoryOracle263.java](tools/TrajectoryOracle263.java) → [test_sim_to_real_proof.py](tests/test_sim_to_real_proof.py)):

### 500-Tick Continuous Trajectory Parity

| Continuous Trajectory | Ticks | Max Error vs. Live MC 26.3 | Status |
| :--- | :---: | :---: | :---: |
| **Walk → Sprint → 26.3 Diagonal → Sprint-Jump → Sneak** | `260` | **`0.015 mm`** (`1.5e-5` blocks) | **PASS** |
| **Ice Acceleration & Slippery Drag (`friction = 0.98`)** | `120` | **`0.008 mm`** (`8.0e-6` blocks) | **PASS** |
| **Soul Sand (`0.875 m` Height + `0.4× speedFactor`)** | `60` | **`0.014 mm`** (`1.4e-5` blocks) | **PASS** |
| **0.5 m Slab Step-Up + Step-Down + Jump + 1.5 m Oak Fence** | `60` | **`0.010 mm`** (`1.0e-5` blocks) | **PASS** |

### Subsystem & Suite Scorecard

| Verification Suite | Score | Verified Mechanics |
| :--- | :---: | :--- |
| **Live Headless MC 26.3 `GameTestServer` Proof** (`tests/test_sim_to_real_proof.py`) | **25 / 25 (100%)** | 500t `< 0.015 mm` trajectories, exact `ServerExplosion` (`10.89 / 19.78 HP` Easy/Normal behind 1 m Obsidian shield, `vz = -0.3864`), 8-part Ender Dragon (`Head 7.00`, `Body 2.75`, `Wing 2.75`), Blaze 60t charge + 3-fireball volley, Enderman arrow immunity + gaze LOS, Iron Golem `7.5–21.5 HP` + upward fling, Piglin 120t barter, 4.5 m + LOS Crafting Table, 108/108 `NoiseRouter` |
| **Live `26.3.jar` JVM Differential Parity** (`tests/test_vanilla_parity.py`) | **38 / 38 (100%)** | Walk/Sprint/Diag/Sneak/Jump/Ice/SoulSand/Honey, Fall damage (`floor` + Hay + Slime), Slabs/Fences/Water/Ladder/Cobweb, Mining (`destroyDelay = 5`, Airborne `0.2×`, Sword/Shears overrides, Hotbar swap reset), Explosions, Dragon, Chest LOS, NoiseRouter |
| **Mode 2 Full-World C++/CUDA Suite** (`mccuda_test.exe`) | **250 / 250 (100%)** | All 24 subsystems: Registries (1,286 blocks, 1,658 items, 161 entities, 1,180 recipes), Fluids, Redstone, Enchanting, Brewing, Villager Trading, Raids, CPU-vs-GPU parity, JVM `NoiseRouter` |
| **Mode 1 PvP Arena C++/CUDA Suite** (`mcsim_test_physics.exe`) | **11 / 11 (100%)** | Sword, Axe & Shield, DiaPot, ElyMace (Wind Charge, Mace Smash, Crit-after-Smash, Attribute Swapping), Stun Showcase (Firework Duration 3, Wind Burst II), CPU-vs-GPU parity |
| **Two-Mode Python CUDA/NumPy Suite** (`tests/test_world_python.py`) | **PASS (100%)** | Zero-copy PyTorch CUDA stepping, Masked GPU Reset, Telemetry Stats, GPU Action Craft Mask |

---

## Performance Benchmarks (NVIDIA RTX 4060, 8 GB VRAM, CUDA 12.8, FP32)

### Mode 1 — PvP Arena (`mcsim_cuda.dll`)

| Parallel 1v1 Arenas | Full Step + Obs + Telemetry | Player-Steps / sec | Speedup vs. 20 TPS | Physics-Only (Tick-Skip) |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 40.57M env-steps/s | 81.13M / s | 2.03M× | 94.90M env-steps/s |
| 4,096 | 76.89M env-steps/s | 153.77M / s | 3.84M× | 350.29M env-steps/s |
| **16,384** | **115.76M env-steps/s** | **231.53M / s** | **5.79M×** | 948.26M env-steps/s |
| **65,536** | 107.92M env-steps/s | 215.84M / s | 5.40M× | **1,752.48M env-steps/s** |

### Mode 2 — Full-World CUDA-Port (`mccuda.dll`, 16× `64×96×64` CoW Worlds + 12 Mobs/Env)

| Parallel Worlds | Full Step + `11×9×11` Voxels | Step + Player/Entity Obs | Speedup vs. 20 TPS | VRAM |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 28.83k / s | 35.65k / s | 1,782× | 1,164 MB |
| 512 | 118.93k / s | 139.76k / s | 6,988× | 1,178 MB |
| 1,024 | 224.20k / s | 259.48k / s | 12,974× | 1,198 MB |
| 2,048 | 446.73k / s | 510.21k / s | 25,511× | 1,234 MB |
| **4,096** | **659.48k / s** | **842.98k / s** | **42,149×** | **1,302 MB** |

---

## Implemented Mechanics

### Mode 1 — Competitive PvP Kits (`mcsim.MCSim`)
- **Sword (MCTiers)**: Exact 20 TPS movement (`4.317` walk / `5.612` sprint / `4.405` 26.4 diagonal), 3.0 m reach raycast, `CombatRules` (`1.89` normal / `3.2025` crit), W-Tap/S-Tap double-KB sprint hits, i-frames + damage-diff overrides.
- **Axe & Shield**: 5-tick shield raise delay, 180° frontal blocking arc, 5 s Axe shield disable, Crossbow + Bow + Arrows.
- **DiaPot**: Protection IV Diamond Armor, Sharpness V linear scaling, Splash Healing II / Speed II / Strength II potions, Golden Carrots.
- **ElyMace & Stun Showcase**: Elytra glide aerodynamics, Firework Rocket (Duration 1–3) boost, Wind Charge bursts, Mace fall-height smash + Density / Breach / Wind Burst II, crit-after-smash, same-tick attribute swapping, Totem of Undying, Ender Pearls, and configurable Shield Dummy (`stun_showcase`).

### Mode 2 — Full-World Minecraft 26.3 CUDA-Port (`mcsim.WorldSim`)
- **Complete MC 26.3 Registries & Infinite GPU Chunk Streaming**: 1,286 blocks, 1,658 items, 161 entities, 1,180 crafting recipes, 72 smelting recipes, 12 Netherite smithing upgrades, 43 enchantments, official MC 26.3 `NoiseRouter` worldgen (`108/108` exact JVM match), and a **Shared GPU Chunk Cache** (`16×H×16` chunks indexed by `(world_id, dim, cx, cz)`) that streams Overworld, Nether, and End chunks on demand in `__shared__` memory across ±X and ±Z with global 64-bit Copy-on-Write (CoW) block deltas, real 1:8 Nether portal scaling, and ring-buffer cache eviction (`1.14M steps/s` at 4,096 envs on RTX 4060).
- **Exact Movement, Collision & Fluids**: 0.5 m Slabs, L-Stairs, 1.5 m Fences, Snow Layers, Sneak Edge Clamping, Soul Sand (`0.875 m`), Honey, Ice, Cobweb, Water/Lava flow & waterlogging, Bubble Columns, Ladders, Elytra + Fireworks, Fall damage (`floor` + Jump Boost + Hay + Slime).
- **Exact Mining, Crafting & Explosions**: `destroyDelay = 5`, Airborne `0.2×`, Sword/Shears speed overrides, Hotbar swap cooldown/progress reset, `ServerExplosion.getSeenPercent` ray-grid occlusion, One-Cycle Bed Bombing behind Obsidian shields, Easy/Normal/Hard scaling, and exact 4.5 m + unobstructed raycast LOS for Chests, Crafting Tables, and Furnaces.
- **8-Part Ender Dragon & Speedrun Mobs**: All 8 exact `EnderDragonPart` hitboxes (`head`, `neck`, `body`, `tail1..3`, `wing1..2`), 24-node ring path, Dragon Breath, perched Arrow & Wind Charge immunity, 32 m End Crystal heal link + `10.0 HP` crystal destruction damage, 25% (`50 HP`) perch takeoff, Blaze 60-tick charge + 3-fireball volley, Enderman projectile immunity + gaze LOS, Iron Golem `doHurtTarget` + upward fling, and Piglin 120-tick admire bartering with official 459-weight `gameplay/piglin_bartering.json` loot table.
- **RL-Ready GPU Plumbing**: Shared CUDA streams (`set_cuda_stream`), masked GPU resets (`reset_masked_torch`), per-env GPU telemetry stats (`get_stats_torch`), GPU craftability action masks (`get_craft_mask_torch`), Copy-on-Write (CoW) sparse voxel deltas, and custom base-world loading (`load_base_world_numpy`).

---

## Quickstart

### 1. Build (Windows — CUDA 12.x + VS 2022)
```powershell
.\build.ps1                # Builds BOTH modes (PvP + Full-World)
.\build.ps1 -Mode pvp      # Mode 1 only (mcsim_cuda.dll)
.\build.ps1 -Mode world    # Mode 2 only (mccuda.dll)

pip install -e .           # Editable Python package install
```

### 2. Build (Linux / CMake)
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### 3. Run Verification & Live MC 26.3 Parity Proof
```powershell
.\build\mcsim_test_physics.exe          # Mode 1 PvP C++/CUDA (11/11)
.\build\mccuda_test.exe                 # Mode 2 Full-World C++/CUDA (250/250)
python tests/test_world_python.py       # Python Two-Mode CUDA/NumPy suite
python tests/test_vanilla_parity.py     # 38/38 MC 26.3 JVM parity checks
python tests/test_sim_to_real_proof.py  # 25/25 live GameTestServer Sim-to-Real checks
python tests/test_chunk_streaming.py    # 6/6 GPU infinite chunk streaming & seam-continuity checks

# Optional: regenerate live golden files directly from local Minecraft 26.3 JAR
python tools/run_parity_jvm.py
python tools/run_trajectory_oracle.py
```

### 4. Zero-Copy PyTorch CUDA Usage

#### Mode 1 — PvP Arena (`MCSim`)
```python
import torch
from mcsim import MCSim, SimConfig

cfg = SimConfig.default_mace()  # or default_sword(), default_axe(), default_diapot()
sim = MCSim(num_envs=16384, config=cfg, device_id=0)
sim.set_cuda_stream(torch.cuda.current_stream().cuda_stream)

obs = sim.reset_torch()  # CUDA float32 [16384, 2, obs_dim]
act_disc = torch.zeros((16384, 2, 9), dtype=torch.int8, device="cuda")
act_aim  = torch.zeros((16384, 2, 2), dtype=torch.float32, device="cuda")

for _ in range(1000):
    out = sim.step_torch(act_disc, act_aim)
```

#### Mode 2 — Full-World CUDA-Port (`WorldSim`)
```python
import torch
from mcsim import WorldSim, WorldConfig

cfg = WorldConfig.default_survival()
cfg.world_size_x, cfg.world_size_y, cfg.world_size_z = 64, 96, 64
sim = WorldSim(num_envs=4096, config=cfg, device_id=0)
sim.set_cuda_stream(torch.cuda.current_stream().cuda_stream)

player_obs, voxel_obs, entity_obs = sim.reset_torch()
act_disc = torch.zeros((4096, 10), dtype=torch.int16, device="cuda")
act_disc[:, 8] = -1  # no craft
act_aim  = torch.zeros((4096, 2), dtype=torch.float32, device="cuda")

for _ in range(1000):
    out = sim.step_torch(act_disc, act_aim)
    # out.player_obs [4096, 64]       float32 (CUDA)
    # out.voxel_obs  [4096, 9, 11, 11] int16   (CUDA)
    # out.entity_obs [4096, 16, 12]   float32 (CUDA)
    # out.rewards    [4096]           float32 (CUDA)
    # out.dones      [4096]           uint8   (CUDA)
```

---

## Architecture

```text
MCSim/
├── include/
│   ├── mcsim/                  # Mode 1: PvP Arena CUDA Engine (SoA, Sword/Axe/DiaPot/ElyMace)
│   └── mccuda/                 # Mode 2: Full-World MC 26.3 CUDA-Port
│       ├── generated/          # Official MC 26.3 block/item/entity/recipe/loot registries
│       ├── physics.hpp         # Exact 20 TPS movement, collision, fluids, fall damage
│       ├── interactions.hpp    # Mining, crafting (LOS), furnaces, ServerExplosion.getSeenPercent
│       ├── mobs.hpp            # 8-part Ender Dragon, Blaze, Enderman, Iron Golem, Piglin, A*
│       ├── progression.hpp     # Chests (LOS), enchanting, anvil, brewing, smithing, trading
│       ├── dimensions.hpp      # Overworld / Nether / End portals, structures & pillars
│       ├── redstone.hpp        # Wires, repeaters, pistons, comparators, hoppers, observers
│       └── worldgen.hpp        # Official MC 26.3 NoiseRouter terrain generation
├── src/
│   ├── mcsim_cuda.cu           # Mode 1 CUDA kernels & C-ABI
│   └── world/                  # Mode 2 CUDA kernels, NoiseRouter & GPU benchmark
├── python/mcsim/
│   ├── bindings.py             # Mode 1 zero-copy PyTorch CUDA / NumPy wrapper
│   └── world.py                # Mode 2 zero-copy PyTorch CUDA / NumPy wrapper
├── tests/
│   ├── test_physics.cu         # Mode 1 C++/CUDA suite (11/11)
│   ├── test_world.cu           # Mode 2 C++/CUDA suite (250/250)
│   ├── test_vanilla_parity.py  # 38-check live MC 26.3 JVM parity suite
│   ├── test_sim_to_real_proof.py # 25-check live headless GameTestServer Sim-to-Real proof
│   └── test_world_python.py    # Two-Mode Python CUDA/NumPy verification
├── tools/
│   ├── TrajectoryOracle263.java # Live headless MC 26.3 GameTestServer trajectory recorder
│   ├── ParityReference263.java  # Live 26.3.jar JVM formula & registry extractor
│   └── ...                      # MC 26.3 registry/NoiseRouter/structure tools
└── docs/
    └── PHYSICS_SPEC.md         # Full bytecode-verified Minecraft physics specification
```

---

## Roadmap

- [x] **v0.1 — Sword PvP CUDA Simulator**: Bytecode-accurate Diamond Sword + Armor physics, CPU/GPU parity, >115M env-steps/s on RTX 4060.
- [x] **v0.2 — Ultra-Fast GPU Learner ([MCGym-PPO](https://github.com/NotFabii/MCGym-PPO))**: Pure-GPU CUDA-Graphed PPO + Historical Self-Play (PFSP).
- [x] **v0.3 — Live 3D Visualizer ([MCViser](https://github.com/NotFabii/MCViser))**: Browser-based 3D WebGL visualizer with live asset streaming & acoustic foley SFX.
- [x] **v0.4 — Axe, DiaPot & ElyMace Kits**: MCTiers Axe & Shield, DiaPot, ElyMace (Wind Charge, Mace Smash, Crit-after-Smash, Attribute Swapping), and Stun Showcase.
- [x] **v0.5 — Two-Mode Full-World MC 26.3 CUDA-Port & Live `GameTestServer` Sim-to-Real Proof**: Unified Mode 1 + Mode 2 simulator with `< 0.015 mm` 500-tick trajectory parity against live headless Minecraft 26.3, exact `ServerExplosion` occlusion, 8-part Ender Dragon, bytecode-exact mob AI, legit 4.5 m + LOS rules, and `843k world-steps/s` on RTX 4060.

Contributions from the **reinforcement learning** and **Minecraft** communities are very welcome! See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT — see [LICENSE](LICENSE).
