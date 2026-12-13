# Contributing to MCSim

Welcome, RLGym & Minecraft PvP RL community!

MCSim aims to be the **GPU-accelerated simulator standard for Modern Minecraft PvP** — a clean, bytecode-accurate, GPU-resident CUDA simulator that enables massive-scale self-play RL on consumer GPUs.

## Core Design Principles

1. **Vanilla Bytecode Parity First**: Every constant and equation must match official Minecraft Java Edition behavior (currently audited against `26.4`). When adding a new mechanic, cite the exact Mojang class/method in `docs/PHYSICS_SPEC.md` and add a unit test in `tests/test_physics.cu`.
2. **Zero-Copy GPU-Resident Execution**: Keep all arena state in warp-coalesced Structure-of-Arrays (`ArenaSoA`, indexed as `player * num_envs + env_id`) and avoid dynamic allocations or host-device transfers inside `step()`.
3. **Header-Only `__host__ __device__` Physics**: All core physics/combat logic lives in `include/mcsim/*.hpp` with `MCSIM_HD` so the exact same code runs on both CPU (for deterministic parity tests) and CUDA kernels.

## High-Impact Areas Looking for Contributors

- **More Modern PvP Kits**:
  - Axe + Shield (5-tick raise delay, 180° block cone, 5s Axe shield disable, Crossbow/Bow)
  - DiaPot / NethPot (Splash Healing II, Speed II, Strength II, Ender Pearls, Golden Apples, Netherite KB resistance)
  - SMP / Mace / Crystal PvP (local voxel grid, Wind Charges, End Crystals, Obsidian, Cobwebs)
- **RLGym v2 `TransitionEngine` & High-Speed GPU PPO Learner** (zero-copy PyTorch / CUDA rollout buffer)
- **Live 3D Visualizer / Minestom Spectator Bridge** ("RLViser for Minecraft")
- **Sim-to-Real Deployment** (Fabric client mod / Azalea bot / Paper NPC running ONNX policies)
- **Linux CI & Packaging** (`pip install` wheels / CMake presets)

## Running Tests Locally

Windows:
```powershell
.\build.ps1
.\build\mcsim_test_physics.exe
python tests\test_python.py
```

Linux:
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/mcsim_test_physics
python tests/test_python.py
```
