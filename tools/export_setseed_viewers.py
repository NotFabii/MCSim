"""Generate & export clean, authentic 3D WebGL viewers of a REAL Minecraft 26.3 Set Seed
generated 100% natively on the RTX 4060 GPU by the compiled Mojang 26.3 NoiseRouter!
"""

from __future__ import annotations

import ctypes
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tools"))

from mccuda import MCCudaEnv
from jigsaw_nbt import export_stamped_viewer


def main() -> None:
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else -4530634556500121041
    ox = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    oz = int(sys.argv[3]) if len(sys.argv) > 3 else 0

    tmp = MCCudaEnv(num_envs=1)
    cfg = tmp._lib.mccuda_default_config()
    tmp.close()

    cfg.world_size_x = 128
    cfg.world_size_y = 128
    cfg.world_size_z = 128
    cfg.num_base_worlds = 1

    env = MCCudaEnv(num_envs=1, config=cfg)
    try:
        # Warmup + timed GPU Set-Seed generation (Overworld Y=16..143 + Nether Y=0..127 + End Y=0..127!)
        env.generate_set_seed(mc_seed=seed, world_id=0, origin_x=ox, origin_z=oz, ow_min_y=16)
        t0 = time.perf_counter()
        env.generate_set_seed(mc_seed=seed, world_id=0, origin_x=ox, origin_z=oz, ow_min_y=16)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        print(f"GPU MC 26.3 NoiseRouter generated ALL 3 dimensions (128x128x128 x3) for seed {seed} in {dt_ms:.1f} ms!")

        export_stamped_viewer(env, 0, 0, ROOT / "tools" / "viewer_dim0.html", f"Real MC 26.3 NoiseRouter Set Seed {seed} @ ({ox},{oz})")
        export_stamped_viewer(env, 1, 0, ROOT / "tools" / "viewer_dim1.html", f"Real MC 26.3 NoiseRouter Nether (Seed {seed})")
        export_stamped_viewer(env, 2, 0, ROOT / "tools" / "viewer_dim2.html", f"Real MC 26.3 NoiseRouter Main End Island (Seed {seed})")
    finally:
        env.close()


if __name__ == "__main__":
    main()
