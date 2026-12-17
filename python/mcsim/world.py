"""Mode 2: Full-World Minecraft 26.3 CUDA-Port (`WorldSim` / `MCCudaEnv`).

Zero-copy PyTorch CUDA & NumPy bindings for the full 3D voxel world engine
(Overworld, Nether, The End, GPU NoiseRouter, Jigsaw structures, Stronghold,
1,286 blocks, 1,658 items, 161 entities, 4-phase Ender Dragon, fluids & redstone).
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]


REWARD_DEFAULT = 0
REWARD_WOOD_TO_IRON = 1
REWARD_NETHER_BASTION = 2
REWARD_ENDER_DRAGON = 3
REWARD_NONE = 4

WORLDGEN_NOISEROUTER = 0
WORLDGEN_FAST_LEGACY = 1

WORLD_STATS_NAMES = (
    "blocks_mined",
    "blocks_placed",
    "items_crafted",
    "items_smelted",
    "mobs_killed",
    "items_picked_up",
    "items_enchanted",
    "potions_brewed",
    "trades_completed",
    "portals_traversed",
    "piglin_barters",
    "netherite_upgrades",
    "raids_won",
    "dragon_killed",
    "damage_dealt",
    "damage_taken",
)


class WorldConfig(ctypes.Structure):
    """C-ABI configuration for MCSim Mode 2 (Full-World CUDA-Port)."""

    _fields_ = [
        ("world_size_x", ctypes.c_int32),
        ("world_size_y", ctypes.c_int32),
        ("world_size_z", ctypes.c_int32),
        ("sea_level", ctypes.c_int32),
        ("num_base_worlds", ctypes.c_int32),
        ("max_episode_ticks", ctypes.c_int32),
        ("initial_mobs", ctypes.c_int32),
        ("world_seed", ctypes.c_uint64),
        ("max_turn_deg", ctypes.c_float),
        ("enable_mob_spawning", ctypes.c_uint8),
        ("enable_hunger", ctypes.c_uint8),
        ("enable_day_cycle", ctypes.c_uint8),
        ("enable_block_ticks", ctypes.c_uint8),
        ("enable_auto_reset", ctypes.c_uint8),
        ("difficulty", ctypes.c_uint8),
        ("reward_preset", ctypes.c_uint8),
        ("worldgen_mode", ctypes.c_uint8),
    ]

    @classmethod
    def default_survival(cls) -> "WorldConfig":
        return _load_world_lib().mccuda_default_config()

    @classmethod
    def default_speedrun(cls, world_size: int = 64, max_ticks: int = 6000) -> "WorldConfig":
        cfg = _load_world_lib().mccuda_default_config()
        cfg.world_size_x = int(world_size)
        cfg.world_size_z = int(world_size)
        cfg.world_size_y = 96
        cfg.max_episode_ticks = int(max_ticks)
        cfg.enable_auto_reset = 1
        cfg.difficulty = 2
        return cfg


MCCudaConfig = WorldConfig
_LIB_CACHE: Optional[ctypes.CDLL] = None


def _load_world_lib() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    here = Path(__file__).resolve().parent
    candidates = [
        here / "mccuda.dll",
        here.parent.parent / "build" / "mccuda.dll",
        here / "libmccuda.so",
        here.parent.parent / "build" / "libmccuda.so",
    ]
    for p in candidates:
        if p.exists():
            lib = ctypes.CDLL(str(p))
            _bind_world_lib(lib)
            _LIB_CACHE = lib
            return lib
    raise FileNotFoundError(
        "mccuda.dll not found. Build MCSim World mode via `.\\build.ps1 -Mode world` (or `-Mode all`)."
    )


def _bind_world_lib(lib: ctypes.CDLL) -> None:
    c_vp = ctypes.c_void_p
    c_i32 = ctypes.c_int32
    c_i64 = ctypes.c_int64
    c_u64 = ctypes.c_uint64
    c_u16 = ctypes.c_uint16
    c_u8 = ctypes.c_uint8
    c_f32 = ctypes.c_float

    lib.mccuda_default_config.argtypes = []
    lib.mccuda_default_config.restype = WorldConfig

    lib.mccuda_create.argtypes = [c_i32, ctypes.POINTER(WorldConfig), c_i32]
    lib.mccuda_create.restype = c_vp

    lib.mccuda_destroy.argtypes = [c_vp]
    lib.mccuda_destroy.restype = None

    for fn in (
        "mccuda_obs_player_dim",
        "mccuda_obs_voxel_count",
        "mccuda_obs_entity_count",
        "mccuda_obs_entity_feat_dim",
        "mccuda_num_blocks",
        "mccuda_num_items",
        "mccuda_num_entities",
        "mccuda_num_recipes",
        "mccuda_stats_dim",
    ):
        getattr(lib, fn).argtypes = []
        getattr(lib, fn).restype = c_i32

    lib.mccuda_generate_worlds.argtypes = [c_vp, c_u64]
    lib.mccuda_generate_worlds.restype = c_i32

    lib.mccuda_reset_gpu.argtypes = [c_vp, c_u64, c_vp, c_vp, c_vp]
    lib.mccuda_reset_gpu.restype = c_i32

    lib.mccuda_reset_masked_gpu.argtypes = [c_vp, c_u64, c_vp, c_vp, c_vp, c_vp]
    lib.mccuda_reset_masked_gpu.restype = c_i32

    lib.mccuda_get_stats_gpu.argtypes = [c_vp, c_vp]
    lib.mccuda_get_stats_gpu.restype = c_i32

    lib.mccuda_get_stats_host.argtypes = [c_vp, c_vp]
    lib.mccuda_get_stats_host.restype = c_i32

    lib.mccuda_get_craft_mask_gpu.argtypes = [c_vp, c_vp, c_i32, c_vp]
    lib.mccuda_get_craft_mask_gpu.restype = c_i32

    lib.mccuda_step_gpu.argtypes = [c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp]
    lib.mccuda_step_gpu.restype = c_i32

    lib.mccuda_reset_host.argtypes = [c_vp, c_u64, c_vp, c_vp, c_vp]
    lib.mccuda_reset_host.restype = c_i32

    lib.mccuda_step_host.argtypes = [c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp]
    lib.mccuda_step_host.restype = c_i32

    lib.mccuda_give_item.argtypes = [c_vp, c_i32, c_u16, c_u8]
    lib.mccuda_give_item.restype = c_i32

    lib.mccuda_spawn_mob.argtypes = [c_vp, c_i32, c_u16, c_f32, c_f32, c_f32]
    lib.mccuda_spawn_mob.restype = c_i32

    lib.mccuda_set_player_pos.argtypes = [c_vp, c_i32, c_u8, c_f32, c_f32, c_f32]
    lib.mccuda_set_player_pos.restype = c_i32

    lib.mccuda_load_base_world.argtypes = [c_vp, c_i32, c_u8, c_vp, c_vp]
    lib.mccuda_load_base_world.restype = c_i32

    lib.mccuda_read_base_world.argtypes = [c_vp, c_i32, c_u8, c_vp]
    lib.mccuda_read_base_world.restype = c_i32

    lib.mccuda_read_base_meta.argtypes = [c_vp, c_i32, c_u8, c_vp]
    lib.mccuda_read_base_meta.restype = c_i32

    lib.mccuda_generate_set_seed.argtypes = [c_vp, c_i32, c_i64, c_i32, c_i32, c_i32]
    lib.mccuda_generate_set_seed.restype = c_i32

    lib.mccuda_verify_noiserouter_gpu.argtypes = [c_vp, c_vp]
    lib.mccuda_verify_noiserouter_gpu.restype = c_i32

    lib.mccuda_sync.argtypes = [c_vp]
    lib.mccuda_sync.restype = c_i32

    if hasattr(lib, "mccuda_set_cuda_stream"):
        lib.mccuda_set_cuda_stream.argtypes = [c_vp, c_vp]
        lib.mccuda_set_cuda_stream.restype = c_i32

    if hasattr(lib, "mccuda_stream_stats"):
        lib.mccuda_stream_stats.argtypes = [c_vp, c_vp, c_vp, c_vp]
        lib.mccuda_stream_stats.restype = c_i32

    if hasattr(lib, "mccuda_get_block_host"):
        lib.mccuda_get_block_host.argtypes = [c_vp, c_i32, c_i32, c_i32, c_i32, c_vp]
        lib.mccuda_get_block_host.restype = c_i32

    if hasattr(lib, "mccuda_set_block_host"):
        lib.mccuda_set_block_host.argtypes = [c_vp, c_i32, c_i32, c_i32, c_i32, c_u16, c_u8]
        lib.mccuda_set_block_host.restype = c_i32


@dataclass
class WorldStepResult:
    player_obs: object
    voxel_obs: Optional[object]
    entity_obs: Optional[object]
    rewards: object
    dones: object


class WorldSim:
    """Vectorized GPU-resident Full-World Minecraft 26.3 simulator (MCSim Mode 2)."""

    def __init__(
        self,
        num_envs: int = 512,
        config: Optional[WorldConfig] = None,
        device_id: int = 0,
    ) -> None:
        self._lib = _load_world_lib()
        self.num_envs = int(num_envs)
        self.device_id = int(device_id)
        self.config = config if config is not None else self._lib.mccuda_default_config()

        self.player_obs_dim = self._lib.mccuda_obs_player_dim()
        self.voxel_count = self._lib.mccuda_obs_voxel_count()
        self.entity_count = self._lib.mccuda_obs_entity_count()
        self.entity_feat_dim = self._lib.mccuda_obs_entity_feat_dim()
        self.num_blocks = self._lib.mccuda_num_blocks()
        self.num_items = self._lib.mccuda_num_items()
        self.num_entities = self._lib.mccuda_num_entities()
        self.num_recipes = self._lib.mccuda_num_recipes()
        self.stats_dim = self._lib.mccuda_stats_dim()

        self._handle = self._lib.mccuda_create(
            self.num_envs, ctypes.byref(self.config), self.device_id
        )
        if not self._handle:
            raise RuntimeError(f"mccuda_create failed (num_envs={num_envs}, device={device_id})")

        self._torch_bufs = None
        self._shared_stream = False

    def set_cuda_stream(self, stream_ptr: int) -> None:
        """Bind WorldSim kernels to an external CUDA stream (e.g. PyTorch's active stream) for zero-sync stepping."""
        if not hasattr(self._lib, "mccuda_set_cuda_stream"):
            return
        rc = self._lib.mccuda_set_cuda_stream(self._handle, ctypes.c_void_p(int(stream_ptr)))
        if rc != 0:
            raise RuntimeError(f"mccuda_set_cuda_stream failed ({rc})")
        self._shared_stream = bool(stream_ptr)

    def sync(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.mccuda_sync(self._handle)

    def give_item(self, env_id: int, item_id: int, count: int = 1) -> None:
        rc = self._lib.mccuda_give_item(self._handle, int(env_id), int(item_id), int(count))
        if rc != 0:
            raise RuntimeError(f"mccuda_give_item failed ({rc})")

    def spawn_mob(self, env_id: int, entity_type: int, x: float, y: float, z: float) -> None:
        rc = self._lib.mccuda_spawn_mob(self._handle, int(env_id), int(entity_type), float(x), float(y), float(z))
        if rc != 0:
            raise RuntimeError(f"mccuda_spawn_mob failed ({rc})")

    def set_player_pos(self, env_id: int, dimension: int, x: float, y: float, z: float) -> None:
        rc = self._lib.mccuda_set_player_pos(self._handle, int(env_id), int(dimension), float(x), float(y), float(z))
        if rc != 0:
            raise RuntimeError(f"mccuda_set_player_pos failed ({rc})")

    def stream_stats(self) -> dict:
        """Return GPU Chunk Streaming stats: loaded_chunks, max_chunks, total_generated."""
        loaded = ctypes.c_int32(0)
        max_c = ctypes.c_int32(0)
        total = ctypes.c_int64(0)
        rc = self._lib.mccuda_stream_stats(
            self._handle, ctypes.byref(loaded), ctypes.byref(max_c), ctypes.byref(total)
        )
        if rc != 0:
            raise RuntimeError(f"mccuda_stream_stats failed ({rc})")
        return {
            "loaded_chunks": int(loaded.value),
            "max_chunks": int(max_c.value),
            "total_generated": int(total.value),
        }

    def get_block(self, env_id: int, x: int, y: int, z: int) -> int:
        """Read live Copy-on-Write block ID at global (x, y, z) (base pool + streamed chunks + per-env deltas)."""
        out = ctypes.c_uint16(0)
        rc = self._lib.mccuda_get_block_host(
            self._handle, int(env_id), int(x), int(y), int(z), ctypes.byref(out)
        )
        if rc != 0:
            raise RuntimeError(f"mccuda_get_block_host failed ({rc})")
        return int(out.value)

    def set_block(self, env_id: int, x: int, y: int, z: int, block_id: int, meta: int = 0) -> None:
        """Write a Copy-on-Write block delta at global (x, y, z) for `env_id`."""
        rc = self._lib.mccuda_set_block_host(
            self._handle, int(env_id), int(x), int(y), int(z), int(block_id), int(meta)
        )
        if rc != 0:
            raise RuntimeError(f"mccuda_set_block_host failed ({rc})")

    def generate_set_seed(
        self,
        mc_seed: int,
        world_id: int = 0,
        origin_x: int = 0,
        origin_z: int = 0,
        ow_min_y: int = 16,
    ) -> None:
        """Generate exact MC 26.3 NoiseRouter terrain (Overworld+Nether+End) for `mc_seed` natively on GPU."""
        rc = self._lib.mccuda_generate_set_seed(
            self._handle, int(world_id), int(mc_seed), int(origin_x), int(origin_z), int(ow_min_y)
        )
        if rc != 0:
            raise RuntimeError(f"mccuda_generate_set_seed failed ({rc})")

    def read_base_world_numpy(self, world_id: int = 0, dimension: int = 0) -> np.ndarray:
        """Read GPU base world block IDs as `uint16[Y, Z, X]`."""
        sy, sz, sx = int(self.config.world_size_y), int(self.config.world_size_z), int(self.config.world_size_x)
        out = np.empty((sy, sz, sx), dtype=np.uint16)
        rc = self._lib.mccuda_read_base_world(self._handle, int(world_id), int(dimension), out.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"mccuda_read_base_world failed ({rc})")
        return out

    def read_base_meta_numpy(self, world_id: int = 0, dimension: int = 0) -> np.ndarray:
        """Read GPU base world metadata bytes as `uint8[Y, Z, X]`."""
        sy, sz, sx = int(self.config.world_size_y), int(self.config.world_size_z), int(self.config.world_size_x)
        out = np.empty((sy, sz, sx), dtype=np.uint8)
        rc = self._lib.mccuda_read_base_meta(self._handle, int(world_id), int(dimension), out.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"mccuda_read_base_meta failed ({rc})")
        return out

    def load_base_world_numpy(
        self,
        world_id: int,
        dimension: int,
        blocks: np.ndarray,
        meta: Optional[np.ndarray] = None,
    ) -> None:
        """Upload host `uint16[Y, Z, X]` blocks (+ optional `uint8[Y, Z, X]` meta) to GPU & recompute heightmap."""
        b = np.ascontiguousarray(blocks, dtype=np.uint16)
        m = np.ascontiguousarray(meta, dtype=np.uint8) if meta is not None else None
        rc = self._lib.mccuda_load_base_world(
            self._handle,
            int(world_id),
            int(dimension),
            b.ctypes.data,
            m.ctypes.data if m is not None else 0,
        )
        if rc != 0:
            raise RuntimeError(f"mccuda_load_base_world failed ({rc})")

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.mccuda_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "WorldSim":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def reset_numpy(self, seed: int = 263, include_voxels: bool = True) -> WorldStepResult:
        pobs = np.empty((self.num_envs, self.player_obs_dim), dtype=np.float32)
        vobs = np.empty((self.num_envs, 9, 11, 11), dtype=np.int16) if include_voxels else None
        eobs = np.empty((self.num_envs, self.entity_count, self.entity_feat_dim), dtype=np.float32)
        rc = self._lib.mccuda_reset_host(
            self._handle,
            int(seed),
            pobs.ctypes.data,
            vobs.ctypes.data if vobs is not None else 0,
            eobs.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"mccuda_reset_host failed ({rc})")
        return WorldStepResult(pobs, vobs, eobs, np.zeros(self.num_envs, np.float32), np.zeros(self.num_envs, np.uint8))

    def step_numpy(
        self,
        act_disc: np.ndarray,
        act_aim: np.ndarray,
        include_voxels: bool = True,
    ) -> WorldStepResult:
        ad = np.ascontiguousarray(act_disc, dtype=np.int16)
        aa = np.ascontiguousarray(act_aim, dtype=np.float32)
        pobs = np.empty((self.num_envs, self.player_obs_dim), dtype=np.float32)
        vobs = np.empty((self.num_envs, 9, 11, 11), dtype=np.int16) if include_voxels else None
        eobs = np.empty((self.num_envs, self.entity_count, self.entity_feat_dim), dtype=np.float32)
        rew = np.empty(self.num_envs, dtype=np.float32)
        done = np.empty(self.num_envs, dtype=np.uint8)
        rc = self._lib.mccuda_step_host(
            self._handle,
            ad.ctypes.data,
            aa.ctypes.data,
            pobs.ctypes.data,
            vobs.ctypes.data if vobs is not None else 0,
            eobs.ctypes.data,
            rew.ctypes.data,
            done.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"mccuda_step_host failed ({rc})")
        return WorldStepResult(pobs, vobs, eobs, rew, done)

    def _ensure_torch_buffers(self):
        if self._torch_bufs is None:
            import torch
            dev = f"cuda:{self.device_id}"
            self._torch_bufs = {
                "player_obs": torch.empty((self.num_envs, self.player_obs_dim), dtype=torch.float32, device=dev),
                "voxel_obs":  torch.empty((self.num_envs, 9, 11, 11), dtype=torch.int16, device=dev),
                "entity_obs": torch.empty((self.num_envs, self.entity_count, self.entity_feat_dim), dtype=torch.float32, device=dev),
                "rewards":    torch.empty((self.num_envs,), dtype=torch.float32, device=dev),
                "dones":      torch.empty((self.num_envs,), dtype=torch.uint8, device=dev),
                "stats":      torch.empty((self.num_envs, self.stats_dim), dtype=torch.float32, device=dev),
            }
        return self._torch_bufs

    def reset_torch(
        self,
        seed: int = 263,
        include_voxels: bool = True,
        mask=None,
        sync: Optional[bool] = None,
    ) -> WorldStepResult:
        bufs = self._ensure_torch_buffers()
        if mask is not None:
            import torch
            m = mask.to(dtype=torch.uint8, device=bufs["dones"].device).contiguous()
            rc = self._lib.mccuda_reset_masked_gpu(
                self._handle,
                int(seed),
                m.data_ptr(),
                bufs["player_obs"].data_ptr(),
                bufs["voxel_obs"].data_ptr() if include_voxels else 0,
                bufs["entity_obs"].data_ptr(),
            )
        else:
            rc = self._lib.mccuda_reset_gpu(
                self._handle,
                int(seed),
                bufs["player_obs"].data_ptr(),
                bufs["voxel_obs"].data_ptr() if include_voxels else 0,
                bufs["entity_obs"].data_ptr(),
            )
        if rc != 0:
            raise RuntimeError(f"mccuda_reset_gpu failed ({rc})")
        do_sync = (not self._shared_stream) if sync is None else bool(sync)
        if do_sync:
            self._lib.mccuda_sync(self._handle)
        return WorldStepResult(
            bufs["player_obs"],
            bufs["voxel_obs"] if include_voxels else None,
            bufs["entity_obs"],
            bufs["rewards"],
            bufs["dones"],
        )

    def get_stats_torch(self, sync: Optional[bool] = None):
        """Return zero-copy CUDA tensor `float32[num_envs, 16]` of per-env episode telemetry."""
        bufs = self._ensure_torch_buffers()
        rc = self._lib.mccuda_get_stats_gpu(self._handle, bufs["stats"].data_ptr())
        if rc != 0:
            raise RuntimeError(f"mccuda_get_stats_gpu failed ({rc})")
        do_sync = (not self._shared_stream) if sync is None else bool(sync)
        if do_sync:
            self._lib.mccuda_sync(self._handle)
        return bufs["stats"]

    def get_stats_numpy(self) -> np.ndarray:
        out = np.empty((self.num_envs, self.stats_dim), dtype=np.float32)
        rc = self._lib.mccuda_get_stats_host(self._handle, out.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"mccuda_get_stats_host failed ({rc})")
        return out

    def get_craft_mask_torch(self, recipe_ids, out=None, sync: Optional[bool] = None):
        """Compute zero-copy CUDA craftability mask `uint8[num_envs, K]` for `int16[K]` recipe IDs."""
        import torch
        dev = f"cuda:{self.device_id}"
        rids = recipe_ids.to(dtype=torch.int16, device=dev).contiguous()
        k = int(rids.numel())
        if out is None:
            out = torch.empty((self.num_envs, k), dtype=torch.uint8, device=dev)
        rc = self._lib.mccuda_get_craft_mask_gpu(
            self._handle, rids.data_ptr(), k, out.data_ptr()
        )
        if rc != 0:
            raise RuntimeError(f"mccuda_get_craft_mask_gpu failed ({rc})")
        do_sync = (not self._shared_stream) if sync is None else bool(sync)
        if do_sync:
            self._lib.mccuda_sync(self._handle)
        return out

    def step_torch(
        self,
        act_disc,
        act_aim,
        include_voxels: bool = True,
        sync: Optional[bool] = None,
    ) -> WorldStepResult:
        bufs = self._ensure_torch_buffers()
        rc = self._lib.mccuda_step_gpu(
            self._handle,
            act_disc.data_ptr(),
            act_aim.data_ptr(),
            bufs["player_obs"].data_ptr(),
            bufs["voxel_obs"].data_ptr() if include_voxels else 0,
            bufs["entity_obs"].data_ptr(),
            bufs["rewards"].data_ptr(),
            bufs["dones"].data_ptr(),
        )
        if rc != 0:
            raise RuntimeError(f"mccuda_step_gpu failed ({rc})")
        do_sync = (not self._shared_stream) if sync is None else bool(sync)
        if do_sync:
            self._lib.mccuda_sync(self._handle)
        return WorldStepResult(
            bufs["player_obs"],
            bufs["voxel_obs"] if include_voxels else None,
            bufs["entity_obs"],
            bufs["rewards"],
            bufs["dones"],
        )


MCCudaEnv = WorldSim
