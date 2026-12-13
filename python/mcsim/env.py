from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

from .bindings import PlayerState, ProjectileState, SimConfig, load_library


@dataclass
class StepOutput:
    """Outputs emitted by a single vectorized simulation tick."""

    obs: Any           # [num_envs, 2, 44] float32 (torch.Tensor on CUDA or np.ndarray)
    damage_dealt: Any  # [num_envs, 2] float32
    damage_taken: Any  # [num_envs, 2] float32
    hit_flags: Any     # [num_envs, 2] uint8 bitmask
    dones: Any         # [num_envs] uint8 (0=running, 1=terminated, 2=truncated)


class MCSim:
    """GPU-resident vectorized Minecraft 26.4 Sword PvP simulator.

    Supports both:
      - Zero-copy CUDA stepping directly on PyTorch GPU tensors (`step_torch`, `reset_torch`)
      - Convenience NumPy host stepping (`step_numpy`, `reset_numpy`)
    """

    def __init__(
        self,
        num_envs: int,
        config: Optional[SimConfig] = None,
        device_id: int = 0,
    ) -> None:
        self._lib = load_library()
        self.num_envs = int(num_envs)
        self.device_id = int(device_id)
        self.config = config if config is not None else SimConfig.default_sword()

        self.obs_dim = int(self._lib.mcsim_obs_dim())
        self.discrete_action_dim = int(self._lib.mcsim_discrete_action_dim())
        self.aim_action_dim = int(self._lib.mcsim_aim_action_dim())
        self.max_projectiles = int(self._lib.mcsim_max_projectiles())

        self._handle = self._lib.mcsim_create(
            self.num_envs, ctypes.byref(self.config), self.device_id
        )
        if not self._handle:
            raise RuntimeError(f"Failed to create MCSimHandle (num_envs={num_envs}, device={device_id})")

        # Lazily allocated zero-copy PyTorch CUDA buffers
        self._torch_bufs: Optional[Dict[str, Any]] = None

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.mcsim_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "MCSim":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Zero-copy PyTorch CUDA API (all tensors remain in GPU memory)
    # ------------------------------------------------------------------
    def _ensure_torch_buffers(self) -> Dict[str, Any]:
        if self._torch_bufs is not None:
            return self._torch_bufs
        import torch

        dev = torch.device(f"cuda:{self.device_id}")
        self._torch_bufs = {
            "obs":       torch.empty((self.num_envs, 2, self.obs_dim), dtype=torch.float32, device=dev),
            "dmg_dealt": torch.empty((self.num_envs, 2), dtype=torch.float32, device=dev),
            "dmg_taken": torch.empty((self.num_envs, 2), dtype=torch.float32, device=dev),
            "hit_flags": torch.empty((self.num_envs, 2), dtype=torch.uint8, device=dev),
            "dones":     torch.empty((self.num_envs,), dtype=torch.uint8, device=dev),
        }
        return self._torch_bufs

    def reset_torch(self, mask: Optional[Any] = None) -> Any:
        """Reset all (or masked) arenas directly on GPU and return obs tensor [N, 2, 44]."""
        bufs = self._ensure_torch_buffers()
        mask_ptr = 0
        if mask is not None:
            assert mask.is_cuda and mask.is_contiguous()
            mask_ptr = mask.data_ptr()
        rc = self._lib.mcsim_reset_gpu(self._handle, mask_ptr, bufs["obs"].data_ptr())
        if rc != 0:
            raise RuntimeError(f"mcsim_reset_gpu failed with code {rc}")
        return bufs["obs"]

    def step_torch(self, actions_discrete: Any, actions_aim: Any) -> StepOutput:
        """Step all arenas directly on GPU with zero CPU-GPU transfers.

        Args:
            actions_discrete: CUDA int8 tensor [num_envs, 2, 7]
            actions_aim:      CUDA float32 tensor [num_envs, 2, 2]
        """
        assert actions_discrete.is_cuda and actions_discrete.is_contiguous()
        assert actions_aim.is_cuda and actions_aim.is_contiguous()
        bufs = self._ensure_torch_buffers()
        rc = self._lib.mcsim_step_gpu(
            self._handle,
            actions_discrete.data_ptr(),
            actions_aim.data_ptr(),
            bufs["obs"].data_ptr(),
            bufs["dmg_dealt"].data_ptr(),
            bufs["dmg_taken"].data_ptr(),
            bufs["hit_flags"].data_ptr(),
            bufs["dones"].data_ptr(),
        )
        if rc != 0:
            raise RuntimeError(f"mcsim_step_gpu failed with code {rc}")
        return StepOutput(
            obs=bufs["obs"],
            damage_dealt=bufs["dmg_dealt"],
            damage_taken=bufs["dmg_taken"],
            hit_flags=bufs["hit_flags"],
            dones=bufs["dones"],
        )

    def sync(self) -> None:
        self._lib.mcsim_sync(self._handle)

    def set_cuda_stream(self, stream_ptr: int) -> None:
        """Execute MCSim kernels on an external CUDA stream (e.g. torch.cuda.current_stream().cuda_stream)."""
        rc = self._lib.mcsim_set_stream(self._handle, int(stream_ptr))
        if rc != 0:
            raise RuntimeError(f"mcsim_set_stream failed with code {rc}")

    # ------------------------------------------------------------------
    # Host NumPy API (convenience for testing, scripted bots, debugging)
    # ------------------------------------------------------------------
    def reset_numpy(self) -> np.ndarray:
        obs = np.empty((self.num_envs, 2, self.obs_dim), dtype=np.float32)
        rc = self._lib.mcsim_reset_host(self._handle, obs.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"mcsim_reset_host failed with code {rc}")
        return obs

    def step_numpy(
        self, actions_discrete: np.ndarray, actions_aim: np.ndarray
    ) -> StepOutput:
        disc = np.ascontiguousarray(actions_discrete, dtype=np.int8)
        aim  = np.ascontiguousarray(actions_aim, dtype=np.float32)
        assert disc.shape == (self.num_envs, 2, self.discrete_action_dim)
        assert aim.shape  == (self.num_envs, 2, self.aim_action_dim)

        obs       = np.empty((self.num_envs, 2, self.obs_dim), dtype=np.float32)
        dmg_dealt = np.empty((self.num_envs, 2), dtype=np.float32)
        dmg_taken = np.empty((self.num_envs, 2), dtype=np.float32)
        hit_flags = np.empty((self.num_envs, 2), dtype=np.uint8)
        dones     = np.empty((self.num_envs,), dtype=np.uint8)

        rc = self._lib.mcsim_step_host(
            self._handle,
            disc.ctypes.data,
            aim.ctypes.data,
            obs.ctypes.data,
            dmg_dealt.ctypes.data,
            dmg_taken.ctypes.data,
            hit_flags.ctypes.data,
            dones.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"mcsim_step_host failed with code {rc}")
        return StepOutput(obs, dmg_dealt, dmg_taken, hit_flags, dones)

    # ------------------------------------------------------------------
    # State Inspection & Mutation (for RLGym-style StateMutators / Viewers)
    # ------------------------------------------------------------------
    def get_states(self) -> Tuple[Any, np.ndarray]:
        arr_type = PlayerState * (self.num_envs * 2)
        states = arr_type()
        ticks = np.empty((self.num_envs,), dtype=np.int32)
        rc = self._lib.mcsim_get_states_host(self._handle, states, ticks.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"mcsim_get_states_host failed with code {rc}")
        return states, ticks

    def set_states(self, states: Any, ticks: Optional[np.ndarray] = None) -> None:
        ticks_ptr = 0
        if ticks is not None:
            t_arr = np.ascontiguousarray(ticks, dtype=np.int32)
            ticks_ptr = t_arr.ctypes.data
        rc = self._lib.mcsim_set_states_host(self._handle, states, ticks_ptr)
        if rc != 0:
            raise RuntimeError(f"mcsim_set_states_host failed with code {rc}")

    def get_projectiles(self) -> Any:
        arr_type = ProjectileState * (self.num_envs * self.max_projectiles)
        projs = arr_type()
        rc = self._lib.mcsim_get_projectiles_host(self._handle, projs)
        if rc != 0:
            raise RuntimeError(f"mcsim_get_projectiles_host failed with code {rc}")
        return projs
