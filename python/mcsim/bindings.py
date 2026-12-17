from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional

# Kit IDs (mirrors mcsim/constants.hpp)
KIT_SWORD  = 0
KIT_AXE    = 1
KIT_DIAPOT = 2
KIT_MACE   = 3

# Active Item-Use Modes
USE_NONE     = 0
USE_SHIELD   = 1
USE_BOW      = 2
USE_CROSSBOW = 3
USE_EAT      = 4

# Projectile Kinds
PROJ_NONE             = 0
PROJ_ARROW            = 1
PROJ_SPLASH_HEAL2     = 2
PROJ_SPLASH_SPEED2    = 3
PROJ_SPLASH_STRENGTH2 = 4
PROJ_WIND_CHARGE      = 5
PROJ_ENDER_PEARL      = 6

# Event flag bitmasks (mirrors mcsim/constants.hpp)
FLAG_SWUNG           = 1 << 0
FLAG_LANDED_HIT      = 1 << 1
FLAG_WAS_CRIT        = 1 << 2
FLAG_WAS_SPRINT_KB   = 1 << 3
FLAG_BLOCKED_IFRAMES = 1 << 4
FLAG_KILLED_OPPONENT = 1 << 5
FLAG_DIED            = 1 << 6
FLAG_SPECIAL_EVENT   = 1 << 7

DONE_RUNNING         = 0
DONE_TERMINATED      = 1
DONE_TRUNCATED       = 2


class SimConfig(ctypes.Structure):
    """C-ABI mirror of MCSimConfigC (Sword, Axe, and DiaPot presets)."""

    _fields_ = [
        ("arena_half_x",           ctypes.c_float),
        ("arena_half_z",           ctypes.c_float),
        ("arena_height",           ctypes.c_float),
        ("max_ticks",              ctypes.c_int32),
        ("spawn_distance_min",     ctypes.c_float),
        ("spawn_distance_max",     ctypes.c_float),
        ("spawn_yaw_noise_deg",    ctypes.c_float),
        ("auto_reset",             ctypes.c_uint8),
        ("weapon_damage",          ctypes.c_float),
        ("weapon_attack_speed",    ctypes.c_float),
        ("armor_points",           ctypes.c_float),
        ("armor_toughness",        ctypes.c_float),
        ("armor_kb_resistance",    ctypes.c_float),
        ("protection_epf",         ctypes.c_float),
        ("attack_reach",           ctypes.c_float),
        ("max_turn_deg_per_tick",  ctypes.c_float),
        ("enable_natural_regen",   ctypes.c_uint8),
        ("enable_entity_push",     ctypes.c_uint8),
        ("enable_fall_damage",     ctypes.c_uint8),
        ("randomize_attack_order", ctypes.c_uint8),
        ("initial_food_level",     ctypes.c_int32),
        ("initial_saturation",     ctypes.c_float),
        ("seed",                   ctypes.c_uint64),
        ("kit_id",                 ctypes.c_uint8),
        ("enable_shield",          ctypes.c_uint8),
        ("initial_arrows",         ctypes.c_int16),
        ("initial_heal_pots",      ctypes.c_int16),
        ("initial_speed_pots",     ctypes.c_int16),
        ("initial_strength_pots",  ctypes.c_int16),
        ("initial_food_items",     ctypes.c_int16),
        ("initial_wind_charges",   ctypes.c_int16),
        ("initial_pearls",         ctypes.c_int16),
        ("initial_totems",         ctypes.c_int16),
        ("enable_elytra",          ctypes.c_uint8),
        ("initial_wearing_elytra", ctypes.c_uint8),
        ("feather_falling_epf",    ctypes.c_float),
        ("shield_disable_ticks",   ctypes.c_int16),
        ("wind_burst_level",       ctypes.c_uint8),
        ("enable_fireworks",       ctypes.c_uint8),
        ("static_shield_dummy",    ctypes.c_uint8),
    ]

    @classmethod
    def default_sword(cls) -> "SimConfig":
        lib = load_library()
        cfg = cls()
        lib.mcsim_default_config(ctypes.byref(cfg))
        return cfg

    @classmethod
    def default_axe(cls) -> "SimConfig":
        lib = load_library()
        cfg = cls()
        lib.mcsim_axe_config(ctypes.byref(cfg))
        return cfg

    @classmethod
    def default_diapot(cls) -> "SimConfig":
        lib = load_library()
        cfg = cls()
        lib.mcsim_diapot_config(ctypes.byref(cfg))
        return cfg

    @classmethod
    def default_mace(cls) -> "SimConfig":
        lib = load_library()
        cfg = cls()
        lib.mcsim_mace_config(ctypes.byref(cfg))
        return cfg

    @classmethod
    def default_stun_showcase(cls) -> "SimConfig":
        lib = load_library()
        cfg = cls()
        lib.mcsim_stun_showcase_config(ctypes.byref(cfg))
        return cfg


class PlayerState(ctypes.Structure):
    """C-ABI mirror of MCSimPlayerStateC."""

    _fields_ = [
        ("x",               ctypes.c_float),
        ("y",               ctypes.c_float),
        ("z",               ctypes.c_float),
        ("vx",              ctypes.c_float),
        ("vy",              ctypes.c_float),
        ("vz",              ctypes.c_float),
        ("yaw",             ctypes.c_float),
        ("pitch",           ctypes.c_float),
        ("health",          ctypes.c_float),
        ("fall_distance",   ctypes.c_float),
        ("last_hurt",       ctypes.c_float),
        ("saturation",      ctypes.c_float),
        ("exhaustion",      ctypes.c_float),
        ("attack_ticker",   ctypes.c_int32),
        ("hurt_time",       ctypes.c_int32),
        ("damage_cooldown", ctypes.c_int32),
        ("no_jump_delay",   ctypes.c_int32),
        ("food_level",      ctypes.c_int32),
        ("food_tick_timer", ctypes.c_int32),
        ("on_ground",       ctypes.c_uint8),
        ("is_sprinting",    ctypes.c_uint8),
        ("is_crouching",    ctypes.c_uint8),
        ("horiz_collision", ctypes.c_uint8),
        ("selected_slot",   ctypes.c_uint8),
        ("use_kind",        ctypes.c_uint8),
        ("crossbow_loaded", ctypes.c_uint8),
        ("item_cooldown",   ctypes.c_uint8),
        ("use_ticks",       ctypes.c_int16),
        ("shield_cooldown", ctypes.c_int16),
        ("arrows",          ctypes.c_int16),
        ("heal_pots",       ctypes.c_int16),
        ("speed_pots",      ctypes.c_int16),
        ("strength_pots",   ctypes.c_int16),
        ("food_items",      ctypes.c_int16),
        ("speed_ticks",      ctypes.c_int16),
        ("strength_ticks",   ctypes.c_int16),
        ("absorption",       ctypes.c_float),
        ("ignore_fall_y",    ctypes.c_float),
        ("regen_ticks",      ctypes.c_int16),
        ("absorption_ticks", ctypes.c_int16),
        ("wind_charges",     ctypes.c_int16),
        ("pearls",           ctypes.c_int16),
        ("totems",           ctypes.c_int16),
        ("is_gliding",       ctypes.c_uint8),
        ("wearing_elytra",   ctypes.c_uint8),
        ("offhand_slot",     ctypes.c_uint8),
        ("wind_charge_cd",   ctypes.c_uint8),
        ("pearl_cd",         ctypes.c_uint8),
        ("prev_jump",        ctypes.c_uint8),
        ("firework_ticks",   ctypes.c_int16),
    ]


class ProjectileState(ctypes.Structure):
    """C-ABI mirror of MCSimProjectileC."""

    _fields_ = [
        ("x",       ctypes.c_float),
        ("y",       ctypes.c_float),
        ("z",       ctypes.c_float),
        ("vx",      ctypes.c_float),
        ("vy",      ctypes.c_float),
        ("vz",      ctypes.c_float),
        ("owner",   ctypes.c_uint8),
        ("kind",    ctypes.c_uint8),
        ("is_crit", ctypes.c_uint8),
        ("age",     ctypes.c_int16),
    ]


_LIB_CACHE: Optional[ctypes.CDLL] = None


def _find_library_path() -> Path:
    env_path = os.environ.get("MCSIM_LIB_PATH")
    if env_path:
        p = Path(env_path)
        if p.exists():
            return p

    lib_name = "mcsim_cuda.dll" if os.name == "nt" else "libmcsim_cuda.so"
    pkg_dir = Path(__file__).resolve().parent
    candidates = [
        pkg_dir / lib_name,
        pkg_dir.parent.parent / "build" / lib_name,
        pkg_dir.parent.parent / "build" / "Release" / lib_name,
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        f"Could not locate {lib_name}. Run build.ps1 (Windows) or cmake --build (Linux), "
        "or set MCSIM_LIB_PATH."
    )


def load_library() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE

    if os.name == "nt":
        for cuda_root in (
            os.environ.get("CUDA_PATH"),
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8",
        ):
            if cuda_root:
                bin_dir = Path(cuda_root) / "bin"
                if bin_dir.exists():
                    os.add_dll_directory(str(bin_dir))

    lib_path = _find_library_path()
    lib = ctypes.CDLL(str(lib_path))

    c_void_p = ctypes.c_void_p
    c_int32  = ctypes.c_int32

    lib.mcsim_obs_dim.argtypes = []
    lib.mcsim_obs_dim.restype  = c_int32

    lib.mcsim_discrete_action_dim.argtypes = []
    lib.mcsim_discrete_action_dim.restype  = c_int32

    lib.mcsim_aim_action_dim.argtypes = []
    lib.mcsim_aim_action_dim.restype  = c_int32

    lib.mcsim_max_projectiles.argtypes = []
    lib.mcsim_max_projectiles.restype  = c_int32

    lib.mcsim_default_config.argtypes = [ctypes.POINTER(SimConfig)]
    lib.mcsim_default_config.restype  = None
    lib.mcsim_axe_config.argtypes     = [ctypes.POINTER(SimConfig)]
    lib.mcsim_axe_config.restype      = None
    lib.mcsim_diapot_config.argtypes  = [ctypes.POINTER(SimConfig)]
    lib.mcsim_diapot_config.restype   = None
    lib.mcsim_mace_config.argtypes          = [ctypes.POINTER(SimConfig)]
    lib.mcsim_mace_config.restype           = None
    lib.mcsim_stun_showcase_config.argtypes = [ctypes.POINTER(SimConfig)]
    lib.mcsim_stun_showcase_config.restype  = None

    lib.mcsim_create.argtypes = [c_int32, ctypes.POINTER(SimConfig), c_int32]
    lib.mcsim_create.restype  = c_void_p

    lib.mcsim_destroy.argtypes = [c_void_p]
    lib.mcsim_destroy.restype  = None

    lib.mcsim_reset_gpu.argtypes = [c_void_p, c_void_p, c_void_p]
    lib.mcsim_reset_gpu.restype  = c_int32

    lib.mcsim_reset_host.argtypes = [c_void_p, c_void_p]
    lib.mcsim_reset_host.restype  = c_int32

    lib.mcsim_step_gpu.argtypes = [
        c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p
    ]
    lib.mcsim_step_gpu.restype = c_int32

    lib.mcsim_step_host.argtypes = [
        c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p
    ]
    lib.mcsim_step_host.restype = c_int32

    lib.mcsim_get_obs_gpu.argtypes  = [c_void_p, c_void_p]
    lib.mcsim_get_obs_gpu.restype   = c_int32
    lib.mcsim_get_obs_host.argtypes = [c_void_p, c_void_p]
    lib.mcsim_get_obs_host.restype  = c_int32

    lib.mcsim_get_states_host.argtypes = [c_void_p, ctypes.POINTER(PlayerState), c_void_p]
    lib.mcsim_get_states_host.restype  = c_int32
    lib.mcsim_set_states_host.argtypes = [c_void_p, ctypes.POINTER(PlayerState), c_void_p]
    lib.mcsim_set_states_host.restype  = c_int32

    lib.mcsim_get_projectiles_host.argtypes = [c_void_p, ctypes.POINTER(ProjectileState)]
    lib.mcsim_get_projectiles_host.restype  = c_int32

    lib.mcsim_sync.argtypes = [c_void_p]
    lib.mcsim_sync.restype  = c_int32

    lib.mcsim_set_stream.argtypes = [c_void_p, c_void_p]
    lib.mcsim_set_stream.restype  = c_int32

    _LIB_CACHE = lib
    return lib
