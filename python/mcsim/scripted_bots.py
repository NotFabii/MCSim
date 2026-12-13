from __future__ import annotations

import numpy as np


def scripted_wtap_policy(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized scripted Diamond Sword PvP bot (aims, W-taps, times 1.9+ swings).

    Args:
        obs: float32 array of shape [num_envs, 2, >=44]
    Returns:
        actions_discrete: int8[num_envs, 2, 8]
        actions_aim:      float32[num_envs, 2, 2]
    """
    n_envs = obs.shape[0]
    disc = np.zeros((n_envs, 2, 8), dtype=np.int8)
    disc[:, :, 7] = 0  # Slot 0: Sword
    aim = np.zeros((n_envs, 2, 2), dtype=np.float32)

    self_cd     = obs[:, :, 13]
    yaw_err_sin = obs[:, :, 27]
    yaw_err_cos = obs[:, :, 28]
    pitch_err   = obs[:, :, 29] * 90.0
    aabb_dist   = obs[:, :, 38] * 3.0
    aim_on_tgt  = obs[:, :, 39] > 0.5
    opp_iframes = obs[:, :, 37]

    yaw_err_deg = np.degrees(np.arctan2(yaw_err_sin, yaw_err_cos))
    aim[:, :, 0] = np.clip(yaw_err_deg, -30.0, 30.0)
    aim[:, :, 1] = np.clip(pitch_err, -20.0, 20.0)

    just_swung = self_cd < 0.15
    disc[:, :, 0] = np.where((aabb_dist > 2.2) & (~just_swung), 1, 0).astype(np.int8)
    disc[:, :, 3] = np.where(disc[:, :, 0] == 1, 1, 0).astype(np.int8)

    should_attack = aim_on_tgt & (self_cd >= 0.92) & (opp_iframes <= 0.0)
    disc[:, :, 5] = should_attack.astype(np.int8)
    return disc, aim


def scripted_axe_policy(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized scripted MCTiers Axe PvP bot:
    - Loads & fires Crossbow at medium/long range (> 6 blocks)
    - Swaps to Diamond Axe to disable blocking opponent shields
    - Uses Diamond Sword combos & raises Offhand Shield when recharging in close range
    """
    n_envs = obs.shape[0]
    disc = np.zeros((n_envs, 2, 8), dtype=np.int8)
    aim = np.zeros((n_envs, 2, 2), dtype=np.float32)

    self_cd     = obs[:, :, 13]
    yaw_err_sin = obs[:, :, 27]
    yaw_err_cos = obs[:, :, 28]
    pitch_err   = obs[:, :, 29] * 90.0
    aabb_dist   = obs[:, :, 38] * 3.0
    aim_on_tgt  = obs[:, :, 39] > 0.5
    opp_iframes = obs[:, :, 37]

    shield_cd   = obs[:, :, 48]
    xbow_loaded = obs[:, :, 49] > 0.5
    arrows      = obs[:, :, 50] * 6.0
    opp_block   = obs[:, :, 59] > 0.5

    yaw_err_deg = np.degrees(np.arctan2(yaw_err_sin, yaw_err_cos))
    aim[:, :, 0] = np.clip(yaw_err_deg, -30.0, 30.0)
    aim[:, :, 1] = np.clip(pitch_err, -20.0, 20.0)

    far_ranged = (aabb_dist > 7.5) & ((arrows > 0.5) | xbow_loaded)
    opp_cd = obs[:, :, 35]
    self_hp = obs[:, :, 12]
    opp_hp = obs[:, :, 34]
    cur_slot = np.round(obs[:, :, 44] * 4.0).astype(np.int8)
    need_axe = (opp_block | ((cur_slot == 1) & (self_cd < 0.92))) & (~far_ranged) & (aabb_dist < 4.5)

    # Slot selection: 2=Crossbow at range, 1=Axe vs blocking shield, else 0=Sword
    slot = np.where(far_ranged, 2, np.where(need_axe, 1, 0)).astype(np.int8)
    disc[:, :, 7] = slot

    # Move forward & sprint when closing
    disc[:, :, 0] = np.where((aabb_dist > 2.3) & (~far_ranged), 1, 0).astype(np.int8)
    disc[:, :, 3] = np.where((disc[:, :, 0] == 1) & (~far_ranged), 1, 0).astype(np.int8)

    # Use item: load/fire crossbow at range, or raise shield while recharging / lower HP
    incoming_arrow = (obs[:, :, 66] > 0.5) & (obs[:, :, 67] > 0.5) & (obs[:, :, 68] > 0.5)
    use_xbow = far_ranged & ((np.abs(yaw_err_deg) < 18.0) | (~xbow_loaded))
    want_defend = (self_cd < 0.78) | ((self_hp + 0.05 < opp_hp) & (opp_cd > 0.55))
    use_shield = (
        (~far_ranged)
        & (~need_axe)
        & (shield_cd <= 0.0)
        & (incoming_arrow | ((aabb_dist < 4.5) & want_defend))
    )
    disc[:, :, 6] = np.where(use_xbow | use_shield, 1, 0).astype(np.int8)

    # Attack when aimed, charged (or immediately with Axe to disable blocking shield!), not using item
    ready_to_hit = (self_cd >= 0.90) | (need_axe & opp_block)
    should_attack = (~far_ranged) & (disc[:, :, 6] == 0) & aim_on_tgt & ready_to_hit & (opp_iframes <= 0.0)
    disc[:, :, 5] = should_attack.astype(np.int8)
    return disc, aim


def scripted_diapot_policy(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized scripted MCTiers DiaPot PvP bot:
    - Maintains Speed II & Strength II splash buffs
    - Looks down to splash Healing II when HP <= 11
    - Uses Sharpness V Diamond Sword W-tap combos otherwise
    """
    n_envs = obs.shape[0]
    disc = np.zeros((n_envs, 2, 8), dtype=np.int8)
    aim = np.zeros((n_envs, 2, 2), dtype=np.float32)

    pitch_deg   = obs[:, :, 8] * 90.0
    self_hp     = obs[:, :, 12] * 20.0
    self_cd     = obs[:, :, 13]
    yaw_err_sin = obs[:, :, 27]
    yaw_err_cos = obs[:, :, 28]
    pitch_err   = obs[:, :, 29] * 90.0
    aabb_dist   = obs[:, :, 38] * 3.0
    aim_on_tgt  = obs[:, :, 39] > 0.5
    opp_iframes = obs[:, :, 37]

    heal_pots   = obs[:, :, 51] * 28.0
    speed_pots  = obs[:, :, 52] * 3.0
    str_pots    = obs[:, :, 53] * 3.0
    speed_rem   = obs[:, :, 54]
    str_rem     = obs[:, :, 55]

    need_heal  = (self_hp <= 11.5) & (heal_pots >= 0.5)
    need_str   = (~need_heal) & (str_rem <= 0.02) & (str_pots >= 0.5)
    need_speed = (~need_heal) & (~need_str) & (speed_rem <= 0.02) & (speed_pots >= 0.5)
    want_pot   = need_heal | need_str | need_speed

    slot = np.where(need_heal, 1, np.where(need_str, 3, np.where(need_speed, 2, 0))).astype(np.int8)
    disc[:, :, 7] = slot

    yaw_err_deg = np.degrees(np.arctan2(yaw_err_sin, yaw_err_cos))
    aim[:, :, 0] = np.clip(yaw_err_deg, -35.0, 35.0)
    # Look down (+85 deg) to splash at feet when potting; otherwise track opponent
    down_err = 85.0 - pitch_deg
    aim[:, :, 1] = np.where(want_pot, np.clip(down_err, -45.0, 45.0), np.clip(pitch_err, -25.0, 25.0))

    # Throw potion once pitched steeply downward (> 65 deg)
    disc[:, :, 6] = (want_pot & (pitch_deg > 65.0)).astype(np.int8)

    # Movement & W-tapping
    just_swung = self_cd < 0.15
    disc[:, :, 0] = np.where((aabb_dist > 2.2) & (~just_swung), 1, 0).astype(np.int8)
    disc[:, :, 3] = np.where(disc[:, :, 0] == 1, 1, 0).astype(np.int8)

    should_attack = (~want_pot) & aim_on_tgt & (self_cd >= 0.92) & (opp_iframes <= 0.0)
    disc[:, :, 5] = should_attack.astype(np.int8)
    return disc, aim
