from __future__ import annotations

import numpy as np


def scripted_wtap_policy(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Simple vectorized scripted Diamond Sword PvP bot (aims, W-taps, times 1.9+ swings).

    Useful for sanity-checking full duel rollouts, evaluating trained policies,
    and curriculum bootstrapping.

    Args:
        obs: float32 array of shape [num_envs, 2, 44]
    Returns:
        actions_discrete: int8[num_envs, 2, 7]
        actions_aim:      float32[num_envs, 2, 2]
    """
    n_envs = obs.shape[0]
    disc = np.zeros((n_envs, 2, 7), dtype=np.int8)
    aim  = np.zeros((n_envs, 2, 2), dtype=np.float32)

    # Extract key features from egocentric obs vector
    self_cd     = obs[:, :, 13]        # 0..1 attack cooldown
    yaw_err_sin = obs[:, :, 27]
    yaw_err_cos = obs[:, :, 28]
    pitch_err   = obs[:, :, 29] * 90.0 # degrees
    aabb_dist   = obs[:, :, 38] * 3.0  # approx blocks to opponent hitbox
    aim_on_tgt  = obs[:, :, 39] > 0.5
    opp_iframes = obs[:, :, 37]        # > 0 means opponent in damage cooldown

    yaw_err_deg = np.degrees(np.arctan2(yaw_err_sin, yaw_err_cos))

    # Track opponent smoothly
    aim[:, :, 0] = np.clip(yaw_err_deg, -30.0, 30.0)
    aim[:, :, 1] = np.clip(pitch_err, -20.0, 20.0)

    # W-tap spacing: sprint forward until close, briefly release W right after swinging
    just_swung = self_cd < 0.15
    disc[:, :, 0] = np.where((aabb_dist > 2.2) & (~just_swung), 1, 0).astype(np.int8)
    disc[:, :, 3] = np.where(disc[:, :, 0] == 1, 1, 0).astype(np.int8)

    # Swing when fully charged, aimed on hitbox, and opponent not in i-frames
    should_attack = aim_on_tgt & (self_cd >= 0.92) & (opp_iframes <= 0.0)
    disc[:, :, 5] = should_attack.astype(np.int8)

    return disc, aim
