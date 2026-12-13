# Minecraft 26.4 Physics & Combat Specification (MCSim)

All equations and constants in `MCSim` were extracted directly from **Minecraft Java Edition `26.4`** (`minecraft-26.4-client.jar`) via bytecode inspection (`javap -c -p`), rather than approximated from wiki summaries.

---

## 1. Equipment & Base Attributes (Sword Kit)

| Attribute | Value | Source Class |
| :--- | :--- | :--- |
| Max Health | `20.0f` | `Attributes.MAX_HEALTH` |
| Base Movement Speed | `0.10000000149011612` (`0.1f`) | `Player.createAttributes` |
| Sprinting Speed Modifier | `+30%` (`0.30000001192092896`, `ADD_MULTIPLIED_TOTAL`) → `0.13f` | `LivingEntity.SPEED_MODIFIER_SPRINTING` |
| Sneaking Speed Multiplier | `0.3f` | `Attributes.SNEAKING_SPEED` |
| Gravity | `0.08` blocks/tick² | `Attributes.GRAVITY` |
| Jump Strength | `0.41999998688697815` (`0.42f`) | `Attributes.JUMP_STRENGTH` |
| Sprint-Jump Boost | `+0.2` horizontal in yaw direction | `LivingEntity.jumpFromGround` |
| Air Acceleration (`getFlyingSpeed`) | `0.02f` (walk) / `0.025999999f` (sprint) | `Player.getFlyingSpeed` |
| Survival Entity Reach | `3.0` blocks (`hitboxMargin = 0.0f`, `pickRadius = 0.0f`) | `Attributes.ENTITY_INTERACTION_RANGE`, `AttackRange.defaultFor` |
| Standing Hitbox / Eye Height | `0.6 × 1.8`, eye `1.62` | `Avatar.STANDING_DIMENSIONS` |
| Crouching Hitbox / Eye Height | `0.6 × 1.5`, eye `1.27` | `Avatar.POSES` |
| **Diamond Sword** Damage | `1.0 (base) + 3.0 + 3.0 = 7.0f` | `Items.DIAMOND_SWORD`, `ToolMaterial.DIAMOND` |
| **Diamond Sword** Attack Speed | `4.0 - 2.4 = 1.6` / sec → `12.5f` ticks cooldown | `Items.DIAMOND_SWORD`, `Player.getCurrentItemAttackStrengthDelay` |
| **Full Diamond Armor** | `3 + 6 + 8 + 3 = 20.0f` armor, `4 × 2.0f = 8.0f` toughness, `0.0f` KB res | `ArmorMaterials.DIAMOND` |

---

## 2. Movement Physics (20 TPS)

1. **Keyboard Input & Square Movement (`KeyboardInput.tick`, `LocalPlayer.modifyInput`)**
   - Raw impulses `(strafe, forward)` are normalized to a unit vector if `length > 1`.
   - Scaled by `0.98f` (and by `0.3f` if crouching).
   - Passed through `LocalPlayer.modifyInputSpeedForSquareMovement` (1.21.5+ / 26.4), which projects diagonal movement toward the unit square clamped at length `1.0f` (giving exact vanilla steady-state speeds: `4.317 m/s` walking, `5.612 m/s` sprinting, `4.405 m/s` diagonal walking).
2. **Velocity Clamp (`LivingEntity.aiStep`)**
   - For `Player`: if `vx² + vz² < 9e-6`, zero `(vx, vz)`. If `|vy| < 0.003`, zero `vy`.
3. **Jump (`LivingEntity.jumpFromGround`)**
   - Requires `onGround && noJumpDelay == 0`. Sets `vy = max(0.42f, vy)`, sets `noJumpDelay = 10` (resets to `0` when jump key is released).
   - If sprinting, adds `(-sin(yaw) * 0.2, 0, +cos(yaw) * 0.2)` to velocity.
   - Exact jump apex: `1.2522` blocks, airborne for `11` ticks.
4. **Acceleration, Collision, Gravity & Drag (`LivingEntity.travelInAir`)**
   - `moveRelative(accel, (xxa, 0, zza))` rotates input by player `yaw` (`DEG_TO_RAD = 0.017453292f`).
   - Collides player AABB against arena bounds (`restituteMovementAfterCollisions` zeroes velocity on collided axes).
   - Gravity: `vy -= 0.08`.
   - Drag: `vx *= blockFriction * 0.91f`, `vz *= blockFriction * 0.91f` (`0.546f` on ground, `0.91f` in air), `vy *= 0.98f`.
5. **Entity Pushing (`Entity.push`)**
   - Overlapping player AABBs apply vanilla horizontal separation impulse (`0.05f` strength scaled by inverse max-axis distance).

---

## 3. Combat Mechanics (`Player.attack`, `LivingEntity.hurtServer`, `CombatRules`)

1. **Raycast Hit Detection (`AttackRange`, `ProjectileUtil.getEntityHitResult`, `AABB.clip`)**
   - Ray from attacker eye `(x, y + eyeHeight, z)` along `Entity.calculateViewVector(pitch, yaw)` of length `3.0` blocks against target AABB (including `canBePickedFromInside() == true`).
   - Missed swings still reset `attackStrengthTicker = 0`.
2. **Attack Cooldown & Scaling**
   - `scale = clamp((attackStrengthTicker + 0.5f) / (20.0f / attackSpeed), 0.0f, 1.0f)`
   - `rawDamage = weaponDamage * (0.2f + 0.8f * scale²)`
   - `fullStrength = (scale > 0.9f)`
3. **Critical Hits (`Player.canCriticalAttack`)**
   - Requires `fullStrength && fallDistance > 0 && !onGround && !isSprinting`.
   - Multiplies `rawDamage` by `1.5f` (`7.0f → 10.5f`).
4. **Invulnerability Frames (`LivingEntity.hurtServer`)**
   - On hit, sets `damageCooldownTime = 20`, `hurtTime = 10`, `lastHurt = rawDamage`.
   - While `damageCooldownTime > 10`:
     - If `rawDamage <= lastHurt`: hit is blocked (no damage, no knockback).
     - If `rawDamage > lastHurt`: applies `(rawDamage - lastHurt)` damage, updates `lastHurt = rawDamage`, **no default knockback**.
5. **Armor & Toughness (`CombatRules.getDamageAfterAbsorb`)**
   - `f = 2.0f + toughness / 4.0f` (`= 4.0f` for Full Diamond)
   - `g = clamp(armor - rawDamage / f, armor * 0.2f, 20.0f)`
   - `finalDamage = rawDamage * (1.0f - g / 25.0f)`
   - Full Diamond Sword vs Full Diamond Armor:
     - Normal hit (`7.0f` raw) → **`1.89` HP** (`0.945` hearts)
     - Critical hit (`10.5f` raw) → **`3.2025` HP** (`1.601` hearts)
6. **Knockback & Sprint-Reset / W-Tap (`LivingEntity.dealDefaultKnockback`, `Player.causeExtraKnockback`)**
   - **Default KB** (only outside i-frames): `knockback(0.4, attacker.x - target.x, attacker.z - target.z)`:
     - Halves target horizontal velocity and subtracts `0.4` along normalized `(dx, dz)`.
     - If `target.onGround`: `target.vy = min(0.4, target.vy / 2 + 0.4)`.
   - **Extra Sprint KB** (`isSprinting && fullStrength`):
     - Calls `knockback(0.5, sin(attacker.yaw), -cos(attacker.yaw))` **in addition** to default KB!
     - Slows attacker horizontally (`vx *= 0.6`, `vz *= 0.6`) and calls `attacker.setSprinting(false)` — reproducing the exact **W-tap / S-tap** sprint-reset mechanic!
7. **Food & Natural Regeneration (`FoodData.tick`)**
   - Exhaustion (`> 4.0f` drains `1.0f` saturation or `1` food).
   - Fast regen (`food >= 20 && saturation > 0`): every `10` ticks heals `min(sat, 6) / 6` HP.
   - Slow regen (`food >= 18`): every `80` ticks heals `1.0` HP.
   - Sprinting requires `food > 6`.
