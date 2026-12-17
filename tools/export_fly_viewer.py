"""Generate a 32x32-chunk (512x128x512) REAL Minecraft 26.3 Set-Seed world directly on the
RTX 4060 GPU via the compiled MC 26.3 NoiseRouter, and export a fast 60-FPS WebGL
First-Person Spectator Viewer with full WASD + Space/Shift + Mouse-Look controls!

Usage:
    python tools/export_fly_viewer.py [seed] [dim] [chunks_per_side]
    python tools/export_fly_viewer.py -4530634556500121041 0 32
"""

from __future__ import annotations

import base64
import ctypes
import json
import struct
import sys
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tools"))

from mccuda import MCCudaEnv
from export_viewer import BLOCK_COLORS


EXTRA_COLORS = {
    "grass_block": 0x5BA847,
    "dirt": 0x8B5A2B,
    "stone": 0x7E7E7E,
    "deepslate": 0x4B4B54,
    "bedrock": 0x222222,
    "water": 0x2D6FE6,
    "ice": 0x8CC4FF,
    "lava": 0xF05B18,
    "sand": 0xE2D7A0,
    "sandstone": 0xD2C488,
    "red_sand": 0xBA5E2B,
    "terracotta": 0x9C5E44,
    "gravel": 0x857F7E,
    "snow_block": 0xF2F7FA,
    "snow": 0xF2F7FA,
    "oak_log": 0x6B4E2E,
    "birch_log": 0xDCD6C8,
    "spruce_log": 0x3E2A19,
    "jungle_log": 0x594426,
    "acacia_log": 0x6B6258,
    "cherry_log": 0x3E262E,
    "oak_leaves": 0x3C7E2C,
    "birch_leaves": 0x588D3E,
    "spruce_leaves": 0x2B5B32,
    "jungle_leaves": 0x2F8524,
    "acacia_leaves": 0x637E30,
    "cherry_leaves": 0xF4A8C7,
    "netherrack": 0x6E2727,
    "soul_sand": 0x523E30,
    "soul_soil": 0x4A382C,
    "basalt": 0x4A4A52,
    "blackstone": 0x2A242D,
    "crimson_nylium": 0x8A282E,
    "warped_nylium": 0x287A73,
    "nether_quartz_ore": 0xC9B9A6,
    "nether_gold_ore": 0xD9A82E,
    "end_stone": 0xE0E0A8,
    "obsidian": 0x221436,
    "coal_ore": 0x2F2F2F,
    "deepslate_coal_ore": 0x222228,
    "copper_ore": 0xB86D4B,
    "deepslate_copper_ore": 0x995A3F,
    "iron_ore": 0xD2A98C,
    "deepslate_iron_ore": 0xAD8A74,
    "gold_ore": 0xF2C63D,
    "deepslate_gold_ore": 0xC9A230,
    "redstone_ore": 0xC92828,
    "deepslate_redstone_ore": 0x9E2020,
    "lapis_ore": 0x2D54C4,
    "deepslate_lapis_ore": 0x234299,
    "diamond_ore": 0x5CE6E6,
    "deepslate_diamond_ore": 0x45B5B5,
    "ancient_debris": 0x5E443A,
    "granite": 0x9A6B5A,
    "diorite": 0xBFBFBF,
    "andesite": 0x88888A,
    "tuff": 0x5B5E58,
}


def build_palette() -> tuple[dict[int, int], list[int]]:
    dump = json.loads((ROOT / "tools" / "mc263_dump.json").read_text(encoding="utf-8"))
    colors = {**BLOCK_COLORS, **EXTRA_COLORS}
    color_to_idx: dict[int, int] = {}
    palette: list[int] = []
    bid_to_pidx: dict[int, int] = {}

    def intern(col: int) -> int:
        idx = color_to_idx.get(col)
        if idx is None:
            idx = len(palette)
            palette.append(col)
            color_to_idx[col] = idx
        return idx

    for b in dump["blocks"]:
        bid = int(b["id"])
        if bid == 0:
            continue
        short = b["name"].replace("minecraft:", "")
        if short in colors:
            col = colors[short]
        elif "leaves" in short:
            col = 0x3C7E2C
        elif "log" in short or "planks" in short:
            col = 0x7A5834
        elif "ore" in short:
            col = 0xC9A286
        else:
            col = 0x808080
        bid_to_pidx[bid] = intern(col)

    return bid_to_pidx, palette


def export_fly_viewer(
    seed: int = -4530634556500121041,
    dimension: int = 0,
    chunks_per_side: int = 32,
    origin_x: int = -256,
    origin_z: int = -256,
    ow_min_y: int = 0,
    out_html: Path | None = None,
) -> Path:
    total_xz = chunks_per_side * 16
    tile_xz = 128
    tile_y = 128
    assert total_xz % tile_xz == 0, "chunks_per_side must be a multiple of 8 (e.g. 16, 24, 32)"
    tiles_n = total_xz // tile_xz

    bid_to_pidx, palette = build_palette()

    tmp = MCCudaEnv(num_envs=1)
    cfg = tmp._lib.mccuda_default_config()
    tmp.close()
    cfg.world_size_x = tile_xz
    cfg.world_size_y = tile_y
    cfg.world_size_z = tile_xz
    cfg.num_base_worlds = 1

    env = MCCudaEnv(num_envs=1, config=cfg)

    # For Nether (dim=1), slice open the top ceiling (y >= 110) so caves & lava sea are visible
    max_y = 110 if dimension == 1 else tile_y
    tiles_b64: list[dict] = []
    total_voxels = 0
    gpu_ms_total = 0.0
    spawn_y = 95

    # Generate ALL tiles first (16 tiles x 4 MB = 64 MB RAM) so we can check TRUE neighbors across tile seams!
    tile_bufs: list[list[memoryview]] = [[None for _ in range(tiles_n)] for _ in range(tiles_n)]  # type: ignore
    tile_raws: list[list[ctypes.Array]] = [[None for _ in range(tiles_n)] for _ in range(tiles_n)]  # type: ignore

    try:
        # Warmup once
        env.generate_set_seed(mc_seed=seed, world_id=0, origin_x=origin_x, origin_z=origin_z, ow_min_y=ow_min_y)

        for tz in range(tiles_n):
            for tx in range(tiles_n):
                wx0 = origin_x + tx * tile_xz
                wz0 = origin_z + tz * tile_xz
                t0 = time.perf_counter()
                env.generate_set_seed(mc_seed=seed, world_id=0, origin_x=wx0, origin_z=wz0, ow_min_y=ow_min_y)
                gpu_ms_total += (time.perf_counter() - t0) * 1000.0

                tbuf = (ctypes.c_uint16 * (tile_xz * tile_y * tile_xz))()
                rc = env._lib.mccuda_read_base_world(env._handle, 0, dimension, ctypes.byref(tbuf))
                if rc != 0:
                    raise RuntimeError(f"mccuda_read_base_world failed ({rc})")
                tile_raws[tz][tx] = tbuf
                tile_bufs[tz][tx] = memoryview(tbuf).cast("B").cast("H")
    finally:
        env.close()

    stride_y = tile_xz * tile_xz
    for tz in range(tiles_n):
        for tx in range(tiles_n):
            wx0 = origin_x + tx * tile_xz
            wz0 = origin_z + tz * tile_xz
            raw_u16 = tile_bufs[tz][tx]
            left_u16  = tile_bufs[tz][tx - 1] if tx > 0 else None
            right_u16 = tile_bufs[tz][tx + 1] if tx < tiles_n - 1 else None
            back_u16  = tile_bufs[tz - 1][tx] if tz > 0 else None
            front_u16 = tile_bufs[tz + 1][tx] if tz < tiles_n - 1 else None

            packed = bytearray()
            if wx0 <= 0 < wx0 + tile_xz and wz0 <= 0 < wz0 + tile_xz:
                cx0 = -wx0
                cz0 = -wz0
                for yy in range(max_y - 1, 0, -1):
                    if raw_u16[yy * stride_y + cz0 * tile_xz + cx0] != 0:
                        spawn_y = yy + (ow_min_y if dimension == 0 else 0) + 12
                        break

            # Emit ALL exposed voxels from y=0 (bedrock) up to max_y-1 — ZERO cave floor holes, ZERO tile-seam slits!
            for y in range(0, max_y):
                y_off = y * stride_y
                ym1 = (y - 1) * stride_y
                yp1 = (y + 1) * stride_y
                top_edge = (y == max_y - 1)
                bot_edge = (y == 0)
                for z in range(tile_xz):
                    z_off = y_off + z * tile_xz
                    for x in range(tile_xz):
                        idx = z_off + x
                        bid = raw_u16[idx]
                        if bid == 0:
                            continue
                        # Exact 6-neighbor check INCLUDING across adjacent 128x128 tile borders!
                        exposed = (
                            top_edge
                            or raw_u16[yp1 + z * tile_xz + x] == 0
                            or (not bot_edge and raw_u16[ym1 + z * tile_xz + x] == 0)
                            or (raw_u16[idx - 1] == 0 if x > 0 else (left_u16 is not None and left_u16[z_off + (tile_xz - 1)] == 0))
                            or (raw_u16[idx + 1] == 0 if x < tile_xz - 1 else (right_u16 is not None and right_u16[z_off] == 0))
                            or (raw_u16[idx - tile_xz] == 0 if z > 0 else (back_u16 is not None and back_u16[y_off + (tile_xz - 1) * tile_xz + x] == 0))
                            or (raw_u16[idx + tile_xz] == 0 if z < tile_xz - 1 else (front_u16 is not None and front_u16[y_off + x] == 0))
                        )
                        if exposed:
                            pidx = bid_to_pidx.get(bid, 0)
                            packed.append(x)
                            packed.append(y)
                            packed.append(z)
                            packed.append(pidx)

            cnt = len(packed) // 4
            total_voxels += cnt
            comp = zlib.compress(bytes(packed), level=6)
            tiles_b64.append({
                "ox": wx0,
                "oz": wz0,
                "n": cnt,
                "b64": base64.b64encode(comp).decode("ascii"),
            })
            print(f"  Tile ({tx},{tz}) @ ({wx0},{wz0}): {cnt:,} surface voxels ({len(comp)//1024} KB gz)")

    dim_names = {0: "Overworld", 1: "The Nether", 2: "The End"}
    y_base = ow_min_y if dimension == 0 else 0
    bg_hex = "0x82B4FF" if dimension == 0 else ("0x240A0A" if dimension == 1 else "0x0B0814")
    fog_hex = "0x9CC6FF" if dimension == 0 else ("0x300E0E" if dimension == 1 else "0x0B0814")

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>MC 26.3 CUDA-Port — {chunks_per_side}x{chunks_per_side} Chunks ({dim_names.get(dimension,'')})</title>
<style>
  body {{ margin:0; overflow:hidden; background:#0b1020; font-family:system-ui,sans-serif; color:#fff; user-select:none; }}
  #hud {{
    position:fixed; top:12px; left:12px; background:rgba(10,14,22,0.78);
    padding:10px 14px; border-radius:10px; font-size:13px; line-height:1.5;
    backdrop-filter:blur(6px); border:1px solid rgba(255,255,255,0.12); pointer-events:none;
  }}
  #crosshair {{
    position:fixed; left:50%; top:50%; width:14px; height:14px; margin:-7px 0 0 -7px;
    pointer-events:none; opacity:0.65;
  }}
  #crosshair::before, #crosshair::after {{ content:''; position:absolute; background:#fff; }}
  #crosshair::before {{ left:6px; top:0; width:2px; height:14px; }}
  #crosshair::after  {{ left:0; top:6px; width:14px; height:2px; }}
  #banner {{
    position:fixed; bottom:16px; left:50%; transform:translateX(-50%);
    background:rgba(10,14,22,0.85); padding:8px 16px; border-radius:999px;
    font-size:13px; border:1px solid rgba(255,255,255,0.18); cursor:pointer;
  }}
</style>
</head><body>
<div id="hud">
  <b>Minecraft 26.3 CUDA-Port — {dim_names.get(dimension,'')} ({chunks_per_side}x{chunks_per_side} Chunks = {total_xz}x{total_xz})</b><br>
  Seed: <code>{seed}</code> | GPU Gen: {gpu_ms_total:.1f} ms | {total_voxels:,} Voxel<br>
  <span id="coords">Pos: (0, {spawn_y}, 0) | Chunk (0, 0) | FPS: --</span><br>
  <small><b>WASD</b> Fliegen &bull; <b>Space/Shift</b> Hoch/Runter &bull; <b>Ctrl</b> Sprint (3x) &bull; <b>Maus-Klick</b> Mouselook (ESC frei) &bull; <b>Pfeiltasten</b> Drehen</small>
</div>
<div id="crosshair"></div>
<div id="banner">Klick ins Bild f&uuml;r Mouselook (oder direkt mit WASD + Pfeiltasten / Maus-Ziehen fliegen)</div>

<script type="importmap">{{"imports":{{"three":"https://unpkg.com/three@0.169.0/build/three.module.js"}}}}</script>
<script type="module">
import * as THREE from 'three';

const PALETTE = {json.dumps(palette)};
const TILES = {json.dumps(tiles_b64)};
const Y_BASE = {y_base};

async function inflateB64(b64) {{
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const ds = new DecompressionStream('deflate');
  const writer = ds.writable.getWriter();
  writer.write(bytes);
  writer.close();
  const resp = new Response(ds.readable);
  return new Uint8Array(await resp.arrayBuffer());
}}

const scene = new THREE.Scene();
scene.background = new THREE.Color({bg_hex});
scene.fog = new THREE.Fog({fog_hex}, 140, 420);

const camera = new THREE.PerspectiveCamera(72, innerWidth / innerHeight, 0.2, 600);
camera.position.set(0.5, {spawn_y + 15}, 0.5);
let yaw = 0.6, pitch = -0.35;

const renderer = new THREE.WebGLRenderer({{ antialias: false, powerPreference: 'high-performance' }});
renderer.setSize(innerWidth, innerHeight);
renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));
document.body.appendChild(renderer.domElement);

scene.add(new THREE.AmbientLight(0xffffff, 0.72));
const sun = new THREE.DirectionalLight(0xfff8e8, 0.88);
sun.position.set(180, 320, 110);
scene.add(sun);
const fill = new THREE.DirectionalLight(0x88b4ff, 0.28);
fill.position.set(-140, 80, -160);
scene.add(fill);

const geo = new THREE.BoxGeometry(1, 1, 1);
const mat = new THREE.MeshLambertMaterial();
const dummy = new THREE.Object3D();
const col = new THREE.Color();

// Build one frustum-culled InstancedMesh per 128x128 tile (8x8 chunks) for smooth 60 FPS!
(async () => {{
  for (const t of TILES) {{
    if (t.n === 0) continue;
    const raw = await inflateB64(t.b64);
    const mesh = new THREE.InstancedMesh(geo, mat, t.n);
    for (let i = 0; i < t.n; i++) {{
      const o = i * 4;
      dummy.position.set(t.ox + raw[o], Y_BASE + raw[o + 1], t.oz + raw[o + 2]);
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);
      col.setHex(PALETTE[raw[o + 3]] ?? 0x808080);
      mesh.setColorAt(i, col);
    }}
    mesh.instanceMatrix.needsUpdate = true;
    mesh.instanceColor.needsUpdate = true;
    mesh.boundingSphere = new THREE.Sphere(new THREE.Vector3(t.ox + 64, Y_BASE + 64, t.oz + 64), 120);
    scene.add(mesh);
  }}
}})();

// Full Minecraft Creative/Spectator Flight Controls (WASD + Space/Shift + PointerLock + Drag + Arrows)
const keys = new Set();
addEventListener('keydown', e => {{
  keys.add(e.code);
  if (['Space','ArrowUp','ArrowDown','ArrowLeft','ArrowRight'].includes(e.code)) e.preventDefault();
}});
addEventListener('keyup', e => keys.delete(e.code));

let dragging = false, lastX = 0, lastY = 0;
const banner = document.getElementById('banner');
renderer.domElement.addEventListener('click', () => {{
  if (document.pointerLockElement !== renderer.domElement) {{
    renderer.domElement.requestPointerLock?.();
  }}
}});
document.addEventListener('pointerlockchange', () => {{
  const locked = document.pointerLockElement === renderer.domElement;
  banner.style.display = locked ? 'none' : 'block';
}});
renderer.domElement.addEventListener('mousedown', e => {{ dragging = true; lastX = e.clientX; lastY = e.clientY; }});
addEventListener('mouseup', () => dragging = false);
addEventListener('mousemove', e => {{
  if (document.pointerLockElement === renderer.domElement) {{
    yaw   -= e.movementX * 0.0022;
    pitch -= e.movementY * 0.0022;
  }} else if (dragging) {{
    yaw   -= (e.clientX - lastX) * 0.004;
    pitch -= (e.clientY - lastY) * 0.004;
    lastX = e.clientX; lastY = e.clientY;
  }} else return;
  pitch = Math.max(-1.54, Math.min(1.54, pitch));
}});

let speedMult = 1.0;
addEventListener('wheel', e => {{
  speedMult = Math.max(0.25, Math.min(6.0, speedMult * (e.deltaY < 0 ? 1.15 : 0.87)));
}});

addEventListener('resize', () => {{
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
}});

const coordsEl = document.getElementById('coords');
let prev = performance.now(), frames = 0, fpsTime = prev, fps = 60;
const euler = new THREE.Euler(0, 0, 0, 'YXZ');
const fwd = new THREE.Vector3(), right = new THREE.Vector3();

(function loop(now) {{
  requestAnimationFrame(loop);
  const dt = Math.min(0.05, (now - prev) / 1000);
  prev = now;
  frames++;
  if (now - fpsTime > 400) {{
    fps = Math.round(frames * 1000 / (now - fpsTime));
    frames = 0; fpsTime = now;
  }}

  // Arrow keys camera rotation fallback
  const turn = 1.8 * dt;
  if (keys.has('ArrowLeft'))  yaw   += turn;
  if (keys.has('ArrowRight')) yaw   -= turn;
  if (keys.has('ArrowUp'))    pitch  = Math.min(1.54, pitch + turn);
  if (keys.has('ArrowDown'))  pitch  = Math.max(-1.54, pitch - turn);

  euler.set(pitch, yaw, 0, 'YXZ');
  camera.quaternion.setFromEuler(euler);

  const baseSpeed = 28.0 * speedMult * ((keys.has('ControlLeft') || keys.has('ControlRight')) ? 3.0 : 1.0);
  const step = baseSpeed * dt;
  fwd.set(0, 0, -1).applyQuaternion(camera.quaternion);
  right.set(1, 0, 0).applyQuaternion(camera.quaternion);

  if (keys.has('KeyW')) camera.position.addScaledVector(fwd, step);
  if (keys.has('KeyS')) camera.position.addScaledVector(fwd, -step);
  if (keys.has('KeyD')) camera.position.addScaledVector(right, step);
  if (keys.has('KeyA')) camera.position.addScaledVector(right, -step);
  if (keys.has('Space') || keys.has('KeyE')) camera.position.y += step;
  if (keys.has('ShiftLeft') || keys.has('ShiftRight') || keys.has('KeyQ')) camera.position.y -= step;

  const px = Math.floor(camera.position.x), py = Math.floor(camera.position.y), pz = Math.floor(camera.position.z);
  coordsEl.textContent = `Pos: (${{px}}, ${{py}}, ${{pz}}) | Chunk (${{Math.floor(px/16)}}, ${{Math.floor(pz/16)}}) | Speed: ${{(speedMult).toFixed(1)}}x | FPS: ${{fps}}`;
  renderer.render(scene, camera);
}})(performance.now());
</script></body></html>"""

    out = out_html or (ROOT / "tools" / f"viewer_fly_{chunks_per_side}x{chunks_per_side}_dim{dimension}.html")
    out.write_text(html, encoding="utf-8")
    print(f"Exported {chunks_per_side}x{chunks_per_side}-chunk WASD Fly Viewer ({total_voxels:,} voxels, GPU gen {gpu_ms_total:.1f} ms) -> {out}")
    return out


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else -4530634556500121041
    dim = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    chunks = int(sys.argv[3]) if len(sys.argv) > 3 else 32
    ox = -(chunks * 16) // 2
    oz = -(chunks * 16) // 2
    export_fly_viewer(seed=seed, dimension=dim, chunks_per_side=chunks, origin_x=ox, origin_z=oz)
