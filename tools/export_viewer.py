"""Export a live GPU-generated Minecraft 26.3 CUDA world (Overworld, Nether, or End)
into a standalone interactive 3D Three.js HTML viewer (tools/viewer_world.html).
"""

from __future__ import annotations

import ctypes
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
from mccuda import MCCudaEnv


BLOCK_COLORS = {
    "grass_block": 0x559E42,
    "dirt": 0x8B5A2B,
    "stone": 0x7F7F7F,
    "deepslate": 0x4A4A52,
    "cobblestone": 0x6E6E6E,
    "bedrock": 0x222222,
    "water": 0x2F6FE0,
    "lava": 0xE85A19,
    "sand": 0xDFD39E,
    "sandstone": 0xD2C488,
    "red_sand": 0xB85B2A,
    "gravel": 0x857F7E,
    "oak_log": 0x6B4E2E,
    "birch_log": 0xD8D2C5,
    "spruce_log": 0x3D2918,
    "oak_leaves": 0x3A7A2A,
    "birch_leaves": 0x558A3C,
    "spruce_leaves": 0x2A5730,
    "cherry_leaves": 0xF2A6C4,
    "oak_planks": 0xB08952,
    "obsidian": 0x241538,
    "netherrack": 0x6E2727,
    "nether_bricks": 0x38191D,
    "soul_sand": 0x523E30,
    "glowstone": 0xF5D76E,
    "end_stone": 0xDEDEA4,
    "diamond_ore": 0x5CE6E6,
    "iron_ore": 0xD8AF93,
    "coal_ore": 0x333333,
    "gold_block": 0xF7D131,
    "chest": 0xA87028,
    "crafting_table": 0x9C6834,
    "furnace": 0x666666,
    "snow_block": 0xF2F7FA,
    "snow": 0xF2F7FA,
}


def export_html(dimension: int = 0, world_id: int = 0, out_html: Path | None = None) -> Path:
    dump = json.loads((ROOT / "tools" / "mc263_dump.json").read_text(encoding="utf-8"))
    id_to_color = {}
    for b in dump["blocks"]:
        short = b["name"].replace("minecraft:", "")
        if short in BLOCK_COLORS:
            id_to_color[b["id"]] = BLOCK_COLORS[short]
        elif "ore" in short:
            id_to_color[b["id"]] = 0xD0A060
        elif "leaves" in short:
            id_to_color[b["id"]] = 0x3F8230
        elif "log" in short or "planks" in short:
            id_to_color[b["id"]] = 0x8F673B
        elif b["solid"]:
            id_to_color[b["id"]] = 0x8A8A8A

    env = MCCudaEnv(num_envs=1)
    sx, sy, sz = env.config.world_size_x, env.config.world_size_y, env.config.world_size_z
    buf = (ctypes.c_uint16 * (sx * sy * sz))()
    rc = env._lib.mccuda_read_base_world(env._handle, world_id, dimension, ctypes.byref(buf))
    env.close()
    if rc != 0:
        raise RuntimeError(f"mccuda_read_base_world failed ({rc})")

    # Surface-cull voxels (only emit exposed blocks for smooth 60 FPS WebGL)
    def at(x, y, z):
        if x < 0 or x >= sx or y < 0 or y >= sy or z < 0 or z >= sz:
            return 0
        return buf[(y * sz + z) * sx + x]

    voxels = []
    for y in range(sy):
        for z in range(sz):
            for x in range(sx):
                bid = at(x, y, z)
                if bid == 0:
                    continue
                if (at(x + 1, y, z) == 0 or at(x - 1, y, z) == 0 or
                    at(x, y + 1, z) == 0 or at(x, y - 1, z) == 0 or
                    at(x, y, z + 1) == 0 or at(x, y, z - 1) == 0):
                    voxels.append([x, y, z, id_to_color.get(bid, 0x888888)])

    dim_names = {0: "Overworld", 1: "The Nether", 2: "The End"}
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Minecraft 26.3 CUDA-Port — {dim_names.get(dimension, 'World')}</title>
<style>body{{margin:0;overflow:hidden;background:#101522;font-family:sans-serif;color:#eee}}
#hud{{position:fixed;top:12px;left:12px;background:rgba(0,0,0,.6);padding:10px 14px;border-radius:8px;font-size:13px}}</style>
</head><body>
<div id="hud"><b>Minecraft 26.3 CUDA-Port ({dim_names.get(dimension, '')})</b><br>
World {sx}x{sy}x{sz} — {len(voxels):,} exposed voxels | Drag to orbit, scroll to zoom</div>
<script type="importmap">{{"imports":{{"three":"https://unpkg.com/three@0.169.0/build/three.module.js","three/addons/":"https://unpkg.com/three@0.169.0/examples/jsm/"}}}}</script>
<script type="module">
import * as THREE from 'three';
import {{ OrbitControls }} from 'three/addons/controls/OrbitControls.js';
const data = {json.dumps(voxels)};
const scene = new THREE.Scene();
scene.background = new THREE.Color({ '0x78A7FF' if dimension == 0 else ('0x2B0C0C' if dimension == 1 else '0x0B0814') });
const camera = new THREE.PerspectiveCamera(55, innerWidth/innerHeight, 0.5, 500);
camera.position.set({sx*1.1}, {sy*0.95}, {sz*1.1});
const renderer = new THREE.WebGLRenderer({{antialias:true}});
renderer.setSize(innerWidth, innerHeight);
document.body.appendChild(renderer.domElement);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set({sx/2}, {sy*0.48}, {sz/2});
controls.update();
scene.add(new THREE.AmbientLight(0xffffff, 0.65));
const sun = new THREE.DirectionalLight(0xffffff, 0.9);
sun.position.set(60, 120, 40);
scene.add(sun);
const geo = new THREE.BoxGeometry(1, 1, 1);
const mat = new THREE.MeshLambertMaterial();
const mesh = new THREE.InstancedMesh(geo, mat, data.length);
const dummy = new THREE.Object3D();
const color = new THREE.Color();
for (let i = 0; i < data.length; i++) {{
  dummy.position.set(data[i][0], data[i][1], data[i][2]);
  dummy.updateMatrix();
  mesh.setMatrixAt(i, dummy.matrix);
  color.setHex(data[i][3]);
  mesh.setColorAt(i, color);
}}
scene.add(mesh);
addEventListener('resize', () => {{ camera.aspect=innerWidth/innerHeight; camera.updateProjectionMatrix(); renderer.setSize(innerWidth, innerHeight); }});
(function loop() {{ requestAnimationFrame(loop); controls.update(); renderer.render(scene, camera); }})();
</script></body></html>"""

    out = out_html or (ROOT / "tools" / f"viewer_dim{dimension}.html")
    out.write_text(html, encoding="utf-8")
    print(f"Exported {len(voxels):,} exposed voxels -> {out}")
    return out


if __name__ == "__main__":
    dim = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    export_html(dim)
