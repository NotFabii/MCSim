"""Compile & run TrajectoryOracle263.java on a live headless Minecraft 26.3 GameTestServer."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
MC_DIR = Path(os.environ.get("APPDATA", "")) / ".minecraft"
VERSION = "26.3"
JAR_PATH = MC_DIR / "versions" / VERSION / f"{VERSION}.jar"
JSON_PATH = MC_DIR / "versions" / VERSION / f"{VERSION}.json"
LIB_DIR = MC_DIR / "libraries"


def build_classpath() -> list[str]:
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    cp = [str(JAR_PATH)]
    for lib in data.get("libraries", []):
        dl = lib.get("downloads", {}).get("artifact")
        if dl and "path" in dl:
            p = LIB_DIR / dl["path"]
            if p.exists():
                cp.append(str(p))
    return cp


def main() -> None:
    if not JAR_PATH.exists():
        raise FileNotFoundError(f"Minecraft 26.3 JAR not found at {JAR_PATH}")

    cp = build_classpath()
    cp_str = ";".join(cp)
    build_dir = TOOLS / "java_build"
    build_dir.mkdir(exist_ok=True)

    print(f"Compiling TrajectoryOracle263.java against {len(cp)} official MC 26.3 jars...")
    res = subprocess.run(
        ["javac", "-cp", cp_str, "-d", str(build_dir), str(TOOLS / "TrajectoryOracle263.java")],
        capture_output=True, text=True,
    )
    if res.returncode != 0:
        print("JAVAC FAILED:\n", res.stdout, res.stderr, file=sys.stderr)
        sys.exit(res.returncode)

    out_json = ROOT / "tests" / "trajectory_golden_263.json"
    print("Booting live headless Minecraft 26.3 GameTestServer & recording 500+ tick trajectories...")
    res = subprocess.run(
        ["java", "-Xmx3G", "-cp", f"{build_dir};{cp_str}", "TrajectoryOracle263", str(out_json)],
        capture_output=True, text=True, errors="replace",
    )
    print(res.stdout)
    if res.returncode != 0:
        print("JAVA FAILED:\n", res.stderr, file=sys.stderr)
        sys.exit(res.returncode)


if __name__ == "__main__":
    main()
