#!/usr/bin/env python3
"""Open the viewer in a real (headless) browser and save screenshots an agent can look at.

    .venv/bin/python goal/look.py [--path /view/s1 ...] [--out DIR] [--models-dir DIR]

Starts `python -m model_viz.server` (on the synthetic models from goal_check.py unless
--models-dir is given), loads each --path in headless Chromium with software WebGL, waits for
the page to settle, and writes one PNG per path to --out (default /tmp/look). It prints the
PNG paths, the page title, how many <canvas> elements there are, and any JavaScript errors or
failed requests. Then OPEN THE PNGs with your image-reading tool (Read) and judge them
against "What I mean" in GOAL.md. A path ending in render.png is saved as the image itself.

Needs Playwright in the interpreter that runs this script. The factory sandbox image has it
in the system python3, so there run:  python3 goal/look.py --python .venv/bin/python
Elsewhere:  .venv/bin/python -m pip install playwright && .venv/bin/python -m playwright install chromium
and drop --python. It is not a project dependency, so it is not in pyproject.toml. Exit status 2 means the
browser could not run: say so in the PR instead of claiming you looked.
"""
from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import goal_check  # noqa: E402  (fixtures only; nothing runs on import)

GL_ARGS = ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
           "--ignore-gpu-blocklist", "--enable-webgl"]
# LOOK_NO_SANDBOX=1 (set in the factory sandbox image). Inside an OpenShell sandbox Chromium
# crashes ("Target crashed") with its defaults: /dev/shm is denied (Landlock), and the zygote and
# GPU helper processes cannot fork (seccomp). Verified in a sandbox run with exactly these flags.
SANDBOXED_ARGS = ["--no-sandbox", "--disable-dev-shm-usage", "--no-zygote", "--in-process-gpu"]


def launch_args() -> list[str]:
    return GL_ARGS + (SANDBOXED_ARGS if os.environ.get("LOOK_NO_SANDBOX") else [])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", action="append", help="URL path to capture (repeatable); default /view, /view/s1, /view/fam_a, /view/feat (a ridge and a step), /compare and /guide")
    ap.add_argument("--out", default="/tmp/look")
    ap.add_argument("--models-dir", help="serve this directory instead of the synthetic models")
    ap.add_argument("--python", default=sys.executable, help="interpreter that can import model_viz, for the server")
    ap.add_argument("--size", default="1280x900", help="viewport WxH")
    ap.add_argument("--wait-ms", type=int, default=2000, help="extra settle time for WebGL")
    args = ap.parse_args()
    paths = args.path or (["/view"] if args.models_dir else ["/view", "/view/s1", "/view/fam_a", "/view/feat", "/compare?a=fam_a&b=fam_b", "/compare?a=fam_a&b=fam_a_q4", "/guide"])
    width, height = (int(v) for v in args.size.split("x"))
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("playwright is not installed. Run: python -m pip install playwright && python -m playwright install chromium")
        return 2
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ref = Path(__file__).resolve().parent / "reference" / "terrain.png"
    if ref.exists():  # the target look, next to the screenshots, so they are judged against it
        (out / "REFERENCE_terrain.png").write_bytes(ref.read_bytes())
    with tempfile.TemporaryDirectory() as tmp:
        models = Path(args.models_dir) if args.models_dir else Path(tmp)
        if not args.models_dir:
            goal_check.make_models(models)
            os.environ.setdefault("MODEL_VIZ_CACHE", str(Path(tmp) / "cache"))  # synthetic: keep ~/.cache clean
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        base = f"http://127.0.0.1:{port}"
        log = open(Path(tmp) / "server.log", "w")
        proc = subprocess.Popen([args.python, "-m", "model_viz.server", "--models-dir", str(models), "--port", str(port)],
                                stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(60):
                if proc.poll() is not None:
                    print("server exited:", (Path(tmp) / "server.log").read_text()[-300:])
                    return 1
                try:
                    urllib.request.urlopen(base + "/api/models", timeout=2).read()
                    break
                except Exception:  # noqa: BLE001
                    time.sleep(0.5)
            try:
                with sync_playwright() as pw:
                    browser = pw.chromium.launch(args=launch_args())
                    page = browser.new_page(viewport={"width": width, "height": height})
                    problems: list[str] = []
                    page.on("console", lambda m: m.type == "error" and problems.append(f"console error: {m.text}"))
                    page.on("pageerror", lambda e: problems.append(f"page error: {e}"))
                    page.on("requestfailed", lambda r: problems.append(f"request failed: {r.url}"))
                    page.on("response", lambda r: r.status >= 400 and problems.append(f"HTTP {r.status}: {r.url}"))
                    for path in paths:
                        name = (path.strip("/").replace("/", "__").replace("?", "_").replace("=", "-") or "root")
                        if path.split("?")[0].endswith(".png"):
                            dest = out / (name if name.endswith(".png") else name + ".png")
                            dest.write_bytes(urllib.request.urlopen(base + path, timeout=15).read())
                            print(f"{path} -> {dest}")
                            continue
                        problems.clear()
                        page.goto(base + path, wait_until="networkidle")
                        page.wait_for_timeout(args.wait_ms)
                        dest = out / (name + ".png")
                        page.screenshot(path=str(dest), full_page=True)
                        print(f"{path} -> {dest}  title={page.title()!r}  canvases={page.locator('canvas').count()}")
                        for p in problems:
                            print("  !", p)
                    browser.close()
            except Exception as e:  # noqa: BLE001
                print(f"browser could not run: {type(e).__name__}: {e}")
                return 2
        finally:
            proc.terminate()
            try:
                proc.wait(5)
            except subprocess.TimeoutExpired:
                proc.kill()
            log.close()
    print(f"Now open the PNGs in {out}, including REFERENCE_terrain.png, and judge the terrain against it and GOAL.md 'What I mean'.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
