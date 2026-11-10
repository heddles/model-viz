#!/usr/bin/env python3
"""Final check on REAL models. Standard library only. Slow (minutes) and large (GBs), so it is
not part of goal_check.py. The factory runs it once, only when goal_check.py is N/N.

    python3 goal/real_check.py --python .venv/bin/python --fetch --dir /tmp/real   # download, then check
    python3 goal/real_check.py --python .venv/bin/python --dir models              # check what is in models/

--dir DIR   a directory holding one subdirectory per model (HF layout: *.safetensors, *.gguf).
            With --fetch, the models in real_models.json are downloaded into DIR/<id>/ first.
Per model it requires: listed by /api/models; /api/models/<id>/tensors has a row for every tensor
with a real dtype name and finite statistics (no row may be an error or NaN); shape, fingerprint
and terrain answer 200; render.png of the first, middle and last tensor is a PNG that is not
blank; and the server's peak memory stays under --max-rss-gib (default 6) however large the file.
Prints `REAL <id>: PASS|FAIL <reason>` per model, then `REAL: passed/total`. Exit 2 if a model
could not be downloaded (no network): that is "not checked", never a pass.
"""
from __future__ import annotations

import argparse
import json
import math
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import goal_check as gc  # noqa: E402

HERE = Path(__file__).resolve().parent


def rget(base: str, path: str, timeout: int = 1800, raw: bool = False):
    try:
        with urllib.request.urlopen(base + path, timeout=timeout) as r:
            body, status, ctype = r.read(), r.status, r.headers.get("Content-Type", "")
    except urllib.error.HTTPError as e:
        raise gc.Fail(f"GET {path}: HTTP {e.code}: {e.read()[:200]!r}") from e
    except Exception as e:  # noqa: BLE001
        raise gc.Fail(f"GET {path}: {e}") from e
    return (status, ctype, body) if raw else json.loads(body)


def fetch(entry: dict, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for name in entry["files"]:
        target = dest / name
        if target.exists() and target.stat().st_size > 0:
            continue
        url = f"https://huggingface.co/{entry['repo']}/resolve/main/{name}"
        print(f"downloading {url}", flush=True)
        subprocess.run(["curl", "-fL", "--retry", "5", "--retry-delay", "10", "-C", "-", "-o", str(target), url], check=True)


def peak_rss_gib(pid: int) -> float | None:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024 / 1024
    except OSError:
        return None
    return None


def check_model(base: str, entry: dict, pid: int, max_rss: float) -> None:
    mid = entry["id"]
    listed = {m.get("id"): m for m in rget(base, "/api/models")}
    gc.need(mid in listed, f"not listed by /api/models (got {sorted(map(str, listed))[:8]})")
    gc.need("error" not in listed[mid], f"listed with an error: {listed[mid].get('error')}")
    gc.need(listed[mid].get("format") == entry["format"], f"format {listed[mid].get('format')!r}")
    rows = rget(base, f"/api/models/{mid}/tensors")
    gc.need(isinstance(rows, list) and rows, "no tensors")
    gc.need(listed[mid].get("tensor_count") == len(rows), f"tensor_count {listed[mid].get('tensor_count')} != {len(rows)} rows")
    for r in rows:
        gc.need(r.get("dtype") and "error" not in r, f"{r.get('name')}: {r.get('error') or 'no dtype'}")
        for k in ("mean", "std", "l2_norm", "zero_fraction"):
            gc.need(isinstance(r.get(k), (int, float)) and math.isfinite(r[k]), f"{r.get('name')}: {k} is {r.get(k)!r}")
    print(f"  {mid}: {len(rows)} tensors, dtypes {sorted({r['dtype'] for r in rows})}", flush=True)
    rget(base, f"/api/models/{mid}/shape")
    fp = rget(base, f"/api/models/{mid}/fingerprint")
    gc.need(isinstance(fp, dict) and fp, "empty fingerprint")
    t = rget(base, f"/api/models/{mid}/terrain")
    gc.need(isinstance(t, dict) and t.get("heights") and all(math.isfinite(x) for row in t["heights"] for x in row), "terrain has no finite heights")
    twod = [r for r in rows if len(r["shape"]) >= 2]
    for r in (twod[0], twod[len(twod) // 2], twod[-1]):
        _, ctype, body = rget(base, f"/api/models/{mid}/render.png?tensor={urllib.request.quote(r['name'])}", raw=True)
        gc.need("image/png" in ctype and body[:4] == b"\x89PNG", f"{r['name']}: render is not a PNG")
        _, _, px = gc.decode_png(body)
        gc.need(len(set(px)) > 8, f"{r['name']} ({r['dtype']}): render is blank or flat")
    rss = peak_rss_gib(pid)
    if rss is not None:
        print(f"  {mid}: server peak RSS {rss:.1f} GiB", flush=True)
        gc.need(rss <= max_rss, f"server peak RSS {rss:.1f} GiB > {max_rss} GiB: a tensor is being held whole")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--only", help="comma-separated model ids from real_models.json")
    ap.add_argument("--max-rss-gib", type=float, default=6.0)
    args = ap.parse_args()
    entries = json.loads((HERE / "real_models.json").read_text())["models"]
    if args.only:
        entries = [e for e in entries if e["id"] in args.only.split(",")]
    root = Path(args.dir)
    if args.fetch:
        try:
            for e in entries:
                fetch(e, root / e["id"])
        except (subprocess.CalledProcessError, OSError) as e:
            print(f"NOT CHECKED: could not download ({e})")
            return 2
    entries = [e for e in entries if (root / e["id"]).is_dir()]
    if not entries:
        print("NOT CHECKED: no model directories found")
        return 2
    passed = 0
    for e in entries:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        base = f"http://127.0.0.1:{port}"
        with tempfile.TemporaryFile() as log:
            proc = subprocess.Popen([args.python, "-m", "model_viz.server", "--models-dir", str(root / e["id"]), "--port", str(port)],
                                    stdout=log, stderr=subprocess.STDOUT)
            try:
                for _ in range(120):
                    if proc.poll() is not None:
                        break
                    try:
                        urllib.request.urlopen(base + "/api/models", timeout=5).read()
                        break
                    except Exception:  # noqa: BLE001
                        time.sleep(1)
                t0 = time.time()
                try:
                    gc.need(proc.poll() is None, "server exited at start")
                    listed = rget(base, "/api/models")
                    stem = Path(e["files"][0]).stem
                    mid = stem if any(m.get("id") == stem for m in listed) else (listed[0]["id"] if len(listed) == 1 else e["id"])
                    check_model(base, {**e, "id": mid}, proc.pid, args.max_rss_gib)
                    print(f"REAL {e['id']}: PASS ({time.time() - t0:.0f}s)", flush=True)
                    passed += 1
                except Exception as f:  # noqa: BLE001  (a crash is a FAIL line, never a traceback and no REAL line)
                    log.seek(0)
                    tail = log.read()[-400:].decode(errors="replace").strip().replace("\n", " | ")
                    print(f"REAL {e['id']}: FAIL {type(f).__name__ + ': ' if not isinstance(f, gc.Fail) else ''}{f}" + (f"  [server log: {tail}]" if tail else ""), flush=True)
            finally:
                proc.terminate()
                try:
                    proc.wait(10)
                except subprocess.TimeoutExpired:
                    proc.kill()
    print(f"REAL: {passed}/{len(entries)}")
    return 0 if passed == len(entries) else 1


if __name__ == "__main__":
    sys.exit(main())
