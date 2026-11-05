# Conventions

- Python 3.11+, package in `src/model_viz`, tests in `tests/` (pytest). The tests must pass before a change is done. In a sandbox `make` cannot start processes, so run: `python3 -m venv .venv && .venv/bin/python -m pip install -q -e '.[dev]' && .venv/bin/python -m pytest -q`.
- Type-annotate public functions. Keep modules small: `readers` (model files), `shape` (architecture summary), `render` (3D), `analysis` (benchmarks and correlations).
- The model's shape comes from its parameters (weights), not only its architecture config. Compute per-tensor statistics and derived measures; keep the shape data a plain, serializable structure the renderer and analysis both consume.
- Process tensors one at a time, memory-mapped or streamed, and release each before the next. Never load a whole model into memory.
- Model files are untrusted input. Bound header sizes and tensor offsets before reading, and reject files that do not parse.
- Never use `pickle` or `torch.load` on model files. Read safetensors and GGUF only.
- Add dependencies to `pyproject.toml` only when needed, with a lower bound.
- Tests use small synthetic files built in the test, never real models or network access.
- Do not edit `.github/`, release files or dependency pins unless the issue asks for it.
- `GOAL.md` and `goal/` belong to the maintainer: never edit them. They define the server contract (`python -m model_viz.server`, the `/api/...` endpoints) that your work has to satisfy; read them before designing anything. `python3 goal/goal_check.py --python .venv/bin/python` shows which outcomes still fail.
- One pull request moves one goal outcome forward. Keep it small, and keep the server module split so later outcomes add to it instead of rewriting it.
