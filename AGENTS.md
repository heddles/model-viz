# Conventions

- Python 3.11+, package in `src/model_viz`, tests in `tests/` (pytest). `make test` must pass before a change is done.
- Type-annotate public functions. Keep modules small: `readers` (model files), `shape` (architecture summary), `render` (3D), `analysis` (benchmarks and correlations).
- The model's shape comes from its parameters (weights), not only its architecture config. Compute per-tensor statistics and derived measures; keep the shape data a plain, serializable structure the renderer and analysis both consume.
- Process tensors one at a time, memory-mapped or streamed, and release each before the next. Never load a whole model into memory.
- Model files are untrusted input. Bound header sizes and tensor offsets before reading, and reject files that do not parse.
- Never use `pickle` or `torch.load` on model files. Read safetensors and GGUF only.
- Add dependencies to `pyproject.toml` only when needed, with a lower bound.
- Tests use small synthetic files built in the test, never real models or network access.
- Do not edit `.github/`, release files or dependency pins unless the issue asks for it.
