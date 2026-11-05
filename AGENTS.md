# Conventions

- Python 3.11+, package in `src/model_viz`, tests in `tests/` (pytest). `make test` must pass before a change is done.
- Type-annotate public functions. Keep modules small: `readers` (model files), `shape` (architecture summary), `render` (3D), `analysis` (benchmarks and correlations).
- Reading model files must never load tensor data. Parse headers only, and bound the header size before reading it. Model files are untrusted input.
- Never use `pickle` or `torch.load` on model files.
- Add dependencies to `pyproject.toml` only when needed, with a lower bound.
- Tests use small synthetic files built in the test, never real models or network access.
- Do not edit `.github/`, release files or dependency pins unless the issue asks for it.
