# model-viz

Visualize the shape of AI models from their model files, then ask whether shape predicts capability.

Runs on a server. It will:

1. **Read** model files (safetensors first, then GGUF). Tensors are streamed or memory-mapped one at a time, so a model larger than RAM can still be read.
2. **Extract** the shape from the parameters themselves, not just the architecture config: per-tensor statistics (norms, spectrum and effective rank, sparsity, outliers) and how they vary across layers and components, alongside layer count, hidden size, heads and parameter counts.
3. **Render** a 3D shape of the model from those measurements.
4. **Analyze** how shape relates to capability: join shapes with benchmark results and look for correlations.

## Development

```sh
make test    # creates .venv, installs the package with dev extras, runs pytest
```

Python 3.11+. See `AGENTS.md` for conventions.

### Correlation endpoint shapes

`GET /api/analysis/correlation` returns a bare JSON list of rows when `benchmarks.json` exists (even if empty/invalid → `[]`). If the file is missing it returns `{"reason": "benchmarks.json missing ...", "rows": []}`.

### Render endpoint

`GET /api/models/{id}/render.png?tensor=NAME` returns a PNG (`image/png`) of the named tensor.

- Missing or empty `tensor` -> `400` with JSON `{"error": "missing tensor parameter", "tensors": [...]}`; `tensors` lists up to 50 tensor names in file order, and `"truncated": true` is added only when the model has more than 50.
- Unknown `tensor` -> `404` with JSON `{"error": "unknown tensor"}`.
- Unknown model -> `404`; unreadable model file -> `422`.
- Optional `width`/`height`: plain decimal integers 1..4096 (`MAX_RENDER_DIM`). Non-integer, empty, zero, negative or `+`/whitespace values, or values over 4096 -> `400` JSON `{"error": "width must be an integer from 1 to 4096"}`, checked before any tensor is read or rendered.
- `width`/`height` set the PNG pixel size (1..4096 each); a missing one defaults to 256, so with neither the PNG is 256x256. The same request gives the same bytes. Other unknown parameters are ignored.

## Model ids

- Only top-level `*.safetensors` / `*.gguf` regular files in `--models-dir` are listed; subdirectories and symlinks are ignored.
- A model's id is its file stem when that stem is unique among listed files and not equal to any listed file name; otherwise it is the full file name. `solo.safetensors` -> `solo`; `b.gguf` + `b.safetensors` -> `b.gguf`, `b.safetensors`.
- A bare `b` returns 404 when both `b.gguf` and `b.safetensors` exist; the error lists the candidates (`unknown model; did you mean: b.gguf, b.safetensors`).
- An id with an extension is only valid when the stem collides (then the id is the full file name): `ok.safetensors` -> `404` when `ok` is the only `ok.*` file, while `ok` -> `200`.
- Top-level keys in `benchmarks.json` are model ids by the same rule (use `"b.gguf"` and `"b.safetensors"` for such a pair).
