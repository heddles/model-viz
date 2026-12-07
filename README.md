# model-viz

Visualize the shape of AI models from their model files, then ask whether shape predicts capability.

![Interactive 3D weight terrain of Qwen2.5-3B-Instruct](docs/assets/terrain-3d-orbit.gif)

Runs on a server. It will:

1. **Read** model files (safetensors first, then GGUF). Tensors are streamed or memory-mapped one at a time, so a model larger than RAM can still be read.
2. **Extract** the shape from the parameters themselves, not just the architecture config: per-tensor statistics (norms, spectrum and effective rank, sparsity, outliers) and how they vary across layers and components, alongside layer count, hidden size, heads and parameter counts.
3. **Render** a 3D shape of the model from those measurements.
4. **Analyze** how shape relates to capability: join shapes with benchmark results and look for correlations.

## UI Overview

### Whole-model terrain (`Qwen2.5-3B-Instruct`)

Zoom out across all layers and hidden channels in an interactive 3D WebGL terrain with projected axes, median RMS reference frame, and persistent channel ridges.

![Whole-model 3D terrain UI with Qwen2.5-3B-Instruct loaded](docs/assets/ui-whole-model.png)

### Layer & tensor inspector (`self_attn.q_proj`)

Zoom in on any individual tensor to inspect its 2D heatmap or 3D surface alongside on-demand spectral diagnostics (effective rank, HTSR power-law exponent α), per-head or neuron breakdowns, quantization risk, and pinned outlier spikes.

![Layer inspector UI showing Qwen2.5-3B-Instruct q_proj spectral metrics and outlier pins](docs/assets/ui-layer-inspector.png)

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

## Hosting several models

`--models-dir` can hold any number of models at once, and the UI switches between them (a model switcher on every
model page, and a pair of pickers with a swap button on `/compare`).

- Checkpoints directly in `--models-dir` are listed as before (one file, or one sharded `*.safetensors.index.json`).
- So is each checkpoint inside a **subdirectory** (one level; symlinks and dot-directories are ignored), which is
  how Hugging Face lays models out: `models/qwen-3b/{model-0000N-of-0000M.safetensors, model.safetensors.index.json, config.json}`.
  A subdirectory with one model gives that model the directory's name as its id (`qwen-3b`); with several, `dir~stem`
  (`pair~x`). An id that is already taken gets `~2`, `~3`... appended. Single-directory use keeps its old ids.

### Display names

Every model has a `name` (in `/api/models`, `/api/models/{id}`, the catalog, and on `/view`, `/view/{id}` and `/compare`).
It comes from the `config.yaml` and `config.json` in the model's directory, field by field in this order, first file
(`config.yaml`, then `config.json`) that has the field: `name`, `model_name`, `_name_or_path` (its last path part),
`architectures[0]`, `model_type`. With no config, or none of those fields, the name is the id (`dir~stem` shows as
`dir/stem`). A config only names a model that is alone in its directory, so a directory of unrelated top-level files
is not all given one name. Hugging Face's own `config.json` usually has no `name`, so for a readable name add one to
`config.json` or write a small `config.yaml` (`name: Qwen2.5-3B-Instruct`; only top-level scalars and flat lists are read).

## Model ids

- `*.safetensors` / `*.gguf` regular files in `--models-dir` and in its immediate subdirectories are listed (see above); symlinks and dot-directories are ignored.
- A model's id is its file stem when that stem is unique among listed files and not equal to any listed file name; otherwise it is the full file name. `solo.safetensors` -> `solo`; `b.gguf` + `b.safetensors` -> `b.gguf`, `b.safetensors`.
- A bare `b` returns 404 when both `b.gguf` and `b.safetensors` exist; the error lists the candidates (`unknown model; did you mean: b.gguf, b.safetensors`).
- An id with an extension is only valid when the stem collides (then the id is the full file name): `ok.safetensors` -> `404` when `ok` is the only `ok.*` file, while `ok` -> `200`.
- Top-level keys in `benchmarks.json` are model ids by the same rule (use `"b.gguf"` and `"b.safetensors"` for such a pair).
