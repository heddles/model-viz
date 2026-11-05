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
