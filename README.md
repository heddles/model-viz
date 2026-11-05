# model-viz

Visualize the shape of AI models from their model files, then ask whether shape predicts capability.

Runs on a server. It will:

1. **Read** model files (safetensors and GGUF headers; no weights are loaded into memory).
2. **Extract** the architecture: layer count, hidden size, attention heads, MLP width, vocabulary, parameter counts per component.
3. **Render** a 3D shape of the model from those dimensions.
4. **Analyze** how shape relates to capability: join shapes with benchmark results and look for correlations.

## Development

```sh
make test    # creates .venv, installs the package with dev extras, runs pytest
```

Python 3.11+. See `AGENTS.md` for conventions.
