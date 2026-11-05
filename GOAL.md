# Goal

Render every tensor of a model as a 3D shape, so a person can look at the shape of a model
and so the shapes can be compared with the model's benchmark results, to test whether the
shape of a model correlates with what it can do.

The shape comes from the **parameters (weights)**, not the architecture config: two models
with identical architecture and different weights must produce different shapes.

## Done means

`python3 goal/goal_check.py` prints `GOAL: N/N`. It is a black-box check: it writes small
synthetic model files, starts the server, and drives it over HTTP using only the contract
below. Each outcome has an id; the check prints one `PASS` or `FAIL` line per outcome.

| id | outcome |
|---|---|
| G1 | The server lists the model files in its models directory (safetensors) |
| G2 | Per-tensor statistics are served, in file order |
| G3 | Each tensor has a 3D shape derived from its weights |
| G4 | A tensor's shape renders to a PNG image |
| G5 | A browser viewer page lists the models |
| G6 | GGUF files are read the same way as safetensors |
| G7 | Corrupt and hostile model files are rejected without taking the server down |
| G8 | Shape descriptors are correlated with benchmark scores |

## Contract

The server starts with `python -m model_viz.server --models-dir DIR --port PORT` and serves
HTTP on `127.0.0.1:PORT`. A model's **id** is its file name without the extension.
`DIR` may also hold `benchmarks.json`: `{"<model id>": {"<benchmark>": <score>, ...}, ...}`.

- `GET /api/models` -> JSON list of `{"id", "format", "tensor_count"}`. `format` is
  `"safetensors"` or `"gguf"`. A file that does not parse may be omitted or listed with an
  `"error"` field.
- `GET /api/models/<id>/tensors` -> JSON list, in file order, of `{"name", "dtype",
  "shape", "mean", "std", "l2_norm", "zero_fraction"}`. Unknown or corrupt model: HTTP 4xx.
- `GET /api/models/<id>/shape` -> `{"tensors": [{"name", "points": [[x, y, z], ...]}]}`:
  one entry per tensor, at least one point, finite coordinates. The points are a
  deterministic function of the tensor's values.
- `GET /api/models/<id>/render.png?tensor=<name>` -> `image/png` of that tensor's shape.
- `GET /view` -> HTML page for browsing and viewing the models.
- `GET /api/analysis/correlation` -> JSON list of `{"descriptor", "benchmark", "pearson",
  "spearman", "n"}`, one per (descriptor, benchmark) pair with at least 3 models having a
  score. The descriptor `"std"` (the mean of the model's per-tensor `std`) must be present.

## Rules for the factory

- `GOAL.md` and `goal/` belong to the maintainer. A change that edits them is rejected.
- Build the smallest next step that moves an outcome from FAIL to PASS, one pull request at a
  time. Keep the rest of the contract in mind so later steps do not have to undo earlier ones.
