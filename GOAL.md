# Goal

Render every tensor of a model as a 3D shape, so a person can look at the shape of a model
and so the shapes can be compared with the model's benchmark results, to test whether the
shape of a model correlates with what it can do.

The shape comes from the **parameters (weights)**, not the architecture config: two models
with identical architecture and different weights must produce different shapes.

## What I mean

The checks below are a floor, not the goal. The goal is a picture a person can learn from.

- **Shape** = a 3D surface of the tensor. A 2-D weight matrix becomes a height field: row and
  column are the ground plane, the weight value is the height, colored by value. A 1-D tensor
  (bias, norm) is still a visible shape, never a one-pixel line.
- **It must keep what matters**: outlier weights stay visible, and weight *magnitude* stays
  visible. The same weights times 10 must not give the same picture. Normalizing so that
  shapes are invariant to scale is a bug here, not a fix.
- **Not subsampled to blindness**: a tensor with 16k weights is not summarized by 256 points.
- **A real viewer**: styled, with a page per model, and an interactive 3D view you can rotate
  (WebGL; a vendored library is fine). Thumbnails alone do not count.
- **Real checkpoints**: a model split across shards with a `model.safetensors.index.json` is one
  model.

If something here is not yet covered by a check below, it is still in scope. Do not write it
off as "out of scope" because `goal_check.py` does not test it.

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
| G9 | Shapes keep weight structure: dense points, outliers change the shape |
| G10 | A render is a legible picture: at least 256x256, a drawn area, several colors |
| G11 | A render shows an outlier weight and the weight magnitude |
| G12 | A styled viewer with a page per model showing its tensors and renders |
| G13 | The viewer is interactive 3D (canvas, WebGL, pointer rotation) |
| G14 | A sharded checkpoint is served as one model |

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
- `GET /view` -> HTML page for browsing and viewing the models, linking to `GET /view/<id>`,
  a page per model with its tensors, their statistics and their renders (G12), and the
  interactive 3D view (G13).
- A **sharded checkpoint** is `<name>.safetensors.index.json` (the Hugging Face
  `{"weight_map": {tensor: shard file}}`) next to its `*-NNNNN-of-MMMMM.safetensors` shards.
  It is one model with id `<name>`; its tensors are in shard order, then file order within a
  shard. The shard files are not listed as models.
- `GET /api/analysis/correlation` -> JSON list of `{"descriptor", "benchmark", "pearson",
  "spearman", "n"}`, one per (descriptor, benchmark) pair with at least 3 models having a
  score. The descriptor `"std"` (the mean of the model's per-tensor `std`) must be present.

## Seeing the result

`goal_check.py` cannot judge whether a picture is good. `python3 goal/goal_check.py --gallery DIR`
saves the renders and viewer HTML it fetched, and `python goal/look.py` loads the viewer in a
headless browser (needs Playwright) and saves screenshots, plus any JavaScript errors. A change to `render` or the viewer is not done
until someone has **opened** those images, with a screenshot in the pull request. When a
criterion is a matter of taste, label the issue `needs-human` and stop; do not decide it.

## Rules for the factory

- `GOAL.md` and `goal/` belong to the maintainer. A change that edits them is rejected.
- Build the smallest next step that moves an outcome from FAIL to PASS, one pull request at a
  time. Keep the rest of the contract in mind so later steps do not have to undo earlier ones.
- Passing the checks is not the finish line; "What I mean" is. If the code passes a check but
  misses "What I mean", file that as an issue. Never close it as out of scope or harmless.
- At `GOAL: N/N`, check the result against "What I mean" with the gallery. If it falls short,
  file the gap. If it does not, stop and report. Do not hunt for unrelated bugs or polish.
