# Goal

Test whether the shape of a model's weights says what the model is and what it can do.

Three claims, in this order:

1. **Fingerprint.** A model's parameters make a deterministic shape that a person can see in 3D,
   for every tensor and for the whole model with all its layers together.
2. **Identity.** The shape is stable when the model is quantized (a Q4 copy lands near its
   original) and it separates different models, including models with the same architecture and
   similar statistics. Two models with identical architecture and different weights must produce
   different shapes.
3. **Capability.** Compare the shapes with the models' benchmark results to find out whether the
   shape of a model correlates with what it can do, controlling for model size.

The shape comes from the **parameters (weights)**, not the architecture config.

## What I mean

The checks below are a floor, not the goal. The goal is a picture a person can learn from, and
a measurement that can be trusted.

**One tensor**
- A 2-D weight matrix is a 3D height field: row and column are the ground plane, the weight value
  is the height, colored by value. A 1-D tensor (bias, norm) is still a visible shape, never a
  one-pixel line.
- Outlier weights stay visible, and weight *magnitude* stays visible. The same weights times 10
  must not give the same picture. Normalizing so that shapes are invariant to scale is a bug.
- A tensor with 16k weights is not summarized by 256 points.

**The whole model, all layers together: a terrain**

Open `goal/reference/terrain.png`. That is the target look: one continuous, rugged landscape,
like a mountain range seen from above at an angle.

- One model is one surface, a height field over a grid: depth runs through the layers in order
  (first layer at the front), across runs over the model's hidden channels (the residual-stream
  width that every layer reads from and writes to), and height is how large the weights touching
  that channel in that layer are (log10 RMS, defined exactly under Contract, `terrain`).
- Why this map: a channel that a model leans on is large in many layers, so it becomes a ridge
  running front to back. Where the ridges sit, how rough the land is and where it steps up or
  down differ between models and survive quantization. That is the fingerprint, made visible.
- How it is drawn:
  - one continuous mesh, one vertex per grid cell, each quad split into two triangles;
  - flat-shaded facets (each triangle one color, lit so the slopes read), with thin light edge
    lines between facets, as in the reference;
  - one hue (default: the reference's magenta-purple), darker for higher ground, lighter for lower;
  - white background, no axes, no grid, no legend inside the 3D view; a perspective camera above
    and to one side at about 30 degrees, so the whole terrain fills the view; drag to rotate,
    wheel to zoom;
  - the footprint is the same square for every model, whatever its depth and width, so two
    terrains can be compared side by side.
- Height and magnitude: the drawn height is `E * (h - median(h))` with ONE constant `E` for every
  model (never fitted per model), so a rough model looks rough and a smooth one looks smooth. The
  absolute level is not thrown away: the page shows it as a number (median RMS), and the compare
  view (`/compare?a=<id>&b=<id>`) draws both terrains on one shared absolute height axis, where a
  model with all weights x10 stands one decade higher. Pick `E` once by looking at real models;
  changing it later is a `needs-human` call.
- Not this: no rings, tubes or stacked discs (the earlier "sculpture" looked like a Chinese
  finger trap and every model looked the same), no point clouds or scattered dots, no box of
  markers, no separate panel per layer, no colour rainbow. If a screenshot does not look like
  the reference at a glance, it is not done, whatever the checks say.
- The terrain replaces the sculpture. Remove `/api/models/<id>/sculpture` and its viewer code.

**Fast enough to use on a real model**

Opening Nemotron-3.5-Bolt Q4_K_M (6.2 GB, 720 tensors) cold took minutes. Measured on the
maintainer's Mac: the model page waited 27 s for statistics of all 720 tensors before sending a
byte, and the terrain took 66 s alone but 160 s while the page's images rendered next to it.
- The page comes first. `/view/<id>` answers from the file header alone (names, shapes, dtypes),
  in about a second for any model size. Statistics, renders and the terrain load into it
  afterwards; nothing on the page waits for the whole model to be read.
- Show progress, never a frozen "Loading...": while the terrain is computed the page shows how
  far it is (tensors done of total) and roughly how long is left.
- Pay once. The terrain, statistics and fingerprint are cached on disk, keyed by the file's
  signature, so restarting the server or reopening the page is instant, and a changed file is
  recomputed, never served stale.
- Read at memory speed. Dequantize contiguous runs of blocks; do not gather element by element.
  The current terrain reads Q4_K through the fancy-index path at about 55 M weights/s, while
  dequantizing the same blocks contiguously runs at 750-950 M weights/s on the same machine.
- The rest of the page must not starve the terrain: do not request 720 renders at once (show
  tensors grouped by layer, rendering a group when it is opened), and keep heavy work from
  blocking the server's other requests.
- Targets, on the maintainer's Mac with that Nemotron file: page in under 2 s, terrain cold in
  under 30 s, terrain after a server restart in under 1 s.

**Explain what the picture means**

A person who has never seen a terrain should be able to read one, and to tell what it does
not say.
- Point at it. Hovering over (or tapping) the terrain shows that spot in words: layer N,
  channels a to b, RMS (as a number, and as "x times this model's median"). Clicking it opens
  the tensors of that layer, so the person can see the weight matrices behind a ridge.
- Say what stands out. Next to every terrain, a short list of findings in plain words, computed
  by the server (the `summary` under Contract, `terrain`) so they are the same everywhere:
  the overall level, how rough the model is, whether its weights grow or shrink with depth,
  its ridges (which channels, how much higher) and its steps (between which layers). Selecting
  a finding highlights it in the 3D view.
- A guide. `/guide`, linked from every page, explains in a few short paragraphs:
  - how a file becomes the terrain: tensors, dequantized, grouped by layer and by the hidden
    channels they read or write, height = log10 RMS;
  - what to look for: ridges (channels the model leans on in many layers, the outlier features
    that make quantization hard), roughness, slopes and steps along depth, and the level;
  - what it is for: telling models apart, recognizing a quantized or fine-tuned copy, and
    seeing where low-bit quantization will hurt;
  - and what it does not say: it is not a measure of capability or accuracy. Whether shape
    predicts ability is the open question the analysis tests, flagged unreliable below 10
    models; say so in those words.
  It shows at least three small example terrains drawn by the same renderer (smooth, one
  ridge, a step), each labelled with what to notice.
- The single-tensor view says what its axes are too: rows are output units, columns are input
  channels, height is the weight value on a fixed absolute scale, and a stripe along a column
  is an outlier input channel. Hover shows row, column and value.
- The compare page says how far apart the two models are (the G18 distance, and where that
  pair falls among all pairs of served models), and can show where they differ.
- Words, not jargon, and short. The 3D view itself stays clean (no axes inside it, as above):
  labels, readouts and findings sit next to it or float over it only while pointing.

**Say what the features mean, and how sure that is**

Describing the geometry ("a band of channels that is high in all layers") is not an
explanation. A person wants to know what a ridge, a rough model or a step says about the model.
`goal/reference/interpretation.md` is the source for that: per feature, what is known (with the
papers), what it may mean for this model, what it does not mean, how to check it here, and a
confidence label.
- The guide has one section per feature in that file, anchored as `/guide#ridges`, `#norms`,
  `#roughness`, `#depth`, `#steps`, `#level`, `#similar`, `#quantization` and `#spectral`.
  Each section gives the meaning, the confidence label, what it does not mean, and its sources
  as links.
- Every finding next to a terrain says what it may mean in one sentence, carries its confidence
  label ("well established", "plausible" or "not known"), and links to its guide section.
- Claim nothing that file does not support. The terrain measures weights, and most of the
  research measures activations: say "consistent with", not "is". Call a ridge "large", not
  "important". Never present a feature as a measure of capability or accuracy.
- Let the model show its own evidence, so a reading can be checked instead of taken on trust:
  - **What makes a ridge:** each ridge and each terrain cell can be broken down into the roles,
    layers and tensors that contribute to it (`roles` and `layers` on ridges,
    `/terrain/cell`). Hover shows the top contributor, and clicking opens it.
  - **Norm gains:** the normalization weights are 1-D, so the terrain does not count them. But
    outlier dimensions are best documented exactly there. Show each layer's per-channel norm
    gains as a thin band alongside the terrain (`norms`), with their own ridges.
  - **Measured quantization change:** on `/compare` of two terrains with the same grid, show
    where they differ (`/api/analysis/terrain-diff`), so "quantization changed these channels"
    is measured, not assumed.

**Fingerprint, not just statistics**
- Per tensor: scale (RMS), tail weight (kurtosis, outlier fraction), spectral decay for 2-D
  tensors, and a position-aware profile (norm per input channel, resampled to a fixed length).
- Why the profile: independently trained models can have the same mean, std and histogram. What
  differs is *where* the outliers and dominant directions are, and that survives quantization.
  Statistics alone cannot tell two such models apart.
- Layer and role come from the tensor names, for Hugging Face (`model.layers.N.self_attn.q_proj`)
  and llama.cpp (`blk.N.attn_q`) naming, so the same model in two formats compares correctly.

**Quantized models are first-class**
- Read what people ship, dequantize to floats, and never reject a model because it is quantized.
  The `dtype` reported is the stored type; statistics and shapes use the dequantized values.
- GGUF: F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, and the K-quants Q2_K to Q6_K (a real
  `Q4_K_M` file mixes F32, Q4_K, Q6_K, Q8_0 and BF16, as Nemotron-3.5-Bolt does), then the IQ types.
- safetensors: BF16, F16, F8_E4M3, F8_E5M2, NVFP4 and MXFP8. NVFP4 is packed 4-bit weights
  with an FP8 scale per 16 values and a global scale, stored two ways: compressed-tensors (the
  maintainer's laguna-s-nvfp4) and NVIDIA ModelOpt. MXFP8 is FP8 weights with a power-of-two
  scale per 32 values (the MXFP8 layers of the maintainer's GLM-5.3-Flash-FP4). Today two of
  the maintainer's five local models do not open at all.
- **One bad tensor does not sink a model.** A tensor stored in an encoding nobody documents
  (GLM-5.3-Flash-FP4-Local keeps some scales in `*.csf32_*` tensors), or in a shard that is
  missing, is reported on that tensor. The rest of the model opens, draws and compares.
- Sharded checkpoints as Hugging Face ships them: shards may sit in a subdirectory
  (`tensors/native-QB.safetensors`), and a missing shard costs its tensors, not the model.
- A model larger than RAM works: one tensor at a time, chunked or sampled reads, no full
  dequantization of a huge embedding just to draw it. Results are cached on disk, keyed by the
  file's signature, so fingerprinting a big model is paid once.

**An analysis that can be trusted**
- Shape descriptors correlate with benchmarks, but model size drives both, so every correlation
  also reports the partial correlation controlling for log10(parameter count), a p-value, and a
  q-value corrected for the number of comparisons.
- Also ask the question the other way: do models with similar shapes have similar abilities?
  (Mantel test between the shape-distance matrix and the benchmark-difference matrix.)
- Report no relationship when there is none. Flag results from fewer than 10 models as
  unreliable, in the API and on the page.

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
| G15 | GGUF F32, F16, BF16, Q8_0 and Q4_0 tensors are dequantized correctly |
| G16 | safetensors F8_E4M3 and F8_E5M2 tensors are decoded correctly |
| G17 | A per-tensor fingerprint with layer and role, the same for HF and GGUF names |
| G18 | Distances between models: a quantized copy is near its original, an unrelated model is far, scaling the weights moves it |
| G19 | A whole-model terrain: log10 RMS per (layer, hidden-channel bin), exactly as defined |
| G20 | The terrain is stable under quantization, separates models, keeps magnitude and outlier ridges |
| G21 | The viewer shows the terrain in 3D, on its own and two side by side |
| G22 | Correlations report p, q and the partial correlation controlling for model size |
| G23 | Shape distance is tested against benchmark distance (Mantel) |
| G24 | A big model's page answers from the header, the terrain reports progress, and the terrain survives a restart in the disk cache |
| G25 | The terrain comes with a summary: level, roughness, depth trend, ridges and steps, exactly as defined |
| G26 | The viewer explains itself: a guide with examples, findings and hover next to the terrain, a page per layer |
| G27 | A ridge or a cell can be broken down into the roles, layers and tensors that make it |
| G28 | The terrain carries the per-channel norm gains of each layer, with their ridges |
| G29 | Two terrains on the same grid can be differenced cell by cell |
| G30 | The guide and the findings say what each feature means, with confidence labels and sources |
| G31 | NVFP4 safetensors weights are dequantized, in both the compressed-tensors and the ModelOpt layout |
| G32 | MXFP8 safetensors weights are dequantized |
| G33 | A tensor the server cannot decode is an error on that tensor; the rest of the model works |
| G34 | A sharded checkpoint with shards in a subdirectory, or with a missing shard, is still one model |

Build in this order: G15-G16, then G17-G18, then G19-G21, then G22-G23, then G24-G26, then
G27-G30, then G33, G31-G32 and G34. G33 comes first of the last four: a missing shard (G34) and
a scale in an unknown encoding are both "one tensor fails, the model opens". Each step consumes the one before it: the terrain and the fingerprint read the same
per-channel norms, and the analysis uses both. G24 comes first of G24-G26: nobody learns from a
page that does not load. G30 comes last of G27-G30: its explanations point at the evidence
G27-G29 add.

## Contract

The server starts with `python -m model_viz.server --models-dir DIR --port PORT` and serves
HTTP on `127.0.0.1:PORT`. A model's **id** is its file name without the extension.
`DIR` may also hold `benchmarks.json`: `{"<model id>": {"<benchmark>": <score>, ...}, ...}`.

- `GET /api/models` -> JSON list of `{"id", "format", "tensor_count"}`. `format` is
  `"safetensors"` or `"gguf"`. A file that does not parse may be omitted or listed with an
  `"error"` field.
- `GET /api/models/<id>/tensors` -> JSON list, in file order, of `{"name", "dtype",
  "shape", "mean", "std", "l2_norm", "zero_fraction"}`. `dtype` is the stored type (`"F32"`,
  `"BF16"`, `"Q4_K"`, `"F8_E4M3"`, ...); the statistics are of the dequantized values.
  Unknown or corrupt model: HTTP 4xx.
- `GET /api/models/<id>/shape` -> `{"tensors": [{"name", "points": [[x, y, z], ...]}]}`:
  one entry per tensor, at least one point, finite coordinates. The points are a
  deterministic function of the tensor's values.
- `GET /api/models/<id>/render.png?tensor=<name>` -> `image/png` of that tensor's shape.
- `GET /view` -> HTML page for browsing and viewing the models, linking to `GET /view/<id>`,
  a page per model with its tensors, their statistics and their renders (G12), the
  interactive 3D view of a tensor (G13) and the model's terrain (G21). `/view` also links to
  `GET /compare?a=<id>&b=<id>`, an HTML page with the two models' terrains side by side.
- A **sharded checkpoint** is `<name>.safetensors.index.json` (the Hugging Face
  `{"weight_map": {tensor: shard file}}`) next to its `*-NNNNN-of-MMMMM.safetensors` shards.
  It is one model with id `<name>`; its tensors are in shard order, then file order within a
  shard. The shard files are not listed as models.
  - A shard may be named by a relative path into a subdirectory (`tensors/x.safetensors`). A
    path that is absolute, contains `..`, or resolves outside the index's directory (through a
    symlink, too) makes the whole index an error, as before.
  - A shard that is missing does not make the model an error: `tensor_count` still counts every
    tensor in `weight_map`, and each tensor of the missing shard is listed with an `error` that
    names the missing file.
- **Undecodable tensors.** A tensor in a well-formed file that the server cannot decode (a
  dtype it does not support, such as integer `U16` data, or a packed weight whose scales it
  cannot read) is listed in `/tensors` with `"error"` and its stored `dtype` and `shape`, and no
  statistics. The model itself is not an error, and its `tensor_count` includes the tensor.
  `/shape`, the fingerprint and the terrain skip it; `render.png` of it answers 4xx. A corrupt
  file (bad header, data out of bounds) is still rejected as a whole (G7).
- **NVFP4** (safetensors). For a module `<m>`, either layout is one tensor `<m>.weight` with
  `dtype` `"NVFP4"` and the unpacked shape `[out, in]`:
  - compressed-tensors: `<m>.weight_packed` (U8, `[out, in/2]`), `<m>.weight_scale` (F8_E4M3,
    `[out, in/16]`), `<m>.weight_global_scale` (F32, one value); `factor = 1 / global_scale`.
  - ModelOpt: `<m>.weight` (U8, `[out, in/2]`) with `<m>.weight_scale` (F8_E4M3, `[out, in/16]`)
    and `<m>.weight_scale_2` (F32, one value); `factor = weight_scale_2`.
  - Value `[r][c]`: take byte `[r][c // 2]`, its low 4 bits when `c` is even and its high 4 bits
    when odd. Bit 3 is the sign; bits 0-2 index the FP4 E2M1 magnitudes `0, 0.5, 1, 1.5, 2, 3, 4,
    6`. Multiply by the E4M3 scale `[r][c // 16]` and by `factor`.
  - The scale tensors used to decode the weight are not listed on their own. Other tensors next
    to it (`input_global_scale`, `input_scale`, `k_scale`) are listed as they are.
- **MXFP8** (safetensors): `<m>.weight` (F8_E4M3, `[out, in]`) next to `<m>.weight_scale` (U8,
  `[out, in/32]`) is one tensor `<m>.weight` with `dtype` `"MXFP8"`; value `[r][c]` is the E4M3
  value times `2 ** (s - 127)`, where `s` is scale byte `[r][c // 32]` (E8M0; 255 is NaN). The
  scale tensor is not listed on its own. An F8_E4M3 tensor without such a scale is plain FP8 (G16).
- Sources for the two formats, checked on 2026-11-13: compressed-tensors
  (`compressors/nvfp4/helpers.py` `unpack_fp4_from_uint8`, `quantization/lifecycle/forward.py`
  `_dequantize`), its ModelOpt converter (`weight_scale_2 = 1 / weight_global_scale`), and the
  OCP Microscaling Formats spec v1.0 (E8M0). Decoding layer 0 `down_proj` of the same Qwen3-0.6B
  from the three public checkpoints in `goal/real_models.json` gives RMS 0.02624 (compressed-tensors
  NVFP4), 0.02624 (ModelOpt NVFP4) and 0.02622 (MXFP8).
- `GET /api/models/<id>/fingerprint` -> `{"version": int, "vector": [number, ...],
  "tensors": [{"name", "layer", "role", "descriptors", "profile"}, ...]}`, tensors in file order.
  - `layer` is the integer layer index from the name, or `null` (embeddings, output, final norm).
  - `role` is one of `embed`, `norm`, `attn_q`, `attn_k`, `attn_v`, `attn_o`, `ffn_gate`,
    `ffn_up`, `ffn_down`, `output`, `other`. HF and llama.cpp names for the same part give the
    same `layer` and `role`.
  - `descriptors` has finite numbers `rms`, `kurtosis` (excess), `outlier_fraction` (the
    fraction of weights with `|w| > 6 * rms`), and `spectral_decay` (2-D tensors: the fraction
    of squared spectral energy in the top 10% of singular values; `null` for 1-D).
  - `profile` is 32 finite numbers: the norm of each input channel (column), resampled to 32
    bins in order, so it records *where* the large channels are.
  - `vector` is a fixed-length summary of all of the above, the same length for every model of
    the same structure. It is deterministic and keeps absolute scale.
- `GET /api/analysis/distances` -> `{"models": [id, ...], "matrix": [[number, ...], ...],
  "metric": string}`: a symmetric matrix of finite distances over the fingerprints of all listed
  models, zero on the diagonal.
- `GET /api/models/<id>/terrain` -> `{"version": int, "hidden": int, "bins": int,
  "layers": [int, ...], "heights": [[number, ...], ...], "norms": [...], "summary": {...}}`:
  the whole-model terrain.
  - Shapes are in PyTorch order, `[out, in]` (a GGUF tensor's stored dimensions reversed).
  - `hidden` is the last dimension of the token embedding (role `embed`); without one, the most
    common dimension among the tensors with two or more dimensions.
  - `layers` lists the layer indices that have at least one counted tensor, ascending; `heights`
    has one row per entry of `layers`, each with `bins` numbers. `bins = min(64, hidden)`, and
    bin `b` holds the channels `floor(b * hidden / bins)` up to `floor((b + 1) * hidden / bins)`.
  - Counted tensors: those with a layer index, two or more dimensions and at least one dimension
    equal to `hidden`. Their hidden axis is axis 0 for roles `attn_o` and `ffn_down` (they write
    to the residual stream), otherwise the last axis if it equals `hidden`, otherwise the first
    axis that does. For each channel `c`, take all of the tensor's dequantized weights at index
    `c` on that axis.
  - `heights[i][b] = log10(max(sqrt(S / N), 1e-12))`, where over all counted tensors of layer
    `layers[i]` and all channels in bin `b`, `S` is the sum of squared weights and `N` their count.
  - Deterministic. Weights x10 raise every height by exactly 1. Streamed one tensor at a time,
    so a model larger than RAM works; cache it like the fingerprint.
  - `summary`: `{"median", "roughness", "depth_trend", "ridges", "steps", "norm_ridges"}`,
    computed from `heights` (and `norms` for `norm_ridges`; ridge `roles` and `layers` need the
    weights). Let `m_i` be the median of row `i` (the median of an even count is the mean of the
    middle two) and `L` the number of rows.
    - `median`: the median of all heights.
    - `roughness`: the population standard deviation, over all cells, of `heights[i][b] - m_i`.
    - `depth_trend`: the least-squares slope of `m_i` against `t_i = i / (L - 1)`, so it is the
      change in decades from the first layer to the last; `0` when `L == 1`.
    - `ridges`: let `e_b` be the median over rows of `heights[i][b] - m_i`. A ridge is a maximal
      run of adjacent bins `first..last` with every `e_b >= 0.15`. Each is `{"bins": [first,
      last], "channels": [floor(first * hidden / bins), floor((last + 1) * hidden / bins)],
      "height": max e_b in the run}`; at most 5, highest first.
    - `steps`: for `i >= 1` let `d_i = m_i - m_(i-1)`. A step is a `d_i` with `|d_i| >= 0.1` and
      `|d_i| >= 3 * median(|d|)`. Each is `{"after_layer": layers[i-1], "before_layer":
      layers[i], "jump": d_i}`; at most 3, largest `|jump|` first.
    - Each ridge also has `roles` and `layers`. Over the ridge's channels (all of its bins) and
      all layers, let `S_r` be the sum of squared weights from counted tensors of role `r`.
      Then `roles` is `{r: S_r / sum S}` for every role with `S_r > 0`; the values sum to 1.
      `layers` lists the (up to) 3 layer indices with the largest sum of squared weights over
      the ridge's channels, largest first.
    - `norm_ridges`: the `ridges` rule (without `roles` and `layers`) applied to the rows of
      `norms` that are not `null`; `[]` when there are none.
  - `norms`: one entry per entry of `layers`. The entry is `null` when that layer has no 1-D
    tensor of role `norm` and length `hidden`. Otherwise it is `bins` numbers:
    `log10(max(sqrt(S / N), 1e-12))` over all such norm tensors of the layer and the channels
    in the bin, as for `heights`.
  - `GET /api/models/<id>/terrain/cell?layer=<n>&bin=<b>` -> `{"layer", "bin", "channels":
    [lo, hi], "height", "tensors": [{"name", "role", "share"}, ...]}`. The tensors are the
    counted tensors of layer `n`. `share` is each tensor's sum of squared weights over the bin's
    channels, divided by the total; shares sum to 1, largest first. Unknown layer or bin: 404.
  - `GET /api/models/<id>/terrain/status` -> `{"state", "done", "total"}`, without starting any
    work. `state` is `"missing"` (not computed and not cached), `"computing"`, `"ready"` or
    `"error"`; `done` and `total` count the counted tensors, `0 <= done <= total`, and
    `done == total` when ready.
- **Cache.** The server keeps its disk cache in the directory named by the environment variable
  `MODEL_VIZ_CACHE` (a `--cache-dir` option may also set it), by default `~/.cache/model-viz`.
  Entries are keyed by the model's resolved path and file signature and the payload version, are
  never pickles, and a damaged entry is recomputed. A new server on the same cache directory
  serves a cached terrain without reading the model's weights.
- `GET /api/analysis/terrain-diff?a=<id>&b=<id>` -> `{"a", "b", "comparable": bool, ...}`. The
  terrains are comparable when `hidden`, `bins` and `layers` are equal. If they are, it adds:
  - `"diff": [[b - a per cell]]`;
  - `"mean_abs"` and `"max_abs"`: the mean and the maximum of `|diff|`;
  - `"top"`: up to 5 `{"layer", "bin", "channels", "diff"}`, largest `|diff|` first.

  Otherwise it adds `"reason"`, a string. `/compare` uses this to show where two copies of one
  model differ.
- `GET /view/<id>?layer=<n>` -> the model page showing only layer `n`'s tensors (the target of a
  click on the terrain). `GET /guide` -> the guide page, linked from `/view`, every `/view/<id>`
  and `/compare`.
- `GET /api/analysis/correlation` -> JSON list of `{"descriptor", "benchmark", "pearson",
  "spearman", "n", "p_value", "q_value", "partial_pearson"}`, one per (descriptor, benchmark)
  pair with at least 3 models having a score.
  - The descriptors `"std"` (the mean of the model's per-tensor `std`) and `"kurtosis"` (the
    mean of the per-tensor excess kurtosis) must be present, besides any others.
  - `p_value` is two-sided for the Pearson correlation. `q_value` is the Benjamini-Hochberg
    correction over all rows returned. `partial_pearson` is the Pearson correlation of the
    residuals after regressing both the descriptor and the score on log10 of the model's total
    parameter count; `null` when `n < 5`.
- `GET /api/analysis/mantel` -> JSON list of `{"benchmark", "r", "p_value", "n", "permutations"}`,
  one per benchmark with at least 4 scored models: the Pearson correlation between the pairwise
  fingerprint distances and the pairwise absolute score differences, with a permutation
  p-value from at least 999 permutations.

## Seeing the result

`goal_check.py` cannot judge whether a picture is good. `python3 goal/goal_check.py --gallery DIR`
saves the renders and viewer HTML it fetched, and `python goal/look.py` loads the viewer in a
headless browser (needs Playwright) and saves screenshots, plus any JavaScript errors. A change
to `render`, the terrain or the viewer is not done until someone has **opened** those images
next to `goal/reference/terrain.png`, with both in the pull request. Look at a real model too
(`look.py --models-dir` on a real file, when one is available): synthetic models are tiny and
always look rough. When a criterion is a matter of taste, such as choosing `E` or the hue,
write `NEEDS-HUMAN: <what to judge>` in your report (agents cannot add labels); do not decide it.

## Not in `goal_check.py` (maintainer-run, still in scope)

The check uses small synthetic files built with the standard library, so some things it cannot
test. They are still required:

- **K-quants and IQ types** (Q2_K to Q6_K, IQ*), **Q4_1, Q5_0, Q5_1.** The check covers Q8_0,
  Q4_0, BF16, F16, FP8, NVFP4 and MXFP8 only. Cross-check the rest against the `gguf` Python
  package (or llama.cpp) on slices of real files before trusting them.
- **Real files.** The maintainer's Nemotron-3.5-Bolt Q4_K_M GGUF must read completely, with
  finite statistics for all 720 tensors. So must the three small public NVFP4 and MXFP8
  checkpoints in `goal/real_models.json`, and the maintainer's local laguna-s-nvfp4 (NVFP4) and
  GLM-5.3-Flash-FP4-Local (MXFP8 and NVFP4, plus the undocumented `csf32` scales, which may stay
  errors) must open as one model each. `python3 goal/real_check.py --python .venv/bin/python
  --fetch --dir /tmp/real` downloads the models listed in `goal/real_models.json` and checks
  them (listing, every tensor, shape, fingerprint, terrain, three renders, peak memory). The
  maintainer runs it; a failure there becomes an issue and outranks every other gap.
- **Memory.** Fingerprinting a model larger than RAM keeps memory flat, one tensor at a time.
- **Speed on a real model.** The Nemotron targets under "Fast enough to use": page under 2 s,
  terrain cold under 30 s, under 1 s after a restart. G24 checks the shape of this (header-only
  page, progress, disk cache) on a synthetic file; only the real file shows the speed.
- **Whether the explanations help.** G26 checks that the guide, findings and hover exist. Whether
  a newcomer can read a terrain with them is a `needs-human` call: show the screenshots.
- **Whether the explanations are true.** G30 checks that each feature has its section, label and
  sources, but not that the text is faithful to `goal/reference/interpretation.md`. A reviewer
  compares them claim by claim. A claim that file does not support is a defect, even if it
  sounds right.
- **Enough models.** The claim "shape predicts ability" needs 20 or more real models from
  several families with benchmark scores. The check proves the method, not the finding.

## Rules for the factory

- `GOAL.md` and `goal/` belong to the maintainer. A change that edits them is rejected.
- Build the smallest next step that moves an outcome from FAIL to PASS, one pull request at a
  time. Keep the rest of the contract in mind so later steps do not have to undo earlier ones.
- Passing the checks is not the finish line; "What I mean" is. If the code passes a check but
  misses "What I mean", file that as an issue. Never close it as out of scope or harmless.
- Do not make a check pass by special-casing the synthetic files. The check varies the data.
- At `GOAL: N/N`, check the result against "What I mean" with the gallery. If it falls short,
  file the gap. If it does not, stop and report. Do not hunt for unrelated bugs or polish.
