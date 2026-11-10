# What the terrain's features mean

Maintainer-owned, like the rest of `goal/`. This is the source for every explanation the
viewer gives: the `/guide` page, the findings next to a terrain, and hover text. Do not
add a claim that is not here. If the viewer needs to say something this file does not cover,
say "not known" and file an issue so the maintainer can extend this file.

Citations were checked against the papers (arXiv, journal pages) on 2026-11-10.

## Ground rules

1. **Weights, not activations.** The terrain measures the size of the stored weights. Most of
   the research below measures *activations*, the values flowing through the model while it
   runs. The two are linked (the papers below trace activation outliers back to particular
   weights), but a feature in the weights is *consistent with* an activation effect, not proof
   of it. Say so wherever a finding leans on activation research.
2. **Big is not the same as important.** Large dimensions can dominate a measurement without
   being what the model relies on most (Timkey & van Schijndel, 2021). Call a ridge "large",
   never "important", unless the claim is backed by a source below.
3. **Not a capability score.** Nothing on the terrain measures how capable or accurate a model
   is. The one weight-only signal with published evidence of tracking quality is spectral
   (Martin, Peng & Mahoney, 2021), and only for comparing models within one family. Whether
   this project's shapes predict benchmark results is what `/api/analysis/correlation` and
   `/api/analysis/mantel` test, unreliable below 10 models.
4. **Every explanation carries a confidence label**, exactly one of:
   - **Well established**: several independent papers, across model families.
   - **Plausible**: follows from established results, but not shown for this measurement.
   - **Not known**: no good evidence either way. Say it plainly.

## Ridges: a few channels that are large in many layers

**What you see.** A narrow band, running front to back, that stands above the rest of each
layer (summary `ridges`).

**What is known (Well established, for activations).**
- Large transformers develop a few hidden dimensions with extreme values. They sit in the same
  dimensions across layers and tokens. In OPT-6.7B they affect every layer and are
  concentrated in about 6 of the hidden dimensions. Zeroing them (about 0.1% of features)
  degrades perplexity by 600-1000%. They are why plain 8-bit quantization fails at that
  scale. [LLM.int8()]
- A handful of "massive activations", up to 100,000 times larger than the rest, stay nearly
  fixed across inputs and act like bias terms the model relies on. They are tied to attention
  being drawn to particular tokens. Zeroing four of them in Llama-2-7B collapses the model.
  [Massive Activations]
- Many attention heads learn to "do nothing" by attending to a few initial tokens (attention
  sinks), and this behaviour is what creates the strong outliers. [Attention Sinks; Quantizable
  Transformers]
- The effect is visible in the weights too. Outlier dimensions appear as high-magnitude
  LayerNorm gains and biases, in the same positions across layers. They appear early in
  pre-training, and disabling them sharply hurts the model. [BERT Busters]
- A single "super weight" in an early layer's `mlp.down_proj` can produce a massive
  activation. Pruning it destroys text generation in Llama-7B. [Super Weight] A later community
  report says this does not hold for every model, so present it as "found in several model
  families", not "always".

**What a ridge may mean for this model (Plausible).** These channels likely carry signals the
model leans on in many layers. They are also where low-bit quantization does the most damage
unless they are protected. Protecting them is what quantization methods do:
- AWQ keeps or rescales the ~0.1-1% of salient channels. [AWQ]
- SmoothQuant moves the outliers' difficulty from activations into weights. [SmoothQuant]
- llama.cpp's mixed formats keep some tensors at higher precision. In the maintainer's
  Nemotron Q4_K_M file, half of `attn_v` and half of `ffn_down` tensors are Q6_K, the
  embeddings Q8_0 and every norm F32. That is read from the file, not from a paper.

**How to check it here.** Ask which roles and layers make up the ridge (summary `ridges[k]
.roles` and `.layers`). Then open those tensors: a ridge carried by `ffn_down` in early layers
matches the super-weight pattern. Compare a quantized copy and see whether the ridge cells
change most.

**What it does not mean.** Not that the model is better or worse. Ridges are a property of how
large transformers train, found in strong and weak models alike.

## Norm-gain band: the outlier channels in the normalization weights

**What you see.** The per-channel size of each layer's normalization gains (`norms`), drawn as
a thin band alongside the terrain, with its own ridges (summary `norm_ridges`).

**What is known (Well established for BERT-family models, Plausible for current LLMs).**
Outlier dimensions show up directly as large LayerNorm scale factors in the same positions
across layers. Changing them sharply hurts the model. [BERT Busters] Pre-LN models scale each
layer's input by these gains, so a large gain amplifies that channel on every read.

**What it may mean (Plausible).** A norm ridge at the same channels as a weight ridge is
stronger evidence of an outlier dimension than either alone.

**What it does not mean.** Not capability. A model without norm ridges is not "cleaner".

## Roughness: how unevenly the model uses its width

**What you see.** How much the land varies across channels within each layer (summary
`roughness`). A smooth model spreads its weight size evenly; a rough one concentrates it.

**What is known (Well established that representations are anisotropic).** Representations in
trained transformers are dominated by a few dimensions. Similarity measures are often
controlled by 1-3 of them, which are not the dimensions that matter most for the model's
behaviour. [Rogue Dimensions]

**What it may mean (Plausible).** A rougher model has larger outliers relative to the rest, so
it is likely more sensitive to aggressive quantization.

**What it does not mean (Not known).** Whether roughness relates to quality. Two good models can
differ greatly. In this project's own measurement, Mistral-7B was smooth and Nemotron-3.5-Bolt
about five times rougher. That reflects their recipes and architectures, not a ranking.

## Depth trend: weights growing or shrinking from first layer to last

**What you see.** The land rising or falling front to back (summary `depth_trend`, in decades).

**What is known (Well established for activations in Pre-LN models).**
- In pre-norm transformers, the variance of the residual stream grows with depth. Deep blocks
  then behave closer to the identity, which makes many of them less effective. [Curse of Depth]
- Many deep layers can be removed with little loss, up to about half in some open models,
  after a small repair fine-tune. [Deeper Layers]

**What it may mean (Plausible).** Later layers with larger weights may be compensating for a
larger residual stream, since they have to write more to change it.

**What it does not mean (Not known).** What a particular slope says about a particular model's
quality. Treat it as architecture and training recipe.

## Steps: a sudden change between two adjacent layers

**What you see.** The level jumping between layer N and N+1 (summary `steps`).

**What it usually means (Plausible).** The architecture changes there: a different block type
(hybrid attention and state-space designs), a different width, shared or interleaved layers,
or a section initialized or trained differently. Check the model's config and tensor shapes
for those layers, via `/view/<id>?layer=N`.

**What it does not mean (Not known).** Quality. There is no published result linking such
steps to capability.

## Level: the overall weight size

**What you see.** The median height (summary `median`, shown as an RMS number); on `/compare`,
how high one model stands above another.

**What it means (Well established, in general terms).** Overall weight scale is set by the
training recipe: initialization, weight decay, normalization and parameterization.

**What it does not mean.** Quality. Norm-based measures can track accuracy among well-trained
models but fail to tell well-trained from poorly trained ones. [Martin, Peng & Mahoney]
Comparing levels between families says little.

## Similar terrains: copies, quantizations and fine-tunes

**What you see.** Two terrains that look alike, and a small distance on `/compare`.

**What is known.**
- **Quantized copies** (Well established for this project): the terrain changes little under
  Q8_0 and Q4_0. G20 requires a Q8_0 copy to differ by less than 5% of the gap to an
  unrelated model, and a Q4_0 copy by less than 15%.
- **Fine-tunes** (Well established): fine-tuning moves a model very little in parameter
  space. Its changes have a low intrinsic dimension [Intrinsic Dimensionality], and the
  direction of a model's parameters stays stable through fine-tuning, RLHF and continued
  pre-training, so the weights identify the base model. [HuRef] Expect a fine-tune's terrain to
  sit almost on its base.
- **Caveat** (Well established): permuting hidden dimensions or rotating weight matrices
  changes the weights without changing behaviour. A disguised copy can therefore look
  different. [HuRef] Similar terrains suggest shared lineage; different terrains do not
  prove independence.

## Where quantization changed the model

**What you see.** On `/compare` of two copies of one model (for example F16 and Q4), the cells
whose height changed (`/api/analysis/terrain-diff`).

**What it means.** That difference is measured on this model, not inferred from a paper, so say
"measured". Large changes concentrated on ridge cells are consistent with the outlier
literature above (Plausible).

**What it does not mean.** The size of the accuracy loss. Measuring that needs benchmark runs.

## Spectral decay (in the fingerprint)

**What it is.** How much of a weight matrix's energy sits in its top singular values
(`spectral_decay`).

**What is known (Well established, within a family).** Heavy-tailed spectral metrics track the
quality of trained models within a family. They can tell well-trained from poorly trained
models where norm-based metrics cannot, without any training or test data. [Martin, Peng &
Mahoney] Not established across families, and not as a benchmark predictor.

## Sources

- [LLM.int8()] Dettmers, Lewis, Belkada, Zettlemoyer. *LLM.int8(): 8-bit Matrix Multiplication
  for Transformers at Scale.* NeurIPS 2022. https://arxiv.org/abs/2208.07339
- [Massive Activations] Sun, Chen, Kolter, Liu. *Massive Activations in Large Language Models.*
  COLM 2024. https://arxiv.org/abs/2402.17762
- [Attention Sinks] Xiao, Tian, Chen, Han, Lewis. *Efficient Streaming Language Models with
  Attention Sinks.* ICLR 2024. https://arxiv.org/abs/2309.17453
- [Quantizable Transformers] Bondarenko, Nagel, Blankevoort. *Quantizable Transformers: Removing
  Outliers by Helping Attention Heads Do Nothing.* NeurIPS 2023. https://arxiv.org/abs/2306.12929
- [BERT Busters] Kovaleva, Kulshreshtha, Rogers, Rumshisky. *BERT Busters: Outlier Dimensions
  that Disrupt Transformers.* Findings of ACL 2021. https://arxiv.org/abs/2105.06990
- [Super Weight] Yu, Wang, Shan, Reed, Wan. *The Super Weight in Large Language Models.* 2024.
  https://arxiv.org/abs/2411.07191
- [AWQ] Lin, Tang, et al. *AWQ: Activation-aware Weight Quantization for LLM Compression and
  Acceleration.* MLSys 2024. https://arxiv.org/abs/2306.00978
- [SmoothQuant] Xiao, Lin, Seznec, Wu, Demouth, Han. *SmoothQuant: Accurate and Efficient
  Post-Training Quantization for Large Language Models.* ICML 2023. https://arxiv.org/abs/2211.10438
- [Rogue Dimensions] Timkey, van Schijndel. *All Bark and No Bite: Rogue Dimensions in
  Transformer Language Models Obscure Representational Quality.* EMNLP 2021.
  https://arxiv.org/abs/2109.04404
- [Curse of Depth] Sun, Song, Li, Yin, Zheng, Liu. *The Curse of Depth in Large Language
  Models.* 2025. https://arxiv.org/abs/2502.05795
- [Deeper Layers] Gromov, Tirumala, Shapourian, Glorioso, Roberts. *The Unreasonable
  Ineffectiveness of the Deeper Layers.* ICLR 2025. https://arxiv.org/abs/2403.17887
- [Martin, Peng & Mahoney] *Predicting trends in the quality of state-of-the-art neural networks
  without access to training or testing data.* Nature Communications 12, 2021.
  https://doi.org/10.1038/s41467-021-24025-8
- [Intrinsic Dimensionality] Aghajanyan, Zettlemoyer, Gupta. *Intrinsic Dimensionality Explains
  the Effectiveness of Language Model Fine-Tuning.* ACL 2021. https://arxiv.org/abs/2012.13255
- [HuRef] Zeng et al. *HuRef: HUman-REadable Fingerprint for Large Language Models.* NeurIPS
  2024. https://arxiv.org/abs/2312.04828
