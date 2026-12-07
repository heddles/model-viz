# Weight insights for one tensor

What the **Selected layer / tensor** inspector computes from a tensor's weights alone (no data, no activations), what each
number may be taken to mean, and where it comes from. Code: `src/model_viz/insights.py`; API:
`GET /api/models/{id}/insights?tensor=NAME` (computed on demand, cached in memory and on disk, never part of `/view` or
`/inspect`). Every reading is a measurement of this tensor, not of what the model does. As in the whole-model reference,
**large is not the same as important**, and nothing here is a measure of capability or accuracy.

| Card | What is computed | Basis | Confidence label shown |
|---|---|---|---|
| 1 What this tensor does | which functional unit a row, a column, a stripe and a band are for this matrix (heads, key neurons, value vectors, residual channels, tokens) | Elhage et al. 2021; Geva et al. 2021 | architecture facts; feed-forward reading is an analogy for SwiGLU |
| 2 Spectral health | singular values; stable rank `‖W‖²_F/σ₁²`; entropy effective rank `exp(-Σ pᵢ ln pᵢ)`, `pᵢ=σᵢ²/Σσⱼ²`; energy in the top 10% of directions; directions above the noise edge; power-law exponent α | Martin & Mahoney 2021 | α reading: plausible |
| 3 Structure | attention: per-head weight size (q/k/v rows, o columns, grouped-query aware); feed-forward: neuron and channel weight size, near-silent neurons, hot channels; norm gains: outlier channels | Elhage 2021; Geva 2021; Kovaleva 2021 | head size is not importance: not known |
| 4 Outliers | top spikes with exact `[row, col]`, isolation, super-weight candidate (`down_proj`), quantization clipping heuristic, log histogram with bell-curve reference | Yu 2024; Dettmers 2022 | candidate and risk: plausible |

## Method notes and limits

* **Spectrum.** `W^T W` (smaller side) is formed in float64 from float32 chunks. Up to 1024 directions its eigenvalues are
  exact; above that the top 128 are found by randomized subspace iteration (fixed seed, 2 power iterations) and the rest
  of the energy is spread evenly, so effective rank and "top 10%" are labelled estimates. Largest Qwen2.5-3B matrix
  (11008×2048): about 0.3 s. Tensors above 64 million weights (a 150k-token embedding) are skipped, not half-computed.
* **α.** The eigenvalue density is `ρ(λ) ~ λ^-α`, `λ=σ²`. α is the Clauset–Shalizi–Newman continuous maximum-likelihood
  estimate above an `xmin` chosen by the smallest Kolmogorov–Smirnov distance (at least 10 tail points, at least 32
  directions). It is noisy for small tails. Bands used: α<2 over-concentrated (very heavy tail); 2–4 well-correlated;
  4–6 weakly correlated; >6 near-random bulk. Martin & Mahoney's commonly cited well-trained range is about 2–6 with a
  loose upper bound that depends on the matrix's aspect ratio, and 70–80% of the layers they measured fell in (2, 4);
  they use α to compare layers and models within a family. It is not a quality score.
* **Noise edge.** A matrix of iid noise with the same overall scale has largest singular value about
  `s(√m+√n)`, `s²=‖W‖²_F/(mn)` (the Marchenko–Pastur edge). Singular values above it are directions that stand out
  from noise.
* **Heads.** Row blocks (q, k, v) or column blocks (o) from the model's own head groups (`config.json`; grouped-query
  attention gives fewer key/value heads). Per block: RMS relative to the median block, peak ÷ RMS, share of energy.
* **Feed-forward memories.** `gate`/`up` are `[d_ff, d_model]`: a row is a key neuron reading the residual stream, a column
  a residual input channel. `down` is `[d_model, d_ff]`: a column is a value vector (what one neuron writes), a row a
  residual output channel. Near-silent: weight size under 5% of the median neuron. Hot channel: above 4× the median.
* **Super-weight candidate.** Only for `down_proj`: the top spike is at least 20× the tensor RMS and at least 8× the RMS
  of its own row and of its own column (isolated). Yu et al. found such single weights in an early layer's `down_proj`
  of several model families; removing one collapsed text generation and shifted probability mass to stopwords, and
  preserving it lets round-to-nearest quantization use much larger blocks. We only see weights, so a candidate is not
  proof of a massive activation, and not every model has one.
* **Quantization clipping heuristic.** With one absmax scale for the tensor the step is `max|w|/7` (INT4) or `max|w|/127`
  (INT8). INT4 verdict: how much farther out the largest weight is than a bell curve of the same size would give
  (`max/RMS ÷ √(2 ln N)`: under 1.6 low, under 3.5 moderate, else high). INT8 verdict: the step as a multiple of the typical
  weight (under 0.15 low, under 0.5 moderate, else high). Thresholds are heuristics, not measurements of accuracy loss.
  Block-wise scales (Q4_K, AWQ-style) isolate outliers and lower the risk.

## Sources

* Martin & Mahoney. *Implicit self-regularization in deep neural networks: evidence from random matrix theory and
  implications for learning.* JMLR 22(165), 2021. And *Predicting trends in the quality of state-of-the-art neural
  networks without access to training or testing data.* Nature Communications 12, 4122, 2021.
* Clauset, Shalizi, Newman. *Power-law distributions in empirical data.* SIAM Review 51(4), 2009.
* Elhage et al. *A Mathematical Framework for Transformer Circuits.* Anthropic, 2021.
* Geva, Schuster, Berant, Levy. *Transformer Feed-Forward Layers Are Key-Value Memories.* EMNLP 2021.
* Yu, Wang, Shan, Reed, Wan. *The Super Weight in Large Language Models.* arXiv:2411.07191, 2024.
* Dettmers, Lewis, Belkada, Zettlemoyer. *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale.* NeurIPS 2022.
* Kovaleva et al. *BERT Busters: Outlier Dimensions that Disrupt Transformers.* Findings of ACL 2021.
