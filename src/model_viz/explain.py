"""What the terrain's features mean. All text is data, taken from goal/reference/interpretation.md.

Nothing here may claim more than that file. Where it is silent the label is "not known".
"""

from __future__ import annotations

WE, PL, NK = "well established", "plausible", "not known"
LABELS = (WE, PL, NK)

SOURCES: dict[str, dict[str, str]] = {
    "int8": {"text": "LLM.int8()", "url": "https://arxiv.org/abs/2208.07339"},
    "massive": {"text": "Massive Activations", "url": "https://arxiv.org/abs/2402.17762"},
    "sinks": {"text": "Attention Sinks", "url": "https://arxiv.org/abs/2309.17453"},
    "quantizable": {"text": "Quantizable Transformers", "url": "https://arxiv.org/abs/2306.12929"},
    "bert": {"text": "BERT Busters", "url": "https://arxiv.org/abs/2105.06990"},
    "superweight": {"text": "Super Weight", "url": "https://arxiv.org/abs/2411.07191"},
    "awq": {"text": "AWQ", "url": "https://arxiv.org/abs/2306.00978"},
    "smoothquant": {"text": "SmoothQuant", "url": "https://arxiv.org/abs/2211.10438"},
    "rogue": {"text": "Rogue Dimensions", "url": "https://arxiv.org/abs/2109.04404"},
    "curse": {"text": "Curse of Depth", "url": "https://arxiv.org/abs/2502.05795"},
    "deeper": {"text": "Deeper Layers", "url": "https://arxiv.org/abs/2403.17887"},
    "martin": {"text": "Martin, Peng & Mahoney", "url": "https://doi.org/10.1038/s41467-021-24025-8"},
    "intrinsic": {"text": "Intrinsic Dimensionality", "url": "https://arxiv.org/abs/2012.13255"},
    "huref": {"text": "HuRef", "url": "https://arxiv.org/abs/2312.04828"},
}

GROUND_RULES = [
    "Weights, not activations. The terrain measures the size of the stored weights. Most of the "
    "research cited here measures activations. A feature in the weights is consistent with an "
    "activation effect, not proof of it.",
    "Big is not the same as important. Large dimensions can dominate a measurement without being "
    "what the model relies on most. A ridge is called large, not important.",
    "Not a capability score. Nothing on the terrain measures how capable or accurate a model is. "
    "Whether shapes predict benchmark results is tested by /api/analysis/correlation and "
    "/api/analysis/mantel (analysis, unreliable below 10 models).",
]

LABEL_DEFS = {
    WE: "several independent papers, across model families.",
    PL: "follows from established results, but not shown for this measurement.",
    NK: "no good evidence either way.",
}

# check: (link text, href). Hrefs are contract URLs; some endpoints may not be on every server yet.
FEATURES: dict[str, dict] = {
    "ridges": {
        "title": "Ridges: a few channels that are large in many layers",
        "see": "A narrow band, running front to back, that stands above the rest of each layer (summary ridges).",
        "known": "Large transformers develop a few hidden dimensions with extreme values, in the same "
                 "dimensions across layers and tokens. In OPT-6.7B they are concentrated in about 6 of "
                 "the hidden dimensions, and zeroing them (about 0.1% of features) degrades perplexity "
                 "by 600-1000%. The effect is also visible in the weights (outlier dimensions appear as "
                 "high-magnitude LayerNorm gains). Found in several model families, not always.",
        "known_label": WE,
        "may_mean": "These channels are consistent with activation outliers that the model likely leans on in many layers.",
        "label": PL,
        "not_mean": "Not that the model is better or worse. Ridges are a property of how large "
                    "transformers train, found in strong and weak models alike.",
        "not_mean_label": None,
        "check": [("Pick a model, then read which roles and layers make up each ridge (summary ridges[k].roles and .layers)", "/view"),
                  ("Cell breakdown: /api/models/<id>/terrain/cell?layer=<n>&bin=<b>", "/view"),
                  ("Compare a quantized copy and see whether the ridge cells change most", "/compare")],
        "check_text": "A ridge carried by ffn_down in early layers matches the super-weight pattern.",
        "sources": ["int8", "massive", "sinks", "quantizable", "bert", "superweight", "awq", "smoothquant"],
    },
    "norms": {
        "title": "Norm-gain band: the outlier channels in the normalization weights",
        "see": "The per-channel size of each layer's normalization gains (norms), drawn as a thin band "
               "alongside the terrain, with its own ridges (summary norm_ridges).",
        "known": "Outlier dimensions show up directly as large LayerNorm scale factors in the same "
                 "positions across layers (BERT-family). Pre-LN models scale each layer's input by these gains.",
        "known_label": WE,
        "may_mean": "A norm ridge at the same channels as a weight ridge is stronger evidence of an outlier dimension than either alone.",
        "label": PL,
        "not_mean": "Not capability. A model without norm ridges is not \"cleaner\".",
        "not_mean_label": None,
        "check": [("Look at the norm band under the terrain and compare its ridges with the weight ridges (norms, norm_ridges): /api/models/<id>/terrain", "/view#norm-band")],
        "sources": ["bert"],
    },
    "roughness": {
        "title": "Roughness: how unevenly the model uses its width",
        "see": "How much the land varies across channels within each layer (summary roughness). "
               "A smooth model spreads its weight size evenly; a rough one concentrates it.",
        "known": "Representations in trained transformers are anisotropic: dominated by a few "
                 "dimensions, which are not the dimensions that matter most for behaviour.",
        "known_label": WE,
        "may_mean": "A rougher model has larger outliers relative to the rest, so it is likely more sensitive to aggressive quantization.",
        "label": PL,
        "not_mean": "Whether roughness relates to quality. Two good models can differ greatly.",
        "not_mean_label": NK,
        "check": [("Compare roughness of two models", "/compare")],
        "sources": ["rogue"],
    },
    "depth": {
        "title": "Depth trend: weights growing or shrinking from first layer to last",
        "see": "The land rising or falling front to back (summary depth_trend, in decades).",
        "known": "In pre-norm transformers the variance of the residual stream grows with depth, "
                 "so deep blocks behave closer to the identity. Many deep layers can be removed "
                 "with little loss after a small repair fine-tune. (Activations, Pre-LN models.)",
        "known_label": WE,
        "may_mean": "Later layers with larger weights may be compensating for a larger residual stream, since they have to write more to change it.",
        "label": PL,
        "not_mean": "What a particular slope says about a particular model's quality. Treat it as architecture and training recipe.",
        "not_mean_label": NK,
        "check": [("Compare depth trend of two models", "/compare")],
        "sources": ["curse", "deeper"],
    },
    "steps": {
        "title": "Steps: a sudden change between two adjacent layers",
        "see": "The level jumping between layer N and N+1 (summary steps).",
        "known": "The reference gives no published result for steps, only what a step usually means.",
        "known_label": NK,
        "may_mean": "The architecture usually changes there: a different block type, width, shared or interleaved layers, or a section trained differently.",
        "label": PL,
        "not_mean": "Quality. There is no published result linking such steps to capability.",
        "not_mean_label": NK,
        "check": [("Check the model's config and tensor shapes for those layers via /view/<id>?layer=N", "/view")],
        "sources": [],
    },
    "level": {
        "title": "Level: the overall weight size",
        "see": "The median height (summary median, shown as an RMS number); on /compare, how high one model stands above another.",
        "known": "Overall weight scale is set by the training recipe: initialization, weight decay, normalization and parameterization.",
        "known_label": WE,
        "may_mean": "The overall weight scale is set by the training recipe (initialization, weight decay, normalization, parameterization).",
        "label": WE,
        "not_mean": "Quality. Norm-based measures can track accuracy among well-trained models but fail to "
                    "tell well-trained from poorly trained ones. Comparing levels between families says little.",
        "not_mean_label": None,
        "check": [("Put two models on one shared height axis", "/compare")],
        "sources": ["martin"],
    },
    "similar": {
        "title": "Similar terrains: copies, quantizations and fine-tunes",
        "see": "Two terrains that look alike, and a small distance on /compare.",
        "known": "Quantized copies change little under Q8_0 and Q4_0. Fine-tuning moves a model very "
                 "little in parameter space, so expect a fine-tune's terrain to sit almost on its base. "
                 "Caveat: permuting hidden dimensions or rotating weights changes the weights without "
                 "changing behaviour, so a disguised copy can look different.",
        "known_label": WE,
        "may_mean": "Similar terrains suggest shared lineage.",
        "label": WE,
        "not_mean": "Different terrains do not prove independence.",
        "not_mean_label": None,
        "check": [("Compare two models", "/compare")],
        "sources": ["intrinsic", "huref"],
    },
    "quantization": {
        "title": "Where quantization changed the model",
        "see": "On /compare of two copies of one model (for example F16 and Q4), the cells whose height changed (/api/analysis/terrain-diff).",
        "known": "That difference is measured on this model, not inferred from a paper.",
        "known_label": None,
        "may_mean": "Measured on this model: large changes concentrated on ridge cells are consistent with the outlier literature.",
        "label": PL,
        "not_mean": "The size of the accuracy loss. Measuring that needs benchmark runs.",
        "not_mean_label": None,
        "check": [("Open the difference map on /compare", "/compare"),
                  ("Raw difference: /api/analysis/terrain-diff?a=<id>&b=<id>", "/compare")],
        "sources": ["int8", "massive"],
    },
    "spectral": {
        "title": "Spectral decay (in the fingerprint)",
        "see": "How much of a weight matrix's energy sits in its top singular values (spectral_decay).",
        "known": "Heavy-tailed spectral metrics track the quality of trained models within a family, "
                 "and can tell well-trained from poorly trained models where norm-based metrics cannot. "
                 "Not established across families, and not as a benchmark predictor.",
        "known_label": WE,
        "may_mean": "Within one family, heavy-tailed spectral metrics track the quality of trained models.",
        "label": WE,
        "not_mean": "Not established across families, and not as a benchmark predictor.",
        "not_mean_label": None,
        "check": [("Read spectral_decay in the model's fingerprint", "/view")],
        "sources": ["martin"],
    },
}
