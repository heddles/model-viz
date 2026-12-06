/* Layer inspector readouts, loaded on demand from /api/models/{id}/insights and never blocking the page: four KPI tiles,
   three small charts, outlier pills, and the longer explanations in a closed drawer. Methods and sources: docs/weight-insights.md
   (Martin & Mahoney 2021 spectrum; Elhage et al. 2021 heads; Geva et al. 2021 feed-forward memories; Yu et al. 2024 super weights;
   Dettmers et al. 2022 outliers). Every reading describes this tensor's weights; large is not the same as important. */
(function () {
  "use strict";
  var MV = window.MV, app = document.getElementById("app");
  if (!MV || !app) return;
  var S = MV.state, esc = MV.esc, fmt = MV.fmt;
  var url = (app.getAttribute("data-inspect-url") || "").replace(/\/inspect$/, "/insights");
  var ticket = 0, memo = {};
  var C = { data: "#58d0c8", bar: "#566379", hi: "#e8c26a", ref: "#c9d1db", axis: "#566174", grid: "#1b2430", text: "#8a96a6", pin: "#ff5fa8" };

  function pct(x) { return (x * 100 >= 10 ? Math.round(x * 100) : (x * 100).toFixed(1)) + "%"; }
  function times(x) { return x == null ? "n/a" : (x >= 100 ? Math.round(x) : x >= 10 ? x.toFixed(0) : x.toFixed(1)) + "×"; }
  function el(id) { return document.getElementById(id); }
  function info(id, label, html) {
    return '<span class="info-wrap"><button type="button" class="info" aria-label="About ' + esc(label) + '" aria-expanded="false" aria-controls="' + id +
      '">?</button><span class="info-pop" id="' + id + '" role="note" hidden>' + html + "</span></span>";
  }
  function svg(w, h, inner, label) { return '<svg class="chart" viewBox="0 0 ' + w + " " + h + '" width="100%" role="img" aria-label="' + esc(label) + '">' + inner + "</svg>"; }
  function tx(x, y, t, o) {
    o = o || {};
    return '<text x="' + x.toFixed(1) + '" y="' + y.toFixed(1) + '" fill="' + (o.fill || C.text) + '" font-size="' + (o.size || 10) + '" text-anchor="' + (o.anchor || "start") + '"' +
      (o.rot ? ' transform="rotate(-90 ' + x.toFixed(1) + " " + y.toFixed(1) + ')"' : "") + ">" + esc(t) + "</text>";
  }
  function decades(lo, hi) { var t = [], e; for (e = Math.ceil(Math.log10(lo)); e <= Math.floor(Math.log10(hi)); e++) t.push(Math.pow(10, e)); return t; }
  function tick(v) { return v >= 1000 || v < 0.01 ? v.toExponential(0).replace("e+", "e") : String(+v.toPrecision(2)); }
  function conf(c) { return '<span class="conf" data-c="' + esc(c) + '">' + esc(c) + "</span>"; }

  /* ---- charts -------------------------------------------------------------------------------------- */
  function spectrumChart(sp) {
    var W = 360, H = 200, L = 40, R = 10, T = 12, B = 34, pw = W - L - R, ph = H - T - B;
    var rk = sp.chart.rank, sg = sp.chart.sigma, xmax = Math.max(rk[rk.length - 1], 2);
    var ymax = Math.max.apply(null, sg.concat([sp.noise_edge_sigma])) * 1.3;
    var ymin = Math.max(Math.min.apply(null, sg.filter(function (v) { return v > 0; })) * 0.7, ymax * 1e-5);
    var X = function (r) { return L + Math.log(r) / Math.log(xmax) * pw; };
    var Y = function (v) { return T + (Math.log(ymax) - Math.log(Math.max(v, ymin))) / (Math.log(ymax) - Math.log(ymin)) * ph; };
    var g = "";
    decades(ymin, ymax).forEach(function (v) { g += '<line x1="' + L + '" x2="' + (W - R) + '" y1="' + Y(v).toFixed(1) + '" y2="' + Y(v).toFixed(1) + '" stroke="' + C.grid + '"/>' + tx(L - 5, Y(v) + 3, tick(v), { anchor: "end" }); });
    decades(1, xmax).forEach(function (v) { g += tx(X(v), T + ph + 13, tick(v), { anchor: "middle" }); });
    if (sp.noise_edge_sigma > ymin && sp.noise_edge_sigma < ymax) g += '<line x1="' + L + '" x2="' + (W - R) + '" y1="' + Y(sp.noise_edge_sigma).toFixed(1) + '" y2="' + Y(sp.noise_edge_sigma).toFixed(1) + '" stroke="' + C.hi + '" stroke-dasharray="5 4"/>';
    var er = Math.min(Math.max(sp.effective_rank, 1), xmax);
    g += '<line x1="' + X(er).toFixed(1) + '" x2="' + X(er).toFixed(1) + '" y1="' + T + '" y2="' + (T + ph) + '" stroke="' + C.ref + '" stroke-dasharray="2 3" opacity=".7"/>';
    g += '<polyline points="' + rk.map(function (r, k) { return X(r).toFixed(1) + "," + Y(sg[k]).toFixed(1); }).join(" ") + '" fill="none" stroke="' + C.data + '" stroke-width="2"/>';
    rk.forEach(function (r, k) { g += '<circle cx="' + X(r).toFixed(1) + '" cy="' + Y(sg[k]).toFixed(1) + '" r="7" fill="transparent"><title>' + esc("direction " + r + ": σ = " + fmt(sg[k], 3)) + "</title></circle>"; });
    g += tx(L + pw / 2, H - 4, "direction number (log)", { anchor: "middle" }) + tx(10, T + ph / 2, "singular value (log)", { anchor: "middle", rot: true });
    return svg(W, H, g, "Singular value spectrum on log-log axes");
  }
  function headBars(st) {
    var W = 360, H = 200, L = 34, R = 8, T = 12, B = 32, pw = W - L - R, ph = H - T - B, n = st.heads.length;
    var mx = Math.max(1.2, Math.max.apply(null, st.heads.map(function (x) { return x.rel_rms; })) * 1.1), bw = Math.min(26, pw / n * .72);
    var Y = function (v) { return T + (mx - v) / mx * ph; }, g = "";
    [0, 1, 2, 3].filter(function (v) { return v <= mx; }).forEach(function (v) {
      g += '<line x1="' + L + '" x2="' + (W - R) + '" y1="' + Y(v).toFixed(1) + '" y2="' + Y(v).toFixed(1) + '" stroke="' + (v === 1 ? C.axis : C.grid) + '"' + (v === 1 ? ' stroke-dasharray="4 3"' : "") + "/>" + tx(L - 5, Y(v) + 3, v + "×", { anchor: "end" });
    });
    st.heads.forEach(function (x, i) {
      var cx = L + (i + .5) / n * pw, col = i === st.strongest ? C.hi : C.bar;
      g += '<rect x="' + (cx - bw / 2).toFixed(1) + '" y="' + Y(x.rel_rms).toFixed(1) + '" width="' + bw.toFixed(1) + '" height="' + Math.max(1, ph - (Y(x.rel_rms) - T)).toFixed(1) + '" rx="2" fill="' + col + '"><title>' +
        esc(st.label + " " + x.index + ": " + times(x.rel_rms) + " the median, largest weight " + times(x.peak_ratio) + " its RMS, " + pct(x.share) + " of the energy") + "</title></rect>";
      if (n <= 16 || i % Math.ceil(n / 12) === 0) g += tx(cx, T + ph + 12, String(i), { anchor: "middle" });
    });
    g += tx(L + pw / 2, H - 4, st.label + " number", { anchor: "middle" });
    return svg(W, H, g, "Weight size of each " + st.label + " against the median");
  }
  function curveChart(series, W, H) {
    var L = 36, R = 8, T = 12, B = 30, pw = W - L - R, ph = H - T - B, lo = Infinity, hi = 0;
    series.forEach(function (s) { s.v.forEach(function (v) { if (v > 0) { lo = Math.min(lo, v); hi = Math.max(hi, v); } }); });
    lo = Math.max(lo * .7, hi * 1e-4); hi *= 1.4;
    var Y = function (v) { return T + (Math.log(hi) - Math.log(Math.max(v, lo))) / (Math.log(hi) - Math.log(lo)) * ph; }, g = "";
    decades(lo, hi).forEach(function (v) { g += '<line x1="' + L + '" x2="' + (W - R) + '" y1="' + Y(v).toFixed(1) + '" y2="' + Y(v).toFixed(1) + '" stroke="' + (v === 1 ? C.axis : C.grid) + '"/>' + tx(L - 5, Y(v) + 3, tick(v) + "×", { anchor: "end" }); });
    series.forEach(function (s) {
      var n = s.v.length;
      g += '<polyline fill="none" stroke="' + s.color + '" stroke-width="2" points="' + s.v.map(function (v, i) { return (L + i / Math.max(1, n - 1) * pw).toFixed(1) + "," + Y(v).toFixed(1); }).join(" ") + '"/>';
      s.v.forEach(function (v, i) { if (n <= 120) g += '<circle cx="' + (L + i / Math.max(1, n - 1) * pw).toFixed(1) + '" cy="' + Y(v).toFixed(1) + '" r="6" fill="transparent"><title>' + esc(s.name + ", rank " + (i + 1) + " of " + n + ": " + times(v) + " the median") + "</title></circle>"; });
    });
    g += tx(L + pw / 2, H - 4, "largest to smallest", { anchor: "middle" });
    return svg(W, H, g, "Sorted weight size against the median");
  }
  function gainsChart(st) {
    var vals = S.data && S.data.valuesA;
    if (!vals || vals.length < 2) return "";
    var W = 360, H = 200, L = 38, R = 8, T = 12, B = 26, pw = W - L - R, ph = H - T - B, lo = Math.min(0, st.min), hi = Math.max(st.max, 1e-9), n = vals.length, i;
    var Y = function (v) { return T + (hi - v) / (hi - lo) * ph; }, g = "", am = Math.abs(st.median) || 1, bw = Math.max(1, pw / n);
    g += '<line x1="' + L + '" x2="' + (W - R) + '" y1="' + Y(st.median).toFixed(1) + '" y2="' + Y(st.median).toFixed(1) + '" stroke="' + C.axis + '" stroke-dasharray="4 3"/>' + tx(L - 4, Y(st.median) + 3, fmt(st.median, 2), { anchor: "end" });
    if (Math.abs(Y(hi) - Y(st.median)) > 12) g += tx(L - 4, Y(hi) + 8, fmt(hi, 2), { anchor: "end" });
    for (i = 0; i < n; i++) {
      var out = Math.abs(vals[i]) > 4 * am;
      g += '<rect x="' + (L + i / n * pw).toFixed(1) + '" y="' + Math.min(Y(vals[i]), Y(0)).toFixed(1) + '" width="' + bw.toFixed(1) + '" height="' + Math.max(1, Math.abs(Y(vals[i]) - Y(0))).toFixed(1) + '" fill="' + (out ? C.hi : C.bar) + '"><title>' + esc("channel " + i + ": " + fmt(vals[i], 3)) + "</title></rect>";
    }
    g += tx(L + pw / 2, H - 4, "hidden channel", { anchor: "middle" });
    return svg(W, H, g, "Gain of every hidden channel");
  }
  function histChart(d) {
    var hs = d.histogram, st = d.stats;
    if (!hs || !hs.counts || !st || !(st.std > 0)) return "";
    var W = 360, H = 200, L = 36, R = 8, T = 12, B = 30, pw = W - L - R, ph = H - T - B, n = hs.counts.length, N = st.numel;
    var lo = hs.edges[0], hi = hs.edges[n], bwv = (hi - lo) / n, mx = Math.max.apply(null, hs.counts), top = Math.log10(Math.max(mx, 10)) + .2;
    var X = function (v) { return L + (v - lo) / (hi - lo) * pw; }, Y = function (c) { return T + (top - Math.log10(Math.max(c, .5))) / (top + .3) * ph; };
    var g = "", k, sup = ["⁰", "¹", "²", "³", "⁴", "⁵", "⁶", "⁷"];
    for (k = 0; k <= Math.floor(top); k++) g += '<line x1="' + L + '" x2="' + (W - R) + '" y1="' + Y(Math.pow(10, k)).toFixed(1) + '" y2="' + Y(Math.pow(10, k)).toFixed(1) + '" stroke="' + C.grid + '"/>' + tx(L - 4, Y(Math.pow(10, k)) + 3, "10" + (sup[k] || "ⁿ"), { anchor: "end" });
    hs.counts.forEach(function (c, i) {
      if (c <= 0) return;
      g += '<rect x="' + (L + i / n * pw).toFixed(1) + '" y="' + Y(c).toFixed(1) + '" width="' + Math.max(1, pw / n - .5).toFixed(1) + '" height="' + Math.max(1, T + ph - Y(c)).toFixed(1) + '" fill="' + C.bar + '"><title>' +
        esc(fmt(hs.edges[i], 3) + " to " + fmt(hs.edges[i + 1], 3) + ": " + MV.int(c) + " weights") + "</title></rect>";
    });
    var pts = [], i;
    for (i = 0; i <= 120; i++) {
      var v = lo + (hi - lo) * i / 120, e = N * bwv * Math.exp(-0.5 * Math.pow((v - st.mean) / st.std, 2)) / (st.std * Math.sqrt(2 * Math.PI));
      if (e >= .5) pts.push(X(v).toFixed(1) + "," + Y(e).toFixed(1));
    }
    g += '<polyline fill="none" stroke="' + C.hi + '" stroke-width="1.6" stroke-dasharray="5 3" points="' + pts.join(" ") + '"/>';
    g += tx(L, T + ph + 13, fmt(lo, 2)) + tx(W - R, T + ph + 13, fmt(hi, 2), { anchor: "end" }) + tx(X(0), T + ph + 13, "0", { anchor: "middle" }) + tx(L + pw / 2, H - 3, "weight value", { anchor: "middle" });
    return svg(W, H, g, "Histogram of weight values on a log count axis with a bell-curve reference");
  }
  // One short verdict for the histogram: {word, long}
  function histRead(d) {
    var st = d.stats, hs = d.histogram;
    if (!st || !(st.std > 0)) return { word: "No histogram", long: "" };
    var N = st.numel, beyond = 0;
    hs.counts.forEach(function (c, i) { var mid = (hs.edges[i] + hs.edges[i + 1]) / 2; if (Math.abs(mid - st.mean) > 4 * st.std) beyond += c; });
    var expect = N * 6.3e-5;
    if (d.distinct_sample && d.distinct_sample <= 512 && N > 4096) return { word: "Quantized levels", long: "A comb of about " + d.distinct_sample + " distinct levels: a quantized format, so this is the file's storage and not what the model learned." };
    if (st.zero_fraction >= 0.05) return { word: "Sparse", long: pct(st.zero_fraction) + " of the weights are exactly zero." };
    if (st.kurtosis > 3 && beyond > Math.max(5, 3 * expect)) return { word: "Heavy tails", long: MV.int(beyond) + " weights lie beyond 4σ where a bell curve gives about " + Math.round(expect) + " (excess kurtosis " + fmt(st.kurtosis, 3) + ")." };
    if (st.kurtosis > 10) return { word: "A few extremes", long: "A few extreme values sit far outside the bulk (excess kurtosis " + fmt(st.kurtosis, 3) + "), so the dashed bell curve fits only the middle." };
    return { word: "Bell-shaped", long: "Close to the dashed bell curve, with no heavy tail (excess kurtosis " + fmt(st.kurtosis, 2) + ")." };
  }

  /* ---- KPI tiles ----------------------------------------------------------------------------------- */
  var RISK = { low: ["ok", "low"], moderate: ["caution", "moderate"], high: ["risk", "high"] };
  function spectralTile(ins) {
    var sp = ins.spectral;
    if (!sp) return { id: "rank", label: "Effective rank", num: "—", verdict: ins.shape && ins.shape.length < 2 ? "Single line" : "Not computed", tone: "n",
      tip: "How many independent directions a matrix really uses. A single line of values, a tiny matrix or a very large tensor has no spectrum here." };
    var cap = sp.capacity_used, approx = !sp.exact;
    return { id: "rank", label: "Effective rank", num: (approx ? "~" : "") + Math.round(sp.effective_rank), of: " / " + MV.int(sp.dim),
      verdict: cap < 0.1 ? "Concentrated" : cap < 0.4 ? "Moderate use" : "Spread out", tone: "n",
      tip: "<strong>How many independent directions this matrix really uses</strong> out of " + MV.int(sp.dim) + " (" + pct(cap) + "). Stable rank " + fmt(sp.stable_rank, 3) + "; " +
        pct(sp.top10_energy) + " of the energy sits in the top 10% of directions; " + sp.above_noise + " directions rise above the noise a random matrix of this size would show." +
        (approx ? " Estimated from the strongest 128 directions." : "") + "<br><span class=\"src\">Martin &amp; Mahoney 2021</span>" };
  }
  function alphaTile(ins) {
    var sp = ins.spectral, a = sp && sp.alpha, r = sp && sp.regime;
    if (!a || !r) return { id: "alpha", label: "Spectral α", num: "—", verdict: "Too small to fit", tone: "n",
      tip: "The power-law exponent of the spectrum's tail. It needs at least 32 directions and 10 tail points." };
    return { id: "alpha", label: "Spectral α", num: a.alpha.toFixed(2), verdict: r.label, tone: r.id === "well_correlated" ? "ok" : "caution",
      tip: "<strong>" + esc(r.label) + ".</strong> " + esc(r.text) + " An estimate from the tail of the spectrum (" + a.n_tail + " eigenvalues): 2 to 4 is the well-correlated band, 4 to 6 weakly correlated, above 6 near-random. " +
        "It compares layers and models of one family; it is not a quality score. " + conf("plausible") + "<br><span class=\"src\">Martin &amp; Mahoney 2021; Clauset, Shalizi &amp; Newman 2009</span>" };
  }
  function balanceTile(ins) {
    var st = ins.structure;
    if (!st) return { id: "bal", label: "Balance", num: "—", verdict: "Not computed", tone: "n", tip: ins.skipped ? esc(ins.skipped) : "No structure breakdown for this tensor." };
    if (st.type === "heads") {
      var s = st.heads[st.strongest], q = st.heads[st.quietest], spread = s.rel_rms / Math.max(q.rel_rms, 1e-12), even = spread < 1.25;
      return { id: "bal", label: st.label === "head" ? "Head balance" : "KV head balance", num: even ? times(spread) : times(s.rel_rms), verdict: even ? "Evenly sized" : st.label + " " + s.index + " stands out", tone: even ? "ok" : "caution",
        tip: "<strong>Weight size per " + st.label + ".</strong> " + st.label + " " + s.index + " is " + times(s.rel_rms) + " the median; " + st.label + " " + q.index + " is the quietest. " + (st.gqa ? "Each KV head is shared by " + st.group + " query heads. " : "") +
          "Weight size is not importance. " + conf("not known") + "<br><span class=\"src\">Elhage et al. 2021</span>" };
    }
    if (st.type === "memory") {
      var t1 = st.top1pct_energy;
      return { id: "bal", label: "Neuron balance", num: pct(t1), verdict: t1 >= 0.08 ? "Few dominate" : t1 >= 0.03 ? "Slightly uneven" : "Even spread", tone: t1 >= 0.08 ? "caution" : "ok",
        tip: "<strong>Share of the energy held by the top 1% of neurons</strong> (an even spread would be 1%). " + MV.int(st.dead.count) + " near-silent neurons; " + st.hot_channel_count + " hot residual channels. " +
          conf("plausible") + "<br><span class=\"src\">Geva et al. 2021 (GPT-style feed-forward; SwiGLU is an analogy)</span>" };
    }
    if (st.type === "gains") {
      return { id: "bal", label: "Channel gains", num: String(st.outlier_count), verdict: st.outlier_count ? (st.outlier_count === 1 ? "Outlier channel" : "Outlier channels") : "Even gains", tone: st.outlier_count ? "caution" : "ok",
        tip: "<strong>Channels whose gain is more than 4× the typical size.</strong> Outlier dimensions of large transformers show up as large gains in the same positions across layers. " + conf("plausible") + "<br><span class=\"src\">Kovaleva et al. 2021</span>" };
    }
    var top = st.top_rows && st.top_rows[0] ? st.top_rows[0].ratio : null, topc = st.top_cols && st.top_cols[0] ? st.top_cols[0].ratio : null, m = Math.max(top || 0, topc || 0);
    return { id: "bal", label: "Row and column balance", num: times(m), verdict: m >= 4 ? "Stripes" : "Even", tone: m >= 4 ? "caution" : "ok",
      tip: "<strong>The strongest row or column against the median one.</strong> A line far above 1× is a stripe on the map." };
  }
  function outlierTile(ins) {
    var o = ins.outliers;
    if (!o) return { id: "out", label: "Outliers", num: "—", verdict: "Not computed", tone: "n", tip: ins.skipped ? esc(ins.skipped) : "No outlier scan for this tensor." };
    var q = o.quant, oneD = ins.shape && ins.shape.length < 2, sw = o.super_weight;
    var tip = "<strong>Largest " + (oneD ? "value" : "weight") + " " + times(q.max_over_rms) + " the typical size</strong> (" + times(q.max_over_p999) + " the 99.9th percentile). ";
    if (sw) tip += "Super-weight candidate at [" + sw.row + ", " + sw.col + "]: isolated, far above its own row and column. Yu et al. found single weights like this in early-layer <code>down_proj</code> of several models; we see only weights, so it is a candidate, not proof. " + conf("plausible") + " ";
    if (!oneD) tip += "Clipping risk is a heuristic from this tensor alone: with one scale for the whole tensor the 4-bit step would be " + fmt(q.step4_over_rms, 2) + "× the typical weight, and this tail is " + times(q.tail_vs_bell) + " as far out as a bell curve. Block-wise formats lower it. " + conf("plausible");
    else tip += "Norm gains are tiny tensors that mixed formats keep in higher precision, so clipping risk matters little.";
    tip += "<br><span class=\"src\">Yu et al. 2024; Dettmers et al. 2022</span>";
    if (sw) return { id: "out", label: "Outliers", num: "★ " + times(sw.ratio_rms), verdict: "Super-weight candidate", tone: "risk", tip: tip };
    if (oneD) return { id: "out", label: "Outliers", num: times(q.max_over_rms), verdict: q.max_over_rms >= 4 ? "Gain outlier" : "Even gains", tone: q.max_over_rms >= 4 ? "caution" : "ok", tip: tip };
    var r = RISK[q.verdict4] || ["n", "unknown"];
    return { id: "out", label: "Outliers and quantization", num: times(q.max_over_rms), verdict: "INT4 " + r[1] + " risk", tone: r[0], tip: tip };
  }
  function kpis(ins) {
    var box = el("kpi-strip");
    if (!box) return;
    box.innerHTML = [spectralTile(ins), alphaTile(ins), balanceTile(ins), outlierTile(ins)].map(function (k) {
      return '<div class="kpi"><div class="kpi-head"><span class="dot ' + k.tone + '" aria-hidden="true"></span><span class="kpi-label">' + esc(k.label) + "</span>" + info("kpi-" + k.id, k.label, k.tip) + "</div>" +
        '<div class="kpi-num">' + esc(k.num) + (k.of ? '<span class="of">' + esc(k.of) + "</span>" : "") + '</div><div class="kpi-verdict">' + esc(k.verdict) + "</div></div>";
    }).join("");
  }

  /* ---- three small charts ---------------------------------------------------------------------------- */
  function mini(id, title, tipId, tip, chart, readout) {
    var f = el(id);
    if (!f) return;
    if (!chart) { f.hidden = true; f.innerHTML = ""; return; }
    f.hidden = false;
    f.innerHTML = '<figcaption><span class="t">' + esc(title) + "</span>" + info(tipId, title, tip) + "</figcaption>" + chart + '<p class="readout">' + readout + "</p>";
  }
  function minis(ins) {
    var sp = ins.spectral, st = ins.structure, d = S.data;
    mini("mini-spectrum", "Spectrum", "mini-spectrum-info",
      "<strong>What it shows:</strong> the strength of each independent direction of the matrix, strongest first, on log axes. The dashed amber line is the noise level of a random matrix of this size and scale; the dotted line marks the effective rank.<br><strong>Look for:</strong> a steep drop (few strong directions) against a flat shelf (many similar ones), and how many directions rise above the amber line.",
      sp ? spectrumChart(sp) : "", sp ? sp.above_noise + (sp.above_noise === 1 ? " direction stands" : " directions stand") + " above the noise" : "");
    var title = "Balance", tip = "", chart = "", read = "";
    if (st && st.type === "heads") {
      var s = st.heads[st.strongest]; title = st.label === "head" ? "Head balance" : "KV head balance"; chart = headBars(st);
      read = st.label + " " + s.index + " is " + times(s.rel_rms) + " the median";
      tip = "<strong>What it shows:</strong> each " + st.label + "'s weight size against the median " + st.label + " (amber is the largest). Hover a bar for exact numbers.<br><strong>Look for:</strong> a bar far above or below 1×.";
    } else if (st && st.type === "memory") {
      var down = ins.kind === "down"; title = down ? "Value vector and channel energy" : "Neuron and channel energy";
      chart = curveChart([{ v: st.neuron_curve, color: C.data, name: down ? "value vector" : "neuron" }, { v: st.channel_curve, color: C.hi, name: "channel" }], 360, 200);
      read = "Top 1% of neurons hold " + pct(st.top1pct_energy) + " of the energy";
      tip = "<strong>What it shows:</strong> every " + (down ? "value vector (column)" : "key neuron (row)") + " in teal and every residual channel in amber, sorted from largest to smallest weight size against the median.<br><strong>Look for:</strong> a steep start (a few loud units) or a drop at the end (near-silent units).";
    } else if (st && st.type === "gains") {
      title = "Channel gains"; chart = gainsChart(st); read = st.outlier_count ? st.outlier_count + (st.outlier_count === 1 ? " channel stands out" : " channels stand out") : "No channel stands out";
      tip = "<strong>What it shows:</strong> the gain of every hidden channel (amber bars are beyond 4× the typical size).<br><strong>Look for:</strong> isolated tall bars.";
    } else if (st && st.type === "lines") {
      title = "Row and column energy"; chart = curveChart([{ v: st.row_curve, color: C.data, name: "row" }, { v: st.col_curve, color: C.hi, name: "column" }], 360, 200);
      read = "Strongest row " + times(st.top_rows[0] && st.top_rows[0].ratio) + ", strongest column " + times(st.top_cols[0] && st.top_cols[0].ratio);
      tip = "<strong>What it shows:</strong> rows in teal and columns in amber, sorted by weight size against the median.<br><strong>Look for:</strong> a steep start (stripes).";
    }
    mini("mini-balance", title, "mini-balance-info", tip, chart, read);
    var h = d ? histRead(d) : { word: "", long: "" };
    mini("mini-hist", ins.shape && ins.shape.length < 2 ? "Value histogram" : "Weight histogram", "mini-hist-info",
      "<strong>What it shows:</strong> how many weights have each value, on a log count axis, against a bell curve of the same spread (dashed amber).<br><strong>Look for:</strong> a spike at zero (sparse), a comb (quantized), or bars far outside the bell curve (heavy tails).",
      d ? histChart(d) : "", esc(h.word));
  }

  /* ---- outlier pills and heatmap pins -------------------------------------------------------------- */
  function pills(ins) {
    var bar = el("pill-bar"), o = ins.outliers, oneD = ins.shape && ins.shape.length < 2;
    if (!bar) return;
    var list = [];
    if (o) o.spikes.forEach(function (s, i) { if (s.isolated || (s.ratio_rms || 0) >= 8) list.push({ i: i, s: s }); });
    list = list.slice(0, oneD ? 3 : 5);
    S.pins = oneD ? null : list.map(function (x, k) { return { row: x.s.row, col: x.s.col, tag: String(k + 1), active: false }; });
    var wrap = el("pins-wrap");
    if (wrap) wrap.hidden = !(S.pins && S.pins.length);
    MV.emit("pins");
    if (!list.length) { bar.hidden = true; bar.innerHTML = ""; return; }
    var sw = o.super_weight;
    bar.hidden = false;
    bar.innerHTML = list.map(function (x, k) {
      var s = x.s, star = sw && s.row === sw.row && s.col === sw.col;
      var label = oneD ? "Channel " + MV.int(s.col) : (star ? "★ Super-weight candidate " : "Spike ") + "[" + MV.int(s.row) + ", " + MV.int(s.col) + "]";
      return '<button type="button" class="pill spike' + (star ? " star" : "") + '" data-pin="' + k + '"' + (oneD ? " disabled" : "") + ' title="' + (oneD ? "" : "Show on the map") + '"><span class="n">' + (k + 1) + "</span>" + esc(label) + " <b>" + times(s.ratio_rms) + "</b></button>";
    }).join("");
    Array.prototype.forEach.call(bar.querySelectorAll("[data-pin]"), function (b) {
      b.addEventListener("click", function () {
        var k = Number(b.getAttribute("data-pin"));
        S.pins.forEach(function (p, j) { p.active = j === k && !p.active; });
        Array.prototype.forEach.call(bar.querySelectorAll("[data-pin]"), function (c) { c.classList.toggle("on", S.pins[Number(c.getAttribute("data-pin"))].active); });
        if (S.tab !== "heat") { var t = el("tab-heat"); if (t) t.click(); }
        S.pinsOn = true; var cb = el("pins-toggle"); if (cb) cb.checked = true;
        MV.emit("pins");
      });
    });
  }

  /* ---- the closed drawer: numbers, tables, methods ---------------------------------------------------- */
  function det(id, html) { var b = document.querySelector("#" + id + " .det-body"); if (b) b.innerHTML = html; }
  function top3(arr, what) { return arr.slice(0, 3).map(function (x) { return what + " <b>" + MV.int(x.index) + "</b> (" + times(x.ratio) + ")"; }).join(", "); }
  function details(ins) {
    var sp = ins.spectral, st = ins.structure, o = ins.outliers, d = S.data, h;
    if (sp) {
      h = "<ul><li>Uses about " + (sp.exact ? "" : "~") + Math.round(sp.effective_rank) + " of " + MV.int(sp.dim) + " directions (" + pct(sp.capacity_used) + "); stable rank " + fmt(sp.stable_rank, 3) + ".</li>" +
        "<li>" + pct(sp.top10_energy) + " of the energy sits in the top 10% of directions; " + sp.above_noise + " directions stand above the noise level.</li>";
      if (sp.alpha) h += "<li>Tail exponent α ≈ " + sp.alpha.alpha.toFixed(2) + " (" + sp.alpha.n_tail + " eigenvalues, KS distance " + sp.alpha.ks.toFixed(2) + "): " + esc(sp.regime.label) + ".</li>";
      h += "</ul><p class=\"sub\">Method: " + esc(sp.method) + ".</p>";
    } else h = '<p class="sub">' + esc(ins.skipped || "No spectrum for this tensor.") + "</p>";
    det("det-spectral", h);
    h = "";
    if (st && st.type === "heads") {
      var s = st.heads[st.strongest], q = st.heads[st.quietest], sh = st.heads[st.sharpest];
      h = "<ul><li>" + st.count + " " + st.label + "s of " + st.size + " features, split by " + st.axis + (st.gqa ? "; each KV head is shared by " + st.group + " query heads" : "") + ".</li>" +
        "<li>" + st.label + " " + s.index + " is the largest (" + times(s.rel_rms) + " the median), " + st.label + " " + q.index + " the quietest (" + times(q.rel_rms) + ").</li>" +
        (sh.peak_ratio >= 8 ? "<li>" + st.label + " " + sh.index + " has the most outlier-heavy weights (" + times(sh.peak_ratio) + " its own RMS).</li>" : "") + "</ul>";
    } else if (st && st.type === "memory") {
      var down = ins.kind === "down";
      h = "<ul><li>" + MV.int(st.neurons) + " " + (down ? "value vectors (columns)" : "key neurons (rows)") + " and " + MV.int(st.channels) + " residual-stream " + (down ? "output" : "input") + " channels.</li>" +
        "<li>Strongest " + (down ? "value vectors: " : "key neurons: ") + top3(st.top_neurons, "neuron") + ".</li>" +
        "<li>" + (st.dead.count ? MV.int(st.dead.count) + " near-silent neurons (" + pct(st.dead.fraction) + "), for example " + st.dead.examples.join(", ") + "." : "No near-silent neurons.") + "</li>" +
        "<li>" + (st.hot_channel_count ? st.hot_channel_count + " hot channels above 4× the median, led by " + top3(st.hot_channels, "channel") + "." : "No residual channel stands out.") + "</li></ul>";
    } else if (st && st.type === "gains") {
      h = "<ul><li>" + MV.int(st.count) + " gains; typical " + fmt(st.median, 3) + ", range " + fmt(st.min, 3) + " to " + fmt(st.max, 3) + ".</li>" +
        (st.outlier_count ? "<li>Outlier channels: " + st.top_channels.slice(0, Math.min(5, st.outlier_count)).map(function (x) { return "channel <b>" + x.index + "</b> (" + fmt(x.value, 3) + ", " + times(x.ratio) + ")"; }).join(", ") + ".</li>" : "<li>No outlier channels.</li>") + "</ul>";
    } else if (st && st.type === "lines") {
      h = "<ul><li>Strongest rows: " + top3(st.top_rows, "row") + ".</li><li>Strongest columns: " + top3(st.top_cols, "column") + ".</li></ul>";
    } else h = '<p class="sub">' + esc(ins.skipped || "No structure breakdown for this tensor.") + "</p>";
    det("det-structure", h);
    if (o) {
      var oneD = ins.shape && ins.shape.length < 2, rows = "";
      o.spikes.forEach(function (sp2, i) {
        rows += "<tr><td>" + (i + 1) + '</td><td class="num">' + (oneD ? "channel " + MV.int(sp2.col) : "[" + MV.int(sp2.row) + ", " + MV.int(sp2.col) + "]") + '</td><td class="num">' + fmt(sp2.value, 3) + '</td><td class="num">' + times(sp2.ratio_rms) + "</td><td>" + (sp2.isolated ? "isolated" : "") + "</td></tr>";
      });
      var q2 = o.quant;
      h = '<table class="table"><thead><tr><th></th><th>' + (oneD ? "channel" : "[row, col]") + "</th><th>value</th><th>× RMS</th><th></th></tr></thead><tbody>" + rows + "</tbody></table>";
      h += "<ul><li>Largest " + times(q2.max_over_rms) + " the typical size, " + times(q2.max_over_p999) + " the 99.9th percentile; excess kurtosis " + fmt(q2.kurtosis, 3) + ".</li>";
      if (!oneD) h += "<li>With one scale for the tensor the 4-bit step would be " + fmt(q2.step4_over_rms, 2) + "× and the 8-bit step " + fmt(q2.step8_over_rms, 2) + "× the typical weight; the tail is " + times(q2.tail_vs_bell) + " as far out as a bell curve (INT4 " + q2.verdict4 + ", INT8 " + q2.verdict8 + " risk).</li>";
      if (d) { var hr = histRead(d); if (hr.long) h += "<li>" + esc(hr.long) + "</li>"; }
      h += "</ul>";
      if (ins.kind === "down" && !o.super_weight) h += '<p class="sub">No super-weight candidate: no isolated spike of 20× RMS or more.</p>';
    } else h = '<p class="sub">' + esc(ins.skipped || "No outlier scan for this tensor.") + "</p>";
    det("det-outliers", h);
  }

  /* ---- load ---------------------------------------------------------------------------------------- */
  function show(ins) { kpis(ins); minis(ins); pills(ins); details(ins); MV.emit("insights", ins); }
  function failed(msg) {
    var k = el("kpi-strip");
    if (k) k.innerHTML = '<p class="sub" role="alert">Could not compute the readings for this tensor (' + esc(msg) + ").</p>";
    ["mini-spectrum", "mini-balance", "mini-hist"].forEach(function (id) { var f = el(id); if (f) { f.hidden = true; f.innerHTML = ""; } });
  }
  function loading() {
    var k = el("kpi-strip");
    if (k) k.innerHTML = [0, 1, 2, 3].map(function () { return '<div class="kpi skel-tile"><div class="skel" style="width:55%"></div><div class="skel" style="width:35%;height:1.6rem"></div></div>'; }).join("");
    var b = el("pill-bar"); if (b) { b.hidden = true; b.innerHTML = ""; }
    ["mini-spectrum", "mini-balance", "mini-hist"].forEach(function (id) { var f = el(id); if (f) { f.hidden = false; f.innerHTML = '<div class="skel-chart"></div>'; } });
  }
  MV.on("selecting", function () { S.pins = null; var w = el("pins-wrap"); if (w) w.hidden = true; ticket++; loading(); });
  MV.on("data", function (d) {
    var t = ++ticket, key = d.name;
    if (memo[key]) { show(memo[key]); return; }
    fetch(url + "?tensor=" + encodeURIComponent(d.name)).then(function (r) {
      return r.json().catch(function () { return {}; }).then(function (j) { if (!r.ok) throw new Error((j && j.error) || "HTTP " + r.status); return j; });
    }).then(function (ins) {
      if (t !== ticket) return;
      memo[key] = ins; show(ins);
    }).catch(function (e) { if (t === ticket) failed(e.message || String(e)); });
  });
  var pinBox = el("pins-toggle");
  if (pinBox) pinBox.addEventListener("change", function () { S.pinsOn = pinBox.checked; MV.emit("pins"); });
})();
