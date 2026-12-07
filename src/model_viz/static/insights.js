/* Insight cards for the selected tensor: spectral health (Martin & Mahoney), structure (attention heads: Elhage et al.;
   feed-forward key-value memories: Geva et al.), and outliers / super-weights / quantization risk (Yu et al.; Dettmers
   et al.). Loaded on demand from /api/models/{id}/insights, never blocks the page, and turns each number into a sentence.
   Every reading is a measurement of this tensor's weights, not of what the model does: big is not the same as important. */
(function () {
  "use strict";
  var MV = window.MV, app = document.getElementById("app");
  if (!MV || !app) return;
  var S = MV.state, esc = MV.esc, fmt = MV.fmt;
  var url = (app.getAttribute("data-inspect-url") || "").replace(/\/inspect$/, "/insights");
  var ticket = 0, memo = {};
  var C = { line: "#5fb4d6", axis: "#6b7584", grid: "#2a313c", text: "#9aa4b2", warn: "#ffd166", pink: "#ff4fa3", mute: "#46505f", ok: "#7bd88f", bar: "#6f8fb3" };

  function conf(c) { return '<span class="conf" data-c="' + esc(c) + '">' + esc(c) + "</span>"; }
  function pct(x) { return (x * 100 >= 10 ? Math.round(x * 100) : (x * 100).toFixed(1)) + "%"; }
  function times(x) { return x == null ? "n/a" : (x >= 100 ? Math.round(x) : x >= 10 ? x.toFixed(0) : x.toFixed(1)) + "×"; }
  function body(id) { var el = document.querySelector("#" + id + " .ic-body"); return el; }
  function note(html) { return '<p class="muted small ic-note">' + html + "</p>"; }
  function chip(cls, text) { return '<span class="vchip ' + cls + '">' + esc(text) + "</span>"; }
  function svg(w, h, inner, label) {
    return '<svg class="ic-chart" viewBox="0 0 ' + w + " " + h + '" width="100%" role="img" aria-label="' + esc(label) + '">' + inner + "</svg>";
  }
  function tx(x, y, t, o) {
    o = o || {};
    return '<text x="' + x.toFixed(1) + '" y="' + y.toFixed(1) + '" fill="' + (o.fill || C.text) + '" font-size="' + (o.size || 10) + '" text-anchor="' + (o.anchor || "start") + '"' +
      (o.rot ? ' transform="rotate(-90 ' + x.toFixed(1) + " " + y.toFixed(1) + ')"' : "") + (o.weight ? ' font-weight="' + o.weight + '"' : "") + ">" + esc(t) + "</text>";
  }
  function decades(lo, hi) { var t = [], e; for (e = Math.ceil(Math.log10(lo)); e <= Math.floor(Math.log10(hi)); e++) t.push(Math.pow(10, e)); return t; }
  function tick(v) { return v >= 1000 || v < 0.01 ? v.toExponential(0).replace("e+", "e") : String(+v.toPrecision(2)); }

  /* ---- card 2: spectral health ------------------------------------------------------------------ */
  function spectrumChart(sp) {
    var W = 360, H = 190, L = 46, R = 12, T = 14, B = 40, pw = W - L - R, ph = H - T - B;
    var ch = sp.chart, rk = ch.rank, sg = ch.sigma, i;
    var xmax = Math.max(rk[rk.length - 1], 2), ymax = Math.max.apply(null, sg.concat([sp.noise_edge_sigma])) * 1.3;
    var ymin = Math.max(Math.min.apply(null, sg.filter(function (v) { return v > 0; })) * 0.7, ymax * 1e-5);
    var X = function (r) { return L + Math.log(r) / Math.log(xmax) * pw; };
    var Y = function (v) { return T + (Math.log(ymax) - Math.log(Math.max(v, ymin))) / (Math.log(ymax) - Math.log(ymin)) * ph; };
    var g = "";
    decades(ymin, ymax).forEach(function (v) {
      g += '<line x1="' + L + '" x2="' + (W - R) + '" y1="' + Y(v).toFixed(1) + '" y2="' + Y(v).toFixed(1) + '" stroke="' + C.grid + '"/>' + tx(L - 5, Y(v) + 3, tick(v), { anchor: "end" });
    });
    decades(1, xmax).forEach(function (v) {
      g += '<line x1="' + X(v).toFixed(1) + '" x2="' + X(v).toFixed(1) + '" y1="' + T + '" y2="' + (T + ph) + '" stroke="' + C.grid + '"/>' + tx(X(v), T + ph + 13, tick(v), { anchor: "middle" });
    });
    if (sp.noise_edge_sigma > ymin && sp.noise_edge_sigma < ymax) {
      g += '<line x1="' + L + '" x2="' + (W - R) + '" y1="' + Y(sp.noise_edge_sigma).toFixed(1) + '" y2="' + Y(sp.noise_edge_sigma).toFixed(1) + '" stroke="' + C.warn + '" stroke-dasharray="5 4"/>' +
        "";
    }
    var er = Math.min(Math.max(sp.effective_rank, 1), xmax);
    g += '<line x1="' + X(er).toFixed(1) + '" x2="' + X(er).toFixed(1) + '" y1="' + T + '" y2="' + (T + ph) + '" stroke="' + C.pink + '" stroke-dasharray="2 3"/>' +
      (X(er) > L + pw * .55 ? tx(X(er) - 4, T + ph - 6, "effective rank " + Math.round(sp.effective_rank), { anchor: "end", fill: C.pink })
                            : tx(X(er) + 4, T + ph - 6, "effective rank " + Math.round(sp.effective_rank), { fill: C.pink }));
    var pts = rk.map(function (r, k) { return X(r).toFixed(1) + "," + Y(sg[k]).toFixed(1); }).join(" ");
    g += '<polyline points="' + pts + '" fill="none" stroke="' + C.line + '" stroke-width="2"/>';
    g += tx(L + pw / 2, H - 5, "direction number, 1 = strongest (log scale)", { anchor: "middle" }) + tx(11, T + ph / 2, "singular value σ (log)", { anchor: "middle", rot: true });
    return svg(W, H, g, "Singular value spectrum on log-log axes");
  }
  var REGIME_CLS = { over_concentrated: "warn", well_correlated: "ok", weakly_correlated: "mid", under_structured: "bad" };
  function spectralCard(ins) {
    var sp = ins.spectral, b = body("ins-spectral");
    if (!b) return;
    if (!sp) {
      b.innerHTML = '<p class="ic-lead">' + (ins.shape && ins.shape.length < 2 ? "A single line of values has no spectrum." : esc(ins.skipped || "No spectrum for this tensor: it is too small or empty.")) + "</p>";
      return;
    }
    var d = sp.dim, approx = !sp.exact, h = "";
    h += '<p class="ic-lead">Uses about <b>' + (approx ? "~" : "") + Math.round(sp.effective_rank) + " of " + MV.int(d) + "</b> independent directions (" + pct(sp.capacity_used) + " of its capacity).</p>";
    h += spectrumChart(sp) + '<div class="legend small"><span class="sw" style="background:' + C.line + '"></span>singular values <span class="sw dashed" style="border-color:' + C.warn +
      '"></span>noise level of a random matrix this size <span class="sw dashed" style="border-color:' + C.pink + '"></span>effective rank</div>';
    h += '<ul class="ic-list">' +
      "<li><b>Stable rank " + fmt(sp.stable_rank, 3) + "</b>: how many directions it has on the scale of its strongest one (Frobenius² ÷ σ₁²). Low means one direction dominates.</li>" +
      "<li><b>" + pct(sp.top10_energy) + " of the energy</b> sits in the top 10% of directions" + (approx ? " (estimated)" : "") + ".</li>" +
      "<li><b>" + sp.above_noise + " " + (sp.above_noise === 1 ? "direction stands" : "directions stand") + " above the noise level</b> a random matrix of this size and scale would have: those are the learned structure.</li></ul>";
    if (sp.alpha && sp.regime) {
      var a = sp.alpha, cls = REGIME_CLS[sp.regime.id] || "mid";
      h += '<div class="verdict">' + chip(cls, "α ≈ " + a.alpha.toFixed(2)) + ' <b>' + esc(sp.regime.label) + "</b> " + conf("plausible") + "<div>" + esc(sp.regime.text) +
        "</div></div>" + note("α is the power-law exponent of the spectrum's tail (Clauset–Shalizi–Newman maximum likelihood on " + a.n_tail + " eigenvalues, KS distance " + a.ks.toFixed(2) +
        "); an estimate, noisy for small tails. Martin &amp; Mahoney report well-trained layers mostly between about 2 and 6 and use α to compare layers and models <i>within one family</i>. It is not a quality or accuracy score.");
    } else {
      h += note("Too small a matrix for a reliable power-law tail fit (needs at least 32 directions and 10 tail points).");
    }
    h += note("Method: " + esc(sp.method) + ". Sources: Martin &amp; Mahoney, JMLR 2021 and Nature Communications 2021; noise level from the Marchenko–Pastur edge.");
    b.innerHTML = h;
  }

  /* ---- card 3: structure --------------------------------------------------------------------------- */
  function headBars(st) {
    var W = 360, H = 150, L = 38, R = 8, T = 12, B = 30, pw = W - L - R, ph = H - T - B, n = st.heads.length;
    var mx = Math.max(1.2, Math.max.apply(null, st.heads.map(function (x) { return x.rel_rms; })) * 1.1), bw = Math.min(26, pw / n * .72);
    var Y = function (v) { return T + (mx - v) / mx * ph; };
    var g = "";
    [0, 1, 2, 3].filter(function (v) { return v <= mx; }).forEach(function (v) {
      g += '<line x1="' + L + '" x2="' + (W - R) + '" y1="' + Y(v).toFixed(1) + '" y2="' + Y(v).toFixed(1) + '" stroke="' + (v === 1 ? C.axis : C.grid) + '"' + (v === 1 ? ' stroke-dasharray="4 3"' : "") + "/>" + tx(L - 5, Y(v) + 3, v + "×", { anchor: "end" });
    });
    st.heads.forEach(function (x, i) {
      var cx = L + (i + .5) / n * pw, col = i === st.strongest ? C.warn : i === st.quietest ? C.mute : C.bar;
      g += '<rect x="' + (cx - bw / 2).toFixed(1) + '" y="' + Y(x.rel_rms).toFixed(1) + '" width="' + bw.toFixed(1) + '" height="' + Math.max(1, ph - (Y(x.rel_rms) - T)).toFixed(1) + '" fill="' + col + '"><title>' +
        esc(st.label + " " + x.index + ": " + times(x.rel_rms) + " the median, peak " + times(x.peak_ratio) + " its RMS, " + pct(x.share) + " of the energy") + "</title></rect>";
      if (n <= 32 || i % Math.ceil(n / 16) === 0) g += tx(cx, T + ph + 12, String(i), { anchor: "middle" });
    });
    g += tx(L + pw / 2, H - 4, st.label + " number", { anchor: "middle" }) + tx(11, T + ph / 2, "× median " + st.label, { anchor: "middle", rot: true });
    return svg(W, H, g, "Weight size of each " + st.label);
  }
  function headsCard(ins, st, b) {
    var s = st.heads[st.strongest], q = st.heads[st.quietest], sh = st.heads[st.sharpest], lab = st.label, h = "";
    var spread = s.rel_rms / Math.max(q.rel_rms, 1e-12);
    h += '<p class="ic-lead">' + st.count + " " + lab + "s of " + st.size + " features each" + (st.gqa ? " (grouped-query attention: each KV head is shared by " + st.group + " query heads)" : "") +
      ", split by " + st.axis + ".</p>";
    h += headBars(st);
    h += '<ul class="ic-list">';
    if (spread < 1.25) h += "<li>The " + lab + "s are close in size (strongest ÷ quietest = " + times(spread) + "): no " + lab + " stands out.</li>";
    else if (st.count === 2) h += "<li><b>" + lab + " " + s.index + "</b> has weights <b>" + times(spread) + "</b> the size of <b>" + lab + " " + q.index + "</b>.</li>";
    else h += "<li><b>" + lab + " " + s.index + "</b> carries <b>" + times(s.rel_rms) + "</b> the median " + lab + "'s weight size; <b>" + lab + " " + q.index + "</b> is the quietest (" + times(q.rel_rms) + ").</li>";
    if (sh.peak_ratio >= 8) h += "<li><b>" + lab + " " + sh.index + "</b> has the most outlier-heavy weights (largest weight " + times(sh.peak_ratio) + " its own RMS).</li>";
    h += "</ul>";
    h += note("Each head reads and writes the residual stream through its own block of weights and acts independently of the others (Elhage et al. 2021) " + conf("well established") +
      ". A head's weight size is <b>not</b> its importance: big is not the same as important " + conf("not known") + ". Hover a bar for exact numbers.");
    b.innerHTML = h;
  }
  function curveChart(series, W, H, ylab) {
    var L = 40, R = 8, T = 10, B = 30, pw = W - L - R, ph = H - T - B, lo = Infinity, hi = 0;
    series.forEach(function (s) { s.v.forEach(function (v) { if (v > 0) { lo = Math.min(lo, v); hi = Math.max(hi, v); } }); });
    lo = Math.max(lo * .7, hi * 1e-4); hi *= 1.4;
    var Y = function (v) { return T + (Math.log(hi) - Math.log(Math.max(v, lo))) / (Math.log(hi) - Math.log(lo)) * ph; };
    var g = "";
    decades(lo, hi).forEach(function (v) { g += '<line x1="' + L + '" x2="' + (W - R) + '" y1="' + Y(v).toFixed(1) + '" y2="' + Y(v).toFixed(1) + '" stroke="' + (v === 1 ? C.axis : C.grid) + '"/>' + tx(L - 5, Y(v) + 3, tick(v) + "×", { anchor: "end" }); });
    series.forEach(function (s) {
      var n = s.v.length;
      g += '<polyline fill="none" stroke="' + s.color + '" stroke-width="2" points="' + s.v.map(function (v, i) { return (L + i / Math.max(1, n - 1) * pw).toFixed(1) + "," + Y(v).toFixed(1); }).join(" ") + '"/>';
    });
    g += tx(L + pw / 2, H - 4, "sorted from the largest to the smallest (left to right)", { anchor: "middle" }) + tx(10, T + ph / 2, ylab, { anchor: "middle", rot: true });
    return svg(W, H, g, "Sorted weight size of every " + ylab);
  }
  function listTop(arr, what) {
    return arr.slice(0, 3).map(function (x) { return what + " <b>" + MV.int(x.index) + "</b> (" + times(x.ratio) + ")"; }).join(", ");
  }
  function memoryCard(ins, st, b) {
    var kind = ins.kind, down = kind === "down", h = "";
    h += '<p class="ic-lead"><b>' + MV.int(st.neurons) + "</b> " + (down ? "value vectors (columns), each writing into " : "key neurons (rows), each reading ") + "<b>" + MV.int(st.channels) + "</b> residual-stream channels.</p>";
    h += curveChart([{ v: st.neuron_curve, color: C.line }, { v: st.channel_curve, color: C.warn }], 360, 150, "× the median");
    h += '<div class="legend small"><span class="sw" style="background:' + C.line + '"></span>' + (down ? "value vectors" : "key neurons") + ' <span class="sw" style="background:' + C.warn + '"></span>residual channels</div>';
    h += '<ul class="ic-list">';
    h += "<li>" + (down ? "Loudest value vectors: " : "Strongest key neurons: ") + listTop(st.top_neurons, down ? "neuron" : "neuron") + ".</li>";
    h += "<li>The top 1% of neurons hold <b>" + pct(st.top1pct_energy) + "</b> of the energy (an even spread would be 1%).</li>";
    h += "<li>" + (st.dead.count ? "<b>" + MV.int(st.dead.count) + " near-silent neurons</b> (" + pct(st.dead.fraction) + ", weight size under 5% of the median), for example " + st.dead.examples.join(", ") + "."
                 : "No near-silent neurons: every neuron has weights of ordinary size.") + "</li>";
    h += "<li>" + (st.hot_channel_count ? "<b>" + st.hot_channel_count + " hot " + (down ? "output" : "input") + (st.hot_channel_count === 1 ? " channel" : " channels") + "</b> above 4× the median, led by " + listTop(st.hot_channels, "channel") +
                   ". If a channel here is also a ridge in the whole-model terrain, it is one the model uses across layers." : "No residual channel stands out: the largest is " + times(st.hot_channels[0].ratio) + " the median.") + "</li></ul>";
    h += note((down ? "Columns are value vectors: what each neuron writes into the residual stream when it fires; rows are the channels written to." : "Rows are key neurons: each is a pattern detector over the residual stream; columns are the channels they read.") +
      " Geva et al. 2021 showed this for GPT-style feed-forward layers; SwiGLU adds a gate, so treat it as an analogy " + conf("plausible") + ". Weight size is not importance " + conf("not known") + ".");
    b.innerHTML = h;
  }
  function linesCard(ins, st, b) {
    var h = '<p class="ic-lead">' + MV.int(st.rows) + " rows × " + MV.int(st.cols) + " columns.</p>";
    h += curveChart([{ v: st.row_curve, color: C.line }, { v: st.col_curve, color: C.warn }], 360, 150, "× the median");
    h += '<div class="legend small"><span class="sw" style="background:' + C.line + '"></span>rows <span class="sw" style="background:' + C.warn + '"></span>columns</div>';
    h += '<ul class="ic-list"><li>Strongest rows: ' + listTop(st.top_rows, "row") + ".</li><li>Strongest columns: " + listTop(st.top_cols, "column") + ".</li></ul>";
    h += note("Rows and columns are measured by their weight size against the median row or column. A line far above 1× is a stripe on the heatmap.");
    b.innerHTML = h;
  }
  function gainsCard(ins, st, b) {
    var vals = S.data && S.data.valuesA, h = '<p class="ic-lead">' + MV.int(st.count) + " per-channel gains; typical value <b>" + fmt(st.median, 3) + "</b>, range " + fmt(st.min, 3) + " to " + fmt(st.max, 3) + ".</p>";
    if (vals && vals.length > 1) {
      var W = 360, H = 120, L = 40, R = 8, T = 10, B = 24, pw = W - L - R, ph = H - T - B, lo = Math.min(0, st.min), hi = Math.max(st.max, 1e-9), i;
      var Y = function (v) { return T + (hi - v) / (hi - lo) * ph; }, g = "", n = vals.length, am = Math.abs(st.median) || 1;
      g += '<line x1="' + L + '" x2="' + (W - R) + '" y1="' + Y(st.median).toFixed(1) + '" y2="' + Y(st.median).toFixed(1) + '" stroke="' + C.axis + '" stroke-dasharray="4 3"/>' + tx(L - 4, Y(st.median) + 3, fmt(st.median, 2), { anchor: "end" });
      if (Math.abs(Y(hi) - Y(st.median)) > 12) g += tx(L - 4, Y(hi) + 8, fmt(hi, 2), { anchor: "end" });
      if (lo !== 0 && Math.abs(Y(lo) - Y(st.median)) > 12) g += tx(L - 4, Y(lo) + 1, fmt(lo, 2), { anchor: "end" });
      if (lo === 0 && Math.abs(Y(0) - Y(st.median)) > 12) g += tx(L - 4, Y(0) + 1, "0", { anchor: "end" });
      var bw = Math.max(1, pw / n);
      for (i = 0; i < n; i++) {
        var out = Math.abs(vals[i]) > 4 * am;
        g += '<rect x="' + (L + i / n * pw).toFixed(1) + '" y="' + Math.min(Y(vals[i]), Y(0)).toFixed(1) + '" width="' + bw.toFixed(1) + '" height="' + Math.max(1, Math.abs(Y(vals[i]) - Y(0))).toFixed(1) + '" fill="' + (out ? C.pink : C.bar) + '"/>';
      }
      g += tx(L + pw / 2, H - 4, "hidden channel (0 to " + (n - 1) + ")", { anchor: "middle" });
      h += svg(W, H, g, "Gain of every hidden channel");
    }
    h += '<ul class="ic-list">';
    h += "<li>" + (st.outlier_count ? "<b>" + st.outlier_count + (st.outlier_count === 1 ? " outlier channel</b> with a gain" : " outlier channels</b> with gains") + " beyond 4× the typical size: " + st.top_channels.slice(0, Math.min(3, st.outlier_count)).map(function (x) { return "channel <b>" + x.index + "</b> (" + fmt(x.value, 3) + ", " + times(x.ratio) + ")"; }).join(", ") + "."
                              : "No channel's gain is far from typical (the largest is " + times(st.top_channels[0].ratio) + " the median).") + "</li></ul>";
    h += note("A normalization gain scales each hidden channel before the next block. Outlier dimensions of large transformers show up as large gains in the same positions across layers (Kovaleva et al. 2021) " + conf("well established") + " for BERT-family models; for current LLMs " + conf("plausible") + ".");
    b.innerHTML = h;
  }
  function structureCard(ins) {
    var b = body("ins-structure"), st = ins.structure;
    if (!b) return;
    if (!st) { b.innerHTML = '<p class="ic-lead">' + esc(ins.skipped || "No structure breakdown for this tensor.") + "</p>"; return; }
    if (st.type === "heads") headsCard(ins, st, b);
    else if (st.type === "memory") memoryCard(ins, st, b);
    else if (st.type === "gains") gainsCard(ins, st, b);
    else linesCard(ins, st, b);
  }

  /* ---- card 4: outliers, super-weights, quantization ------------------------------------------------ */
  function histChart(d) {
    var hs = d.histogram, st = d.stats;
    if (!hs || !hs.counts || !st || !(st.std > 0)) return "";
    var W = 360, H = 150, L = 40, R = 8, T = 10, B = 30, pw = W - L - R, ph = H - T - B, n = hs.counts.length, N = st.numel;
    var lo = hs.edges[0], hi = hs.edges[n], bwv = (hi - lo) / n, mx = Math.max.apply(null, hs.counts), top = Math.log10(Math.max(mx, 10)) + .2;
    var X = function (v) { return L + (v - lo) / (hi - lo) * pw; }, Y = function (c) { return T + (top - Math.log10(Math.max(c, .5))) / (top + .3) * ph; };
    var g = "", k;
    for (k = 0; k <= Math.floor(top); k++) g += '<line x1="' + L + '" x2="' + (W - R) + '" y1="' + Y(Math.pow(10, k)).toFixed(1) + '" y2="' + Y(Math.pow(10, k)).toFixed(1) + '" stroke="' + C.grid + '"/>' + tx(L - 4, Y(Math.pow(10, k)) + 3, "10" + (k === 0 ? "⁰" : k === 1 ? "¹" : k === 2 ? "²" : k === 3 ? "³" : k === 4 ? "⁴" : k === 5 ? "⁵" : k === 6 ? "⁶" : "ⁿ"), { anchor: "end" });
    hs.counts.forEach(function (c, i) {
      if (c <= 0) return;
      g += '<rect x="' + (L + i / n * pw).toFixed(1) + '" y="' + Y(c).toFixed(1) + '" width="' + Math.max(1, pw / n - .5).toFixed(1) + '" height="' + Math.max(1, T + ph - Y(c)).toFixed(1) + '" fill="' + C.bar + '"/>';
    });
    var pts = [], i;
    for (i = 0; i <= 120; i++) {
      var v = lo + (hi - lo) * i / 120, e = N * bwv * Math.exp(-0.5 * Math.pow((v - st.mean) / st.std, 2)) / (st.std * Math.sqrt(2 * Math.PI));
      if (e >= .5) pts.push(X(v).toFixed(1) + "," + Y(e).toFixed(1));
    }
    g += '<polyline fill="none" stroke="' + C.warn + '" stroke-width="1.6" stroke-dasharray="5 3" points="' + pts.join(" ") + '"/>';
    g += tx(L, T + ph + 13, fmt(lo, 2), { anchor: "start" }) + tx(W - R, T + ph + 13, fmt(hi, 2), { anchor: "end" }) + tx(X(0), T + ph + 13, "0", { anchor: "middle" });
    g += tx(L + pw / 2, H - 3, "weight value", { anchor: "middle" }) + tx(10, T + ph / 2, "count (log)", { anchor: "middle", rot: true });
    return svg(W, H, g, "Histogram of weight values on a log count axis with a bell-curve reference");
  }
  function histVerdict(d) {
    var st = d.stats, hs = d.histogram;
    if (!st || !(st.std > 0)) return "";
    var N = st.numel, beyond = 0, k;
    hs.counts.forEach(function (c, i) { var mid = (hs.edges[i] + hs.edges[i + 1]) / 2; if (Math.abs(mid - st.mean) > 4 * st.std) beyond += c; });
    var expect = N * 6.3e-5, parts = [];
    if (d.distinct_sample && d.distinct_sample <= 512 && N > 4096) parts.push("a <b>comb of about " + d.distinct_sample + " distinct levels</b>: a quantized format, so this is the file's storage and not what the model learned");
    if (st.zero_fraction >= 0.05) parts.push("a <b>spike at zero</b> (" + pct(st.zero_fraction) + " exactly zero): a sparse tensor");
    if (st.kurtosis > 3 && beyond > Math.max(5, 3 * expect)) parts.push("<b>heavy tails</b>: " + MV.int(beyond) + " weights beyond 4σ where a bell curve gives about " + Math.round(expect) + " (excess kurtosis " + fmt(st.kurtosis, 3) + ")");
    else if (st.kurtosis > 10) parts.push("<b>a few extreme values</b> far outside the bulk (excess kurtosis " + fmt(st.kurtosis, 3) + "), so the dashed bell curve fits only the middle");
    if (!parts.length) parts.push("<b>bell-shaped</b>: close to the dashed Gaussian, with no heavy tail (excess kurtosis " + fmt(st.kurtosis, 2) + ")");
    return "<li>" + (d.shape && d.shape.length < 2 ? "Value" : "Weight") + " histogram: " + parts.join("; ") + ".</li>";
  }
  var VERD = { low: ["ok", "Low"], moderate: ["mid", "Moderate"], high: ["bad", "High"], unknown: ["mid", "Unknown"] };
  function pinRows(ins) {
    var o = ins.outliers, rows = "";
    o.spikes.forEach(function (s, i) {
      rows += '<tr data-pin="' + i + '"><td><span class="pintag">' + (i + 1) + '</span></td><td class="mono">[' + MV.int(s.row) + ", " + MV.int(s.col) + "]</td><td class=\"mono\">" + fmt(s.value, 3) + "</td><td>" + times(s.ratio_rms) + " RMS" +
        (s.isolated ? ' <span class="vchip bad">isolated</span>' : "") + "</td><td><button type=\"button\" class=\"btn small\" data-show=\"" + i + "\">Show</button></td></tr>";
    });
    if (ins.shape && ins.shape.length < 2) {
      rows = "";
      o.spikes.filter(function (s, i) { return i === 0 || (s.ratio_rms || 0) >= 2; }).forEach(function (s, i) { rows += '<tr><td><span class="pintag">' + (i + 1) + '</span></td><td class="mono">channel ' + MV.int(s.col) + '</td><td class="mono">' + fmt(s.value, 3) + "</td><td>" + times(s.ratio_rms) + " RMS</td></tr>"; });
      return '<table class="spikes"><thead><tr><th></th><th>channel</th><th>value</th><th>size</th></tr></thead><tbody>' + rows + "</tbody></table>";
    }
    return '<table class="spikes"><thead><tr><th></th><th>[row, col]</th><th>value</th><th>size</th><th></th></tr></thead><tbody>' + rows + "</tbody></table>";
  }
  function outliersCard(ins) {
    var o = ins.outliers, b = body("ins-outliers"), d = S.data;
    if (!b) return;
    if (!o) { b.innerHTML = '<p class="ic-lead">' + esc(ins.skipped || "No outlier scan for this tensor.") + "</p>"; return; }
    var q = o.quant, top = o.spikes[0], h = "";
    var oneD = ins.shape && ins.shape.length < 2, noun = oneD ? "value" : "weight";
    h += '<p class="ic-lead">Largest ' + noun + " <b>" + fmt(o.max, 3) + "</b> = <b>" + times(q.max_over_rms) + "</b> the typical size (RMS " + fmt(o.rms, 3) + "), " + times(q.max_over_p999) + " the 99.9th percentile.</p>";
    if (ins.kind === "down") {
      if (o.super_weight) {
        var sw = o.super_weight;
        h += '<div class="callout bad"><b>Super-weight candidate</b> at <span class="mono">[' + sw.row + ", " + sw.col + "]</span>: " + fmt(sw.value, 3) + ", " + times(sw.ratio_rms) + " the typical weight, and far above its own row and column. " + conf("plausible") +
          "<div class=\"small\">Yu et al. 2024 found single weights like this in an early layer's <span class=\"mono\">mlp.down_proj</span> of several LLM families; removing one collapsed text generation and shifted probability mass to stopwords, and keeping it intact lets simple quantization use much larger blocks. We only see weights: we cannot confirm that it triggers a massive activation, and not every model has one.</div></div>";
      } else {
        h += note("<b>No super-weight candidate:</b> no isolated spike of 20× RMS or more. Yu et al. 2024 report super weights in the <span class=\"mono\">down_proj</span> of early layers of several model families, not in every model.");
      }
    }
    h += pinRows(ins);
    var v4 = VERD[q.verdict4] || VERD.unknown, v8 = VERD[q.verdict8] || VERD.unknown;
    if (oneD) {
      h += note("<b>Quantization:</b> norm gains are tiny tensors that mixed quantization formats normally keep in higher precision (llama.cpp's Q4_K_M files store every norm as F32), so clipping risk matters little here; what matters is which channels they amplify.");
    } else h += '<div class="verdict"><b>Quantization clipping risk</b> ' + conf("plausible") + '<div class="vrow">' + chip(v4[0], "INT4 " + v4[1]) + chip(v8[0], "INT8 " + v8[1]) + "</div>" +
      "<div>With one scale for the whole tensor the 4-bit step would be <b>" + fmt(q.step4_over_rms, 2) + "×</b> the typical weight and the 8-bit step <b>" + fmt(q.step8_over_rms, 2) + "×</b>. This tensor's tail is <b>" + times(q.tail_vs_bell) +
      "</b> as far out as a bell curve of the same size would give (INT4 verdict), and the largest weight is " + times(q.max_over_p999) + " its 99.9th percentile.</div></div>";
    if (!oneD) h += note("Heuristic from this tensor alone, not an accuracy prediction (that needs a benchmark run). Block-wise formats such as Q4_K or AWQ-style per-channel scales isolate outliers and lower the risk. Basis: Dettmers et al. 2022 (outlier features and 8-bit), Yu et al. 2024.");
    h += '<ul class="ic-list">' + histVerdict(d) + "</ul>" + histChart(d);
    b.innerHTML = h;
    // pins on the heatmap
    S.pins = o.spikes.map(function (s, i) { return { row: s.row, col: s.col, tag: String(i + 1), active: false }; });
    var wrap = document.getElementById("pins-wrap");
    if (wrap && ins.shape && ins.shape.length >= 2) wrap.hidden = false;
    MV.emit("pins");
    Array.prototype.forEach.call(b.querySelectorAll("[data-show]"), function (btn) {
      btn.addEventListener("click", function () {
        var i = Number(btn.getAttribute("data-show"));
        S.pins.forEach(function (p, k) { p.active = k === i && !p.active; });
        if (S.tab !== "heat") { var t = document.getElementById("tab-heat"); if (t) t.click(); }
        S.pinsOn = true; var cb = document.getElementById("pins-toggle"); if (cb) cb.checked = true;
        MV.emit("pins");
        var cv = document.getElementById("heat"); if (cv && cv.scrollIntoView) cv.scrollIntoView({ block: "nearest" });
      });
    });
  }

  /* ---- load ---------------------------------------------------------------------------------- */
  function show(ins) { spectralCard(ins); structureCard(ins); outliersCard(ins); MV.emit("insights", ins); }
  function failed(msg) {
    ["ins-spectral", "ins-structure", "ins-outliers"].forEach(function (id) {
      var b = body(id); if (b) b.innerHTML = '<p class="muted small" role="alert">Could not compute this diagnostic (' + esc(msg) + ").</p>";
    });
  }
  MV.on("selecting", function () { S.pins = null; var w = document.getElementById("pins-wrap"); if (w) w.hidden = true; ticket++; });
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
  var pinBox = document.getElementById("pins-toggle");
  if (pinBox) pinBox.addEventListener("change", function () { S.pinsOn = pinBox.checked; MV.emit("pins"); });
})();
