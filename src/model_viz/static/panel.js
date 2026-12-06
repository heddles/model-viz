/* Right-hand panel: what the selected tensor is, how to read the picture, what stands out, numbers. */
(function () {
  "use strict";
  var MV = window.MV, panel = document.getElementById("panel");
  if (!MV || !panel) return;
  var S = MV.state, esc = MV.esc, histLog = false, pending = null;

  function reEsc(s) { return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"); }

  // Glossary: wrap the first occurrence of each term, per card. Escaping happens on the pieces
  // between matches, so server text can never inject markup.
  function glossify(text, gloss, used) {
    text = text == null ? "" : String(text);
    var terms = gloss ? Object.keys(gloss).filter(function (k) { return k && typeof gloss[k] === "string"; }) : [];
    if (!terms.length) return esc(text);
    terms.sort(function (a, b) { return b.length - a.length; });
    var rx = new RegExp("(?<![A-Za-z0-9])(" + terms.map(reEsc).join("|") + ")(?![A-Za-z0-9])", "gi");
    var out = "", last = 0, m;
    while ((m = rx.exec(text))) {
      var key = terms.filter(function (t) { return t.toLowerCase() === m[1].toLowerCase(); })[0];
      if (!key || used[key]) continue;
      used[key] = 1;
      out += esc(text.slice(last, m.index)) + '<span class="gl" tabindex="0" data-def="' + esc(gloss[key]) + '">' + esc(m[1]) + "</span>";
      last = m.index + m[1].length;
    }
    return out + esc(text.slice(last));
  }

  function conf(c) {
    c = String(c || "not known");
    return '<span class="conf" data-c="' + esc(c) + '">' + esc(c) + "</span>";
  }
  function skeleton(name) {
    panel.innerHTML = '<h2 class="title">Loading…</h2><p class="muted mono small">' + esc(name || "") + "</p>" +
      '<div class="skel" style="width:90%"></div><div class="skel" style="width:75%"></div><div class="skel" style="width:82%"></div>' +
      '<div class="skel" style="height:5em;margin-top:1.4rem"></div><div class="skel" style="width:60%"></div><div class="skel" style="width:70%"></div>';
  }

  function is1d(d) { return (d.shape && d.shape.length === 1) || d.rows === 1; }
  function pct(x) { return MV.fmt(x * 100, x >= .1 ? 3 : 2) + "%"; }

  // Which rows, columns or channels. Indices come strongest first from the API and stay in that order.
  function where(p, d) {
    if (!p.axis) return "";
    var items = [];
    if (p.indices && p.indices.length) items = p.indices.map(function (i) { return String(i); });
    else (p.ranges || []).forEach(function (r) { items.push(MV.range(r[0], r[1])); });
    if (!items.length) return "";
    var oneD = is1d(d), noun = oneD ? "channel" : (p.axis === "row" ? "row" : "column");
    var total = typeof p.count === "number" && p.count >= items.length ? p.count : items.length;
    var shown = items.slice(0, 4), more = total - shown.length;
    return noun + (total > 1 || shown[0].indexOf("–") >= 0 ? "s " : " ") + shown.join(", ") + (more > 0 ? " and " + MV.int(more) + " more" : "");
  }

  // One detail line per pattern kind; the ratio means something different for each.
  function detail(p, d) {
    var k = p.kind || "", r = typeof p.ratio === "number" && isFinite(p.ratio) ? p.ratio : null, oneD = is1d(d);
    var typ = oneD ? "the typical gain" : (p.axis === "row" ? "the typical row" : "the typical column");
    if (/^(row|col)_(high|low)$/.test(k)) return [where(p, d), r != null ? MV.fmt(r, 2) + "x " + typ : ""].filter(Boolean).join(" · ");
    if (/^(row|col)_dead$/.test(k)) return [where(p, d), oneD ? "gain of about zero" : "all zero"].filter(Boolean).join(" · ");
    if (k === "discrete_levels") return typeof p.count === "number" ? MV.int(p.count) + " distinct values in a sample" : "";
    if (k === "heavy_tail") return r != null ? "peak is " + MV.fmt(r, 3) + "x the RMS" : "";
    if (k === "sparse") return r != null ? pct(r) + " exact zeros" : "";
    if (k === "row_block_structure") {
      return (p.group_size ? "groups of " + MV.int(p.group_size) + " rows" : "groups of rows") +
        (r != null ? "; strongest and weakest differ by " + MV.fmt(r, 2) + "x" : "");
    }
    return where(p, d);
  }

  function patternCard(p, i, d, gloss) {
    var ex = p.explain || {}, used = {};
    var meta = detail(p, d);
    var guide = typeof ex.guide === "string" && /^[A-Za-z0-9_-]+$/.test(ex.guide) ? ex.guide : "";
    return '<div class="pcard" data-i="' + i + '">' +
      '<div class="hl">' + glossify(ex.headline || p.kind || "Pattern", gloss, used) + "</div>" +
      (meta ? '<div class="muted small mono">' + esc(meta) + "</div>" : "") +
      '<p style="margin:.4rem 0 0">' + glossify(ex.meaning || "", gloss, used) + "</p>" +
      '<div class="acts">' + conf(ex.confidence) +
      (p.axis ? '<button type="button" data-show="' + i + '" aria-pressed="false">Show me</button>' : '<span class="muted small">no single place to point to</span>') +
      (guide ? '<a href="/guide#' + esc(guide) + '">Learn more</a>' : "") + "</div></div>";
  }

  function statRow(k, v) { return "<tr><td>" + k + "</td><td>" + v + "</td></tr>"; }
  function numbers(d) {
    var s = d.stats || {};
    var left = [["mean", MV.fmt(s.mean, 3)], ["std", MV.fmt(s.std, 3)], ["RMS", MV.fmt(s.rms, 3)], ["peak |w|", MV.fmt(s.maxabs, 3)], ["min", MV.fmt(s.min, 3)]];
    var right = [["max", MV.fmt(s.max, 3)], ["zero fraction", MV.fmt(s.zero_fraction, 3)], ["non-finite", MV.int(s.nonfinite_count)],
                 ["kurtosis", MV.fmt(s.kurtosis, 3)], ["elements", MV.int(s.numel)]];
    return '<div class="nums-grid"><table class="nums">' + left.map(function (r) { return statRow(r[0], r[1]); }).join("") +
      '</table><table class="nums">' + right.map(function (r) { return statRow(r[0], r[1]); }).join("") + "</table></div>";
  }

  function histogram(d) {
    var h = d.histogram;
    if (!h || !h.counts || !h.counts.length || !h.edges || h.edges.length !== h.counts.length + 1) return "";
    var W = 360, H = 104, pl = 4, pr = 4, pt = 8, pb = 22, n = h.counts.length, pw = W - pl - pr, ph = H - pt - pb;
    var f = function (c) { return histLog ? Math.log1p(c) : c; }, mx = 0, i;
    for (i = 0; i < n; i++) mx = Math.max(mx, f(h.counts[i]));
    mx = mx || 1;
    var lo = h.edges[0], hi = h.edges[n], span = hi - lo || 1, bars = "";
    for (i = 0; i < n; i++) {
      var x = pl + (h.edges[i] - lo) / span * pw, w = Math.max(.8, (h.edges[i + 1] - h.edges[i]) / span * pw - (n < 120 ? .8 : 0));
      var bh = f(h.counts[i]) / mx * ph;
      if (h.counts[i] > 0) bh = Math.max(bh, 1);
      bars += '<rect x="' + x.toFixed(2) + '" y="' + (pt + ph - bh).toFixed(2) + '" width="' + w.toFixed(2) + '" height="' + bh.toFixed(2) + '"><title>' +
        esc(MV.fmt(h.edges[i], 3) + " to " + MV.fmt(h.edges[i + 1], 3) + ": " + MV.int(h.counts[i])) + "</title></rect>";
    }
    var zero = lo < 0 && hi > 0 ? '<line x1="' + (pl + (0 - lo) / span * pw).toFixed(2) + '" x2="' + (pl + (0 - lo) / span * pw).toFixed(2) + '" y1="' + pt + '" y2="' + (pt + ph) + '" stroke="#9aa4b2" stroke-dasharray="3 3"/>' : "";
    var zl = lo < 0 && hi > 0 ? '<text x="' + (pl + (0 - lo) / span * pw).toFixed(2) + '" y="' + (H - 6) + '" text-anchor="middle">0</text>' : "";
    return '<div class="hist"><div class="row small muted" style="justify-content:space-between;margin-bottom:.2rem"><span>Distribution of values</span>' +
      '<label class="check" style="display:inline-flex;gap:.3rem;align-items:center"><input type="checkbox" id="hist-log"' + (histLog ? " checked" : "") + "> log counts</label></div>" +
      '<svg viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="Histogram of the values of this tensor" font-size="10" fill="#9aa4b2">' +
      '<g fill="#6f8fb3">' + bars + "</g>" + zero +
      '<line x1="' + pl + '" x2="' + (W - pr) + '" y1="' + (pt + ph) + '" y2="' + (pt + ph) + '" stroke="#323a47"/>' +
      '<text x="' + pl + '" y="' + (H - 6) + '">' + esc(MV.fmt(lo, 3)) + "</text>" + zl +
      '<text x="' + (W - pr) + '" y="' + (H - 6) + '" text-anchor="end">' + esc(MV.fmt(hi, 3)) + "</text>" +
      '<text x="' + (W - pr) + '" y="' + (pt + 6) + '" text-anchor="end">' + (histLog ? "log " : "") + "tallest bar: " + esc(MV.int(Math.max.apply(null, h.counts))) + "</text></svg></div>";
  }

  /* ---- model-wide channels --------------------------------------------- */
  function channelHtml(d) {
    var c = S.channels, pats = (d.patterns || []).filter(function (p) { return p.axis; });
    if (!pats.length || c.state === "none" || c.state === "unknown" || c.state === "error") return "";
    if (c.state === "computing") {
      return '<div class="chbox muted small" role="status">Scanning the model for outlier channels… ' + Math.round((c.progress || 0) * 100) + "%</div>";
    }
    var cd = c.data;
    if (!cd || !cd.channels) return "";
    var byCh = {};
    cd.channels.forEach(function (x) { byCh[x.channel] = x; });
    var out = [], seen = {};
    pats.forEach(function (p) {
      var size = p.axis === "col" ? d.cols : d.rows;
      if (size !== cd.hidden_size) return;
      var idx = p.indices && p.indices.length ? p.indices : [];
      if (!idx.length) (p.ranges || []).forEach(function (r) { for (var k = r[0]; k <= r[1] && idx.length < 400; k++) idx.push(k); });
      idx.forEach(function (ch) {
        var x = byCh[ch];
        if (!x || seen[ch]) return;
        seen[ch] = 1;
        var ts = cd.tensors_scanned || {}, t = [];
        if (x.high_in) t.push("<b>" + MV.int(x.high_in) + "</b> of " + MV.int(ts.readers) + " tensors that read the hidden state");
        if (x.writer_high_in) t.push("<b>" + MV.int(x.writer_high_in) + "</b> of " + MV.int(ts.writers) + " tensors that write to it");
        if (!t.length) return;
        var s = "Channel <b>" + MV.int(ch) + "</b> is unusually large in " + t.join(" and in ") + ": a model-wide outlier channel.";
        if (x.norm_ratio > 1.5) s += " Its norm gain is ×" + MV.fmt(x.norm_ratio, 2) + " the median.";
        var ex = (x.examples || []).slice(0, 5).map(function (e) {
          return '<button type="button" class="ex" data-pick="' + esc(e[0]) + '" data-ch="' + ch + '">' + esc(e[0]) + " · ×" + esc(MV.fmt(e[1], 2)) + "</button>";
        }).join("");
        out.push('<div class="chbox">' + s + (ex ? '<div class="muted small" style="margin-top:.4rem">Where it shows up most (click to open):</div>' + ex : "") + "</div>");
      });
    });
    return out.slice(0, 4).join("");
  }
  function refreshChannels() {
    var box = document.getElementById("ch-box");
    if (box && S.data) {
      box.innerHTML = channelHtml(S.data);
      box.parentNode.hidden = !box.innerHTML;
    }
  }

  /* ---- what this shape means: a live reading of this tensor, a legend, and "if trained differently" ---------- */
  function otherModels(d) {
    var el = document.getElementById("model-choices"), list = [], cur = el && el.getAttribute("data-current");
    try { list = JSON.parse(el.textContent || "[]"); } catch (e) { list = []; }
    return list.filter(function (m) { return m && m.id !== cur; }).slice(0, 6).map(function (m) {
      return '<a class="btn" href="/view/' + encodeURIComponent(m.id) + "?tensor=" + encodeURIComponent(d.name) + '#scope-tensor">' + esc(m.name || m.id) + "</a>";
    }).join("");
  }
  function readingHtml(d) {
    var rd = d.reading;
    if (!rd || typeof rd !== "object") return "";
    var h = '<section class="reading"><h3>What this shape means</h3><div class="pcard"><div class="hl">' + esc(rd.headline || "") + "</div>";
    if (rd.points && rd.points.length) h += '<ul class="pts">' + rd.points.map(function (t) { return "<li>" + esc(t) + "</li>"; }).join("") + "</ul>";
    h += "</div>";
    if (rd.legend && rd.legend.length) {
      h += '<details class="shape-legend"><summary>How to read stripes, spikes and flat areas</summary><table>' +
        rd.legend.map(function (r) {
          return "<tr><td><b>" + esc(r.look) + "</b></td><td>" + esc(r.means) + (r.label ? " " + conf(r.label) : "") + "</td></tr>";
        }).join("") + "</table></details>";
    }
    var ic = rd.if_changed, others = otherModels(d);
    if (ic) {
      h += '<div class="pcard"><div class="hl">If the model had been trained differently</div>' +
        (ic.known ? '<p style="margin:.3rem 0 0">' + esc(ic.known) + " " + (ic.known_label ? conf(ic.known_label) : "") + "</p>" : "") +
        (ic.unknown ? '<p style="margin:.4rem 0 0">' + esc(ic.unknown) + " " + (ic.unknown_label ? conf(ic.unknown_label) : "") + "</p>" : "") +
        (others ? '<div class="muted small" style="margin-top:.5rem">Open this same tensor in:</div><div class="guide-actions">' + others + "</div>" : "") + "</div>";
    }
    return h + "</section>";
  }

  /* ---- card 1: what this tensor does, and what its rows and columns physically are ---------------------------- */
  var KINDS = [["q", /(^|[._])(q_proj|attn_q|wq)(\.|_|$)/], ["k", /(^|[._])(k_proj|attn_k|wk)(\.|_|$)/], ["v", /(^|[._])(v_proj|attn_v|wv)(\.|_|$)/],
    ["o", /(^|[._])(o_proj|attn_output|wo|out_proj)(\.|_|$)/], ["gate", /(^|[._])(gate_proj|ffn_gate|w1)(\.|_|$)/], ["up", /(^|[._])(up_proj|ffn_up|w3)(\.|_|$)/],
    ["down", /(^|[._])(down_proj|ffn_down|w2)(\.|_|$)/], ["embed", /(embed_tokens|token_embd|wte)/]];
  MV.kindOf = function (name, ndim) {
    var n = String(name || "").toLowerCase();
    if (ndim === 1) return /norm|(^|[._])ln/.test(n) ? "norm" : "vector";
    for (var i = 0; i < KINDS.length; i++) if (KINDS[i][1].test(n)) return KINDS[i][0];
    return "matrix";
  };
  // In plain words, per kind: which functional unit a row, a column, a stripe and a band are for THIS matrix.
  // Sources: Elhage et al. 2021 (heads), Geva et al. 2021 (feed-forward key-value memories); the reference's ground rule that
  // big is not the same as important applies to every reading here.
  var UNITS = {
    q: { rows: "query features, in blocks: one block of rows per attention head", cols: "residual-stream input channels",
         stripe: "a vertical stripe is one residual channel this head-set reads unusually strongly", band: "a horizontal band is one query feature, or a whole head, with unusually large weights",
         src: "Elhage et al. 2021: each head reads with its own Q and K rows, independently of the others" },
    k: { rows: "key features, in blocks: one block of rows per key/value head (fewer than query heads in grouped-query attention)", cols: "residual-stream input channels",
         stripe: "a vertical stripe is one residual channel the keys read unusually strongly", band: "a horizontal band is one key feature, or a whole KV head, with large weights",
         src: "Elhage et al. 2021: keys decide what each position offers to be attended to" },
    v: { rows: "value features, in blocks: one block of rows per key/value head", cols: "residual-stream input channels",
         stripe: "a vertical stripe is one residual channel the values read unusually strongly", band: "a horizontal band is one value feature, or a whole KV head, with large weights",
         src: "Elhage et al. 2021: values are what a head moves to the position that attends to it" },
    o: { rows: "residual-stream output channels (what attention writes back)", cols: "head outputs, in blocks: one block of columns per attention head",
         stripe: "a vertical stripe is one head-output feature that writes strongly", band: "a horizontal band is one residual channel that attention writes into unusually strongly",
         src: "Elhage et al. 2021: each head writes into the residual stream through its own block of O columns" },
    gate: { rows: "key neurons: each row is one pattern detector reading the residual stream", cols: "residual-stream input channels",
            stripe: "a vertical stripe is one residual channel that many neurons read strongly", band: "a horizontal band is one neuron with unusually large weights",
            src: "Geva et al. 2021 (GPT-style feed-forward; SwiGLU adds a gate, so read it as an analogy)" },
    up: { rows: "key neurons: each row is one pattern detector reading the residual stream", cols: "residual-stream input channels",
          stripe: "a vertical stripe is one residual channel that many neurons read strongly", band: "a horizontal band is one neuron with unusually large weights",
          src: "Geva et al. 2021 (GPT-style feed-forward; SwiGLU adds a gate, so read it as an analogy)" },
    down: { rows: "residual-stream output channels (what the feed-forward writes back)", cols: "value vectors: each column is what one neuron writes when it fires",
            stripe: "a vertical stripe is one neuron whose output is unusually large", band: "a horizontal band is one residual channel that many neurons write into strongly",
            src: "Geva et al. 2021: the second matrix holds the values; Yu et al. 2024 found super weights here" },
    embed: { rows: "tokens: row t is the starting vector of token t", cols: "hidden channels of that vector",
             stripe: "a vertical stripe is one hidden channel that is large for many tokens", band: "a horizontal band is one token with an unusually long vector", src: "" },
    norm: { rows: "", cols: "", stripe: "", band: "", src: "" }
  };
  function cardRole(d, role, gloss, used) {
    var kind = MV.kindOf(d.name, (d.shape || []).length), u = UNITS[kind];
    var h = '<section class="icard" id="ins-role" aria-label="Functional role and geometry"><div class="ic-head"><span class="ic-n">1</span><h3>What this tensor does</h3></div><div class="ic-body">';
    if (role.what) h += "<p>" + glossify(role.what, gloss, used) + "</p>";
    var dl = "";
    if (role.rows) dl += "<dt>Rows</dt><dd>" + glossify(role.rows, gloss, used) + "</dd>";
    if (role.cols) dl += "<dt>Columns</dt><dd>" + glossify(role.cols, gloss, used) + "</dd>";
    if (dl) h += "<dl>" + dl + "</dl>";
    if (u && u.rows) {
      h += '<div class="plain"><div class="muted small">In plain words</div><ul>' +
        "<li><b>Each row</b> is " + esc(u.rows) + ".</li><li><b>Each column</b> is " + esc(u.cols) + ".</li>" +
        "<li>On the heatmap, " + esc(u.stripe) + "; " + esc(u.band) + ".</li></ul>" +
        (u.src ? '<div class="muted small">Basis: ' + esc(u.src) + ".</div>" : "") + "</div>";
    }
    if (role.reading) h += '<p class="muted small" style="margin:.5rem 0 0">' + glossify(role.reading, gloss, used) + "</p>";
    return h + "</div></section>";
  }

  /* ---- render -------------------------------------------------------------- */
  function render(d) {
    var gloss = d.glossary && typeof d.glossary === "object" ? d.glossary : null, role = d.role || {}, fmt = d.format || {};
    var used = {};
    var shape = (d.shape || []).join("×") || "scalar";
    var h = '<h2 class="title">' + esc(role.title || d.name) + "</h2>" +
      '<div class="chips" style="margin:0 0 .7rem">' + '<span class="chip">' + esc(d.dtype || "") + '</span><span class="chip">shape ' + esc(shape) + "</span>" +
      "</div>";
    var more = "";
    var pats = d.patterns || [];
    more += readingHtml(d);
    more += "<section><h3>What stands out</h3>";
    if (pats.length) more += pats.map(function (p, i) { return patternCard(p, i, d, gloss); }).join("");
    else more += '<div class="pcard"><div class="hl">Nothing unusual by our checks</div><p class="muted" style="margin:.3rem 0 0">We looked for rows or columns whose size is far from the typical level, '
      "blocks of exactly zero, and values that are not numbers. None were found, so the picture is mostly smooth texture.</p></div>";
    more += "</section>";
    more += '<section hidden><h3>Model-wide channels</h3><div id="ch-box"></div></section>';
    if (fmt.headline || fmt.meaning) {
      var u2 = {};
      more += "<section><h3>Format</h3><div class=\"pcard\"><div class=\"hl\">" + glossify(fmt.headline || "", gloss, u2) + "</div>" +
        (fmt.meaning ? "<p style=\"margin:.3rem 0 0\">" + glossify(fmt.meaning, gloss, u2) + "</p>" : "") +
        (fmt.confidence ? '<div class="acts">' + conf(fmt.confidence) + "</div>" : "") + "</div></section>";
    }
    more += "<section><h3>Numbers</h3>" + numbers(d) + '<div id="hist-box">' + histogram(d) + "</div></section>";
    h += cardRole(d, role, gloss, used);
    h += '<section class="icard" id="ins-spectral" aria-label="Spectral health and capacity"><div class="ic-head"><span class="ic-n">2</span><h3>Spectral health &amp; capacity</h3></div>' +
      '<div class="ic-body"><div class="skel" style="width:80%"></div><div class="skel" style="width:60%"></div></div></section>';
    h += '<section class="icard" id="ins-structure" aria-label="Structure breakdown"><div class="ic-head"><span class="ic-n">3</span><h3>Structure breakdown</h3></div>' +
      '<div class="ic-body"><div class="skel" style="width:75%"></div><div class="skel" style="width:55%"></div></div></section>';
    h += '<section class="icard" id="ins-outliers" aria-label="Outliers, super-weights and quantization risk"><div class="ic-head"><span class="ic-n">4</span><h3>Outliers, super-weights &amp; quantization risk</h3></div>' +
      '<div class="ic-body"><div class="skel" style="width:70%"></div><div class="skel" style="width:50%"></div></div></section>';
    h += '<details class="more-details"><summary>More: what this shape means, patterns, numbers</summary>' + more + "</details>";
    panel.innerHTML = h;
    refreshChannels();
    panel.scrollTop = 0;
  }

  panel.addEventListener("click", function (ev) {
    var t = ev.target;
    if (!t || !t.closest) return;
    var show = t.closest("[data-show]");
    if (show && S.data) {
      var i = Number(show.getAttribute("data-show")), p = (S.data.patterns || [])[i];
      var on = !(S.hl && S.hl.pi === i);
      S.hl = on && p ? { pi: i, axis: p.axis, indices: p.indices, ranges: p.ranges } : null;
      Array.prototype.forEach.call(panel.querySelectorAll(".pcard"), function (c) { c.classList.remove("active"); });
      Array.prototype.forEach.call(panel.querySelectorAll("[data-show]"), function (b) { b.setAttribute("aria-pressed", "false"); b.textContent = "Show me"; });
      if (on) { show.closest(".pcard").classList.add("active"); show.setAttribute("aria-pressed", "true"); show.textContent = "Hide"; }
      MV.emit("hl");
      return;
    }
    var pick = t.closest("[data-pick]");
    if (pick) { pending = Number(pick.getAttribute("data-ch")); MV.select(pick.getAttribute("data-pick")); }
    var lg = t.closest("#hist-log");
    if (lg) { histLog = lg.checked; document.getElementById("hist-box").innerHTML = histogram(S.data); }
  });

  MV.on("selecting", function (name) { skeleton(name); });
  MV.on("error", function (e) {
    panel.innerHTML = '<h2 class="title">Could not load this tensor</h2><div class="err" role="alert">' + esc(e) + "</div>" +
      '<p class="muted small">Pick another tensor, or reload the page to try again.</p>';
  });
  MV.on("data", function (d) {
    render(d);
    if (pending != null) {
      var cd = S.channels.data, hs = cd && cd.hidden_size, axis = d.cols === hs ? "col" : (d.rows === hs ? "row" : null);
      if (axis) { S.hl = { pi: -1, axis: axis, indices: [pending], ranges: [[pending, pending]] }; MV.emit("hl"); }
      pending = null;
    }
  });
  MV.on("channels", refreshChannels);
})();
