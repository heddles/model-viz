/* Whole-model overview: layer profile, layer-type strip, norm gains, layer x channel map, 3D tab, explanation panel.
   Data: /terrain (heights per layer and bin), /terrain/explain (plain-language reading, may answer 202 while computing),
   /terrain/cell (top tensors of a hovered map cell, fetched lazily). Everything is escaped; no inline handlers. */
(function () {
  "use strict";
  var root = document.getElementById("overview");
  var MV = window.MV;
  if (!root || !MV) return;
  var esc = MV.esc, NS = "http://www.w3.org/2000/svg";
  var terrainUrl = root.getAttribute("data-terrain-url"), statusUrl = root.getAttribute("data-status-url");
  var explainUrl = root.getAttribute("data-explain-url"), layerUrl = root.getAttribute("data-layer-url") || "";
  var cellUrl = root.getAttribute("data-cell-url") || (terrainUrl + "/cell");
  var panelBody = document.getElementById("ov-panel-body");
  var bodies = {};
  Array.prototype.forEach.call(root.querySelectorAll("[data-ov]"), function (b) { bodies[b.getAttribute("data-ov")] = b; });

  var C = { text: "#e6e8eb", muted: "#9aa4b2", faint: "#6b7584", grid: "#262d38", axis: "#323a47", surface: "#161b22",
            line: "#7aa2f7", warn: "#e3b563" };
  // Categorical slots in fixed order (dark-surface steps); label ink per slot.
  var CAT = [["#3987e5", "#fff"], ["#d95926", "#fff"], ["#199e70", "#fff"], ["#c98500", "#0b0b0b"], ["#d55181", "#fff"],
             ["#9085e9", "#fff"], ["#e66767", "#fff"], ["#008300", "#fff"]];
  var GLOSS = {
    "RMS": "Root mean square: the typical size of a weight, ignoring its sign.",
    "norm gain": "The learned per-channel scale a normalisation layer applies to its input.",
    "norm gains": "The learned per-channel scale a normalisation layer applies to its input.",
    "median": "The middle value: half the layers are above it, half below.",
    "dense": "Every token goes through the same feed-forward block.",
    "MoE": "Mixture of experts: a router sends each token to a few of many small feed-forward blocks.",
    "NVFP4": "A 4-bit floating point storage format with a scale per small block of weights.",
    "BF16": "16-bit brain floating point: the usual full-precision storage format.",
    "sliding window": "Attention that only looks at the most recent tokens.",
    "log10": "Base-10 logarithm: each +1 is ten times bigger."
  };

  var T = null, X = null, terrainErr = "", explainState = "loading", explainErr = "";
  var hl = null, hoverI = null, compress = false, geo = null, shownNorms = false;

  /* ---- small helpers ---------------------------------------------------- */
  function median(a) {
    var s = a.slice().sort(function (x, y) { return x - y; }), n = s.length;
    return n ? (n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2) : NaN;
  }
  function quant(sorted, q) {
    if (!sorted.length) return NaN;
    var p = q * (sorted.length - 1), lo = Math.floor(p), hi = Math.ceil(p);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (p - lo);
  }
  function fp(x, plus) {  // signed percent
    if (typeof x !== "number" || !isFinite(x)) return "n/a";
    var a = Math.abs(x), s = a >= 10 ? a.toFixed(0) : a.toFixed(1);
    if (Number(s) === 0) return "0%";
    return (x < 0 ? "−" : (plus === false ? "" : "+")) + s + "%";
  }
  function num(x, sig) { return MV.fmt(x, sig || 3); }
  function reEsc(s) { return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"); }
  function glossify(text) {
    text = text == null ? "" : String(text);
    var terms = Object.keys(GLOSS).sort(function (a, b) { return b.length - a.length; });
    var rx = new RegExp("(?<![A-Za-z0-9])(" + terms.map(reEsc).join("|") + ")(?![A-Za-z0-9])", "gi");
    var out = "", last = 0, m, used = {};
    while ((m = rx.exec(text))) {
      var key = terms.filter(function (t) { return t.toLowerCase() === m[1].toLowerCase(); })[0];
      if (!key || used[key]) continue;
      used[key] = 1;
      out += esc(text.slice(last, m.index)) + '<span class="gl" tabindex="0" data-def="' + esc(GLOSS[key]) + '">' + esc(m[1]) + "</span>";
      last = m.index + m[1].length;
    }
    return out + esc(text.slice(last));
  }
  function svgText(x, y, t, o) {
    o = o || {};
    return '<text x="' + x.toFixed(1) + '" y="' + y.toFixed(1) + '" fill="' + (o.fill || C.muted) + '" font-size="' + (o.size || 11) +
      '" text-anchor="' + (o.anchor || "start") + '"' + (o.weight ? ' font-weight="' + o.weight + '"' : "") + (o.rot ? ' transform="rotate(-90 ' + x.toFixed(1) + " " + y.toFixed(1) + ')"' : "") +
      ">" + esc(t) + "</text>";
  }
  function niceTicks(lo, hi, want) {
    var span = hi - lo || 1, raw = span / want, mag = Math.pow(10, Math.floor(Math.log10(raw))), f = raw / mag;
    var step = (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10) * mag, out = [];
    for (var v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
    return out;
  }
  function say(msg) {
    Array.prototype.forEach.call(root.querySelectorAll(".ov-status"), function (el) { el.textContent = msg; });
  }
  function showErr(name, msg) {
    var b = bodies[name];
    if (b) b.innerHTML = '<div class="err" role="alert">' + esc(msg) + "</div>";
  }

  /* ---- normalise the two data sources into one layer list --------------- */
  var L = [], medLog = NaN, binsN = 0;
  function build() {
    var med = NaN, tl = [];
    if (T && T.heights && T.heights.length) {
      var flat = [];
      T.heights.forEach(function (r) { r.forEach(function (v) { flat.push(v); }); });
      med = median(flat); binsN = T.bins || (T.heights[0] || []).length;
      T.layers.forEach(function (id, i) {
        var row = T.heights[i], s = row.slice().sort(function (a, b) { return a - b; });
        var rel = function (v) { return (Math.pow(10, v - med) - 1) * 100; };
        var nr = T.norms && T.norms[i], g = null;
        if (nr && nr.length) g = median(nr.map(function (v) { return Math.pow(10, v); }));
        tl.push({ id: id, level: median(row), rel: rel(median(row)), lo: rel(quant(s, .1)), hi: rel(quant(s, .9)), norm: g, kind: null, tags: [] });
      });
    }
    var xs = X && X.layers && X.layers.length ? X.layers : null;
    if (X && X.scale && typeof X.scale.median_log10 === "number") med = X.scale.median_log10;
    if (xs) {
      var byId = {};
      tl.forEach(function (l) { byId[l.id] = l; });
      L = xs.map(function (x) {
        var t = byId[x.layer] || {};
        var b = Array.isArray(x.band_pct) ? x.band_pct : [t.lo, t.hi];
        return { id: x.layer, level: typeof x.level_log10 === "number" ? x.level_log10 : t.level,
                 rel: typeof x.rel_pct === "number" ? x.rel_pct : t.rel, lo: b[0], hi: b[1],
                 norm: typeof x.norm_gain === "number" ? x.norm_gain : (x.norm_gain === null ? null : t.norm),
                 kind: x.kind || null, tags: Array.isArray(x.tags) ? x.tags : [] };
      });
    } else L = tl;
    L.forEach(function (l, i) { l.i = i; });
    medLog = med;
  }
  function relOf(h) { return (Math.pow(10, h - medLog) - 1) * 100; }
  function hasData() { return L.length > 0; }

  /* ---- geometry shared by the x-aligned charts -------------------------- */
  function computeGeo() {
    var b = bodies["ov-profile"], W = Math.max(320, b.clientWidth || 640), n = L.length;
    var ML = 92, MR = 14;
    geo = { W: W, n: n, ML: ML, MR: MR, step: (W - ML - MR) / Math.max(1, n) };
    geo.xc = function (i) { return ML + (i + .5) * geo.step; };
  }
  function xTicks() {
    var every = [1, 2, 4, 5, 8, 10, 12, 16, 20, 25].filter(function (k) { return k * geo.step >= 24; })[0] || 25, out = [], i;
    for (i = 0; i < geo.n; i += every) out.push(i);
    if (out.length && geo.n - 1 > out[out.length - 1] && (geo.n - 1 - out[out.length - 1]) * geo.step >= 24) out.push(geo.n - 1);
    return out;
  }
  function hlSet() {
    var s = {};
    if (hl && hl.layers) hl.layers.forEach(function (x) { s[x] = 1; });
    return s;
  }
  function hlBands(top, h) {  // translucent columns for highlighted layers
    var s = hlSet(), out = "";
    L.forEach(function (l) {
      if (s[l.id]) out += '<rect x="' + (geo.xc(l.i) - geo.step / 2).toFixed(1) + '" y="' + top + '" width="' + geo.step.toFixed(1) + '" height="' + h +
        '" fill="' + C.warn + '" opacity=".16"/>';
    });
    return out;
  }
  function xAxis(y, title) {
    var h = "";
    xTicks().forEach(function (i) {
      var id = L[i].id;
      h += '<a href="' + esc(layerUrl + id) + '" class="ov-tick"><text x="' + geo.xc(i).toFixed(1) + '" y="' + (y + 14) + '" fill="' + C.muted +
        '" font-size="11" text-anchor="middle">' + esc(id) + "</text></a>";
      h += '<line x1="' + geo.xc(i).toFixed(1) + '" x2="' + geo.xc(i).toFixed(1) + '" y1="' + y + '" y2="' + (y + 3) + '" stroke="' + C.axis + '"/>';
    });
    if (title) h += svgText(geo.ML + (geo.W - geo.ML - geo.MR) / 2, y + 28, title, { anchor: "middle", fill: C.faint });
    return h;
  }
  function wrap(name, H, inner) {
    bodies[name].innerHTML = '<svg viewBox="0 0 ' + geo.W + " " + H + '" width="' + geo.W + '" height="' + H + '" role="img" aria-label="' +
      esc(name === "ov-profile" ? "Weight level per layer as a percentage of the model median" : name === "ov-strip" ? "Layer types" : "Median norm gain per layer") +
      '">' + inner + '</svg><div class="ov-hline" hidden></div><div class="tip" hidden></div>';
  }

  /* ---- 1. layer profile -------------------------------------------------- */
  function drawProfile() {
    var H = 262, MT = 16, MB = 40, pl = geo.ML, pr = geo.W - geo.MR, ph = H - MT - MB;
    var lo = 0, hi = 0;
    L.forEach(function (l) { [l.rel, l.lo, l.hi].forEach(function (v) { if (isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); } }); });
    var pad = Math.max((hi - lo) * .12, 1);
    lo -= pad; hi += pad;
    var y = function (v) { return MT + (hi - v) / (hi - lo) * ph; };
    var g = "";
    niceTicks(lo, hi, 5).forEach(function (t) {
      g += '<line x1="' + pl + '" x2="' + pr + '" y1="' + y(t).toFixed(1) + '" y2="' + y(t).toFixed(1) + '" stroke="' + (t === 0 ? C.muted : C.grid) +
        '" stroke-width="' + (t === 0 ? 1.5 : 1) + '"/>';
      g += svgText(pl - 8, y(t) + 4, t === 0 ? "0%" : fp(t), { anchor: "end", fill: t === 0 ? C.text : C.muted });
    });
    g += svgText(12, MT + ph / 2, "weight size, % vs model median", { anchor: "middle", rot: true, fill: C.faint });
    g += hlBands(MT, ph);
    var band = "", up = [], dn = [];
    L.forEach(function (l) { up.push(geo.xc(l.i).toFixed(1) + "," + y(l.hi).toFixed(1)); dn.unshift(geo.xc(l.i).toFixed(1) + "," + y(l.lo).toFixed(1)); });
    band = '<polygon points="' + up.concat(dn).join(" ") + '" fill="' + C.line + '" opacity=".2"/>';
    var line = '<polyline fill="none" stroke="' + C.line + '" stroke-width="2" stroke-linejoin="round" points="' +
      L.map(function (l) { return geo.xc(l.i).toFixed(1) + "," + y(l.rel).toFixed(1); }).join(" ") + '"/>';
    var s = hlSet(), dots = "";
    L.forEach(function (l) {
      dots += '<circle cx="' + geo.xc(l.i).toFixed(1) + '" cy="' + y(l.rel).toFixed(1) + '" r="' + (s[l.id] ? 5.5 : 4) + '" fill="' + C.line +
        '" stroke="' + (s[l.id] ? C.warn : C.surface) + '" stroke-width="2"/>';
    });
    // Direct labels on the strongest outliers only.
    var order = L.slice().sort(function (a, b) { return Math.abs(b.rel) - Math.abs(a.rel); }).slice(0, 3), lab = "", used = [];
    var thr = Math.max(4, 0.25 * Math.abs(order[0] ? order[0].rel : 0));
    order.forEach(function (l) {
      if (Math.abs(l.rel) < thr || used.some(function (u) { return Math.abs(u - l.i) * geo.step < 70; })) return;
      used.push(l.i);
      var x = geo.xc(l.i), anchor = x < pl + 50 ? "start" : (x > pr - 50 ? "end" : "middle");
      var dx = anchor === "start" ? 8 : (anchor === "end" ? -8 : 0), ty = l.rel < 0 ? y(l.rel) + 18 : y(l.rel) - 10;
      lab += svgText(x + dx, ty, "layer " + l.id + ": " + fp(l.rel), { anchor: anchor, fill: C.text, size: 12, weight: 600 });
    });
    wrap("ov-profile", H, g + band + line + dots + lab + xAxis(MT + ph + 2, "layer number (0 = input end)"));
  }

  /* ---- 2. layer types strip --------------------------------------------- */
  var KROWS = [["mlp", "MLP"], ["attention", "Attention"], ["storage", "Storage"]];
  var KNAMES = { dense: "Dense", moe: "MoE", none: "No MLP", full: "Full", sliding: "Sliding window", linear: "Linear" };
  var KCODE = { dense: "D", moe: "M", none: "–", full: "F", sliding: "S", linear: "L" };
  function legendItems(key) {
    var out = [], seen = {}, leg = X && X.kinds_legend && X.kinds_legend[key];
    function add(v, label) {
      v = String(v);
      if (seen[v]) return;
      seen[v] = 1; out.push({ value: v, label: label || KNAMES[v] || v });
    }
    if (Array.isArray(leg)) leg.forEach(function (o) {
      if (o && typeof o === "object") add(o.value != null ? o.value : (o.id != null ? o.id : (o.key != null ? o.key : o.label)), o.label || o.name);
      else add(o);
    });
    L.forEach(function (l) { var v = l.kind && l.kind[key]; if (v != null) add(v); });
    return out;
  }
  var stripInfo = null;
  function buildStrip() {
    var rows = [], k = 0;
    KROWS.forEach(function (r) {
      var has = L.some(function (l) { return l.kind && l.kind[r[0]] != null; });
      if (!has) return;
      var items = legendItems(r[0]), map = {};
      items.forEach(function (it) {
        var c = it.value === "none" ? ["#4a5260", "#fff"] : CAT[k++ % CAT.length];
        it.color = c[0]; it.ink = c[1]; it.code = KCODE[it.value] || it.label.slice(0, 2).toUpperCase(); map[it.value] = it;
      });
      rows.push({ key: r[0], label: r[1], items: items, map: map });
    });
    stripInfo = rows;
  }
  function drawStrip() {
    var sec = document.getElementById("ov-strip");
    buildStrip();
    if (!stripInfo.length) { sec.hidden = true; return; }
    sec.hidden = false;
    var RH = 22, gap = 6, H = stripInfo.length * (RH + gap) + 2, g = "", s = hlSet();
    g += hlBands(0, H);
    stripInfo.forEach(function (r, ri) {
      var y = 2 + ri * (RH + gap);
      g += svgText(geo.ML - 8, y + 15, r.label, { anchor: "end" });
      L.forEach(function (l) {
        var v = l.kind && l.kind[r.key], it = v != null ? r.map[String(v)] : null;
        if (!it) { g += '<rect x="' + (geo.xc(l.i) - geo.step / 2 + 1).toFixed(1) + '" y="' + y + '" width="' + Math.max(1, geo.step - 2).toFixed(1) + '" height="' + RH + '" rx="3" fill="none" stroke="' + C.axis + '"/>'; return; }
        g += '<rect x="' + (geo.xc(l.i) - geo.step / 2 + 1).toFixed(1) + '" y="' + y + '" width="' + Math.max(1, geo.step - 2).toFixed(1) + '" height="' + RH +
          '" rx="3" fill="' + it.color + '"' + (s[l.id] ? ' stroke="' + C.warn + '" stroke-width="2"' : "") + "/>";
        if (geo.step >= 15) g += svgText(geo.xc(l.i), y + 15, it.code, { anchor: "middle", fill: it.ink, size: 11, weight: 600 });
      });
    });
    wrap("ov-strip", H, g);
    var leg = stripInfo.map(function (r) {
      return '<span class="ov-lg"><span class="muted">' + esc(r.label) + ":</span> " + r.items.map(function (it) {
        return '<span class="ov-sw"><i style="background:' + it.color + '"></i>' + esc(it.label) + "</span>";
      }).join(" ") + "</span>";
    }).join("");
    bodies["ov-strip"].insertAdjacentHTML("beforeend", '<div class="ov-legend-row">' + leg + "</div>");
  }

  /* ---- 3. norm gains ----------------------------------------------------- */
  function drawNorms() {
    var sec = document.getElementById("ov-norms"), vals = L.filter(function (l) { return typeof l.norm === "number" && l.norm > 0 && isFinite(l.norm); });
    if (!vals.length) { sec.hidden = true; return; }
    sec.hidden = false;
    var mn = Math.min.apply(null, vals.map(function (l) { return l.norm; })), mx = Math.max.apply(null, vals.map(function (l) { return l.norm; }));
    var logY = mx / mn > 10, H = 170, MT = 12, MB = 40, pl = geo.ML, pr = geo.W - geo.MR, ph = H - MT - MB;
    var a = logY ? Math.log10(mn) : mn, b = logY ? Math.log10(mx) : mx, pad = (b - a) * .1 || Math.abs(b) * .1 || 1;
    a -= pad; b += pad;
    var tv = function (v) { return logY ? Math.log10(v) : v; };
    var y = function (v) { return MT + (b - tv(v)) / (b - a) * ph; }, g = "", ticks = [];
    if (logY) {
      for (var e = Math.ceil(a); e <= b; e++) ticks.push(Math.pow(10, e));
      if (ticks.length < 3) { var e0 = Math.floor(a); [2, 5].forEach(function (m) { for (var q = e0; q <= Math.ceil(b); q++) { var t = m * Math.pow(10, q); if (Math.log10(t) >= a && Math.log10(t) <= b) ticks.push(t); } }); ticks.sort(function (p, q) { return p - q; }); }
    } else ticks = niceTicks(a, b, 4);
    // enough decimals that neighbouring ticks never print alike ("1, 1, 1, 0.99, 0.99")
    var dec = 0;
    if (!logY && ticks.length > 1) { var stp = Math.abs(ticks[1] - ticks[0]); dec = stp > 0 ? Math.max(0, Math.min(6, Math.ceil(-Math.log10(stp)))) : 2; }
    ticks.forEach(function (t) {
      g += '<line x1="' + pl + '" x2="' + pr + '" y1="' + y(t).toFixed(1) + '" y2="' + y(t).toFixed(1) + '" stroke="' + C.grid + '"/>';
      g += svgText(pl - 8, y(t) + 4, logY ? num(t, 2) : t.toFixed(dec), { anchor: "end" });
    });
    g += svgText(14, MT + ph / 2, logY ? "gain multiplier (log scale)" : "gain multiplier (1 = unchanged)", { anchor: "middle", rot: true, fill: C.faint });
    g += hlBands(MT, ph);
    var segs = [], cur = [];
    L.forEach(function (l) {
      if (typeof l.norm === "number" && l.norm > 0) cur.push(geo.xc(l.i).toFixed(1) + "," + y(l.norm).toFixed(1));
      else { if (cur.length) segs.push(cur); cur = []; }
    });
    if (cur.length) segs.push(cur);
    segs.forEach(function (s) { g += '<polyline fill="none" stroke="' + C.line + '" stroke-width="2" points="' + s.join(" ") + '"/>'; });
    var s = hlSet();
    vals.forEach(function (l) {
      g += '<circle cx="' + geo.xc(l.i).toFixed(1) + '" cy="' + y(l.norm).toFixed(1) + '" r="' + (s[l.id] ? 5 : 3.5) + '" fill="' + C.line + '" stroke="' + (s[l.id] ? C.warn : C.surface) + '" stroke-width="2"/>';
    });
    wrap("ov-norms", H, g + xAxis(MT + ph + 2, "layer number (0 = input end)"));
  }

  /* ---- hover on the x-aligned charts ------------------------------------ */
  function kindText(l) {
    var out = [];
    stripInfo.forEach(function (r) {
      var v = l.kind && l.kind[r.key], it = v != null ? r.map[String(v)] : null;
      if (it) out.push(r.label + ": " + it.label);
    });
    if (l.kind && l.kind.heads) out.push(l.kind.heads + " heads");
    return out;
  }
  var TIPS = {
    "ov-profile": function (l) {
      return "<b>Layer " + esc(l.id) + "</b><br>" + esc(fp(l.rel)) + " vs the model median<br><span class=\"sub\">RMS " + esc(num(Math.pow(10, l.level))) +
        " (median " + esc(num(Math.pow(10, medLog))) + ")<br>middle 80% of channels: " + esc(fp(l.lo)) + " to " + esc(fp(l.hi)) + "</span>" +
        (l.tags.length ? "<br><span class=\"sub\">" + esc(l.tags.join(", ")) + "</span>" : "") + '<br><span class="sub">click to open</span>';
    },
    "ov-strip": function (l) {
      var k = kindText(l);
      return "<b>Layer " + esc(l.id) + "</b><br>" + (k.length ? k.map(esc).join("<br>") : "no type information") +
        (l.tags.length ? "<br><span class=\"sub\">" + esc(l.tags.join(", ")) + "</span>" : "");
    },
    "ov-norms": function (l) {
      return "<b>Layer " + esc(l.id) + "</b><br>" + (typeof l.norm === "number" ? "median norm gain " + esc(num(l.norm)) : "no norm gain for this layer");
    }
  };
  function setHover(i) {
    hoverI = i;
    ["ov-profile", "ov-strip", "ov-norms"].forEach(function (n) {
      var ln = bodies[n].querySelector(".ov-hline");
      if (!ln) return;
      if (i == null || !geo) { ln.hidden = true; return; }
      ln.hidden = false; ln.style.left = (geo.xc(i) - geo.step / 2).toFixed(1) + "px"; ln.style.width = geo.step.toFixed(1) + "px";
    });
  }
  function placeTip(tip, body, ev) {
    var r = body.getBoundingClientRect(), x = ev.clientX - r.left + 14, y = ev.clientY - r.top + 14;
    tip.hidden = false;
    if (x + tip.offsetWidth > r.width - 4) x = ev.clientX - r.left - tip.offsetWidth - 14;
    if (y + tip.offsetHeight > r.height) y = Math.max(0, ev.clientY - r.top - tip.offsetHeight - 10);
    tip.style.left = Math.max(0, x) + "px"; tip.style.top = y + "px";
  }
  function layerAt(body, ev) {
    if (!geo) return -1;
    var x = ev.clientX - body.getBoundingClientRect().left, i = Math.floor((x - geo.ML) / geo.step);
    return i >= 0 && i < geo.n ? i : -1;
  }
  ["ov-profile", "ov-strip", "ov-norms"].forEach(function (name) {
    var b = bodies[name];
    b.addEventListener("pointermove", function (ev) {
      var i = layerAt(b, ev), tip = b.querySelector(".tip");
      if (i < 0 || !tip) { setHover(null); if (tip) tip.hidden = true; return; }
      setHover(i);
      tip.innerHTML = TIPS[name](L[i]);
      placeTip(tip, b, ev);
    });
    b.addEventListener("pointerleave", function () { setHover(null); var t = b.querySelector(".tip"); if (t) t.hidden = true; });
    b.addEventListener("click", function (ev) {
      if (ev.target.closest && ev.target.closest("a")) return;
      var i = layerAt(b, ev);
      if (i >= 0) window.location.href = layerUrl + L[i].id;
    });
  });

  /* ---- 4. layer x channel map ------------------------------------------- */
  var map = null, cellCache = {}, cellTimer = null, cellSeq = 0;
  function drawMap() {
    var b = bodies.map;
    if (!T || !T.heights || !T.heights.length) return;
    var R = T.layers.length, B = binsN, W = Math.max(320, b.clientWidth || 640), ML = geo ? geo.ML : 92, MR = 14, MB = 40;
    var cellH = Math.max(3, Math.min(24, Math.floor(400 / R))), H = R * cellH, pw = W - ML - MR, cw = pw / B;
    b.innerHTML = '<canvas class="ov-mapcv" aria-label="Layer by channel map of weight level versus the model median"></canvas>' +
      '<div class="ov-cellhl" hidden></div><div class="tip" hidden></div>';
    var cv = b.firstChild, g = MV.setupCanvas(cv, W, H + MB);
    var rel = T.heights.map(function (row) { return row.map(relOf); }), m = 0;
    rel.forEach(function (row) { row.forEach(function (v) { if (Math.abs(v) > m) m = Math.abs(v); }); });
    m = m || 1;
    g.clearRect(0, 0, W, H + MB);
    var i, j;
    for (i = 0; i < R; i++) for (j = 0; j < B; j++) {
      g.fillStyle = MV.css(MV.signedRGB(MV.unit(rel[i][j], m, compress)));
      g.fillRect(ML + j * cw, i * cellH, cw + .6, cellH + .6);
    }
    g.font = "11px system-ui, sans-serif"; g.fillStyle = C.muted;
    g.textAlign = "right"; g.textBaseline = "middle";
    var every = Math.max(1, Math.ceil(14 / cellH));
    for (i = 0; i < R; i += every) g.fillText(String(T.layers[i]), ML - 6, i * cellH + cellH / 2);
    g.save(); g.translate(12, H / 2); g.rotate(-Math.PI / 2); g.textAlign = "center"; g.fillStyle = C.faint; g.fillText("layer", 0, 0); g.restore();
    g.textAlign = "center"; g.textBaseline = "top";
    var tk = Math.min(8, B), hidden = T.hidden || B;
    for (var t = 0; t <= tk; t++) {
      var bin = Math.min(B, Math.round(t * B / tk)), x = ML + bin * cw, ch = Math.round(bin * hidden / B);
      g.strokeStyle = C.axis; g.beginPath(); g.moveTo(x, H); g.lineTo(x, H + 3); g.stroke();
      g.textAlign = t === 0 ? "left" : (t === tk ? "right" : "center");
      g.fillText(String(ch), x, H + 6);
    }
    g.textAlign = "center"; g.fillStyle = C.faint; g.fillText("channel (hidden dimension)", ML + pw / 2, H + 22);
    if (hl) {   // highlight rows and channels
      g.strokeStyle = C.warn; g.lineWidth = 2;
      var s = hlSet();
      T.layers.forEach(function (id, ri) { if (s[id]) g.strokeRect(ML - 1, ri * cellH - .5, pw + 2, cellH + 1); });
      if (hl.channels && hl.channels.length === 2) {
        var b0 = hl.channels[0] * B / hidden, b1 = (hl.channels[1] + 1) * B / hidden;
        g.strokeRect(ML + b0 * cw, -1, Math.max(2, (b1 - b0) * cw), H + 2);
      }
    }
    map = { m: m, ML: ML, cw: cw, cellH: cellH, R: R, B: B, H: H, rel: rel };
    drawLegend(m);
  }
  function drawLegend(m) {
    var c = document.getElementById("ov-legend");
    if (!c) return;
    var W = 320, H = 50, g = MV.setupCanvas(c, W, H), x0 = 10, x1 = W - 10, y0 = 4, bh = 12, x;
    g.clearRect(0, 0, W, H);
    for (x = x0; x < x1; x++) { g.fillStyle = MV.css(MV.signedRGB((x - x0) / (x1 - x0) * 2 - 1)); g.fillRect(x, y0, 1.5, bh); }
    g.strokeStyle = C.axis; g.strokeRect(x0 - .5, y0 - .5, x1 - x0 + 1, bh + 1);
    g.font = "11px system-ui, sans-serif"; g.textBaseline = "top"; g.fillStyle = C.muted;
    [-1, -.5, 0, .5, 1].forEach(function (t, i) {
      var px = x0 + (t + 1) / 2 * (x1 - x0), v = MV.unitInv(t, m, compress);
      g.strokeStyle = C.muted; g.beginPath(); g.moveTo(px, y0 + bh); g.lineTo(px, y0 + bh + 3); g.stroke();
      g.textAlign = i === 0 ? "left" : (i === 4 ? "right" : "center");
      g.fillText(t === 0 ? "0%" : fp(v), i === 0 ? x0 : (i === 4 ? x1 : px), y0 + bh + 5);
    });
    g.textAlign = "left"; g.fillStyle = C.faint; g.fillText("% vs model median", x0, y0 + bh + 18);
    if (compress) { g.textAlign = "right"; g.fillText("compressed (sqrt)", x1, y0 + bh + 18); }
  }
  function cell(layer, bin) {
    var k = layer + "," + bin;
    if (!cellCache[k]) {
      cellCache[k] = fetch(cellUrl + "?layer=" + layer + "&bin=" + bin).then(function (r) {
        if (!r.ok) throw new Error("HTTP " + r.status);
        return r.json();
      });
      cellCache[k].catch(function () { delete cellCache[k]; });
    }
    return cellCache[k];
  }
  function mapAt(ev) {
    if (!map) return null;
    var b = bodies.map, cv = b.querySelector("canvas"), r = cv.getBoundingClientRect();
    var j = Math.floor((ev.clientX - r.left - map.ML) / map.cw), i = Math.floor((ev.clientY - r.top) / map.cellH);
    return j >= 0 && j < map.B && i >= 0 && i < map.R ? { i: i, j: j, r: r } : null;
  }
  (function () {
    var b = bodies.map;
    b.addEventListener("pointermove", function (ev) {
      var p = mapAt(ev), tip = b.querySelector(".tip"), hlr = b.querySelector(".ov-cellhl");
      if (!p || !tip) { if (tip) tip.hidden = true; if (hlr) hlr.hidden = true; clearTimeout(cellTimer); cellSeq++; return; }
      var layer = T.layers[p.i], hidden = T.hidden || map.B, c0 = Math.round(p.j * hidden / map.B), c1 = Math.round((p.j + 1) * hidden / map.B) - 1;
      var v = map.rel[p.i][p.j], base = "<b>Layer " + esc(layer) + "</b> · channels " + esc(c0) + "–" + esc(c1) + "<br>" + esc(fp(v)) +
        " vs the model median<br><span class=\"sub\">RMS " + esc(num(Math.pow(10, T.heights[p.i][p.j]))) + "</span>";
      tip.innerHTML = base + '<br><span class="sub ov-top">looking up the main contributor…</span>';
      hlr.hidden = false;
      hlr.style.left = (map.ML + p.j * map.cw) + "px"; hlr.style.top = (p.i * map.cellH) + "px";
      hlr.style.width = Math.max(2, map.cw) + "px"; hlr.style.height = map.cellH + "px";
      placeTip(tip, b, ev);
      clearTimeout(cellTimer);
      var my = ++cellSeq;
      cellTimer = setTimeout(function () {
        cell(layer, p.j).then(function (d) {
          if (my !== cellSeq) return;
          var t = d.tensors && d.tensors[0], el = tip.querySelector(".ov-top");
          if (el) el.textContent = t ? "main contributor: " + t.name + " (" + t.role + ", " + Math.round(t.share * 100) + "%)" : "";
        }).catch(function () { var el = tip.querySelector(".ov-top"); if (el && my === cellSeq) el.textContent = ""; });
      }, 150);
    });
    b.addEventListener("pointerleave", function () {
      var tip = b.querySelector(".tip"), hlr = b.querySelector(".ov-cellhl");
      if (tip) tip.hidden = true; if (hlr) hlr.hidden = true; clearTimeout(cellTimer); cellSeq++;
    });
    b.addEventListener("click", function (ev) {
      var p = mapAt(ev);
      if (p) window.location.href = layerUrl + T.layers[p.i];
    });
  })();

  /* ---- right panel ------------------------------------------------------ */
  function conf(c) { c = String(c || "not known"); return '<span class="conf" data-c="' + esc(c) + '">' + esc(c) + "</span>"; }
  function where(n) {
    var parts = [];
    if (n.layers && n.layers.length) {
      var ls = n.layers.slice().sort(function (a, b) { return a - b; }), runs = [], s = ls[0], p = ls[0], k;
      for (k = 1; k <= ls.length; k++) {
        if (k < ls.length && ls[k] === p + 1) { p = ls[k]; continue; }
        runs.push(MV.range(s, p)); s = ls[k]; p = ls[k];
      }
      parts.push((ls.length > 1 ? "layers " : "layer ") + runs.slice(0, 5).join(", ") + (runs.length > 5 ? " …" : ""));
    }
    if (n.channels && n.channels.length === 2) parts.push("channels " + MV.range(n.channels[0], n.channels[1]));
    return parts.join(" · ");
  }
  function notableCard(n, i) {
    var guide = typeof n.guide === "string" && /^[A-Za-z0-9_-]+$/.test(n.guide) ? n.guide : "";
    var can = (n.layers && n.layers.length) || (n.channels && n.channels.length === 2), meta = where(n);
    return '<div class="pcard' + (hl && hl.i === i ? " active" : "") + '"><div class="hl">' + glossify(n.headline || n.kind || "Pattern") + "</div>" +
      (meta ? '<div class="muted small mono">' + esc(meta) + "</div>" : "") +
      '<p style="margin:.4rem 0 0">' + glossify(n.meaning || "") + "</p>" +
      '<div class="acts">' + conf(n.confidence) +
      (can ? '<button type="button" data-ovshow="' + i + '" aria-pressed="' + (hl && hl.i === i ? "true" : "false") + '">' + (hl && hl.i === i ? "Hide" : "Show me") + "</button>" : "") +
      (guide ? '<a href="/guide#' + esc(guide) + '">Learn more</a>' : "") + "</div></div>";
  }
  function scaleHtml() {
    var rows = [];
    if (isFinite(medLog)) rows.push(["Median RMS", num(Math.pow(10, medLog))]);
    var rl = L.map(function (l) { return l.rel; }).filter(isFinite);
    if (rl.length) rows.push(["Layer medians span", fp(Math.min.apply(null, rl)) + " to " + fp(Math.max.apply(null, rl))]);
    var sp = X && X.scale && X.scale.spread_pct;
    if (!sp && T && map) {
      var all = [];
      map.rel.forEach(function (r) { r.forEach(function (v) { all.push(v); }); });
      all.sort(function (a, b) { return a - b; });
      sp = [quant(all, .01), quant(all, .99)];
    }
    if (sp && sp.length === 2) rows.push(["Cells span (1st to 99th percentile)", fp(sp[0]) + " to " + fp(sp[1])]);
    if (L.length) rows.push(["Layers", MV.int(L.length)]);
    if (T && binsN) rows.push(["Channel bins", MV.int(binsN) + " of " + MV.int(T.hidden) + " channels"]);
    var norms = L.filter(function (l) { return typeof l.norm === "number"; }).length;
    if (norms) rows.push(["Layers with norm gains", MV.int(norms)]);
    return '<table class="nums">' + rows.map(function (r) { return "<tr><td>" + esc(r[0]) + "</td><td>" + esc(r[1]) + "</td></tr>"; }).join("") + "</table>";
  }
  var FALLBACK = {
    what: "Each point on the profile is one layer of the model. Its height says how large that layer's weights are, compared with the typical layer.",
    reading: "A point at 0% is as strong as the model's median layer. Above is stronger, below is weaker. The shaded band shows how much the channels inside that layer vary.",
    why_flat: "Weight sizes are usually very similar from layer to layer, so most of the line sits close to zero. The interesting parts are the few layers that leave that band."
  };
  /* Measured shape of THIS model (server: /terrain/explain "shape"), next to the 3D terrain. */
  var shapeEl = document.getElementById("ov-shape");
  function chan(c) { return c[0] === c[1] ? "channel " + c[0] : "channels " + c[0] + "–" + c[1]; }
  // The strip under the terrain: three measured facts, as pills (the full readout is in the "Read this terrain" drawer).
  function renderPills(sh) {
    var host = document.getElementById("ov-pills");
    if (!host) return;
    var old = host.querySelector(".measured");
    if (old) old.parentNode.removeChild(old);
    if (!sh) return;
    var out = [], t = sh.trend_pct;
    if (typeof t === "number") out.push(Math.abs(t) < 10 ? "No trend with depth" : "Weights " + (t > 0 ? "grow " : "shrink ") + Math.round(Math.abs(t)) + "% with depth");
    if (sh.peak) out.push("Tallest: layer " + sh.peak.layer + ", " + chan(sh.peak.channels) + ", " + sh.peak.times_median.toFixed(1) + "×");
    out.push(sh.ridges && sh.ridges.length ? (sh.ridges.length === 1 ? "Ridge at " + chan(sh.ridges[0].channels) : sh.ridges.length + " ridges") : "No ridge");
    var span = document.createElement("span");
    span.className = "measured";
    span.innerHTML = out.map(function (x) { return '<span class="pill">' + esc(x) + "</span>"; }).join("");
    host.insertBefore(span, host.firstChild);
  }
  function renderShape() {
    renderPills(X && X.shape);
    if (!shapeEl) return;
    var sh = X && X.shape;
    if (!sh || !sh.lines || !sh.lines.length) {
      shapeEl.innerHTML = '<li class="muted">' + (explainState === "error" ? "The shape readout is not available." : "Measuring the shape of this model\u2026") + "</li>";
      return;
    }
    shapeEl.innerHTML = sh.lines.map(function (l) {
      var meaning = l.may_mean ? '<div class="sub">May mean: ' + esc(l.may_mean) + " " + conf(l.label) +
        (l.guide ? ' <a href="/guide#' + esc(l.guide) + '">More</a>' : "") + "</div>" : "";
      return "<li>" + esc(l.text) + meaning + "</li>";
    }).join("");
  }
  function renderPanel() {
    if (!panelBody) return;
    var ov = (X && X.overview) || FALLBACK, h = '<h2 class="title">What you\'re looking at</h2>';
    if (explainState === "computing" && !X) h += '<p class="muted small" role="status">Working out a plain-language reading of this model…</p>';
    if (ov.what) h += "<p>" + glossify(ov.what) + "</p>";
    var how = "";
    if (ov.reading) how += '<p style="margin:0 0 .5rem">' + glossify(ov.reading) + "</p>";
    if (ov.why_flat) how += '<p style="margin:0"><b>Why does it look so flat?</b> ' + glossify(ov.why_flat) + "</p>";
    if (how) h += '<section><h3>How to read these charts</h3><div class="how">' + how + "</div></section>";
    h += "<section><h3>What stands out</h3>";
    var nt = X && X.notable;
    if (nt && nt.length) h += nt.map(notableCard).join("");
    else if (X) h += '<div class="pcard"><div class="hl">Nothing unusual by our checks</div><p class="muted" style="margin:.3rem 0 0">No layer or channel range leaves the typical band by more than the checks allow.</p></div>';
    else if (explainState === "error") h += '<div class="err" role="alert">' + esc(explainErr) + "</div>";
    else h += '<div class="skel" style="width:85%"></div><div class="skel" style="width:70%"></div>';
    h += "</section>";
    if (hasData()) h += "<section><h3>Scale</h3>" + scaleHtml() + "</section>";
    panelBody.innerHTML = h;
  }
  if (panelBody) panelBody.addEventListener("click", function (ev) {
    var b = ev.target.closest && ev.target.closest("[data-ovshow]");
    if (!b || !X) return;
    var i = Number(b.getAttribute("data-ovshow")), n = (X.notable || [])[i];
    hl = hl && hl.i === i ? null : (n ? { i: i, layers: n.layers || [], channels: n.channels || null } : null);
    renderPanel(); renderCharts();
    var pr = document.getElementById("ov-profile");
    if (hl && pr && pr.scrollIntoView) { var r = pr.getBoundingClientRect(); if (r.top < 0 || r.bottom > window.innerHeight) pr.scrollIntoView({ block: "nearest", behavior: "smooth" }); }
  });

  /* ---- 5. terrain height control ------------------------------------------ */
  var cv3 = document.getElementById("terrain"), ymul = 1;
  function applyY() {
    var S = cv3 && cv3.mvScene;
    if (S) { S.ymul = ymul; S.draw(); }
  }
  if (cv3) cv3.addEventListener("mv-terrain-ready", function () { var S = cv3.mvScene; if (S) S.ymul = ymul; });
  var ysel = document.getElementById("ov-ymul");
  if (ysel) ysel.addEventListener("change", function () { ymul = Number(ysel.value) || 1; applyY(); });
  var cmp = document.getElementById("ov-compress");
  if (cmp) cmp.addEventListener("change", function () { compress = cmp.checked; drawMap(); });

  /* ---- orchestration ------------------------------------------------------ */
  function renderCharts() {
    if (!hasData()) return;
    computeGeo();
    drawProfile(); drawStrip(); drawNorms(); setHover(null);
    if (T) drawMap();
  }
  function refresh() {
    build();
    if (hasData()) { renderCharts(); }
    renderPanel();
    renderShape();
  }
  function eta(secs) { return secs < 90 ? Math.max(1, Math.round(secs)) + " s" : Math.round(secs / 60) + " min"; }
  var polling = true;
  (function poll() {
    if (!statusUrl) return;
    var t0 = Date.now();
    (function tick() {
      if (!polling) return;
      fetch(statusUrl).then(function (r) { return r.ok ? r.json() : null; }).then(function (s) {
        if (!polling || !s) return;
        if (s.state === "computing") {
          var el = (Date.now() - t0) / 1000;
          say("Computing the terrain: " + s.done + " of " + s.total + " tensors, about " + (s.done > 0 ? eta(el * (s.total - s.done) / s.done) + " left" : "estimating…"));
        } else if (s.state === "error") say("Terrain computation failed.");
      }).catch(function () {}).then(function () { if (polling) setTimeout(tick, 1000); });
    })();
  })();

  fetch(terrainUrl).then(function (r) { if (!r.ok) throw new Error("HTTP " + r.status); return r.json(); }).then(function (d) {
    polling = false;
    if (!d || !d.layers || !d.layers.length || !d.heights || !d.heights.length) {
      terrainErr = (d && typeof d.note === "string" && d.note) || "No terrain for this model.";
      if (!X) Object.keys(bodies).forEach(function (k) { showErr(k, terrainErr); });
      else showErr("map", terrainErr);
      return;
    }
    T = d; refresh();
  }).catch(function (e) {
    polling = false; terrainErr = "Could not load the terrain (" + e.message + ").";
    Object.keys(bodies).forEach(function (k) { if (!hasData() || k === "map") showErr(k, terrainErr); });
    renderPanel();
  });

  var tries = 0;
  (function getExplain() {
    fetch(explainUrl).then(function (r) {
      if (r.status === 202) return { state: "computing" };
      if (!r.ok) throw new Error("HTTP " + r.status);
      return r.json();
    }).then(function (d) {
      if (d && d.state === "computing" && !d.overview) {
        explainState = "computing"; renderPanel();
        if (++tries < 900) setTimeout(getExplain, 2000);
        return;
      }
      X = d; explainState = "ready"; refresh();
    }).catch(function (e) {
      explainState = "error"; explainErr = "Could not load the explanation (" + e.message + "). The charts still show the numbers.";
      renderPanel();
    });
  })();
  renderPanel();

  var rt = null;
  window.addEventListener("resize", function () { clearTimeout(rt); rt = setTimeout(renderCharts, 150); });
})();
