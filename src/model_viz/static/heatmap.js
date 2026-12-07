/* Heatmap of the block grid with profile strips, axes, group separators, hover and pattern highlight.
   1-D tensors (norm gains, biases) get a bar chart by channel instead. */
(function () {
  "use strict";
  var MV = window.MV, cv = document.getElementById("heat");
  if (!MV || !cv) return;
  var S = MV.state, tipEl = document.getElementById("heat-tip"), stage = cv.parentNode;
  var statusEl = document.getElementById("picture-status"), legend = document.getElementById("legend");
  var FONT = "11px system-ui, -apple-system, 'Segoe UI', sans-serif";
  var TXT = "#9aa4b2", TXT2 = "#6b7584", GRID = "#323a47", BAR = "#6f8fb3", HLC = "#ffd166";
  var base = document.createElement("canvas"), L = null;   // L: last layout

  // Largest finite value of a grid array (absolute for signed).
  MV.scaleMax = function (d, mode) {
    if (!d || !d.grid) return 0;
    d._m = d._m || {};
    if (d._m[mode] != null) return d._m[mode];
    var a = d.grid[mode + "A"], m = 0;
    for (var i = 0; a && i < a.length; i++) { var v = Math.abs(a[i]); if (isFinite(v) && v > m) m = v; }
    return (d._m[mode] = m);
  };
  function is1D(d) { return !!d && (d.shape && d.shape.length === 1 || d.rows === 1 || d.cols === 1 || (d.grid && d.grid.rows === 1)); }
  function niceStep(raw) {
    var p = Math.pow(10, Math.floor(Math.log10(raw))), f = raw / p;
    return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10) * p;
  }
  function fit(g, text, w) {
    if (g.measureText(text).width <= w) return text;
    while (text.length > 3 && g.measureText(text + "…").width > w) text = text.slice(0, -1);
    return text + "…";
  }
  function halo(g, text, x, y) {
    g.lineWidth = 3; g.strokeStyle = "rgba(11,14,19,.85)"; g.strokeText(text, x, y);
    g.fillStyle = "#e6e8eb"; g.fillText(text, x, y);
  }
  function medianOf(a) {
    var b = Array.prototype.slice.call(a).filter(isFinite).sort(function (x, y) { return x - y; });
    return b.length ? b[b.length >> 1] : 0;
  }
  function hlRanges(hl) {
    if (!hl) return [];
    if (hl.ranges && hl.ranges.length) return hl.ranges;
    return (hl.indices || []).map(function (i) { return [i, i]; });
  }

  function updateLegend() {
    var d = S.data, oneD = !!d && is1D(d);
    ["color-wrap", "compress-wrap"].forEach(function (id) { var el = document.getElementById(id); if (el) el.hidden = oneD; });
    if (!d || !d.grid || oneD) { var g0 = legend.getContext("2d"); g0.clearRect(0, 0, legend.width, legend.height); legend.style.visibility = "hidden"; return; }
    legend.style.visibility = "visible";
    var mode = S.tab === "3d" ? "mean" : S.colorBy;
    MV.drawLegend(legend, mode, MV.scaleMax(d, mode), S.compress);
  }

  /* ---- 2-D heatmap ---------------------------------------------------- */
  function groupsOf(gp) { return gp && gp.size && gp.count > 1 && gp.count <= 400 ? gp : null; }
  function layout2d(d, W) {
    var narrow = W < 520, role = d.role || {};
    var rg = groupsOf(role.row_groups), cg = groupsOf(role.col_groups);
    var o = { padL: 62 + (rg ? 50 : 0), tickX: 55, padT: 40 + (cg ? 14 : 0), gap: 8, stripW: narrow ? 46 : 74, stripH: 60, padR: 6, padB: 6 };
    o.plotW = Math.max(120, W - o.padL - o.stripW - o.gap - o.padR);
    var R = d.rows, C = d.cols;
    o.plotH = Math.max(150, Math.min(500, o.plotW * R / C));
    o.W = W; o.H = o.padT + o.plotH + o.gap + o.stripH + o.padB;
    o.R = R; o.C = C;
    return o;
  }

  function drawBase() {
    var d = S.data;
    if (!d) return;
    var W = Math.max(320, stage.clientWidth);
    if (is1D(d)) return draw1d(d, W);
    var o = L = layout2d(d, W), gr = d.grid.rows, gc = d.grid.cols, mode = S.colorBy;
    var g = MV.setupCanvas(base, o.W, o.H);
    MV.setupCanvas(cv, o.W, o.H);
    g.clearRect(0, 0, o.W, o.H);
    // cells
    var m = MV.scaleMax(d, mode), arr = d.grid[mode + "A"];
    var off = document.createElement("canvas"); off.width = gc; off.height = gr;
    var og = off.getContext("2d"), img = og.createImageData(gc, gr);
    for (var i = 0; i < gr * gc; i++) {
      var v = arr[i], c = isFinite(v) ? MV.colorOf(v, mode, m, S.compress) : [40, 40, 40];
      img.data[i * 4] = c[0]; img.data[i * 4 + 1] = c[1]; img.data[i * 4 + 2] = c[2]; img.data[i * 4 + 3] = 255;
    }
    og.putImageData(img, 0, 0);
    g.imageSmoothingEnabled = false;
    // the last block may be partial: scale by real extent
    var wFull = Math.min(1, gc * d.grid.col_block / d.cols), hFull = Math.min(1, gr * d.grid.row_block / d.rows);
    g.drawImage(off, o.padL, o.padT, o.plotW, o.plotH);
    void wFull; void hFull;
    g.strokeStyle = GRID; g.lineWidth = 1; g.strokeRect(o.padL - .5, o.padT - .5, o.plotW + 1, o.plotH + 1);
    axes2d(g, d, o);
    groups2d(g, d, o);
    strips(g, d, o);
    drawHighlight(g, d, o);
    drawPins(g, d, o);
  }

  // Outlier pins from the insight cards: a ring and crosshair at the exact [row, col] of each spike, numbered like the
  // card's list, with ticks on the axes so the coordinates can be read off. S.pins = [{row, col, tag, active}].
  function drawPins(g, d, o) {
    var pins = S.pins;
    if (!pins || !pins.length || S.pinsOn === false) return;
    g.save();
    pins.forEach(function (p, pi) {
      if (p.row >= o.R || p.col >= o.C) return;
      var x = o.padL + (p.col + .5) / o.C * o.plotW, y = o.padT + (p.row + .5) / o.R * o.plotH, r = p.active ? 11 : 8;
      g.lineWidth = 3; g.strokeStyle = "rgba(0,0,0,.65)";
      g.beginPath(); g.arc(x, y, r, 0, Math.PI * 2); g.stroke();
      g.lineWidth = 1.6; g.strokeStyle = p.active ? "#ffd166" : "#ff4fa3";
      g.beginPath(); g.arc(x, y, r, 0, Math.PI * 2);
      g.moveTo(x - r - 5, y); g.lineTo(x - r + 3, y); g.moveTo(x + r - 3, y); g.lineTo(x + r + 5, y);
      g.moveTo(x, y - r - 5); g.lineTo(x, y - r + 3); g.moveTo(x, y + r - 3); g.lineTo(x, y + r + 5);
      g.stroke();
      // axis ticks: where this pin sits along the columns (top) and the rows (left)
      g.fillStyle = p.active ? "#ffd166" : "#ff4fa3";
      g.fillRect(Math.round(x) - 1, o.padT - 6, 3, 6); g.fillRect(o.padL - 6, Math.round(y) - 1, 6, 3);
      var left = pi % 2 === 1;   // tags alternate sides so neighbouring pins stay readable
      var tx = left ? Math.max(o.padL + 2, x - r - 3) : Math.min(o.padL + o.plotW - 10, x + r + 3), ty = Math.max(o.padT + 10, y - r - 2);
      g.font = "bold 11px system-ui, sans-serif"; g.textAlign = left ? "right" : "left"; g.textBaseline = "alphabetic";
      g.lineWidth = 3; g.strokeStyle = "rgba(0,0,0,.8)"; g.strokeText(p.tag, tx, ty);
      g.fillStyle = "#fff"; g.fillText(p.tag, tx, ty);
    });
    g.restore();
  }

  // Short axis names for the plot; the full sentences are in the details drawer.
  var AXES = { q: ["query features", "residual channels in"], k: ["key features", "residual channels in"], v: ["value features", "residual channels in"],
               o: ["residual channels out", "head outputs"], gate: ["key neurons", "residual channels in"], up: ["key neurons", "residual channels in"],
               down: ["residual channels out", "value vectors (neurons)"], embed: ["tokens", "hidden channels"] };
  function shortAxes(d) {
    var k = MV.kindOf ? MV.kindOf(d.name, (d.shape || []).length) : "matrix", a = AXES[k];
    return a ? { rows: a[0], cols: a[1] } : { rows: "output features", cols: "input features" };
  }
  function axes2d(g, d, o) {
    g.font = FONT; g.fillStyle = TXT; g.strokeStyle = TXT2; g.lineWidth = 1;
    var role = d.role || {};
    // row ticks (left)
    var step = niceStep(o.R / Math.max(2, Math.floor(o.plotH / 34))), k;
    g.textAlign = "right"; g.textBaseline = "middle";
    for (k = 0; k < o.R; k += step) {
      var y = o.padT + k / o.R * o.plotH;
      g.beginPath(); g.moveTo(o.padL - 4, Math.round(y) + .5); g.lineTo(o.padL, Math.round(y) + .5); g.stroke();
      if (y < o.padT + o.plotH - 14) g.fillText(MV.int(k), o.tickX, y + 1);
    }
    g.fillText(MV.int(o.R), o.tickX, o.padT + o.plotH - 1);
    // col ticks (top)
    var cstep = niceStep(o.C / Math.max(2, Math.floor(o.plotW / 62)));
    g.textAlign = "center"; g.textBaseline = "alphabetic";
    for (k = 0; k < o.C; k += cstep) {
      var x = o.padL + k / o.C * o.plotW;
      g.beginPath(); g.moveTo(Math.round(x) + .5, o.padT - 4); g.lineTo(Math.round(x) + .5, o.padT); g.stroke();
      g.textAlign = k === 0 ? "left" : "center";
      if (x < o.padL + o.plotW - 44) g.fillText(MV.int(k), k === 0 ? x - 2 : x, o.padT - 8);
    }
    g.textAlign = "right"; g.fillText(MV.int(o.C), o.padL + o.plotW, o.padT - 8);
    // axis titles
    g.fillStyle = "#c3cad4"; g.textAlign = "left";
    var sa = shortAxes(d);
    g.fillText(fit(g, "columns: " + sa.cols, o.plotW), o.padL, 13);
    g.save(); g.translate(11, o.padT + o.plotH); g.rotate(-Math.PI / 2); g.textAlign = "left";
    g.fillText(fit(g, "rows: " + sa.rows, o.plotH), 0, 0);
    g.restore();
  }

  // Group (head) separators: hairlines at low alpha so the data dominates, labels in the margin.
  function groups2d(g, d, o) {
    var role = d.role || {}, dpr = window.devicePixelRatio || 1;
    g.font = "10px system-ui, sans-serif";
    [["row_groups", true], ["col_groups", false]].forEach(function (p) {
      var gp = groupsOf(role[p[0]]);
      if (!gp) return;
      var total = p[1] ? o.R : o.C, span = p[1] ? o.plotH : o.plotW, px = span * gp.size / total;
      if (px < 3) return;
      var every = Math.max(1, Math.ceil((p[1] ? 26 : 64) / px));
      g.strokeStyle = "rgba(255,255,255,.11)"; g.lineWidth = 1 / dpr;
      for (var k = 1; k < gp.count; k++) {
        var pos = k * px;
        if (pos >= span - .5) break;
        g.beginPath();
        if (p[1]) { g.moveTo(o.padL, o.padT + pos); g.lineTo(o.padL + o.plotW, o.padT + pos); }
        else { g.moveTo(o.padL + pos, o.padT); g.lineTo(o.padL + pos, o.padT + o.plotH); }
        g.stroke();
      }
      g.fillStyle = "#8f9aab";
      for (k = 0; k < gp.count; k += every) {
        var label = (gp.label || "group") + " " + k;
        if (p[1]) { g.textAlign = "right"; g.textBaseline = "middle"; g.fillText(label, o.padL - 7, o.padT + k * px + Math.min(px, 20) / 2); }
        else { g.textAlign = "left"; g.textBaseline = "alphabetic"; g.fillText(label, o.padL + k * px + 2, o.padT - 22); }
      }
    });
  }

  function strips(g, d, o) {
    var rp = d.row_profile, cp = d.col_profile, x0 = o.padL + o.plotW + o.gap, y0 = o.padT + o.plotH + o.gap;
    g.font = "10px system-ui, sans-serif";
    if (rp && rp.rmsA && rp.rmsA.length) {
      var mx = 0, i, n = rp.rmsA.length;
      for (i = 0; i < n; i++) if (rp.rmsA[i] > mx) mx = rp.rmsA[i];
      mx = Math.max(mx, rp.median_rms || 0) || 1;
      g.fillStyle = BAR;
      for (i = 0; i < n; i++) {
        var ya = o.padT + i * rp.bin / o.R * o.plotH, yb = o.padT + Math.min(o.R, (i + 1) * rp.bin) / o.R * o.plotH;
        g.fillRect(x0, ya, Math.max(.5, rp.rmsA[i] / mx * o.stripW), Math.max(1, yb - ya - (yb - ya > 3 ? 1 : 0)));
      }
      g.strokeStyle = GRID; g.strokeRect(x0 - .5, o.padT - .5, o.stripW + 1, o.plotH + 1);
      var mxp = x0 + (rp.median_rms || 0) / mx * o.stripW;
      g.setLineDash([3, 3]); g.strokeStyle = "#e6e8eb"; g.beginPath(); g.moveTo(mxp, o.padT); g.lineTo(mxp, o.padT + o.plotH); g.stroke(); g.setLineDash([]);
      g.fillStyle = TXT; g.textAlign = "left"; g.textBaseline = "alphabetic";
      g.fillText("row RMS", x0, o.padT - 18);
      g.fillStyle = TXT2; g.fillText("max " + MV.fmt(mx, 2), x0, o.padT - 7);
      g.fillStyle = "#c3cad4"; g.textBaseline = "top";
      g.fillText("median " + MV.fmt(rp.median_rms, 2), x0, o.padT + o.plotH + 2);
      L.rpMax = mx;
    }
    if (cp && cp.rmsA && cp.rmsA.length) {
      var mc = 0, n2 = cp.rmsA.length;
      for (i = 0; i < n2; i++) if (cp.rmsA[i] > mc) mc = cp.rmsA[i];
      mc = Math.max(mc, cp.median_rms || 0) || 1;
      var h = o.stripH - 14;
      g.fillStyle = BAR;
      for (i = 0; i < n2; i++) {
        var xa = o.padL + i * cp.bin / o.C * o.plotW, xb = o.padL + Math.min(o.C, (i + 1) * cp.bin) / o.C * o.plotW;
        var bh = Math.max(.5, cp.rmsA[i] / mc * h);
        g.fillRect(xa, y0 + h - bh, Math.max(1, xb - xa - (xb - xa > 3 ? 1 : 0)), bh);
      }
      g.strokeStyle = GRID; g.strokeRect(o.padL - .5, y0 - .5, o.plotW + 1, h + 1);
      var myp = y0 + h - (cp.median_rms || 0) / mc * h;
      g.setLineDash([3, 3]); g.strokeStyle = "#e6e8eb"; g.beginPath(); g.moveTo(o.padL, myp); g.lineTo(o.padL + o.plotW, myp); g.stroke(); g.setLineDash([]);
      g.fillStyle = TXT; g.textAlign = "right"; g.textBaseline = "top";
      g.fillText("col RMS", o.padL - 6, y0);
      g.fillStyle = TXT2; g.fillText("max " + MV.fmt(mc, 2), o.padL - 6, y0 + 12);
      g.fillStyle = "#c3cad4"; g.textAlign = "left"; g.textBaseline = "top";
      g.fillText("dashed line: median " + MV.fmt(cp.median_rms, 2), o.padL, y0 + h + 2);
      L.cpMax = mc; L.cpH = h;
    }
  }

  function drawHighlight(g, d, o) {
    var hl = S.hl;
    if (!hl || !hl.axis) return;
    var rs = hlRanges(hl), isRow = hl.axis === "row", total = isRow ? o.R : o.C, span = isRow ? o.plotH : o.plotW;
    g.save();
    rs.slice(0, 60).forEach(function (r) {
      var a = r[0] / total * span, b = Math.max(a + 3, (r[1] + 1) / total * span);
      g.fillStyle = "rgba(255,209,102,.14)"; g.strokeStyle = HLC; g.lineWidth = 1.5;
      if (isRow) {
        g.fillRect(o.padL, o.padT + a, o.plotW, b - a); g.strokeRect(o.padL - 1, o.padT + a, o.plotW + 2, b - a);
        g.fillStyle = HLC; g.fillRect(o.padL + o.plotW + o.gap - 4, o.padT + a, 3, b - a);
      } else {
        g.fillRect(o.padL + a, o.padT, b - a, o.plotH); g.strokeRect(o.padL + a, o.padT - 1, b - a, o.plotH + 2);
        g.fillStyle = HLC; g.fillRect(o.padL + a, o.padT + o.plotH + 2, b - a, 3);
      }
    });
    g.restore();
  }

  /* ---- 1-D chart -------------------------------------------------------- */
  function draw1d(d, W) {
    var H = 340, padL = 58, padR = 10, padT = 26, padB = 40, pw = W - padL - padR, ph = H - padT - padB;
    var g = MV.setupCanvas(base, W, H); MV.setupCanvas(cv, W, H);
    g.clearRect(0, 0, W, H);
    var vals, peak, n, bin, exact = !!(d.valuesA && d.valuesA.length);
    if (exact) { vals = d.valuesA; peak = null; n = vals.length; bin = 1; }
    else if (d.grid && d.grid.meanA) { vals = d.grid.meanA; peak = d.grid.maxabsA; n = vals.length; bin = d.grid.rows === 1 ? d.grid.col_block : d.grid.row_block; }
    else { vals = d.col_profile.rmsA; peak = d.col_profile.maxabsA; n = vals.length; bin = d.col_profile.bin; }
    var N = d.shape && d.shape.length === 1 ? d.shape[0] : Math.max(d.rows, d.cols);
    var lo = 0, hi = 0, i;
    for (i = 0; i < n; i++) { if (vals[i] < lo) lo = vals[i]; if (vals[i] > hi) hi = vals[i]; }
    if (peak && bin > 1) for (i = 0; i < n; i++) { if (peak[i] > hi) hi = peak[i]; }
    if (hi === lo) hi = lo + 1;
    var pad = (hi - lo) * .06; if (hi > 0) hi += pad; if (lo < 0) lo -= pad;
    function Y(v) { return padT + (hi - v) / (hi - lo) * ph; }
    g.font = FONT; g.textBaseline = "middle"; g.textAlign = "right";
    var step = niceStep((hi - lo) / 5), t;
    g.lineWidth = 1;
    for (t = Math.ceil(lo / step) * step; t <= hi + 1e-12; t += step) {
      g.strokeStyle = Math.abs(t) < step / 1e3 ? "#46505e" : "#202731";
      g.beginPath(); g.moveTo(padL, Math.round(Y(t)) + .5); g.lineTo(padL + pw, Math.round(Y(t)) + .5); g.stroke();
      g.fillStyle = TXT; g.fillText(MV.fmt(Math.abs(t) < step / 1e3 ? 0 : t, 3), padL - 6, Y(t));
    }
    var bw = pw / n, zero = Y(0), dense = exact && n > pw, cols = null;
    if (dense) {
      // More channels than pixel columns: per pixel column the min..max of its channels (a vertical line)
      // plus their mean, so a single spiky channel is never averaged away.
      var nc = Math.max(1, Math.floor(pw)), c, a0, a1, mn, mx, sm, q;
      cols = { n: nc, min: new Float32Array(nc), max: new Float32Array(nc), mean: new Float32Array(nc) };
      for (c = 0; c < nc; c++) {
        a0 = Math.floor(c * n / nc); a1 = Math.max(a0 + 1, Math.floor((c + 1) * n / nc));
        mn = Infinity; mx = -Infinity; sm = 0;
        for (q = a0; q < a1; q++) { var vq = vals[q]; if (vq < mn) mn = vq; if (vq > mx) mx = vq; sm += vq; }
        cols.min[c] = mn; cols.max[c] = mx; cols.mean[c] = sm / (a1 - a0);
      }
      g.fillStyle = "#9fb4d9"; g.strokeStyle = "rgba(159,180,217,.9)"; g.lineWidth = 1;
      for (c = 0; c < nc; c++) {
        var x = padL + (c + .5) * pw / nc, y1 = Y(cols.max[c]), y2 = Y(cols.min[c]);
        g.beginPath(); g.moveTo(x, y1); g.lineTo(x, Math.max(y2, y1 + 1)); g.stroke();
      }
      g.fillStyle = "#e6e8eb";
      for (c = 0; c < nc; c++) g.fillRect(padL + (c + .5) * pw / nc - 1, Y(cols.mean[c]) - 1, 2, 2);
    } else if (peak && bin > 1) {  // envelope of the largest |w| inside each bin
      g.fillStyle = "rgba(111,143,179,.28)";
      for (i = 0; i < n; i++) g.fillRect(padL + i * bw, Y(Math.max(peak[i], 0)), Math.max(1, bw - (bw > 3 ? 1 : 0)), Y(0) - Y(Math.max(peak[i], 0)));
    }
    g.fillStyle = "#9fb4d9";
    for (i = 0; !dense && i < n; i++) {
      var y = Y(vals[i]);
      g.fillRect(padL + i * bw, Math.min(y, zero), Math.max(1, bw - (bw > 3 ? 1 : 0)), Math.max(1, Math.abs(y - zero)));
    }
    var med = medianOf(vals);
    g.setLineDash([3, 3]); g.strokeStyle = "#e6e8eb"; g.beginPath(); g.moveTo(padL, Y(med)); g.lineTo(padL + pw, Y(med)); g.stroke(); g.setLineDash([]);
    g.fillStyle = "#c3cad4"; g.textAlign = "right"; g.textBaseline = "bottom";
    g.fillText("median " + MV.fmt(med, 3), padL + pw, Y(med) - 2);
    g.strokeStyle = GRID; g.strokeRect(padL - .5, padT - .5, pw + 1, ph + 1);
    g.fillStyle = TXT; g.textBaseline = "alphabetic";
    var cstep = niceStep(N / Math.max(2, Math.floor(pw / 70)));
    for (t = 0; t < N; t += cstep) {
      g.textAlign = t === 0 ? "left" : "center";
      if (padL + t / N * pw < padL + pw - 40) g.fillText(MV.int(t), padL + t / N * pw, padT + ph + 15);
    }
    g.textAlign = "right"; g.fillText(MV.int(N), padL + pw, padT + ph + 15);
    g.fillStyle = "#c3cad4"; g.textAlign = "left";
    g.fillText(fit(g, "channel index  (value per channel" + (dense ? "; " + MV.int(n) + " channels, each pixel column shows min to max of its channels, dot = mean" : bin > 1 ? "; each bar = " + bin + " channels averaged" : "") + ")", pw), padL, H - 6);
    g.fillText(d.name ? "" : "", 0, 0);
    // highlight
    var hl = S.hl;
    if (hl && hl.axis) hlRanges(hl).slice(0, 60).forEach(function (r) {
      var a = padL + r[0] / N * pw, b = Math.max(a + 3, padL + (r[1] + 1) / N * pw);
      g.fillStyle = "rgba(255,209,102,.16)"; g.fillRect(a, padT, b - a, ph); g.strokeStyle = HLC; g.lineWidth = 1.5; g.strokeRect(a, padT, b - a, ph);
    });
    L = { oned: true, exact: exact, dense: dense, cols: cols, W: W, H: H, padL: padL, padT: padT, pw: pw, ph: ph, n: n, bw: bw, vals: vals, peak: peak, bin: bin, N: N, med: med, Y: Y };
  }

  /* ---- hover -------------------------------------------------------------- */
  function groupText(role, which, lo, hi) {
    var gp = role && role[which];
    if (!gp || !gp.size) return "";
    var a = Math.floor(lo / gp.size), b = Math.floor(hi / gp.size), name = gp.label || "group";
    var da = lo - a * gp.size, db = hi - b * gp.size;
    if (a === b) return name + " " + a + ", dims " + da + "–" + db;
    return name + "s " + a + "–" + b;
  }
  function ratio(v, med) { return med > 0 && isFinite(v) ? " (×" + MV.fmt(v / med, 2) + " median)" : ""; }

  function onMove(ev) {
    var d = S.data;
    if (!d || !L) return;
    var r = cv.getBoundingClientRect(), x = ev.clientX - r.left, y = ev.clientY - r.top, html = null, g = cv.getContext("2d");
    var dpr = window.devicePixelRatio || 1;
    g.setTransform(1, 0, 0, 1, 0, 0); g.clearRect(0, 0, cv.width, cv.height); g.drawImage(base, 0, 0);
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    if (L.oned && L.exact) {
      if (x < L.padL || x > L.padL + L.pw || y < L.padT || y > L.padT + L.ph) { tipEl.hidden = true; return; }
      var N1 = L.n, pos = (x - L.padL) / L.pw * N1, ch = Math.max(0, Math.min(N1 - 1, Math.floor(pos)));
      if (L.dense) {   // nearest channel: among the channels under this pixel column, the one closest to the pointer in value
        var a0 = Math.max(0, Math.floor(pos - N1 / L.pw)), a1 = Math.min(N1 - 1, Math.ceil(pos + N1 / L.pw)), best = Infinity;
        for (var q = a0; q <= a1; q++) { var dv = Math.abs(L.Y(L.vals[q]) - y); if (dv < best) { best = dv; ch = q; } }
      }
      var cx = L.padL + (ch + .5) / N1 * L.pw, cy = L.Y(L.vals[ch]);
      g.strokeStyle = "rgba(255,255,255,.35)"; g.lineWidth = 1; g.beginPath(); g.moveTo(cx, L.padT); g.lineTo(cx, L.padT + L.ph); g.stroke();
      g.fillStyle = "#ffd166"; g.beginPath(); g.arc(cx, cy, 3.5, 0, 6.2832); g.fill();
      html = "<b>channel " + MV.int(ch) + "</b><br>value <b>" + MV.fmt(L.vals[ch], 5) + "</b>" + ratio(L.vals[ch], L.med) +
        "<br><span class='sub'>median of all channels " + MV.fmt(L.med, 3) + "</span>";
    } else if (L.oned) {
      var i = Math.floor((x - L.padL) / L.bw);
      if (i < 0 || i >= L.n || y < L.padT || y > L.padT + L.ph) { tipEl.hidden = true; return; }
      g.fillStyle = "rgba(255,255,255,.12)"; g.fillRect(L.padL + i * L.bw, L.padT, Math.max(1, L.bw), L.ph);
      var lo = i * L.bin, hi = Math.min(L.N, (i + 1) * L.bin) - 1;
      html = "<b>channel " + MV.range(lo, hi) + "</b><br>" + (L.bin > 1 ? "average " : "value ") + "<b>" + MV.fmt(L.vals[i], 4) + "</b>" +
        (L.peak && L.bin > 1 ? "<br><span class='sub'>peak |w| " + MV.fmt(L.peak[i], 3) + "</span>" : "") +
        "<br><span class='sub'>median of all channels " + MV.fmt(L.med, 3) + "</span>";
    } else {
      var gx = x - L.padL, gy = y - L.padT;
      if (gx < 0 || gy < 0 || gx >= L.plotW || gy >= L.plotH) { tipEl.hidden = true; return; }
      var gd = d.grid, row = Math.min(L.R - 1, Math.floor(gy / L.plotH * L.R)), col = Math.min(L.C - 1, Math.floor(gx / L.plotW * L.C));
      var bi = Math.floor(row / gd.row_block), bj = Math.floor(col / gd.col_block);
      var r0 = bi * gd.row_block, r1 = Math.min(L.R, (bi + 1) * gd.row_block) - 1, c0 = bj * gd.col_block, c1 = Math.min(L.C, (bj + 1) * gd.col_block) - 1;
      var k = bi * gd.cols + bj;
      g.strokeStyle = "#fff"; g.lineWidth = 1.5;
      g.strokeRect(L.padL + c0 / L.C * L.plotW, L.padT + r0 / L.R * L.plotH, Math.max(2, (c1 + 1 - c0) / L.C * L.plotW), Math.max(2, (r1 + 1 - r0) / L.R * L.plotH));
      var rp = d.row_profile, cp = d.col_profile, role = d.role || {}, rv, cvv;
      if (rp && rp.rmsA) rv = rp.rmsA[Math.min(rp.rmsA.length - 1, Math.floor(row / rp.bin))];
      if (cp && cp.rmsA) cvv = cp.rmsA[Math.min(cp.rmsA.length - 1, Math.floor(col / cp.bin))];
      var gt = [groupText(role, "row_groups", r0, r1), groupText(role, "col_groups", c0, c1)].filter(Boolean).join(" · ");
      html = "<b>rows " + MV.range(r0, r1) + " · cols " + MV.range(c0, c1) + "</b>" + (gt ? "<br><span class='sub'>" + MV.esc(gt) + "</span>" : "") +
        "<br>avg <b>" + MV.fmt(gd.meanA[k], 3) + "</b> · RMS <b>" + MV.fmt(gd.rmsA[k], 3) + "</b> · peak <b>" + MV.fmt(gd.maxabsA[k], 3) + "</b>" +
        "<br><span class='sub'>row RMS " + MV.fmt(rv, 3) + ratio(rv, rp && rp.median_rms) + "<br>column RMS " + MV.fmt(cvv, 3) + ratio(cvv, cp && cp.median_rms) + "</span>";
      // guide marks in the strips
      g.fillStyle = "#fff";
      g.fillRect(L.padL + L.plotW + 2, L.padT + (row + .5) / L.R * L.plotH - 1, 6, 2);
      g.fillRect(L.padL + (col + .5) / L.C * L.plotW - 1, L.padT + L.plotH + 2, 2, 6);
    }
    tipEl.innerHTML = html; tipEl.hidden = false;
    var sw = stage.clientWidth, tw = tipEl.offsetWidth, th = tipEl.offsetHeight;
    var tx = x + 14, ty = y + 14;
    if (tx + tw > sw) tx = x - tw - 14;
    if (ty + th > L.H) ty = y - th - 14;
    tipEl.style.left = Math.max(0, tx) + "px"; tipEl.style.top = Math.max(0, ty) + "px";
  }
  function onLeave() { tipEl.hidden = true; if (L) { var g = cv.getContext("2d"); g.setTransform(1, 0, 0, 1, 0, 0); g.clearRect(0, 0, cv.width, cv.height); g.drawImage(base, 0, 0); g.setTransform(window.devicePixelRatio || 1, 0, 0, window.devicePixelRatio || 1, 0, 0); } }
  cv.addEventListener("pointermove", onMove);
  cv.addEventListener("pointerleave", onLeave);

  function paint() {
    if (!S.data || S.tab !== "heat") return;
    if (!S.data.grid && !(S.data.col_profile && S.data.col_profile.rmsA)) { cv.style.display = "none"; statusEl.textContent = "This tensor has no grid to draw."; return; }
    cv.style.display = "block";
    drawBase();
    var g = cv.getContext("2d"), dpr = window.devicePixelRatio || 1;
    g.setTransform(1, 0, 0, 1, 0, 0); g.clearRect(0, 0, cv.width, cv.height); g.drawImage(base, 0, 0);
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    cv.style.opacity = 1;
  }

  MV.on("selecting", function () { statusEl.textContent = "Loading…"; cv.style.opacity = .35; tipEl.hidden = true; });
  MV.on("data", function () { statusEl.textContent = ""; paint(); updateLegend(); });
  MV.on("error", function (e) { statusEl.textContent = "Could not load this tensor: " + e; cv.style.opacity = .2; });
  MV.on("color", function () { paint(); updateLegend(); MV.emit("recolor"); });
  MV.on("hl", function () { paint(); });
  MV.on("pins", function () { paint(); });
  MV.on("tab", function () { paint(); updateLegend(); });
  var rs = MV.debounce(function () { paint(); updateLegend(); }, 80);
  window.addEventListener("resize", rs);
  if (window.ResizeObserver) new ResizeObserver(rs).observe(stage);
})();
