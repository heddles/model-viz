/* 3D view: the inspect grid as a lit surface inside a labelled frame.
   x = column block, y = row block, height = signed block mean on a FIXED symlog scale (never normalised per tensor),
   colour = the same diverging scale as the heatmap (orange above zero, blue below, grey near zero).
   A frame at the zero plane (with a faint grid), a box around the data, tick values on the height axis and axis titles
   say what each direction is for THIS tensor. Hover picks the nearest projected block on the CPU. */
(function () {
  "use strict";
  var MV = window.MV, canvas = document.getElementById("gl");
  if (!MV || !canvas) return;
  var S = MV.state, status = document.getElementById("gl-status"), labels = document.getElementById("gl-labels");
  var readout = document.getElementById("gl-readout"), stage = canvas.parentNode, gainSel = document.getElementById("gl-gain");
  var guide = document.getElementById("gl-guide"), metricSel = document.getElementById("gl-metric"), glLegend = document.getElementById("gl-legend");
  var gl = canvas.getContext("webgl") || canvas.getContext("experimental-webgl");
  if (!gl) {
    status.textContent = "WebGL is not available in this browser; use the Heatmap or Raw render tab.";
    return;
  }

  function compile(type, src) { var s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s; }
  var prog = gl.createProgram();
  gl.attachShader(prog, compile(gl.VERTEX_SHADER,
    "attribute vec3 p; attribute vec3 c; attribute vec3 n; uniform mat4 m; varying vec3 vc; varying vec3 vn;" +
    "void main(){gl_Position=m*vec4(p,1.);vc=c;vn=n;}"));
  gl.attachShader(prog, compile(gl.FRAGMENT_SHADER,
    "precision mediump float; varying vec3 vc; varying vec3 vn; uniform float mode; uniform vec3 wc;" +
    "void main(){if(mode>1.5){gl_FragColor=vec4(wc,1.);return;}" +
    "if(mode>.5){float l=.62+.38*max(dot(normalize(vn),normalize(vec3(.35,.45,.82))),0.);gl_FragColor=vec4(vc*l,1.);return;}" +
    "gl_FragColor=vec4(vc,1.);}"));
  gl.linkProgram(prog); gl.useProgram(prog);
  var locP = gl.getAttribLocation(prog, "p"), locC = gl.getAttribLocation(prog, "c"), locN = gl.getAttribLocation(prog, "n");
  var locM = gl.getUniformLocation(prog, "m"), locMode = gl.getUniformLocation(prog, "mode"), locW = gl.getUniformLocation(prog, "wc");
  var buf = gl.createBuffer(), axBuf = gl.createBuffer(), idxBuf = gl.createBuffer(), wireBuf = gl.createBuffer();
  var STRIDE = 36;
  gl.enable(gl.DEPTH_TEST);

  var G = null;                     // current grid state
  var yaw = -.55, pitch = .95, zoom = 1, W = 0, H = 0, dirty = false;
  var ZMAX = Math.log1p(1e3 / 1e-3);
  function symlog(v) { return (v < 0 ? -1 : 1) * Math.log1p(Math.abs(v) / 1e-3) / ZMAX; }
  function gain() { return gainSel ? Number(gainSel.value) || 1 : 1; }
  // What the height and colour show: the RMS of each block (default: stripes and outliers stand up as ridges and
  // spikes), the signed average, or the peak weight. All on the same fixed scale, never rescaled per tensor.
  function metric() { var v = metricSel ? metricSel.value : "rms"; return v === "mean" || v === "maxabs" ? v : "rms"; }
  var METRIC_WORDS = { rms: "weight size (RMS of the block)", mean: "weight value (block average)", maxabs: "largest weight in the block" };

  function resize() {
    var w = Math.max(320, stage.clientWidth), h = Math.min(620, Math.max(400, Math.round(w * .72))), d = window.devicePixelRatio || 1;
    if (w === W && h === H) return;
    W = w; H = h;
    canvas.style.height = h + "px";
    canvas.width = Math.round(w * d); canvas.height = Math.round(h * d);
  }

  /* world -> screen ------------------------------------------------------ */
  function rot() {
    var cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    // x2 = x1 ; y2 = y1 cp + z sp ; z2 = -y1 sp + z cp   with x1 = x cy - y sy, y1 = x sy + y cy
    return [[cy, -sy, 0], [sy * cp, cy * cp, sp], [-sy * sp, -cy * sp, cp]];
  }
  function ppu() { return G ? Math.min(W * .8 / G.ax, H * .88 / Math.max(G.ay * Math.abs(Math.cos(pitch)) + 2 * G.zm * Math.abs(Math.sin(pitch)) + .15, .35)) * zoom : Math.min(W, H) * .6 * zoom; }
  function project(R, x, y, z) {
    var u = ppu();
    return [W / 2 + (R[0][0] * x + R[0][1] * y + R[0][2] * z) * u, H / 2 - (R[1][0] * x + R[1][1] * y + R[1][2] * z) * u,
            R[2][0] * x + R[2][1] * y + R[2][2] * z];
  }

  /* data ----------------------------------------------------------------- */
  // Short axis names for THIS tensor, from its role (the full sentences are in the panel).
  function axisNames(d) {
    var role = d.role || {}, comp = role.component || "";
    if (comp === "embedding") return { x: "hidden channels", y: "tokens" };
    if (comp === "output") return { x: "hidden channels", y: "vocabulary tokens" };
    return { x: "input features", y: "output features" };
  }
  function build(d) {
    var g = d && d.grid;
    if (!g || !g.meanA || g.rows * g.cols !== g.meanA.length || d.rows === 1 || d.cols === 1) {
      G = null; status.textContent = "This tensor is a single list of values, so there is no surface to show. Use the Heatmap tab for its bar chart.";
      if (glLegend) glLegend.style.visibility = "hidden";
      fillGuide(d); return;
    }
    var role0 = d.role || {};
    status.textContent = "Columns (left to right): " + (role0.cols || "input features") + " Rows (front to back): " + (role0.rows || "output features") +
      " " + g.rows + " × " + g.cols + " blocks.";
    var n = g.rows * g.cols, a = d.rows >= d.cols ? 1 : Math.max(.3, d.rows / d.cols), b = d.cols >= d.rows ? 1 : Math.max(.3, d.cols / d.rows);
    G = { zm: 0, d: d, g: g, n: n, ax: b, ay: a, m: 0, names: axisNames(d), vtx: new Float32Array(n * 9), px: new Float32Array(n * 2) };
    buildIndices();
    fillVertices();
    fillGuide(d);
  }
  // Triangles for every block quad (two each), and a sparse wire grid so the surface reads as a surface.
  function buildIndices() {
    var g = G.g, R = g.rows, C = g.cols, tri = [], i, j;
    for (i = 0; i < R - 1; i++) for (j = 0; j < C - 1; j++) {
      var a = i * C + j, b = a + 1, c = a + C, d2 = c + 1;
      tri.push(a, b, c, b, d2, c);
    }
    G.ntri = tri.length;
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, idxBuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(tri), gl.STATIC_DRAW);
    var step = Math.max(1, Math.round(Math.max(R, C) / 40)), wire = [];
    for (i = 0; i < R; i += step) for (j = 0; j < C - 1; j++) wire.push(i * C + j, i * C + j + 1);
    for (j = 0; j < C; j += step) for (i = 0; i < R - 1; i++) wire.push(i * C + j, (i + 1) * C + j);
    G.nwire = wire.length;
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, wireBuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(wire), gl.STATIC_DRAW);
  }
  function fillVertices() {
    if (!G) return;
    var g = G.g, k = gain(), i, j, o = 0, R = g.rows, C = g.cols, V = G.vtx, mode = metric(), arr = g[mode + "A"] || g.meanA;
    G.mode = mode; G.m = MV.scaleMax(G.d, mode);
    for (i = 0; i < R; i++) for (j = 0; j < C; j++, o += 9) {
      var v = arr[i * C + j], ok = isFinite(v);
      // sizes are colour-coded on a square-root scale (the legend says so), so ordinary weights stay visible next to one outlier;
      // the HEIGHT is always the true fixed symlog value.
      var c = !ok ? [60, 60, 60] : mode === "mean" ? MV.signedRGB(MV.unit(v, G.m, S.compress)) : MV.seqRGB(Math.abs(MV.unit(v, G.m, true)));
      V[o] = ((j + .5) / C - .5) * G.ax;
      V[o + 1] = (.5 - (i + .5) / R) * G.ay;
      V[o + 2] = ok ? symlog(v) * k * .9 : 0;
      V[o + 3] = c[0] / 255; V[o + 4] = c[1] / 255; V[o + 5] = c[2] / 255;
    }
    // normals from the height field (central differences), so the facets are lit like a surface
    var dx = G.ax / C, dy = G.ay / R;
    for (i = 0; i < R; i++) for (j = 0; j < C; j++) {
      var jl = Math.max(0, j - 1), jr = Math.min(C - 1, j + 1), iu = Math.max(0, i - 1), id = Math.min(R - 1, i + 1);
      var zx = (V[(i * C + jr) * 9 + 2] - V[(i * C + jl) * 9 + 2]) / (Math.max(1, jr - jl) * dx);
      var zy = (V[(iu * C + j) * 9 + 2] - V[(id * C + j) * 9 + 2]) / (Math.max(1, id - iu) * dy);
      var nl = Math.hypot(zx, zy, 1), q = (i * C + j) * 9;
      V[q + 6] = -zx / nl; V[q + 7] = -zy / nl; V[q + 8] = 1 / nl;
    }
    G.zm = 0;
    for (i = 0; i < G.n; i++) G.zm = Math.max(G.zm, Math.abs(V[i * 9 + 2]));
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, V, gl.DYNAMIC_DRAW);
    buildFrame();
    if (glLegend) { glLegend.style.visibility = "visible"; MV.drawLegend(glLegend, mode, G.m, mode === "mean" ? S.compress : true); }
    fillGuide(G.d);
    dirty = true; schedule();
  }
  // The reference frame: the zero plane (rectangle + faint grid), a box around the data, and the height axis.
  function buildFrame() {
    var hw = G.ax / 2, hh = G.ay / 2, zr = Math.max(G.zm * 1.12, .16), arr = [], i, zlo = G.mode === "mean" ? -zr : 0;
    function seg(a, b, c) { arr.push(a[0], a[1], a[2], c[0], c[1], c[2], 0, 0, 1, b[0], b[1], b[2], c[0], c[1], c[2], 0, 0, 1); }
    var zero = [.62, .66, .74], box = [.34, .38, .46], grid = [.2, .23, .29];
    seg([-hw, -hh, 0], [hw, -hh, 0], zero); seg([hw, -hh, 0], [hw, hh, 0], zero);
    seg([hw, hh, 0], [-hw, hh, 0], zero); seg([-hw, hh, 0], [-hw, -hh, 0], zero);
    for (i = 1; i < 8; i++) {
      var t = i / 8;
      seg([-hw + 2 * hw * t, -hh, 0], [-hw + 2 * hw * t, hh, 0], grid);
      seg([-hw, -hh + 2 * hh * t, 0], [hw, -hh + 2 * hh * t, 0], grid);
    }
    [[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]].forEach(function (c) { seg([c[0], c[1], zlo], [c[0], c[1], zr], box); });
    [zlo, zr].forEach(function (z) {
      seg([-hw, -hh, z], [hw, -hh, z], box); seg([hw, -hh, z], [hw, hh, z], box);
      seg([hw, hh, z], [-hw, hh, z], box); seg([-hw, hh, z], [-hw, -hh, z], box);
    });
    G.zr = zr;
    gl.bindBuffer(gl.ARRAY_BUFFER, axBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(arr), gl.STATIC_DRAW);
    G.axN = arr.length / 9;
  }

  // The words under the picture: this tensor's role and what each direction and colour means.
  function fillGuide(d) {
    if (!guide) return;
    guide.textContent = "";
    if (!d) return;
    var role = d.role || {}, rd = d.reading || {}, ax = rd.axes || {};
    function row(cls, strong, text) {
      var p = document.createElement("p"); p.className = cls;
      if (strong) { var b = document.createElement("strong"); b.textContent = strong; p.appendChild(b); p.appendChild(document.createTextNode(" ")); }
      p.appendChild(document.createTextNode(text)); guide.appendChild(p); return p;
    }
    if (role.title) row("gl-role", role.title + ".", role.what || "");
    if (ax.x) row("gl-ax", "", ax.x);
    if (ax.y) row("gl-ax", "", ax.y);
    if (G) row("gl-ax", "", G.mode === "mean"
      ? "Height and colour: the signed average of the weights in each block (orange above zero, blue below, grey near zero), on a fixed scale that is never rescaled per tensor."
      : G.mode === "maxabs"
      ? "Height and colour: the largest weight in each block, on a fixed scale that is never rescaled per tensor; brighter and taller is larger."
      : "Height and colour: the size (RMS) of the weights in each block, on a fixed scale that is never rescaled per tensor; brighter and taller is larger.");
    else if (ax.z) row("gl-ax", "", ax.z);
    if (rd.headline) row("gl-read", "What this shape says:", rd.headline);
  }

  /* draw ----------------------------------------------------------------- */
  function schedule() { if (!dirty || raf) return; raf = requestAnimationFrame(function () { raf = 0; if (dirty) draw(); }); }
  var raf = 0;
  function visible() { return S.tab === "3d"; }
  function attribs() {
    gl.enableVertexAttribArray(locP); gl.enableVertexAttribArray(locC); gl.enableVertexAttribArray(locN);
    gl.vertexAttribPointer(locP, 3, gl.FLOAT, false, STRIDE, 0); gl.vertexAttribPointer(locC, 3, gl.FLOAT, false, STRIDE, 12);
    gl.vertexAttribPointer(locN, 3, gl.FLOAT, false, STRIDE, 24);
  }

  function draw() {
    dirty = false;
    if (!visible()) return;
    resize();
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(.043, .055, .075, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (!G) {
      labels.textContent = "";
      var em = document.createElement("span"); em.className = "empty"; em.textContent = status.textContent || "Nothing to show yet.";
      labels.appendChild(em); return;
    }
    var R = rot(), u = ppu(), kx = u / (W / 2), ky = u / (H / 2), o = new Float32Array(16);
    for (var c = 0; c < 3; c++) {
      o[c * 4] = R[0][c] * kx; o[c * 4 + 1] = R[1][c] * ky; o[c * 4 + 2] = -R[2][c] * .45; o[c * 4 + 3] = 0;
    }
    o[15] = 1;
    gl.uniformMatrix4fv(locM, false, o);
    gl.bindBuffer(gl.ARRAY_BUFFER, axBuf); attribs();
    gl.uniform1f(locMode, 0);
    gl.drawArrays(gl.LINES, 0, G.axN);
    gl.bindBuffer(gl.ARRAY_BUFFER, buf); attribs();
    gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(1, 1);
    gl.uniform1f(locMode, 1);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, idxBuf);
    gl.drawElements(gl.TRIANGLES, G.ntri, gl.UNSIGNED_SHORT, 0);
    gl.disable(gl.POLYGON_OFFSET_FILL);
    gl.uniform1f(locMode, 2); gl.uniform3f(locW, .05, .07, .1);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, wireBuf);
    gl.drawElements(gl.LINES, G.nwire, gl.UNSIGNED_SHORT, 0);
    // project for picking
    for (var i = 0; i < G.n; i++) {
      var p = project(R, G.vtx[i * 9], G.vtx[i * 9 + 1], G.vtx[i * 9 + 2]);
      G.px[i * 2] = p[0]; G.px[i * 2 + 1] = p[1];
    }
    drawLabels(R);
  }

  var placedL = [];
  // Labels are centred on (x, y). One that would overlap an earlier label is nudged down, and dropped if it still
  // does not fit, so no label is drawn on top of another.
  function label(cls, text, x, y) {
    var s = document.createElement("span"); s.className = cls; s.textContent = text;
    var px = Math.round(cls === "ring" ? x : Math.max(40, Math.min(W - 40, x))), py = Math.round(y);
    s.style.left = px + "px"; s.style.top = py + "px";
    labels.appendChild(s);
    if (cls === "ring") return s;
    var w = s.offsetWidth, h = s.offsetHeight, tries = 0;
    function hit() { return placedL.some(function (q) { return Math.abs(px - q.x) * 2 < w + q.w + 2 && Math.abs(py - q.y) * 2 < h + q.h; }); }
    while (hit() && tries++ < 4) { py += h + 2; s.style.top = py + "px"; }
    if (hit() || py > H - 6) { labels.removeChild(s); return s; }
    placedL.push({ x: px, y: py, w: w, h: h });
    return s;
  }
  function out(R, px, py, pz, dist) {   // label spot pushed away from the plot centre
    var p = project(R, px, py, pz), c = project(R, 0, 0, 0), dx = p[0] - c[0], dy = p[1] - c[1], l = Math.hypot(dx, dy);
    if (l < 12) return [p[0], H - 16];   // edge-on: park the label at the bottom, off the data
    return [p[0] + dx / l * dist, p[1] + dy / l * dist];
  }
  function drawLabels(R) {
    labels.textContent = ""; placedL = [];
    var d = G.d, hw = G.ax / 2, hh = G.ay / 2, p, top = pitch < .35, nm = G.names;
    function span(a, b) { var u = project(R, a[0], a[1], 0), v = project(R, b[0], b[1], 0); return Math.hypot(u[0] - v[0], u[1] - v[1]); }
    if (span([-hw, -hh], [hw, -hh]) > 60) {
      p = out(R, 0, -hh, 0, 24); label("axis", "columns: " + nm.x + " (" + MV.int(d.cols) + ") →", p[0], p[1]);
      p = out(R, -hw, -hh, 0, 30); label("", "col 0", p[0], p[1] - 12);
      p = out(R, hw, -hh, 0, 30); label("", "col " + MV.int(d.cols - 1), p[0], p[1]);
    }
    if (span([-hw, hh], [-hw, -hh]) > 60) {
      p = out(R, -hw, 0, 0, 30); label("axis", "rows: " + nm.y + " (" + MV.int(d.rows) + ") ↓", p[0], p[1]);
      p = out(R, -hw, hh, 0, 30); label("", "row 0", p[0], p[1]);
      p = out(R, -hw, -hh, 0, 30); label("", "row " + MV.int(d.rows - 1), p[0], p[1] + 14);
    }
    if (!top) {
      var zs = gain() * .9, zr = G.zr || .5;
      var ticks = G.mode === "mean" ? [[0.1, "+0.1"], [0.01, "+0.01"], [0, "0"], [-0.01, "−0.01"], [-0.1, "−0.1"]]
                                    : [[1, "1"], [0.1, "0.1"], [0.01, "0.01"], [0.001, "0.001"], [0, "0"]];
      ticks.forEach(function (t) {
        var z = t[0] === 0 ? 0 : symlog(t[0]) * zs;
        if (Math.abs(z) > zr) return;
        var q = project(R, hw, -hh, z);
        var s = label("", t[1], q[0] + 26, q[1]); s.style.fontSize = ".7rem"; s.style.color = t[0] === 0 ? "#c9d1db" : "#8a95a5";
      });
      p = project(R, hw, -hh, zr); label("axis", "height = " + METRIC_WORDS[G.mode], p[0] + 28, p[1] - 16);
      p = project(R, hw, hh, 0); var zl = label("", "zero plane", p[0] + 30, p[1]); zl.style.color = "#9aa6b6"; zl.style.fontSize = ".7rem";
    }
    if (hover != null) label("ring", "", G.px[hover * 2], G.px[hover * 2 + 1]);
  }

  /* interaction ------------------------------------------------------------ */
  var dragging = false, lx = 0, ly = 0, hover = null;
  canvas.addEventListener("pointerdown", function (ev) { dragging = true; lx = ev.clientX; ly = ev.clientY; canvas.setPointerCapture(ev.pointerId); readout.hidden = true; });
  canvas.addEventListener("pointerup", function (ev) { dragging = false; try { canvas.releasePointerCapture(ev.pointerId); } catch (e) { /* ignore */ } });
  canvas.addEventListener("pointermove", function (ev) {
    if (dragging) {
      yaw += (ev.clientX - lx) * .008; pitch = Math.max(-.2, Math.min(Math.PI / 2 + .15, pitch + (ev.clientY - ly) * .008));
      lx = ev.clientX; ly = ev.clientY; hover = null; dirty = true; schedule(); return;
    }
    pick(ev);
  });
  canvas.addEventListener("pointerleave", function () { if (hover != null) { hover = null; dirty = true; schedule(); } readout.hidden = true; });
  canvas.addEventListener("wheel", function (ev) {
    ev.preventDefault();
    zoom = Math.max(.4, Math.min(8, zoom * Math.exp(-ev.deltaY * .0015)));
    dirty = true; schedule();
  }, { passive: false });

  function pick(ev) {
    if (!G) return;
    var r = canvas.getBoundingClientRect(), x = ev.clientX - r.left, y = ev.clientY - r.top, best = -1, bd = 64, i;
    for (i = 0; i < G.n; i++) {
      var dx = G.px[i * 2] - x, dy = G.px[i * 2 + 1] - y, dd = dx * dx + dy * dy;
      if (dd < bd) { bd = dd; best = i; }
    }
    var prev = hover;
    hover = best >= 0 ? best : null;
    if (hover == null) { readout.hidden = true; if (prev != null) { dirty = true; schedule(); } return; }
    var g = G.g, bi = Math.floor(hover / g.cols), bj = hover % g.cols, d = G.d;
    var r0 = bi * g.row_block, r1 = Math.min(d.rows, r0 + g.row_block) - 1, c0 = bj * g.col_block, c1 = Math.min(d.cols, c0 + g.col_block) - 1;
    readout.innerHTML = "<b>rows " + MV.range(r0, r1) + " · cols " + MV.range(c0, c1) + "</b><br>average <b>" + MV.fmt(g.meanA[hover], 3) +
      "</b> · RMS " + MV.fmt(g.rmsA[hover], 3) + " · peak " + MV.fmt(g.maxabsA[hover], 3);
    readout.hidden = false;
    var tx = x + 14, ty = y + 14;
    if (tx + readout.offsetWidth > W) tx = x - readout.offsetWidth - 14;
    if (ty + readout.offsetHeight > H) ty = y - readout.offsetHeight - 14;
    readout.style.left = Math.max(0, tx) + "px"; readout.style.top = Math.max(0, ty) + "px";
    dirty = true; schedule();
  }

  var PRESETS = { reset: [-.55, .95, 1], top: [0, 0, 1], rows: [Math.PI / 2, Math.PI / 2, 1], cols: [0, Math.PI / 2, 1] };
  Array.prototype.forEach.call(document.querySelectorAll("[data-preset]"), function (b) {
    b.addEventListener("click", function () {
      var p = PRESETS[b.getAttribute("data-preset")];
      yaw = p[0]; pitch = p[1]; zoom = p[2]; hover = null; readout.hidden = true; dirty = true; schedule();
    });
  });
  if (gainSel) gainSel.addEventListener("change", fillVertices);
  if (metricSel) metricSel.addEventListener("change", fillVertices);

  MV.on("data", function (d) { build(d); dirty = true; schedule(); });
  MV.on("selecting", function () { readout.hidden = true; });
  MV.on("color", function () { fillVertices(); });
  MV.on("tab", function () { if (visible()) { W = 0; dirty = true; schedule(); } });
  window.addEventListener("resize", MV.debounce(function () { W = 0; dirty = true; schedule(); }, 100));
  window.MV3D = { draw: function () { dirty = true; schedule(); } };
})();
