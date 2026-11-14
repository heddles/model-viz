/* 3D view: the inspect grid as a surface of points.
   x = column block, y = row block, height = signed block mean on a FIXED symlog scale (never normalised per tensor),
   colour = the same diverging scale as the heatmap. Hover picks the nearest projected point on the CPU. */
(function () {
  "use strict";
  var MV = window.MV, canvas = document.getElementById("gl");
  if (!MV || !canvas) return;
  var S = MV.state, status = document.getElementById("gl-status"), labels = document.getElementById("gl-labels");
  var readout = document.getElementById("gl-readout"), stage = canvas.parentNode, gainSel = document.getElementById("gl-gain");
  var gl = canvas.getContext("webgl") || canvas.getContext("experimental-webgl");
  if (!gl) {
    status.textContent = "WebGL is not available in this browser; use the Heatmap or Raw render tab.";
    return;
  }

  function compile(type, src) { var s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s; }
  var prog = gl.createProgram();
  gl.attachShader(prog, compile(gl.VERTEX_SHADER,
    "attribute vec3 p; attribute vec3 c; uniform mat4 m; uniform float sz; varying vec3 vc;" +
    "void main(){gl_Position=m*vec4(p,1.);gl_PointSize=sz;vc=c;}"));
  gl.attachShader(prog, compile(gl.FRAGMENT_SHADER,
    "precision mediump float; varying vec3 vc; uniform float rnd;" +
    "void main(){vec2 q=gl_PointCoord-.5;if(rnd>.5&&dot(q,q)>.25)discard;gl_FragColor=vec4(vc,1.);}"));
  gl.linkProgram(prog); gl.useProgram(prog);
  var locP = gl.getAttribLocation(prog, "p"), locC = gl.getAttribLocation(prog, "c");
  var locM = gl.getUniformLocation(prog, "m"), locS = gl.getUniformLocation(prog, "sz"), locR = gl.getUniformLocation(prog, "rnd");
  var buf = gl.createBuffer(), axBuf = gl.createBuffer();
  gl.enable(gl.DEPTH_TEST);

  var G = null;                     // current grid state
  var yaw = -.55, pitch = .95, zoom = 1, W = 0, H = 0, dirty = false;
  var ZMAX = Math.log1p(1e3 / 1e-3);
  function symlog(v) { return (v < 0 ? -1 : 1) * Math.log1p(Math.abs(v) / 1e-3) / ZMAX; }
  function gain() { return gainSel ? Number(gainSel.value) || 1 : 1; }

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
  function build(d) {
    var g = d && d.grid;
    if (!g || !g.meanA || g.rows * g.cols !== g.meanA.length || d.rows === 1 || d.cols === 1) {
      G = null; status.textContent = "This tensor is a single list of values, so there is no surface to show. Use the Heatmap tab for its bar chart."; return;
    }
    var role0 = d.role || {};
    status.textContent = "Rows: " + (role0.rows || "output features") + ". Columns: " + (role0.cols || "input features") + ". " + g.rows + " \u00d7 " + g.cols + " blocks.";
    var n = g.rows * g.cols, a = d.rows >= d.cols ? 1 : Math.max(.3, d.rows / d.cols), b = d.cols >= d.rows ? 1 : Math.max(.3, d.cols / d.rows);
    var m = MV.scaleMax(d, "mean");
    G = { zm: 0, d: d, g: g, n: n, ax: b, ay: a, m: m, vtx: new Float32Array(n * 6), px: new Float32Array(n * 2) };
    fillVertices();
  }
  function fillVertices() {
    if (!G) return;
    var g = G.g, k = gain(), i, j, o = 0;
    for (i = 0; i < g.rows; i++) for (j = 0; j < g.cols; j++, o += 6) {
      var v = g.meanA[i * g.cols + j], ok = isFinite(v), c = ok ? MV.signedRGB(MV.unit(v, G.m, S.compress)) : [60, 60, 60];
      G.vtx[o] = ((j + .5) / g.cols - .5) * G.ax;
      G.vtx[o + 1] = (.5 - (i + .5) / g.rows) * G.ay;
      G.vtx[o + 2] = ok ? symlog(v) * k * .9 : 0;
      G.vtx[o + 3] = c[0] / 255; G.vtx[o + 4] = c[1] / 255; G.vtx[o + 5] = c[2] / 255;
    }
    G.zm = 0;
    for (i = 0; i < G.n; i++) G.zm = Math.max(G.zm, Math.abs(G.vtx[i * 6 + 2]));
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, G.vtx, gl.DYNAMIC_DRAW);
    var hw = G.ax / 2, hh = G.ay / 2, e = [.45, .5, .56];
    var L = [-hw, -hh, 0, hw, -hh, 0, hw, -hh, 0, hw, hh, 0, hw, hh, 0, -hw, hh, 0, -hw, hh, 0, -hw, -hh, 0,
             -hw, -hh, -.5, -hw, -hh, .5];
    var arr = [];
    for (i = 0; i < L.length; i += 3) arr.push(L[i], L[i + 1], L[i + 2], e[0], e[1], e[2]);
    gl.bindBuffer(gl.ARRAY_BUFFER, axBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(arr), gl.STATIC_DRAW);
    G.axN = arr.length / 6;
    dirty = true; schedule();
  }

  /* draw ----------------------------------------------------------------- */
  function schedule() { if (!dirty || raf) return; raf = requestAnimationFrame(function () { raf = 0; if (dirty) draw(); }); }
  var raf = 0;
  function visible() { return S.tab === "3d"; }

  function draw() {
    dirty = false;
    if (!visible()) return;
    resize();
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(.043, .055, .075, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (!G) { labels.textContent = ""; return; }
    var R = rot(), u = ppu(), kx = u / (W / 2), ky = u / (H / 2), o = new Float32Array(16);
    for (var c = 0; c < 3; c++) {
      o[c * 4] = R[0][c] * kx; o[c * 4 + 1] = R[1][c] * ky; o[c * 4 + 2] = -R[2][c] * .45; o[c * 4 + 3] = 0;
    }
    o[15] = 1;
    gl.uniformMatrix4fv(locM, false, o);
    gl.enableVertexAttribArray(locP); gl.enableVertexAttribArray(locC);
    gl.bindBuffer(gl.ARRAY_BUFFER, axBuf);
    gl.vertexAttribPointer(locP, 3, gl.FLOAT, false, 24, 0); gl.vertexAttribPointer(locC, 3, gl.FLOAT, false, 24, 12);
    gl.uniform1f(locR, 0); gl.uniform1f(locS, 1);
    gl.drawArrays(gl.LINES, 0, G.axN);
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.vertexAttribPointer(locP, 3, gl.FLOAT, false, 24, 0); gl.vertexAttribPointer(locC, 3, gl.FLOAT, false, 24, 12);
    var dpr = window.devicePixelRatio || 1;
    gl.uniform1f(locS, Math.max(2, Math.min(14, ppu() * Math.max(G.ax, G.ay) / Math.max(G.g.rows, G.g.cols) * 2.1)) * dpr);
    gl.uniform1f(locR, 1);
    gl.drawArrays(gl.POINTS, 0, G.n);
    // project for picking
    for (var i = 0; i < G.n; i++) {
      var p = project(R, G.vtx[i * 6], G.vtx[i * 6 + 1], G.vtx[i * 6 + 2]);
      G.px[i * 2] = p[0]; G.px[i * 2 + 1] = p[1];
    }
    drawLabels(R);
  }

  function label(cls, text, x, y) {
    var s = document.createElement("span"); s.className = cls; s.textContent = text;
    s.style.left = Math.round(cls === "ring" ? x : Math.max(34, Math.min(W - 34, x))) + "px"; s.style.top = Math.round(y) + "px";
    labels.appendChild(s); return s;
  }
  function out(R, px, py, pz, dist) {   // label spot pushed away from the plot centre
    var p = project(R, px, py, pz), c = project(R, 0, 0, 0), dx = p[0] - c[0], dy = p[1] - c[1], l = Math.hypot(dx, dy);
    if (l < 12) return [p[0], H - 16];   // edge-on: park the label at the bottom, off the data
    return [p[0] + dx / l * dist, p[1] + dy / l * dist];
  }
  function drawLabels(R) {
    labels.textContent = "";
    var d = G.d, hw = G.ax / 2, hh = G.ay / 2, p, top = pitch < .35;
    function span(a, b) { var u = project(R, a[0], a[1], 0), v = project(R, b[0], b[1], 0); return Math.hypot(u[0] - v[0], u[1] - v[1]); }
    if (span([-hw, -hh], [hw, -hh]) > 60) {
      p = out(R, 0, -hh, 0, 22); label("axis", "columns \u2192", p[0], p[1]);
      p = out(R, -hw, -hh, 0, 30); label("", "col 0", p[0], p[1] - 10);
      p = out(R, hw, -hh, 0, 30); label("", "col " + MV.int(d.cols), p[0], p[1]);
    }
    if (span([-hw, hh], [-hw, -hh]) > 60) {
      p = out(R, -hw, 0, 0, 26); label("axis", "rows \u2193", p[0], p[1]);
      p = out(R, -hw, hh, 0, 30); label("", "row 0", p[0], p[1]);
      p = out(R, -hw, -hh, 0, 30); label("", "row " + MV.int(d.rows), p[0], p[1] + 12);
    }
    if (!top) {
      var zs = gain() * .9;
      [[0.1, "+0.1"], [0.01, "+0.01"], [-0.01, "\u22120.01"], [-0.1, "\u22120.1"]].forEach(function (t) {
        var z = symlog(t[0]) * zs;
        if (Math.abs(z) > .5) return;
        var q = project(R, -hw, -hh, z);
        var s = label("", t[1], q[0] - 24, q[1]); s.style.fontSize = ".7rem"; s.style.color = "#6b7584";
      });
      p = project(R, -hw, -hh, .52); label("axis", "height = block average", p[0] - 58, p[1] - 12);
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

  MV.on("data", function (d) { build(d); dirty = true; schedule(); });
  MV.on("selecting", function () { readout.hidden = true; });
  MV.on("color", function () { fillVertices(); });
  MV.on("tab", function () { if (visible()) { W = 0; dirty = true; schedule(); } });
  window.addEventListener("resize", MV.debounce(function () { W = 0; dirty = true; schedule(); }, 100));
  window.MV3D = { draw: function () { dirty = true; schedule(); } };
})();
