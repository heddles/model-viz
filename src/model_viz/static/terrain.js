(function () {
  "use strict";
  // E: world units per decade of RMS. ONE constant, never fitted per model.
  // Changing E is a needs-human call.
  var E = 0.25;

  function loadDiff() {
    var sec = document.getElementById("terrain-diff");
    if (!sec) return;
    var st = sec.querySelector(".diff-status"), map = sec.querySelector(".diff-map");
    var sum = sec.querySelector(".diff-summary"), top = sec.querySelector(".diff-top");
    fetch(sec.getAttribute("data-diff-url")).then(function (r) {
      if (!r.ok) { st.textContent = "Could not load difference (HTTP " + r.status + ")."; return null; }
      return r.json();
    }).then(function (d) {
      if (!d) return;
      if (!d.comparable) { st.textContent = "Not comparable: " + d.reason; return; }
      var m = d.max_abs || 1e-9;
      // diverging two-hue scale: blue (b lower) - neutral - orange (b higher)
      function divergeColor(v, mx) {
        var t = Math.max(-1, Math.min(1, v / mx)), k = Math.abs(t);
        var end = t < 0 ? [33, 102, 172] : [214, 96, 30], mid = [245, 245, 245];
        return "rgb(" + [0, 1, 2].map(function (i) { return Math.round(mid[i] + (end[i] - mid[i]) * k); }).join(",") + ")";
      }
      var L = d.layers.length, B = d.bins, W = 720, cw = W / B, ch = Math.max(4, Math.min(40, 360 / L));
      var c = document.createElement("canvas");
      c.width = W; c.height = Math.round(ch * L);
      c.setAttribute("aria-label", "Difference map, layers by bins, blue: b lower than a, orange: b higher");
      var g = c.getContext("2d"), i, j;
      for (i = 0; i < L; i++) for (j = 0; j < B; j++) {
        g.fillStyle = divergeColor(d.diff[i][j], m);
        g.fillRect(Math.floor(j * cw), Math.floor(i * ch), Math.ceil(cw), Math.ceil(ch));
      }
      map.appendChild(c);
      st.textContent = "blue: b lower than a, orange: b higher, \u00b1" + fmt(m);
      sum.textContent = "Mean |diff| " + fmt(d.mean_abs) + ", max |diff| " + fmt(d.max_abs) +
        " (log10 RMS, b minus a)";
      d.top.forEach(function (t) {
        var li = document.createElement("li");
        li.textContent = "layer " + t.layer + ", channels " + t.channels[0] + "\u2013" + t.channels[1] +
          ": " + (t.diff >= 0 ? "+" : "") + fmt(t.diff);
        top.appendChild(li);
      });
    }).catch(function () { st.textContent = "Could not load difference."; });
  }
  loadDiff();
  var canvases = Array.prototype.slice.call(document.querySelectorAll("canvas.terrain-gl"));
  if (!canvases.length) return;

  function statusOf(c) {
    var f = c.parentNode, s = f && f.querySelector(".terrain-status");
    return function (t) { if (s) s.textContent = t; };
  }
  function median(h) {
    var a = h.slice().sort(function (x, y) { return x - y; }), n = a.length;
    return n % 2 ? a[(n - 1) / 2] : (a[n / 2 - 1] + a[n / 2]) / 2;
  }
  function fmt(x) { return Number(x).toPrecision(4); }

  var VS = "attribute vec3 p;attribute vec3 n;uniform mat4 m;uniform vec3 lt;uniform vec2 yr;" +
    "varying float v;void main(){float d=max(dot(n,lt),0.0);float t=clamp((p.y-yr.x)/yr.y,0.0,1.0);" +
    "v=(0.35+0.5*d)*(1.0-0.3*t);gl_Position=m*vec4(p,1.0);}";
  var FS = "precision mediump float;varying float v;uniform float edge;uniform float band;uniform vec3 mk;" +
    "void main(){if(edge>1.5){gl_FragColor=vec4(mk,1.0);return;}if(edge>0.5){gl_FragColor=vec4(0.86,0.8,0.93,1.0);return;}" +
    "float l=clamp(v,0.0,1.0);if(band>0.5)l=0.18+0.3*l;gl_FragColor=vec4(hsl(285.0/360.0,0.55,l),1.0);}";
  FS = FS.replace("void main", "float hue(float p,float q,float t){if(t<0.0)t+=1.0;if(t>1.0)t-=1.0;" +
    "if(t<1.0/6.0)return p+(q-p)*6.0*t;if(t<0.5)return q;if(t<2.0/3.0)return p+(q-p)*(2.0/3.0-t)*6.0;return p;}" +
    "vec3 hsl(float h,float s,float l){float q=l<0.5?l*(1.0+s):l+s-l*s;float p=2.0*l-q;" +
    "return vec3(hue(p,q,h+1.0/3.0),hue(p,q,h),hue(p,q,h-1.0/3.0));}\nvoid main");

  function mul(a, b) {
    var o = new Array(16), i, j, k;
    for (i = 0; i < 4; i++) for (j = 0; j < 4; j++) {
      var s = 0; for (k = 0; k < 4; k++) s += a[k * 4 + j] * b[i * 4 + k]; o[i * 4 + j] = s;
    }
    return o;
  }

  function Scene(canvas, say) {
    var gl = canvas.getContext("webgl") || canvas.getContext("experimental-webgl");
    if (!gl) { say("WebGL is not available."); return null; }
    function sh(t, s) { var o = gl.createShader(t); gl.shaderSource(o, s); gl.compileShader(o); return o; }
    var prog = gl.createProgram();
    gl.attachShader(prog, sh(gl.VERTEX_SHADER, VS));
    gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, FS));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) { say("Could not initialise WebGL shaders."); return null; }
    gl.useProgram(prog);
    var S = { gl: gl, yaw: 0.6, pitch: 0.52, dist: 2.2, tri: 0, lines: 0, pending: false };
    var lp = gl.getAttribLocation(prog, "p"), ln = gl.getAttribLocation(prog, "n");
    var uM = gl.getUniformLocation(prog, "m"), uL = gl.getUniformLocation(prog, "lt");
    var uY = gl.getUniformLocation(prog, "yr"), uE = gl.getUniformLocation(prog, "edge");
    var uB = gl.getUniformLocation(prog, "band"), uK = gl.getUniformLocation(prog, "mk");
    var bufT = gl.createBuffer(), bufL = gl.createBuffer(), bufN = gl.createBuffer(), bufC = gl.createBuffer();
    S.nt = 0; S.nc = 0;
    S.yr = [0, 1];
    S.setMesh = function (layers, bins, heights, base, yr) {
      var L = layers, B = bins, y = [], i, j;
      for (i = 0; i < L; i++) { y.push([]); for (j = 0; j < B; j++) y[i].push(E * (heights[i][j] - base)); }
      function P(i, j) {
        return [(B > 1 ? j / (B - 1) : 0.5) - 0.5, y[i][j], (L > 1 ? i / (L - 1) : 0.5) - 0.5];
      }
      var tv = [], lv = [], a, b, c, d, n;
      function tri(p, q, r) {
        var u = [q[0] - p[0], q[1] - p[1], q[2] - p[2]], w = [r[0] - p[0], r[1] - p[1], r[2] - p[2]];
        n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
        if (n[1] < 0) n = [-n[0], -n[1], -n[2]];
        var l = Math.hypot(n[0], n[1], n[2]) || 1; n = [n[0] / l, n[1] / l, n[2] / l];
        [p, q, r].forEach(function (v) { tv.push(v[0], v[1], v[2], n[0], n[1], n[2]); });
      }
      for (i = 0; i + 1 < L; i++) for (j = 0; j + 1 < B; j++) {
        a = P(i, j); b = P(i, j + 1); c = P(i + 1, j); d = P(i + 1, j + 1);
        tri(a, b, c); tri(b, d, c);
        lv.push(a[0], a[1], a[2], 0, 1, 0, b[0], b[1], b[2], 0, 1, 0, a[0], a[1], a[2], 0, 1, 0, c[0], c[1], c[2], 0, 1, 0);
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, bufT); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(tv), gl.STATIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, bufL); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(lv), gl.STATIC_DRAW);
      S.grid = { L: L, B: B, y: y };
      S.tri = tv.length / 6; S.lines = lv.length / 6; S.yr = yr; S.draw();
    };
    // Norm band: a thin strip past the front edge (z > 0.5), same channel axis (x),
    // same height units. One ribbon row per layer; null rows leave a gap.
    S.setNorms = function (layers, bins, norms, base) {
      var L = layers, B = bins, v = [], i, j;
      function Q(i, j) {
        var z = 0.54 + 0.08 * (L > 1 ? i / (L - 1) : 0);
        return [(B > 1 ? j / (B - 1) : 0.5) - 0.5, E * (norms[i][j] - base), z];
      }
      for (i = 0; norms && i + 1 < L; i++) {
        if (!norms[i] || !norms[i + 1]) continue;
        for (j = 0; j + 1 < B; j++) {
          var a = Q(i, j), b = Q(i, j + 1), c = Q(i + 1, j), d = Q(i + 1, j + 1);
          [a, b, c, b, d, c].forEach(function (q) { v.push(q[0], q[1], q[2], 0, 1, 0); });
        }
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, bufN); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(v), gl.STATIC_DRAW);
      S.nt = v.length / 6; S.draw();
    };
    S.draw = function () {
      S.pending = false;
      var cp = Math.cos(S.pitch), sp = Math.sin(S.pitch), cy = Math.cos(S.yaw), sy = Math.sin(S.yaw);
      var rot = [cy, sp * sy, -cp * sy, 0, 0, cp, sp, 0, sy, -sp * cy, cp * cy, 0, 0, 0, 0, 1];
      var tr = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, -S.dist, 1];
      var f = 1 / Math.tan(0.4), ar = canvas.width / canvas.height, nr = 0.1, fr = 20;
      var pr = [f / ar, 0, 0, 0, 0, f, 0, 0, 0, 0, (fr + nr) / (nr - fr), -1, 0, 0, 2 * fr * nr / (nr - fr), 0];
      gl.viewport(0, 0, canvas.width, canvas.height);
      var bg = canvas.getAttribute("data-theme") === "dark" ? [0.086, 0.106, 0.133] : [1, 1, 1];
      gl.clearColor(bg[0], bg[1], bg[2], 1);
      gl.enable(gl.DEPTH_TEST);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      var ym = S.ymul || 1;
      S.mvp = mul(pr, mul(tr, mul(rot, [1, 0, 0, 0, 0, ym, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])));
      gl.uniformMatrix4fv(uM, false, new Float32Array(S.mvp));
      gl.uniform3f(uL, 0.3, 0.8, 0.5);
      if (canvas.getAttribute("data-theme") === "dark") gl.uniform3f(uK, 1.0, 0.82, 0.25);   // cursor: amber on dark, near-black on white
      else gl.uniform3f(uK, 0.1, 0.1, 0.1);
      gl.uniform2f(uY, S.yr[0], S.yr[1]);
      function pass(buf, mode, cnt, edge) {
        if (!cnt) return;
        gl.bindBuffer(gl.ARRAY_BUFFER, buf);
        gl.enableVertexAttribArray(lp); gl.vertexAttribPointer(lp, 3, gl.FLOAT, false, 24, 0);
        gl.enableVertexAttribArray(ln); gl.vertexAttribPointer(ln, 3, gl.FLOAT, false, 24, 12);
        gl.uniform1f(uE, edge); gl.uniform1f(uB, buf === bufN ? 1 : 0);
        gl.drawArrays(mode, 0, cnt);
      }
      gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(1, 1);
      pass(bufT, gl.TRIANGLES, S.tri, 0);
      gl.disable(gl.POLYGON_OFFSET_FILL);
      pass(bufN, gl.TRIANGLES, S.nt, 0);
      pass(bufL, gl.LINES, S.lines, 1);
      gl.disable(gl.DEPTH_TEST);
      pass(bufC, gl.LINES, S.nc, 2);
      if (S.onDraw) S.onDraw();
    };
    function redraw() { if (!S.pending) { S.pending = true; requestAnimationFrame(S.draw); } }
    // Cursor on grid cell (i, j): a post with a small cross on top; null clears it.
    S.setCursor = function (i, j) {
      var g = S.grid, v = [];
      if (g && i != null && g.y[i] && g.y[i][j] != null) {
        var x = (g.B > 1 ? j / (g.B - 1) : 0.5) - 0.5, z = (g.L > 1 ? i / (g.L - 1) : 0.5) - 0.5;
        var y = g.y[i][j], t = y + 0.15, k = 0.03, e = 0.004;
        // lines are 1 px wide in WebGL, so draw the post and the cross a few times, offset a little
        [[0, 0], [e, 0], [-e, 0], [0, e], [0, -e]].forEach(function (o) {
          [[x, y, z, x, t, z], [x - k, t, z, x + k, t, z], [x, t, z - k, x, t, z + k]].forEach(function (q) {
            v.push(q[0] + o[0], q[1], q[2] + o[1], 0, 1, 0, q[3] + o[0], q[4], q[5] + o[1], 0, 1, 0);
          });
        });
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, bufC); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(v), gl.DYNAMIC_DRAW);
      S.nc = v.length / 6; redraw();
    };
    // Client (page viewport) coordinates of the top of cell (i, j), or null when it is behind the camera.
    S.project = function (i, j) {
      var g = S.grid, m = S.mvp, r = canvas.getBoundingClientRect();
      if (!g || !m || !g.y[i] || g.y[i][j] == null || !r.width) return null;
      var x = (g.B > 1 ? j / (g.B - 1) : 0.5) - 0.5, z = (g.L > 1 ? i / (g.L - 1) : 0.5) - 0.5, y = g.y[i][j];
      var w = m[3] * x + m[7] * y + m[11] * z + m[15];
      if (w <= 0) return null;
      var sx = (m[0] * x + m[4] * y + m[8] * z + m[12]) / w, sy = (m[1] * x + m[5] * y + m[9] * z + m[13]) / w;
      return [r.left + (sx + 1) / 2 * r.width, r.top + (1 - sy) / 2 * r.height];
    };
    // Nearest grid vertex to a client point, as {i: layer index, j: bin}, or null.
    S.pick = function (cx, cy) {
      var g = S.grid, m = S.mvp;
      if (!g || !m) return null;
      var r = canvas.getBoundingClientRect();
      if (!r.width || !r.height) return null;
      var px = (cx - r.left) / r.width * 2 - 1, py = 1 - (cy - r.top) / r.height * 2;
      var best = null, bd = 0.0036, i, j;
      for (i = 0; i < g.L; i++) for (j = 0; j < g.B; j++) {
        var x = (g.B > 1 ? j / (g.B - 1) : 0.5) - 0.5, z = (g.L > 1 ? i / (g.L - 1) : 0.5) - 0.5, y = g.y[i][j];
        var w = m[3] * x + m[7] * y + m[11] * z + m[15];
        if (w <= 0) continue;
        var sx = (m[0] * x + m[4] * y + m[8] * z + m[12]) / w, sy = (m[1] * x + m[5] * y + m[9] * z + m[13]) / w;
        var d = (sx - px) * (sx - px) + (sy - py) * (sy - py);
        if (d < bd) { bd = d; best = { i: i, j: j }; }
      }
      return best;
    };
    // Pointers: one drags (rotate), two pinch (zoom). A press that moves less than TAP px is a tap.
    var TAP = 4, pts = {}, npts = 0, drag = null, moved = false, pinch = null;
    S.pointerType = "mouse";
    function clampDist(d) { return Math.max(0.8, Math.min(8, d)); }
    function span() {
      var k = Object.keys(pts);
      return Math.hypot(pts[k[0]].x - pts[k[1]].x, pts[k[0]].y - pts[k[1]].y) || 1;
    }
    canvas.addEventListener("pointerdown", function (e) {
      if (!pts[e.pointerId]) npts++;
      pts[e.pointerId] = { x: e.clientX, y: e.clientY };
      S.pointerType = e.pointerType || "mouse";
      if (npts === 1) { drag = { x: e.clientX, y: e.clientY, sx: e.clientX, sy: e.clientY }; moved = false; }
      else if (npts === 2) { pinch = { s0: span(), d0: S.dist }; drag = null; moved = true; }
      if (canvas.setPointerCapture) canvas.setPointerCapture(e.pointerId);
      canvas.style.cursor = "grabbing";
    });
    canvas.addEventListener("pointermove", function (e) {
      if (!pts[e.pointerId]) return;
      pts[e.pointerId] = { x: e.clientX, y: e.clientY };
      if (pinch && npts >= 2) { S.dist = clampDist(pinch.d0 * pinch.s0 / span()); redraw(); return; }
      if (!drag) return;
      if (!moved) {
        if (Math.hypot(e.clientX - drag.sx, e.clientY - drag.sy) < TAP) return;
        moved = true;
        if (S.onDragStart) S.onDragStart();
      }
      S.yaw += (e.clientX - drag.x) * 0.01;
      S.pitch = Math.max(0.087, Math.min(1.484, S.pitch + (e.clientY - drag.y) * 0.01));
      drag.x = e.clientX; drag.y = e.clientY; redraw();
    });
    S.wasDrag = function () { return moved; };
    function up(e) {
      var was = pts[e.pointerId];
      if (was) { delete pts[e.pointerId]; npts--; }
      var tap = was && npts === 0 && drag && !moved && e.type === "pointerup";
      if (npts < 2) pinch = null;
      if (npts === 1) {   // one finger left after a pinch: keep rotating from where it is
        var k = Object.keys(pts)[0]; drag = { x: pts[k].x, y: pts[k].y, sx: pts[k].x, sy: pts[k].y };
      }
      if (npts === 0) { drag = null; canvas.style.cursor = "grab"; }
      if (tap && S.onTap && e.pointerType !== "mouse") S.onTap(e.clientX, e.clientY);
    }
    canvas.addEventListener("pointerup", up);
    canvas.addEventListener("pointercancel", up);
    canvas.addEventListener("wheel", function (e) {
      e.preventDefault();
      S.dist = clampDist(S.dist * Math.exp(e.deltaY * 0.001)); redraw();
    }, { passive: false });
    return S;
  }

  function eta(secs) {
    if (secs < 90) return Math.max(1, Math.round(secs)) + " s";
    return Math.round(secs / 60) + " min";
  }
  // Poll /terrain/status while the terrain request (which does the work) is open.
  function poll(c, say) {
    var su = c.getAttribute("data-status-url");
    if (!su) return function () {};
    var t0 = Date.now(), stopped = false, timer = null;
    function tick() {
      if (stopped) return;
      fetch(su).then(function (r) { return r.ok ? r.json() : null; }).then(function (s) {
        if (stopped || !s) return;
        if (s.state === "computing") {
          var el = (Date.now() - t0) / 1000;
          var left = s.done > 0 ? eta(el * (s.total - s.done) / s.done) + " left" : "estimating\u2026";
          say("Computing terrain: " + s.done + " of " + s.total + " tensors, about " + left);
        } else if (s.state === "error") {
          say("Terrain computation failed.");
        }
      }).catch(function () {}).then(function () {
        if (!stopped) timer = setTimeout(tick, 1000);
      });
    }
    tick();
    return function () { stopped = true; if (timer) clearTimeout(timer); };
  }

  function load(c) {
    var say = statusOf(c), url = c.getAttribute("data-terrain-url");
    if (!url) { say("Could not load terrain: missing data-terrain-url."); return Promise.resolve(null); }
    var stop = poll(c, say);
    return fetch(url).then(function (r) {
      stop();
      if (!r.ok) throw new Error("HTTP " + r.status);
      return r.json();
    }, function (e) { stop(); throw e; }).then(function (d) {
      var H = d.heights || [], ok = d.layers && d.layers.length && d.bins && H.length, flat = [];
      if (ok) H.forEach(function (row) { row.forEach(function (v) { flat.push(v); }); });
      if (!ok || !flat.length || flat.some(function (v) { return typeof v !== "number" || !isFinite(v); })) {
        say(!ok && typeof d.note === "string" && d.note ? d.note : "No terrain for this model.");
        return null;
      }
      var N = d.norms, nf = [];
      if (Array.isArray(N) && N.length === d.layers.length && N.every(function (r) {
        return r === null || (Array.isArray(r) && r.length === d.bins && r.every(function (v) {
          return typeof v === "number" && isFinite(v); })); })) {
        N.forEach(function (r) { if (r) r.forEach(function (v) { nf.push(v); }); });
        if (!nf.length) N = null;
      } else { N = null; nf = []; }
      return { c: c, say: say, d: d, med: median(flat), flat: flat, norms: N, nflat: nf };
    }).catch(function (e) { say("Could not load terrain (" + e.message + ")."); return null; });
  }

  var groups = {};
  canvases.forEach(function (c) {
    var g = c.getAttribute("data-group");
    if (g) (groups[g] = groups[g] || []).push(c);
  });
  var solo = canvases.filter(function (c) { return !c.getAttribute("data-group") && !c.hasAttribute("data-defer"); });
  // data-defer canvases (hidden tabs) load when the page asks, via an "mv-terrain-start" event.
  canvases.filter(function (c) { return c.hasAttribute("data-defer"); }).forEach(function (c) {
    c.addEventListener("mv-terrain-start", function () {
      if (c.mvStarted) return;
      c.mvStarted = true;
      load(c).then(function (it) { if (it) show(it, it.med, range([it], it.med)); });
    });
    if (c.mvWanted) c.dispatchEvent(new Event("mv-terrain-start"));
  });

  // Hover: top tensor and role of the cell under the cursor, from <terrain url>/cell
  // (i.e. /api/models/<id>/terrain/cell). Debounced and cached per cell; click opens /view/<id>?layer=<n>.
  function hover(item, S, idle) {
    var c = item.c, url = c.getAttribute("data-terrain-url") || "", model = c.getAttribute("data-model");
    if (!/\/terrain$/.test(url)) return;
    var cache = {}, seq = 0;
    function cell(layer, bin) {
      var k = layer + "," + bin;
      if (!cache[k]) {
        cache[k] = fetch(url + "/cell?layer=" + layer + "&bin=" + bin).then(function (r) {
          if (!r.ok) throw new Error("HTTP " + r.status);
          return r.json();
        });
        cache[k].catch(function () { delete cache[k]; });
      }
      return cache[k];
    }
    // --- tooltip, touch and keyboard -------------------------------------------------
    var fig = c.parentNode, tip = document.createElement("div"), hint = document.createElement("p");
    tip.className = "terrain-tip"; tip.hidden = true; tip.id = (c.id || "terrain") + "-tip";
    var tl = [0, 1, 2].map(function () { var d = document.createElement("div"); tip.appendChild(d); return d; });
    tl[0].className = "tip-where";
    fig.appendChild(tip);
    hint.className = "terrain-hint muted";
    hint.textContent = "Keyboard: Tab to the terrain, arrow keys move across channels and layers, Enter opens the layer, Escape clears.";
    fig.appendChild(hint);
    c.tabIndex = 0;
    c.setAttribute("aria-describedby", tip.id);
    var cur = null, pinned = false, anchor = null;   // cur: {i, j}; pinned: kept after the pointer leaves
    function same(p, q) { return !!p && !!q && p.i === q.i && p.j === q.j; }
    function words(p) {
      var d = item.d, h = d.heights[p.i][p.j], hid = d.hidden || d.bins, lo = Math.floor(p.j * hid / d.bins),
        hi = Math.floor((p.j + 1) * hid / d.bins), r = Math.pow(10, h - item.med);
      return { where: "Layer " + d.layers[p.i] + ", channels " + lo + "\u2013" + hi,
               rms: "RMS " + fmt(Math.pow(10, h)) + ", " + fmt(r) + " times this model\u2019s median" };
    }
    function place() {
      if (!cur || !anchor) return;
      var fr = fig.getBoundingClientRect(), x = anchor[0] - fr.left + 14, y = anchor[1] - fr.top + 14;
      if (x + tip.offsetWidth > fr.width) x = Math.max(0, anchor[0] - fr.left - 14 - tip.offsetWidth);
      if (y + tip.offsetHeight > fr.height) y = Math.max(0, anchor[1] - fr.top - 14 - tip.offsetHeight);
      tip.style.left = Math.round(x) + "px"; tip.style.top = Math.round(y) + "px";
    }
    function clear() {
      cur = null; pinned = false; anchor = null; tip.hidden = true; seq++;
      S.setCursor(null); item.say(idle);
    }
    function select(p, at, pin) {
      var my = ++seq, w = words(p), layer = item.d.layers[p.i];
      if (!same(p, cur)) S.setCursor(p.i, p.j);
      cur = p; pinned = pin; anchor = at;
      tl[0].textContent = w.where; tl[1].textContent = w.rms; tl[2].textContent = "Main contributor: \u2026";
      tip.hidden = false; place();
      item.say(w.where + ": " + w.rms);
      cell(layer, p.j).then(function (d) {
        if (my !== seq || !d.tensors || !d.tensors.length) return;
        var t = d.tensors[0], top = t.name + " (" + t.role + ", " + Math.round(t.share * 100) + "%)";
        tl[2].textContent = "Main contributor: " + top; place();
        item.say("layer " + d.layer + ", ch " + d.channels[0] + "-" + d.channels[1] + ": " + top);
      }).catch(function () { if (my === seq) tl[2].textContent = ""; });
    }
    S.onDraw = function () { if (cur && pinned) { var a = S.project(cur.i, cur.j); if (a) { anchor = a; place(); } } };
    S.onDragStart = function () { if (!pinned) clear(); };
    var timer = null;
    c.addEventListener("pointermove", function (e) {
      if (e.pointerType !== "mouse" || e.buttons) return;
      var cx = e.clientX, cy = e.clientY;
      if (timer) clearTimeout(timer);
      timer = setTimeout(function () {   // picking scans the grid, so not on every event
        var p = S.pick(cx, cy);
        if (p) select(p, [cx, cy], false); else if (!pinned) clear();
      }, 30);
    });
    c.addEventListener("pointerleave", function (e) {
      if (e.pointerType !== "mouse") return;
      if (timer) clearTimeout(timer);
      if (!pinned) clear();
    });
    // Touch and pen: a tap inspects the cell; a second tap on the same cell opens its layer.
    function open(p) {
      if (model) window.location.href = "/view/" + encodeURIComponent(model) + "?layer=" + item.d.layers[p.i];
    }
    S.onTap = function (cx, cy) {
      var p = S.pick(cx, cy);
      if (!p) { clear(); return; }
      if (same(p, cur) && pinned) { open(p); return; }
      select(p, [cx, cy], true);
    };
    c.addEventListener("click", function (e) {
      if (S.wasDrag() || S.pointerType !== "mouse") return;   // touch is handled in onTap
      var p = S.pick(e.clientX, e.clientY);
      if (p) open(p);
    });
    c.addEventListener("keydown", function (e) {
      var d = item.d, L = d.layers.length, B = d.bins, k = e.key, p = cur ? { i: cur.i, j: cur.j } : null;
      if (e.altKey || e.ctrlKey || e.metaKey) return;
      if (k === "Escape") { if (cur) { clear(); e.preventDefault(); } return; }
      if ((k === "Enter" || k === " ") && cur) { e.preventDefault(); open(cur); return; }
      var di = k === "ArrowUp" ? 1 : k === "ArrowDown" ? -1 : 0, dj = k === "ArrowRight" ? 1 : k === "ArrowLeft" ? -1 : 0;
      if (k === "Home") dj = -B; else if (k === "End") dj = B;
      else if (k === "PageUp") di = Math.max(1, Math.round(L / 10)); else if (k === "PageDown") di = -Math.max(1, Math.round(L / 10));
      if (!di && !dj) return;
      e.preventDefault();
      if (!p) p = { i: Math.floor((L - 1) / 2), j: Math.floor((B - 1) / 2) };   // first key press starts mid-terrain
      else { p.i = Math.max(0, Math.min(L - 1, p.i + di)); p.j = Math.max(0, Math.min(B - 1, p.j + dj)); }
      var a = S.project(p.i, p.j);
      select(p, a || [c.getBoundingClientRect().left + 20, c.getBoundingClientRect().top + 20], true);
    });
  }
  function show(item, base, yr) {
    var S = Scene(item.c, item.say);
    if (!S) return;
    item.c.mvScene = S;
    item.c.dispatchEvent(new Event("mv-terrain-ready"));
    S.setMesh(item.d.layers.length, item.d.bins, item.d.heights, base, yr);
    if (item.norms) S.setNorms(item.d.layers.length, item.d.bins, item.norms, base);
    var m = "Median RMS: " + fmt(Math.pow(10, item.med));
    var idle = typeof item.d.note === "string" && item.d.note ? item.d.note + " " + m : m;
    item.say(idle);
    hover(item, S, idle);
  }
  function range(items, base) {
    var lo = Infinity, hi = -Infinity;
    items.forEach(function (it) { it.flat.concat(it.nflat || []).forEach(function (v) {
      var y = E * (v - base); if (y < lo) lo = y; if (y > hi) hi = y; }); });
    return [lo, Math.max(hi - lo, 1e-9)];
  }
  solo.forEach(function (c) {
    load(c).then(function (it) { if (it) show(it, it.med, range([it], it.med)); });
  });
  Object.keys(groups).forEach(function (g) {
    Promise.all(groups[g].map(load)).then(function (items) {
      var ok = items.filter(Boolean);
      if (!ok.length) return;
      var base = ok.reduce(function (s, it) { return s + it.med; }, 0) / ok.length;
      var yr = range(ok, base);
      ok.forEach(function (it) { show(it, base, yr); });
    });
  });
})();
