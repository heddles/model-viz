(function () {
  "use strict";
  var canvas = document.getElementById("sculpture-gl");
  var status = document.getElementById("sculpture-status");
  if (!canvas || !status) return;
  var gl = canvas.getContext("webgl") || canvas.getContext("experimental-webgl");
  if (!gl) { status.textContent = "WebGL is not available in this browser."; return; }
  var url = canvas.getAttribute("data-sculpture-url");
  if (!url) { status.textContent = "Could not load sculpture: missing data-sculpture-url."; return; }
  var VS = "attribute vec3 p;attribute vec3 c;uniform mat4 m;varying vec3 v;" +
    "void main(){v=c;gl_Position=m*vec4(p,1.0);}";
  var FS = "precision mediump float;varying vec3 v;void main(){gl_FragColor=vec4(v,1.0);}";
  function sh(t, s) {
    var o = gl.createShader(t); gl.shaderSource(o, s); gl.compileShader(o); return o;
  }
  var prog = gl.createProgram();
  gl.attachShader(prog, sh(gl.VERTEX_SHADER, VS));
  gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, FS));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    status.textContent = "Could not initialise WebGL shaders."; return;
  }
  gl.useProgram(prog);
  var locP = gl.getAttribLocation(prog, "p"), locC = gl.getAttribLocation(prog, "c");
  var locM = gl.getUniformLocation(prog, "m");
  var count = 0, rx = 0.4, ry = 0.6, zoom = 1, scale = 1, ctr = [0, 0, 0];

  function draw() {
    var cx = Math.cos(rx), sx = Math.sin(rx), cy = Math.cos(ry), sy = Math.sin(ry);
    var k = zoom * scale * 0.9;
    // column-major: scale * Rx * Ry, z squashed into clip range
    var m = [
      cy * k, sx * sy * k, -cx * sy * k * 0.5, 0,
      0, cx * k, sx * k * 0.5, 0,
      sy * k, -sx * cy * k, cx * cy * k * 0.5, 0,
      0, 0, 0, 1];
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0.96, 0.96, 0.96, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.uniformMatrix4fv(locM, false, new Float32Array(m));
    if (count) gl.drawElements(gl.TRIANGLES, count, gl.UNSIGNED_SHORT, 0);
  }

  function load(d) {
    var V = d.vertices || [], F = d.faces || [], C = d.colors || [];
    if (!V.length || !F.length) { status.textContent = "Sculpture is empty."; return; }
    if (V.length > 65535 && !gl.getExtension("OES_element_index_uint")) {
      status.textContent = "Sculpture too large for this browser."; return;
    }
    var big = V.length > 65535, mn = [1e30, 1e30, 1e30], mx = [-1e30, -1e30, -1e30], i, j;
    for (i = 0; i < V.length; i++) for (j = 0; j < 3; j++) {
      mn[j] = Math.min(mn[j], V[i][j]); mx[j] = Math.max(mx[j], V[i][j]);
    }
    var ext = 1e-9;
    for (j = 0; j < 3; j++) { ctr[j] = (mn[j] + mx[j]) / 2; ext = Math.max(ext, mx[j] - mn[j]); }
    scale = 2 / ext;
    var pos = new Float32Array(V.length * 3), col = new Float32Array(V.length * 3);
    for (i = 0; i < V.length; i++) for (j = 0; j < 3; j++) {
      pos[i * 3 + j] = (V[i][j] - ctr[j]);
      col[i * 3 + j] = C[i] ? C[i][j] : 0.5;
    }
    var idx = big ? new Uint32Array(F.length * 3) : new Uint16Array(F.length * 3);
    for (i = 0; i < F.length; i++) for (j = 0; j < 3; j++) idx[i * 3 + j] = F[i][j];
    count = idx.length;
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, pos, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(locP);
    gl.vertexAttribPointer(locP, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, col, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(locC);
    gl.vertexAttribPointer(locC, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STATIC_DRAW);
    if (big) { /* index type must match */ }
    gl.enable(gl.DEPTH_TEST);
    status.textContent = "Drag to rotate, scroll to zoom.";
    if (big) {
      var n = count; draw = function () { base(n, gl.UNSIGNED_INT); };
    }
    draw();
  }
  function base(n, type) {
    var cx = Math.cos(rx), sx = Math.sin(rx), cy = Math.cos(ry), sy = Math.sin(ry);
    var k = zoom * scale * 0.9;
    var m = [cy * k, sx * sy * k, -cx * sy * k * 0.5, 0, 0, cx * k, sx * k * 0.5, 0,
      sy * k, -sx * cy * k, cx * cy * k * 0.5, 0, 0, 0, 0, 1];
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0.96, 0.96, 0.96, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.uniformMatrix4fv(locM, false, new Float32Array(m));
    gl.drawElements(gl.TRIANGLES, n, type, 0);
  }

  var drag = null;
  canvas.addEventListener("pointerdown", function (e) {
    drag = [e.clientX, e.clientY];
    if (canvas.setPointerCapture) canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", function (e) {
    if (!drag) return;
    ry += (e.clientX - drag[0]) * 0.01; rx += (e.clientY - drag[1]) * 0.01;
    drag = [e.clientX, e.clientY]; draw();
  });
  function end() { drag = null; }
  canvas.addEventListener("pointerup", end);
  canvas.addEventListener("pointercancel", end);
  canvas.addEventListener("wheel", function (e) {
    e.preventDefault();
    zoom = Math.min(10, Math.max(0.1, zoom * (e.deltaY < 0 ? 1.1 : 1 / 1.1))); draw();
  }, { passive: false });

  fetch(url).then(function (r) {
    if (!r.ok) {
      return r.text().then(function (t) {
        var msg = t;
        try { var j = JSON.parse(t); msg = j.error || j.detail || t; } catch (_) {}
        status.textContent = "Could not load sculpture (" + r.status + "): " + msg;
      });
    }
    return r.json().then(load);
  }).catch(function (err) {
    status.textContent = "Could not load sculpture: " + err;
  });
})();
