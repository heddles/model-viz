(function () {
  "use strict";
  var canvas = document.getElementById("gl");
  var select = document.getElementById("tensor-select");
  var status = document.getElementById("gl-status");
  if (!canvas || !select || !status) return;
  var gl = canvas.getContext("webgl") || canvas.getContext("experimental-webgl");
  if (!gl) {
    status.textContent = "WebGL is not available; see the images below.";
    return;
  }
  var model = canvas.getAttribute("data-model");

  function compile(type, src) {
    var s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    return s;
  }
  var prog = gl.createProgram();
  gl.attachShader(prog, compile(gl.VERTEX_SHADER,
    "attribute vec3 p; uniform mat4 m; uniform float sz; varying float v;" +
    "void main(){gl_Position=m*vec4(p.x-.5,p.y-.5,p.z*.5,1.);gl_PointSize=sz;v=p.z;}"));
  gl.attachShader(prog, compile(gl.FRAGMENT_SHADER,
    "precision mediump float; varying float v; uniform float axis;" +
    "void main(){float t=clamp(v,-1.,1.);vec3 c=t<0.?mix(vec3(.85,.85,.85),vec3(.15,.35,.95),-t)" +
    ":mix(vec3(.85,.85,.85),vec3(.95,.25,.2),t);if(axis>.5)c=vec3(.5);gl_FragColor=vec4(c,1.);}"));
  gl.linkProgram(prog);
  gl.useProgram(prog);
  var locP = gl.getAttribLocation(prog, "p");
  var locM = gl.getUniformLocation(prog, "m");
  var locS = gl.getUniformLocation(prog, "sz");
  var locA = gl.getUniformLocation(prog, "axis");
  var buf = gl.createBuffer();
  var axesBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, axesBuf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([
    0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1,
    0, 0, -1, 1, 0, -1, 0, 0, -1, 0, 1, -1, 1, 0, -1, 1, 1, -1, 0, 1, -1, 1, 1, -1
  ]), gl.STATIC_DRAW);
  gl.enable(gl.DEPTH_TEST);

  var count = 0, yaw = 0.6, pitch = 0.9, zoom = 1, dragging = false, lx = 0, ly = 0;
  var pending = false, ticket = 0;

  function matrix() {
    var cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    var k = 1.1 * zoom;
    // rows of rotX(pitch) * rotY(yaw), scaled; column-major output
    var r = [
      [cy, 0, sy],
      [sp * sy, cp, -sp * cy],
      [-cp * sy, sp, cp * cy]
    ];
    var o = new Float32Array(16);
    for (var c = 0; c < 3; c++) {
      o[c * 4] = r[0][c] * k;
      o[c * 4 + 1] = r[1][c] * k;
      o[c * 4 + 2] = -r[2][c] * 0.5;
    }
    o[15] = 1;
    return o;
  }

  function draw() {
    pending = false;
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0.063, 0.075, 0.102, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.uniformMatrix4fv(locM, false, matrix());
    gl.enableVertexAttribArray(locP);
    gl.uniform1f(locA, 1);
    gl.uniform1f(locS, 1);
    gl.bindBuffer(gl.ARRAY_BUFFER, axesBuf);
    gl.vertexAttribPointer(locP, 3, gl.FLOAT, false, 0, 0);
    gl.drawArrays(gl.LINES, 0, 14);
    if (count > 0) {
      gl.uniform1f(locA, 0);
      gl.uniform1f(locS, 3);
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.vertexAttribPointer(locP, 3, gl.FLOAT, false, 0, 0);
      gl.drawArrays(gl.POINTS, 0, count);
    }
  }
  function redraw() {
    if (!pending) {
      pending = true;
      requestAnimationFrame(draw);
    }
  }

  function load() {
    var mine = ++ticket;
    var name = select.value;
    status.textContent = "Loading...";
    fetch("/api/models/" + model + "/shape?tensor=" + encodeURIComponent(name))
      .then(function (r) {
        if (!r.ok) throw new Error("failed to load: " + r.status);
        return r.json();
      })
      .then(function (j) {
        if (mine !== ticket) return;
        var pts = (j.tensors && j.tensors[0] && j.tensors[0].points) || [];
        var a = new Float32Array(pts.length * 3);
        for (var i = 0; i < pts.length; i++) {
          a[i * 3] = pts[i][0];
          a[i * 3 + 1] = pts[i][1];
          a[i * 3 + 2] = pts[i][2];
        }
        gl.bindBuffer(gl.ARRAY_BUFFER, buf);
        gl.bufferData(gl.ARRAY_BUFFER, a, gl.STATIC_DRAW);
        count = pts.length;
        var t = j.tensors && j.tensors[0];
        var msg = count ? "Drag to rotate. " + count + " points." : "no points";
        if (t && t.nonfinite_count > 0) msg += " Non-finite values: " + t.nonfinite_count + ".";
        status.textContent = msg;
        redraw();
      })
      .catch(function (e) {
        if (mine !== ticket) return;
        count = 0;
        status.textContent = String(e && e.message ? e.message : e);
        redraw();
      });
  }

  canvas.addEventListener("pointerdown", function (e) {
    dragging = true; lx = e.clientX; ly = e.clientY;
    if (canvas.setPointerCapture) canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", function (e) {
    if (!dragging) return;
    yaw += (e.clientX - lx) * 0.01;
    pitch = Math.max(-1.5, Math.min(1.5, pitch + (e.clientY - ly) * 0.01));
    lx = e.clientX; ly = e.clientY;
    redraw();
  });
  function up() { dragging = false; }
  canvas.addEventListener("pointerup", up);
  canvas.addEventListener("pointercancel", up);
  canvas.addEventListener("wheel", function (e) {
    e.preventDefault();
    zoom = Math.max(0.3, Math.min(4, zoom * (e.deltaY < 0 ? 1.1 : 1 / 1.1)));
    redraw();
  }, { passive: false });
  select.addEventListener("change", load);
  load();
})();
