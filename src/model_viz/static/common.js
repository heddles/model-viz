/* Shared helpers for the explorer: events, number formatting, colour scales, tooltips. */
(function () {
  "use strict";
  var MV = window.MV = window.MV || {};
  MV.state = { model: {}, tensor: null, data: null, colorBy: "mean", compress: false, tab: "heat", hl: null,
               channels: { state: "unknown", progress: 0, data: null }, catalog: null };
  var handlers = {};
  MV.on = function (n, f) { (handlers[n] = handlers[n] || []).push(f); };
  MV.emit = function (n, a) { (handlers[n] || []).slice().forEach(function (f) { try { f(a); } catch (e) { if (window.console) console.error(e); } }); };

  MV.esc = function (s) {
    return String(s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  };
  var THIN = " ";
  MV.int = function (n) {
    if (typeof n !== "number" || !isFinite(n)) return "n/a";
    return String(Math.round(n)).replace(/\B(?=(\d{3})+(?!\d))/g, THIN);
  };
  // n significant digits; exponent form for very small / large values.
  MV.fmt = function (x, sig) {
    if (typeof x !== "number" || !isFinite(x)) return "n/a";
    sig = sig || 3;
    if (x === 0) return "0";
    var a = Math.abs(x);
    if (a < 1e-3 || a >= 1e6) return x.toExponential(sig - 1).replace("e+", "e").replace(/\.?0+e/, "e");
    var s = x.toPrecision(sig);
    if (s.indexOf("e") >= 0) return String(Number(s));
    if (s.indexOf(".") >= 0) s = s.replace(/0+$/, "").replace(/\.$/, "");
    return s.replace("-", "−");
  };
  MV.range = function (lo, hi) { return lo === hi ? String(lo) : lo + "–" + hi; };

  MV.b64f32 = function (s) {
    if (typeof s !== "string") return null;
    var bin = atob(s), n = bin.length >> 2, buf = new ArrayBuffer(n * 4), u = new Uint8Array(buf);
    for (var i = 0; i < n * 4; i++) u[i] = bin.charCodeAt(i);
    return new Float32Array(buf);
  };

  // Colour scales. Diverging (signed values): two hues around a neutral grey. Sequential (sizes): one hue.
  var LO = [59, 111, 216], MID = [138, 143, 152], HI = [216, 85, 59];
  var SEQ = [[20, 33, 43], [29, 92, 122], [47, 155, 181], [143, 220, 234]];
  function mix(a, b, t) { return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]; }
  MV.signedRGB = function (t) {  // t in [-1, 1]
    t = Math.max(-1, Math.min(1, t));
    return t < 0 ? mix(MID, LO, -t) : mix(MID, HI, t);
  };
  MV.seqRGB = function (t) {  // t in [0, 1]
    t = Math.max(0, Math.min(1, t)) * (SEQ.length - 1);
    var i = Math.min(SEQ.length - 2, Math.floor(t));
    return mix(SEQ[i], SEQ[i + 1], t - i);
  };
  MV.css = function (c) { return "rgb(" + Math.round(c[0]) + "," + Math.round(c[1]) + "," + Math.round(c[2]) + ")"; };
  // value -> unit position. compress: sqrt of |t|, so small structure is visible next to big outliers.
  MV.unit = function (v, m, compress) {
    var t = m > 0 ? v / m : 0;
    t = Math.max(-1, Math.min(1, t));
    return compress ? (t < 0 ? -Math.sqrt(-t) : Math.sqrt(t)) : t;
  };
  MV.unitInv = function (t, m, compress) { return (compress ? (t < 0 ? -t * t : t * t) : t) * m; };
  MV.colorOf = function (v, mode, m, compress) {
    if (mode === "mean") return MV.signedRGB(MV.unit(v, m, compress));
    return MV.seqRGB(Math.abs(MV.unit(v, m, compress)));
  };

  MV.setupCanvas = function (c, w, h) {
    var d = window.devicePixelRatio || 1;
    c.width = Math.round(w * d); c.height = Math.round(h * d);
    c.style.width = w + "px"; c.style.height = h + "px";
    var g = c.getContext("2d");
    g.setTransform(d, 0, 0, d, 0, 0);
    return g;
  };

  MV.drawLegend = function (c, mode, m, compress) {
    if (!c) return;
    var W = Math.min(320, c.parentNode ? c.parentNode.clientWidth || 320 : 320), H = 50;
    var g = MV.setupCanvas(c, W, H), x0 = 10, x1 = W - 10, y0 = 4, bh = 12;
    g.clearRect(0, 0, W, H);
    for (var x = x0; x < x1; x++) {
      var u = (x - x0) / (x1 - x0);
      g.fillStyle = MV.css(mode === "mean" ? MV.signedRGB(u * 2 - 1) : MV.seqRGB(u));
      g.fillRect(x, y0, 1.5, bh);
    }
    g.strokeStyle = "#323a47"; g.strokeRect(x0 - .5, y0 - .5, x1 - x0 + 1, bh + 1);
    g.fillStyle = "#9aa4b2"; g.font = "11px system-ui, sans-serif"; g.textBaseline = "top";
    var ticks = mode === "mean" ? [-1, -.5, 0, .5, 1] : [0, .25, .5, .75, 1];
    ticks.forEach(function (t, i) {
      var px = x0 + (mode === "mean" ? (t + 1) / 2 : t) * (x1 - x0);
      var v = mode === "mean" ? MV.unitInv(t, m, compress) : MV.unitInv(t, m, compress);
      g.strokeStyle = "#9aa4b2"; g.beginPath(); g.moveTo(px, y0 + bh); g.lineTo(px, y0 + bh + 3); g.stroke();
      g.textAlign = i === 0 ? "left" : (i === ticks.length - 1 ? "right" : "center");
      g.fillText((mode === "mean" && v > 0 ? "+" : "") + MV.fmt(v, 2), i === 0 ? x0 : (i === ticks.length - 1 ? x1 : px), y0 + bh + 5);
    });
    g.textAlign = "left";
    g.fillStyle = "#6b7584";
    g.fillText(mode === "mean" ? "block average" : (mode === "rms" ? "block RMS" : "block peak |w|"), x0, y0 + bh + 18);
    if (compress) { g.textAlign = "right"; g.fillText("compressed (sqrt)", x1, y0 + bh + 18); }
  };

  // Floating tooltip for glossary terms and other [data-def] elements.
  var tipEl = null;
  function tip() {
    if (!tipEl) { tipEl = document.createElement("div"); tipEl.className = "gtip"; tipEl.hidden = true; document.body.appendChild(tipEl); }
    return tipEl;
  }
  document.addEventListener("mouseover", function (ev) {
    var t = ev.target && ev.target.closest ? ev.target.closest("[data-def]") : null;
    if (!t) return;
    var el = tip(), r = t.getBoundingClientRect();
    el.textContent = t.getAttribute("data-def");
    el.hidden = false;
    var x = Math.min(r.left, window.innerWidth - el.offsetWidth - 8);
    var y = r.top - el.offsetHeight - 6;
    if (y < 4) y = r.bottom + 6;
    el.style.left = Math.max(4, x) + "px"; el.style.top = y + "px";
  });
  document.addEventListener("mouseout", function (ev) {
    var t = ev.target && ev.target.closest ? ev.target.closest("[data-def]") : null;
    if (t && tipEl) tipEl.hidden = true;
  });

  MV.debounce = function (f, ms) {
    var t = null;
    return function () { var a = arguments, s = this; clearTimeout(t); t = setTimeout(function () { f.apply(s, a); }, ms); };
  };
})();
