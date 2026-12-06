/* Scope: the page has two zoom levels, the WHOLE MODEL and one SELECTED LAYER / TENSOR. This keeps the sticky jump bar
   honest (which band is on screen, what the inspector shows right now), writes the inspector banner
   ("Layer 3 · Self-attention · q_proj · [2048 × 2048]"), jumps to the inspector when the URL asks for a layer or
   tensor, and on /compare lists the layers that differ most with links into each model's inspector. */
(function () {
  "use strict";
  var bar = document.getElementById("scope-bar");
  if (!bar) return;
  var tabs = Array.prototype.slice.call(bar.querySelectorAll(".scope-tab"));
  var secs = ["scope-model", "scope-tensor"].map(function (id) { return document.getElementById(id); }).filter(Boolean);
  var now = document.getElementById("scope-now"), verb = now ? now.textContent.split(":")[0] : "Inspecting";

  function update() {
    var y = bar.getBoundingClientRect().bottom + 24, active = null;
    secs.forEach(function (sec) { var r = sec.getBoundingClientRect(); if (r.top <= y && r.bottom > y) active = sec.id; });
    tabs.forEach(function (t) { t.classList.toggle("active", !!active && t.getAttribute("href") === "#" + active); });
  }
  var tick = 0;
  window.addEventListener("scroll", function () { if (!tick) tick = requestAnimationFrame(function () { tick = 0; update(); }); }, { passive: true });
  window.addEventListener("resize", update);
  update();

  var q = new URLSearchParams(window.location.search), inspector = document.getElementById("scope-tensor");
  if (!window.location.hash && inspector && (q.has("layer") || q.has("tensor"))) {
    window.addEventListener("load", function () { setTimeout(function () { inspector.scrollIntoView(); update(); }, 350); });
  }

  /* ---- inspector banner ---------------------------------------------------- */
  var KIND = { attention: "Self-attention", mlp: "Feed-forward (MLP)", experts: "Mixture-of-experts", router: "Expert router",
               shared_expert: "Shared expert", norm: "Normalization", embedding: "Embedding", output: "Output head",
               quant_aux: "Quantization scales", other: "Other" };
  function describe(d) {
    var role = d.role || {}, name = String(d.name || ""), short = name.replace(/\.(weight|bias)$/, "").split(".").pop();
    var layer = role.layer != null ? "Layer " + role.layer : "Not inside a layer";
    var shape = d.shape && d.shape.length ? "[" + d.shape.join(" × ") + "]" : "";
    return [layer, KIND[role.component] || "", short, shape].filter(Boolean).join(" · ");
  }
  var text = document.getElementById("ib-text"), banner = document.getElementById("inspect-banner"), others = null, choices = [];
  try { choices = JSON.parse((document.getElementById("model-choices") || {}).textContent || "[]"); } catch (e) { choices = []; }
  var current = (document.getElementById("model-choices") || { getAttribute: function () { return ""; } }).getAttribute("data-current");
  function setOthers(name) {
    if (!banner || !name) return;
    var list = choices.filter(function (m) { return m.id !== current; }).slice(0, 5);
    if (!list.length) return;
    if (!others) { others = document.createElement("span"); others.className = "ib-others"; banner.insertBefore(others, banner.querySelector(".ib-up")); }
    others.textContent = "Same tensor in: ";
    list.forEach(function (m, i) {
      var a = document.createElement("a"); a.href = "/view/" + encodeURIComponent(m.id) + "?tensor=" + encodeURIComponent(name) + "#scope-tensor";
      a.textContent = m.name || m.id; others.appendChild(a); if (i < list.length - 1) others.appendChild(document.createTextNode(" · "));
    });
  }
  if (window.MV && text) {
    MV.on("selecting", function (name) {
      text.textContent = "loading " + name + "…"; setOthers(name);
    });
    MV.on("data", function (d) {
      var t = describe(d);
      text.textContent = t; text.title = (d.role && d.role.title) || d.name || "";
      if (now) now.textContent = verb + ": " + t;
    });
    MV.on("error", function () { text.textContent = "this tensor could not be read"; });
  }

  /* ---- /compare: drill into a layer --------------------------------------------- */
  var drill = document.getElementById("compare-drill");
  if (drill) {
    var A = drill.getAttribute("data-a"), B = drill.getAttribute("data-b");
    var an = drill.getAttribute("data-a-name") || A, bn = drill.getAttribute("data-b-name") || B;
    var list = document.getElementById("compare-drill-list"), st = document.getElementById("compare-drill-status");
    var href = function (id, layer) { return "/view/" + encodeURIComponent(id) + "?layer=" + layer + "#scope-tensor"; };
    function link(txt, id, layer) { var a = document.createElement("a"); a.className = "btn"; a.href = href(id, layer); a.textContent = txt; return a; }
    function fill(d) {
      list.textContent = "";
      if (!d) { st.textContent = "The layer comparison could not be loaded."; return; }
      if (!d.comparable) { st.textContent = "These two models have different layers or widths, so cells cannot be matched. Pick any layer below."; return; }
      var seen = {}, n = 0;
      (d.top || []).forEach(function (t) {
        if (seen[t.layer] || n >= 5) return;
        seen[t.layer] = 1; n++;
        var li = document.createElement("li");
        var c0 = t.channels[0], c1 = Math.max(c0, t.channels[1] - 1);
        li.appendChild(document.createTextNode("Layer " + t.layer + ": the largest change is in " + (c0 === c1 ? "channel " + c0 : "channels " + c0 + "–" + c1) +
          " (" + (t.diff >= 0 ? "+" : "") + Number(t.diff).toPrecision(3) + " log10 RMS, " + bn + " minus " + an + "). "));
        li.appendChild(link("Open in " + an, A, t.layer)); li.appendChild(document.createTextNode(" "));
        li.appendChild(link("Open in " + bn, B, t.layer));
        list.appendChild(li);
      });
      st.textContent = n ? "Layers where the two models differ most (largest single-cell change):" : "No layer stands out: the two models are close everywhere.";
    }
    document.addEventListener("mv-diff", function (ev) { fill(ev.detail); });
    if ("MV_DIFF" in window) fill(window.MV_DIFF);
    Array.prototype.forEach.call(drill.querySelectorAll("button[data-open]"), function (b) {
      b.addEventListener("click", function () {
        var n = parseInt(document.getElementById("drill-n").value, 10);
        if (isFinite(n) && n >= 0) window.location.href = href(b.getAttribute("data-open") === "a" ? A : B, n);
      });
    });
  }
})();
