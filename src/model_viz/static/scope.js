/* The model page has two views, the whole model and one layer / tensor, shown one at a time through a segmented control.
   Both stay in the page. A URL with ?layer= or ?tensor= (or #scope-tensor) opens the layer inspector. This file also writes the
   inspector header ("q_proj" and "Layer 1, self-attention, 256 × 256"), and on /compare lists the layers that differ most. */
(function () {
  "use strict";

  /* ---- /compare: open a layer in either model ------------------------------------------------ */
  var drill = document.getElementById("compare-drill");
  if (drill) {
    var A = drill.getAttribute("data-a"), B = drill.getAttribute("data-b");
    var an = drill.getAttribute("data-a-name") || A, bn = drill.getAttribute("data-b-name") || B;
    var list = document.getElementById("compare-drill-list"), st = document.getElementById("compare-drill-status");
    var href = function (id, layer) { return "/view/" + encodeURIComponent(id) + "?layer=" + layer + "#scope-tensor"; };
    var link = function (txt, id, layer) { var a = document.createElement("a"); a.className = "btn"; a.href = href(id, layer); a.textContent = txt; return a; };
    var fillDrill = function (d) {
      list.textContent = "";
      if (!d) { st.textContent = "The layer comparison could not be loaded."; return; }
      if (!d.comparable) { st.textContent = "These models have different layers or widths, so cells cannot be matched. Pick a layer below."; return; }
      var seen = {}, n = 0;
      (d.top || []).forEach(function (t) {
        if (seen[t.layer] || n >= 5) return;
        seen[t.layer] = 1; n++;
        var c0 = t.channels[0], c1 = Math.max(c0, t.channels[1] - 1), li = document.createElement("li");
        var what = document.createElement("span"); what.className = "drill-what";
        var b = document.createElement("strong"); b.textContent = "Layer " + t.layer;
        what.appendChild(b);
        what.appendChild(document.createTextNode(" " + (c0 === c1 ? "channel " + c0 : "channels " + c0 + "–" + c1) + " " + (t.diff >= 0 ? "+" : "−") + Math.abs(Number(t.diff)).toPrecision(3)));
        li.appendChild(what); li.appendChild(link(an, A, t.layer)); li.appendChild(link(bn, B, t.layer));
        list.appendChild(li);
      });
      st.textContent = n ? "Largest differences (log10 RMS, B minus A). Open the layer in:" : "No layer stands out: the two models are close everywhere.";
    };
    document.addEventListener("mv-diff", function (ev) { fillDrill(ev.detail); });
    if ("MV_DIFF" in window) fillDrill(window.MV_DIFF);
    Array.prototype.forEach.call(drill.querySelectorAll("button[data-open]"), function (b) {
      b.addEventListener("click", function () {
        var n = parseInt(document.getElementById("drill-n").value, 10);
        if (isFinite(n) && n >= 0) window.location.href = href(b.getAttribute("data-open") === "a" ? A : B, n);
      });
    });
  }

  /* ---- model page: the segmented control ------------------------------------------------------------ */
  var bar = document.getElementById("scope-bar");
  if (!bar) return;
  var tabs = Array.prototype.slice.call(bar.querySelectorAll(".scope-tab"));
  var panes = { model: document.getElementById("scope-model"), tensor: document.getElementById("scope-tensor") };
  if (!panes.tensor) tabs.forEach(function (t) { if (t.getAttribute("data-scope") === "tensor") t.hidden = true; });
  function show(which, remember) {
    if (!panes[which]) which = "model";
    Object.keys(panes).forEach(function (k) { if (panes[k]) panes[k].hidden = k !== which; });
    tabs.forEach(function (t) {
      var on = t.getAttribute("data-scope") === which;
      t.setAttribute("aria-selected", on ? "true" : "false"); t.classList.toggle("active", on);
    });
    if (remember) { try { history.replaceState(null, "", window.location.pathname + window.location.search + "#scope-" + which); } catch (e) { /* ignore */ } }
    document.dispatchEvent(new CustomEvent("mv-shown", { detail: which }));
    window.dispatchEvent(new Event("resize"));   // plots drawn while hidden measure themselves again
  }
  tabs.forEach(function (t) {
    t.addEventListener("click", function (ev) { ev.preventDefault(); show(t.getAttribute("data-scope"), true); });
  });
  window.addEventListener("hashchange", function () { show(window.location.hash === "#scope-tensor" ? "tensor" : "model", false); });
  var q = new URLSearchParams(window.location.search);
  show(window.location.hash === "#scope-tensor" || (window.location.hash !== "#scope-model" && (q.has("layer") || q.has("tensor"))) ? "tensor" : "model", false);

  /* ---- inspector header ------------------------------------------------------------------------------ */
  var KIND = { attention: "self-attention", mlp: "feed-forward", experts: "mixture-of-experts", router: "expert router",
               shared_expert: "shared expert", norm: "normalization", embedding: "embedding", output: "output head",
               quant_aux: "quantization scales", other: "" };
  function describe(d) {
    var role = d.role || {}, name = String(d.name || ""), short = name.replace(/\.(weight|bias)$/, "").split(".").pop();
    var shape = d.shape && d.shape.length ? d.shape.join(" × ") : "";
    var where = role.layer != null ? "Layer " + role.layer : "Not in a layer";
    return { title: short, sub: [where, KIND[role.component] || "", shape].filter(Boolean).join(", "), now: short };
  }
  var title = document.getElementById("ib-title"), sub = document.getElementById("ib-sub"), now = document.getElementById("scope-now");
  var others = document.getElementById("ib-others"), choices = [];
  try { choices = JSON.parse((document.getElementById("model-choices") || {}).textContent || "[]"); } catch (e) { choices = []; }
  var current = (document.getElementById("model-choices") || { getAttribute: function () { return ""; } }).getAttribute("data-current");
  function setOthers(name) {
    if (!others) return;
    others.textContent = "";
    var list = choices.filter(function (m) { return m.id !== current; }).slice(0, 4);
    if (!list.length || !name) return;
    var lab = document.createElement("span"); lab.className = "sub"; lab.textContent = "Same tensor in"; others.appendChild(lab);
    list.forEach(function (m) {
      var a = document.createElement("a"); a.href = "/view/" + encodeURIComponent(m.id) + "?tensor=" + encodeURIComponent(name) + "#scope-tensor";
      a.textContent = m.name || m.id; others.appendChild(a);
    });
  }
  if (window.MV && title) {
    MV.on("selecting", function (name) { if (sub) sub.textContent = "Loading…"; setOthers(name); });
    MV.on("data", function (d) {
      var t = describe(d);
      title.textContent = t.title; title.title = (d.role && d.role.title) || d.name || "";
      if (sub) sub.textContent = t.sub;
      if (now) now.textContent = t.now;
    });
    MV.on("error", function () { if (sub) sub.textContent = "This tensor could not be read."; });
  }
})();
