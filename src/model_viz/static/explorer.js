/* Explorer: tensor navigator, search, selection state, data loading, tabs, channel scan polling. */
(function () {
  "use strict";
  // Bring a list item into view by scrolling its own pane only. scrollIntoView() would also scroll the page, which
  // now opens at the whole-model overview, with the inspector further down.
  function revealInList(el) {
    var box = el.closest(".sidebar") || el.parentNode;
    if (!box) return;
    var r = el.getBoundingClientRect(), b = box.getBoundingClientRect();
    if (r.top < b.top) box.scrollTop -= b.top - r.top + 8;
    else if (r.bottom > b.bottom) box.scrollTop += r.bottom - b.bottom + 8;
  }
  var MV = window.MV;
  var app = document.getElementById("app");
  if (!app || !MV) return;
  var $ = function (id) { return document.getElementById(id); };
  var listEl = $("tensor-list"), searchEl = $("search"), metaEl = $("search-meta");
  var inspectUrl = app.getAttribute("data-inspect-url"), renderUrl = app.getAttribute("data-render-url");
  var channelsUrl = app.getAttribute("data-channels-url");

  var catalog;
  try { catalog = JSON.parse($("catalog").textContent); } catch (e) { catalog = { layers: [] }; }
  var layers = catalog.layers || [];
  var presetLayer = app.getAttribute("data-layer");

  var S = MV.state;
  S.model = catalog.model || {}; S.catalog = catalog;

  /* ---- catalog index ------------------------------------------------ */
  var byName = {};      // plain tensors: name -> {li, item}
  var families = [];    // {li, item, re}
  function esc(s) { return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"); }
  layers.forEach(function (L, li) {
    L.items.forEach(function (it) {
      if (it.kind === "family") {
        var parts = it.template.split("{E}");
        families.push({ li: li, item: it, re: new RegExp("^" + esc(parts[0]) + "(\\d+)" + esc(parts.slice(1).join("{E}")) + "$") });
      } else byName[it.name] = { li: li, item: it };
    });
  });
  function famName(it, e) { return it.template.replace("{E}", String(e)); }
  function locate(name) {
    if (byName[name]) return { li: byName[name].li, item: byName[name].item, index: null };
    for (var i = 0; i < families.length; i++) {
      var m = families[i].re.exec(name);
      if (m) return { li: families[i].li, item: families[i].item, index: Number(m[1]) };
    }
    return null;
  }
  function validIndex(it, e) {
    if (it.indices) return it.indices.indexOf(e) >= 0;
    return e >= it.first && e <= it.last;
  }
  function nearestIndex(it, e) {
    if (!it.indices) return Math.max(it.first, Math.min(it.last, e));
    var best = it.indices[0];
    it.indices.forEach(function (x) { if (Math.abs(x - e) < Math.abs(best - e)) best = x; });
    return best;
  }

  /* ---- sidebar ------------------------------------------------------ */
  var GROUPS = [["attention", "Attention"], ["norm", "Norms"], ["router", "Router"], ["shared_expert", "Shared expert"],
                ["experts", "Experts"], ["mlp", "MLP"], ["embedding", "Embedding"], ["output", "Output"], ["other", "Other"]];
  var nLayers = layers.filter(function (l) { return l.layer != null; }).length;
  var openLayer = 0;          // index into layers
  var cur = { li: -1, item: null, index: null };   // current selection
  var query = "";
  var visible = [];           // DOM .item elements in order, for the keyboard

  function shapeStr(it) { return it.shape && it.shape.length ? it.shape.join("×") : "scalar"; }
  function itemEl(it, label, opts) {
    var b = document.createElement("button");
    b.type = "button"; b.className = "item"; b.setAttribute("role", "option"); b.setAttribute("aria-selected", "false");
    var lab = document.createElement("span"); lab.className = "lab";
    if (opts && opts.hl) appendHighlighted(lab, label, opts.hl); else lab.textContent = label;
    var meta = document.createElement("span"); meta.className = "meta";
    meta.textContent = it.kind === "family" ? "×" + it.count : (it.dtype || "");
    b.appendChild(lab); b.appendChild(meta);
    b.title = (it.kind === "family" ? it.template : it.name) + "  " + shapeStr(it) + (it.dtype ? "  " + it.dtype : "");
    return b;
  }
  function appendHighlighted(el, text, q) {
    var i = text.toLowerCase().indexOf(q);
    if (i < 0) { el.textContent = text; return; }
    el.appendChild(document.createTextNode(text.slice(0, i)));
    var m = document.createElement("mark"); m.textContent = text.slice(i, i + q.length); el.appendChild(m);
    el.appendChild(document.createTextNode(text.slice(i + q.length)));
  }

  function isCurrent(li, it) { return cur.item === it; }

  function renderList() {
    listEl.textContent = "";
    visible = [];
    if (query) return renderSearch();
    metaEl.textContent = MV.int(catalog.tensor_count || 0) + " tensors" + (nLayers ? " in " + nLayers + (nLayers === 1 ? " layer" : " layers") : "");
    var frag = document.createDocumentFragment();
    layers.forEach(function (L, li) {
      var h = document.createElement("button");
      h.type = "button"; h.className = "layer-head"; h.setAttribute("aria-expanded", li === openLayer ? "true" : "false");
      var nm = document.createElement("span"); nm.textContent = L.label;
      var n = document.createElement("span"); n.className = "n"; n.textContent = L.items.length + (L.items.length === 1 ? " item" : " items");
      h.appendChild(nm); h.appendChild(n);
      h.addEventListener("click", function () { openLayer = li === openLayer ? -1 : li; renderList(); });
      h.setAttribute("data-li", String(li));
      frag.appendChild(h);
      if (li !== openLayer) return;
      var last = null;
      GROUPS.forEach(function (g) {
        var items = L.items.filter(function (it) { return it.group === g[0]; });
        if (!items.length) return;
        var gh = document.createElement("div"); gh.className = "group-h"; gh.textContent = g[1]; frag.appendChild(gh);
        items.forEach(function (it) { frag.appendChild(listItem(li, it)); last = it; });
      });
      // groups we do not know: still show them
      var known = {}; GROUPS.forEach(function (g) { known[g[0]] = 1; });
      L.items.filter(function (it) { return !known[it.group]; }).forEach(function (it) { frag.appendChild(listItem(li, it)); });
    });
    listEl.appendChild(frag);
    var sel = listEl.querySelector('.item[aria-selected="true"]');
    if (sel) revealInList(sel);
  }

  function listItem(li, it) {
    var wrap = document.createDocumentFragment();
    var b = itemEl(it, it.label);
    if (cur.item === it) b.setAttribute("aria-selected", "true");
    b.addEventListener("click", function () { choose(li, it, null, true); });
    b._li = li; b._it = it;
    visible.push(b);
    wrap.appendChild(b);
    if (it.kind === "family" && cur.item === it) wrap.appendChild(picker(it));
    return wrap;
  }

  function picker(it) {
    var box = document.createElement("div"); box.className = "picker";
    var e = cur.index == null ? it.first : cur.index;
    var lab = document.createElement("div"); lab.className = "muted small";
    lab.textContent = it.count + " experts (" + it.first + "–" + it.last + "). Pick one:";
    var row = document.createElement("div"); row.className = "prow";
    var prev = document.createElement("button"); prev.type = "button"; prev.textContent = "‹"; prev.setAttribute("aria-label", "Previous expert");
    var num = document.createElement("input"); num.type = "number"; num.min = it.first; num.max = it.last; num.value = e; num.setAttribute("aria-label", "Expert number");
    var next = document.createElement("button"); next.type = "button"; next.textContent = "›"; next.setAttribute("aria-label", "Next expert");
    var rng = document.createElement("input"); rng.type = "range"; rng.min = it.first; rng.max = it.last; rng.value = e; rng.setAttribute("aria-label", "Expert slider");
    function go(v) {
      v = nearestIndex(it, Math.round(Number(v)));
      num.value = rng.value = v;
      choose(cur.li, it, v, false);
    }
    function step(d) {
      var v = cur.index == null ? it.first : cur.index;
      if (it.indices) { var k = it.indices.indexOf(v) + d; v = it.indices[Math.max(0, Math.min(it.indices.length - 1, k))]; }
      else v = Math.max(it.first, Math.min(it.last, v + d));
      go(v);
    }
    prev.addEventListener("click", function () { step(-1); });
    next.addEventListener("click", function () { step(1); });
    num.addEventListener("change", function () { go(num.value); });
    num.addEventListener("keydown", function (ev) { ev.stopPropagation(); if (ev.key === "Enter") go(num.value); });
    rng.addEventListener("input", function () { num.value = rng.value; scheduleChoose(Number(rng.value)); });
    var sched = MV.debounce(function (v) { go(v); }, 90);
    function scheduleChoose(v) { sched(v); }
    row.appendChild(prev); row.appendChild(num); row.appendChild(next);
    box.appendChild(lab); box.appendChild(row);
    var r2 = document.createElement("div"); r2.className = "prow"; r2.appendChild(rng); box.appendChild(r2);
    return box;
  }

  /* ---- search -------------------------------------------------------- */
  var MAXRES = 200;
  function search(q) {
    var res = [], total = 0;
    function add(r) { total++; if (res.length < MAXRES) res.push(r); }
    var nums = (q.match(/\d+/g) || []).slice(0, 6).map(Number);
    layers.forEach(function (L, li) {
      L.items.forEach(function (it) {
        if (it.kind === "tensor") {
          var n = it.name.toLowerCase();
          if (n.indexOf(q) >= 0) add({ li: li, it: it, index: null, text: it.name });
          else if (it.label.toLowerCase().indexOf(q) >= 0) add({ li: li, it: it, index: null, text: it.label });
          return;
        }
        var tpl = it.template.toLowerCase();
        if (tpl.indexOf(q) >= 0) { add({ li: li, it: it, index: null, text: it.template }); return; }
        if (it.label.toLowerCase().indexOf(q) >= 0) { add({ li: li, it: it, index: null, text: it.label }); return; }
        // a specific expert, e.g. "layers.37.mlp.experts.12.down"
        for (var k = 0; k < nums.length; k++) {
          if (validIndex(it, nums[k]) && famName(it, nums[k]).toLowerCase().indexOf(q) >= 0) {
            add({ li: li, it: it, index: nums[k], text: famName(it, nums[k]) });
            break;
          }
        }
      });
    });
    return { res: res, total: total };
  }

  function renderSearch() {
    var r = search(query), res = r.res, total = r.total;
    metaEl.textContent = total === 0 ? "No tensors match “" + query + "”." :
      (total > MAXRES ? "Showing " + MAXRES + " of " + MV.int(total) + " matches. Keep typing to narrow." : total + (total === 1 ? " match" : " matches"));
    var frag = document.createDocumentFragment();
    res.forEach(function (x) {
      var L = layers[x.li];
      var b = itemEl(x.it, x.text, { hl: query });
      var tag = document.createElement("span"); tag.className = "meta"; tag.textContent = L.label;
      b.appendChild(tag);
      b.children[1].textContent = x.it.kind === "family" && x.index == null ? "×" + x.it.count : (x.it.dtype || "");
      if (x.index != null ? (cur.item === x.it && cur.index === x.index) : cur.item === x.it) b.setAttribute("aria-selected", "true");
      b.addEventListener("click", function () { choose(x.li, x.it, x.index, true, true); });
      b._li = x.li; b._it = x.it; b._idx = x.index;
      visible.push(b);
      frag.appendChild(b);
    });
    listEl.appendChild(frag);
  }

  searchEl.addEventListener("input", MV.debounce(function () {
    query = searchEl.value.trim().toLowerCase();
    renderList();
  }, 80));
  searchEl.addEventListener("keydown", function (ev) {
    if (ev.key === "Escape") { searchEl.value = ""; query = ""; renderList(); searchEl.blur(); }
    else if (ev.key === "ArrowDown" && visible.length) { ev.preventDefault(); visible[0].focus({ preventScroll: true }); visible[0].click(); }
    else if (ev.key === "Enter" && visible.length) visible[0].click();
  });

  /* ---- selection ----------------------------------------------------- */
  var loadTimer = null;
  function choose(li, it, index, relist, fromSearch) {
    cur.li = li; cur.item = it;
    cur.index = it.kind === "family" ? (index == null ? (cur.index != null && validIndex(it, cur.index) ? cur.index : it.first) : index) : null;
    openLayer = li;
    var name = it.kind === "family" ? famName(it, cur.index) : it.name;
    if (relist) {
      if (fromSearch) { visible.forEach(function (b) { b.setAttribute("aria-selected", b._it === it && (b._idx == null || b._idx === cur.index) ? "true" : "false"); }); }
      else renderList();
    } else {
      visible.forEach(function (b) { b.setAttribute("aria-selected", b._it === it ? "true" : "false"); });
    }
    clearTimeout(loadTimer);
    loadTimer = setTimeout(function () { load(name); }, 60);
    S.tensor = name;
    S.hl = null;
    $("tensor-name").textContent = name; $("tensor-name").title = name;
    try { var u = new URL(location.href); u.searchParams.set("tensor", name); history.replaceState(null, "", u.pathname + u.search + u.hash); } catch (e) { /* ignore */ }
    MV.emit("selecting", name);
  }
  MV.select = function (name) {
    var loc = locate(name);
    if (!loc) return false;
    if (query) { searchEl.value = ""; query = ""; }
    choose(loc.li, loc.item, loc.index, true);
    return true;
  };

  var ticket = 0;
  function decode(d) {
    var g = d.grid;
    if (g) { g.meanA = MV.b64f32(g.mean); g.rmsA = MV.b64f32(g.rms); g.maxabsA = MV.b64f32(g.maxabs); }
    if (typeof d.values === "string") d.valuesA = MV.b64f32(d.values);
    ["row_profile", "col_profile"].forEach(function (k) {
      var p = d[k]; if (p) { p.rmsA = MV.b64f32(p.rms); p.maxabsA = MV.b64f32(p.maxabs); }
    });
    return d;
  }
  function load(name) {
    var t = ++ticket;
    S.data = null; S.error = null;
    MV.emit("loading", name);
    var ctl = ("AbortController" in window) ? new AbortController() : null;
    if (load.ctl) load.ctl.abort();
    load.ctl = ctl;
    fetch(inspectUrl + "?tensor=" + encodeURIComponent(name), ctl ? { signal: ctl.signal } : undefined).then(function (r) {
      return r.json().catch(function () { return {}; }).then(function (j) {
        if (!r.ok) throw new Error((j && (j.error || j.detail)) || ("HTTP " + r.status));
        return j;
      });
    }).then(function (d) {
      if (t !== ticket) return;
      // The API sends ranges as [lo, hi) like Python; the viewer works with inclusive ends.
      (d.patterns || []).forEach(function (p) {
        if (p.ranges) p.ranges = p.ranges.map(function (r) { return [r[0], Math.max(r[0], r[1] - 1)]; });
      });
      S.data = decode(d);
      MV.emit("data", S.data);
    }).catch(function (e) {
      if (t !== ticket || (e && e.name === "AbortError")) return;
      S.error = String(e && e.message || e);
      MV.emit("error", S.error);
    });
  }

  /* ---- tabs and controls --------------------------------------------- */
  function setTab(t) {
    S.tab = t;
    ["heat", "3d", "raw"].forEach(function (k) {
      $("view-" + k).hidden = k !== t;
      $("tab-" + k).setAttribute("aria-selected", k === t ? "true" : "false");
    });
    if (t === "raw") updateRaw();
    MV.emit("tab", t);
  }
  function updateRaw() {
    if (S.tab !== "raw" || !S.tensor) return;
    var img = $("raw-img"), src = renderUrl + encodeURIComponent(S.tensor);
    if (img.getAttribute("src") !== src) img.setAttribute("src", src);
  }
  MV.on("selecting", updateRaw);
  Array.prototype.forEach.call(document.querySelectorAll(".tabs [data-tab]"), function (b) {
    b.addEventListener("click", function () { setTab(b.getAttribute("data-tab")); });
  });
  var COLOR_KEY = "mv.colorBy";
  try {
    var saved = window.localStorage.getItem(COLOR_KEY);
    if (saved === "mean" || saved === "rms" || saved === "maxabs") S.colorBy = saved;
  } catch (e) { /* storage blocked: keep the default */ }
  $("color-by").value = S.colorBy;
  $("color-by").addEventListener("change", function () {
    S.colorBy = this.value;
    try { window.localStorage.setItem(COLOR_KEY, S.colorBy); } catch (e) { /* ignore */ }
    MV.emit("color");
  });
  $("compress").addEventListener("change", function () { S.compress = this.checked; MV.emit("color"); });

  /* ---- keyboard ------------------------------------------------------ */
  function typing(t) { return t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.tagName === "SELECT" || t.isContentEditable); }
  function sameKind(L, it, idx) {
    var f = L.items.filter(function (x) { return x.label === it.label; })[0];
    return f || null;
  }
  function stepLayer(d) {
    if (query || cur.li < 0) return;
    var n = cur.li;
    do { n += d; } while (n >= 0 && n < layers.length && layers[n].layer == null);
    if (n < 0 || n >= layers.length) return;
    var L = layers[n], it = sameKind(L, cur.item, cur.index) || L.items[0];
    if (!it) return;
    choose(n, it, cur.index, true);
  }
  document.addEventListener("keydown", function (ev) {
    if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
    var t = ev.target;
    if (ev.key === "/" && !typing(t)) { ev.preventDefault(); searchEl.focus(); searchEl.select(); return; }
    if (typing(t)) return;
    if (ev.key === "[") { stepLayer(-1); ev.preventDefault(); }
    else if (ev.key === "]") { stepLayer(1); ev.preventDefault(); }
    else if ((ev.key === "ArrowDown" || ev.key === "ArrowUp") && (listEl.contains(t) || t === document.body)) {
      var i = -1, k;
      for (k = 0; k < visible.length; k++) { if (visible[k].getAttribute("aria-selected") === "true") i = k; }
      i = Math.max(0, Math.min(visible.length - 1, i + (ev.key === "ArrowDown" ? 1 : -1)));
      if (visible[i]) { ev.preventDefault(); visible[i].click(); if (visible[i]) visible[i].focus({ preventScroll: true }); }
    }
  });

  /* ---- channel scan (model-wide outliers) ---------------------------- */
  var pollTimer = null;
  function chSet(st, extra) {
    var c = S.channels; c.state = st;
    if (extra) for (var k in extra) c[k] = extra[k];
    MV.emit("channels", c);
  }
  function fetchChannels() {
    fetch(channelsUrl).then(function (r) {
      if (r.status === 404) { chSet("none"); return null; }
      if (r.status === 202) {
        return r.json().then(function (j) { chSet("computing", { progress: j && j.progress || 0 }); poll(); });
      }
      if (!r.ok) { chSet("error"); return null; }
      return r.json().then(function (j) { chSet("ready", { data: j }); });
    }).catch(function () { chSet("error"); });
  }
  function poll() {
    clearTimeout(pollTimer);
    pollTimer = setTimeout(function () {
      fetch(channelsUrl + "/status").then(function (r) {
        if (!r.ok) { chSet("error"); return null; }
        return r.json();
      }).then(function (j) {
        if (!j) return;
        if (j.state === "ready" || j.state === "done") fetchChannels();
        else if (j.state === "error" || j.state === "failed") chSet("error");
        else { chSet("computing", { progress: j.progress || 0 }); poll(); }
      }).catch(function () { chSet("error"); });
    }, 3000);
  }

  /* ---- start ---------------------------------------------------------- */
  function firstItem() {
    var order = ["attention", "mlp", "router", "experts", "norm"];
    for (var li = 0; li < layers.length; li++) {
      if (layers[li].layer == null && layers.length > 1) continue;
      for (var o = 0; o < order.length; o++) {
        var f = layers[li].items.filter(function (it) { return it.group === order[o]; })[0];
        if (f) return { li: li, item: f };
      }
      if (layers[li].items.length) return { li: li, item: layers[li].items[0] };
    }
    return layers.length && layers[0].items.length ? { li: 0, item: layers[0].items[0] } : null;
  }
  var want = null;
  try { want = new URL(location.href).searchParams.get("tensor"); } catch (e) { /* ignore */ }
  var start = want && locate(want);
  if (start) {
    openLayer = start.li;
    S.tensor = want;
    renderList();
    choose(start.li, start.item, start.index, true);
  } else {
    var f = firstItem();
    if (presetLayer !== "") for (var i = 0; i < layers.length; i++) if (String(layers[i].layer) === presetLayer) openLayer = i;
    if (f) { if (presetLayer === "") openLayer = f.li; renderList(); choose(presetLayer !== "" ? openLayer : f.li, presetLayer !== "" ? (layers[openLayer].items[0] || f.item) : f.item, null, true); }
    else renderList();
  }
  fetchChannels();
})();
