(function () {
  "use strict";
  var status = document.getElementById("stats-status");
  function say(t) { if (status) status.textContent = t; }
  function fmt(x) {
    return typeof x === "number" && isFinite(x) ? String(Number(x.toPrecision(6))) : "n/a";
  }

  // Statistics: one request after the page has loaded.
  var m = location.pathname.match(/^\/view\/([^\/]+)$/);
  if (m) {
    fetch("/api/models/" + m[1] + "/tensors").then(function (r) {
      if (!r.ok) throw new Error("HTTP " + r.status);
      return r.json();
    }).then(function (rows) {
      var by = {};
      rows.forEach(function (r) { by[r.name] = r; });
      Array.prototype.forEach.call(document.querySelectorAll("table[data-stats-for]"), function (sec) {
        var r = by[sec.getAttribute("data-stats-for")];
        Array.prototype.forEach.call(sec.querySelectorAll("td[data-stat]"), function (td) {
          td.textContent = r ? fmt(r[td.getAttribute("data-stat")]) : "n/a";
        });
      });
      say("");
    }).catch(function (e) { say("Could not load statistics (" + e.message + ")."); });
  }

  // Renders: only for an opened layer group, at most two requests at a time.
  var queue = [], active = 0;
  function pump() {
    while (active < 2 && queue.length) {
      var img = queue.shift();
      if (img.getAttribute("src")) continue;
      active++;
      var done = function () { active--; pump(); };
      img.addEventListener("load", done, { once: true });
      img.addEventListener("error", done, { once: true });
      img.src = img.getAttribute("data-src");
    }
  }
  Array.prototype.forEach.call(document.querySelectorAll("details.layer-group"), function (d) {
    d.addEventListener("toggle", function () {
      if (!d.open) return;
      Array.prototype.forEach.call(d.querySelectorAll("img[data-src]"), function (img) {
        if (!img.getAttribute("src")) queue.push(img);
      });
      pump();
    });
  });
})();
