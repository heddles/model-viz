/* Index page: fill each model card with the facts from its catalog, lazily and one at a time. */
(function () {
  "use strict";
  var cards = Array.prototype.slice.call(document.querySelectorAll(".model-card[data-model-id]"));
  if (!cards.length || !window.fetch) return;
  function fill(card) {
    var id = card.getAttribute("data-model-id");
    return fetch("/api/models/" + encodeURIComponent(id) + "/catalog").then(function (r) {
      if (!r.ok) return null;
      return r.json();
    }).then(function (c) {
      var d = c && c.model && c.model.describe;
      if (!d) return;
      var chips = card.querySelector(".chips");
      if (!chips) { chips = document.createElement("div"); chips.className = "chips"; card.appendChild(chips); }
      (d.facts || []).slice(0, 5).forEach(function (f) {
        if (!Array.isArray(f) || f.length !== 2) return;
        var s = document.createElement("span"); s.className = "chip";
        var k = document.createElement("span"); k.className = "k"; k.textContent = String(f[0]);
        s.appendChild(k); s.appendChild(document.createTextNode(" " + String(f[1])));
        chips.appendChild(s);
      });
      if (d.what) { var p = document.createElement("p"); p.className = "model-facts muted"; p.textContent = String(d.what); card.appendChild(p); }
    }).catch(function () { /* facts are optional */ });
  }
  var i = 0;
  function next() { if (i < cards.length) fill(cards[i++]).then(next); }
  next(); next();
})();
