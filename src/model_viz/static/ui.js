/* Info popovers: a small "?" button opens a short explanation next to it, closed by default. Escape or a click elsewhere
   closes it; only one is open at a time. Everything that explains a chart or a number lives behind one of these. */
(function () {
  "use strict";
  function pop(btn) { return document.getElementById(btn.getAttribute("aria-controls")); }
  function closeAll(except) {
    Array.prototype.forEach.call(document.querySelectorAll(".info[aria-expanded=true]"), function (b) {
      if (b === except) return;
      b.setAttribute("aria-expanded", "false");
      var p = pop(b); if (p) p.hidden = true;
    });
  }
  document.addEventListener("click", function (ev) {
    var t = ev.target, b = t.closest && t.closest(".info");
    if (!b) { if (!(t.closest && t.closest(".info-pop"))) closeAll(null); return; }
    ev.preventDefault();
    var p = pop(b);
    if (!p) return;
    var open = b.getAttribute("aria-expanded") === "true";
    closeAll(open ? null : b);
    b.setAttribute("aria-expanded", open ? "false" : "true");
    p.hidden = open;
    if (!open) {   // keep it on screen: flip to the left edge of its button when it would run off the right side
      p.classList.remove("flip");
      if (p.getBoundingClientRect().right > window.innerWidth - 8) p.classList.add("flip");
    }
  });
  document.addEventListener("keydown", function (ev) {
    if (ev.key !== "Escape") return;
    var o = document.querySelector(".info[aria-expanded=true]");
    if (o) { closeAll(null); o.focus(); }
  });
})();
