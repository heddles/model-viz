/* Model switchers: a select on a model page opens another hosted model; the pickers on /compare reload with
   the chosen pair, and the swap button exchanges A and B. Without JavaScript the index page and the
   /compare form still work. */
(function () {
  "use strict";
  var one = document.querySelector("select.model-switch[data-switch=model]");
  if (one) one.addEventListener("change", function () {
    if (!one.value) return;
    var t = new URLSearchParams(window.location.search).get("tensor");   // keep looking at the same tensor
    window.location.href = "/view/" + encodeURIComponent(one.value) + (t ? "?tensor=" + encodeURIComponent(t) + "#scope-tensor" : "");
  });
  var form = document.getElementById("compare-pick");
  if (!form) return;
  var a = form.querySelector("select[name=a]"), b = form.querySelector("select[name=b]");
  function go() { window.location.href = "/compare?a=" + encodeURIComponent(a.value) + "&b=" + encodeURIComponent(b.value); }
  a.addEventListener("change", go);
  b.addEventListener("change", go);
  var swap = document.getElementById("compare-swap");
  if (swap) swap.addEventListener("click", function () { var t = a.value; a.value = b.value; b.value = t; go(); });
})();
