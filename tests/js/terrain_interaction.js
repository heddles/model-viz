const fs = require("fs");
function El(tag) { const e = { tag, children: [], attrs: {}, style: {}, listeners: {}, hidden: false, textContent: "", className: "", id: "",
  appendChild(c) { c.parentNode = e; e.children.push(c); return c; },
  setAttribute(k, v) { e.attrs[k] = v; }, getAttribute(k) { return e.attrs[k] === undefined ? null : e.attrs[k]; }, hasAttribute(k) { return k in e.attrs; },
  addEventListener(t, f) { (e.listeners[t] = e.listeners[t] || []).push(f); },
  dispatchEvent() {}, querySelector(sel) { return null; }, offsetWidth: 100, offsetHeight: 40,
  getBoundingClientRect() { return { left: 10, top: 10, width: 720, height: 480 }; },
  setPointerCapture() {}, tabIndex: -1 }; return e; }
const fire = (e, t, ev) => (e.listeners[t] || []).forEach(f => f(Object.assign({ preventDefault() {} }, ev)));
const gl = new Proxy({}, { get: (t, k) => k === "getProgramParameter" ? () => true : (typeof k === "string" && k === k.toUpperCase() ? 1 : () => 1) });
const fig = El("figure"), canvas = El("canvas"), status = El("span");
fig.querySelector = (s) => (s === ".terrain-status" ? status : null);
fig.appendChild(canvas); canvas.id = "t1";
canvas.width = 720; canvas.height = 480; canvas.getContext = () => gl;
canvas.attrs = { "data-terrain-url": "/api/models/m/terrain", "data-model": "m", "data-status-url": "/s" };
const L = 4, B = 8, heights = []; for (let i = 0; i < L; i++) { heights.push([]); for (let j = 0; j < B; j++) heights[i].push(-1.7 + 0.01 * i + 0.02 * j); }
const calls = [];
global.fetch = (u) => { calls.push(u); if (/status/.test(u)) return Promise.resolve({ ok: true, json: () => Promise.resolve({ state: "ready" }) });
  if (/cell/.test(u)) return Promise.resolve({ ok: true, json: () => Promise.resolve({ layer: 1, channels: [0, 4], tensors: [{ name: "blk.1.attn_o", role: "attn_o", share: 0.62 }] }) });
  return Promise.resolve({ ok: true, json: () => Promise.resolve({ layers: [0, 1, 2, 3], bins: B, hidden: 32, heights, norms: null }) }); };
global.document = { querySelectorAll: (s) => (s === "canvas.terrain-gl" ? [canvas] : []), getElementById: () => null, createElement: El, addEventListener() {} };
global.window = { location: {} }; global.requestAnimationFrame = (f) => f();
global.Event = function () {};
eval(fs.readFileSync(process.argv[2], "utf8"));
const tick = (ms) => new Promise(r => setTimeout(r, ms));
let fails = 0; const ok = (c, m) => { if (!c) { fails++; console.log("FAIL", m); } else console.log("ok  ", m); };
(async () => {
  await tick(50);
  const S = canvas.mvScene; ok(!!S, "scene created");
  const tip = fig.children.find(c => c.className === "terrain-tip"); ok(!!tip && tip.hidden, "tooltip exists, hidden");
  ok(canvas.tabIndex === 0, "canvas focusable");
  const c0 = S.project(1, 3); ok(c0 && isFinite(c0[0]), "project works");
  // mouse hover
  fire(canvas, "pointermove", { pointerType: "mouse", buttons: 0, clientX: c0[0], clientY: c0[1] });
  await tick(80);
  ok(!tip.hidden, "tooltip shown on hover");
  console.log("   tip:", tip.children.map(c => c.textContent).join(" | "));
  ok(/times this model/.test(tip.children[1].textContent), "tooltip has x times median");
  ok(/attn_o/.test(tip.children[2].textContent), "tooltip has contributor");
  ok(/layer 1, ch 0-4/.test(status.textContent), "status line text kept: " + status.textContent);
  fire(canvas, "pointerleave", { pointerType: "mouse" }); ok(tip.hidden, "hidden on leave");
  // keyboard
  fire(canvas, "keydown", { key: "ArrowRight" }); await tick(20);
  ok(!tip.hidden && /Layer 1, channels 12/.test(tip.children[0].textContent), "first key starts mid-terrain: " + tip.children[0].textContent);
  fire(canvas, "keydown", { key: "ArrowUp" }); ok(/Layer 2/.test(tip.children[0].textContent), "up = next layer");
  for (let k = 0; k < 9; k++) fire(canvas, "keydown", { key: "ArrowUp" }); ok(/Layer 3/.test(tip.children[0].textContent), "clamped at last layer");
  fire(canvas, "keydown", { key: "Home" }); ok(/channels 0/.test(tip.children[0].textContent), "Home -> first bin");
  fire(canvas, "pointerleave", { pointerType: "mouse" }); ok(!tip.hidden, "keyboard selection survives pointer leave");
  fire(canvas, "keydown", { key: "Enter" }); ok(/layer=3/.test(window.location.href || ""), "Enter opens layer: " + window.location.href);
  fire(canvas, "keydown", { key: "Escape" }); ok(tip.hidden && S.nc === 0, "Escape clears tooltip and cursor");
  // pinch
  const d0 = S.dist;
  fire(canvas, "pointerdown", { pointerId: 1, pointerType: "touch", clientX: 100, clientY: 100 });
  fire(canvas, "pointerdown", { pointerId: 2, pointerType: "touch", clientX: 200, clientY: 100 });
  fire(canvas, "pointermove", { pointerId: 2, pointerType: "touch", clientX: 300, clientY: 100 });
  ok(S.dist < d0, "pinch out zooms in: " + d0 + " -> " + S.dist);
  const yaw = S.yaw;
  fire(canvas, "pointerup", { pointerId: 2, pointerType: "touch", type: "pointerup", clientX: 300, clientY: 100 });
  fire(canvas, "pointerup", { pointerId: 1, pointerType: "touch", type: "pointerup", clientX: 100, clientY: 100 });
  ok(tip.hidden, "pinch is not a tap");
  // touch drag rotates
  fire(canvas, "pointerdown", { pointerId: 3, pointerType: "touch", clientX: 100, clientY: 100 });
  fire(canvas, "pointermove", { pointerId: 3, pointerType: "touch", clientX: 140, clientY: 100 });
  fire(canvas, "pointerup", { pointerId: 3, pointerType: "touch", type: "pointerup", clientX: 140, clientY: 100 });
  ok(S.yaw > yaw, "touch drag rotates"); ok(tip.hidden, "drag is not a tap");
  // tap inspects, second tap opens
  const c1 = S.project(2, 4); window.location.href = "";
  const tap = () => { fire(canvas, "pointerdown", { pointerId: 4, pointerType: "touch", clientX: c1[0], clientY: c1[1] });
    fire(canvas, "pointerup", { pointerId: 4, pointerType: "touch", type: "pointerup", clientX: c1[0], clientY: c1[1] });
    fire(canvas, "click", { clientX: c1[0], clientY: c1[1] }); };
  tap(); ok(!tip.hidden && !window.location.href, "tap inspects, does not navigate");
  tap(); ok(/layer=2/.test(window.location.href), "second tap opens layer: " + window.location.href);
  // mouse click still opens
  window.location.href = ""; fire(canvas, "pointerdown", { pointerId: 9, pointerType: "mouse", clientX: c1[0], clientY: c1[1] });
  fire(canvas, "pointerup", { pointerId: 9, pointerType: "mouse", type: "pointerup", clientX: c1[0], clientY: c1[1] });
  fire(canvas, "click", { clientX: c1[0], clientY: c1[1] }); ok(/layer=2/.test(window.location.href), "mouse click opens layer");
  console.log(fails ? "FAILED " + fails : "ALL OK"); process.exit(fails ? 1 : 0);
})();
