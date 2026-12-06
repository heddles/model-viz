# Interface design

model-viz is meant to feel like a calm lab instrument: the plots are the hero, numbers are the voice, words wait behind a `?`
or a closed drawer. Rules the code follows (tested in `tests/test_ui_design.py`):

* **Tokens** (`static/design.css`): ink `#0c1015` page, surface `#131922` panels and chart wells, line `#212a36` hairlines
  (rare), text `#e8edf2` and muted `#8a96a6`, one accent teal `#58d0c8`. Verdict colours (ok, caution, risk) appear only as small
  status dots. The terrain keeps its own purple: that is data, not chrome.
* **Type**: Hanken Grotesk (SIL OFL, self-hosted in `static/fonts/`, Latin subset; its digits are fixed width, so numbers align).
  Body 15px, small 13px, section title 17px, page title 26px, metrics 32px. Sentence case everywhere: no letter-spaced eyebrows.
* **Space**: an 8px base; 16/24/32px between groups; prose never wider than 74ch and only inside drawers.
* **One job per element**: a chart is a title, a `?`, one line and the picture. A KPI tile is a status dot, a label, a number and
  two to four words. Explanations live in popovers (`ui.js`) and `<details>` drawers, closed by default. The one caveat ("estimated
  from the weights alone; large is not the same as important") is stated once per view, not on every card.
* **Two views, one at a time** (`scope.js`): `Whole model` and `Layer inspector`, both always in the page. `?layer=`, `?tensor=` and
  `#scope-tensor` open the inspector.
* **Accessibility and polish**: visible `:focus-visible` outlines, `font-variant-numeric: tabular-nums`, `prefers-reduced-motion`
  honoured, no `transition: all`, nothing overflows at 420px, popovers close on Escape or an outside click.

Sources applied: Anthropic's `frontend-design` skill (plan first from a compact token system, commit to one direction, avoid
generic defaults) and Vercel's Web Interface Guidelines (`web-design-guidelines`). Neither could be read verbatim from the build
sandbox, so these follow their published rules as summarised by search.
