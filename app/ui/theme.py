"""
CrediScore AI — Visual theme: global CSS and small HTML components
(cards, score gauge, step progress, explanation cards).

Colors: blue accent for the product, and the reserved status colors
(green / amber / red) for risk. A status color always comes with a text
label or an icon, so it never carries meaning alone.
"""

from __future__ import annotations

import html

import streamlit as st

from src.risk_scoring import SCORE_MIN, SCORE_MAX, SCORE_SPAN, NEAR_PRIME_MIN, PRIME_MIN

BLUE = "#338ced"
GOOD = "#0aac23"
WARNING = "#fbb315"
CRITICAL = "#dc3c3d"
MUTED = "#9aa8bd"
TEXT = "#e6edf7"
SURFACE = "#111a2e"

# Categorical slots for the three models (validated against the #111a2e surface).
MODEL_COLORS = {
    "Logistic Regression": "#338ced",
    "Random Forest": "#e76624",
    "Decision Tree": "#00a888",
}

CATEGORY_COLORS = {
    "Low Risk (Prime)": GOOD,
    "Medium Risk (Near-Prime)": WARNING,
    "High Risk (Sub-Prime)": CRITICAL,
}

ICONS = {
    "form": '<path d="M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h2"/><rect x="8" y="2" width="8" height="4" rx="1"/>',
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="M9 12l2 2 4-4"/>',
    "cpu": '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/>',
    "gauge": '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
    "search": '<circle cx="11" cy="11" r="8"/><path d="M21 21l-4.35-4.35"/>',
    "file": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6M16 13H8M16 17H8M10 9H8"/>',
}

CSS = """
<style>
:root {
  --cs-surface: #111a2e;
  --cs-surface-2: #16223b;
  --cs-border: rgba(255,255,255,0.08);
  --cs-text: #e6edf7;
  --cs-muted: #9aa8bd;
  --cs-blue: #338ced;
  --cs-good: #0aac23;
  --cs-warn: #fbb315;
  --cs-crit: #dc3c3d;
}
.block-container { padding-top: 2.2rem; max-width: 1180px; }
h1, h2, h3 { letter-spacing: -0.01em; }
.cs-hero { padding: 2.2rem 2rem; border-radius: 18px; border: 1px solid var(--cs-border);
  background: radial-gradient(1200px 300px at 0% 0%, rgba(51,140,237,0.20), transparent 60%), var(--cs-surface);
  margin-bottom: 1.2rem; }
.cs-hero h1 { font-size: 2.4rem; margin: 0 0 .35rem 0; padding: 0; }
.cs-hero .cs-sub { color: var(--cs-blue); font-weight: 600; font-size: 1.08rem; margin-bottom: .6rem; }
.cs-hero p { color: var(--cs-muted); font-size: 1.02rem; max-width: 760px; margin: 0; }
.cs-card { background: var(--cs-surface); border: 1px solid var(--cs-border); border-radius: 14px;
  padding: 1.1rem 1.2rem; height: 100%; }
.cs-card h4 { margin: 0 0 .35rem 0; font-size: 1.02rem; padding: 0; }
.cs-card p { color: var(--cs-muted); margin: 0; font-size: .93rem; line-height: 1.5; }
.cs-eyebrow { color: var(--cs-muted); font-size: .78rem; text-transform: uppercase; letter-spacing: .06em; margin-bottom: .25rem; }
.cs-flow { display: grid; grid-template-columns: repeat(6, 1fr); gap: .6rem; margin: .4rem 0 1rem 0; }
@media (max-width: 900px) { .cs-flow { grid-template-columns: repeat(2, 1fr); } }
.cs-flow-step { position: relative; background: var(--cs-surface); border: 1px solid var(--cs-border);
  border-radius: 14px; padding: 1rem .85rem; }
.cs-flow-step .cs-ico { width: 38px; height: 38px; border-radius: 10px; background: rgba(51,140,237,0.14);
  display: flex; align-items: center; justify-content: center; margin-bottom: .6rem; }
.cs-flow-step .cs-ico svg { width: 20px; height: 20px; stroke: var(--cs-blue); fill: none; stroke-width: 2;
  stroke-linecap: round; stroke-linejoin: round; }
.cs-flow-step .cs-num { color: var(--cs-muted); font-size: .75rem; font-weight: 600; }
.cs-flow-step .cs-t { font-weight: 600; font-size: .92rem; margin: .1rem 0 .25rem 0; color: var(--cs-text); }
.cs-flow-step .cs-d { color: var(--cs-muted); font-size: .8rem; line-height: 1.4; }
@media (min-width: 901px) {
  .cs-flow-step:not(:last-child)::after { content: ""; position: absolute; right: -0.6rem; top: 2.1rem;
    width: .6rem; height: 2px; background: rgba(51,140,237,0.5); }
}
.cs-steps { display: flex; gap: .5rem; margin: .2rem 0 1.2rem 0; flex-wrap: wrap; }
.cs-step { flex: 1 1 140px; display: flex; align-items: center; gap: .55rem; padding: .55rem .75rem;
  border-radius: 12px; border: 1px solid var(--cs-border); background: var(--cs-surface); color: var(--cs-muted);
  font-size: .88rem; }
.cs-step .cs-dot { width: 24px; height: 24px; border-radius: 50%; display: flex; align-items: center;
  justify-content: center; font-size: .78rem; font-weight: 700; border: 1.5px solid var(--cs-muted); flex: none; }
.cs-step.active { border-color: var(--cs-blue); color: var(--cs-text); background: rgba(51,140,237,0.10); }
.cs-step.active .cs-dot { background: var(--cs-blue); border-color: var(--cs-blue); color: #fff; }
.cs-step.done { color: var(--cs-text); }
.cs-step.done .cs-dot { border-color: var(--cs-blue); color: var(--cs-blue); }
.cs-score { font-size: 3rem; font-weight: 700; line-height: 1; color: var(--cs-text); }
.cs-score span { font-size: 1.1rem; color: var(--cs-muted); font-weight: 500; }
.cs-badge { display: inline-flex; align-items: center; gap: .4rem; padding: .25rem .7rem; border-radius: 999px;
  font-weight: 600; font-size: .88rem; border: 1px solid currentColor; }
.cs-badge i { width: 9px; height: 9px; border-radius: 50%; display: inline-block; background: currentColor; }
.cs-gauge { margin: 1rem 0 .3rem 0; }
.cs-gauge-track { position: relative; height: 14px; border-radius: 999px; display: flex; overflow: visible; gap: 2px; }
.cs-gauge-track .z { height: 100%; }
.cs-gauge-track .z:first-child { border-radius: 999px 0 0 999px; }
.cs-gauge-track .z:last-child { border-radius: 0 999px 999px 0; }
.cs-gauge-marker { position: absolute; top: -7px; width: 4px; height: 28px; background: var(--cs-text);
  border-radius: 2px; box-shadow: 0 0 0 2px var(--cs-surface); transform: translateX(-2px); }
.cs-gauge-labels { position: relative; height: 1.2rem; margin-top: .45rem; font-size: .75rem; color: var(--cs-muted); }
.cs-gauge-labels span { position: absolute; transform: translateX(-50%); }
.cs-gauge-labels span:first-child { transform: none; }
.cs-gauge-labels span:last-child { transform: translateX(-100%); }
.cs-gauge-bands { display: flex; gap: 2px; font-size: .78rem; color: var(--cs-muted); margin-top: .2rem; }
.cs-gauge-bands div { text-align: center; }
.cs-kv { display: grid; grid-template-columns: repeat(4, 1fr); gap: .6rem; margin-top: 1rem; }
@media (max-width: 760px) { .cs-kv { grid-template-columns: repeat(2, 1fr); } }
.cs-kv > div { background: var(--cs-surface-2); border-radius: 12px; padding: .7rem .85rem; }
.cs-kv .k { color: var(--cs-muted); font-size: .76rem; text-transform: uppercase; letter-spacing: .05em; }
.cs-kv .v { color: var(--cs-text); font-weight: 600; font-size: 1.02rem; margin-top: .15rem; }
.cs-factor { background: var(--cs-surface); border: 1px solid var(--cs-border); border-left: 4px solid var(--c);
  border-radius: 12px; padding: .8rem 1rem; margin-bottom: .6rem; }
.cs-factor .top { display: flex; justify-content: space-between; gap: .6rem; align-items: baseline; }
.cs-factor .t { font-weight: 600; color: var(--cs-text); font-size: .96rem; }
.cs-factor .dir { color: var(--c); font-size: .8rem; font-weight: 600; white-space: nowrap; }
.cs-factor .d { color: var(--cs-muted); font-size: .86rem; margin: .3rem 0 .5rem 0; line-height: 1.45; }
.cs-factor .bar { height: 6px; border-radius: 999px; background: var(--cs-surface-2); overflow: hidden; }
.cs-factor .bar div { height: 100%; background: var(--c); border-radius: 999px; }
.cs-factor .s { color: var(--cs-muted); font-size: .75rem; margin-top: .3rem; }
.cs-note { border: 1px solid var(--cs-border); background: rgba(51,140,237,0.07); border-radius: 12px;
  padding: .8rem 1rem; color: var(--cs-muted); font-size: .88rem; line-height: 1.5; }
.cs-note b { color: var(--cs-text); }
.cs-hist { background: var(--cs-surface); border: 1px solid var(--cs-border); border-radius: 14px; padding: .9rem 1rem; }
.cs-hist .h { display: flex; justify-content: space-between; align-items: center; margin-bottom: .45rem; }
.cs-hist .id { font-weight: 700; color: var(--cs-text); }
.cs-hist .date { color: var(--cs-muted); font-size: .8rem; }
.cs-hist .row { display: flex; justify-content: space-between; font-size: .86rem; padding: .12rem 0; }
.cs-hist .row span:first-child { color: var(--cs-muted); }
div[data-testid="stExpander"] details { border-radius: 12px; }
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def esc(text) -> str:
    return html.escape(str(text))


def md(html_str: str) -> None:
    st.markdown(html_str, unsafe_allow_html=True)


def icon(name: str) -> str:
    return f'<svg viewBox="0 0 24 24">{ICONS[name]}</svg>'


def hero(title: str, subtitle: str, body: str) -> None:
    md(f'<div class="cs-hero"><h1>{esc(title)}</h1><div class="cs-sub">{esc(subtitle)}</div>'
       f'<p>{esc(body)}</p></div>')


def card(title: str, body: str, eyebrow: str | None = None) -> None:
    eb = f'<div class="cs-eyebrow">{esc(eyebrow)}</div>' if eyebrow else ""
    md(f'<div class="cs-card">{eb}<h4>{esc(title)}</h4><p>{esc(body)}</p></div>')


def note(html_body: str) -> None:
    """A soft info box. `html_body` must already be escaped/trusted."""
    md(f'<div class="cs-note">{html_body}</div>')


def workflow(steps: list[tuple[str, str, str]]) -> None:
    """steps: (icon_name, title, description)"""
    parts = []
    for i, (ico, title, desc) in enumerate(steps, start=1):
        parts.append(
            f'<div class="cs-flow-step"><div class="cs-ico">{icon(ico)}</div>'
            f'<div class="cs-num">STEP {i}</div><div class="cs-t">{esc(title)}</div>'
            f'<div class="cs-d">{esc(desc)}</div></div>'
        )
    md('<div class="cs-flow">' + "".join(parts) + "</div>")


def step_progress(titles: list[str], current: int) -> None:
    parts = []
    for i, t in enumerate(titles):
        cls = "active" if i == current else ("done" if i < current else "")
        mark = "&#10003;" if i < current else str(i + 1)
        parts.append(f'<div class="cs-step {cls}"><div class="cs-dot">{mark}</div>{esc(t)}</div>')
    md('<div class="cs-steps">' + "".join(parts) + "</div>")


def risk_badge(category: str) -> str:
    color = CATEGORY_COLORS.get(category, BLUE)
    return f'<span class="cs-badge" style="color:{color}"><i></i>{esc(category)}</span>'


def _pct(score: float) -> float:
    return (float(score) - SCORE_MIN) / SCORE_SPAN * 100


def score_gauge(score: float) -> str:
    """Horizontal 300–900 gauge: Sub-Prime (red) → Near-Prime (amber) → Prime (green), with a marker."""
    high_w = _pct(NEAR_PRIME_MIN)
    med_w = _pct(PRIME_MIN) - high_w
    low_w = 100 - _pct(PRIME_MIN)
    pos = max(0.0, min(100.0, _pct(score)))
    return (
        '<div class="cs-gauge">'
        '<div class="cs-gauge-track">'
        f'<div class="z" style="width:{high_w}%;background:rgba(220,60,61,0.6)"></div>'
        f'<div class="z" style="width:{med_w}%;background:rgba(251,179,21,0.55)"></div>'
        f'<div class="z" style="width:{low_w}%;background:rgba(10,172,35,0.55)"></div>'
        f'<div class="cs-gauge-marker" style="left:{pos}%" title="Score {score}"></div>'
        '</div>'
        '<div class="cs-gauge-labels">'
        f'<span style="left:0">{SCORE_MIN}</span><span style="left:{high_w}%">{NEAR_PRIME_MIN}</span>'
        f'<span style="left:{_pct(PRIME_MIN)}%">{PRIME_MIN}</span><span style="left:100%">{SCORE_MAX}</span>'
        '</div>'
        '<div class="cs-gauge-bands">'
        f'<div style="width:{high_w}%">High Risk · Sub-Prime</div><div style="width:{med_w}%">Medium · Near-Prime</div>'
        f'<div style="width:{low_w}%">Low · Prime</div>'
        '</div></div>'
    )


def key_values(items: list[tuple[str, str]]) -> str:
    cells = "".join(f'<div><div class="k">{esc(k)}</div><div class="v">{v}</div></div>' for k, v in items)
    return f'<div class="cs-kv">{cells}</div>'


def factor_card(f: dict) -> str:
    color = CRITICAL if f["increases_risk"] else GOOD
    direction = "&#9650; Raises risk" if f["increases_risk"] else "&#9660; Lowers risk"
    width = max(6, round(f["relative"] * 100))
    return (
        f'<div class="cs-factor" style="--c:{color}">'
        f'<div class="top"><div class="t">{esc(f["title"])}</div><div class="dir">{direction}</div></div>'
        f'<div class="d">{esc(f["detail"])} {esc(f["effect"])}</div>'
        f'<div class="bar"><div style="width:{width}%"></div></div>'
        f'<div class="s">Relative influence: {esc(f["strength"])}</div>'
        "</div>"
    )
