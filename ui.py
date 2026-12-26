# ui.py
"""Look of the web app: styles, small HTML pieces and charts.

Everything here only turns data into something to show, so it can be tested
without a browser. Text from the web always goes through escape() first.
"""
from html import escape

import altair as alt
import pandas as pd

from insight import ranked
from web_helpers import safe_url

APP_NAME = "StockN"
TAGLINE = "Stock news, summarised and weighed before you decide"

INK, SOFT, MUTED, PAPER, CARD = "#E4E8EA", "#C6CCD0", "#98A2A9", "#14181B", "#1C2226"
LINE, HAIR = "#465159", "#313A40"
# Green and red only ever mean good and bad news. Checked for colour-blind readers;
# direction and labels carry the meaning too.
TONE_COLOR = {"POSITIVE": "#40B27F", "NEGATIVE": "#CF3F4C", "NEUTRAL": "#8E9490"}
TONE_NAME = {"POSITIVE": "Positive", "NEGATIVE": "Negative", "NEUTRAL": "Neutral"}
FONT, CONDENSED = "IBM Plex Sans", "'IBM Plex Sans Condensed', 'IBM Plex Sans', sans-serif"

CSS = f"""<style>
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stMainBlockContainer"] {{ max-width: 1140px; padding-top: 2.4rem; padding-bottom: 3rem; }}
button:focus-visible, a:focus-visible, summary:focus-visible {{ outline: 2px solid #9DBDE6 !important; outline-offset: 2px; }}

/* Name */
.sn-mast {{ display: flex; flex-wrap: wrap; align-items: center; gap: .6rem 1.2rem; padding-bottom: 1.1rem; border-bottom: 1px solid #39434A; }}
.sn-mast h1 {{ font: 600 2.4rem/1 {CONDENSED}; letter-spacing: -.01em; margin: 0; padding: 0; }}
.sn-mast h1 span {{ display: inline-block; background: {INK}; color: {PAPER}; padding: .18rem .55rem .25rem; margin-left: .25rem; border-radius: 3px; }}
.sn-mast p {{ color: {MUTED}; margin: 0; font-size: 1rem; }}

/* Request form */
.st-key-controls [data-testid="stForm"] {{ border: 0; padding: 0; }}
.st-key-controls [data-testid="stFormSubmitButton"] button {{ background: {INK}; border-color: {INK}; }}
.st-key-controls [data-testid="stFormSubmitButton"] button p {{ color: {PAPER}; font-weight: 600; }}
.st-key-controls [data-testid="stFormSubmitButton"] button:hover {{ background: #FFFFFF; }}
.st-key-controls [data-testid="stTextInputRootElement"], .st-key-controls [data-testid="stPopover"] button {{ border-color: {LINE}; }}

/* Market | Sectors | Tone of each story */
.st-key-overview [data-testid="stColumn"] + [data-testid="stColumn"] {{ border-left: 1px solid #39434A; padding-left: 1.4rem; }}
h2.sn-h {{ font: 600 1.2rem/1.3 {CONDENSED}; margin: 0; padding: 0; }}
.sn-note {{ color: {MUTED}; font-size: .9rem; line-height: 1.5; margin: .3rem 0 0; }}
.sn-mood {{ font: 600 1.95rem/1.1 {CONDENSED}; margin: .6rem 0 0; }}
.sn-scale {{ position: relative; height: 6px; border-radius: 3px; margin: 1.15rem 0 .4rem;
  background: linear-gradient(90deg, {TONE_COLOR["NEGATIVE"]}, #39434A 50%, {TONE_COLOR["POSITIVE"]}); }}
.sn-scale i {{ position: absolute; top: -5px; width: 3px; height: 16px; margin-left: -1px; background: #FFFFFF; }}
.sn-ends {{ display: flex; justify-content: space-between; color: {MUTED}; font-size: .93rem; }}
.sn-ends b {{ color: {INK}; font-weight: 400; }}
table.sn-rows {{ width: 100%; border-collapse: collapse; margin-top: .6rem; font-size: .92rem; }}
.sn-rows td {{ border: 0; border-bottom: 1px solid #272F34; padding: .38rem 0; }}
.sn-rows td.n {{ text-align: right; font-variant-numeric: tabular-nums; }}
.sn-rows td.bar {{ width: 78px; }}
.sn-rows td.bar div {{ position: relative; height: 9px; margin: 0 8px; }}
.sn-rows td.bar i {{ position: absolute; top: 0; height: 9px; }}

/* Before you decide */
.sn-decide {{ border: 1px solid {LINE}; border-radius: 4px; background: {CARD}; margin-top: .6rem; }}
.sn-decide header {{ padding: 1rem 1.4rem 0; }}
.sn-decide h2 {{ font: 600 1.45rem/1.3 {CONDENSED}; margin: 0; padding: 0; }}
.sn-decide header p {{ color: {MUTED}; margin: 0; }}
.sn-cols {{ display: grid; grid-template-columns: repeat(3, 1fr); margin-top: .5rem; }}
.sn-cols section {{ padding: .7rem 1.4rem 1.1rem; border-left: 1px solid #39434A; }}
.sn-cols section:first-child {{ border: 0; }}
.sn-cols h3 {{ font: 600 .98rem/1.4 '{FONT}', sans-serif; margin: 0 0 .4rem; padding: 0; }}
.sn-dot {{ display: inline-block; width: 10px; height: 10px; margin-right: 8px; }}
.sn-cols ul {{ list-style: none; margin: 0; padding: 0; }}
.sn-cols li {{ border-top: 1px solid {HAIR}; padding: .55rem 0; margin: 0; font-size: .95rem; line-height: 1.45; overflow-wrap: anywhere; }}
.sn-cols li span {{ color: {MUTED}; }}

/* Stories */
[class*="st-key-story_"] {{ border-top: 1px solid {HAIR}; padding-top: .8rem; gap: .3rem; }}
.sn-story {{ display: grid; grid-template-columns: 32px 1fr 160px; gap: .7rem; }}
.sn-num {{ font: 600 1.2rem/1.35 {CONDENSED}; color: {MUTED}; }}
.sn-story h3 {{ font: 600 1.1rem/1.35 '{FONT}', sans-serif; margin: 0 0 .2rem; padding: 0; }}
.sn-story h3 a {{ color: {INK}; text-decoration: none; }}
.sn-story h3 a:hover {{ text-decoration: underline; text-underline-offset: 3px; }}
.sn-story p {{ color: {SOFT}; margin: 0; line-height: 1.55; max-width: 48rem; }}
.sn-story p.sn-check {{ color: {INK}; font-size: .92rem; margin-top: .5rem; border-left: 3px solid #D9A441; padding-left: .6rem; }}
.sn-side {{ display: flex; flex-direction: column; font-size: .9rem; line-height: 1.5; color: {MUTED}; }}
.sn-side b {{ color: {INK}; font-weight: 600; }}
[class*="st-key-story_"] [data-testid="stExpander"] details {{ border: 0; }}
[class*="st-key-story_"] [data-testid="stExpander"] {{ margin-left: calc(32px + .7rem); }}
[class*="st-key-story_"] summary {{ padding-left: 0; color: {MUTED}; }}
[class*="st-key-story_"] [data-testid="stExpanderDetails"] {{ padding-left: 0; }}

/* Guide and tables */
.sn-steps, .sn-list {{ margin: .5rem 0 0 !important; padding-left: 1.3rem !important; }}
.sn-steps li, .sn-list li {{ margin: 0 0 .5rem; line-height: 1.5; max-width: 48rem; }}
table.sn-table {{ width: 100%; border-collapse: collapse; margin-top: .5rem; }}
.sn-table th {{ text-align: left; font-weight: 400; color: {MUTED}; border: 0; border-bottom: 1px solid {LINE}; padding: .35rem 1rem .35rem 0; }}
.sn-table td {{ border: 0; border-bottom: 1px solid {HAIR}; padding: .55rem 1rem .55rem 0; vertical-align: top; line-height: 1.5; }}
.sn-table td.n {{ font-weight: 600; white-space: nowrap; font-variant-numeric: tabular-nums; }}
.sn-foot {{ color: {MUTED}; font-size: .88rem; line-height: 1.5; border-top: 1px solid #39434A; padding-top: .8rem; margin-top: 1rem; }}

/* Without this, a tablet cuts the button labels off ("Get the brie"). */
@media (min-width: 641px) {{
  .st-key-controls [data-testid="stHorizontalBlock"] {{ flex-wrap: nowrap; }}
  .st-key-controls [data-testid="stColumn"]:first-child {{ min-width: 0; }}
  .st-key-controls [data-testid="stColumn"]:nth-child(2) {{ min-width: 112px; }}
  .st-key-controls [data-testid="stColumn"]:last-child {{ min-width: 158px; }}
}}
@media (max-width: 820px) {{
  .sn-cols {{ grid-template-columns: 1fr; }}
  .sn-cols section {{ border-left: 0; border-top: 1px solid #39434A; }}
  .sn-story {{ grid-template-columns: 24px 1fr; }}
  .sn-side {{ grid-column: 2; flex-flow: row wrap; column-gap: .9rem; }}
}}
@media (max-width: 640px) {{
  .st-key-overview [data-testid="stColumn"] + [data-testid="stColumn"] {{ border-left: 0; padding-left: 0; border-top: 1px solid #39434A; padding-top: 1rem; }}
}}
</style>"""


def heading(text: str, note: str = "") -> str:
    extra = f'<p class="sn-note">{escape(note)}</p>' if note else ""
    return f'<h2 class="sn-h">{escape(text)}</h2>{extra}'


def masthead() -> str:
    return f'<header class="sn-mast"><h1>Stock<span>N</span></h1><p>{escape(TAGLINE)}</p></header>'


def bullets(items) -> str:
    return '<ul class="sn-list">' + "".join(f"<li>{escape(i)}</li>" for i in items) + "</ul>"


def steps(items) -> str:
    return '<ol class="sn-steps">' + "".join(f"<li>{escape(i)}</li>" for i in items) + "</ol>"


def table(head, rows, number_col: int | None = None) -> str:
    def cells(row):
        return "".join(f'<td{" class=n" if i == number_col else ""}>{escape(str(v))}</td>' for i, v in enumerate(row))
    return ('<table class="sn-table"><thead><tr>' + "".join(f"<th>{escape(h)}</th>" for h in head)
            + "</tr></thead><tbody>" + "".join(f"<tr>{cells(r)}</tr>" for r in rows) + "</tbody></table>")


def market(ins: dict) -> str:
    score, c = ins["score"], ins["counts"]
    rows = "".join(f'<tr><td>{TONE_NAME[k]} stories</td><td class="n">{c[k]}</td></tr>' for k in TONE_NAME)
    return (heading("Market") + f'<p class="sn-mood">{escape(ins["mood"].capitalize())}</p>'
            f'<div class="sn-scale"><i style="left:{(max(-1, min(1, score)) + 1) * 50:.0f}%"></i></div>'
            f'<div class="sn-ends"><span>-1</span><b>Net tone {score:+.2f}</b><span>+1</span></div>'
            f'<table class="sn-rows"><tbody>{rows}</tbody></table>')


def sectors(rows: list) -> str:
    if not rows:
        return heading("Sectors") + '<p class="sn-note">None of these stories matched a sector.</p>'
    body = ""
    for r in rows:
        width = min(abs(r["score"]), 1) * 50
        left = 50 if r["score"] >= 0 else 50 - width
        color = TONE_COLOR["POSITIVE" if r["score"] >= 0 else "NEGATIVE"]
        body += (f'<tr><td>{escape(r["sector"])}</td><td class="n">{r["articles"]}</td><td class="bar"><div>'
                 f'<i style="left:{left:.0f}%;width:{width:.0f}%;background:{color}"></i></div></td>'
                 f'<td class="n">{r["score"]:+.2f}</td></tr>')
    return (heading("Sectors") + f'<table class="sn-rows"><tbody>{body}</tbody></table>'
            '<p class="sn-note">Number of stories, then average tone</p>')


def _dot(label: str) -> str:
    return f'<i class="sn-dot" style="background:{TONE_COLOR[label]}"></i>'


def decide(d: dict) -> str:
    """The "Before you decide" box from insight.before_you_decide()."""
    def side(label, name, facts):
        items = "".join(f'<li>{escape(f["text"])} <span>{escape(f["source"])}, story {f["story"]}</span></li>' for f in facts)
        return (f'<section><h3>{_dot(label)}{name}</h3><ul>'
                f'{items or "<li><span>Nothing clear in these stories.</span></li>"}</ul></section>')
    checks = "".join(f"<li>{escape(c)}</li>" for c in d["checks"])
    return ('<div class="sn-decide"><header><h2>Before you decide</h2>'
            "<p>The clearest sentences on each side, quoted from the articles. The AI picks them and can misjudge one, so open the story.</p></header>"
            f'<div class="sn-cols">{side("POSITIVE", "Good news", d["good"])}{side("NEGATIVE", "Bad news", d["bad"])}'
            f"<section><h3>Check these yourself</h3><ul>{checks}</ul></section></div></div>")


def story(n: int, a: dict) -> str:
    s = a["sentiment"]
    title, link = escape(a.get("title") or "Untitled"), safe_url(a.get("url"))
    if link:
        title = f'<a href="{escape(link)}" target="_blank" rel="noopener noreferrer">{title}</a>'
    side = [a.get("source"), (a.get("published_at") or "")[:10], ", ".join(a["sectors"])]
    checks = ""
    if a["summary_method"] != "bart":
        why = ("The AI summary gave a price in the wrong currency" if "currency" in a["summary_method"]
               else "The summary model failed here")
        checks += f'<p class="sn-check">{why}, so these are the article\'s first sentences.</p>'
    if a["eval"]["unsupported_numbers"]:
        checks += (f'<p class="sn-check">Check these figures: {escape(", ".join(a["eval"]["unsupported_numbers"]))}. '
                   "They are not in the article text.</p>")
    return (f'<article class="sn-story"><div class="sn-num">{n}</div><div><h3>{title}</h3><p>{escape(a["summary"])}</p>{checks}</div>'
            f'<div class="sn-side"><b>{_dot(s["label"])}{TONE_NAME[s["label"]]}</b><span>{s["confidence"]:.0%} sure</span>'
            + "".join(f"<span>{escape(m)}</span>" for m in side if m) + "</div></article>")


# Charts

_SIGNED = "datum.value == 0 ? '0' : format(datum.value, '+.1f')"  # axis labels

def _finish(chart, height):
    return (chart.properties(height=height, background="transparent")
            .configure(font=FONT)
            .configure_view(stroke=None)
            .configure_axis(labelColor=MUTED, titleColor=MUTED, labelFontSize=12, titleFontSize=12, titleFontWeight="normal",
                            gridColor="#2C343A", domainColor=LINE, tickColor=LINE)
            .configure_legend(labelFontSize=12, labelColor=MUTED))


def candle_rows(articles: list) -> pd.DataFrame:
    """One row per story: its tone, and its lowest and highest scoring sentence."""
    rows = []
    for n, a in enumerate(ranked(articles), 1):
        s = a["sentiment"]
        rows.append({"story": n, "headline": (a.get("title") or "Untitled")[:80], "label": TONE_NAME[s["label"]],
                     "tone": s["score"], "lowest": s.get("low", s["score"]), "highest": s.get("high", s["score"])})
    return pd.DataFrame(rows)


def tone_candles(df: pd.DataFrame, height: int = 250):
    x = alt.X("story:O", title=None, axis=alt.Axis(labelAngle=0, grid=False, ticks=False))
    tone_axis = alt.Axis(values=[-1, -0.5, 0, 0.5, 1], labelExpr=_SIGNED)
    scale = alt.Scale(domain=[-1, 1])
    tips = [alt.Tooltip("headline", title="Story"), alt.Tooltip("tone", title="Tone", format="+.2f"),
            alt.Tooltip("lowest", title="Lowest sentence", format="+.2f"),
            alt.Tooltip("highest", title="Highest sentence", format="+.2f")]
    base = alt.Chart(df).encode(x=x, tooltip=tips)
    wick = base.mark_rule(strokeWidth=1.5, color="#C9CFD3").encode(
        y=alt.Y("lowest:Q", scale=scale, axis=tone_axis, title=None), y2="highest:Q")
    body = base.mark_bar(size=16).encode(
        y=alt.Y("tone:Q", scale=scale, axis=tone_axis, title=None), y2=alt.datum(0),
        color=alt.Color("label:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=list(TONE_NAME.values()), range=list(TONE_COLOR.values()))))
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#7C868D", strokeWidth=1).encode(y=alt.Y("y:Q", scale=scale))
    return _finish(wick + body + zero, height)


def filter_bars(counts: dict):
    """counts: {reason: number of articles}, shown in the order given."""
    df = pd.DataFrame({"reason": list(counts), "articles": list(counts.values())})
    base = alt.Chart(df).encode(
        y=alt.Y("reason:N", sort=None, title=None, axis=alt.Axis(ticks=False, domain=False, labelLimit=260)),
        x=alt.X("articles:Q", axis=None), tooltip=["reason", "articles"])
    bars = base.mark_bar(size=18, color="#6A9BD8", cornerRadiusEnd=4)
    labels = base.mark_text(align="left", dx=6, fontSize=13, color=INK).encode(text="articles:Q")
    return _finish(bars + labels, 36 * len(df))


def trend(df: pd.DataFrame):
    enc = alt.Chart(df).encode(
        x=alt.X("generated_at:T", title=None, axis=alt.Axis(grid=False, format="%d %b", tickCount=6, labelOverlap=True)),
        y=alt.Y("score:Q", title="Net tone", scale=alt.Scale(domain=[-1, 1]),
                axis=alt.Axis(values=[-1, -0.5, 0, 0.5, 1], labelExpr=_SIGNED)),
        tooltip=[alt.Tooltip("generated_at:T", title="When", format="%d %b %Y, %H:%M"),
                 alt.Tooltip("score:Q", title="Net tone", format="+.2f"), alt.Tooltip("mood:N", title="Mood")])
    return _finish(enc.mark_line(strokeWidth=2, color="#6A9BD8") + enc.mark_circle(size=90, color="#6A9BD8", opacity=1), 240)
