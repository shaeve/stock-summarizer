# daily_summary.py
"""Render a pipeline report as a readable Markdown daily briefing."""
from datetime import datetime

from insight import before_you_decide, format_insight, ranked


def _fmt(v, pct=False):
    if v is None:
        return "n/a"
    return f"{v:.0%}" if pct else f"{v:.3f}"


def generate_daily_summary(report: dict) -> str:
    date_str = datetime.fromisoformat(report["generated_at"]).strftime("%B %d, %Y")
    title = "StockN daily briefing"
    if report.get("topic"):
        title += f": {report['topic']}"
    lines = [f"# {title} ({date_str})", "",
             f"Source: {report['data_source']} | Articles analysed: {len(report['articles'])}", ""]

    if not report["articles"]:
        lines.append("The news search was busy, so nothing could be found. Try again in a few minutes."
                     if report.get("search_busy") else
                     "Stories were found, but the news sites didn't let StockN open them. Try again later."
                     if report.get("pages_unreadable") else
                     "No financial articles passed the filters, so no summary could be generated.")
        return "\n".join(lines)

    lines += ["## Market mood", "", format_insight(report["insight"]), "", "## Before you decide", ""]
    decide = before_you_decide(report["articles"], report["insight"]["sectors"])
    for name, side in (("Good news", "good"), ("Bad news", "bad")):
        lines += [f"{name}:"] + ([f'- "{f["text"]}" ({f["source"]}, story {f["story"]})' for f in decide[side]]
                                 or ["- Nothing clear in today's stories."]) + [""]
    lines += ["Check these yourself:"] + [f"- {c}" for c in decide["checks"]] + ["", "## Stories", ""]
    for i, a in enumerate(ranked(report["articles"]), 1):
        s = a["sentiment"]
        head = a.get("title") or f"Article {i}"
        lines.append(f"### {i}. {head}")
        meta = [x for x in (a.get("source"), a.get("published_at", "")[:10]) if x]
        meta.append(f"{s['label']} ({s['confidence']:.0%})")
        lines.append(" | ".join(meta))
        lines.append("")
        lines.append(a["summary"])
        if a.get("url"):
            lines.append(f"\n{a['url']}")
        lines.append("")

    ev = report["evaluation"]["avg"]
    lines += [
        "## Summary quality (against each source article)", "",
        f"- ROUGE-1: {_fmt(ev['rouge1'])} | ROUGE-2: {_fmt(ev['rouge2'])} | ROUGE-L: {_fmt(ev['rougeL'])}",
        f"- Number faithfulness: {_fmt(ev['number_faithfulness'], pct=True)} "
        f"({report['evaluation']['flagged']} summaries contain a figure not found in the article)",
        f"- Novel bigrams (abstractiveness): {_fmt(ev['novel_bigrams'], pct=True)}",
        f"- Compression: {_fmt(ev['compression'], pct=True)} of original length",
    ]
    return "\n".join(lines)
