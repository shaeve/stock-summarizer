# app.py
"""Streamlit web app:  streamlit run app.py"""
import json

import pandas as pd
import streamlit as st

import config
from daily_summary import generate_daily_summary
from fetch_news import get_news_articles
from pipeline import run_pipeline
from save_output import load_history, save_report
from sentiment import load_sentiment_model
from summarizer import load_summarizer

st.set_page_config(page_title="AI Stock News Analyzer", page_icon="📈", layout="wide")


# Caching: models load once per server process; fetched news is reused for
# 15 minutes so repeat clicks don't spend NewsAPI quota (100 requests/day free).
@st.cache_resource(show_spinner="Loading BART and FinBERT (first run downloads ~2 GB)...")
def load_models():
    load_summarizer()
    load_sentiment_model()
    return True


@st.cache_data(ttl=900, show_spinner=False)
def cached_fetch(num_articles: int, topic: str, use_mock: bool):
    return get_news_articles(num_articles, topic=topic or None, use_mock=use_mock)


BADGE = {"POSITIVE": ":green[▲ POSITIVE]", "NEGATIVE": ":red[▼ NEGATIVE]", "NEUTRAL": ":gray[● NEUTRAL]"}

# Sidebar
has_key = config.get_api_key() is not None
with st.sidebar:
    st.header("Settings")
    topic = st.text_input("Company, ticker or sector (optional)", placeholder="e.g. Reliance, Nvidia, banking")
    num = st.slider("Articles to fetch", 10, 100, config.DEFAULT_NUM_ARTICLES, step=10)
    use_mock = st.toggle("Use sample articles", value=not has_key,
                         help="Built-in articles; no API key needed.")
    if not has_key:
        st.caption("No NEWS_API_KEY found, so only sample articles are available. "
                   "Add one to .env or .streamlit/secrets.toml.")
    go = st.button("Generate report", type="primary", use_container_width=True)
    st.divider()
    st.caption(f"Summariser: `{config.SUMMARIZER_MODEL}`  \nSentiment: `{config.SENTIMENT_MODEL}`")

st.title("📈 AI Stock News Analyzer")
st.caption("Daily market news summarised with BART and scored for sentiment with FinBERT.")

if go:
    load_models()
    bar = st.progress(0.0, text="Starting...")
    articles = cached_fetch(num, topic.strip(), use_mock or not has_key)
    report = run_pipeline(articles=articles, topic=topic.strip() or None,
                          progress=lambda stage, f: bar.progress(min(f, 1.0), text=stage))
    bar.empty()
    md = generate_daily_summary(report)
    if report["articles"]:
        save_report(report, md)
    st.session_state["report"], st.session_state["md"] = report, md

report = st.session_state.get("report")
tab_brief, tab_quality, tab_filter, tab_hist = st.tabs(["Briefing", "Summary quality", "Filter log", "History"])

if report is None:
    tab_brief.info("Pick your settings in the sidebar and click **Generate report**.")
else:
    ins, arts = report["insight"], report["articles"]

    with tab_brief:
        if report["data_source"] == "Sample data":
            st.warning("Showing built-in sample articles, not live news.")
        if not arts:
            st.error("No financial articles passed the filters. Try a broader topic or more articles.")
        else:
            c = ins["counts"]
            m = st.columns([2, 1, 1, 1, 1])  # wide first column so "Cautiously positive" fits
            m[0].metric("Market mood", ins["mood"].capitalize())
            m[1].metric("Net tone", f"{ins['score']:+.2f}", help="Mean of P(positive) - P(negative); -1 to +1")
            m[2].metric("Positive", c["POSITIVE"])
            m[3].metric("Negative", c["NEGATIVE"])
            m[4].metric("Neutral", c["NEUTRAL"])
            st.info(ins["text"])
            st.caption(ins["disclaimer"])

            if ins["sectors"]:
                with st.expander("Tone by sector"):
                    st.dataframe(pd.DataFrame(ins["sectors"]), hide_index=True, use_container_width=True)

            st.subheader(f"Stories ({len(arts)})")
            show = st.multiselect("Show", ["POSITIVE", "NEGATIVE", "NEUTRAL"],
                                  default=["POSITIVE", "NEGATIVE", "NEUTRAL"])
            for a in sorted(arts, key=lambda a: -abs(a["sentiment"]["score"])):
                s = a["sentiment"]
                if s["label"] not in show:
                    continue
                with st.container(border=True):
                    head = a.get("title") or "Untitled"
                    st.markdown(f"**[{head}]({a['url']})**" if a.get("url") else f"**{head}**")
                    meta = [x for x in (a.get("source"), a.get("published_at", "")[:10]) if x]
                    st.markdown(f"{BADGE[s['label']]} {s['confidence']:.0%} · " + " · ".join(meta +
                                ([", ".join(a["sectors"])] if a["sectors"] else [])))
                    st.write(a["summary"])
                    if a["summary_method"] != "bart":
                        st.caption("Model summary failed, showing the article's first sentences.")
                    if a["eval"]["unsupported_numbers"]:
                        st.caption(f"⚠️ Check figures: {', '.join(a['eval']['unsupported_numbers'])} "
                                   "do not appear in the source text.")
                    with st.expander("Original text"):
                        st.write(a["text"])

            d1, d2 = st.columns(2)
            d1.download_button("Download report (.md)", st.session_state["md"],
                               file_name=f"market_report_{report['generated_at'][:10]}.md")
            d2.download_button("Download data (.json)", json.dumps(report, indent=2),
                               file_name=f"market_report_{report['generated_at'][:10]}.json")

    with tab_quality:
        if arts:
            ev = report["evaluation"]["avg"]
            st.markdown("Live news has no human reference summary, so each summary is compared with "
                        "**its own source article**. For reference-based ROUGE, run `python benchmark.py`.")
            q = st.columns(4)
            q[0].metric("ROUGE-1", f"{ev['rouge1']:.3f}")
            q[1].metric("ROUGE-2", f"{ev['rouge2']:.3f}")
            q[2].metric("ROUGE-L", f"{ev['rougeL']:.3f}")
            nf = ev["number_faithfulness"]
            q[3].metric("Number faithfulness", "n/a" if nf is None else f"{nf:.0%}",
                        help="Share of figures in summaries that also appear in the source article.")
            st.caption(f"Abstractiveness (novel bigrams): {ev['novel_bigrams']:.0%} · "
                       f"Compression: {ev['compression']:.0%} of original length · "
                       f"{report['evaluation']['flagged']} summary(ies) flagged for unsupported figures")
            rows = [{"title": (a.get("title") or "")[:70],
                     **{k: round(a["eval"][k], 3) for k in ("rouge1", "rouge2", "rougeL", "novel_bigrams")},
                     "numbers_ok": a["eval"]["number_faithfulness"],
                     "unsupported": ", ".join(a["eval"]["unsupported_numbers"])} for a in arts]
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            t = report["timings"]
            st.caption(f"Run time: fetch {t.get('fetch_s', 0):.1f}s · summarise {t.get('summarize_s', 0):.1f}s · "
                       f"sentiment {t.get('sentiment_s', 0):.1f}s")

    with tab_filter:
        fs = report["filter_stats"]
        st.markdown(f"**{fs['kept']} of {fs['fetched']}** fetched articles were kept.")
        labels = {"junk": "Notice / opinion", "too_short": "Too short", "off_topic": "Off-topic (crypto, lifestyle...)",
                  "not_financial": "Not market news", "duplicate": "Near-duplicate", "kept": "Kept"}
        st.bar_chart(pd.DataFrame({"articles": [fs[k] for k in labels]}, index=list(labels.values())))

with tab_hist:
    hist = load_history()
    if not hist:
        st.info("Saved reports will appear here.")
    else:
        df = pd.DataFrame(hist)
        df["generated_at"] = pd.to_datetime(df["generated_at"])
        live = df[df["source"] != "Sample data"]
        if len(live) >= 2:
            st.line_chart(live.set_index("generated_at")["score"], height=220)
            st.caption("Net news tone of each saved live run.")
        st.dataframe(df, hide_index=True, use_container_width=True)
