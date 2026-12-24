# app.py
"""Streamlit web app:  streamlit run app.py"""
import json

import pandas as pd
import streamlit as st

import config
from daily_summary import generate_daily_summary
from pipeline import run_pipeline
from save_output import load_history, save_report
from sentiment import load_sentiment_model
from summarizer import load_summarizer
from web_helpers import ReportStore, excerpt, md_safe, public_report, safe_url

st.set_page_config(page_title="AI Stock News Analyzer", page_icon="📈", layout="wide")


# Caching: models load once per server process and are shared by every visitor.
@st.cache_resource(show_spinner="Loading the AI models. The first start downloads about 2 GB "
                                "and can take a few minutes...")
def load_models():
    load_summarizer()
    load_sentiment_model()
    return True


# Finished reports are reused for 15 minutes, so the same request is instant.
@st.cache_resource
def report_store():
    return ReportStore(ttl=900)


def build_report(num: int, topic: str, use_mock: bool, max_stories: int) -> dict:
    """The report for these settings: a recent one if there is one, else a new run."""
    store, key = report_store(), (num, topic, use_mock, max_stories)
    report = store.get(key)
    if report:
        return report
    bar = st.progress(0.0, text="Waiting for another report to finish...")
    with store.lock:
        report = store.get(key)  # someone may have built it while we waited
        if not report:
            report = run_pipeline(num, topic=topic or None, use_mock=use_mock, max_stories=max_stories,
                                  progress=lambda stage, f: bar.progress(min(f, 1.0), text=stage))
            live = report["articles"] and report["data_source"] != "Sample data"
            if live or use_mock:  # don't keep a failed fetch for 15 minutes
                store.put(key, report)
            if report["articles"]:
                save_report(report, generate_daily_summary(report))
    bar.empty()
    return report


BADGE = {"POSITIVE": ":green[▲ POSITIVE]", "NEGATIVE": ":red[▼ NEGATIVE]", "NEUTRAL": ":gray[● NEUTRAL]"}

# Sidebar
with st.sidebar:
    st.header("Settings")
    topic = st.text_input("Company, ticker or sector (optional)", placeholder="e.g. Nvidia, oil, HDFC Bank")
    num = st.slider("Articles to fetch", 10, 60, min(config.DEFAULT_NUM_ARTICLES, 60), step=10)
    max_stories = st.slider("Stories to summarise", 3, 20, min(max(config.MAX_STORIES, 3), 20),
                            help="Each story takes several seconds.")
    use_mock = st.toggle("Use sample articles", value=False, help="Built-in articles instead of live news.")
    go = st.button("Generate report", type="primary", width="stretch")
    st.divider()
    st.caption(f"Summariser: `{config.SUMMARIZER_MODEL}`  \nSentiment: `{config.SENTIMENT_MODEL}`")
    st.caption("News from publishers' RSS feeds and the [GDELT Project](https://www.gdeltproject.org/). "
               "Articles belong to their publishers. Not financial advice.")

st.title("📈 AI Stock News Analyzer")
st.caption("Daily market news summarised with BART and scored for sentiment with FinBERT.")

if go:
    try:
        load_models()
        report = build_report(num, topic.strip()[:60], use_mock, max_stories)
        st.session_state.update(report=report, md=generate_daily_summary(report), asked_for_live=not use_mock)
    except Exception as e:
        print(f"Report failed: {type(e).__name__}: {e}")  # full reason goes to the server log
        st.error("The report could not be built. Please try again in a minute.")

report = st.session_state.get("report")
tab_brief, tab_quality, tab_filter, tab_hist = st.tabs(["Briefing", "Summary quality", "Filter log", "History"])

if report is None:
    tab_brief.info("Pick your settings in the sidebar and click **Generate report**. "
                   "On a phone, open the sidebar with **»** at the top left.")
else:
    ins, arts = report["insight"], report["articles"]

    with tab_brief:
        if report["data_source"] == "Sample data":
            st.warning("Live news could not be reached, so these are built-in sample articles."
                       if st.session_state.get("asked_for_live") else
                       "Showing built-in sample articles, not live news.")
        if not arts and not report["filter_stats"]["fetched"]:
            st.error(f"No recent stories found for \"{md_safe(report['topic'])}\". There may be none this week. Try the "
                     "company's common name (Nvidia, not NVDA), or leave the box empty for the whole market.")
        elif not arts:
            st.error("No financial articles passed the filters. Try a broader topic or more articles.")
        else:
            c = ins["counts"]
            # Its own line: as a metric, "Cautiously positive" is cut off on narrow screens.
            st.subheader(f"Market mood: {ins['mood']}")
            m = st.columns(4)
            m[0].metric("Net tone", f"{ins['score']:+.2f}", help="Mean of P(positive) - P(negative); -1 to +1")
            m[1].metric("Positive", c["POSITIVE"])
            m[2].metric("Negative", c["NEGATIVE"])
            m[3].metric("Neutral", c["NEUTRAL"])
            st.info(ins["text"])
            st.caption(ins["disclaimer"])

            if ins["sectors"]:
                with st.expander("Tone by sector"):
                    st.dataframe(pd.DataFrame(ins["sectors"]), hide_index=True, width="stretch")

            st.subheader(f"Stories ({len(arts)})")
            show = st.multiselect("Show", ["POSITIVE", "NEGATIVE", "NEUTRAL"],
                                  default=["POSITIVE", "NEGATIVE", "NEUTRAL"])
            for a in sorted(arts, key=lambda a: -abs(a["sentiment"]["score"])):
                s = a["sentiment"]
                if s["label"] not in show:
                    continue
                with st.container(border=True):
                    head, link = md_safe(a.get("title") or "Untitled"), safe_url(a.get("url"))
                    st.markdown(f"**[{head}]({link})**" if link else f"**{head}**")
                    meta = [md_safe(x) for x in (a.get("source"), a.get("published_at", "")[:10]) if x]
                    st.markdown(f"{BADGE[s['label']]} {s['confidence']:.0%} · " + " · ".join(meta +
                                ([", ".join(a["sectors"])] if a["sectors"] else [])))
                    st.markdown(md_safe(a["summary"]))
                    if a["summary_method"] != "bart":
                        st.caption("Model summary failed, showing the article's first sentences.")
                    if a["eval"]["unsupported_numbers"]:
                        st.caption(f"⚠️ Check figures: {', '.join(a['eval']['unsupported_numbers'])} "
                                   "do not appear in the source text.")
                    with st.expander("Original text" if a.get("mock") else "Start of the original article"):
                        st.markdown(md_safe(a["text"] if a.get("mock") else excerpt(a["text"])))

            d1, d2 = st.columns(2)
            d1.download_button("Download report (.md)", st.session_state["md"],
                               file_name=f"market_report_{report['generated_at'][:10]}.md")
            d2.download_button("Download data (.json)", json.dumps(public_report(report), indent=2),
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
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            t = report["timings"]
            st.caption(f"Run time: fetch {t.get('fetch_s', 0):.1f}s · summarise {t.get('summarize_s', 0):.1f}s · "
                       f"sentiment {t.get('sentiment_s', 0):.1f}s")

    with tab_filter:
        fs = report["filter_stats"]
        st.markdown(f"**{fs['kept']} of {fs['fetched']}** fetched articles were kept.")
        labels = {"junk": "Notice / opinion", "too_short": "Too short", "off_topic": "Off-topic (crypto, lifestyle...)",
                  "not_financial": "Not market news", "duplicate": "Near-duplicate",
                  "over_limit": "Over the story limit", "kept": "Kept"}
        st.bar_chart(pd.DataFrame({"articles": [fs.get(k, 0) for k in labels]}, index=list(labels.values())))

with tab_hist:
    hist = load_history()
    if not hist:
        st.info("Saved reports will appear here.")
    else:
        st.caption("Every report built on this server, by any visitor. A free host clears this when it restarts.")
        df = pd.DataFrame(hist)
        df["generated_at"] = pd.to_datetime(df["generated_at"])
        live = df[df["source"] != "Sample data"]
        if len(live) >= 2:
            st.line_chart(live.set_index("generated_at")["score"], height=220)
            st.caption("Net news tone of each saved live run.")
        st.dataframe(df, hide_index=True, width="stretch")
