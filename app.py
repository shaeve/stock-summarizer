# app.py
"""StockN web app:  streamlit run app.py

This file is the page itself. Styles, HTML pieces and charts are in ui.py.
"""
import importlib
import json
import sys
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

import refresh

importlib.reload(refresh)  # so that an update to refresh.py itself counts too

notice = st.empty() if refresh.must_wait() else None
if notice:
    notice.info("StockN has just been updated. The new version opens as soon as a briefing in progress is finished, "
                "usually within a minute.")
if refresh.forget_old_modules():  # the code was updated while the server was running
    st.cache_resource.clear()
if notice:
    notice.empty()
LOADED = sys.stockn_version  # the version of the code that this page is running

import config
import ui
from daily_summary import generate_daily_summary
from insight import before_you_decide
from pipeline import run_pipeline
from save_output import load_history, save_report
from sentiment import load_sentiment_model
from summarizer import load_summarizer
from web_helpers import ReportStore, excerpt, md_safe, public_report

st.set_page_config(page_title=f"{ui.APP_NAME}: stock news, summarised and weighed", page_icon=":material/candlestick_chart:",
                   layout="wide")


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
    with refresh.one_at_a_time():  # two BART runs at once would be too much for a small host
        if refresh.version() != LOADED:  # updated while we waited: start again on the new code
            st.session_state["again"] = (use_mock, topic, num, max_stories)
            st.rerun()
        report = store.get(key)  # someone may have built it while we waited
        if not report:
            load_models()
            report = run_pipeline(num, topic=topic or None, use_mock=use_mock, max_stories=max_stories,
                                  progress=lambda stage, f: bar.progress(min(f, 1.0), text=stage))
            live = report["articles"] and report["data_source"] != "Sample data"
            complete = live and not report["search_busy"]
            if complete or use_mock:  # don't keep a failed or half-finished search for 15 minutes
                store.put(key, report)
            refresh.give_back_memory()
            if report["articles"]:
                try:
                    save_report(report, generate_daily_summary(report))
                except OSError as e:  # a full disk is no reason to hide the briefing
                    print(f"Report not saved: {type(e).__name__}: {e}")
    bar.empty()
    return report


def show_controls():
    """The request form. Returns (pressed, topic, articles to fetch, stories, use samples)."""
    with st.container(key="controls"), st.form("request", enter_to_submit=True):
        box, more, button = st.columns([6, 1.2, 1.6])
        topic = box.text_input("Company or sector", label_visibility="collapsed",
                               placeholder="Company or sector (empty: whole market)")
        # Created first because Enter in the box presses the form's first button.
        go = button.form_submit_button("Get the briefing", width="stretch")
        with more.popover("Options", width="stretch"):
            num = st.slider("Articles to look through", 10, 60, min(config.DEFAULT_NUM_ARTICLES, 60), step=10)
            stories = st.slider("Stories to summarise", 3, 20, min(max(config.MAX_STORIES, 3), 20),
                                help="Each story takes a few seconds, so fewer is faster.")
            # A button, not a switch: a switch in this menu sometimes lost its state before the form was sent.
            use_mock = st.form_submit_button("Show a sample briefing", width="stretch",
                                             help="Uses built-in articles, so there is no wait for live news.")
    return go or use_mock, "" if use_mock else topic.strip()[:60], num, stories, use_mock


def show_briefing(report: dict):
    arts = report["articles"]
    if report["data_source"] == "Sample data":
        st.warning("Live news could not be reached, so these are built-in sample articles."
                   if st.session_state.get("asked_for_live") else
                   "These are built-in sample articles, not live news.")
    busy = report.get("search_busy")
    if not arts:
        if busy:
            st.error("The company news search is busy or not answering right now, so there may well be news about "
                     f"\"{md_safe(report['topic'])}\" that isn't shown. Try again in a few minutes, or leave the box "
                     "empty for the whole market.")
        elif report.get("pages_unreadable"):
            st.error(f"There are recent stories about \"{md_safe(report['topic'])}\", but the news sites didn't let "
                     "StockN open them. Try again later, or leave the box empty for the whole market.")
        elif report["filter_stats"]["fetched"]:
            st.error("No market news passed the filters. Try a broader topic, or look through more articles.")
        else:
            st.error(f"No recent stories found for \"{md_safe(report['topic'])}\". There may be none this week. Try the "
                     "company's common name (Nvidia, not NVDA), or leave the box empty for the whole market.")
        return
    if busy:
        st.warning("The wider news search was busy, so this briefing may be missing stories about "
                   f"\"{md_safe(report['topic'])}\".")

    ins = report["insight"]
    made = datetime.fromisoformat(report["generated_at"]).astimezone(timezone.utc)
    st.html(ui.heading(f"Briefing: {report['topic'] or 'whole market'}", f"Made on {made:%d %B %Y at %H:%M} UTC"))
    with st.container(key="overview"):
        left, middle, right = st.columns([25, 31, 44], gap="medium")
        left.html(ui.market(ins))
        middle.html(ui.sectors(ins["sectors"]))
        candles = ui.candle_rows(arts)
        with right:
            st.html(ui.heading("Tone of each story"))
            st.altair_chart(ui.tone_candles(candles), theme=None, width="stretch")
            st.html('<p class="sn-note">Bar: overall tone. Line: most negative to most positive sentence. '
                    "Not share prices.</p>")
    st.html(ui.decide(before_you_decide(arts, ins["sectors"])))

    st.html(ui.heading("Stories", "Strongest tone first. The numbers match the chart."))
    names = {v: k for k, v in ui.TONE_NAME.items()}
    show = st.pills("Show stories that are", list(names), selection_mode="multi", default=list(names),
                    label_visibility="collapsed")
    shown = [(n, a) for n, a in enumerate(ui.ranked(arts), 1) if ui.TONE_NAME[a["sentiment"]["label"]] in show]
    if not shown:
        st.info("No stories match. Choose at least one tone above.")
    for n, a in shown:
        with st.container(key=f"story_{n}"):
            st.html(ui.story(n, a))
            with st.expander("Read the original text" if a.get("mock") else "Read how the article starts"):
                st.markdown(md_safe(a["text"] if a.get("mock") else excerpt(a["text"])))

    with st.expander("Tone numbers as a table"):
        st.dataframe(candles, hide_index=True, width="stretch")
    name = f"stockn_{report['generated_at'][:10]}"
    d1, d2 = st.columns(2)
    d1.download_button("Download as text (.md)", st.session_state["md"], file_name=f"{name}.md", width="stretch")
    d2.download_button("Download the data (.json)", json.dumps(public_report(report), indent=2),
                       file_name=f"{name}.json", width="stretch")


def show_quality(report: dict):
    st.html(ui.heading("Can you trust the summaries?", "Live news has no human-written summary to compare with, so each "
                       "summary is checked against its own article."))
    if not report["articles"]:
        st.info("This report has no stories to check.")
        return
    ev, flagged = report["evaluation"]["avg"], report["evaluation"]["flagged"]
    faith = ev["number_faithfulness"]
    st.html(ui.table(["Check", "Result", "What it tells you"], [
        ["Figures found in the article", "n/a" if faith is None else f"{faith:.0%}",
         f"Prices, percentages and counts in the summaries that also appear in the source. Summaries flagged: {flagged}."],
        ["ROUGE-1", f"{ev['rouge1']:.3f}", "Single words shared by the summary and the article."],
        ["ROUGE-2", f"{ev['rouge2']:.3f}", "Pairs of neighbouring words they share."],
        ["ROUGE-L", f"{ev['rougeL']:.3f}", "Longest run of words in the same order."],
        ["New word pairs", f"{ev['novel_bigrams']:.0%}", "How much was reworded instead of copied."],
        ["Length", f"{ev['compression']:.0%}", "Size of the summary compared with the article."]], number_col=1))
    st.html('<p class="sn-note">These ROUGE scores mostly show length: a short summary of a long article always scores lower. '
            'Scores against human-written summaries are in the <a href="https://github.com/shaeve/stock-summarizer#results" '
            'target="_blank" rel="noopener">README</a>.</p>')
    with st.expander("Results for every story"):
        st.dataframe(pd.DataFrame([{
            "story": n, "headline": (a.get("title") or "")[:70],
            **{k: round(a["eval"][k], 3) for k in ("rouge1", "rouge2", "rougeL", "novel_bigrams")},
            "figures found": a["eval"]["number_faithfulness"],
            "not in article": ", ".join(a["eval"]["unsupported_numbers"])}
            for n, a in enumerate(ui.ranked(report["articles"]), 1)]), hide_index=True, width="stretch")
    t = report["timings"]
    st.caption(f"Time taken: finding news {t.get('fetch_s', 0):.1f}s, summarising {t.get('summarize_s', 0):.1f}s, "
               f"reading tone {t.get('sentiment_s', 0):.1f}s")


def show_filtered(report: dict):
    fs = report["filter_stats"]
    st.html(ui.heading("What got left out", f"{fs['kept']} of {fs['fetched']} articles were kept."
                       + (" Each of the others was dropped for one of these reasons." if fs["kept"] < fs["fetched"] else "")))
    labels = {"kept": "Kept", "junk": "Notice or opinion piece", "too_short": "Too short",
              "off_topic": "Off topic (crypto, lifestyle)", "not_financial": "Not market news",
              "duplicate": "Same story as another", "over_limit": "Over your story limit"}
    st.altair_chart(ui.filter_bars({v: fs.get(k, 0) for k, v in labels.items()}), theme=None, width="stretch")


def show_history():
    st.html(ui.heading("Past reports", "Every report made on this server, by any visitor. "
                       "A free host clears this list when it restarts."))
    hist = load_history()
    if not hist:
        st.info("No reports yet. They appear here after the first briefing.")
        return
    df = pd.DataFrame(hist)
    df["generated_at"] = pd.to_datetime(df["generated_at"])
    market = df[(df["source"] != "Sample data") & (df["topic"] == "")]
    if len(market) >= 2:
        st.altair_chart(ui.trend(market), theme=None, width="stretch")
        st.caption("Net tone of the whole-market reports. Company and sector reports are only in the table.")
    df["topic"] = df["topic"].replace("", "Whole market")
    st.dataframe(df.drop(columns="file").rename(columns={
        "generated_at": "Made", "topic": "About", "source": "News from", "articles": "Stories", "mood": "Mood",
        "score": "Net tone"}), hide_index=True, width="stretch")


def show_guide():
    st.html(ui.heading("Get a briefing"))
    st.html(ui.steps([
        "Type a company or sector, or leave the box empty to cover the whole market. Use the everyday name: Nvidia, not NVDA.",
        "Press \"Get the briefing\". It usually takes one to two minutes. If the app has been asleep, the first one takes "
        "a few minutes longer because the AI models have to load.",
        "Start at the top: Market for the mood, Sectors for where it comes from.",
        "Read \"Before you decide\". It puts the clearest good and bad facts side by side and lists what to double-check.",
        "Open a story's headline to read the full article on the publisher's site. Do this before relying on any figure.",
        "Download the briefing if you want to keep it. Past reports are cleared when the server restarts."]))
    st.html(ui.heading("Use it for a decision"))
    st.html(ui.bullets([
        "Use it to find out what happened and what to research next. It can't tell you whether to buy or sell.",
        "Read the side you disagree with. If you like a company, read its bad news first.",
        "Treat a long line in the tone chart as a warning: that story has both good and bad news in it.",
        "Then check what isn't here: the share price, the valuation, and how much you can afford to lose."]))
    st.html(ui.heading("Read the tone"))
    st.html(ui.table(["Net tone", "Mood shown", "Meaning"], [
        ["+0.25 or more", "Positive", "Most coverage talks about gains and strong results."],
        ["+0.08 to +0.25", "Cautiously positive", "Leans positive, but not strongly."],
        ["-0.08 to +0.08", "Neutral", "Balanced or purely factual coverage."],
        ["-0.25 to -0.08", "Cautiously negative", "Some signs of weakness or worry."],
        ["-0.25 or less", "Negative", "Most coverage talks about falls or risk."],
        ["Between -0.25 and +0.25", "Mixed", "At least 3 in 10 stories are positive and at least 3 in 10 are negative."]]))
    st.html('<p class="sn-note">The percentage beside a story is how sure the model is of its label. '
            "It is not a chance of the share price moving.</p>")
    st.html(ui.heading("Get better results"))
    st.html(ui.bullets([
        "Nothing found? Smaller companies often have no news in the last few days. Try the sector instead.",
        "Want it faster? Open \"Options\" and lower the number of stories.",
        "Just looking around? Press \"Show a sample briefing\" under \"Options\".",
        "Asking again within 15 minutes with the same settings brings back the same report straight away."]))
    st.html(ui.heading("Know its limits"))
    st.html(ui.table(["It can get this wrong", "What to do"], [
        ["Tone: \"inflation rose\" can be read as good news, because rising numbers often are.",
         "Read the summary, not only the label."],
        ["Summaries: names or details can be mixed up. Only figures and currencies are checked automatically.",
         "Open the original article for anything important."],
        ["Coverage: some sites block their full text, so only the headline and description are used.",
         "Compare with other sources."],
        ["Prices: it reads news. It does not predict share prices or give financial advice.",
         "Don't use it to decide what to buy or sell."]]))


st.html(ui.CSS)
st.html(ui.masthead())
go, topic, num, max_stories, use_mock = show_controls()

if "again" in st.session_state:
    go, (use_mock, topic, num, max_stories) = True, st.session_state.pop("again")

if go:
    try:
        report = build_report(num, topic, use_mock, max_stories)
        st.session_state.update(report=report, md=generate_daily_summary(report), asked_for_live=not use_mock)
    except Exception as e:
        print(f"Report failed: {type(e).__name__}: {e}")  # full reason goes to the server log
        st.session_state.pop("report", None)  # else the last company's briefing would stay below this message
        st.error("The report could not be built. Please try again in a minute.")

report = st.session_state.get("report")
tabs = st.tabs(["Briefing", "Summary check", "Left out", "Past reports", "How to use"])
with tabs[0]:
    if report:
        show_briefing(report)
    else:
        st.html(ui.heading("Press \"Get the briefing\" to read today's news", "You'll get, in this order:"))
        st.html(ui.table(["Part", "What it tells you"], [
            ["Market", "The overall mood, and how many stories are positive, negative or neutral."],
            ["Sectors", "Which parts of the market the good and bad news is about."],
            ["Before you decide", "The clearest facts on each side, and what to check yourself."],
            ["Stories", "A short summary of each story, its tone, and a link to the full article."]], number_col=0))
for tab, show in ((tabs[1], show_quality), (tabs[2], show_filtered)):
    with tab:
        if report:
            show(report)
        else:
            st.info("This fills in after you get a briefing.")
with tabs[3]:
    show_history()
with tabs[4]:
    show_guide()

tone_model = config.SENTIMENT_MODEL + (" fine-tuned on finance posts" if config.SENTIMENT_MODEL == config.TONE_BASE else "")
st.html(f'<footer class="sn-foot">Summaries by {config.SUMMARIZER_MODEL}, tone by {tone_model}. News from '
        'publishers\' RSS feeds and the <a href="https://www.gdeltproject.org/" target="_blank" rel="noopener">GDELT Project'
        "</a>. Articles belong to their publishers. Not financial advice.</footer>")
