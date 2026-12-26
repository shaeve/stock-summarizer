"""News fetching with the network replaced by canned responses."""
import json
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import fetch_news
from fetch_news import clean_topic, _mentions, build_query, fetch_rss_items, get_news_articles, parse_feed
from preprocess import split_sentences, strip_boilerplate

NOW = datetime(2026, 12, 25, 12, tzinfo=timezone.utc)
FEED = b"""<rss><channel>
<item><title>Old story</title><link>https://x.com/old</link><pubDate>Mon, 01 Dec 2025 10:00:00 GMT</pubDate></item>
<item><title>Nifty &amp;amp; Sensex rise</title><link>https://x.com/a</link>
  <description>&lt;p&gt;Banks led.&lt;/p&gt;</description><pubDate>Fri, 25 Dec 2026 10:00:00 +0530</pubDate></item>
<item><title>Newer</title><link>https://x.com/b</link><pubDate>Fri, 25 Dec 2026 09:00:00 GMT</pubDate></item>
<item><title>Bad link</title><link>javascript:alert(1)</link><pubDate>Fri, 25 Dec 2026 09:00:00 GMT</pubDate></item>
<item><title>No date</title><link>https://x.com/c</link></item>
</channel></rss>"""


def test_parse_feed_cleans_sorts_and_drops_bad_items():
    items = parse_feed(FEED, "X", now=NOW)
    assert [i["title"] for i in items] == ["Newer", "Nifty & Sensex rise"]
    assert items[1]["blurb"] == "Banks led."
    assert items[1]["published_at"] == "2026-12-25T04:30:00Z"  # Indian time converted to UTC


def _item(title, url):
    return {"title": title, "source": "S", "url": url, "blurb": "", "published_at": "2026-12-25T00:00:00Z"}


def test_feeds_are_interleaved_deduplicated_and_topic_filtered(monkeypatch):
    feeds = {"a": [_item("A1", "1"), _item("A2 Tesla", "2")], "b": [_item("B1", "3"), _item("A1", "1")]}
    monkeypatch.setattr(fetch_news, "RSS_FEEDS", [("a", ""), ("b", "")])
    monkeypatch.setattr(fetch_news, "TOPIC_FEEDS", [])
    monkeypatch.setattr(fetch_news, "_download_feed", lambda feed: feeds[feed[0]])
    assert [i["title"] for i in fetch_rss_items()] == ["A1", "B1", "A2 Tesla"]
    assert [i["title"] for i in fetch_rss_items("tesla")] == ["A2 Tesla"]


def test_subscribe_page_falls_back_to_feed_summary(monkeypatch):
    _page(monkeypatch, "<p>" + "Subscribe now to read more. " * 30 + "</p>")
    item = _item("Sensex rises", "https://x.com/a") | {"blurb": "The Sensex rose 600 points as banks gained. " * 3}
    a = fetch_news.scrape_items([item], "RSS feeds")[0]
    assert a["text"].startswith("Sensex rises. The Sensex rose") and not a["scraped"]


def test_company_name_is_not_confused_with_a_common_word():
    assert _mentions("Reliance", "RELIANCE and Jio rise") and _mentions("nvidia", "Nvidia falls")
    assert not _mentions("Reliance", "deepens reliance on chipmaker")
    assert not _mentions("Meta", "Metal stocks rise")


def test_topic_cannot_break_the_query():
    assert clean_topic('Tesla" OR "x') == "Tesla OR x"
    assert build_query('a" OR "b').count('"') == 2
    assert clean_topic("S&P 500") == "S&P 500"


def test_samples_only_when_there_is_no_topic(monkeypatch):
    monkeypatch.setattr(fetch_news.config, "get_api_key", lambda: None)
    monkeypatch.setattr(fetch_news, "fetch_free_news", lambda *a: [])
    assert get_news_articles(10)[0]["mock"]
    assert get_news_articles(10, topic="Reliance") == []


def test_newsapi_failure_falls_back_to_free_sources(monkeypatch):
    monkeypatch.setattr(fetch_news.config, "get_api_key", lambda: "k")
    monkeypatch.setattr(fetch_news, "fetch_real_news", lambda *a: [])
    monkeypatch.setattr(fetch_news, "fetch_free_news", lambda *a: [{"title": "live"}])
    assert get_news_articles(10) == [{"title": "live"}]


def test_gdelt_waits_and_retries_when_rate_limited(monkeypatch):
    class R:
        def __init__(self, code, data=None):
            self.status_code, self._d = code, data

        def json(self):
            return self._d

    replies = [R(429), R(200, {"articles": [{"title": "Oil up 3 %", "url": "https://x.com", "domain": "x.com",
                                             "seendate": "20261224T164500Z"}]})]
    waits = []
    monkeypatch.setattr(fetch_news.requests, "get", lambda *a, **k: replies.pop(0))
    monkeypatch.setattr(fetch_news.time, "sleep", waits.append)
    items = fetch_news.fetch_gdelt_items("Oil", 10)
    assert waits == [8]
    assert items[0]["title"] == "Oil up 3%" and items[0]["published_at"] == "2026-12-24T16:45:00Z"


@pytest.mark.parametrize("code, body, busy", [(429, None, True), (503, None, True), (403, None, True), (200, None, True),
                                              ("timeout", None, True), (200, {}, False)])
def test_a_refused_search_is_not_the_same_as_no_news(monkeypatch, code, body, busy):
    class R:
        status_code = code

        def json(self):
            if body is None:
                raise ValueError("not JSON")
            return body

    def get(*a, **k):
        if code == "timeout":
            raise fetch_news.requests.Timeout()
        return R()
    monkeypatch.setattr(fetch_news.config, "get_api_key", lambda: None)
    monkeypatch.setattr(fetch_news, "fetch_rss_items", lambda t=None: [])
    monkeypatch.setattr(fetch_news.requests, "get", get)
    monkeypatch.setattr(fetch_news.time, "sleep", lambda s: None)
    problems = []
    assert get_news_articles(10, topic="Tesla", problems=problems) == []
    assert problems == (["search busy"] if busy else [])


def test_stories_that_cannot_be_opened_are_not_called_no_news(monkeypatch):
    found = [{"title": f"Tesla shares {i}", "source": "x", "url": f"https://x.com/{i}", "published_at": "", "blurb": ""}
             for i in range(3)]
    monkeypatch.setattr(fetch_news, "fetch_rss_items", lambda t=None: [])
    monkeypatch.setattr(fetch_news, "fetch_gdelt_items", lambda t, n: found)
    monkeypatch.setattr(fetch_news, "fetch_full_article", lambda url: "")
    problems = []
    assert fetch_news.fetch_free_news(10, "Tesla", problems) == [] and problems == ["pages unreadable"]


def test_every_feed_failing_is_reported(monkeypatch):
    monkeypatch.setattr(fetch_news, "_download_feed", lambda feed: None)
    monkeypatch.setattr(fetch_news, "fetch_gdelt_items", lambda t, n: [])
    problems = []
    assert fetch_news.fetch_free_news(10, "Tesla", problems) == [] and problems == ["search busy"]


def test_a_sector_may_be_typed_with_a_capital():
    assert _mentions("Oil", "Crude oil prices fall") and _mentions("Real Estate", "a slump in real estate")
    assert not _mentions("Reliance", "less reliance on imports") and not _mentions("Target", "raises its price target")


@pytest.fixture
def site():
    """A small local web site with a normal page, an endless slow page and a huge page."""
    class Page(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("content-type", "application/pdf" if self.path == "/pdf" else "text/html; charset=utf-8")
            self.end_headers()
            try:
                if self.path == "/slow":
                    while True:
                        self.wfile.write(b"x")
                        time.sleep(0.05)
                elif self.path == "/huge":
                    for _ in range(100):
                        self.wfile.write(b"x" * 100_000)
                else:
                    self.wfile.write(("<p>" + "Shares of Acme rose \u20b95 after strong results today. " * 9 + "</p>").encode())
            except OSError:
                pass  # the reader hung up, as it should

        def log_message(self, *args):
            pass
    server = ThreadingHTTPServer(("127.0.0.1", 0), Page)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def test_slow_and_huge_pages_are_given_up(site, monkeypatch):
    monkeypatch.setattr(fetch_news.config, "SCRAPE_DEADLINE_S", 0.5)
    assert "rose \u20b95" in fetch_news.fetch_full_article(site + "/page")
    start = time.monotonic()
    assert [fetch_news.fetch_full_article(site + p) for p in ("/slow", "/huge", "/pdf")] == ["", "", ""]
    assert time.monotonic() - start < 5


def test_the_api_key_is_never_printed(monkeypatch, capsys):
    def refuse(url, params=None, **k):
        address = fetch_news.requests.Request("GET", url, params=params).prepare().url
        raise fetch_news.requests.ConnectionError(f"Max retries exceeded with url: {address}")
    monkeypatch.setattr(fetch_news.requests, "get", refuse)
    assert fetch_news.fetch_real_news("SECRET123", 10, "Tesla") == [] and "SECRET123" not in capsys.readouterr().out


LONG = "Shares of Acme rose 5% on Friday after the company reported strong quarterly results. " * 6


@pytest.mark.parametrize("data, found", [
    ({"@type": "NewsArticle", "articleBody": f"<p>{LONG}</p>"}, True),
    ({"@graph": [{"@type": "WebPage"}, {"articleBody": LONG, "isAccessibleForFree": "True"}]}, True),
    ([{"articleBody": LONG, "isAccessibleForFree": False}], False),   # a paid article stays unread
    ([{"articleBody": LONG, "isAccessibleForFree": "False"}], False),
    ({"@type": "NewsArticle", "articleBody": "Too short."}, False),
])
def test_article_text_kept_outside_the_paragraphs_is_found(monkeypatch, data, found):
    # The Economic Times has only a note about its app in <p>, and the article in its page data.
    page = (f'<script type="application/ld+json">not json</script><script type="application/ld+json">{json.dumps(data)}</script>'
            "<article><p>Subscribe now to our newsletter and get the latest market news in your inbox.</p></article>")
    _page(monkeypatch, page)
    assert fetch_news.fetch_full_article("https://x.com/a") == (LONG.strip() if found else "")


def test_normal_paragraphs_come_first(monkeypatch):
    data = json.dumps({"articleBody": LONG.replace("Acme", "Other")})
    _page(monkeypatch, f'<script type="application/ld+json">{data}</script><article><p>{LONG}</p></article>')
    assert fetch_news.fetch_full_article("https://x.com/a") == LONG.strip()


def _page(monkeypatch, text):
    response = fetch_news.requests.Response()
    response.status_code, response._content = 200, text.encode()
    response.headers["content-type"], response.encoding = "text/html; charset=utf-8", "utf-8"
    monkeypatch.setattr(fetch_news, "_download", lambda url: response)


def test_paragraphs_glued_together_are_separated(monkeypatch):
    glued = "It lifted demand for riskier assets.MSCI Inc. gained 1.5%.U.S. shares rose to $3.50. " * 6
    _page(monkeypatch, f'<script type="application/ld+json">{json.dumps({"articleBody": glued})}</script>')
    text = fetch_news.fetch_full_article("https://x.com/a")
    assert text.startswith("It lifted demand for riskier assets. MSCI Inc. gained 1.5%. U.S. shares rose to $3.50. It")


def test_a_story_the_feed_matched_is_kept_after_reading_it(monkeypatch):
    # The feed's description names the topic; the article itself only gets to it later.
    item = {**_item("Asian stocks gain", "https://x.com/a"), "blurb": "Easing inflation supported sentiment."}
    monkeypatch.setattr(fetch_news, "fetch_rss_items", lambda t=None: [item])
    monkeypatch.setattr(fetch_news, "fetch_gdelt_items", lambda t, n: [_item("Cricket final", "https://x.com/b")])
    monkeypatch.setattr(fetch_news, "fetch_full_article", lambda url: "Shares rose in Tokyo. " * 100)
    assert [a["title"] for a in fetch_news.fetch_free_news(10, "inflation")] == ["Asian stocks gain"]


def test_headings_and_links_glued_to_a_paragraph_are_separated(monkeypatch):
    # From a real briefing, where all of this was quoted as one sentence.
    glued = ("Also Read | Korean shares rise as truce lifts sentimentUeda's comments have limited impactBank of Japan "
             "Governor Kazuo Ueda spoke on Thursday. Also read:Do not chase gains. Sales of the iPhone and eBay shares rose. ") * 5
    _page(monkeypatch, f'<script type="application/ld+json">{json.dumps({"articleBody": glued})}</script>')
    sentences = split_sentences(strip_boilerplate(fetch_news.fetch_full_article("https://x.com/a")))
    assert sentences[:3] == ["Ueda's comments have limited impact.", "Bank of Japan Governor Kazuo Ueda spoke on Thursday.",
                             "Sales of the iPhone and eBay shares rose."]


def test_a_heading_in_capitals_is_separated(monkeypatch):
    glued = "RATESOvernight index swap rates surged on Thursday. Shares of HDFCBank and BlackRock rose too. " * 5
    _page(monkeypatch, f'<script type="application/ld+json">{json.dumps({"articleBody": glued})}</script>')
    assert fetch_news.fetch_full_article("https://x.com/a").startswith(
        "RATES. Overnight index swap rates surged on Thursday. Shares of HDFCBank and BlackRock rose too.")


def _read(monkeypatch, *blocks, body=""):
    """What fetch_full_article gets from a page with these JSON-LD blocks and this HTML."""
    scripts = "".join(f'<script type="application/ld+json">{b if isinstance(b, str) else json.dumps(b)}</script>' for b in blocks)
    _page(monkeypatch, scripts + body)
    return fetch_news.fetch_full_article("https://x.com/a")


def test_a_hostile_page_cannot_freeze_the_app(monkeypatch):
    # The pattern that strips tags took quadratic time: 200,000 characters froze every visitor for 26 seconds.
    start = time.monotonic()
    fetch_news._plain("<" * 100_000)
    _read(monkeypatch, {"articleBody": "<" * 100_000})
    _read(monkeypatch, {"articleBody": "a" * 100_000})
    _read(monkeypatch, [0] * 900_000)
    assert time.monotonic() - start < 3


def test_half_an_emoji_is_removed(monkeypatch):
    # Some sites cut a text in the middle of an emoji. The tone model and saving both crash on what is left.
    monkeypatch.setattr(fetch_news, "fetch_full_article", lambda url: "Acme \ud83d wins. " + LONG)
    article = fetch_news.scrape_items([{**_item("Acme \ud83d up", "https://x.com/a"), "blurb": ""}], "RSS feeds")[0]
    assert article["title"] == "Acme  up" and article["text"].startswith("Acme  wins.")
    json.dumps(article, ensure_ascii=False).encode("utf-8")


@pytest.mark.parametrize("data", [
    {"@type": "NewsArticle", "isAccessibleForFree": False},
    {"isAccessibleForFree": "No"},
    {"isAccessibleForFree": "http://schema.org/False"},
    {"isAccessibleForFree": False, "@graph": [{"articleBody": LONG}]},
    {"@graph": [{"articleBody": LONG}, {"@type": "WebPage", "isAccessibleForFree": "false"}]},
    {"articleBody": LONG, "hasPart": {"@type": "WebPageElement", "isAccessibleForFree": False}},
])
def test_a_page_marked_as_not_free_is_not_read(monkeypatch, data):
    assert not _read(monkeypatch, data, body=f"<article><p>{LONG}</p></article>")


def test_a_paid_story_in_a_list_of_links_does_not_block_the_page(monkeypatch):
    links = {"@type": "ItemList", "itemListElement": [{"@type": "NewsArticle", "isAccessibleForFree": False}]}
    same = _read(monkeypatch, links, body=f"<article><p>{LONG}</p></article>") == LONG.strip()
    assert same


@pytest.mark.parametrize("odd", [{"@graph": None}, {"@graph": 5}, {"articleBody": ""}, {"articleBody": "Too short."},
                                 [None, 3, "x"], "[" * 100_000, "{"])
def test_an_odd_data_block_does_not_hide_a_good_one(monkeypatch, odd):
    same = _read(monkeypatch, odd, {"articleBody": LONG}) == LONG.strip()
    assert same


def test_names_with_a_capital_inside_are_not_split(monkeypatch):
    names = "Gas rose to $5.10 per mmBtu while deVere Group, redBus, boAt, INDIAMart and ICICIBank gained. "
    assert _read(monkeypatch, {"articleBody": names * 6}).startswith(names.strip())
