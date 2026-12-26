# fetch_news.py
"""Fetch stock-market news and scrape the full article bodies.

Three live sources, tried in this order:
  1. NewsAPI, only if a key is configured. Its free plan is for development only,
     so don't configure a key on a public deployment.
  2. RSS feeds published by business news sites. No key needed.
  3. GDELT, a free worldwide news index, for company/sector searches the feeds
     don't cover well. No key needed.

Every article is a dict, so the headline, source and link travel with the text
all the way to the report:
    {"title", "source", "url", "published_at", "text", "scraped", "mock", "via"}
"""
import html
import json
import re
import time
import xml.etree.ElementTree as ET
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from itertools import zip_longest

import requests
from bs4 import BeautifulSoup

import config
from preprocess import strip_boilerplate

BASE_QUERY = (
    '("stock market" OR stocks OR shares OR earnings OR IPO OR NYSE OR NASDAQ OR '
    'Sensex OR Nifty OR "Federal Reserve" OR "S&P 500" OR "crude oil")'
)

RSS_FEEDS = [
    ("CNBC", "https://www.cnbc.com/id/20910258/device/rss/rss.html"),
    ("CNBC", "https://www.cnbc.com/id/10000664/device/rss/rss.html"),
    ("The Economic Times", "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms"),
    ("Mint", "https://www.livemint.com/rss/markets"),
    ("Mint", "https://www.livemint.com/rss/companies"),
    ("BusinessLine", "https://www.thehindubusinessline.com/markets/feeder/default.rss"),
    ("BBC News", "https://feeds.bbci.co.uk/news/business/rss.xml"),
]
# Searched as well when the user asks for one company or sector.
TOPIC_FEEDS = [
    ("The Economic Times", "https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms"),
    ("The Economic Times", "https://economictimes.indiatimes.com/news/company/rssfeeds/2143429.cms"),
    ("BusinessLine", "https://www.thehindubusinessline.com/companies/feeder/default.rss"),
    ("BusinessLine", "https://www.thehindubusinessline.com/markets/stock-markets/feeder/default.rss"),
    ("CNBC", "https://www.cnbc.com/id/19854910/device/rss/rss.html"),   # technology
    ("CNBC", "https://www.cnbc.com/id/10001147/device/rss/rss.html"),   # business
    ("CNBC", "https://www.cnbc.com/id/15839069/device/rss/rss.html"),   # investing
]
# Topics that are ordinary words, not names (see _mentions).
EVERYDAY_WORDS = set("""
    airline airlines auto autos automobile automobiles aviation bank banking banks biotech bond bonds car cars cement
    chemicals chip chips commodities commodity construction consumer copper crude currency defence defense diesel earnings
    economy electric electricity energy estate exports finance financial food fuel gas gold government health healthcare
    housing industry inflation infrastructure insurance interest jobs loans manufacturing market markets media metal
    metals mining money natural oil pharma pharmaceutical pharmaceuticals power property rate rates real renewable
    renewables retail semiconductor semiconductors shipping silver software solar startup startups steel stock stocks sugar
    tariff tariffs tax taxes tech technology telecom textile textiles tobacco trade travel unemployment utilities vehicle
    vehicles wheat wind""".split())
GDELT_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
_HEADERS = {"User-Agent": "Mozilla/5.0"}

_MOCK = [
    ("Tesla shares jump after record deliveries",
     "Tesla shares rose 8% after record quarterly deliveries of 480,000 units beat analyst expectations. "
     "Investor confidence surged as the EV maker posted strong revenue and profit margins for Q4. "
     "Analysts said the delivery numbers eased concerns about slowing demand in China and Europe."),
    ("Fed holds rates steady; S&P 500 and Nasdaq rally",
     "The Federal Reserve held interest rates steady at its policy meeting. Investors cheered the decision "
     "as equity markets rallied, with the S&P 500 gaining 1.8% and the Nasdaq Composite rising 2.1% on strong "
     "volume. Treasury yields eased as traders priced in a possible cut later in the year."),
    ("Nvidia hits all-time high on AI chip demand",
     "Nvidia stock hit a new all-time high driven by surging AI chip demand. Data center revenue tripled "
     "year-over-year as Microsoft, Google and Amazon placed record orders for H100 GPUs. The company's market "
     "cap moved past rivals as investors bet the spending cycle has further to run."),
    ("HDFC Bank gains as Jefferies reiterates Buy",
     "HDFC Bank shares rose 3% after Jefferies reiterated its Buy rating, citing strong loan growth, stable "
     "asset quality and improving net interest margins in the latest quarterly earnings. The stock led gains "
     "in the Nifty Bank index during the session."),
    ("Oil surges to $116 as Middle East tensions escalate",
     "Oil prices surged to $116 per barrel as Middle East tensions escalated. Brent crude posted its biggest "
     "monthly gain on record, pushing energy stocks sharply higher on the NYSE. Airline shares fell on worries "
     "about rising fuel costs."),
    ("Sensex rallies 600 points on foreign inflows",
     "The Sensex rallied 600 points as foreign institutional investors poured money into Indian equities. "
     "IT stocks led the gains, with Infosys and Wipro rising over 4% on a strong earnings outlook. "
     "The Nifty also closed at a two-month high."),
    ("Apple slips after revenue misses estimates",
     "Apple shares fell 2% after revenue growth missed Wall Street estimates. iPhone sales declined in China "
     "amid stiff competition from local rivals Huawei and Xiaomi in the premium segment. The company still "
     "reported record services revenue for the quarter."),
    ("SEBI approves Pioneer Fil-Med IPO papers",
     "SEBI approved Pioneer Fil-Med Ltd's IPO draft papers. The company plans to raise funds to finance a "
     "gear box and wind generator manufacturing facility as part of its fiscal year expansion. Investors will "
     "watch the valuation once the price band is announced."),
    ("Gold tops $3,100 as investors seek safety",
     "Gold prices hit record highs above $3,100 per ounce as investors fled to safe-haven assets amid global "
     "uncertainty, rising inflation fears and a weakening US dollar index. Mining stocks rallied while broader "
     "equity markets traded flat."),
    ("Asian markets slide on weak China PMI",
     "Asian markets fell sharply as weak Chinese manufacturing PMI data and geopolitical tensions dented "
     "investor sentiment. The Hang Seng index dropped 2.4% and the Shanghai Composite lost 1.8%. Exporters "
     "and property stocks were among the worst performers."),
]

MOCK_ARTICLES = [
    {"title": t, "source": "Sample data", "url": "", "published_at": "",
     "text": body, "scraped": False, "mock": True, "via": "Sample data"}
    for t, body in _MOCK
]


def _download(url: str) -> requests.Response:
    """Like requests.get, but gives up on pages that are too big or too slow.

    The timeout in requests only limits each wait for data, so a page that trickles in could
    hold up everybody's reports."""
    deadline = time.monotonic() + config.SCRAPE_DEADLINE_S
    with requests.get(url, headers=_HEADERS, timeout=config.SCRAPE_TIMEOUT_S, stream=True) as response:
        body = b""
        while chunk := response.raw.read1(65536, decode_content=True):  # whatever has arrived so far
            body += chunk
            if len(body) > config.MAX_PAGE_BYTES or time.monotonic() > deadline:
                raise requests.RequestException("page too big or too slow")
        response._content = body  # so that .text and .content work as usual
        return response


def _enough(text: str) -> bool:
    """Is this an article, or only a line such as "subscribe to our newsletter"?"""
    return len(strip_boilerplate(text).split()) >= 60


def _page_parts(page_data: list) -> list:
    """The JSON-LD items that describe the page itself: the top level, and what is inside "@graph" or "hasPart"."""
    parts, waiting = [], deque()
    for raw in page_data:
        try:
            waiting.append(json.loads(raw, strict=False))
        except (ValueError, RecursionError):  # not JSON, or nested absurdly deep
            continue
    while waiting:
        item = waiting.popleft()
        if isinstance(item, list):
            waiting.extend(item)
        elif isinstance(item, dict):
            parts.append(item)
            waiting.extend(item[k] for k in ("@graph", "hasPart") if isinstance(item.get(k), (dict, list)))
    return parts


def _not_free(parts: list) -> bool:
    """Has the publisher marked this page as not free to read? Written as false, "False", "No" or a schema.org link."""
    return any(str(p.get("isAccessibleForFree")).lower().rsplit("/", 1)[-1] in ("false", "no") for p in parts)


def _body_from_data(parts: list) -> str:
    """The article text from a page's JSON-LD, the description of itself that a site publishes for programs."""
    bodies = [p["articleBody"] for p in parts if isinstance(p.get("articleBody"), str)]
    # Far more than is used, but short enough that no page can keep the cleaning busy.
    text = _plain(max(bodies, key=len, default="")[: config.MAX_ARTICLE_CHARS * 5])
    # Paragraphs and headings are often joined without a space: "riskier assets.MSCI Inc. gained",
    # "limited impactBank of Japan". Four small letters or more, so iPhone, redBus and mmBtu stay whole.
    # Headings in capitals too: "RATESOvernight", but not HDFCBank, ICICIBank or INDIAMart.
    text = re.sub(r"(?<=[a-z0-9%)][.!?:])(?=[A-Z])", " ", text)
    return re.sub(r"\b([a-z]{4,}|[A-Z]{5,}(?!(?:Bank|Mart)\b))(?=[A-Z][a-z])", r"\1. ", text)


def fetch_full_article(url: str) -> str:
    """Scrape the article body, dropping navigation and boilerplate. Returns '' on failure, and for
    articles that the publisher marks as not free to read."""
    if not url:
        return ""
    try:
        response = _download(url)
        if response.status_code != 200 or "html" not in response.headers.get("content-type", "html").lower():
            return ""
        if "charset" not in response.headers.get("content-type", "").lower():
            response.encoding = response.apparent_encoding  # avoid mojibake like "worldâ€™s"
        soup = BeautifulSoup(response.text, "html.parser")
        parts = _page_parts([s.string or "" for s in soup.find_all("script", type="application/ld+json")])
        if _not_free(parts):
            return ""
        for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
            tag.decompose()
        body = soup.find("article") or soup.find("main") or soup
        good = [p.get_text(" ", strip=True) for p in body.find_all("p")]
        text = " ".join(p for p in good if len(p) > 60)
        if not _enough(text):  # some sites, such as The Economic Times, don't use paragraphs
            text = _body_from_data(parts)
        return text[: config.MAX_ARTICLE_CHARS] if _enough(text) else ""
    except Exception as e:
        print(f"  Scraping failed for {url[:60]}: {e}")
        return ""


def build_query(topic: str | None = None) -> str:
    """Market-wide query, or a company/sector query that still stays on market news."""
    if topic and topic.strip():
        return f'"{clean_topic(topic)}" AND (stock OR shares OR earnings OR market OR revenue)'
    return BASE_QUERY


def fetch_real_news(api_key: str, num_articles: int = 30, topic: str | None = None) -> list:
    """Fetch from NewsAPI, then scrape every article URL in parallel."""
    params = {
        "q": build_query(topic),
        "language": "en",
        "sortBy": "publishedAt",
        "pageSize": min(num_articles, 100),
    }
    try:
        response = requests.get("https://newsapi.org/v2/everything", params=params, timeout=10,
                                headers={"X-Api-Key": api_key})  # not in the address, which error messages repeat
        data = response.json()
        if data.get("status") != "ok":
            print(f"NewsAPI error: {data.get('message')}")
            return []
    except Exception as e:
        print(f"API fetch failed: {type(e).__name__}")
        return []

    items = [{"title": it.get("title") or "",
              "source": (it.get("source") or {}).get("name") or "",
              "url": it.get("url") or "",
              "published_at": it.get("publishedAt") or "",
              "blurb": f"{it.get('description') or ''} {it.get('content') or ''}"}
             for it in data.get("articles", [])]
    print(f"NewsAPI returned {len(items)} articles; scraping full text...")
    return scrape_items(items, "NewsAPI")


def scrape_items(items: list, via: str) -> list:
    """Download each item's page in parallel. Falls back to headline + blurb."""
    # Scraping one URL at a time took up to 30 x 6 s; threads bring it to a few seconds.
    with ThreadPoolExecutor(max_workers=config.SCRAPE_WORKERS) as pool:
        bodies = list(pool.map(fetch_full_article, [it.get("url", "") for it in items]))

    articles = []
    for item, body in zip(items, bodies):
        # Half an emoji, left where a site cut its text short, would crash the tone model and saving.
        item = {k: _whole(v) for k, v in item.items()}
        title, body = item["title"], _whole(body)
        if title == "[Removed]":
            continue
        text = body or f"{title}. {item['blurb']}".strip()
        if len(text) > 100:
            articles.append({
                "title": title,
                "source": item["source"],
                "url": item["url"],
                "published_at": item["published_at"],
                "text": text,
                "scraped": bool(body),
                "mock": False,
                "via": via,
            })
    scraped = sum(a["scraped"] for a in articles)
    print(f"Fetched {len(articles)} articles ({scraped} with full text scraped).")
    return articles


def clean_topic(topic: str | None) -> str:
    """Letters, digits and simple punctuation only, so a visitor's input can't
    break out of the quotes in a search query."""
    topic = re.sub(r"\s+", " ", re.sub(r"[^\w\s&.\-]", " ", topic or "")).strip()[:60]
    return topic if re.search(r"\w", topic) else ""  # "..." or "&" is not a topic


def _mentions(topic: str, text: str) -> bool:
    """Whole-word match, any case. If a name was typed with a capital, the text must have
    one too, so "Reliance" doesn't match "reliance on imports". Sectors and other everyday
    words are the exception: phones write "Oil", but most articles write "oil"."""
    hits = re.findall(rf"(?<!\w){re.escape(topic)}(?!\w)", text, re.IGNORECASE)
    any_case = not topic[0].isupper() or all(w in EVERYDAY_WORDS for w in topic.lower().split())
    return any(any_case or h[0].isupper() for h in hits)


def _whole(text: str) -> str:
    """Text without broken characters that can't be saved."""
    return text.encode("utf-8", "ignore").decode("utf-8")


def _plain(markup: str) -> str:
    """Feed text without HTML tags or entities."""
    return re.sub(r"\s+", " ", re.sub(r"<[^<>]+>", " ", html.unescape(markup or ""))).strip()


def parse_feed(xml: bytes, source: str, now: datetime | None = None) -> list:
    """RSS XML -> items, newest first, dropping old and undated ones."""
    oldest = (now or datetime.now(timezone.utc)) - timedelta(days=config.MAX_AGE_DAYS)
    items = []
    for node in ET.fromstring(xml).iter("item"):
        title, url = _plain(node.findtext("title")), (node.findtext("link") or "").strip()
        try:
            when = parsedate_to_datetime(node.findtext("pubDate") or "")
            when = when.replace(tzinfo=timezone.utc) if when.tzinfo is None else when.astimezone(timezone.utc)
        except (TypeError, ValueError):
            continue
        if title and url.startswith(("http://", "https://")) and when >= oldest:
            items.append({"title": title, "source": source, "url": url,
                          "published_at": when.strftime("%Y-%m-%dT%H:%M:%SZ"),
                          "blurb": _plain(node.findtext("description"))})
    return sorted(items, key=lambda i: i["published_at"], reverse=True)


class SearchBusy(Exception):
    """A news source refused or didn't answer, which is not the same as finding nothing."""


def _download_feed(feed: tuple) -> list | None:
    """The feed's items, or None if it couldn't be read."""
    source, url = feed
    try:
        response = _download(url)
        response.raise_for_status()
        return parse_feed(response.content, source)
    except Exception as e:  # one broken feed must not stop the others
        print(f"  Feed failed ({source}): {type(e).__name__}")
        return None


def fetch_rss_items(topic: str = "") -> list:
    """Items from every feed, taking one from each in turn so no site dominates."""
    sources = RSS_FEEDS + (TOPIC_FEEDS if topic else [])
    with ThreadPoolExecutor(max_workers=8) as pool:
        feeds = list(pool.map(_download_feed, sources))
    if all(f is None for f in feeds):
        raise SearchBusy("no feed answered")
    seen, items = set(), []
    for row in zip_longest(*[f or [] for f in feeds]):
        for item in row:
            if item is None or item["url"] in seen:
                continue
            seen.add(item["url"])
            if not topic or _mentions(topic, f"{item['title']} {item['blurb']}"):
                items.append(item)
    return items


def fetch_gdelt_items(topic: str, limit: int) -> list:
    """Search GDELT for recent English stories about a company or sector."""
    params = {"query": f'"{topic}" (stock OR shares OR earnings OR revenue) sourcelang:english',
              "mode": "ArtList", "format": "json", "maxrecords": min(max(limit, 10), 100),
              "timespan": "3d", "sort": "hybridrel"}
    for wait in (8, 12, None):
        try:
            response = requests.get(GDELT_URL, params=params, headers=_HEADERS, timeout=25)
        except requests.RequestException as e:
            raise SearchBusy(type(e).__name__) from e
        if response.status_code == 429:
            if wait is None:
                raise SearchBusy("too many requests")
            time.sleep(wait)  # it allows one request every 5 seconds per address
            continue
        try:
            found = response.json().get("articles", [])
        except ValueError:  # an error page, or plain text when it rejects a query
            raise SearchBusy(f"no usable answer (status {response.status_code})") from None
        items = []
        for a in found:
            title = re.sub(r"\s+([.,;:!?%)])", r"\1", _plain(a.get("title")))  # "U . S ." -> "U. S."
            seen = a.get("seendate", "")  # 20261224T164500Z
            items.append({"title": title, "source": a.get("domain", ""), "url": a.get("url", ""), "blurb": "",
                          "published_at": f"{seen[:4]}-{seen[4:6]}-{seen[6:8]}T{seen[9:11]}:{seen[11:13]}:00Z"
                          if len(seen) >= 13 else ""})
        return items


def fetch_free_news(num_articles: int, topic: str | None = None, problems: list | None = None) -> list:
    """Live news without an API key: RSS feeds, plus GDELT for a topic.

    Adds "search busy" to `problems` if a source didn't answer, and "pages unreadable" if stories
    were found but none could be opened, so the page can say so."""
    topic = clean_topic(topic)
    problems = [] if problems is None else problems
    try:
        found = fetch_rss_items(topic)[:num_articles]
    except SearchBusy as e:
        print(f"RSS failed: {e}")
        found = []
        problems.append("search busy")
    articles = scrape_items(found, "RSS feeds")
    if topic and len(articles) < num_articles:
        have = {a["url"] for a in articles}
        try:
            extra = [i for i in fetch_gdelt_items(topic, num_articles) if i["url"] not in have]
        except SearchBusy as e:
            print(f"GDELT search failed: {e}")
            extra = []
            problems.append("search busy")
        extra = extra[:num_articles - len(articles)]
        found += extra
        articles += scrape_items(extra, "GDELT")
        if found and not articles:
            problems.append("pages unreadable")
    if topic:  # a search hit can be about something else entirely; the feeds' stories were checked already
        articles = [a for a in articles if a["via"] == "RSS feeds" or _mentions(topic, f"{a['title']} {a['text'][:1500]}")]
    return articles


def get_news_articles(num_articles: int = config.DEFAULT_NUM_ARTICLES,
                      topic: str | None = None, use_mock: bool = False, problems: list | None = None) -> list:
    """Live news, or the built-in samples when asked for or when every source is down.

    A topic search with no results returns [] instead of samples: showing Tesla
    to someone who asked for Reliance would be misleading."""
    if not use_mock:
        api_key = config.get_api_key()
        articles = fetch_real_news(api_key, num_articles, topic) if api_key else []
        if not articles:
            articles = fetch_free_news(num_articles, topic, problems)
        if articles or clean_topic(topic):
            return articles
        print("No live source answered.")
    print("Using sample (mock) articles.")
    return [dict(a) for a in MOCK_ARTICLES]
