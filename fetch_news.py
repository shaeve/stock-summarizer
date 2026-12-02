# fetch_news.py
"""Fetch stock-market news from NewsAPI and scrape the full article bodies.

Every article is a dict, so the headline, source and link travel with the text
all the way to the report:
    {"title", "source", "url", "published_at", "text", "scraped", "mock"}
"""
from concurrent.futures import ThreadPoolExecutor

import requests
from bs4 import BeautifulSoup

import config

BASE_QUERY = (
    '("stock market" OR stocks OR shares OR earnings OR IPO OR NYSE OR NASDAQ OR '
    'Sensex OR Nifty OR "Federal Reserve" OR "S&P 500" OR "crude oil")'
)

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
     "text": body, "scraped": False, "mock": True}
    for t, body in _MOCK
]


def fetch_full_article(url: str) -> str:
    """Scrape the article body, dropping navigation and boilerplate. Returns '' on failure."""
    if not url:
        return ""
    try:
        response = requests.get(
            url, headers={"User-Agent": "Mozilla/5.0"}, timeout=config.SCRAPE_TIMEOUT_S
        )
        if response.status_code != 200:
            return ""
        if "charset" not in response.headers.get("content-type", "").lower():
            response.encoding = response.apparent_encoding  # avoid mojibake like "worldâ€™s"
        soup = BeautifulSoup(response.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
            tag.decompose()
        body = soup.find("article") or soup.find("main") or soup
        good = [p.get_text(" ", strip=True) for p in body.find_all("p")]
        text = " ".join(p for p in good if len(p) > 60)
        return text[: config.MAX_ARTICLE_CHARS] if len(text) > 150 else ""
    except Exception as e:
        print(f"  Scraping failed for {url[:60]}: {e}")
        return ""


def build_query(topic: str | None = None) -> str:
    """Market-wide query, or a company/sector query that still stays on market news."""
    if topic and topic.strip():
        return f'"{topic.strip()}" AND (stock OR shares OR earnings OR market OR revenue)'
    return BASE_QUERY


def fetch_real_news(api_key: str, num_articles: int = 30, topic: str | None = None) -> list:
    """Fetch from NewsAPI, then scrape every article URL in parallel."""
    params = {
        "q": build_query(topic),
        "language": "en",
        "sortBy": "publishedAt",
        "pageSize": min(num_articles, 100),
        "apiKey": api_key,
    }
    try:
        response = requests.get("https://newsapi.org/v2/everything", params=params, timeout=10)
        data = response.json()
        if data.get("status") != "ok":
            print(f"NewsAPI error: {data.get('message')}")
            return []
    except Exception as e:
        print(f"API fetch failed: {e}")
        return []

    items = data.get("articles", [])
    print(f"NewsAPI returned {len(items)} articles; scraping full text...")

    # Scraping one URL at a time took up to 30 x 6 s; threads bring it to a few seconds.
    with ThreadPoolExecutor(max_workers=config.SCRAPE_WORKERS) as pool:
        bodies = list(pool.map(fetch_full_article, [it.get("url", "") for it in items]))

    articles = []
    for item, body in zip(items, bodies):
        title = item.get("title") or ""
        if title == "[Removed]":
            continue
        fallback = f"{title}. {item.get('description') or ''} {item.get('content') or ''}".strip()
        text = body or fallback
        if len(text) > 100:
            articles.append({
                "title": title,
                "source": (item.get("source") or {}).get("name", ""),
                "url": item.get("url", ""),
                "published_at": item.get("publishedAt", ""),
                "text": text,
                "scraped": bool(body),
                "mock": False,
            })
    scraped = sum(a["scraped"] for a in articles)
    print(f"Fetched {len(articles)} articles ({scraped} with full text scraped).")
    return articles


def get_news_articles(num_articles: int = config.DEFAULT_NUM_ARTICLES,
                      topic: str | None = None, use_mock: bool = False) -> list:
    """Real news when a NewsAPI key is configured, otherwise the built-in sample articles."""
    api_key = None if use_mock else config.get_api_key()
    if api_key:
        articles = fetch_real_news(api_key, num_articles, topic)
        if articles:
            return articles
        print("No articles from NewsAPI.")
    print("Using sample (mock) articles.")
    return [dict(a) for a in MOCK_ARTICLES]
