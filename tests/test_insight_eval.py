from evaluation import evaluate_all, extract_numbers, number_faithfulness
import sentiment
import pytest

from insight import before_you_decide, detect_sectors, generate_market_insight
from sentiment import aggregate


def _s(label, score):
    return {"label": label, "score": score, "confidence": 0.9, "probs": {}}


def test_strong_positive_mood():
    arts = [{"title": f"t{i}", "text": "Bank shares rose"} for i in range(3)]
    ins = generate_market_insight(arts, [_s("POSITIVE", 0.8)] * 3)
    assert ins["mood"] == "positive" and ins["counts"]["POSITIVE"] == 3


def test_mixed_mood_when_both_sides_strong():
    arts = [{"title": str(i), "text": ""} for i in range(4)]
    sents = [_s("POSITIVE", 0.9), _s("POSITIVE", 0.8), _s("NEGATIVE", -0.9), _s("NEGATIVE", -0.7)]
    assert generate_market_insight(arts, sents)["mood"] == "mixed"


def test_empty_input():
    assert generate_market_insight([], [])["total"] == 0


def test_sector_detection_whole_words():
    assert "Energy & Commodities" in detect_sectors("Brent crude oil rose")
    assert "Technology" not in detect_sectors("The chairman said")  # 'ai' inside 'chairman'


def test_aggregate_uses_probabilities():
    rows = [{"positive": 0.9, "negative": 0.05, "neutral": 0.05},
            {"positive": 0.1, "negative": 0.1, "neutral": 0.8}]
    r = aggregate(rows, [2.0, 1.0])
    assert r["label"] == "POSITIVE" and 0 < r["score"] < 1
    assert (r["low"], r["high"]) == (0.0, 0.85)  # least and most positive sentence


def test_number_faithfulness():
    src = "Tesla delivered 480,000 cars and shares rose 8% to $250.50."
    assert extract_numbers("480,000 and 8%") == {"480000", "8"}
    assert number_faithfulness(src, "Tesla delivered 480,000 cars; shares rose 8%.") == 1.0
    assert number_faithfulness(src, "Shares rose 12%.") == 0.0
    assert number_faithfulness(src, "Shares rose.") is None


def test_evaluate_all_aligned():
    ev = evaluate_all(["Stocks rose 5% today on earnings."] * 2, ["Stocks rose 5%.", "Stocks fell 9%."])
    assert len(ev["per_article"]) == 2
    assert ev["flagged"] == 1 and ev["per_article"][1]["unsupported_numbers"] == ["9"]


def _story(score, best, worst, conf=0.9, **extra):
    fact = lambda v: {"text": f"A sentence that scored exactly {v} here", "score": v}
    return {"title": "t", "source": "Wire", "scraped": True, "eval": {"unsupported_numbers": []},
            "sentiment": {"score": score, "confidence": conf, "low": worst, "high": best,
                          "best": fact(best), "worst": fact(worst)}, **extra}


def test_decide_shows_both_sides_and_story_numbers():
    d = before_you_decide([_story(0.2, 0.9, -0.8), _story(-0.9, 0.1, -0.95)], [])
    assert [(f["story"], f["score"]) for f in d["good"]] == [(2, 0.9)]  # 0.1 is too weak to count
    assert [(f["story"], f["score"]) for f in d["bad"]] == [(1, -0.95), (2, -0.8)]


def test_decide_lists_what_to_check():
    arts = [_story(0.2, 0.9, -0.8, conf=0.4), _story(0.8, 0.9, 0.7, scraped=False)]
    checks = " ".join(before_you_decide(arts, [{"sector": "Auto & EV", "articles": 1, "score": 0.2}])["checks"])
    assert "Story 2 contains both" in checks and "Story 2 has an uncertain" in checks
    assert "Story 1 could only be read as a short" in checks and "Auto & EV rests on a single" in checks
    assert "share price" in checks


def test_only_sentences_that_stand_alone_are_quoted(monkeypatch):
    scores = {"Nvidia profit rises again": 0.99, "Nvidia profit rises again, the company said on Thursday morning.": 0.98,
              "He also praised the whole team for its very strong year.": 0.97,
              "Chip sales jumped to a record as orders\u2026": 0.96, "Profit rose.": 0.95,
              "Data centre sales grew 40% in the latest quarter.": 0.9,
              "Two suppliers warned of delays to orders next year.": -0.7}
    monkeypatch.setattr(sentiment, "split_sentences", lambda text: list(scores)[1:])
    monkeypatch.setattr(sentiment, "score_sentences", lambda ss: [
        {"positive": max(scores[s], 0), "negative": max(-scores[s], 0), "neutral": 0} for s in ss])
    r = sentiment.analyze_all_sentiments([{"title": "Nvidia profit rises again", "text": "x"}])[0]
    assert r["best"]["text"].startswith("Data centre") and r["worst"]["text"].startswith("Two suppliers")


def test_rising_inflation_is_never_quoted_as_good_news():
    from sentiment import quotable
    assert not quotable("Core PCE inflation rose to a three-year high of 3.4% in November.", "", 1)
    assert quotable("Core PCE inflation rose to a three-year high of 3.4% in November.", "", -1)
    assert not quotable("Unemployment fell to its lowest level in ten years, data showed.", "", -1)
    assert not quotable("A 2x Short NVDA Daily ETF is up more than 40% in the fourth quarter.", "", 1)
    assert not quotable("20 at $39.51, down more than 70% from its high for the year in May.", "", -1)
    assert not quotable("The shares reached their low for the year on Dec.", "", -1)
    assert quotable("IT stocks led the gains on a strong earnings outlook.", "", 1)
    assert not quotable("It led the gains on a strong earnings outlook.", "", 1)
    assert quotable("Shares fell in a short trading week before the holiday, traders said.", "", -1)
    assert quotable("Consumer inflation cooled for a third month in a row, data showed.", "", 1)


def test_a_figure_with_the_wrong_size_is_flagged():
    from evaluation import unsupported_numbers
    assert unsupported_numbers("It raised $2.5 million.", "It raised $2.5 billion.") == ["2.5 billion"]
    assert number_faithfulness("It raised $2.5 million in 2026.", "It raised $2.5 billion in 2026.") == 0.5
    for same in ("It raised $2.5mn.", "It raised $2.5M.", "It raised 2.5-million dollars.", "It raised $2.5."):
        assert unsupported_numbers("It raised $2.5 million.", same) == []
    assert unsupported_numbers("Between 2.5 and 3 billion.", "It is 2.5 billion.") == []


def test_quotes_do_not_stop_at_an_abbreviation():
    from sentiment import quotable
    assert not quotable("Reliance Industries on Friday reported a record quarterly net profit of Rs.", "", 1)


def test_a_curly_quote_ends_a_sentence():
    from summarizer import trim_to_sentence
    text = "Shares fell 3%. The CEO said \u201cdemand is strong.\u201d"
    assert trim_to_sentence(text) == text


@pytest.mark.parametrize("text", [
    "Its bromine production declined 35% from the peak on weather disruptions.",
    "\u201cWe believe bromine prices have bottomed out after a very long decline.\u201d",
    "Likewise, Kodak's share price has surged from $8.87 to $11.16 per share.",
    "As a result, Tesla shares fell 4% in heavy trading on Thursday.",
    "The company still reported record services revenue for the latest quarter.",
    "The company's market cap moved past rivals as investors bet on more spending.",
    "On Thursday the company reported record services revenue for the quarter.",
    "Brokerage JM Financial remains bullish on the stock and sees 23.9% upside.",
    "The recent AI-powered cyberattacks have put doubt in the companies' management of data.",
    "Shares have lost about 9.8% in that time frame, underperforming the S&P 500.",
    "The PSU stock closed 0.48% higher at 146.70 rupees per share on Thursday.",
    "Shares of the precision engineering and manufacturing firm gained 208.5% so far this year.",
    "The upside coincides with the growing demand for cybersecurity solutions worldwide.",
    "The expansion comes as India is projected to become the third-largest used-car market.",
    "The move comes at a difficult time for SoftBank, which faces higher borrowing costs.",
    "A sustained move above 93.00 could open the door towards higher levels, Pabari added.",
    "The two countries agreed to cut tariffs on farm goods from January.",
    "Bromine production fell 35% on weather. \u201cWe believe prices have bottomed out.",
    "Key Takeaways - Micron and Nvidia drive half of all expected earnings growth.",
    "Dow Jones | Nasdaq | S&P 500 Live: US stock futures rise in thin trading.",
])
def test_a_quote_that_leans_on_other_sentences_is_skipped(text):
    assert not sentiment.quotable(text, "", 1) and not sentiment.quotable(text, "", -1)


@pytest.mark.parametrize("text", [
    "Shares of Northern Arc Capital closed higher on Thursday, extending recent gains.",
    "Analysts at Citi said Nvidia told them the company expects record orders next year.",
    "The stock market rose in a short Christmas week on hopes of lower rates.",
    "The dollar index edged up on Friday, heading for its best year since 2022.",
    "Infosys shares have gained 33% this year, while the stock is up 35% over one year.",
    "Brokerage firm Jefferies is bullish on AU Small Finance Bank shares for the long term.",
    "The brokerage firm Jefferies raised its target for Tata Motors to a record high.",
    "The decision by the Federal Reserve to cut rates lifted technology shares on Thursday.",
    "The Indian rupee logged its sharpest weekly decline since the middle of September.",
    "Tesla's profit beat estimates as the company sold more cars in Europe.",
    "\u201cDemand is stronger than ever,\u201d Nvidia chief executive Jensen Huang said on Thursday.",
])
def test_a_quote_that_names_its_subject_is_kept(text):
    assert sentiment.quotable(text, "", 1)


def _best(monkeypatch, title, scores):
    monkeypatch.setattr(sentiment, "split_sentences", lambda text: list(scores))
    monkeypatch.setattr(sentiment, "score_sentences", lambda ss: [
        {"positive": scores.get(s, 0), "negative": 0, "neutral": 0} for s in ss])
    return sentiment.analyze_all_sentiments([{"title": title, "text": "x"}])[0]["best"]["text"]


def test_a_quote_about_the_headline_is_preferred(monkeypatch):
    # From a real story, where the other company's sentence was quoted.
    other = "Carlsberg India shares close 18.54% higher as brokerages start coverage."
    own = "UJIN Pharma made a positive start on Thursday and settled with a gain of 9 per cent."
    title = "UJIN Pharma shares end with 9% listing gains"
    assert _best(monkeypatch, title, {other: 0.99, own: 0.9}) == own
    assert _best(monkeypatch, title, {other: 0.99, own: 0.55}) == other  # much weaker, so not worth it
    assert _best(monkeypatch, title, {other: 0.7, own: 0.48}) == other  # 0.48 is too weak to be shown at all
    # "Shares" and "gains" are in most headlines, so they don't count as being about the story.
    assert _best(monkeypatch, "Tesla shares post gains", {other: 0.99, "Oil shares posted gains on Friday in thin trading.": 0.9}) == other


def test_a_rating_must_name_the_share():
    text = "Elara Securities has initiated coverage with a buy rating and a target price of 560 rupees."
    assert not sentiment.quotable(text, "Carlsberg Share Price Highlights", 1)
    assert sentiment.quotable(text.replace("coverage", "coverage of Carlsberg"), "Carlsberg Share Price Highlights", 1)


def test_shares_extending_losses_is_bad_news():
    text = "Infosys shares fell 2% on Thursday, extending losses to a second session."
    assert sentiment.quotable(text, "", -1)
    assert not sentiment.quotable("Paytm's losses narrowed sharply in the September quarter, filings showed.", "", -1)


def test_sentences_are_split_at_curly_quotes():
    from preprocess import split_sentences
    text = "Output fell 35%. \u201cPrices have bottomed out.\u201d Shares rose 3%. He asked, \u201cWhy now?\u201d and left."
    assert split_sentences(text) == ["Output fell 35%.", "\u201cPrices have bottomed out.\u201d", "Shares rose 3%.",
                                     "He asked, \u201cWhy now?\u201d and left."]


@pytest.mark.parametrize("text", [
    "Wipro shares have declined 31% in 2026 so far, extending their losses to 32% over one year.",
    "Jio Financial Services shares have declined 31% year-to-date, with losses of 32% over one year.",
    "HDFC Life shares have fallen 22.66% year-to-date, while their three-year losses stand at 23%.",
    "The Sensex extends losses and falls 400 points in a weak session on Friday.",
    "Stocks fell sharply on Tuesday as inflation climbed to a three-year high.",
    "Paytm's losses widened to 500 crore rupees in the September quarter, filings showed.",
    "Core inflation, which leaves out food, accelerated to a three-year high in November.",
])
def test_bad_news_is_quoted_as_bad_news(text):
    assert sentiment.quotable(text, "", -1)


@pytest.mark.parametrize("text", [
    "The Sensex erased early losses to end 300 points higher on Friday.",
    "The Nifty pared early losses and rose 1% by the close on Friday.",
    "US stocks rose to a record high as inflation eased to 2.4% in November.",
    "Paytm's losses narrowed sharply in the September quarter, filings showed.",
])
def test_good_news_is_quoted_as_good_news(text):
    assert sentiment.quotable(text, "", 1)


@pytest.mark.parametrize("text, sign", [
    ("Paytm's losses widened to 500 crore rupees in the September quarter, filings showed.", 1),
    ("Infosys shares fell 2% on Thursday, extending losses to a second session.", 1),
    ("Paytm's losses fell to 200 crore rupees in the September quarter, filings showed.", -1),
    ("Reliance cut its losses by 40% in the September quarter, filings showed.", -1),
    ("Stocks were calm on Tuesday as inflation climbed to a three-year high.", 1),
    ("Core inflation, which leaves out food, accelerated to a three-year high in November.", 1),
    ("The Federal Reserve is watching rising unemployment in several large states.", 1),
])
def test_a_likely_misreading_is_not_quoted(text, sign):
    assert not sentiment.quotable(text, "", sign)


@pytest.mark.parametrize("text", [
    "Nvidia reported record quarterly revenue as the company sold more AI chips.",
    "Tesla said the company delivered a record 480,000 cars in the third quarter.",
    "Shares of SBI rose as the bank reported its highest ever quarterly profit.",
    "Jefferies has a Buy call on the shares of Allied Blenders for the long term.",
    "Shares rose 5% on Thursday after Tesla's quarterly profit beat analyst estimates.",
    "Last quarter, Infosys said its cloud business grew faster than expected.",
    "Tesla rose 4% on Friday, its best day since the start of October.",
])
def test_short_and_one_word_names_count(text):
    assert sentiment.quotable(text, "", 1)


@pytest.mark.parametrize("text", [
    "In Europe the company reported record sales for the third quarter.",
    "On Wall Street the stock jumped 9% in heavy trading on Thursday.",
    "The Mumbai-based company reported record sales for the third quarter.",
    "Analysts said the company should report record sales in the third quarter.",
    "US officials approved the plan after the company offered to sell two units.",
    "Shares rose 5% on Thursday after quarterly profit beat analyst estimates.",
    "Net profit rose 23% to 500 crore rupees in the quarter ended September.",
    "Revenue grew 11% from a year earlier on strong demand for cloud services.",
    "Last quarter, it earned 200 million dollars from its cloud business.",
])
def test_a_quote_without_a_name_is_skipped(text):
    assert not sentiment.quotable(text, "", 1)


@pytest.mark.parametrize("text, title, same", [
    ("Infosys' net profit rose 11% in the third quarter", "Infosys Q3 results", True),
    ("Elara has a buy rating on HP with a target price of 40", "HP gets a buy rating", True),
    ("US stocks closed higher on Friday", "US tariffs hit farm exports", False),  # in too many headlines
])
def test_short_names_and_possessives_match_the_headline(text, title, same):
    assert sentiment._about_headline(text, title) == same
