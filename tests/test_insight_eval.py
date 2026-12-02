from evaluation import evaluate_all, extract_numbers, number_faithfulness
from insight import detect_sectors, generate_market_insight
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
