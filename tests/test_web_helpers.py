from web_helpers import ReportStore, excerpt, md_safe, public_report, safe_url


def test_dollar_amounts_and_links_are_escaped():
    assert md_safe("from $116 to $250") == r"from \$116 to \$250"
    assert md_safe("[click](http://evil)") == r"\[click\](http://evil)"


def test_only_web_links_are_allowed():
    assert safe_url("javascript:alert(1)") == ""
    assert safe_url("") == ""
    assert safe_url("https://[bad/x") == ""
    assert safe_url("https://x.com/a_(b)?q=1") == "https://x.com/a_%28b%29?q=1"


def test_public_report_shortens_live_articles_only():
    long = "word " * 500
    r = {"articles": [{"text": long}, {"text": long, "mock": True}]}
    out = public_report(r)
    assert len(out["articles"][0]["text"].split()) < 70
    assert out["articles"][1]["text"] == long
    assert r["articles"][0]["text"] == long  # the original is untouched
    assert excerpt("short text") == "short text"


def test_report_store_expires_limits_and_copies():
    now = [0]
    s = ReportStore(ttl=10, max_entries=2, clock=lambda: now[0])
    s.put("a", {"x": 1})
    s.get("a")["x"] = 99
    assert s.get("a") == {"x": 1}
    s.put("b", 2)
    s.put("c", 3)
    assert s.get("a") is None and s.get("c") == 3
    now[0] = 11
    assert s.get("c") is None
