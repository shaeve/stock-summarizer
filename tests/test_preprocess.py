from preprocess import (clean_text, deduplicate, filter_articles, has_negative_content,
                        is_financial_news, strip_boilerplate)

FIN = ("Shares of Infosys rose 4% after quarterly earnings beat estimates. Analysts debated "
       "whether the rally can last as investors returned to IT stocks together with funds. "
       "The Nifty IT index closed higher for a third straight session on strong volume.")


def test_whole_word_matching_keeps_real_market_news():
    # "whether"/"together" contain "eth"; this article used to be rejected as crypto
    assert not has_negative_content(FIN)
    assert not has_negative_content("Transport stocks fell while bearing makers rallied.")


def test_crypto_still_blocked():
    assert has_negative_content("Bitcoin jumped 5% as crypto funds saw inflows.")
    assert has_negative_content("ETH rallied as investors bought tokens.")


def test_financial_needs_two_distinct_keywords():
    assert is_financial_news(FIN)
    assert not is_financial_news("The film festival opened with a gala on Friday night.")


def test_live_false_positives_rejected():
    # Real articles that passed the old filter
    bail = ("A judge conditionally granted the rapper's bail, pending additional financial guarantees. "
            "The judge still needs to approve a finalized bond package. His earnings were not discussed.")
    assert not is_financial_news(bail, "Lil Durk's Bail Request Conditionally Granted by Judge")
    books = "Each month she shares a list of new books. December is a light month; readers can share picks."
    assert not is_financial_news(books, "December Reads for the Rest of Us")
    # No keyword in the headline, but dense with market terms: keep
    cfo = ("The CFO addressed investors at a conference. Quarterly revenue beat estimates and earnings "
           "guidance was raised. The company said it is cooperating with the SEC.")
    assert is_financial_news(cfo, "Nvidia CFO speaks up about recent leadership tumult")


def test_clean_text_unescapes_entities():
    assert "S&P 500" in clean_text("The S&amp;P 500 rose [+1234 chars]")
    assert "chars]" not in clean_text("The S&amp;P 500 rose [+1234 chars]")


def test_boilerplate_sentence_dropped_not_article():
    out = strip_boilerplate("Stocks rose today. Subscribe now to our newsletter. Banks led gains.")
    assert out == "Stocks rose today. Banks led gains."


def test_near_duplicates_removed():
    a = {"title": "Infosys jumps", "text": FIN}
    b = {"title": "Infosys jumps", "text": FIN.replace("4%", "4.1%")}
    c = {"title": "Oil", "text": "Brent crude rose to $90 as OPEC cut output. Energy stocks gained."}
    assert len(deduplicate([a, b, c])) == 2


def test_filter_stats_add_up():
    arts = [{"title": "x", "text": FIN},
            {"title": "y", "text": "Too short."},
            {"title": "z", "text": "Bitcoin " * 40 + ". More bitcoin. Even more."}]
    kept, stats = filter_articles(arts)
    assert len(kept) == stats["kept"] == 1
    assert stats["too_short"] == 1 and stats["off_topic"] == 1


def test_one_lifestyle_word_and_its_plural_count_once():
    assert not has_negative_content("The hotel group beat estimates as revenue at its hotels grew.")
    assert has_negative_content("A hotel with a restaurant.")


def test_boilerplate_is_matched_as_whole_words():
    kept = "The market primed for gains. Google said advertisement revenue rose 10%."
    assert strip_boilerplate(kept) == kept
    assert strip_boilerplate("Read this on ET Prime. Shares rose. Story continues below Advertisement.") == "Shares rose."
