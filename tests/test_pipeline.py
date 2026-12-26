"""End-to-end pipeline with the two models stubbed out (fast, no downloads)."""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pipeline
from daily_summary import generate_daily_summary
from fetch_news import MOCK_ARTICLES


def test_pipeline_with_fake_models(monkeypatch):
    monkeypatch.setattr(pipeline, "summarize_articles",
                        lambda texts, progress=None: [(t.split(". ")[0] + ".", "bart") for t in texts])
    monkeypatch.setattr(pipeline, "analyze_all_sentiments",
                        lambda arts: [{"label": "POSITIVE", "score": 0.5, "confidence": 0.7,
                                       "probs": {}} for _ in arts])

    report = pipeline.run_pipeline(articles=[dict(a) for a in MOCK_ARTICLES])

    assert report["filter_stats"]["fetched"] == len(MOCK_ARTICLES)
    assert len(report["articles"]) >= 8  # sample articles are all market news
    a = report["articles"][0]
    assert a["title"] and a["summary"] and a["sentiment"]["label"] == "POSITIVE"
    assert report["insight"]["mood"] == "positive"
    md = generate_daily_summary(report)
    assert "StockN daily briefing" in md and a["title"] in md


def test_command_line_output_can_go_to_a_file(tmp_path):
    # Windows uses cp1252 for files, which has no rupee sign.
    code = ("import main, pipeline; pipeline.get_news_articles = lambda *a, **k: "
            "[{'title': 'Order worth \\u20b95,000 crore', 'text': 'Too short.'}]; main.main(['--no-save'])")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(tmp_path / "out.txt", "wb") as f:
        done = subprocess.run([sys.executable, "-c", code], cwd=root, stdout=f, stderr=subprocess.PIPE,
                              env={**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"})
    assert done.returncode == 0, done.stderr.decode()[-300:]


def test_folder_check_works_for_visitors_at_the_same_time(monkeypatch, tmp_path):
    import save_output
    monkeypatch.setattr(save_output.config, "OUTPUT_DIR", str(tmp_path))
    with ThreadPoolExecutor(8) as pool:
        assert set(pool.map(lambda _: save_output._output_dir(), range(200))) == {str(tmp_path)}
