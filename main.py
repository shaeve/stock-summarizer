# main.py
"""Command-line entry point.

    python main.py                      # market-wide report
    python main.py --topic "Reliance"   # one company or sector
    python main.py --mock               # built-in sample articles, no internet needed
"""
import argparse
import sys

import config
from daily_summary import generate_daily_summary
from pipeline import run_pipeline
from save_output import save_report


def main(argv=None):
    p = argparse.ArgumentParser(description="StockN: market news summaries with tone (BART + FinBERT)")
    p.add_argument("--num", type=int, default=config.DEFAULT_NUM_ARTICLES,
                   help="articles to fetch (default %(default)s)")
    p.add_argument("--stories", type=int, default=config.MAX_STORIES,
                   help="most stories to summarise (default %(default)s)")
    p.add_argument("--topic", default=None, help="company, ticker or sector to focus on")
    p.add_argument("--mock", action="store_true", help="use the built-in sample articles")
    p.add_argument("--no-save", action="store_true", help="do not write outputs/")
    args = p.parse_args(argv)

    report = run_pipeline(num_articles=args.num, topic=args.topic, use_mock=args.mock,
                          max_stories=args.stories)
    md = generate_daily_summary(report)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    print("\n" + "=" * 70 + "\n" + md + "\n" + "=" * 70)

    t = report["timings"]
    if "total_s" in t:
        print(f"Time: fetch {t['fetch_s']:.1f}s, summarise {t['summarize_s']:.1f}s, "
              f"sentiment {t['sentiment_s']:.1f}s, total {t['total_s']:.1f}s")
    if report["articles"] and not args.no_save:
        save_report(report, md)
    return report


if __name__ == "__main__":
    main()
