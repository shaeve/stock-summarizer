# scheduler.py
"""Run the pipeline on a fixed interval.

    python scheduler.py --hours 24          # once a day, forever
    python scheduler.py --hours 0.02 --runs 2   # quick demo: two runs about a minute apart

For real deployments prefer the OS scheduler (Windows Task Scheduler or cron)
calling `python main.py`, so a crash or reboot does not stop the schedule.
"""
import argparse
import time
import traceback

from main import main as run_once


def run_daily(interval_hours: float = 24, runs: int | None = None, topic: str | None = None):
    done = 0
    while runs is None or done < runs:
        print(f"\n[scheduler] run {done + 1} at {time.strftime('%Y-%m-%d %H:%M:%S')}")
        try:
            run_once(["--topic", topic] if topic else [])
        except Exception:
            traceback.print_exc()  # one failed run must not kill the scheduler
        done += 1
        if runs is not None and done >= runs:
            break
        print(f"[scheduler] sleeping {interval_hours} h")
        time.sleep(interval_hours * 3600)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--hours", type=float, default=24)
    p.add_argument("--runs", type=int, default=None, help="stop after N runs (default: never)")
    p.add_argument("--topic", default=None)
    a = p.parse_args()
    run_daily(a.hours, a.runs, a.topic)
