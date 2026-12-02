# save_output.py
"""Save each run as Markdown (to read) and JSON (for the History view)."""
import json
import os
import tempfile
from datetime import datetime

import config


def _output_dir() -> str:
    """outputs/ if writable, else the system temp dir (read-only hosts such as
    Streamlit Cloud). The old check `os.path.exists('/tmp')` is true on every
    Linux/Mac machine, so local runs there never wrote to outputs/."""
    for folder in (config.OUTPUT_DIR, os.path.join(tempfile.gettempdir(), "stock_outputs")):
        try:
            os.makedirs(folder, exist_ok=True)
            probe = os.path.join(folder, ".write_test")
            with open(probe, "w") as f:
                f.write("ok")
            os.remove(probe)
            return folder
        except OSError:
            continue
    return ""


def save_report(report: dict, markdown: str) -> str:
    """Write <timestamp>.md and <timestamp>.json. Returns the .md path ('' on failure)."""
    folder = _output_dir()
    if not folder:
        print("Could not find a writable output folder.")
        return ""
    stamp = datetime.fromisoformat(report["generated_at"]).strftime("%Y-%m-%d_%H%M%S")
    md_path = os.path.join(folder, f"{stamp}.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(markdown)
    with open(os.path.join(folder, f"{stamp}.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"Saved {md_path}")
    return md_path


def save_summary(summary: str) -> str:
    """Plain-text save kept for backward compatibility."""
    folder = _output_dir()
    if not folder:
        return ""
    path = os.path.join(folder, datetime.now().strftime("%Y-%m-%d.txt"))
    with open(path, "w", encoding="utf-8") as f:
        f.write(summary)
    return path


def load_history(limit: int = 60) -> list:
    """Past reports (newest first) as small dicts for the trend chart."""
    folder = _output_dir()
    if not folder:
        return []
    rows = []
    for name in sorted(os.listdir(folder), reverse=True):
        if not name.endswith(".json"):
            continue
        try:
            with open(os.path.join(folder, name), encoding="utf-8") as f:
                r = json.load(f)
            ins = r.get("insight", {})
            rows.append({
                "generated_at": r["generated_at"],
                "topic": r.get("topic", ""),
                "source": r.get("data_source", ""),
                "articles": ins.get("total", 0),
                "mood": ins.get("mood", ""),
                "score": ins.get("score", 0.0),
                "file": name,
            })
        except (OSError, ValueError, KeyError):
            continue
        if len(rows) >= limit:
            break
    return rows
