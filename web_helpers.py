# web_helpers.py
"""Small helpers for showing text from the web safely in the Streamlit app."""
import copy
import re
import threading
import time
from urllib.parse import quote, urlsplit

EXCERPT_WORDS = 60


def md_safe(text: str) -> str:
    """Escape Markdown so article text shows as written. Without this,
    "$116 ... $250" is drawn as a maths formula, and a headline containing
    [link](...) syntax would become a real link."""
    return re.sub(r"([\\`*_\[\]$~<>#|])", r"\\\1", text or "")


def safe_url(url: str) -> str:
    """The URL if it is an ordinary web link (safe inside Markdown), else ''."""
    if urlsplit(url or "").scheme not in ("http", "https"):
        return ""
    return quote(url, safe=":/?#@!$&'*+,;=%-._~")


def excerpt(text: str, words: int = EXCERPT_WORDS) -> str:
    parts = (text or "").split()
    return " ".join(parts[:words]) + (" ..." if len(parts) > words else "")


def public_report(report: dict) -> dict:
    """Copy of a report without full article texts. The articles belong to their
    publishers, so a public page may show a short excerpt and a link, not a copy."""
    out = copy.deepcopy(report)
    for a in out["articles"]:
        if not a.get("mock"):
            a["text"] = excerpt(a["text"])
    return out


class ReportStore:
    """Finished reports shared by all visitors, plus a lock so only one report is
    built at a time. Two BART runs at once would double the load on a small host."""

    def __init__(self, ttl: float = 900, max_entries: int = 20, clock=time.time):
        self.lock = threading.Lock()
        self._ttl, self._max, self._clock, self._items = ttl, max_entries, clock, {}

    def get(self, key):
        made, value = self._items.get(key, (None, None))
        if made is None or self._clock() - made > self._ttl:
            return None
        return copy.deepcopy(value)

    def put(self, key, value):
        self._items.pop(key, None)
        while len(self._items) >= self._max:
            self._items.pop(next(iter(self._items)))  # oldest first
        self._items[key] = (self._clock(), copy.deepcopy(value))
