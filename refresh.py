"""Loads the project's modules again after an update, without restarting the server.

Streamlit reads app.py on every visit, but it only watches the other files while someone has the
page open. An update that arrives in between would leave a new app.py running on old modules.
"""
import functools
import gc
import glob
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))


def version() -> tuple:
    """Name, time and size of every code and model file; changes when any of them does."""
    files = glob.glob(os.path.join(ROOT, "*.py")) + glob.glob(os.path.join(ROOT, "model", "*.safetensors"))
    return tuple((f, s.st_mtime_ns, s.st_size) for f in sorted(files) for s in [os.stat(f)])


def release_models():
    """Empty this project's lru_caches, which hold the AI models. Otherwise the old models stay in
    memory next to the new ones, and that is more than a free host has."""
    for f in gc.get_objects():
        if type(f) is functools._lru_cache_wrapper:
            code = getattr(f.__wrapped__, "__code__", None)
            if code and os.path.dirname(code.co_filename) == ROOT:
                f.cache_clear()


def forget_old_modules() -> bool:
    """Drop this project's modules if the files changed, so the next import reads the new ones."""
    now = version()
    if now == getattr(sys, "stockn_version", None):  # kept in sys, which outlives every module here
        return False
    sys.stockn_version = now  # first, so that a visitor arriving now doesn't do it a second time
    old = [name for name, m in list(sys.modules.items())
           if name not in ("__main__", __name__) and os.path.dirname(getattr(m, "__file__", None) or "") == ROOT]
    for name in old:
        sys.modules.pop(name, None)
    release_models()
    gc.collect()
    return bool(old)
