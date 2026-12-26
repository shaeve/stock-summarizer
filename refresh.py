"""Loads the project's modules again after an update, without restarting the server.

Streamlit reads app.py on every visit, but it only watches the other files while someone has the
page open. An update that arrives in between would leave a new app.py running on old modules.
"""
import ctypes
import functools
import gc
import glob
import os
import sys
import threading

ROOT = os.path.dirname(os.path.abspath(__file__))


def one_at_a_time() -> threading.Lock:
    """The lock held while a report is built. It is kept in sys, so an update can't replace it:
    two reports at once, on old and new modules, load every model twice."""
    return sys.__dict__.setdefault("stockn_lock", threading.Lock())


def version() -> tuple:
    """Name, time and size of every code and model file; changes when any of them does."""
    files = glob.glob(os.path.join(ROOT, "*.py")) + glob.glob(os.path.join(ROOT, "model", "*.safetensors"))
    return tuple((f, s.st_mtime_ns, s.st_size) for f in sorted(files) for s in [os.stat(f)])


def must_wait() -> bool:
    """Is there an update that has to wait for a report being built?"""
    return one_at_a_time().locked() and version() != getattr(sys, "stockn_version", None)


def release_models():
    """Empty this project's lru_caches, which hold the AI models. Otherwise the old models stay in
    memory next to the new ones, and that is more than a free host has."""
    for f in gc.get_objects():
        if type(f) is functools._lru_cache_wrapper:
            code = getattr(f.__wrapped__, "__code__", None)
            if code and os.path.dirname(code.co_filename) == ROOT:
                f.cache_clear()


def give_back_memory():
    """Return freed memory to the system. Linux otherwise keeps much of it, and a host counts it as used."""
    gc.collect()
    if sys.platform == "linux":
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (OSError, AttributeError):  # a Linux without glibc
            pass


def forget_old_modules() -> bool:
    """Drop this project's modules if the files changed, so the next import reads the new ones.

    Waits for a report that is being built, which would otherwise load the old models again."""
    if version() == getattr(sys, "stockn_version", None):  # kept in sys, which outlives every module here
        return False
    with one_at_a_time():
        now = version()
        if now == getattr(sys, "stockn_version", None):  # another visitor did it while we waited
            return False
        old = [name for name, m in list(sys.modules.items())
               if name not in ("__main__", __name__) and os.path.dirname(getattr(m, "__file__", None) or "") == ROOT]
        for name in old:
            sys.modules.pop(name, None)
        release_models()
        give_back_memory()
        sys.stockn_version = now
        return bool(old)
