"""Loads the project's modules again after an update, without restarting the server.

Streamlit reads app.py on every visit, but it only watches the other files while someone has the
page open. An update that arrives in between would leave a new app.py running on old modules.
"""
import gc
import glob
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
_loaded = None  # what the files looked like when their modules were last loaded


def version() -> tuple:
    """Name, time and size of every code and model file; changes when any of them does."""
    files = glob.glob(os.path.join(ROOT, "*.py")) + glob.glob(os.path.join(ROOT, "model", "*.safetensors"))
    return tuple((f, s.st_mtime_ns, s.st_size) for f in sorted(files) for s in [os.stat(f)])


def forget_old_modules() -> bool:
    """Drop this project's modules if the files changed, so the next import reads the new ones."""
    global _loaded
    now = version()
    if now == _loaded:
        return False
    _loaded = now  # first, so that a visitor arriving now doesn't do it a second time
    old = [name for name, m in list(sys.modules.items())
           if name not in ("__main__", __name__) and os.path.dirname(getattr(m, "__file__", None) or "") == ROOT]
    for name in old:
        sys.modules.pop(name, None)
    gc.collect()  # frees the old models before the new ones load
    return bool(old)
