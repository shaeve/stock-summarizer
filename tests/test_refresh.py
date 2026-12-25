import sys
import weakref

import refresh


def _project(monkeypatch, tmp_path):
    """A stand-in project folder with one module, already imported."""
    monkeypatch.setattr(refresh, "ROOT", str(tmp_path))
    monkeypatch.setattr(sys, "stockn_version", None, raising=False)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "sample_settings", raising=False)
    (tmp_path / "sample_settings.py").write_text("VALUE = 1\n")
    import sample_settings
    return tmp_path / "sample_settings.py"


def test_old_modules_are_dropped_when_a_file_changes(monkeypatch, tmp_path):
    file = _project(monkeypatch, tmp_path)
    assert refresh.forget_old_modules()  # loaded before we were watching, so it can't be trusted
    import sample_settings
    assert not refresh.forget_old_modules() and "sample_settings" in sys.modules

    file.write_text("VALUE = 1\nNEW = 22\n")
    assert refresh.forget_old_modules()
    import sample_settings
    assert sample_settings.NEW == 22


def test_other_modules_are_left_alone(monkeypatch, tmp_path):
    _project(monkeypatch, tmp_path)
    before = {"json", "refresh", "pytest"}
    refresh.forget_old_modules()
    assert before <= set(sys.modules)


def test_old_models_are_let_go(monkeypatch, tmp_path):
    file = _project(monkeypatch, tmp_path)
    file.write_text("from functools import lru_cache\nclass Model: pass\n@lru_cache\ndef load(): return Model()\n")
    refresh.forget_old_modules()
    import sample_settings
    load, model = sample_settings.load, weakref.ref(sample_settings.load())  # "load" is still held, as in the app

    file.write_text(file.read_text() + "# changed\n")
    refresh.forget_old_modules()
    assert model() is None and load.cache_info().currsize == 0
