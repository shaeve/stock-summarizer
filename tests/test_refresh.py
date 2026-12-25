import sys

import refresh


def _project(monkeypatch, tmp_path):
    """A stand-in project folder with one module, already imported."""
    monkeypatch.setattr(refresh, "ROOT", str(tmp_path))
    monkeypatch.setattr(refresh, "_loaded", None)
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "sample_settings.py").write_text("VALUE = 1\n")
    import sample_settings
    monkeypatch.setitem(sys.modules, "sample_settings", sample_settings)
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
