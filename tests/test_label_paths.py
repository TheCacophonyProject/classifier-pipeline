import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pytest

pytest.importorskip("tensorflow")  # ml_tools.interpreter imports it

from ml_tools import interpreter


def offline():
    raise ConnectionError("no network")


def test_downloaded_mappings_are_preferred(monkeypatch):
    monkeypatch.setattr(interpreter, "dl_mappings", lambda: json.dumps({"x": "all.x"}))
    assert interpreter.get_mappings() == {"x": "all.x"}


def test_bundled_copy_is_used_when_download_fails(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # no earlier download in the working directory
    monkeypatch.setattr(interpreter, "dl_mappings", offline)
    mappings = interpreter.get_mappings()
    assert mappings["possum"].startswith("all.")


def test_earlier_download_is_used_when_download_fails(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "label_paths.json").write_text(json.dumps({"x": "all.x"}))
    monkeypatch.setattr(interpreter, "dl_mappings", offline)
    assert interpreter.get_mappings() == {"x": "all.x"}
