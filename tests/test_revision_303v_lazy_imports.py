"""303v (agreed 2026-12-11, as preparation for Azure): packages that most
processes never use are imported where they are used, not at start-up.
Importing JBGHandler took 9.6 s on Windows; lexicalrichness (with TextBlob,
NLTK and matplotlib) took 4.6 s and IPython 1.4 s of it. The server checks at
start, without importing them, that the text-statistics packages are installed,
and Settings -> Server says when one is not."""
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
LAZY = ("lexicalrichness", "textblob", "nltk", "matplotlib", "IPython")


def test_the_server_starts_without_them():
    code = ("import sys; sys.path.insert(0, %r); import JBGHandler, JBGFastAPIServer, "
            "JBGRunWorker; print(','.join(m for m in %r if m in sys.modules))" % (str(SRC), LAZY))
    loaded = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True,
                            check=True, cwd=SRC).stdout.strip()
    assert loaded == ""


def _handler(logged):
    from JBGHandler import DatasetHandler
    config = SimpleNamespace(use_stop_words=lambda: False, should_hex_encode=lambda: False)
    logger = SimpleNamespace(
        print_key_value_pair=lambda key, value, *a, **k: logged.append((key, value)),
        print_warning=lambda text, *a, **k: logged.append(("WARNING", text)),
        print_info=lambda *a, **k: None, print_progress=lambda *a, **k: None)
    handler = DatasetHandler.__new__(DatasetHandler)
    handler.handler = SimpleNamespace(config=config, logger=logger)
    return handler


TEXTS = np.array(["the cat sat on the mat", "a dog ran in the park", "the cat ran"])


def test_the_text_statistic_is_logged_as_before():
    pytest.importorskip("lexicalrichness")
    from lexicalrichness import LexicalRichness
    logged = []
    _handler(logged).get_count_vectorizer_from_dataset(None, TEXTS)
    expected = LexicalRichness(" ".join(TEXTS))
    assert ("#Words, #Terms and TTR for original text is",
            "{0}, {1}, {2:5.2f} %".format(expected.words, expected.terms,
                                          100 * float(expected.ttr))) in logged


def test_a_missing_package_gives_a_warning_and_the_run_goes_on(monkeypatch):
    import builtins
    real = builtins.__import__

    def refuse(name, *args, **kwargs):
        if name == "lexicalrichness":
            raise ImportError("No module named 'lexicalrichness'")
        return real(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", refuse)
    logged = []
    vectorizer = _handler(logged).get_count_vectorizer_from_dataset(None, TEXTS)
    assert vectorizer is not None
    assert ("WARNING", "Could not calculate lexical richness: No module named 'lexicalrichness'") \
        in logged


def test_the_check_finds_a_missing_package_without_importing(monkeypatch):
    import importlib.util
    import JBGServerSettings
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a: None if name == "textblob" else real(name, *a))
    assert JBGServerSettings.missing_packages() == ("textblob",)
    assert JBGServerSettings.LAZY_PACKAGES == ("lexicalrichness", "textblob", "nltk")


def test_settings_says_when_one_is_missing(monkeypatch):
    import JBGServerSettings
    from JBGMetadataStore import MetadataStoreSettings
    from JBGSQLServer import SQLServerSettings
    monkeypatch.setattr(JBGServerSettings, "missing_packages", lambda: ("nltk",))
    rows = JBGServerSettings.server_settings_overview(
        MetadataStoreSettings(sqlite_path=Path("jobs.sqlite")), SQLServerSettings(),
        data_root=None, max_runs=1, worker_cap=1, cpus=1, memory_bytes=None)
    row = next(r for r in rows if r.group == "Packages")
    assert (row.label, row.value, row.warning) == (
        "nltk", "not installed", JBGServerSettings.MISSING_PACKAGE_WARNING)
    monkeypatch.setattr(JBGServerSettings, "missing_packages", lambda: ())
    rows = JBGServerSettings.server_settings_overview(
        MetadataStoreSettings(sqlite_path=Path("jobs.sqlite")), SQLServerSettings(),
        data_root=None, max_runs=1, worker_cap=1, cpus=1, memory_bytes=None)
    assert not [r for r in rows if r.group == "Packages"]


def test_the_server_says_so_at_start():
    source = (SRC / "JBGFastAPIServer.py").read_text(encoding="utf-8")
    assert "for package in missing_packages():" in source
    assert "is not installed; runs will log a" in source


def test_the_imports_moved_where_they_are_used():
    handler = (SRC / "JBGHandler.py").read_text(encoding="utf-8")
    assert "\nfrom lexicalrichness import" not in handler
    assert "            from lexicalrichness import LexicalRichness\n" in handler
    helpers = (SRC / "Helpers.py").read_text(encoding="utf-8")
    assert "\nimport IPython" not in helpers
    regressor = (SRC / "JBGDarkNumberCorrectionRegressor.py").read_text(encoding="utf-8")
    assert "\nimport matplotlib" not in regressor
    assert "        import matplotlib.pyplot as plt" in regressor


def test_the_texts_are_swedish():
    import JBGServerSettings
    import JBGWebUI
    catalog = JBGWebUI.translator("sv")
    for text in ("Packages", "not installed", JBGServerSettings.MISSING_PACKAGE_WARNING):
        assert catalog(text) != text, text


def test_the_backlog():
    backlog = (ROOT / "BACKLOG.md").read_text(encoding="utf-8")
    assert "check whether\n  `libiomp5md.dll` still loads" not in backlog
    assert "In the version after 303o's: stop reading the settings names" in backlog
