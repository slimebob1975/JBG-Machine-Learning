"""303f (Azure step 3): optional neural networks. (303i: the container image was replaced.)"""
import re
from pathlib import Path

import pytest

import JBGMeta
from JBGMeta import Algorithm, Library

ROOT = Path(__file__).resolve().parents[1]
NEURAL = ("TORA", "TORS", "TOTA", "TOTS", "TOSA", "TOSS", "KERA", "FLAX")


@pytest.fixture
def without_neural(monkeypatch):
    """A server image built without PyTorch, TensorFlow and JAX."""
    monkeypatch.setattr(JBGMeta, "library_installed",
                        lambda name: name not in ("TORCH", "KERAS", "FLAX"))


def test_availability_follows_the_library(without_neural):
    assert [code for code in NEURAL if Algorithm[code].available] == []
    assert Algorithm.LRN.available and Algorithm.MLPC.available and Algorithm.ABC.available
    assert not Library.TORCH.installed and Library.SCIKIT.installed


def test_finding_packages_imports_nothing(monkeypatch):
    import importlib.util
    asked = []
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: asked.append(name) or None)
    JBGMeta.library_installed.cache_clear()
    try:
        assert JBGMeta.library_installed("TORCH") is False
        assert JBGMeta.library_installed("SCIKIT") is True
    finally:
        JBGMeta.library_installed.cache_clear()
    assert asked == ["torch"]


def test_all_means_every_installed_algorithm(without_neural):
    from Config import Config
    payload = {"mode": {"algorithm": ["ALL"], "undersamplers": ["NOUS"]}}
    Config._expand_all_codes(payload)
    chosen = payload["mode"]["algorithm"]
    assert "LRN" in chosen and not set(NEURAL) & set(chosen)


def test_the_form_marks_missing_algorithms(without_neural):
    from JBGConfigSchema import configuration_schema
    from JBGConfigurationService import _server_template
    from JBGWebUI import translator
    schema = configuration_schema("csv", translator("sv"), _server_template())
    field = next(f for f in schema["fields"] if f["key"] == "mode.algorithm")
    options = {o["value"]: o for o in field["options"]}
    assert options["TORA"]["unavailable"] and options["TORA"]["label"].endswith(
        " – inte installerad på den här servern")
    assert "unavailable" not in options["LRN"]
    grouped = {o["value"]: o for g in field["option_groups"] for o in g["options"]}
    assert grouped["KERA"]["unavailable"]


def test_the_configuration_page_disables_them(tmp_path, without_neural):
    from test_revision_292a_configuration_tab import _client, _create, _project_with_dataset
    with _client(tmp_path) as client:
        _project_with_dataset(client)
        configuration = _create(client)
        page = client.get(f"/ui/configuration?configuration={configuration}").text
    tora = re.search(r'<input type="checkbox" name="f:mode.algorithm" value="TORA"[^>]*>', page).group(0)
    lrn = re.search(r'<input type="checkbox" name="f:mode.algorithm" value="LRN"[^>]*>', page).group(0)
    assert "disabled" in tora and "checked" not in tora and "disabled" not in lrn
    assert 'class="check unavailable"' in page


def test_the_run_check_stops_a_configuration_naming_them(without_neural):
    from JBGWebUI import translator
    from JBGWebUIRun import PREFLIGHT, _unavailable_algorithms
    assert _unavailable_algorithms({"mode": {"algorithm": ["LRN", "TORA", "KERA"]}}) == ["TORA", "KERA"]
    assert _unavailable_algorithms({"mode": {"algorithm": ["LRN"]}}) == []
    assert _unavailable_algorithms({"mode": {"algorithm": "TORA"}}) == ["TORA"]
    check = next(entry for entry in PREFLIGHT if entry[0] == "algorithms")
    assert check[3] is True                                     # blocking
    assert translator("sv")(check[2]).startswith("Konfigurationen väljer neurala nätverk")


def test_the_engine_says_which_library_is_missing():
    from JBGAlgorithmFactories import _neural
    with pytest.raises(ImportError, match="PyTorch is not installed on this server"):
        _neural("jbg_no_such_module_303f", "NNClassifier3PL", "PyTorch")


def test_local_mode_needs_the_real_bind_address_to_be_loopback():
    from JBGFastAPIServer import _identity
    with pytest.raises(ValueError, match="loopback"):
        _identity("127.0.0.1", "developer", {"JBG_BIND_HOST": "0.0.0.0"})
    current, from_request, mode = _identity("127.0.0.1", "developer", {"JBG_BIND_HOST": "127.0.0.1"})
    assert from_request is None and current().principal_key.endswith("developer")
    with pytest.raises(ValueError, match="loopback"):     # 303i: no container escape hatch
        _identity("127.0.0.1", "developer", {"JBG_BIND_HOST": "0.0.0.0", "JBG_LOCAL_CONTAINER": "1"})
    serve = (ROOT / "src" / "JBGServe.py").read_text(encoding="utf-8")
    assert 'os.environ["JBG_BIND_HOST"] = chosen["host"]' in serve

# 303i: the Dockerfile, its filter and the container guide were replaced by the
# App Service code deployment; see test_revision_303i_app_service_deploy.py.
