"""301x (asked 2026-11-27): Azure step 1 (running as a service: JBGServe, the
data root, logging to standard output, the username without os.getlogin()),
and the dataset picture's points exported as a table."""
import io
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def test_host_and_port_from_the_environment():
    from JBGServe import log_config, settings
    assert settings({}) == {"host": "127.0.0.1", "port": 8000, "log_file": None}
    assert settings({"WEBSITE_SITE_NAME": "jbg", "PORT": "8181"})["host"] == "0.0.0.0"
    assert settings({"WEBSITE_SITE_NAME": "jbg", "WEBSITES_PORT": "9000"})["port"] == 9000
    assert settings({"JBG_HOST": "10.0.0.5", "JBG_PORT": "7000", "PORT": "1"}) == \
        {"host": "10.0.0.5", "port": 7000, "log_file": None}
    for bad in ({"JBG_PORT": "abc"}, {"JBG_PORT": "70000"}):
        with pytest.raises(SystemExit):
            settings(bad)
    config = log_config("server.log")
    assert config["handlers"]["console"]["stream"] == "ext://sys.stdout"
    assert config["loggers"]["uvicorn"]["handlers"] == ["console", "logfile"]
    assert log_config(None)["loggers"]["uvicorn"]["handlers"] == ["console"]


def test_the_workers_get_what_they_need():
    from JBGServe import SRC, prepare_environment
    env = {"PYTHONPATH": "/somewhere"}
    prepare_environment(env)
    assert env["PYTHONPATH"].split(os.pathsep) == [str(SRC), "/somewhere"]
    assert (env["PYTHONUTF8"], env["PYTHONIOENCODING"], env["PYTHONHASHSEED"]) == ("1", "utf-8", "0")
    prepare_environment(env)                                    # not added twice
    assert env["PYTHONPATH"].count(str(SRC)) == 1


def test_the_data_root_moves_the_defaults(tmp_path):
    from JBGFastAPIServer import DEFAULT_RUN_LOGS, ROOT as SERVER_ROOT, data_root, rebase
    from JBGMetadataStore import metadata_store_settings
    from JBGRunResults import DEFAULT_RESULTS_ROOT
    assert data_root({}) is None and data_root({"JBG_DATA_ROOT": "  "}) is None
    root = data_root({"JBG_DATA_ROOT": str(tmp_path)})
    assert rebase(DEFAULT_RUN_LOGS, root) == tmp_path / "logs" / "runs"
    assert rebase(DEFAULT_RESULTS_ROOT, root) == tmp_path / "output" / "runs"
    assert rebase(metadata_store_settings().sqlite_path, root).parent.parent == tmp_path / "output"
    assert rebase(tmp_path / "elsewhere", root) == tmp_path / "elsewhere"   # given paths kept
    assert rebase(DEFAULT_RUN_LOGS, None) == DEFAULT_RUN_LOGS


def test_the_server_uses_the_data_root(tmp_path, monkeypatch):
    # 301y (reported 2026-11-27): the store is given explicitly, a plain SQLite
    # store at its default place under the repository, so the test never reads
    # the developer's .env (which may name a real SQL Server metadata database)
    # and the data root moves it under tmp_path.
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from JBGFastAPIServer import create_server_app
    from JBGMetadataStore import MetadataStoreSettings
    from JBGSQLServer import SQLServerSettings
    monkeypatch.setenv("JBG_DATA_ROOT", str(tmp_path))
    with TestClient(create_server_app(settings=MetadataStoreSettings(),
                                      sql_server=SQLServerSettings(),
                                      dispatcher_options={"poll_seconds": 60})) as client:
        assert client.get("/api/health").status_code == 200
    assert (tmp_path / "output" / "run_jobs" / "jobs.sqlite").is_file()


def test_no_test_starts_the_server_with_the_real_settings():
    """301y: every test that starts the server gives it its own store settings,
    so no test can reach a real metadata database named in .env."""
    import re
    found = []
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        text = path.read_text(encoding="utf-8")
        for match in re.finditer(r"create_server_app\(", text):
            depth, end = 1, match.end()
            while depth and end < len(text):
                depth += {"(": 1, ")": -1}.get(text[end], 0)
                end += 1
            if "settings=" not in text[match.end():end]:
                found.append(f"{path.name}:{text[:match.start()].count(chr(10)) + 1}")
    assert found == []


def test_the_username_needs_no_terminal(monkeypatch):
    from Config import Config
    monkeypatch.setattr(os, "getlogin", lambda: (_ for _ in ()).throw(OSError("no terminal")))
    assert Config.get_username()
    import getpass
    monkeypatch.setattr(getpass, "getuser", lambda: (_ for _ in ()).throw(KeyError("none")))
    monkeypatch.setenv("USERNAME", "kalle")
    assert Config.get_username() == "kalle"


def test_the_points_are_exported(tmp_path):
    pytest.importorskip("fastapi")
    from openpyxl import load_workbook
    from test_revision_288a_project_runs import _client, _setup
    from test_revision_301a_share_sliders import IMBALANCED
    with _client(tmp_path) as client:
        project, dataset, _ = _setup(client, data=IMBALANCED)
        client.post(f"/ui/projects/{project}/open")
        page = client.get(f"/ui/dataset?dataset={dataset}&view=visualisation").text
        url = (f"/ui/dataset/{dataset}/visualisation-export?method=pca&clusters=2&sample_size=100"
               "&sampling=first&outliers=lof&outlier_share=5")
        xlsx = client.get(url)
        client.post("/ui/settings", data={"export_format": "csv"})
        csv = client.get(url)
    assert f'data-base="/ui/dataset/{dataset}/visualisation-export"' in page
    book = load_workbook(io.BytesIO(xlsx.content))
    assert book.sheetnames == ["Information", "Punkter"]
    info = {r[0].value: r[1].value for r in book["Information"].iter_rows()}
    assert info["Dataset"] == "Data" and info["Metod"] == "PCA" and info["Kluster (K-means)"] == 2
    header = [c.value for c in book["Punkter"][1]]
    assert header[:6] == ["Axel 1", "Axel 2", "Klass", "Kluster", "Avvikelse", "Avvikelsepoäng"]
    assert book["Punkter"].max_row == 21                               # 20 points
    text = csv.content.decode("utf-8-sig")
    assert text.startswith("Information\r\n") and "\r\nPunkter\r\n" in text


def test_the_script_and_readme():
    script = (ROOT / "src" / "web" / "static" / "jbg.js").read_text(encoding="utf-8")
    assert 'var points = box.querySelector("[data-viz-export]");' in script
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "`python src/JBGServe.py`" in readme and "`JBG_DATA_ROOT`" in readme
