"""303i: App Service code deployment (workflow, startup.sh, requirements-azure.txt)."""
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NEURAL_AND_TESTS = {"torch", "skorch", "scikeras", "tensorflow", "jax", "optax", "flax", "pytest"}


def requirement_lines(name):
    return [line.strip() for line in (ROOT / name).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")]


def package(line):
    return re.split(r"[<>=!~ \[;]", line, maxsplit=1)[0].lower()


def test_azure_requirements_are_requirements_txt_without_the_neural_networks():
    azure = requirement_lines("requirements-azure.txt")
    assert azure[:2] == ["-c constraints-tested.txt", "-r requirements-fastapi.txt"]
    expected = [line for line in requirement_lines("requirements.txt")
                if package(line) not in NEURAL_AND_TESTS]
    assert azure[2:] == expected
    assert not {package(line) for line in azure[2:]} & NEURAL_AND_TESTS


def test_startup_runs_one_server_process():
    script = (ROOT / "startup.sh").read_text(encoding="utf-8")
    assert script.startswith("#!/bin/bash\n") and "\r" not in script
    assert script.rstrip().endswith("exec python src/JBGServe.py")
    assert "gunicorn" not in script.split("\n# One process", 1)[0] and "--workers" not in script
    attributes = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert "*.sh text eol=lf" in attributes


def test_the_workflow():
    workflow = (ROOT / ".github" / "workflows" / "azure-deploy-jbg-dev.yml").read_text(encoding="utf-8")
    for needed in ("runs-on: self-hosted", "python-version: '3.13'", "workflow_dispatch:",
                   "cp requirements-azure.txt requirements.txt", "build_info.json",
                   "auth-type: IDENTITY", "azure/webapps-deploy@v3", "REPLACE_ME-app-name",
                   "'.env'", "'tests/*'"):
        assert needed in workflow, needed
    # Deploying on every push stays off until the app exists.
    assert "  # push:" in workflow and "\n  push:" not in workflow
    yaml = pytest.importorskip("yaml")
    document = yaml.safe_load(workflow)
    assert set(document["jobs"]) == {"build", "deploy"}


def test_the_container_route_is_gone():
    assert not (ROOT / "Dockerfile").exists() and not (ROOT / ".dockerignore").exists()
    source = (ROOT / "src" / "JBGFastAPIServer.py").read_text(encoding="utf-8")
    assert 'environment.get("JBG_LOCAL_CONTAINER")' not in source


def test_build_info_file_gives_the_version_line(tmp_path):
    from JBGVersion import _build_info_file, get_build_identity
    (tmp_path / "build_info.json").write_text(json.dumps(
        {"commit": "0123456789abcdef0123", "branch": "dev", "tag": ""}), encoding="utf-8")
    identity = _build_info_file(tmp_path)
    assert identity.commit == "0123456789ab" and identity.branch == "dev" and identity.tag is None
    assert identity.repository_label == "Git: dev @ 0123456789ab"
    assert get_build_identity(tmp_path).commit == "0123456789ab"      # no .git here
    (tmp_path / "build_info.json").write_text("not json", encoding="utf-8")
    assert _build_info_file(tmp_path).commit is None
    assert "build_info.json" in (ROOT / ".gitignore").read_text(encoding="utf-8")


def test_data_root_accepts_the_home_folder():
    from JBGFastAPIServer import data_root
    assert data_root({"JBG_DATA_ROOT": "~/jbgdata"}) == Path.home() / "jbgdata"
    assert data_root({"JBG_DATA_ROOT": ""}) is None


def test_the_deployment_document():
    guide = (ROOT / "docs" / "deployment" / "azure.md").read_text(encoding="utf-8")
    for needed in ("startup.sh", "requirements-azure.txt", "SCM_DO_BUILD_DURING_DEPLOYMENT",
                   "One instance only", "/api/health", "`~/jbgdata`", "JBG_AUTHENTICATION",
                   "JBG_ENTRA_TENANT_ID", "Run\nworkflow", "migrate_metadata_store.py",
                   "## 6. Checklist", "odbcinst -q -d"):
        assert needed in guide, needed
    assert "docker" not in guide.lower()
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "docs/deployment/azure.md" in readme and "Dockerfile" not in readme
