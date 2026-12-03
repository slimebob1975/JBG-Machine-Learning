"""303l: the Training tab's checklist says it concerns the next run."""
from pathlib import Path

import pytest

pytest.importorskip("fastapi")

from test_revision_288a_project_runs import _client  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_heading_in_both_languages(tmp_path):
    with _client(tmp_path) as client:
        project = client.post("/api/projects", json={"name": "P", "source": "csv"}).json()["project_id"]
        client.post(f"/ui/projects/{project}/open")
        swedish = client.get("/ui/run").text
        client.post("/ui/settings", data={"language": "en"})
        english = client.get("/ui/run").text
    assert "<h2>Att göra innan ny körning läggs till</h2>" in swedish
    assert "<h2>To do before you add a new run</h2>" in english
    assert "Före körningen" not in swedish and "Before the run" not in english


def test_guides_use_the_new_heading():
    assert "**Att göra innan ny körning läggs till**" in (ROOT / "docs" / "user_guide.sv.md").read_text(encoding="utf-8")
    assert "**To do before you add a new run**" in (ROOT / "docs" / "user_guide.en.md").read_text(encoding="utf-8")
