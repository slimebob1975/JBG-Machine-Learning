"""302j: configuration portability controls use the existing owner-bound API."""
from pathlib import Path
from urllib.parse import urlencode

import pytest
from jinja2 import Environment, FileSystemLoader, select_autoescape

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "src/web"


def _controls(selected=None, tab="configuration"):
    from starlette.datastructures import URL
    env = Environment(loader=FileSystemLoader(WEB / "templates"), autoescape=select_autoescape())
    url = URL("http://testserver/ui/configuration?configuration=config-id")
    from types import SimpleNamespace
    return env.get_template("_export.html").render(
        current_tab=tab, active_project={"project_id": "project-id"}, selected=selected,
        schema={"fields": [1]} if selected else None, can_export=bool(selected),
        request=SimpleNamespace(url=url), export_format="xlsx", _=lambda s: s)


def test_controls_in_empty_project_and_selected_version():
    empty = _controls()
    assert 'data-portable-open' in empty and 'data-portable-import' in empty
    assert 'portable-export-options' not in empty
    selected = _controls({"configuration_id": "config-id", "version": 3})
    assert '/api/projects/project-id/configurations/config-id/export?version=3' in selected
    assert '/api/projects/project-id/configurations/import' in selected
    assert 'export=xlsx' in selected and 'export=csv' in selected
    assert 'data-portable-apply disabled' in selected
    other = _controls({"configuration_id": "config-id", "version": 3}, tab="results")
    assert 'data-portable-open' not in other and 'export=xlsx' in other and 'export=csv' not in other


def test_all_new_texts_have_swedish_translations():
    import re
    from babel.messages.pofile import read_po
    with (WEB / "i18n/sv.po").open("rb") as stream:
        catalog = {m.id: m.string for m in read_po(stream, locale="sv") if m.string}
    for name in ("_export.html", "_portable_configuration.html"):
        source = (WEB / "templates" / name).read_text(encoding="utf-8")
        for _, text in re.findall(r'_\((["\'])(.*?)\1\)', source):
            assert text in catalog, text


@pytest.mark.parametrize("source", ["csv", "sql"])
def test_imported_configuration_opens_with_saved_form_and_keeps_run_choice(tmp_path, source):
    from test_revision_286c_configurations_api import _client, _project
    with _client(tmp_path) as client:
        project = _project(client, source=source)
        client.post(f"/ui/projects/{project}/open")
        base = f"/api/projects/{project}/configurations"
        empty = client.get("/ui/configuration")
        assert empty.status_code == 200 and 'data-portable-open' in empty.text
        original = client.post(base, json={"name": "Original", "settings": {"debug": {"data_limit": 123}}})
        assert original.status_code == 201, original.text
        identifier = original.json()["configuration_id"]
        client.post(f"/ui/configuration/{identifier}/select")
        page = client.get("/ui/configuration")
        assert f"{base}/{identifier}/export?version=0" in page.text
        exported = client.get(f"{base}/{identifier}/export?version=0")
        assert exported.status_code == 200
        body = {"name": "Imported", "document": exported.json()}
        preview = client.post(base + "/import/preview", json=body)
        assert preview.status_code == 200, preview.text
        assert len(client.get(base).json()) == 1
        imported = client.post(base + "/import", json=body)
        assert imported.status_code == 201, imported.text
        new_id = imported.json()["configuration_id"]
        opened = client.get("/ui/configuration?" + urlencode({"configuration": new_id, "message": "created"}))
        assert opened.status_code == 200
        assert f'action="/ui/configuration/{new_id}"' in opened.text
        assert 'name="f:debug.data_limit" value="123"' in opened.text
        assert client.cookies.get("jbg_configuration") == identifier
        assert client.get("/api/runs").json() == []
