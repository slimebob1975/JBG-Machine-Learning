"""302h: portable configuration JSON, without environment or dataset bindings."""
import copy
import json

import pytest

from JBGPortableConfiguration import export_configuration


def test_portable_envelope_preserves_types_and_legacy_sampling():
    stored = {"mode": {"algorithm": ["ALL"], "preprocessor": ["STA", "MAX"],
                       "oversamplers": None, "oversampler": "RND",
                       "undersamplers": [], "undersampler": "R02",
                       "undersampling_share": None, "test_size": .2,
                       "train": True, "num_selected_features": None,
                       "model_parameters": {"LRN": {"C": .5}},
                       "feature_selection_profile_id": "private-profile",
                       "validation_group_column": "private-column",
                       "future_secret": "private-secret"},
              "connection": {"sql_password": "private-password", "class_table": "private-table"},
              "io": {"verbose": False, "model_path": "private-path"},
              "debug": {"on": True, "data_limit": 100},
              "mail": {"notification_email": "private-recipient"},
              "data_source": {"artifact_id": "private-artifact"}}
    before = copy.deepcopy(stored)
    raw = export_configuration(name="Test", version=0, source="sql", settings=stored)
    doc = json.loads(raw)
    assert stored == before
    assert doc["format"] == "jbg-configuration" and doc["schema_version"] == 1
    assert doc["source_type"] == "sql" and doc["metadata"]["configuration_version"] == 0
    assert "private-" not in raw
    settings = doc["configuration"]
    assert set(settings) == {"mode", "io", "debug"}
    mode = settings["mode"]
    assert mode["algorithm"] == ["ALL"] and mode["preprocessor"] == ["STA", "MAX"]
    assert mode["oversamplers"] == ["RND"] and mode["undersamplers"] == ["RND"]
    assert mode["undersampling_share"] == 66.7
    assert mode["train"] is True and mode["num_selected_features"] is None
    assert mode["model_parameters"] == {"LRN": {"C": .5}}
    assert settings["io"] == {"verbose": False}
    assert settings["debug"] == {"on": True, "data_limit": 100}


def test_nonfinite_values_are_not_exported_as_invalid_json():
    with pytest.raises(ValueError):
        export_configuration(name="Test", version=0, source="csv",
                             settings={"mode": {"test_size": float("nan")},
                                       "io": {}, "debug": {}})


@pytest.mark.parametrize("source", ["sql", "csv"])
def test_export_api_saved_versions_and_ownership(tmp_path, source):
    from test_revision_286c_configurations_api import _client, _project, MISSING
    with _client(tmp_path) as client:
        project = _project(client, source=source)
        base = f"/api/projects/{project}/configurations"
        created = client.post(base, json={"name": "Test", "settings": {
            "mode": {"max_iterations": 777, "algorithm": ["ALL"]},
            "debug": {"data_limit": 100}}})
        assert created.status_code == 201, created.text
        item = base + "/" + created.json()["configuration_id"]
        saved = client.put(item, json={"settings": {"debug": {"data_limit": 500}},
                                      "expected_version": 0})
        assert saved.status_code == 200, saved.text
        response = client.get(item + "/export")
        assert response.status_code == 200, response.text
        assert response.headers["content-type"].startswith("application/json")
        assert response.headers["content-disposition"] == 'attachment; filename="jbg-configuration.json"'
        assert response.headers["cache-control"] == "no-store"
        doc = response.json()
        assert doc["source_type"] == source and doc["metadata"]["configuration_version"] == 1
        assert doc["configuration"]["mode"]["algorithm"] == ["ALL"]
        assert doc["configuration"]["debug"]["data_limit"] == 500
        old = client.get(item + "/export", params={"version": 0}).json()
        assert old["configuration"]["debug"]["data_limit"] == 100
        assert client.get(item + "/export", params={"version": 9}).status_code == 404
        assert client.get(base + f"/{MISSING}/export").status_code == 404
        assert client.get(item).json()["version"] == 1  # export does not save
    with _client(tmp_path, subject="bob") as other:
        assert other.get(item + "/export").status_code == 404


def test_v1_allowlist_covers_current_web_ml_fields():
    from JBGConfigSchema import FIELDS, INACTIVE_FIELDS
    from JBGConfigurationService import SERVER_OWNED, _server_template
    from JBGPortableConfiguration import PORTABLE_FIELDS
    expected = {field for field in FIELDS if field.split(".")[0] in PORTABLE_FIELDS
                and field not in INACTIVE_FIELDS}
    actual = {f"{section}.{key}" for section, keys in PORTABLE_FIELDS.items() for key in keys}
    assert expected == actual
    template = _server_template()
    for section, keys in PORTABLE_FIELDS.items():
        assert keys <= template[section].keys()
        assert not keys & SERVER_OWNED.get(section, frozenset())
