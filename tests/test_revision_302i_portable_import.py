"""302i: validated portable snapshots create new, owner-bound configurations."""
import copy
import json
from types import SimpleNamespace

import pytest

from JBGPortableConfiguration import (InvalidPortableConfiguration, decode_configuration,
                                      export_configuration)


@pytest.fixture
def services(tmp_path):
    from JBGProjects import ProjectRepository
    from JBGConfigurations import ConfigurationRepository
    from JBGDatasets import DatasetRepository
    from JBGProjectService import ProjectService
    from JBGConfigurationService import ConfigurationService
    url = f"sqlite:///{tmp_path / 'metadata.sqlite'}"
    projects, configurations, datasets = (ProjectRepository(url), ConfigurationRepository(url),
                                          DatasetRepository(url))
    try:
        for repository in (projects, configurations, datasets):
            repository.create_tables()
        project_service = ProjectService(projects)
        yield project_service, ConfigurationService(configurations, project_service, datasets=datasets), datasets
    finally:
        for repository in (datasets, configurations, projects):
            repository.close()


def _project(projects, name, source="sql", owner="alice"):
    return projects.create(owner, name=name, source=source)["project_id"]


def _document(source="sql"):
    from JBGApplicationContracts import DataSourceKind
    from JBGConfigurationService import _normalized, _server_template
    template = _server_template()
    if source == "csv":
        template["mode"]["predict"] = False
    stored = _normalized(template, SimpleNamespace(project_id="test-project", source=DataSourceKind(source)))
    return json.loads(export_configuration(name="Example", version=0, source=source, settings=stored))


@pytest.mark.parametrize("source", ["sql", "csv"])
def test_service_round_trip_saved_history_and_new_destination(services, source):
    from JBGConfigurationService import ConfigurationNameConflict, _server_template
    projects, service, _ = services
    origin = _project(projects, "Origin", source)
    target = _project(projects, "Destination", source)
    original = service.create("alice", origin, name="Original", settings={
        "mode": {"algorithm": ["ALL"], "preprocessor": ["STA", "MAX"],
                 "oversamplers": ["NOG", "RND"], "undersamplers": ["RND"],
                 "oversampling_share": 20.0, "undersampling_share": 70.0,
                 "model_parameters": {"LRN": {"C": .5}, "RFCL": {"n_estimators": 150}},
                 "dark_number_target": "minority", "dark_number_value_column": "amount"},
        "debug": {"data_limit": 100}, "io": {"verbose": False},
        "connection": {"class_catalog": "SourceCatalog", "class_table": "dbo.SourcePrediction"},
        "mail": {"notification_email": "source@example.invalid"}})
    identifier = original["configuration_id"]
    service.save("alice", origin, identifier, settings={"debug": {"data_limit": 500}}, expected_version=0)
    doc = json.loads(service.export_json("alice", origin, identifier, version=0))
    before = copy.deepcopy(doc)
    existing = service.create("alice", target, name="Keep", settings={"debug": {"data_limit": 999}})
    preview = service.preview_import("alice", target, name="Imported", document=doc)
    assert preview["settings"]["debug"]["data_limit"] == 100
    assert preview["settings"]["mode"]["algorithm"] == ["ALL"]
    assert preview["dataset_validation"] == "pending"
    assert "dataset_roles_unavailable" in preview["warnings"]
    assert "dark_number_target_unverified" in preview["warnings"]
    assert service.list("alice", target) == [existing]
    result = service.import_json("alice", target, name="Imported", document=doc)
    assert result["settings"] == preview["settings"] and result["warnings"] == preview["warnings"]
    assert result["name"] == "Imported" and result["version"] == 0
    assert result["configuration_id"] != identifier
    assert doc == before
    again = json.loads(service.export_json("alice", target, result["configuration_id"]))
    assert again["configuration"] == doc["configuration"]
    stored = service.stored_settings("alice", target, result["configuration_id"])
    defaults = _server_template()
    assert stored["name"] == target and stored["data_source"]["kind"] == source
    assert not stored["data_source"]["dataset_id"] and not stored["data_source"]["artifact_id"]
    assert stored["connection"] == defaults["connection"]
    assert stored["mail"] == defaults["mail"]
    assert stored["io"]["model_path"] == defaults["io"]["model_path"]
    assert service.get("alice", target, existing["configuration_id"]) == existing
    assert service.get("alice", origin, identifier)["version"] == 1
    with pytest.raises(ConfigurationNameConflict):
        service.import_json("alice", target, name="IMPORTED", document=doc)
    assert len(service.list("alice", target)) == 2


@pytest.mark.parametrize("change, message", [
    ({"format": "unknown"}, "unknown portable configuration format"),
    ({"schema_version": 999}, "unsupported portable configuration schema version"),
    ({"schema_version": True}, "unsupported portable configuration schema version"),
    ({"schema_version": 1.0}, "unsupported portable configuration schema version"),
    ({"source_type": "csv"}, "portable configuration source does not match the project"),
    ({"metadata": {"name": "x", "configuration_version": True, "exported_at": "x"}},
     "invalid portable configuration metadata"),
    ({"unexpected": "private-value"}, "unknown or missing portable configuration envelope fields"),
    ({"application_version": "x" * (256 * 1024)}, "portable configuration exceeds 256 KiB"),
    ({"configuration": {"mode": {"test_size": float("nan")}}},
     "portable configuration must contain finite JSON values"),
])
def test_invalid_envelope_is_refused_before_loading_config(change, message):
    # Deliberately partial: each case must fail at the envelope boundary,
    # before loading model metadata or interpreting any configuration fields.
    doc = json.loads(export_configuration(name="Example", version=0, source="sql",
                     settings={"mode": {}, "io": {}, "debug": {}}))
    doc.update(change)
    with pytest.raises(InvalidPortableConfiguration, match=message):
        decode_configuration(doc, source="sql")


@pytest.mark.parametrize("section, key, value", [
    ("mode", "calculate_dark_numbers", "false"),
    ("mode", "test_size", True),
    ("mode", "test_size", 1.5),
    ("mode", "dark_number_flip_repeats", 2.5),
    ("mode", "algorithm", ["ALL", "LRN"]),
    ("mode", "algorithm", ["unrecognised-algorithm"]),
    ("mode", "preprocessor", "STA"),
    ("mode", "dark_number_target", {"password": "private-value"}),
    ("mode", "model_parameters", {"LRN": {"C": True}}),
    ("mode", "model_parameters", {"RFCL": {"private-value": 10}}),
    ("mode", "model_parameters", {"RFCL": {"n_estimators": 1}}),
    ("mode", "feature_search_sizes", [True, 5]),
    ("debug", "data_limit", False),
    ("io", "model_path", "private-value"),
])
def test_invalid_field_does_not_save(services, section, key, value):
    from JBGConfigurationService import InvalidConfiguration
    projects, service, _ = services
    target = _project(projects, "Target")
    doc = _document()
    doc["configuration"][section][key] = value
    with pytest.raises(InvalidConfiguration) as error:
        service.import_json("alice", target, name="Refused", document=doc)
    assert "private-value" not in str(error.value)
    assert service.list("alice", target) == []


def test_missing_fields_and_server_owned_sections_are_not_silently_merged(services):
    from JBGConfigurationService import InvalidConfiguration
    projects, service, _ = services
    target = _project(projects, "Target")
    missing = _document()
    del missing["configuration"]["mode"]["algorithm"]
    hostile = _document()
    hostile["configuration"]["connection"] = {"sql_password": "private-value"}
    for doc in (missing, hostile):
        with pytest.raises(InvalidConfiguration) as error:
            service.preview_import("alice", target, name="Preview", document=doc)
        assert "private-value" not in str(error.value)
        with pytest.raises(InvalidConfiguration):
            service.import_json("alice", target, name="Refused", document=doc)
    assert service.list("alice", target) == []


def test_engine_validation_is_reused_and_atomic(services):
    from JBGConfigurationService import InvalidConfiguration
    projects, service, _ = services
    target = _project(projects, "Target")
    doc = _document()
    doc["configuration"]["mode"].update(train=False, predict=False, mispredicted=False)
    for action in (service.preview_import, service.import_json):
        with pytest.raises(InvalidConfiguration, match="configuration is invalid"):
            action("alice", target, name="Refused", document=doc)
    assert service.list("alice", target) == []


def test_destination_roles_are_checked_without_reading_data_or_changing_roles(services):
    from JBGDatasets import DatasetRole
    from JBGDatasetRoles import DatasetRoles
    projects, service, datasets = services
    target = _project(projects, "Target")
    dataset = datasets.create("alice", target, "Training", DatasetRole.TRAINING,
                              catalog="TargetCatalog", table="dbo.TargetTable")
    roles = DatasetRoles.from_mapping({"id": "id", "label": "class", "feature": "numeric"})
    datasets.set_roles("alice", target, dataset.dataset_id, roles)
    datasets.activate_training("alice", target, dataset.dataset_id)
    before = datasets.get_owned("alice", target, dataset.dataset_id)
    doc = _document()
    doc["configuration"]["mode"].update(grouped_cross_validation=True,
                                       dark_number_value_column="not_registered")
    preview = service.preview_import("alice", target, name="Imported", document=doc)
    assert preview["dataset_validation"] == "pending"
    assert set(preview["warnings"]) == {"group_column_required", "dark_number_value_column_unverified"}
    result = service.import_json("alice", target, name="Imported", document=doc)
    assert result["warnings"] == preview["warnings"]
    assert datasets.get_roles("alice", target, dataset.dataset_id) == roles
    assert datasets.get_owned("alice", target, dataset.dataset_id) == before


def test_import_api_is_owner_checked_and_does_not_start_runs(tmp_path):
    from test_revision_286c_configurations_api import _client, _project as api_project
    with _client(tmp_path) as client:
        project = api_project(client)
        csv_project = api_project(client, name="CSV", source="csv")
        base = f"/api/projects/{project}/configurations"
        created = client.post(base, json={"name": "Original"})
        assert created.status_code == 201, created.text
        doc = client.get(base + "/" + created.json()["configuration_id"] + "/export").json()
        request = {"name": "Imported", "document": doc}
        preview = client.post(base + "/import/preview", json=request)
        assert preview.status_code == 200, preview.text
        assert len(client.get(base).json()) == 1
        wrong_source = client.post(f"/api/projects/{csv_project}/configurations/import", json=request)
        assert wrong_source.status_code == 422, wrong_source.text
        invalid = copy.deepcopy(request)
        invalid["document"]["configuration"]["mail"] = {"password": "private-value"}
        refused = client.post(base + "/import", json=invalid)
        assert refused.status_code == 422 and "private-value" not in refused.text
        assert len(client.get(base).json()) == 1
        imported = client.post(base + "/import", json=request)
        assert imported.status_code == 201, imported.text
        assert imported.json()["settings"] == preview.json()["settings"]
        assert imported.json()["version"] == 0
        assert client.post(base + "/import", json=request).status_code == 409
        assert len(client.get(base).json()) == 2
        assert client.get("/api/runs").json() == []
    with _client(tmp_path, subject="bob") as other:
        assert other.post(base + "/import/preview", json=request).status_code == 404
        assert other.post(base + "/import", json=request).status_code == 404
