"""302k: optional descriptive roles and explicit, non-mutating remapping."""
import copy
import json
from pathlib import Path
from contextlib import contextmanager
from itertools import product
from uuid import uuid4

import pytest
from JBGDatasetRoles import DatasetRoles
from JBGPortableConfiguration import (InvalidPortableConfiguration, dataset_reference,
                                      export_configuration, remap_settings)
from test_revision_302i_portable_import import _project

ORIGIN = DatasetRoles.from_mapping({"id": "id", "label": "class", "amount": "numeric", "note": "text"})
DESTINATION = DatasetRoles.from_mapping({"key": "id", "outcome": "class", "cost": "numeric", "description": "text"})
MAPPING = {"id": "key", "label": "outcome", "amount": "cost", "note": "description"}


def test_optional_reference_and_v1_compatibility():
    settings = {"mode": {"dark_number_value_column": "amount"}, "io": {}, "debug": {}}
    v1 = json.loads(export_configuration(name="Example", version=0, source="sql", settings=settings))
    v2 = json.loads(export_configuration(name="Example", version=0, source="sql", settings=settings,
                                         dataset_roles=ORIGIN))
    assert v1["schema_version"] == 1 and "dataset_reference" not in v1
    assert v2["schema_version"] == 2 and dataset_reference(v2) == ORIGIN
    assert v1["configuration"] == v2["configuration"]
    assert set(v2["dataset_reference"]) == {"columns", "categorical_limit"}


@pytest.mark.parametrize("reference", [None, {}, {"columns": {}, "categorical_limit": True},
    {"columns": {"x": "not-a-role"}, "categorical_limit": 30},
    {"columns": {}, "categorical_limit": 30, "host": "private-value"}])
def test_reference_rejects_unknown_fields_and_types(reference):
    with pytest.raises(InvalidPortableConfiguration, match="invalid portable dataset reference"):
        dataset_reference({"schema_version": 2, "dataset_reference": reference})


@pytest.mark.parametrize("mapping", [{"unknown": "cost"}, {"amount": "description"},
    {"amount": "absent"}, {"amount": "cost", "note": "cost"}, {"amount": 3}, []])
def test_invalid_mapping(mapping):
    settings = {"mode": {"dark_number_value_column": "amount"}}
    with pytest.raises(InvalidPortableConfiguration):
        remap_settings(settings, ORIGIN, DESTINATION, mapping)
    assert settings["mode"]["dark_number_value_column"] == "amount"


def test_mapping_warns_without_writing_roles():
    settings = {"mode": {"dark_number_value_column": "amount", "test_size": .2}}
    assert remap_settings(copy.deepcopy(settings), ORIGIN, DESTINATION, {}) == ["portable_roles_differ"]
    target = DatasetRoles.from_mapping(DESTINATION.as_mapping(), 42)
    assert remap_settings(settings, ORIGIN, target, MAPPING) == ["portable_categorical_limit_differs"]
    assert settings["mode"] == {"dark_number_value_column": "cost", "test_size": .2}
    assert target.categorical_limit == 42
    assert ORIGIN.as_mapping()["amount"] == "numeric"


def test_v1_value_column_can_be_remapped():
    settings = {"mode": {"dark_number_value_column": "amount"}}
    assert remap_settings(settings, None, DESTINATION, {"amount": "cost"}) == []
    assert settings["mode"]["dark_number_value_column"] == "cost"
    with pytest.raises(InvalidPortableConfiguration):
        remap_settings(settings, None, None, {"cost": "new"})


def test_extra_features_and_order_warn():
    settings = {"mode": {}}
    ref = DatasetRoles.from_mapping({"id": "id", "a": "numeric", "b": "numeric"})
    for columns in ({"id": "id", "b": "numeric", "a": "numeric"},
                    {"id": "id", "a": "numeric", "b": "numeric", "c": "numeric"}):
        assert remap_settings(settings, ref, DatasetRoles.from_mapping(columns), {}) == ["portable_roles_differ"]


@contextmanager
def _installation(path):
    from JBGProjects import ProjectRepository
    from JBGConfigurations import ConfigurationRepository
    from JBGDatasets import DatasetRepository
    from JBGProjectService import ProjectService
    from JBGConfigurationService import ConfigurationService
    url = f"sqlite:///{path}"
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


def _register(datasets, owner, project, roles, source):
    from JBGDatasets import DatasetRole
    locator = ({"catalog": "PrivateCatalog", "table": "dbo.PrivateTable"} if source == "sql"
               else {"registration_id": str(uuid4())})
    dataset = datasets.create(owner, project, "Training", DatasetRole.TRAINING, **locator)
    datasets.set_roles(owner, project, dataset.dataset_id, roles)
    datasets.activate_training(owner, project, dataset.dataset_id)
    return datasets.get_owned(owner, project, dataset.dataset_id)


def _pipeline_descriptions(stored, roles, file):
    from Config import Config
    from JBGMeta import Oversampling, Undersampling
    from JBGPipelineConstruction import build_model_pipeline
    from JBGPipelineDescription import describe
    runtime = copy.deepcopy(stored)
    if runtime["data_source"]["kind"] == "csv":
        # The run layer supplies these references; no CSV file is read here.
        runtime["data_source"].update(dataset_id=str(uuid4()), artifact_id=str(uuid4()))
    file.write_text(json.dumps(runtime), encoding="utf-8")
    config = Config.load_config_from_json(file)
    roles.apply_to(config)
    count = len(roles.features)
    algorithms = config.get_callable_algorithms(size=100, max_iterations=config.get_max_iterations())
    scalers = config.get_callable_preprocessors()
    reducers = config.get_callable_reductions(100, count)
    results = []
    for (algorithm, estimator), (preprocessor, scaler), (reduction, reducer), over, under in product(
            algorithms, scalers, reducers, config.get_oversampler_abbreviations(),
            config.get_undersampler_abbreviations()):
        pipeline = build_model_pipeline(reduction, reducer, algorithm, estimator, preprocessor, scaler,
                                        Oversampling[over], Undersampling[under], count,
                                        decision_policy=config.mode.decision_policy,
                                        probability_threshold=config.mode.probability_threshold,
                                        oversampling_share=config.mode.oversampling_share,
                                        undersampling_share=config.mode.undersampling_share)
        results.append(describe(pipeline))
    return results


@pytest.mark.parametrize("source", ["sql", "csv"])
def test_independent_installations_preserve_pipeline_and_local_settings(tmp_path, monkeypatch, source):
    import JBGConfigurationService as module
    from JBGProjectService import ProjectUnavailable
    with _installation(tmp_path / "origin.sqlite") as (projects, service, datasets):
        origin = _project(projects, "Origin", source)
        origin_dataset = _register(datasets, "alice", origin, ORIGIN, source)
        created = service.create("alice", origin, name="Example", settings={"mode": {
            "dark_number_value_column": "amount", "algorithm": ["LRN", "RFCL"],
            "preprocessor": ["STA", "MAX"], "feature_selection": ["NOR"],
            "oversamplers": ["NOG", "RND"], "undersamplers": ["NUG"],
            "model_parameters": {"LRN": {"C": .5}, "RFCL": {"n_estimators": 150}}}})
        raw = service.export_json("alice", origin, created["configuration_id"], include_dataset=True)
        stored_origin = service.stored_settings("alice", origin, created["configuration_id"])
        assert datasets.get_roles("alice", origin, origin_dataset.dataset_id) == ORIGIN
        assert "PrivateCatalog" not in raw and "PrivateTable" not in raw
        assert origin_dataset.dataset_id not in raw
        if origin_dataset.registration_id:
            assert origin_dataset.registration_id not in raw
    doc = json.loads(raw)
    assert doc["schema_version"] == 2 and dataset_reference(doc) == ORIGIN
    original = copy.deepcopy(doc)
    base_template = module._server_template()
    def destination_template():
        template = copy.deepcopy(base_template)
        template["connection"]["host"] = "destination-host"
        template["io"]["model_path"] = str(tmp_path / "destination-models")
        template["mail"]["smtp_server"] = "destination-mail"
        return template
    monkeypatch.setattr(module, "_server_template", destination_template)
    with _installation(tmp_path / "target.sqlite") as (projects, service, datasets):
        target = _project(projects, "Target", source, owner="bob")
        before = _register(datasets, "bob", target, DESTINATION, source)
        with pytest.raises(ProjectUnavailable):
            service.preview_import("alice", target, name="Denied", document=doc, column_mapping=MAPPING)
        preview = service.preview_import("bob", target, name="Imported", document=doc, column_mapping=MAPPING)
        assert preview["settings"]["mode"]["dark_number_value_column"] == "cost"
        assert "portable_roles_differ" not in preview["warnings"]
        assert service.list("bob", target) == []
        with pytest.raises(module.InvalidConfiguration):
            service.import_json("bob", target, name="Invalid", document=doc, column_mapping={"amount": "absent"})
        assert service.list("bob", target) == []
        result = service.import_json("bob", target, name="Imported", document=doc, column_mapping=MAPPING)
        assert result["settings"] == preview["settings"]
        again = json.loads(service.export_json("bob", target, result["configuration_id"]))
        expected = copy.deepcopy(doc["configuration"])
        expected["mode"]["dark_number_value_column"] = "cost"
        assert again["configuration"] == expected
        assert doc == original
        assert datasets.get_roles("bob", target, before.dataset_id) == DESTINATION
        assert datasets.get_owned("bob", target, before.dataset_id) == before
        stored = service.stored_settings("bob", target, result["configuration_id"])
        assert stored["connection"] == destination_template()["connection"]
        assert stored["io"]["model_path"] == destination_template()["io"]["model_path"]
        assert stored["mail"] == destination_template()["mail"]
        assert not stored["data_source"]["dataset_id"] and not stored["data_source"]["artifact_id"]
    # Compare real, unfitted pipeline descriptions built from the two saved
    # configurations (2 estimators x 2 scalers x 2 oversamplers).
    left = _pipeline_descriptions(stored_origin, ORIGIN, tmp_path / "origin.json")
    right = _pipeline_descriptions(stored, DESTINATION, tmp_path / "target.json")
    assert left == right and len(left) == 8


def test_api_optional_export_and_mapping(tmp_path):
    from test_revision_286c_configurations_api import _client, _project as api_project, _owner
    with _client(tmp_path) as client:
        project = api_project(client)
        target = api_project(client, name="Destination")
        datasets = client.app.state.jbg["datasets"]
        owner = _owner(client)
        _register(datasets, owner, project, ORIGIN, "sql")
        _register(datasets, owner, target, DESTINATION, "sql")
        base = f"/api/projects/{project}/configurations"
        dest = f"/api/projects/{target}/configurations"
        created = client.post(base, json={"name": "Origin", "settings": {"mode": {
            "dark_number_value_column": "amount"}}})
        assert created.status_code == 201, created.text
        item = base + "/" + created.json()["configuration_id"]
        assert client.get(item + "/export").json()["schema_version"] == 1
        exported = client.get(item + "/export", params={"include_dataset": True})
        assert exported.status_code == 200 and exported.json()["schema_version"] == 2
        body = {"name": "Imported", "document": exported.json(), "column_mapping": MAPPING}
        preview = client.post(dest + "/import/preview", json=body)
        assert preview.status_code == 200, preview.text
        assert preview.json()["settings"]["mode"]["dark_number_value_column"] == "cost"
        assert client.get(dest).json() == []
        invalid = dict(body, column_mapping={"amount": "unknown"})
        assert client.post(dest + "/import", json=invalid).status_code == 422
        result = client.post(dest + "/import", json=body)
        assert result.status_code == 201, result.text
        assert result.json()["settings"] == preview.json()["settings"]
        assert client.get("/api/runs").json() == []
    with _client(tmp_path, subject="other") as client:
        assert client.get(item + "/export", params={"include_dataset": True}).status_code == 404
        assert client.post(dest + "/import/preview", json=body).status_code == 404
        assert client.post(dest + "/import", json=body).status_code == 404


def test_gui_exposes_optional_mapping_and_export():
    from test_revision_302j_portable_gui import _controls
    page = _controls({"configuration_id": "config-id", "version": 3})
    assert "include_dataset=true" in page and "data-portable-mapping-fields" in page
    js = (Path(__file__).resolve().parents[1] / "src/web/static/jbg.js").read_text(encoding="utf-8")
    assert 'input.addEventListener("input", invalidate)' in js
    assert 'body.column_mapping = renames' in js
