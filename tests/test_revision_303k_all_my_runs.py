"""303k: "All my runs" on the Training tab: every project's runs and the shared queue."""
import pytest

pytest.importorskip("fastapi")

from JBGApplicationContracts import DataSourceKind, RunReference  # noqa: E402
from test_revision_288a_project_runs import _client, _setup  # noqa: E402

OTHER = "local:5:other"


def _start(client, project, configuration):
    response = client.post(f"/api/projects/{project}/runs", json={"configuration_id": configuration})
    assert response.status_code == 201, response.text
    return response.json()["run_id"]


def _two_projects_and_a_queue(client):
    store = client.app.state.jbg["store"]
    first, _, first_configuration = _setup(client)
    second = client.post("/api/projects", json={"name": "Second project", "source": "csv"}).json()
    second_id = second["project_id"]
    from test_revision_288a_project_runs import CSV, ROLES
    from jbg_test_roles import store_roles
    dataset = client.post(f"/api/projects/{second_id}/datasets/csv",
                          data={"name": "Weekly data", "role": "training"},
                          files={"file": ("data.csv", CSV, "text/csv")}).json()["dataset_id"]
    client.post(f"/api/projects/{second_id}/datasets/{dataset}/activate")
    store_roles(client, second_id, dataset, ROLES)
    second_configuration = client.post(f"/api/projects/{second_id}/configurations",
                                       json={"name": "Secret-free", "settings": ROLES}
                                       ).json()["configuration_id"]
    running = _start(client, first, first_configuration)
    assert store.claim(RunReference(running), "worker")
    foreign = store.create(OTHER, DataSourceKind.CSV,
                           {"project_run": {"project_id": "theirs",
                                            "configuration_name": "Their private name"}})
    queued = _start(client, second_id, second_configuration)
    return first, second_id, running, queued, foreign


def test_the_overview_counts_other_users_without_naming_them(tmp_path):
    with _client(tmp_path) as client:
        first, second, running, queued, foreign = _two_projects_and_a_queue(client)
        from JBGDurableRuns import DurableRunService
        service = DurableRunService(client.app.state.jbg["store"], scope_for=lambda principal: None)
        overview = service.queue_overview("local:9:developer")
        with pytest.raises(PermissionError):
            service.queue_overview("")
    assert overview["running"] == 1 and overview["queued"] == 2
    items = {item["run_id"]: item for item in overview["items"]}
    assert set(items) == {running, queued}                         # never the other user's
    assert items[queued]["queue_place"] == 2 and items[queued]["others_ahead"] == 1
    assert "queue_place" not in items[running]
    assert items[running]["project_id"] == first and items[queued]["project_id"] == second


def test_the_training_tab_lists_every_project_and_the_queue(tmp_path):
    with _client(tmp_path) as client:
        first, second, running, queued, foreign = _two_projects_and_a_queue(client)
        client.post(f"/ui/projects/{second}/open")
        page = client.get("/ui/run").text
    panel = page.split('id="all-runs"', 1)[1].split("</table>", 1)[0]
    assert "Alla mina körningar" in panel
    assert "1 pågår, 2 i kö på servern" in panel
    assert "Iris" in panel and "Second project" in panel and "Weekly data" in panel
    assert "plats 2 i kön, 1 från andra användare före" in panel
    assert "Their private name" not in page and "theirs" not in panel
    # The run of the open project is an ordinary link; the other project's opens through a form.
    assert f'<a href="/ui/run?run={queued}">' in panel
    assert f'action="/ui/run/{running}/open"' in panel


def test_opening_a_run_switches_to_its_project(tmp_path):
    with _client(tmp_path) as client:
        first, second, running, queued, foreign = _two_projects_and_a_queue(client)
        client.post(f"/ui/projects/{second}/open")
        client.cookies.set("jbg_configuration", "from-the-second-project", path="/ui")
        response = client.post(f"/ui/run/{running}/open", follow_redirects=False)
        assert response.status_code == 303
        assert response.headers["location"] == f"/ui/run?run={running}"
        cookies = response.headers.get_list("set-cookie")
        assert any(c.startswith(f"jbg_project={first}") for c in cookies)
        assert any(c.startswith("jbg_configuration=") and "Max-Age=0" in c for c in cookies)
        page = client.get(f"/ui/run?run={running}").text
        assert 'class="hl"' in page.split('id="all-runs"', 1)[1]
        refused = client.post(f"/ui/run/{foreign.key}/open", follow_redirects=False)
        assert "run_unavailable" in refused.headers["location"]
        unknown = client.post("/ui/run/00000000-0000-4000-8000-000000000000/open",
                              follow_redirects=False)
        assert "run_unavailable" in unknown.headers["location"]


def test_no_panel_without_runs(tmp_path):
    with _client(tmp_path) as client:
        assert 'id="all-runs"' not in client.get("/ui/run").text
