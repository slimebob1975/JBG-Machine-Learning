"""302z (Azure step 2): users from App Service authentication, each with their own projects."""
import base64
import json
from datetime import timedelta

import pytest

from JBGIdentity import (AppServiceIdentityProvider, AuthenticationMode, IdentitySettings,
                         authentication_settings)

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from JBGFastAPIServer import create_server_app  # noqa: E402
from JBGMetadataStore import MetadataStoreSettings  # noqa: E402
from JBGSQLServer import SQLServerSettings  # noqa: E402

TENANT = "11111111-2222-3333-4444-555555555555"
ALICE, BOB = "aaaaaaaa-0000-0000-0000-000000000001", "bbbbbbbb-0000-0000-0000-000000000002"
OID = "http://schemas.microsoft.com/identity/claims/objectidentifier"
TID = "http://schemas.microsoft.com/identity/claims/tenantid"
ENTRA = {"JBG_AUTHENTICATION": "entra", "JBG_ENTRA_TENANT_ID": TENANT, "WEBSITE_SITE_NAME": "jbg"}


def headers(oid, tenant=TENANT, name="alice@example.org", idp="aad", auth_typ="aad", header_id=None):
    document = {"auth_typ": auth_typ, "claims": [
        {"typ": OID, "val": oid}, {"typ": TID, "val": tenant},
        {"typ": "preferred_username", "val": name}]}
    encoded = base64.b64encode(json.dumps(document).encode()).decode().rstrip("=")
    return {"X-MS-CLIENT-PRINCIPAL": encoded, "X-MS-CLIENT-PRINCIPAL-IDP": idp,
            "X-MS-CLIENT-PRINCIPAL-ID": header_id or oid, "X-MS-CLIENT-PRINCIPAL-NAME": name}


def provider():
    return AppServiceIdentityProvider(
        IdentitySettings(AuthenticationMode.ENTRA, "production", "0.0.0.0"), TENANT)


def lower(mapping):
    return {k.lower(): v for k, v in mapping.items()}


def test_the_principal_is_keyed_by_tenant_and_object_id():
    principal = provider().from_headers(lower(headers(ALICE.upper())))
    assert principal.provider is AuthenticationMode.ENTRA
    assert principal.principal_key == f"entra:{len(TENANT)}:{TENANT}:{len(ALICE)}:{ALICE}"
    assert principal.email == "alice@example.org"
    renamed = provider().from_headers(lower(headers(ALICE, name="alice.new@example.org")))
    assert renamed.principal_key == principal.principal_key


@pytest.mark.parametrize("bad", [
    {},                                                       # no sign-in at all
    lower(headers(ALICE, tenant="99999999-0000-0000-0000-000000000000")),
    lower(headers(ALICE, idp="google")),
    lower(headers(ALICE, auth_typ="google")),
    lower(headers(ALICE, header_id=BOB)),                     # headers disagree
    {"x-ms-client-principal": "not base64 json", "x-ms-client-principal-idp": "aad"},
])
def test_anything_else_is_refused(bad):
    with pytest.raises(PermissionError):
        provider().from_headers(bad)


def test_settings_and_refused_combinations():
    assert authentication_settings({}) == (AuthenticationMode.LOCAL, "")
    with pytest.raises(ValueError):
        authentication_settings({"JBG_AUTHENTICATION": "kerberos"})
    with pytest.raises(ValueError):
        AppServiceIdentityProvider(IdentitySettings(AuthenticationMode.ENTRA, "production", "0.0.0.0"), "")


def server(tmp_path, environment):
    return create_server_app(
        settings=MetadataStoreSettings(sqlite_path=tmp_path / "jobs.sqlite"),
        run_logs=tmp_path / "run-logs", csv_root=tmp_path / "csv", model_root=tmp_path / "models",
        sql_server=SQLServerSettings(), authentication=environment,
        dispatcher_options={"poll_seconds": 60, "heartbeat_seconds": 1,
                            "stale_after": timedelta(minutes=5)})


def test_the_server_refuses_unsafe_combinations(tmp_path):
    with pytest.raises(ValueError, match="App Service"):
        server(tmp_path, {"JBG_AUTHENTICATION": "entra", "JBG_ENTRA_TENANT_ID": TENANT})
    with pytest.raises(ValueError, match="refused on Azure App Service"):
        server(tmp_path, {"WEBSITE_SITE_NAME": "jbg"})
    with pytest.raises(ValueError, match="JBG_ENTRA_TENANT_ID"):
        server(tmp_path, {"JBG_AUTHENTICATION": "entra", "WEBSITE_SITE_NAME": "jbg"})


def test_two_users_keep_their_projects_apart(tmp_path):
    with TestClient(server(tmp_path, ENTRA)) as client:
        assert client.get("/api/projects").status_code == 401
        assert client.get("/api/projects", headers=headers(ALICE, tenant=BOB)).status_code == 401
        created = client.post("/api/projects", json={"name": "Alice's", "source": "csv"},
                              headers=headers(ALICE))
        assert created.status_code in (200, 201)
        alice = client.get("/api/projects", headers=headers(ALICE)).json()
        bob = client.get("/api/projects", headers=headers(BOB, name="bob@example.org")).json()
        page = client.get("/ui/settings", headers=headers(BOB, name="bob@example.org")).text
    names = lambda listing: [p["name"] for p in (listing.get("projects", listing)
                                                 if isinstance(listing, dict) else listing)]
    assert names(alice) == ["Alice's"] and names(bob) == []
    assert "bob@example.org" in page                         # the name in the masthead
    assert "Microsoft Entra ID (App Service)" in page


def test_local_mode_is_unchanged(tmp_path):
    with TestClient(server(tmp_path, {})) as client:
        assert client.get("/api/projects").status_code == 200
        assert "Lokal, en användare (utveckling)" in client.get("/ui/settings").text
