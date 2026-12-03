"""Transport-neutral identity boundary for offline development and Entra (281i).

Authentication happens *before* this module: the Entra adapter accepts only
claims validated by a trusted token-verification component. Never pass request
JSON or unverified JWT claims to it. Scope authorization is a separate concern.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import ipaddress
from typing import Mapping, Any


class AuthenticationMode(str, Enum):
    LOCAL = "local"
    ENTRA = "entra"


@dataclass(frozen=True)
class AuthenticatedPrincipal:
    provider: AuthenticationMode
    subject: str
    tenant_id: str | None = None
    email: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.provider, AuthenticationMode):
            raise TypeError("invalid identity provider")
        if not isinstance(self.subject, str) or not self.subject.strip():
            raise ValueError("subject required")
        if self.provider is AuthenticationMode.ENTRA:
            if not isinstance(self.tenant_id, str) or not self.tenant_id.strip():
                raise ValueError("Entra tenant required")
        elif self.tenant_id is not None:
            raise ValueError("local identities cannot have Entra tenants")
        if self.email is not None and not isinstance(self.email, str):
            raise TypeError("email must be text or None")

    @property
    def principal_key(self) -> str:
        # Length-prefixed segments avoid collisions even if subject contains ':'.
        if self.provider is AuthenticationMode.LOCAL:
            return f"local:{len(self.subject)}:{self.subject}"
        assert self.tenant_id is not None
        return f"entra:{len(self.tenant_id)}:{self.tenant_id}:{len(self.subject)}:{self.subject}"


@dataclass(frozen=True)
class IdentitySettings:
    mode: AuthenticationMode
    environment: str
    bind_host: str

    def __post_init__(self) -> None:
        if not isinstance(self.mode, AuthenticationMode):
            raise ValueError("explicit identity mode required")
        if self.environment not in ("development", "production"):
            raise ValueError("explicit environment required")
        if not isinstance(self.bind_host, str):
            raise ValueError("bind_host must be a numeric loopback address or network address")
        if self.mode is AuthenticationMode.LOCAL:
            if self.environment != "development":
                raise ValueError("local authentication is forbidden outside development")
            try:
                loopback = ipaddress.ip_address(self.bind_host).is_loopback
            except ValueError:
                loopback = False
            if not loopback:
                raise ValueError("local authentication requires a loopback bind address")


class LocalIdentityProvider:
    """Trusted application bootstrap, not an unauthenticated HTTP login endpoint."""

    def __init__(self, settings: IdentitySettings, subject: str, *, email: str | None = None):
        if not isinstance(settings, IdentitySettings) or settings.mode is not AuthenticationMode.LOCAL:
            raise ValueError("local provider requires explicit local mode")
        self._principal = AuthenticatedPrincipal(AuthenticationMode.LOCAL, subject, email=email)

    def current_principal(self) -> AuthenticatedPrincipal:
        return self._principal


class EntraIdentityProvider:
    """Map **verified** Entra access-token claims; verification is external.

    The caller MUST validate signature, issuer, audience, expiry, authorized
    tenant and relevant scopes/roles before invoking from_verified_claims.
    """

    def __init__(self, settings: IdentitySettings):
        if not isinstance(settings, IdentitySettings) or settings.mode is not AuthenticationMode.ENTRA:
            raise ValueError("Entra provider requires explicit Entra mode")

    def from_verified_claims(self, claims: Mapping[str, Any]) -> AuthenticatedPrincipal:
        if not isinstance(claims, Mapping):
            raise TypeError("verified claims must be a mapping")
        tid, oid = claims.get("tid"), claims.get("oid")
        email = claims.get("email")
        if email is None:
            email = claims.get("preferred_username")
        return AuthenticatedPrincipal(AuthenticationMode.ENTRA, oid, tenant_id=tid, email=email)


# --- 302z (Azure step 2): users from Azure App Service authentication -------------------

_CLAIM_OID = ("http://schemas.microsoft.com/identity/claims/objectidentifier", "oid")
_CLAIM_TID = ("http://schemas.microsoft.com/identity/claims/tenantid", "tid")
_CLAIM_NAME = ("preferred_username", "name",
               "http://schemas.xmlsoap.org/ws/2005/05/identity/claims/upn",
               "http://schemas.xmlsoap.org/ws/2005/05/identity/claims/emailaddress")


class AppServiceIdentityProvider:
    """Map the headers that App Service authentication (Easy Auth) sets.

    App Service signs the user in with Microsoft Entra ID before a request
    reaches JBG, strips any X-MS-CLIENT-PRINCIPAL* headers a client sent and
    sets its own. Trust them only behind App Service authentication: the server
    refuses this mode elsewhere (JBGFastAPIServer). Owners are keyed by tenant
    and object ID, which never change, not by name or e-mail.
    """

    def __init__(self, settings: IdentitySettings, tenant_id: str):
        self._entra = EntraIdentityProvider(settings)
        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValueError("JBG_ENTRA_TENANT_ID required in Entra mode")
        self.tenant_id = tenant_id.strip().lower()

    @staticmethod
    def _claims(encoded: str) -> dict:
        import base64
        import json
        padded = encoded.strip() + "=" * (-len(encoded.strip()) % 4)
        document = json.loads(base64.b64decode(padded, validate=False).decode("utf-8"))
        if not isinstance(document, dict) or document.get("auth_typ") != "aad":
            raise PermissionError("not an Entra ID sign-in")
        found = {}
        for claim in document.get("claims") or ():
            if isinstance(claim, dict) and isinstance(claim.get("typ"), str):
                found.setdefault(claim["typ"], claim.get("val"))
        return found

    def from_headers(self, headers: Mapping[str, str]) -> AuthenticatedPrincipal:
        """The signed-in user, or PermissionError (the API answers 401)."""
        get = lambda name: (headers.get(name) or "").strip()
        if get("x-ms-client-principal-idp").lower() != "aad":
            raise PermissionError("not an Entra ID sign-in")
        try:
            claims = self._claims(get("x-ms-client-principal"))
        except PermissionError:
            raise
        except Exception:
            raise PermissionError("no valid App Service principal") from None
        first = lambda names: next((str(claims[n]).strip() for n in names if claims.get(n)), "")
        oid, tid = first(_CLAIM_OID).lower(), first(_CLAIM_TID).lower()
        header_id = get("x-ms-client-principal-id").lower()
        if not oid or not tid or (header_id and header_id != oid):
            raise PermissionError("inconsistent App Service principal")
        if tid != self.tenant_id:
            raise PermissionError("other tenant")
        email = first(_CLAIM_NAME) or get("x-ms-client-principal-name") or None
        return self._entra.from_verified_claims({"oid": oid, "tid": tid, "email": email})


def authentication_settings(environment: Mapping[str, str]) -> tuple[AuthenticationMode, str]:
    """302z: JBG_AUTHENTICATION (local, the default, or entra) and JBG_ENTRA_TENANT_ID."""
    value = (environment.get("JBG_AUTHENTICATION") or "local").strip().lower()
    try:
        mode = AuthenticationMode(value)
    except ValueError:
        raise ValueError("JBG_AUTHENTICATION must be local or entra") from None
    return mode, (environment.get("JBG_ENTRA_TENANT_ID") or "").strip()
