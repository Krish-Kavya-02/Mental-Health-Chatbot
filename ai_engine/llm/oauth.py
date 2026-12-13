"""Sign in with ChatGPT OAuth and direct plan-usage client.

This module implements the open-source Sign in with ChatGPT contract.  It is
intentionally independent from the application's existing RAG/provider code:
the only upstream inference route used here is ``https://api.openai.com/v1``
and the only credential is the OAuth access token returned by ChatGPT.

The HTTP transport, clock, ID-token verifier, JWKS and credential store are
injectable so tests can use a deterministic mock server without making a
network request or requiring optional packages.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import logging
import threading
import secrets
import time
import uuid
from dataclasses import dataclass, field
from email.message import Message
from typing import Any, Callable, Iterable, Mapping, MutableMapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen

from .storage import CredentialStore, public_record


logger = logging.getLogger(__name__)


ISSUER = "https://auth.openai.com"
AUTHORIZATION_ENDPOINT = "https://auth.openai.com/api/accounts/authorize"
TOKEN_ENDPOINT = "https://auth.openai.com/api/accounts/oauth/token"
REVOCATION_ENDPOINT = "https://auth.openai.com/api/accounts/oauth/revoke"
JWKS_URI = "https://auth.openai.com/.well-known/jwks.json"
API_BASE_URL = "https://api.openai.com/v1"
RESOURCE = API_BASE_URL
DYNAMIC_AGENT_CLIENT = "dynamic_agent_client"
DEFAULT_CALLBACK_PATH = "/api/llm/chatgpt/callback"
DEFAULT_CALLBACK_PORT = 1455
DEFAULT_AGENT_NAME = "MindMate"

IDENTITY_SCOPES = ("openid", "profile", "email")
PLAN_SCOPES = ("offline_access", "resource.invoke", "chatgpt.tokens.use.direct")
REQUESTED_SCOPES = IDENTITY_SCOPES + PLAN_SCOPES
REQUESTED_SCOPE = " ".join(REQUESTED_SCOPES)
PLAN_SCOPE = "chatgpt.tokens.use.direct"
SCOPES = REQUESTED_SCOPES
PLAN_USAGE_SCOPE = PLAN_SCOPE
CHATGPT_RESOURCE = RESOURCE
DYNAMIC_CLIENT_ID = DYNAMIC_AGENT_CLIENT

# OAuth errors and direct Responses errors documented by OpenAI.  They are
# kept as constants so route code does not invent provider-specific strings.
OAUTH_ERROR_CODES = frozenset(
    {
        "access_denied",
        "invalid_client",
        "invalid_grant",
        "invalid_request",
        "invalid_scope",
        "invalid_token",
        "unauthorized_client",
        "unsupported_grant_type",
        "unsupported_response_type",
        "invalid_refresh_token",
        "token_expired",
        "refresh_token_expired",
        "refresh_token_invalidated",
        "refresh_token_reused",
    }
)
DIRECT_ERROR_CODES = frozenset(
    {
        "subscription_sharing_user_not_eligible",
        "subscription_sharing_usage_limit_exceeded",
        "subscription_sharing_usage_unavailable",
        "subscription_sharing_unsupported_capability",
        "subscription_sharing_route_not_supported",
        "subscription_sharing_invalid_user",
        "chatpass_v2_scope_not_authorized",
        "chatpass_v2_invalid_authorization_context",
        "subscription_sharing_user_unavailable",
    }
)
UNUSABLE_REFRESH_CODES = frozenset(
    {
        "invalid_grant",
        "invalid_refresh_token",
        "token_expired",
        "refresh_token_expired",
        "refresh_token_invalidated",
        "refresh_token_reused",
    }
)


class OAuthError(RuntimeError):
    """An OAuth or direct Responses failure safe to expose as an error code."""

    def __init__(
        self,
        code: str,
        description: str = "OAuth request failed.",
        *,
        status_code: int = 400,
        request_id: str | None = None,
        param: str | None = None,
    ) -> None:
        self.code = str(code or "oauth_error")[:120]
        self.description = " ".join(str(description or "OAuth request failed.").split())[:500]
        self.status_code = int(status_code)
        self.request_id = str(request_id)[:200] if request_id else None
        self.param = str(param)[:200] if param else None
        super().__init__(self.description)

    def public_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "error": self.code,
            "error_description": self.description,
        }
        if self.request_id:
            payload["request_id"] = self.request_id
        if self.param:
            payload["param"] = self.param
        return payload


def _safe_header(headers: Mapping[str, Any] | Message, name: str) -> str | None:
    try:
        value = headers.get(name)  # type: ignore[arg-type]
    except Exception:
        return None
    return str(value) if value is not None else None


@dataclass
class HTTPResult:
    """Normalized transport response used by the OAuth and API clients."""

    status: int = 200
    headers: Mapping[str, Any] = field(default_factory=dict)
    body: Any = b""
    stream: Iterable[Any] | None = None

    def read_body(self) -> bytes:
        body = self.body
        if body is None:
            return b""
        if isinstance(body, bytes):
            return body
        if isinstance(body, bytearray):
            return bytes(body)
        if isinstance(body, str):
            return body.encode("utf-8")
        return json.dumps(body, separators=(",", ":")).encode("utf-8")

    def json(self) -> Any:
        if isinstance(self.body, (Mapping, list)):
            return copy.deepcopy(self.body)
        raw = self.read_body()
        if not raw:
            return {}
        return json.loads(raw.decode("utf-8"))

    def iter_bytes(self) -> Iterable[bytes]:
        if self.stream is not None:
            for chunk in self.stream:
                if isinstance(chunk, str):
                    yield chunk.encode("utf-8")
                elif isinstance(chunk, (bytes, bytearray)):
                    yield bytes(chunk)
                else:
                    yield json.dumps(chunk, separators=(",", ":")).encode("utf-8")
            return
        raw = self.read_body()
        if raw:
            yield raw


class UrllibTransport:
    """Small standard-library HTTP transport used when no client is injected."""

    def request(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        data: bytes | None = None,
        timeout: float = 30.0,
        stream: bool = False,
    ) -> HTTPResult:
        request = Request(url, data=data, headers=dict(headers or {}), method=method.upper())
        try:
            response = urlopen(request, timeout=timeout)
            response_headers = getattr(response, "headers", {})
            if stream:
                return HTTPResult(
                    status=int(getattr(response, "status", 200)),
                    headers=response_headers,
                    stream=self._iter_response(response),
                )
            try:
                body = response.read()
            finally:
                response.close()
            return HTTPResult(
                status=int(getattr(response, "status", 200)),
                headers=response_headers,
                body=body,
            )
        except HTTPError as exc:
            try:
                body = exc.read()
            finally:
                exc.close()
            return HTTPResult(
                status=int(getattr(exc, "code", 500)),
                headers=getattr(exc, "headers", {}),
                body=body,
            )
        except URLError as exc:
            raise OAuthError("network_error", "The OpenAI service could not be reached.", status_code=503) from exc

    @staticmethod
    def _iter_response(response: Any) -> Iterable[bytes]:
        try:
            while True:
                chunk = response.readline()
                if not chunk:
                    break
                yield bytes(chunk)
        finally:
            try:
                response.close()
            except Exception:
                pass


@dataclass
class OAuthConfig:
    """Endpoints and local callback settings for the direct SIWC flow."""

    issuer: str = ISSUER
    authorization_endpoint: str = AUTHORIZATION_ENDPOINT
    token_endpoint: str = TOKEN_ENDPOINT
    revocation_endpoint: str = REVOCATION_ENDPOINT
    jwks_uri: str = JWKS_URI
    api_base_url: str = API_BASE_URL
    resource: str = RESOURCE
    callback_port: int = DEFAULT_CALLBACK_PORT
    callback_path: str = DEFAULT_CALLBACK_PATH
    callback_url: str | None = None
    agent_name: str = DEFAULT_AGENT_NAME
    state_ttl: float = 600.0
    refresh_skew: float = 300.0
    model_catalog_ttl: float = 300.0
    timeout: float = 30.0
    enforce_loopback: bool = True
    allowed_origins: tuple[str, ...] = ()
    scopes: tuple[str, ...] = REQUESTED_SCOPES

    def __post_init__(self) -> None:
        self.authorization_endpoint = self.authorization_endpoint.rstrip("?")
        self.token_endpoint = self.token_endpoint.rstrip("?")
        self.revocation_endpoint = self.revocation_endpoint.rstrip("?")
        self.api_base_url = self.api_base_url.rstrip("/")
        self.callback_path = self.callback_path if self.callback_path.startswith("/") else f"/{self.callback_path}"
        if self.callback_url:
            parsed = urlparse(self.callback_url)
            if parsed.scheme != "http" or parsed.hostname != "127.0.0.1":
                raise ValueError("Sign in with ChatGPT callbacks must use http://127.0.0.1")
            if parsed.username or parsed.password:
                raise ValueError("callback URL must not contain credentials")
            if parsed.path != self.callback_path:
                raise ValueError("callback URL path must match callback_path")
            if parsed.query or parsed.fragment:
                raise ValueError("callback URL must not contain query or fragment")
            if parsed.port:
                self.callback_port = parsed.port
        else:
            self.callback_url = f"http://127.0.0.1:{int(self.callback_port)}{self.callback_path}"
        if not self.agent_name.strip():
            raise ValueError("agent_name must not be empty")
        if "localhost" in self.callback_url.lower():
            raise ValueError("localhost is not a permitted OAuth callback host")

    @property
    def scope_string(self) -> str:
        return " ".join(self.scopes)

    @property
    def callback_origin(self) -> str:
        parsed = urlparse(self.callback_url or "")
        return f"{parsed.scheme}://{parsed.netloc}"


@dataclass
class AuthorizationAttempt:
    """Pending one-time transaction; secret fields are intentionally hidden in repr."""

    state: str
    nonce: str
    code_verifier: str = field(repr=False)
    code_challenge: str = field(repr=False)
    client_id: str = ""
    redirect_uri: str = ""
    host_id: str = ""
    initial_registration: bool = False
    created_at: float = 0.0
    expires_at: float = 0.0
    authorization_url: str = field(default="", repr=False)


def _b64url(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")


def generate_pkce_verifier(length: int = 64) -> str:
    """Generate a RFC 7636 verifier using the URL-safe alphabet."""

    if length < 43 or length > 128:
        raise ValueError("PKCE verifier length must be between 43 and 128")
    # token_urlsafe may be a little longer than requested; trimming does not
    # reduce entropy below the RFC minimum.
    return secrets.token_urlsafe(length)[:length]


def pkce_challenge(verifier: str) -> str:
    if not verifier or not isinstance(verifier, str):
        raise ValueError("PKCE verifier is required")
    return _b64url(hashlib.sha256(verifier.encode("ascii")).digest())


def generate_state() -> str:
    return secrets.token_urlsafe(32)


def generate_nonce() -> str:
    return secrets.token_urlsafe(32)


def _normalize_scopes(value: Any) -> list[str]:
    if isinstance(value, str):
        values = value.replace(",", " ").split()
    elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray, str)):
        values = [str(item) for item in value]
    else:
        values = []
    return list(dict.fromkeys(item for item in values if item))


def _json_body(response: HTTPResult) -> Any:
    try:
        return response.json()
    except Exception:
        return {}


def _response_error(response: HTTPResult, *, fallback: str = "upstream_error") -> OAuthError:
    payload = _json_body(response)
    code = fallback
    description = f"OpenAI request failed with HTTP {response.status}."
    param: str | None = None
    if isinstance(payload, Mapping):
        candidate = payload.get("error")
        if isinstance(candidate, Mapping):
            code = str(candidate.get("code") or candidate.get("type") or code)
            description = str(candidate.get("message") or candidate.get("error_description") or description)
            if candidate.get("param") is not None:
                param = str(candidate.get("param"))
        elif isinstance(candidate, str):
            code = candidate
            description = str(payload.get("error_description") or payload.get("message") or description)
        elif isinstance(payload.get("code"), str):
            code = str(payload["code"])
            description = str(payload.get("message") or payload.get("detail") or description)
        elif isinstance(payload.get("detail"), str):
            description = payload["detail"]
    status = int(response.status or 500)
    if code in {"subscription_sharing_user_not_eligible", "subscription_sharing_route_not_supported", "chatpass_v2_scope_not_authorized", "chatpass_v2_invalid_authorization_context"}:
        status = 403
    elif code in {"subscription_sharing_usage_limit_exceeded"}:
        status = 429
    elif code in {"subscription_sharing_usage_unavailable", "subscription_sharing_user_unavailable"}:
        status = 503
    elif code in {"subscription_sharing_invalid_user", "invalid_token"}:
        status = 401
    request_id = _safe_header(response.headers, "openai-request-id") or _safe_header(response.headers, "x-request-id")
    return OAuthError(code, description, status_code=status, request_id=request_id, param=param)


def _coerce_response(value: Any) -> HTTPResult:
    if isinstance(value, HTTPResult):
        return value
    if isinstance(value, tuple) and len(value) >= 3:
        return HTTPResult(status=int(value[0]), headers=value[1] or {}, body=value[2])
    if isinstance(value, Mapping) and ("status" in value or "status_code" in value):
        return HTTPResult(
            status=int(value.get("status", value.get("status_code", 200))),
            headers=value.get("headers", {}) or {},
            body=value.get("body", value.get("json", value.get("data", b""))),
            stream=value.get("stream"),
        )
    if isinstance(value, Mapping):
        return HTTPResult(status=200, body=value)
    status = int(getattr(value, "status", getattr(value, "status_code", 200)))
    headers = getattr(value, "headers", {}) or {}
    if callable(getattr(value, "json", None)):
        try:
            return HTTPResult(status=status, headers=headers, body=value.json())
        except Exception:
            pass
    read = getattr(value, "read", None)
    body = read() if callable(read) else getattr(value, "content", b"")
    return HTTPResult(status=status, headers=headers, body=body)


def _call_transport(
    transport: Any,
    method: str,
    url: str,
    *,
    headers: Mapping[str, str],
    data: bytes | None = None,
    timeout: float = 30.0,
    stream: bool = False,
) -> HTTPResult:
    request_method = getattr(transport, "request", None)
    if callable(request_method):
        attempts = (
            lambda: request_method(method, url, headers=headers, data=data, timeout=timeout, stream=stream),
            lambda: request_method(method, url, headers=headers, data=data, timeout=timeout),
            lambda: request_method(method, url, headers, data),
        )
    elif callable(transport):
        attempts = (
            lambda: transport(method, url, headers=headers, data=data, timeout=timeout, stream=stream),
            lambda: transport(method, url, headers=headers, data=data, timeout=timeout),
            lambda: transport(method, url, headers, data),
        )
    else:
        raise OAuthError("network_error", "No HTTP transport is configured.", status_code=503)
    last_error: Exception | None = None
    for attempt in attempts:
        try:
            return _coerce_response(attempt())
        except TypeError as exc:
            # Accommodate intentionally tiny mock transports with fewer
            # keyword parameters.  A TypeError from inside a real transport is
            # retried once, then surfaced as a network error.
            last_error = exc
            continue
        except OAuthError:
            raise
        except Exception as exc:
            raise OAuthError("network_error", "The OpenAI service could not be reached.", status_code=503) from exc
    raise OAuthError("network_error", "The OpenAI service could not be reached.", status_code=503) from last_error


def _valid_host_id(value: Any) -> bool:
    if not isinstance(value, str) or not value.startswith("urn:uuid:"):
        return False
    try:
        parsed = uuid.UUID(value[len("urn:uuid:") :])
    except (ValueError, AttributeError):
        return False
    return parsed.version == 4 and parsed.variant == uuid.RFC_4122


def new_host_id() -> str:
    return f"urn:uuid:{uuid.uuid4()}"


def validate_loopback_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme != "http" or parsed.hostname != "127.0.0.1":
        raise OAuthError("invalid_callback", "The callback must use http://127.0.0.1.", status_code=400)
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise OAuthError("invalid_callback", "The callback URL is not valid.", status_code=400)


def filter_visible_models(payload: Any) -> list[dict[str, str]]:
    """Keep account-visible model slugs while preserving provider order."""

    models: Any = payload.get("models") if isinstance(payload, Mapping) else None
    if models is None and isinstance(payload, Mapping):
        models = payload.get("data")
    if not isinstance(models, Sequence) or isinstance(models, (str, bytes, bytearray)):
        return []
    visible: list[dict[str, str]] = []
    for model in models:
        if not isinstance(model, Mapping) or model.get("visibility") != "list":
            continue
        slug = model.get("slug") or model.get("id")
        display_name = model.get("display_name") or model.get("name") or slug
        if isinstance(slug, str) and slug and isinstance(display_name, str):
            visible.append({"slug": slug, "display_name": display_name})
    return visible


class ChatGPTOAuthClient:
    """Stateful SIWC client with account-specific token rotation."""

    def __init__(
        self,
        config: OAuthConfig | None = None,
        storage: CredentialStore | None = None,
        transport: Any = None,
        clock: Callable[[], float] | None = None,
        id_token_verifier: Callable[..., Any] | None = None,
        jwks: Any = None,
        host_id: str | None = None,
    ) -> None:
        self.config = config or OAuthConfig()
        validate_loopback_url(self.config.callback_url or "")
        self.storage = storage or CredentialStore()
        self.transport = transport or UrllibTransport()
        self.clock = clock or time.time
        self.id_token_verifier = id_token_verifier
        self.jwks = jwks
        self._pending: dict[str, AuthorizationAttempt] = {}
        self._cache: dict[str, tuple[float, list[dict[str, str]]]] = {}
        self._locks: MutableMapping[str, threading.RLock] = {}
        self._locks_guard = threading.RLock()
        saved_host_id = host_id or self.storage.get_host_id()
        if not _valid_host_id(saved_host_id):
            saved_host_id = new_host_id()
            self.storage.set_host_id(saved_host_id)
        self.host_id = saved_host_id
        self._callback_server: Any = None

    def _lock_for(self, client_id: str) -> threading.RLock:
        with self._locks_guard:
            lock = self._locks.get(client_id)
            if lock is None:
                lock = threading.RLock()
                self._locks[client_id] = lock
            return lock

    def _select_client_id(self, client_id: str | None, *, new_account: bool = False) -> tuple[str, dict[str, Any] | None]:
        if client_id:
            record = self.storage.get_record(client_id)
            return client_id, record
        if not new_account:
            active = self.storage.get_active_client_id()
            if active:
                record = self.storage.get_record(active)
                if record is not None:
                    return active, record
        return DYNAMIC_AGENT_CLIENT, None

    def begin_authorization(
        self,
        *,
        client_id: str | None = None,
        new_account: bool = False,
        callback_port: int | None = None,
    ) -> AuthorizationAttempt:
        selected_client_id, record = self._select_client_id(client_id, new_account=new_account)
        initial_registration = selected_client_id == DYNAMIC_AGENT_CLIENT
        redirect_uri = self.config.callback_url
        if callback_port is not None:
            if int(callback_port) <= 0 or int(callback_port) > 65535:
                raise OAuthError("invalid_callback", "The callback port is invalid.", status_code=400)
            redirect_uri = f"http://127.0.0.1:{int(callback_port)}{self.config.callback_path}"
        validate_loopback_url(redirect_uri or "")
        state = generate_state()
        nonce = generate_nonce()
        verifier = generate_pkce_verifier()
        challenge = pkce_challenge(verifier)
        now = float(self.clock())
        params: dict[str, str] = {
            "client_id": selected_client_id,
            "ext_agent_host_id": self.host_id,
            "response_type": "code",
            "redirect_uri": redirect_uri or "",
            "scope": self.config.scope_string,
            "resource": self.config.resource,
            "state": state,
            "nonce": nonce,
            "code_challenge_method": "S256",
            "code_challenge": challenge,
        }
        if initial_registration:
            params["agent_name_hint"] = self.config.agent_name
        elif record:
            id_token = record.get("id_token")
            email = record.get("email")
            if isinstance(id_token, str) and id_token:
                params["id_token_hint"] = id_token
            if isinstance(email, str) and email:
                params["login_hint"] = email
        authorization_url = f"{self.config.authorization_endpoint}?{urlencode(params)}"
        attempt = AuthorizationAttempt(
            state=state,
            nonce=nonce,
            code_verifier=verifier,
            code_challenge=challenge,
            client_id=selected_client_id,
            redirect_uri=redirect_uri or "",
            host_id=self.host_id,
            initial_registration=initial_registration,
            created_at=now,
            expires_at=now + float(self.config.state_ttl),
            authorization_url=authorization_url,
        )
        self._pending[state] = attempt
        return attempt

    # Alias used by integrations that call the first step "connect".
    create_authorization = begin_authorization
    start_authorization = begin_authorization

    def authorization_url(self, **kwargs: Any) -> str:
        """Start a transaction and return only its browser navigation URL."""

        return self.begin_authorization(**kwargs).authorization_url

    def start_callback_listener(
        self,
        attempt: AuthorizationAttempt,
        *,
        on_result: Callable[[dict[str, Any] | OAuthError], None] | None = None,
    ) -> Any:
        """Serve one OAuth callback on the exact loopback redirect URI.

        The listener is intentionally one-shot and returns only a short human
        message to the browser. Tokens stay inside ``ChatGPTOAuthClient`` and
        its protected store. Tests can bypass this helper and call
        ``complete_authorization`` directly with a mock callback.
        """

        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from urllib.parse import parse_qs, urlsplit

        parsed = urlsplit(attempt.redirect_uri)
        validate_loopback_url(attempt.redirect_uri)
        expected_path = self.config.callback_path
        owner = self

        class CallbackHandler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802 - stdlib handler API
                request_path = urlsplit(self.path).path
                if request_path != expected_path:
                    self.send_error(404)
                    return
                try:
                    result = owner.complete_authorization(parse_qs(urlsplit(self.path).query))
                    message = "MindMate is connected. You can return to the app."
                    callback_value: dict[str, Any] | OAuthError = result
                    status = 200
                except OAuthError as error:
                    message = "MindMate could not complete the connection. You can close this window."
                    callback_value = error
                    status = 400
                if on_result is not None:
                    try:
                        on_result(callback_value)
                    except Exception:
                        pass
                body = (
                    "<!doctype html><meta charset='utf-8'><title>MindMate</title>"
                    f"<p>{message}</p>"
                ).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                server = getattr(self, "server", None)
                if server is not None:
                    threading.Thread(target=server.shutdown, daemon=True).start()

            def log_message(self, _format: str, *_args: Any) -> None:
                # OAuth URLs and callback query strings must never enter logs.
                return

        server = ThreadingHTTPServer((parsed.hostname or "127.0.0.1", parsed.port or DEFAULT_CALLBACK_PORT), CallbackHandler)
        server.daemon_threads = True
        self._callback_server = server
        thread = threading.Thread(target=server.serve_forever, name="mindmate-chatgpt-oauth", daemon=True)
        thread.start()
        return server

    def stop_callback_listener(self) -> None:
        server = self._callback_server
        self._callback_server = None
        if server is not None:
            try:
                server.shutdown()
                server.server_close()
            except Exception:
                pass

    def _request(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str],
        data: bytes | None = None,
        stream: bool = False,
    ) -> HTTPResult:
        return _call_transport(
            self.transport,
            method,
            url,
            headers=headers,
            data=data,
            timeout=float(self.config.timeout),
            stream=stream,
        )

    def _form_request(self, url: str, fields: Mapping[str, Any]) -> HTTPResult:
        form = urlencode({key: str(value) for key, value in fields.items() if value is not None}).encode("utf-8")
        return self._request(
            "POST",
            url,
            headers={
                "Accept": "application/json",
                "Content-Type": "application/x-www-form-urlencoded",
            },
            data=form,
        )

    def _exchange_code(self, code: str, attempt: AuthorizationAttempt, client_id: str) -> dict[str, Any]:
        response = self._form_request(
            self.config.token_endpoint,
            {
                "grant_type": "authorization_code",
                "code": code,
                "client_id": client_id,
                "code_verifier": attempt.code_verifier,
                "redirect_uri": attempt.redirect_uri,
                "resource": self.config.resource,
            },
        )
        if response.status < 200 or response.status >= 300:
            raise _response_error(response)
        payload = _json_body(response)
        if not isinstance(payload, Mapping):
            raise OAuthError("invalid_token_response", "The token endpoint returned an invalid response.", status_code=502)
        return dict(payload)

    def _fetch_jwks(self) -> Any:
        if self.jwks is not None:
            if callable(self.jwks):
                return self.jwks()
            return self.jwks
        response = self._request(
            "GET",
            self.config.jwks_uri,
            headers={"Accept": "application/json"},
        )
        if response.status < 200 or response.status >= 300:
            raise _response_error(response, fallback="jwks_unavailable")
        return _json_body(response)

    @staticmethod
    def _unverified_jwt_parts(token: str) -> tuple[dict[str, Any], dict[str, Any]]:
        parts = token.split(".")
        if len(parts) != 3:
            raise OAuthError("invalid_id_token", "The ID token is not a valid JWT.", status_code=401)
        try:
            header = json.loads(base64.urlsafe_b64decode(parts[0] + "=" * (-len(parts[0]) % 4)).decode("utf-8"))
            claims = json.loads(base64.urlsafe_b64decode(parts[1] + "=" * (-len(parts[1]) % 4)).decode("utf-8"))
        except (ValueError, UnicodeError, json.JSONDecodeError) as exc:
            raise OAuthError("invalid_id_token", "The ID token is not a valid JWT.", status_code=401) from exc
        if not isinstance(header, dict) or not isinstance(claims, dict):
            raise OAuthError("invalid_id_token", "The ID token is not a valid JWT.", status_code=401)
        return header, claims

    @staticmethod
    def _jwk_for_header(jwks: Any, header: Mapping[str, Any]) -> Any:
        if isinstance(jwks, str):
            return jwks
        if isinstance(jwks, Mapping):
            keys = jwks.get("keys")
            if isinstance(keys, Sequence) and not isinstance(keys, (str, bytes, bytearray)):
                kid = header.get("kid")
                for key in keys:
                    if isinstance(key, Mapping) and (kid is None or key.get("kid") == kid):
                        return key
            if "kty" in jwks:
                return jwks
            kid = header.get("kid")
            if kid is not None and kid in jwks:
                return jwks[kid]
        if isinstance(jwks, Sequence) and not isinstance(jwks, (str, bytes, bytearray)):
            kid = header.get("kid")
            for key in jwks:
                if isinstance(key, Mapping) and (kid is None or key.get("kid") == kid):
                    return key
        return None

    def _call_verifier(self, token: str, *, nonce: str, audience: str) -> Mapping[str, Any]:
        verifier = self.id_token_verifier
        if verifier is not None:
            if not callable(verifier) and callable(getattr(verifier, "verify", None)):
                verifier = verifier.verify
            attempts = (
                lambda: verifier(token, nonce=nonce, audience=audience, issuer=self.config.issuer, jwks=self.jwks),
                lambda: verifier(token, nonce, audience),
                lambda: verifier(token, nonce),
                lambda: verifier(token),
            )
            last_error: Exception | None = None
            for attempt in attempts:
                try:
                    result = attempt()
                    if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], Mapping):
                        result = result[1]
                    elif hasattr(result, "payload") and isinstance(result.payload, Mapping):
                        result = result.payload
                    if not isinstance(result, Mapping):
                        raise OAuthError("invalid_id_token", "The ID token verifier returned invalid claims.", status_code=401)
                    return dict(result)
                except TypeError as exc:
                    last_error = exc
                    continue
                except OAuthError:
                    raise
                except Exception as exc:
                    raise OAuthError("invalid_id_token", "The ID token could not be verified.", status_code=401) from exc
            raise OAuthError("invalid_id_token", "The ID token could not be verified.", status_code=401) from last_error

        try:
            import jwt  # type: ignore[import-not-found]
        except Exception as exc:
            raise OAuthError(
                "id_token_verification_unavailable",
                "PyJWT or an injected ID-token verifier is required to validate the ID token.",
                status_code=503,
            ) from exc
        header, _ = self._unverified_jwt_parts(token)
        jwks = self._fetch_jwks()
        key_data = self._jwk_for_header(jwks, header)
        if key_data is None:
            raise OAuthError("invalid_id_token", "The ID token signing key was not found.", status_code=401)
        key = key_data
        if isinstance(key_data, Mapping):
            try:
                if hasattr(jwt, "PyJWK"):
                    key = jwt.PyJWK.from_dict(dict(key_data))
                elif hasattr(jwt.algorithms, "RSAAlgorithm"):
                    key = jwt.algorithms.RSAAlgorithm.from_jwk(json.dumps(key_data))
            except Exception as exc:
                raise OAuthError("invalid_id_token", "The ID token signing key is invalid.", status_code=401) from exc
        try:
            claims = jwt.decode(
                token,
                key=key,
                algorithms=["RS256"],
                issuer=self.config.issuer,
                audience=audience,
                options={"require": ["sub", "exp", "iat", "iss", "aud"]},
                leeway=5,
            )
        except Exception as exc:
            raise OAuthError("invalid_id_token", "The ID token could not be verified.", status_code=401) from exc
        if not isinstance(claims, Mapping):
            raise OAuthError("invalid_id_token", "The ID token claims are invalid.", status_code=401)
        return dict(claims)

    def _validate_id_claims(self, claims: Mapping[str, Any], *, nonce: str, audience: str) -> dict[str, Any]:
        issuer = claims.get("iss")
        if issuer != self.config.issuer:
            raise OAuthError("invalid_id_token", "The ID token issuer is invalid.", status_code=401)
        aud = claims.get("aud")
        audiences = aud if isinstance(aud, Sequence) and not isinstance(aud, (str, bytes, bytearray)) else [aud]
        if audience not in audiences:
            raise OAuthError("invalid_id_token", "The ID token audience is invalid.", status_code=401)
        if claims.get("nonce") != nonce:
            raise OAuthError("invalid_id_token", "The ID token nonce did not match.", status_code=401)
        subject = claims.get("sub")
        if not isinstance(subject, str) or not subject.strip():
            raise OAuthError("invalid_id_token", "The ID token did not contain a subject.", status_code=401)
        try:
            expiry = float(claims.get("exp"))
        except (TypeError, ValueError) as exc:
            raise OAuthError("invalid_id_token", "The ID token expiration is invalid.", status_code=401) from exc
        if expiry <= float(self.clock()) - 5:
            raise OAuthError("invalid_id_token", "The ID token has expired.", status_code=401)
        if "nbf" in claims:
            try:
                if float(claims["nbf"]) > float(self.clock()) + 5:
                    raise OAuthError("invalid_id_token", "The ID token is not active yet.", status_code=401)
            except (TypeError, ValueError) as exc:
                raise OAuthError("invalid_id_token", "The ID token not-before claim is invalid.", status_code=401) from exc
        return dict(claims)

    def verify_id_token(self, id_token: str, *, nonce: str, audience: str) -> dict[str, Any]:
        claims = self._call_verifier(id_token, nonce=nonce, audience=audience)
        return self._validate_id_claims(claims, nonce=nonce, audience=audience)

    def complete_authorization(self, query: Mapping[str, Any]) -> dict[str, Any]:
        """Validate a callback, exchange its code, and persist the account."""

        state_value = query.get("state")
        state = state_value[0] if isinstance(state_value, (list, tuple)) and state_value else state_value
        if not isinstance(state, str) or not state:
            raise OAuthError("invalid_state", "The OAuth state is missing.", status_code=400)
        attempt = self._pending.pop(state, None)
        if attempt is None or attempt.expires_at <= float(self.clock()):
            raise OAuthError("invalid_state", "The OAuth state is invalid or expired.", status_code=400)

        error = query.get("error")
        if isinstance(error, (list, tuple)):
            error = error[0] if error else None
        if error:
            code = str(error)
            description = query.get("error_description") or "Sign in was not completed."
            if isinstance(description, (list, tuple)):
                description = description[0] if description else "Sign in was not completed."
            raise OAuthError(code, str(description), status_code=400)

        code_value = query.get("code")
        code = code_value[0] if isinstance(code_value, (list, tuple)) and code_value else code_value
        if not isinstance(code, str) or not code:
            raise OAuthError("invalid_callback", "The callback did not contain an authorization code.", status_code=400)
        callback_client_value = query.get("client_id")
        callback_client = (
            callback_client_value[0]
            if isinstance(callback_client_value, (list, tuple)) and callback_client_value
            else callback_client_value
        )
        if attempt.initial_registration:
            if not isinstance(callback_client, str) or not callback_client or callback_client == DYNAMIC_AGENT_CLIENT:
                raise OAuthError("registration_incomplete", "The callback did not contain the issued client ID.", status_code=400)
            client_id = callback_client
        else:
            if callback_client is not None and callback_client != attempt.client_id:
                raise OAuthError("invalid_client", "The callback client ID did not match the pending sign-in.", status_code=400)
            client_id = attempt.client_id

        token_payload = self._exchange_code(code, attempt, client_id)
        id_token = token_payload.get("id_token")
        if not isinstance(id_token, str) or not id_token:
            raise OAuthError("invalid_id_token", "The token response did not contain an ID token.", status_code=502)
        claims = self.verify_id_token(id_token, nonce=attempt.nonce, audience=client_id)
        subject = str(claims["sub"])
        previous = self.storage.get_record(client_id)
        if previous and previous.get("subject") and previous.get("subject") != subject:
            raise OAuthError("account_mismatch", "The returned account did not match the selected ChatGPT account.", status_code=400)

        access_token = token_payload.get("access_token")
        if not isinstance(access_token, str) or not access_token:
            raise OAuthError("invalid_token_response", "The token response did not contain an access token.", status_code=502)
        scopes = _normalize_scopes(token_payload.get("scope"))
        if not scopes:
            scopes = _normalize_scopes(token_payload.get("scopes"))
        now = float(self.clock())
        expires_at: float | None = None
        if token_payload.get("expires_at") is not None:
            try:
                expires_at = float(token_payload["expires_at"])
            except (TypeError, ValueError):
                expires_at = None
        if expires_at is None and token_payload.get("expires_in") is not None:
            try:
                expires_at = now + float(token_payload["expires_in"])
            except (TypeError, ValueError):
                expires_at = None
        earliest_refresh_at: float | None = None
        if token_payload.get("earliest_refresh_at") is not None:
            try:
                earliest_refresh_at = float(token_payload["earliest_refresh_at"])
            except (TypeError, ValueError):
                earliest_refresh_at = None
        record = {
            "client_id": client_id,
            "ext_agent_host_id": self.host_id,
            "issuer": self.config.issuer,
            "subject": subject,
            "email": claims.get("email") if isinstance(claims.get("email"), str) else None,
            "name": claims.get("name") if isinstance(claims.get("name"), str) else None,
            "id_token": id_token,
            "access_token": access_token,
            "refresh_token": token_payload.get("refresh_token") or (previous or {}).get("refresh_token"),
            "token_type": token_payload.get("token_type") or "Bearer",
            "expires_at": expires_at,
            "earliest_refresh_at": earliest_refresh_at,
            "scopes": scopes,
            "plan_access": PLAN_SCOPE in scopes,
            "saved_at": now,
        }
        self.storage.save_record(client_id, record, activate=True)
        return self.status(client_id)

    # Callback terminology used by a few integrations.
    handle_callback = complete_authorization

    def _record_or_error(self, client_id: str | None = None) -> tuple[str, dict[str, Any]]:
        selected = client_id or self.storage.get_active_client_id()
        if not selected:
            raise OAuthError("not_connected", "No ChatGPT account is connected.", status_code=401)
        record = self.storage.get_record(selected)
        if not record:
            raise OAuthError("not_connected", "No ChatGPT account is connected.", status_code=401)
        return selected, record

    def _require_plan_scope(self, record: Mapping[str, Any]) -> None:
        scopes = set(_normalize_scopes(record.get("scopes")))
        if PLAN_SCOPE not in scopes:
            raise OAuthError(
                "insufficient_scope",
                "ChatGPT plan usage is not enabled for this account.",
                status_code=403,
            )

    def _needs_refresh(self, record: Mapping[str, Any], *, force: bool = False) -> bool:
        if force:
            return True
        token = record.get("access_token")
        if not isinstance(token, str) or not token:
            return True
        earliest_refresh_at = record.get("earliest_refresh_at")
        if earliest_refresh_at is not None:
            try:
                if float(self.clock()) < float(earliest_refresh_at):
                    return False
            except (TypeError, ValueError):
                pass
        expires_at = record.get("expires_at")
        if expires_at is None:
            return False
        try:
            return float(expires_at) <= float(self.clock()) + float(self.config.refresh_skew)
        except (TypeError, ValueError):
            return True

    def refresh_access_token(self, client_id: str | None = None, *, force: bool = False) -> str:
        selected, record = self._record_or_error(client_id)
        if not self._needs_refresh(record, force=force):
            return str(record["access_token"])
        with self._lock_for(selected):
            # Re-read after waiting for a concurrent refresh so a rotating
            # refresh token is consumed only once per process.
            _, record = self._record_or_error(selected)
            if not self._needs_refresh(record, force=force):
                return str(record["access_token"])
            refresh_token = record.get("refresh_token")
            if not isinstance(refresh_token, str) or not refresh_token:
                raise OAuthError("token_expired", "The ChatGPT session needs sign-in again.", status_code=401)
            response = self._form_request(
                self.config.token_endpoint,
                {
                    "grant_type": "refresh_token",
                    "client_id": selected,
                    "refresh_token": refresh_token,
                    "resource": self.config.resource,
                },
            )
            if response.status < 200 or response.status >= 300:
                error = _response_error(response)
                if error.code in UNUSABLE_REFRESH_CODES:
                    self.storage.clear_tokens(selected)
                raise error
            payload = _json_body(response)
            if not isinstance(payload, Mapping) or not isinstance(payload.get("access_token"), str):
                raise OAuthError("invalid_token_response", "The refresh response did not contain an access token.", status_code=502)
            now = float(self.clock())
            try:
                expires_at = now + float(payload.get("expires_in")) if payload.get("expires_in") is not None else record.get("expires_at")
            except (TypeError, ValueError):
                expires_at = record.get("expires_at")
            scopes = _normalize_scopes(payload.get("scope")) or _normalize_scopes(record.get("scopes"))
            earliest_refresh_at = payload.get("earliest_refresh_at", record.get("earliest_refresh_at"))
            updated = dict(record)
            updated.update(
                {
                    "access_token": payload["access_token"],
                    # A successful response normally rotates this value.  A
                    # provider may omit it when rotation is not needed; keep
                    # the existing token in that case.
                    "refresh_token": payload.get("refresh_token") or refresh_token,
                    "token_type": payload.get("token_type") or record.get("token_type") or "Bearer",
                    "expires_at": expires_at,
                    "earliest_refresh_at": earliest_refresh_at,
                    "scopes": scopes,
                    "plan_access": PLAN_SCOPE in scopes,
                    "saved_at": now,
                }
            )
            if isinstance(payload.get("id_token"), str) and payload.get("id_token"):
                updated["id_token"] = payload["id_token"]
            self.storage.save_record(selected, updated, activate=True)
            return str(updated["access_token"])

    # Common names for callers that do not need to distinguish an access-token
    # refresh from general authorization.
    ensure_access_token = refresh_access_token
    refresh_if_needed = refresh_access_token

    def revoke(self, client_id: str | None = None) -> bool:
        selected = client_id or self.storage.get_active_client_id()
        if not selected:
            return True
        record = self.storage.get_record(selected)
        if not record:
            return True
        refresh_token = record.get("refresh_token")
        confirmed = True
        if isinstance(refresh_token, str) and refresh_token:
            try:
                response = self._form_request(
                    self.config.revocation_endpoint,
                    {
                        "token": refresh_token,
                        "token_type_hint": "refresh_token",
                        "client_id": selected,
                    },
                )
                confirmed = 200 <= response.status < 300
            except OAuthError:
                confirmed = False
        # Local sign-out always stops use of the tokens, even if the remote
        # endpoint is temporarily unavailable.  The result tells the UI
        # whether remote revocation was confirmed.
        self.storage.clear_tokens(selected)
        return confirmed

    def disconnect(self, client_id: str | None = None) -> dict[str, Any]:
        selected = client_id or self.storage.get_active_client_id()
        confirmed = self.revoke(selected)
        return {
            "disconnected": True,
            "revocation_confirmed": confirmed,
            "client_id": selected,
        }

    def _catalog_url(self) -> str:
        return f"{self.config.api_base_url.rstrip('/')}/models"

    @staticmethod
    def filter_visible_models(payload: Any) -> list[dict[str, str]]:
        models: Any = payload.get("models") if isinstance(payload, Mapping) else None
        if models is None and isinstance(payload, Mapping):
            models = payload.get("data")
        if not isinstance(models, Sequence) or isinstance(models, (str, bytes, bytearray)):
            return []
        visible: list[dict[str, str]] = []
        for model in models:
            if not isinstance(model, Mapping) or model.get("visibility") != "list":
                continue
            slug = model.get("slug") or model.get("id")
            display_name = model.get("display_name") or model.get("name") or slug
            if isinstance(slug, str) and slug and isinstance(display_name, str):
                visible.append({"slug": slug, "display_name": display_name})
        return visible

    def list_models(self, client_id: str | None = None, *, force: bool = False) -> list[dict[str, str]]:
        selected, record = self._record_or_error(client_id)
        self._require_plan_scope(record)
        now = float(self.clock())
        cached = self._cache.get(selected)
        if not force and cached and cached[0] > now:
            return copy.deepcopy(cached[1])
        token = self.refresh_access_token(selected)
        refreshed_record = self.storage.get_record(selected) or record
        self._require_plan_scope(refreshed_record)
        response = self._request(
            "GET",
            self._catalog_url(),
            headers={"Accept": "application/json", "Authorization": f"Bearer {token}"},
        )
        if response.status < 200 or response.status >= 300:
            error = _response_error(response)
            if error.status_code == 401 or error.code in {"invalid_token", "subscription_sharing_invalid_user"}:
                self.storage.clear_tokens(selected)
            raise error
        models = self.filter_visible_models(_json_body(response))
        self._cache[selected] = (now + float(self.config.model_catalog_ttl), copy.deepcopy(models))
        return models

    def choose_model(self, configured: str | None = None, client_id: str | None = None) -> str:
        """Return an account-visible model without assuming a global slug.

        A configured slug wins only when the signed-in account exposes it.  The
        catalog is already TTL-cached by :meth:`list_models`; otherwise prefer
        a visibly fast/small option and finally the provider's first visible
        model in server order.
        """

        models = self.list_models(client_id)
        if not models:
            raise OAuthError("no_models", "No ChatGPT models are available for this account.", status_code=503)
        requested = str(configured or "").strip()
        if requested and any(item.get("slug") == requested for item in models):
            return requested
        if requested:
            logger.info("Configured ChatGPT model is not account-visible; selecting an available model")
        fast_terms = ("mini", "small", "fast", "instant", "nano")
        for item in models:
            label = f"{item.get('slug', '')} {item.get('display_name', '')}".lower()
            if any(term in label for term in fast_terms):
                return str(item["slug"])
        return str(models[0]["slug"])

    select_model = choose_model

    # A named alias makes the TTL behavior explicit in callers/tests.
    model_catalog = list_models

    def stream_responses(self, payload: Mapping[str, Any], client_id: str | None = None) -> Iterable[bytes]:
        selected, record = self._record_or_error(client_id)
        self._require_plan_scope(record)
        token = self.refresh_access_token(selected)
        refreshed_record = self.storage.get_record(selected) or record
        self._require_plan_scope(refreshed_record)
        if not isinstance(payload, Mapping):
            raise OAuthError("invalid_request", "The Responses request must be a JSON object.", status_code=400)
        body = dict(payload)
        # These values are contract requirements for ChatGPT plan usage and
        # cannot be overridden by a caller.
        body["store"] = False
        body["stream"] = True
        encoded = json.dumps(body, separators=(",", ":")).encode("utf-8")
        response = self._request(
            "POST",
            f"{self.config.api_base_url.rstrip('/')}/responses",
            headers={
                "Accept": "text/event-stream",
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
            data=encoded,
            stream=True,
        )
        if response.status < 200 or response.status >= 300:
            error = _response_error(response)
            if error.status_code == 401 or error.code in {"invalid_token", "subscription_sharing_invalid_user"}:
                self.storage.clear_tokens(selected)
            raise error
        return response.iter_bytes()

    # Alias matching the endpoint wording in the documentation.
    stream_response = stream_responses

    def status(self, client_id: str | None = None) -> dict[str, Any]:
        selected = client_id or self.storage.get_active_client_id()
        record = self.storage.get_record(selected) if selected else None
        public = public_record(record)
        scopes = _normalize_scopes((record or {}).get("scopes"))
        connected = bool(record and isinstance(record.get("access_token"), str) and record.get("access_token"))
        return {
            "provider": "chatgpt",
            "connected": connected,
            "client_id": selected if record else None,
            "account": public,
            "scopes": scopes,
            "plan_access": PLAN_SCOPE in scopes and connected,
            "limit_status": "unknown",
            "host_id_present": bool(self.host_id),
        }


# More descriptive aliases used by application code and tests.
ChatGPTOAuthManager = ChatGPTOAuthClient
OAuthClient = ChatGPTOAuthClient


__all__ = [
    "API_BASE_URL",
    "AUTHORIZATION_ENDPOINT",
    "AuthorizationAttempt",
    "ChatGPTOAuthClient",
    "ChatGPTOAuthManager",
    "CHATGPT_RESOURCE",
    "DIRECT_ERROR_CODES",
    "DYNAMIC_AGENT_CLIENT",
    "DYNAMIC_CLIENT_ID",
    "HTTPResult",
    "IDENTITY_SCOPES",
    "ISSUER",
    "JWKS_URI",
    "OAuthConfig",
    "OAuthError",
    "OAuthClient",
    "OAUTH_ERROR_CODES",
    "PLAN_SCOPE",
    "PLAN_USAGE_SCOPE",
    "PLAN_SCOPES",
    "REQUESTED_SCOPE",
    "REQUESTED_SCOPES",
    "RESOURCE",
    "REVOCATION_ENDPOINT",
    "TOKEN_ENDPOINT",
    "UNUSABLE_REFRESH_CODES",
    "UrllibTransport",
    "SCOPES",
    "generate_nonce",
    "generate_pkce_verifier",
    "generate_state",
    "filter_visible_models",
    "new_host_id",
    "pkce_challenge",
    "validate_loopback_url",
]
