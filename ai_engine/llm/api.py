"""FastAPI routes for the local Sign in with ChatGPT integration.

The route layer only returns connection metadata and an authorization URL.  It
never serializes access, refresh, or ID tokens.  OAuth transactions remain in
the server-side :class:`~ai_engine.llm.oauth.ChatGPTOAuthClient` instance.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import urlparse

from .oauth import (
    ChatGPTOAuthClient,
    OAuthConfig,
    OAuthError,
)
from .storage import CredentialStore

try:  # FastAPI is a project dependency, but keep imports safe in minimal envs.
    from fastapi import APIRouter, Body, FastAPI, Request
    from fastapi.responses import JSONResponse, StreamingResponse
except Exception:  # pragma: no cover - exercised only without optional deps
    APIRouter = None  # type: ignore[assignment]
    Body = None  # type: ignore[assignment]
    FastAPI = None  # type: ignore[assignment]
    Request = Any  # type: ignore[assignment,misc]
    JSONResponse = None  # type: ignore[assignment]
    StreamingResponse = None  # type: ignore[assignment]


LOOPBACK_HOSTS = frozenset({"127.0.0.1"})
DISALLOWED_PROVIDERS = frozenset(
    {
        "codex",
        "codex_app_server",
        "codex-app-server",
        "backend-api",
        "chatgpt_backend",
        "chatgpt-backend",
    }
)


def _error_status(error: OAuthError) -> int:
    if error.code in {"insufficient_scope", "plan_scope_missing"}:
        return 403
    if error.code in {"not_connected", "invalid_token", "invalid_id_token", "token_expired"}:
        return 401
    if error.code in {"network_error", "jwks_unavailable", "subscription_sharing_usage_unavailable", "subscription_sharing_user_unavailable"}:
        return 503
    if error.code == "subscription_sharing_usage_limit_exceeded":
        return 429
    if error.status_code:
        return error.status_code
    return 400


def _error_response(error: OAuthError) -> Any:
    if JSONResponse is None:  # pragma: no cover
        raise error
    return JSONResponse(status_code=_error_status(error), content=error.public_payload())


def _request_host(request: Any) -> str | None:
    client = getattr(request, "client", None)
    host = getattr(client, "host", None)
    if host:
        return str(host).split("%", 1)[0].lower()
    parsed = urlparse(str(getattr(getattr(request, "url", None), "__str__", lambda: "")()))
    return parsed.hostname.lower() if parsed.hostname else None


def _validate_origin(request: Any, config: OAuthConfig) -> None:
    """Reject cross-origin browser calls and non-loopback callback requests."""

    if not config.enforce_loopback:
        # Even in mock-server mode, reject an explicit localhost origin.  The
        # callback URI itself is still checked by OAuthConfig.
        origin = getattr(request, "headers", {}).get("origin") if getattr(request, "headers", None) else None
        if origin and urlparse(origin).hostname == "localhost":
            raise OAuthError("invalid_origin", "The request origin is not allowed.", status_code=403)
        return
    host = _request_host(request)
    if host not in LOOPBACK_HOSTS:
        raise OAuthError("loopback_required", "This OAuth endpoint accepts loopback requests only.", status_code=403)
    request_url = getattr(request, "url", None)
    request_hostname = getattr(request_url, "hostname", None)
    if request_hostname and str(request_hostname).lower() not in LOOPBACK_HOSTS:
        raise OAuthError("loopback_required", "This OAuth endpoint accepts loopback requests only.", status_code=403)
    origin = getattr(request, "headers", {}).get("origin") if getattr(request, "headers", None) else None
    if not origin:
        return
    parsed = urlparse(origin)
    if parsed.scheme not in {"http", "https"} or parsed.hostname in {None, "localhost"}:
        raise OAuthError("invalid_origin", "The request origin is not allowed.", status_code=403)
    normalized = f"{parsed.scheme}://{parsed.netloc}"
    allowed = set(config.allowed_origins) | {config.callback_origin}
    if normalized not in allowed:
        raise OAuthError("invalid_origin", "The request origin is not allowed.", status_code=403)


class LLMProviderService:
    """Small server-side selector for the supported provider layer."""

    def __init__(self, oauth: ChatGPTOAuthClient, *, provider: str = "chatgpt") -> None:
        self.oauth = oauth
        self.provider = "chatgpt_oauth"
        self.model: str | None = None
        self.switch(provider)

    def switch(self, provider: str) -> str:
        normalized = str(provider or "").strip().lower()
        if normalized in DISALLOWED_PROVIDERS:
            raise OAuthError(
                "unsupported_provider",
                "Codex credentials and backends are not supported by this integration.",
                status_code=400,
            )
        aliases = {
            "chatgpt": "chatgpt_oauth",
            "sign_in_with_chatgpt": "chatgpt_oauth",
            "chatgpt_oauth": "chatgpt_oauth",
            "openai": "openai_compatible",
            "openai_compatible": "openai_compatible",
            "groq": "openai_compatible",
            "openrouter": "openai_compatible",
            "fake": "fake",
        }
        if normalized not in aliases:
            raise OAuthError("unsupported_provider", "Choose ChatGPT, an OpenAI-compatible provider, or fake test mode.", status_code=400)
        self.provider = aliases[normalized]
        return self.provider

    def set_model(self, model: str | None) -> str | None:
        value = str(model or "").strip()
        self.model = value or None
        return self.model

    def status(self) -> dict[str, Any]:
        result = self.oauth.status()
        result["provider"] = self.provider
        result["model"] = self.model
        return result


def create_router(service: LLMProviderService | ChatGPTOAuthClient) -> Any:
    """Create an APIRouter for a supplied OAuth client or service."""

    if APIRouter is None:  # pragma: no cover
        raise RuntimeError("FastAPI is required to create the LLM routes")
    if isinstance(service, ChatGPTOAuthClient):
        service = LLMProviderService(service)
    router = APIRouter()
    oauth = service.oauth

    @router.get("/api/llm/status")
    async def status(request: Request) -> Any:
        try:
            _validate_origin(request, oauth.config)
            return service.status()
        except OAuthError as error:
            return _error_response(error)

    @router.post("/api/llm/chatgpt/connect")
    async def connect(request: Request, body: dict[str, Any] | None = Body(default=None)) -> Any:
        try:
            _validate_origin(request, oauth.config)
            body = body or {}
            client_id = body.get("client_id")
            new_account = bool(body.get("new_account", False))
            if client_id is not None and not isinstance(client_id, str):
                raise OAuthError("invalid_client", "The client ID is invalid.", status_code=400)
            if client_id and client_id != "dynamic_agent_client" and oauth.storage.get_record(client_id) is None:
                raise OAuthError("invalid_client", "The selected ChatGPT account is not registered.", status_code=400)
            callback_port = body.get("callback_port")
            if callback_port is not None:
                try:
                    callback_port = int(callback_port)
                except (TypeError, ValueError) as exc:
                    raise OAuthError("invalid_callback", "The callback port is invalid.", status_code=400) from exc
            attempt = oauth.begin_authorization(
                client_id=client_id,
                new_account=new_account,
                callback_port=callback_port,
            )
            if oauth.config.enforce_loopback:
                oauth.start_callback_listener(attempt)
            # The authorization URL is required to launch the system browser.
            # State, nonce, verifier, ID token and access tokens stay server
            # side; no token-shaped fields are returned here.
            return {
                "ok": True,
                "authorization_url": attempt.authorization_url,
                "auth_url": attempt.authorization_url,
                "redirect_uri": attempt.redirect_uri,
                "initial_registration": attempt.initial_registration,
            }
        except OAuthError as error:
            return _error_response(error)

    @router.get("/api/llm/chatgpt/callback")
    async def callback(request: Request) -> Any:
        try:
            _validate_origin(request, oauth.config)
            result = oauth.complete_authorization(dict(request.query_params))
            # complete_authorization already returns a redacted status shape.
            return {"ok": True, **result}
        except OAuthError as error:
            return _error_response(error)

    @router.post("/api/llm/chatgpt/disconnect")
    @router.post("/api/llm/disconnect")
    async def disconnect(request: Request, body: dict[str, Any] | None = Body(default=None)) -> Any:
        try:
            _validate_origin(request, oauth.config)
            body = body or {}
            client_id = body.get("client_id")
            if client_id is not None and not isinstance(client_id, str):
                raise OAuthError("invalid_client", "The client ID is invalid.", status_code=400)
            result = oauth.disconnect(client_id)
            return {"ok": True, **result}
        except OAuthError as error:
            return _error_response(error)

    @router.post("/api/llm/provider")
    @router.post("/api/llm/provider/switch")
    @router.post("/api/llm/chatgpt/provider")
    @router.post("/api/llm/chatgpt/provider/switch")
    async def provider_switch(request: Request, body: dict[str, Any] | None = Body(default=None)) -> Any:
        try:
            _validate_origin(request, oauth.config)
            body = body or {}
            provider = body.get("provider", body.get("name"))
            selected = service.switch(provider)
            model = service.set_model(body.get("model"))
            return {"ok": True, "provider": selected, "model": model}
        except OAuthError as error:
            return _error_response(error)

    @router.get("/api/llm/chatgpt/models")
    @router.get("/api/llm/models")
    async def models(request: Request, force: bool = False) -> Any:
        try:
            _validate_origin(request, oauth.config)
            return {"models": oauth.list_models(force=force)}
        except OAuthError as error:
            return _error_response(error)

    @router.post("/api/llm/chatgpt/responses")
    async def responses(request: Request, body: dict[str, Any] | None = Body(default=None)) -> Any:
        try:
            _validate_origin(request, oauth.config)
            body = dict(body or {})
            client_id = body.pop("client_id", None)
            if client_id is not None and not isinstance(client_id, str):
                raise OAuthError("invalid_client", "The client ID is invalid.", status_code=400)
            stream = oauth.stream_responses(body, client_id)
            return StreamingResponse(stream, media_type="text/event-stream")
        except OAuthError as error:
            return _error_response(error)

    return router


def create_app(
    *,
    oauth: ChatGPTOAuthClient | None = None,
    manager: ChatGPTOAuthClient | None = None,
    config: OAuthConfig | None = None,
    storage: CredentialStore | None = None,
    transport: Any = None,
    id_token_verifier: Any = None,
    jwks: Any = None,
    provider: str = "chatgpt",
) -> Any:
    """Build a FastAPI app with injectable SIWC dependencies."""

    if FastAPI is None:  # pragma: no cover
        raise RuntimeError("FastAPI is required to create the LLM API")
    client = oauth or manager or ChatGPTOAuthClient(
        config=config,
        storage=storage,
        transport=transport,
        id_token_verifier=id_token_verifier,
        jwks=jwks,
    )
    app = FastAPI(title="MindMate LLM API")
    service = LLMProviderService(client, provider=provider)
    app.state.llm_oauth = client
    app.state.llm_provider = service
    app.include_router(create_router(service))
    return app


try:  # Keep a conventional ASGI import target while retaining test seams.
    app = create_app()
except Exception:  # pragma: no cover - only minimal environments
    app = None


__all__ = [
    "LLMProviderService",
    "app",
    "create_app",
    "create_router",
]
