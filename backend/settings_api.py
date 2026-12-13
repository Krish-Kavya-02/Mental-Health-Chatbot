"""Provider-independent local connection, voice and privacy settings."""
from __future__ import annotations

import os
import socket
from typing import Any, Optional
from urllib.parse import urlparse

from fastapi import HTTPException
from pydantic import BaseModel, Field
from ai_engine.chat.stt import GroqWhisperAdapter, GroqConnectionResult, SharedSTTAdapter, groq_configured
from ai_engine.llm.storage import CredentialStore
from ai_engine.llm.oauth import OAuthError


class ConsentPatch(BaseModel):
    cloud_ai: Optional[bool] = None
    voice_groq: Optional[bool] = None
    save_history: Optional[bool] = None
    twin_learning: Optional[bool] = None
    twin_context: Optional[bool] = None
    retrieval: Optional[bool] = None
    attachments: Optional[bool] = None
    notes: Optional[bool] = None


class ProviderSwitch(BaseModel):
    provider: str = "chatgpt"
    model: Optional[str] = None


class ProviderConfigRequest(BaseModel):
    base_url: Optional[str] = Field(default=None, max_length=500)
    model: Optional[str] = Field(default=None, max_length=200)
    api_key: Optional[str] = Field(default=None, max_length=1000)
    remove_key: bool = False


class GroqKeyRequest(BaseModel):
    api_key: str = Field(min_length=1, max_length=200)


class ContextConsent(BaseModel):
    granted: bool


def register_settings_routes(app: Any, services: Any) -> None:
    @app.get("/api/consent")
    def get_consent():
        return {"state": services.consent_state().as_dict(), "life_map": services.life_map().consented}

    @app.patch("/api/consent")
    def patch_consent(request: ConsentPatch):
        changes = request.model_dump(exclude_none=True)
        if changes.get("cloud_ai") and not app.state.chat.runtime.connected():
            raise HTTPException(409, "Connect and configure that provider before enabling cloud replies. Only existing credentials are checked; no message is sent.")
        if changes.get("voice_groq") and not groq_configured():
            raise HTTPException(409, "Add a Groq key in Voice & video before enabling online dictation.")
        try:
            state = services.consent.update("local", **changes) if changes else services.consent_state()
            if changes.get("twin_learning") is False:
                state = services.consent.update("local", twin_context=False)
            return {"state": state.as_dict(), "life_map": services.life_map().consented}
        except Exception as exc:
            raise HTTPException(503, "The privacy choice could not be saved.") from exc

    @app.get("/api/provider/switch")
    def provider_status():
        return app.state.chat.runtime.status()

    @app.post("/api/provider/switch", response_model=None)
    def switch_provider(request: ProviderSwitch):
        choice = request.provider.strip().lower()
        if choice not in {"chatgpt", "chatgpt_oauth", "openai", "openai_compatible", "offline"}:
            raise HTTPException(400, "Choose ChatGPT, a compatible API, or Offline support.")
        if request.model and choice in {"openai", "openai_compatible"}:
            services.settings.write({"model": request.model.strip() or "gpt-4o-mini"})
            provider_config(app, services)
        app.state.chat.runtime.set_provider(choice)
        return {"provider": app.state.chat.runtime.selected, "model": request.model, "status": app.state.chat.runtime.status()}

    @app.get("/api/settings/provider")
    def get_provider():
        return provider_config(app, services)

    @app.post("/api/settings/provider")
    def save_provider(request: ProviderConfigRequest):
        if request.base_url:
            parsed = urlparse(request.base_url.strip())
            if parsed.scheme not in {"https", "http"} or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
                raise HTTPException(400, "Enter a valid provider URL without credentials or query text.")
            if request.base_url and not str(request.base_url).startswith("https://") and parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
                raise HTTPException(400, "Remote provider URLs must use HTTPS. Only local endpoints may use HTTP.")
        if request.model is not None and not request.model.strip():
            raise HTTPException(400, "Enter a model name.")
        if request.api_key is not None and (len(request.api_key.strip()) < 8 or "\n" in request.api_key or "\r" in request.api_key):
            raise HTTPException(400, "Enter a valid provider key.")
        settings = services.settings.read()
        if request.base_url:
            settings["base_url"] = request.base_url.strip().rstrip("/")
        if request.model:
            settings["model"] = request.model.strip()
        try:
            if request.api_key:
                CredentialStore().set_provider_secret("openai_compatible", request.api_key.strip())
            if request.remove_key:
                CredentialStore().delete_provider_secret("openai_compatible")
            services.settings.write(settings)
            provider_config(app, services)
            app.state.chat.runtime.set_provider(settings["provider"])
            return provider_config(app, services)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(503, "Provider settings could not be saved securely.") from exc

    @app.get("/api/settings/groq")
    def get_groq():
        return {"configured": bool(groq_configured()), "environment_configured": bool(str(os.getenv("GROQ_API_KEY") or "").strip())}

    @app.post("/api/settings/groq")
    def save_groq(request: GroqKeyRequest):
        value = request.api_key.strip()
        if not value.startswith("gsk_") or len(value) < 16 or "\n" in value or "\r" in value:
            raise HTTPException(400, "Enter a valid Groq key.")
        try:
            CredentialStore().set_provider_secret("groq", value)
            return get_groq()
        except Exception as exc:
            raise HTTPException(503, "The Groq key could not be stored securely.") from exc

    @app.delete("/api/settings/groq")
    def remove_groq():
        try:
            CredentialStore().delete_provider_secret("groq")
            return get_groq()
        except Exception as exc:
            raise HTTPException(503, "The saved Groq key could not be removed.") from exc

    @app.post("/api/settings/groq/test")
    def test_groq():
        if not groq_configured():
            return {"ok": False, "message": "Add a Groq key before testing the connection."}
        try:
            result = GroqWhisperAdapter(model=os.getenv("MINDMATE_VIDEO_GROQ_MODEL") or "whisper-large-v3", timeout=10).check_connection()
            return {"ok": result.ok, "message": result.message}
        except Exception:
            return {"ok": False, "message": "Groq connection testing failed. The saved key was not changed."}

    @app.post("/api/llm/chatgpt/connect")
    def connect_oauth():
        try:
            client = services.oauth()
            port = free_port()
            attempt = client.begin_authorization(callback_port=port)
            client.start_callback_listener(attempt)
            return {"authorization_url": attempt.authorization_url, "ok": True}
        except OAuthError as exc:
            raise HTTPException(exc.status_code, exc.description) from exc
        except Exception as exc:
            raise HTTPException(503, "ChatGPT sign-in could not start.") from exc

    @app.post("/api/llm/chatgpt/disconnect")
    def disconnect_oauth():
        try:
            return services.oauth().disconnect()
        except OAuthError as exc:
            raise HTTPException(exc.status_code, exc.description) from exc
        except Exception as exc:
            raise HTTPException(503, "The disconnect request could not be completed.")

    @app.get("/api/llm/status")
    def oauth_status():
        status = services.oauth_status()
        return {"provider": "chatgpt_oauth", "connected": bool(status.get("connected") and status.get("plan_access")), "plan_access": bool(status.get("plan_access")), "account": status.get("account")}


def provider_config(_app, services) -> dict:
    settings = services.settings.read()
    try:
        stored = bool(CredentialStore().get_provider_secret("openai_compatible"))
    except Exception:
        stored = False
    environment = bool(os.getenv("OPENAI_API_KEY") or os.getenv("LLM_OPENAI_COMPATIBLE_API_KEY"))
    return {"base_url": settings["base_url"], "model": settings["model"], "configured": stored or environment, "environment_configured": environment}


def free_port() -> int:
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])
    finally:
        probe.close()
