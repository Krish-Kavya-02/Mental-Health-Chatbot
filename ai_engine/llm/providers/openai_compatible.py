"""OpenAI-compatible HTTP provider with optional ``httpx`` acceleration.

The module itself uses only the standard library.  ``httpx`` is imported on
the first request when present; a small urllib/worker-thread fallback keeps
the package importable and usable in minimal installations.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import threading
import urllib.error
import urllib.request
from collections.abc import AsyncIterable, Iterable
from typing import Any, Mapping

from ..config import ProviderSettings
from ..errors import ProviderError, ProviderUnavailableError
from ..privacy import scrub_pii
from ..types import (
    ChatRequest,
    ChatResponse,
    StreamDelta,
    StreamDone,
    StreamEvent,
    Usage,
    coerce_message,
    coerce_stream_event,
    coerce_usage,
)
from .base import BaseAsyncLLMProvider, await_or_cancel, ensure_request_with_cancellation


class OpenAICompatibleProvider(BaseAsyncLLMProvider):
    """Provider for chat-completions-compatible endpoints."""

    name = "openai_compatible"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000/v1",
        api_key: str | None = None,
        *,
        model: str = "gpt-4o-mini",
        timeout: float = 45.0,
        max_tokens: int = 512,
        temperature: float = 0.2,
        headers: Mapping[str, str] | None = None,
        transport: Any = None,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name or self.name)
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = max(0.1, float(timeout))
        self.max_tokens = max(1, int(max_tokens))
        self.temperature = float(temperature)
        self.headers = dict(headers or {})
        self.transport = transport

    @classmethod
    def from_settings(cls, settings: ProviderSettings, *, transport: Any = None) -> "OpenAICompatibleProvider":
        return cls(
            base_url=settings.base_url or "http://127.0.0.1:8000/v1",
            api_key=settings.api_key,
            model=settings.model,
            timeout=settings.timeout,
            max_tokens=settings.max_tokens,
            temperature=settings.temperature,
            headers=settings.headers,
            transport=transport,
            name=settings.name,
        )

    async def chat(
        self,
        request: ChatRequest,
        cancellation=None,
        *,
        cancellation_token=None,
    ) -> ChatResponse:
        request = ensure_request_with_cancellation(request, cancellation, cancellation_token)
        async with self._track(request) as token:
            body = self._body(request, stream=False)
            try:
                data = await self._request_json(body, token)
                return self._response_from_json(data, request)
            except asyncio.CancelledError:
                raise
            except ProviderError:
                raise
            except Exception as exc:
                raise ProviderError("provider request failed", provider=self.name, cause=exc) from exc

    async def stream_chat(
        self,
        request: ChatRequest,
        cancellation=None,
        *,
        cancellation_token=None,
    ):
        request = ensure_request_with_cancellation(request, cancellation, cancellation_token)
        async with self._track(request) as token:
            body = self._body(request, stream=True)
            usage: Usage | None = None
            finish_reason = "stop"
            try:
                async for chunk in self._request_stream(body, token):
                    for event in _chunk_events(chunk, provider=self.name, model=request.model or self.model):
                        if isinstance(event, StreamDelta):
                            if event.delta:
                                yield event
                        else:
                            usage = event.usage or usage
                            finish_reason = event.finish_reason or finish_reason
                token.raise_if_cancelled()
                yield StreamDone(
                    usage=usage or Usage(),
                    finish_reason=finish_reason,
                    provider=self.name,
                    model=request.model or self.model,
                )
            except asyncio.CancelledError:
                raise
            except ProviderError:
                raise
            except Exception as exc:
                raise ProviderError("provider request failed", provider=self.name, cause=exc) from exc

    def _body(self, request: ChatRequest, *, stream: bool) -> dict[str, Any]:
        messages = _request_messages(request)
        return {
            "model": request.model or self.model,
            "messages": messages,
            "temperature": self.temperature if request.temperature is None else request.temperature,
            "max_tokens": self.max_tokens if request.max_tokens is None else max(1, int(request.max_tokens)),
            "stream": stream,
            **({"stop": list(request.stop)} if request.stop else {}),
        }

    def _headers(self) -> dict[str, str]:
        result = {"Content-Type": "application/json", **self.headers}
        if self.api_key and "Authorization" not in result:
            result["Authorization"] = f"Bearer {self.api_key}"
        return result

    def _url(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    async def _request_json(self, body: Mapping[str, Any], token) -> Mapping[str, Any]:
        if self.transport is not None:
            return await _transport_json(self.transport, self._url(), self._headers(), body, self.timeout, token)
        try:
            import httpx  # type: ignore[import-not-found]
        except ImportError:
            return await _stdlib_json(self._url(), self._headers(), body, self.timeout, token)
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await await_or_cancel(
                    client.post(self._url(), headers=self._headers(), json=dict(body)),
                    token,
                )
                if getattr(response, "status_code", 200) >= 400:
                    raise ProviderError("provider returned an HTTP error", provider=self.name)
                data = response.json()
                if not isinstance(data, Mapping):
                    raise ProviderError("provider returned an invalid response", provider=self.name)
                return data
        except asyncio.CancelledError:
            raise
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError("provider request failed", provider=self.name, cause=exc) from exc

    async def _request_stream(self, body: Mapping[str, Any], token):
        if self.transport is not None:
            async for item in _transport_stream(
                self.transport,
                self._url(),
                self._headers(),
                body,
                self.timeout,
                token,
            ):
                yield item
            return
        try:
            import httpx  # type: ignore[import-not-found]
        except ImportError:
            async for line in _stdlib_lines(self._url(), self._headers(), body, self.timeout, token):
                yield line
            return

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                async with client.stream(
                    "POST",
                    self._url(),
                    headers=self._headers(),
                    json=dict(body),
                ) as response:
                    if getattr(response, "status_code", 200) >= 400:
                        raise ProviderError("provider returned an HTTP error", provider=self.name)
                    iterator = response.aiter_lines()
                    while True:
                        try:
                            line = await await_or_cancel(iterator.__anext__(), token)
                        except StopAsyncIteration:
                            break
                        yield line
        except asyncio.CancelledError:
            raise
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError("provider request failed", provider=self.name, cause=exc) from exc

    def _response_from_json(self, data: Mapping[str, Any], request: ChatRequest) -> ChatResponse:
        choices = data.get("choices") or []
        choice = choices[0] if isinstance(choices, list) and choices else {}
        if not isinstance(choice, Mapping):
            choice = {}
        message = choice.get("message", {})
        content = ""
        if isinstance(message, Mapping):
            content = _content_text(message.get("content", ""))
        if not content:
            content = _content_text(choice.get("text", ""))
        finish_reason = str(choice.get("finish_reason") or "stop")
        usage = coerce_usage(data.get("usage"))
        return ChatResponse(
            text=content,
            usage=usage or Usage(),
            finish_reason=finish_reason,
            provider=self.name,
            model=request.model or self.model,
        )


def _request_messages(request: ChatRequest) -> list[dict[str, str]]:
    if request.messages:
        return [
            {
                "role": message.role,
                "content": scrub_pii(message.content),
            }
            for message in (coerce_message(item) for item in request.messages)
            if message.content
        ]
    messages: list[dict[str, str]] = []
    if request.system_prompt:
        messages.append({"role": "system", "content": scrub_pii(request.system_prompt)})
    for item in request.history:
        message = coerce_message(item)
        if message.content:
            messages.append({"role": message.role, "content": scrub_pii(message.content)})
    if request.retrieval_snippets:
        context = "\n\n".join(scrub_pii(str(item)) for item in request.retrieval_snippets)
        messages.append({"role": "system", "content": f"Relevant context:\n{context}"})
    if request.current_text:
        messages.append({"role": "user", "content": scrub_pii(request.current_text)})
    return messages


def _chunk_events(chunk: Any, *, provider: str, model: str) -> list[StreamEvent]:
    if isinstance(chunk, (StreamDelta, StreamDone)):
        return [chunk]
    if isinstance(chunk, bytes):
        chunk = chunk.decode("utf-8", errors="replace")
    if isinstance(chunk, str):
        events: list[StreamEvent] = []
        for line in chunk.splitlines() or [chunk]:
            event = _sse_event(line, provider=provider, model=model)
            if event is not None:
                events.append(event)
        if not events and chunk.strip() and not chunk.lstrip().startswith("data:"):
            events.append(StreamDelta(chunk, provider=provider, model=model))
        return events
    if isinstance(chunk, Mapping):
        if "choices" in chunk or "usage" in chunk:
            event = _sse_event(json.dumps(chunk), provider=provider, model=model)
            return [event] if event is not None else []
        return [coerce_stream_event(chunk, provider=provider)]
    return [coerce_stream_event(chunk, provider=provider)]


def _sse_event(line: str, *, provider: str, model: str) -> StreamEvent | None:
    value = line.strip()
    if not value or value.startswith(":"):
        return None
    if value.startswith("data:"):
        value = value[5:].strip()
    if value == "[DONE]":
        return StreamDone(provider=provider, model=model)
    try:
        data = json.loads(value)
    except (TypeError, ValueError):
        return StreamDelta(value, provider=provider, model=model)
    if not isinstance(data, Mapping):
        return None
    usage = coerce_usage(data.get("usage"))
    choices = data.get("choices") or []
    choice = choices[0] if isinstance(choices, list) and choices else {}
    if not isinstance(choice, Mapping):
        choice = {}
    delta = choice.get("delta", {})
    content = ""
    if isinstance(delta, Mapping):
        content = _content_text(delta.get("content", delta.get("text", "")))
    elif delta:
        content = _content_text(delta)
    if not content:
        content = _content_text(choice.get("text", ""))
    finish = choice.get("finish_reason")
    if content:
        return StreamDelta(content, provider=provider, model=model)
    if usage is not None or finish:
        return StreamDone(
            usage=usage,
            finish_reason=str(finish or "stop"),
            provider=provider,
            model=model,
        )
    return None


def _content_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, Mapping):
                text = item.get("text") or item.get("content")
                if text:
                    parts.append(str(text))
            elif item:
                parts.append(str(item))
        return "".join(parts)
    return "" if value is None else str(value)


async def _transport_json(transport: Any, url: str, headers: Mapping[str, str], body: Mapping[str, Any], timeout: float, token):
    method = getattr(transport, "post", None) or getattr(transport, "request", None)
    if method is None and callable(transport):
        method = transport
    if method is None:
        raise ProviderUnavailableError("openai_compatible", "transport has no request method")
    result = method(url=url, headers=dict(headers), json=dict(body), timeout=timeout)
    if inspect.isawaitable(result):
        result = await await_or_cancel(result, token)
    if hasattr(result, "json"):
        result = result.json()
    if not isinstance(result, Mapping):
        raise ProviderError("transport returned an invalid response", provider="openai_compatible")
    return result


async def _transport_stream(transport: Any, url: str, headers: Mapping[str, str], body: Mapping[str, Any], timeout: float, token):
    method = getattr(transport, "stream", None)
    if method is None:
        method = getattr(transport, "post", None) or getattr(transport, "request", None)
    if method is None and callable(transport):
        method = transport
    if method is None:
        raise ProviderUnavailableError("openai_compatible", "transport has no stream method")
    result = method(url=url, headers=dict(headers), json=dict(body), timeout=timeout)
    if inspect.isawaitable(result):
        result = await await_or_cancel(result, token)
    if hasattr(result, "__aenter__"):
        result = await result.__aenter__()
    try:
        if hasattr(result, "aiter_lines"):
            iterator = result.aiter_lines()
            while True:
                try:
                    yield await await_or_cancel(iterator.__anext__(), token)
                except StopAsyncIteration:
                    break
        elif isinstance(result, AsyncIterable):
            iterator = result.__aiter__()
            while True:
                try:
                    item = await await_or_cancel(iterator.__anext__(), token)
                except StopAsyncIteration:
                    break
                yield item
        else:
            for item in result if isinstance(result, Iterable) and not isinstance(result, (str, bytes, Mapping)) else (result,):
                token.raise_if_cancelled()
                yield item
    finally:
        close = getattr(result, "aclose", None) or getattr(result, "close", None)
        if close is not None:
            returned = close()
            if inspect.isawaitable(returned):
                await returned


async def _stdlib_json(url: str, headers: Mapping[str, str], body: Mapping[str, Any], timeout: float, token):
    payload = json.dumps(body).encode("utf-8")
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
    stop = threading.Event()
    response_holder: dict[str, Any] = {}

    def put(kind: str, value: Any) -> None:
        try:
            loop.call_soon_threadsafe(queue.put_nowait, (kind, value))
        except RuntimeError:
            pass

    def worker() -> None:
        response = None
        try:
            request_obj = urllib.request.Request(url, data=payload, headers=dict(headers), method="POST")
            response = urllib.request.urlopen(request_obj, timeout=timeout)
            response_holder["response"] = response
            if getattr(response, "status", 200) >= 400:
                put("error", ProviderError("provider returned an HTTP error", provider="openai_compatible"))
                return
            data = json.loads(response.read().decode("utf-8"))
            if not isinstance(data, Mapping):
                put("error", ProviderError("provider returned an invalid response", provider="openai_compatible"))
            else:
                put("result", data)
        except ProviderError as exc:
            put("error", exc)
        except (urllib.error.URLError, OSError, ValueError) as exc:
            put("error", ProviderError("provider request failed", provider="openai_compatible", cause=exc))
        finally:
            if response is not None:
                try:
                    response.close()
                except OSError:
                    pass
            put("end", None)

    thread = threading.Thread(target=worker, name="llm-http-request", daemon=True)
    thread.start()
    try:
        while True:
            kind, value = await await_or_cancel(queue.get(), token)
            if kind == "result":
                return value
            if kind == "error":
                raise value
            raise ProviderError("provider request failed", provider="openai_compatible")
    finally:
        stop.set()
        response = response_holder.get("response")
        if response is not None:
            try:
                response.close()
            except OSError:
                pass


async def _stdlib_lines(url: str, headers: Mapping[str, str], body: Mapping[str, Any], timeout: float, token):
    payload = json.dumps(body).encode("utf-8")
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
    stop = threading.Event()
    response_holder: dict[str, Any] = {}

    def put(kind: str, value: Any) -> None:
        try:
            loop.call_soon_threadsafe(queue.put_nowait, (kind, value))
        except RuntimeError:
            pass

    def worker() -> None:
        response = None
        try:
            request_obj = urllib.request.Request(url, data=payload, headers=dict(headers), method="POST")
            response = urllib.request.urlopen(request_obj, timeout=timeout)
            response_holder["response"] = response
            if getattr(response, "status", 200) >= 400:
                put("error", ProviderError("provider returned an HTTP error", provider="openai_compatible"))
                return
            while not stop.is_set():
                raw = response.readline()
                if not raw:
                    break
                put("line", raw.decode("utf-8", errors="replace"))
        except ProviderError as exc:
            put("error", exc)
        except (urllib.error.URLError, OSError, ValueError) as exc:
            put("error", ProviderError("provider request failed", provider="openai_compatible", cause=exc))
        finally:
            if response is not None:
                try:
                    response.close()
                except OSError:
                    pass
            put("end", None)

    thread = threading.Thread(target=worker, name="llm-http-stream", daemon=True)
    thread.start()
    try:
        while True:
            kind, value = await await_or_cancel(queue.get(), token)
            if kind == "line":
                yield value
            elif kind == "error":
                raise value
            else:
                return
    finally:
        stop.set()
        response = response_holder.get("response")
        if response is not None:
            try:
                response.close()
            except OSError:
                pass


OpenAIProvider = OpenAICompatibleProvider


__all__ = ["OpenAICompatibleProvider", "OpenAIProvider"]
