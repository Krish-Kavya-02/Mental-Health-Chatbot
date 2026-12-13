"""Optional LangChain ``BaseChatModel`` adapter.

LangChain is deliberately not a required import for the core package.  When
it is unavailable this module exposes a small async-compatible wrapper with
the same useful methods, so application imports can remain unconditional.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
from typing import Any, AsyncIterator, Mapping, Sequence

from .client import LLMClient
from .types import ChatMessage, ChatRequest, StreamDelta, StreamDone, coerce_message


try:  # Optional dependency; never required to import ``ai_engine.llm``.
    from langchain_core.callbacks import CallbackManagerForLLMRun  # type: ignore[import-not-found]
    from langchain_core.language_models.chat_models import BaseChatModel  # type: ignore[import-not-found]
    from langchain_core.messages import AIMessage, AIMessageChunk  # type: ignore[import-not-found]
    from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult  # type: ignore[import-not-found]
    from pydantic import PrivateAttr  # type: ignore[import-not-found]

    _LANGCHAIN_AVAILABLE = True
except Exception:  # pragma: no cover - depends on environment
    _LANGCHAIN_AVAILABLE = False


def _request_from_messages(messages: Sequence[Any], **kwargs: Any) -> ChatRequest:
    normalized = tuple(coerce_message(item) for item in messages)
    return ChatRequest(
        messages=normalized,
        model=kwargs.get("model"),
        temperature=kwargs.get("temperature"),
        max_tokens=kwargs.get("max_tokens"),
        stop=kwargs.get("stop"),
        timeout=kwargs.get("timeout"),
        consent_granted=True,
    )


def _run_sync(awaitable: Any) -> Any:
    """Run an async client method from LangChain's synchronous hook."""

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(awaitable)

    # A sync LangChain call can be made from an already-running event loop
    # (for example, a notebook).  Run the coroutine in a short-lived helper
    # thread instead of trying to nest event loops.
    result: list[Any] = []
    error: list[BaseException] = []

    def worker() -> None:
        try:
            result.append(asyncio.run(awaitable))
        except BaseException as exc:  # re-raised in the caller's context
            error.append(exc)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(worker).result()
    if error:
        raise error[0]
    return result[0] if result else None


if _LANGCHAIN_AVAILABLE:

    class LangChainChatModel(BaseChatModel):  # type: ignore[misc,valid-type]
        """Bridge ``LLMClient`` to LangChain's chat model interface."""

        _client: Any = PrivateAttr()

        def __init__(self, client: Any = None, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            object.__setattr__(self, "_client", client or LLMClient())

        @property
        def _llm_type(self) -> str:
            return "provider_agnostic_llm"

        @property
        def _identifying_params(self) -> Mapping[str, Any]:
            return {"provider": "provider_agnostic"}

        def _generate(
            self,
            messages: list[Any],
            stop: list[str] | None = None,
            run_manager: CallbackManagerForLLMRun | None = None,
            **kwargs: Any,
        ) -> ChatResult:
            response = _run_sync(self._client.chat(_request_from_messages(messages, **kwargs)))
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content=response.text))],
                llm_output={"usage": response.usage.as_dict() if response.usage else None},
            )

        async def _agenerate(
            self,
            messages: list[Any],
            stop: list[str] | None = None,
            run_manager: Any = None,
            **kwargs: Any,
        ) -> ChatResult:
            response = await self._client.chat(_request_from_messages(messages, **kwargs))
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content=response.text))],
                llm_output={"usage": response.usage.as_dict() if response.usage else None},
            )

        def _stream(
            self,
            messages: list[Any],
            stop: list[str] | None = None,
            run_manager: CallbackManagerForLLMRun | None = None,
            **kwargs: Any,
        ):
            response = _run_sync(self._client.chat(_request_from_messages(messages, **kwargs)))
            yield ChatGenerationChunk(message=AIMessageChunk(content=response.text))

        async def _astream(
            self,
            messages: list[Any],
            stop: list[str] | None = None,
            run_manager: Any = None,
            **kwargs: Any,
        ) -> AsyncIterator[Any]:
            async for event in self._client.stream_chat(_request_from_messages(messages, **kwargs)):
                if isinstance(event, StreamDelta) and event.delta:
                    yield ChatGenerationChunk(message=AIMessageChunk(content=event.delta))

else:

    class LangChainChatModel:
        """Dependency-free fallback with the adapter's async surface."""

        def __init__(self, client: Any = None, **_: Any) -> None:
            self._client = client or LLMClient()

        @property
        def _llm_type(self) -> str:
            return "provider_agnostic_llm"

        async def _agenerate(self, messages: Sequence[Any], **kwargs: Any) -> Any:
            return await self._client.chat(_request_from_messages(messages, **kwargs))

        async def _astream(self, messages: Sequence[Any], **kwargs: Any) -> AsyncIterator[Any]:
            async for event in self._client.stream_chat(_request_from_messages(messages, **kwargs)):
                yield event

        async def ainvoke(self, messages: Sequence[Any], **kwargs: Any) -> Any:
            return await self._agenerate(messages, **kwargs)

        async def astream(self, messages: Sequence[Any], **kwargs: Any) -> AsyncIterator[Any]:
            async for event in self._astream(messages, **kwargs):
                yield event

        def invoke(self, messages: Sequence[Any], **kwargs: Any) -> Any:
            return _run_sync(self._agenerate(messages, **kwargs))


ProviderChatModel = LangChainChatModel
LLMChatModel = LangChainChatModel


def as_langchain_model(client: Any = None) -> LangChainChatModel:
    return LangChainChatModel(client=client)


__all__ = ["LLMChatModel", "LangChainChatModel", "ProviderChatModel", "as_langchain_model"]
