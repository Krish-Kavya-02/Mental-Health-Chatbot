"""Credential-free connection pools and one long-lived Chat I/O loop.

No requests on import/page view. Authentication is supplied per request, cookies
are rejected, proxies/redirects/retries disabled; no media or content is stored.
"""
from __future__ import annotations

import asyncio
import atexit
from http.cookiejar import CookieJar, DefaultCookiePolicy
import threading
import urllib.error

import httpx


class _NoCookies(DefaultCookiePolicy):
    def set_ok(self, *args):
        return False

    def return_ok(self, *args):
        return False


def _options():
    return dict(trust_env=False, follow_redirects=False,
                cookies=CookieJar(policy=_NoCookies()),
                limits=httpx.Limits(max_connections=8,max_keepalive_connections=4,keepalive_expiry=90))


class ChatNetwork:
    def __init__(self):
        self.loop=asyncio.new_event_loop()
        self._async=None
        self._sync=None
        self._lock=threading.Lock()
        self._ready=threading.Event()
        self.thread=threading.Thread(target=self._run,daemon=True,name='mindmate-chat-io')
        self.thread.start()
        self._ready.wait(3)

    def _run(self):
        asyncio.set_event_loop(self.loop)
        self._ready.set()
        self.loop.run_forever()

    async def stream(self, *, url, headers, json, timeout, token=None):
        if asyncio.get_running_loop() is not self.loop:
            raise RuntimeError('Chat transport must use its owning I/O loop')
        if self._async is None:
            self._async=httpx.AsyncClient(**_options())
        async with self._async.stream('POST',url,headers=headers,json=json,timeout=timeout) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                yield line

    def open_speech(self, request, *, timeout, allowed=None):
        from .stt import ALLOWED_STT_HOSTS
        from urllib.parse import urlparse
        parsed=urlparse(request.full_url)
        if parsed.scheme!='https' or parsed.hostname not in ALLOWED_STT_HOSTS or parsed.port not in {None,443} or parsed.username or parsed.password:
            raise ValueError('Speech endpoint is not allowlisted')
        with self._lock:
            if self._sync is None:
                self._sync=httpx.Client(**_options())
        if allowed is not None and not allowed():
            raise PermissionError('Voice consent revoked')
        try:
            response=self._sync.request(request.get_method(),request.full_url,headers=dict(request.header_items()),content=request.data,timeout=timeout)
        except httpx.HTTPError:
            raise urllib.error.URLError('Speech network unavailable') from None
        if response.status_code>=400:
            code=response.status_code;body=response.content;response.close()
            raise urllib.error.HTTPError(request.full_url,code,'Speech request failed',{},None)
        # urllib-style .read() so GroqWhisperAdapter never sees an httpx stream.
        class _Body:
            def __init__(self, data): self._data=data
            def read(self): return self._data
            def close(self): return None
        return _Body(response.content)

    def close(self):
        async def close_async():
            if self._async is not None:
                await self._async.aclose()
        if self.loop.is_running():
            try:asyncio.run_coroutine_threadsafe(close_async(),self.loop).result(3)
            except Exception:pass
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join(3)
        if self._sync is not None:
            self._sync.close()
        if not self.loop.is_running() and not self.loop.is_closed():
            self.loop.close()


class ConsentChatTransport:
    def __init__(self, network, allowed):
        self.network, self.allowed = network, allowed

    async def stream(self, **kwargs):
        if not self.allowed():
            raise PermissionError('Chat cloud consent is off')
        async for line in self.network.stream(**kwargs):
            if not self.allowed():
                raise PermissionError('Chat cloud consent was revoked')
            yield line


_network=None
_network_lock=threading.Lock()


def chat_transport():
    global _network
    with _network_lock:
        if _network is None:
            _network=ChatNetwork()
            atexit.register(_network.close)
        return _network


def chat_groq_adapter(*, allowed=None):
    from .stt import GroqWhisperAdapter
    # Read the current key every turn; the reusable pool stores no auth headers.
    def open_request(request, *, timeout):
        return chat_transport().open_speech(request,timeout=timeout,allowed=allowed)
    return GroqWhisperAdapter(opener=open_request,timeout=12)


def chat_stt_adapter(*, local=None, allowed=None):
    from .stt import SharedSTTAdapter
    return SharedSTTAdapter(local=local,groq=chat_groq_adapter(allowed=allowed))
