"""Small consent-bound Luna voice replies using the existing saved OAuth account."""
from __future__ import annotations
import asyncio
from contextlib import aclosing
import httpx
from ai_engine.llm import ChatRequest, StreamDelta
from ai_engine.llm.oauth import ChatGPTOAuthClient
from ai_engine.llm.providers.chatgpt_oauth import ChatGPTOAuthProvider
from .dialogue import LocalDialogue

VOICE_PROMPT = """You are MindMate, a supportive companion, not a therapist or crisis service.
Reply naturally in the user's language with at most two short spoken sentences, about 35 words total.
Make the first sentence brief (under 10 words) so it can be spoken promptly. Ask at most one gentle question.
No markdown, lists, emojis, diagnosis, medication advice, clinical claims, phone numbers or URLs.
Never claim camera access or infer feelings from appearance. Do not invent personal facts.
The input is automatic speech recognition: if wording seems unclear, briefly clarify instead of assuming."""


class CloudReplyUnavailable(RuntimeError):
    pass


class _ConsentTransport:
    def __init__(self, client, allowed):
        self.client, self.allowed = client, allowed

    async def stream(self, *, url, headers, json, timeout):
        if not self.allowed():
            raise CloudReplyUnavailable('Video cloud-reply consent is off')
        async with self.client.stream('POST', url, headers=headers, json=json, timeout=timeout) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not self.allowed():
                    raise CloudReplyUnavailable('Video cloud-reply consent was revoked')
                yield line


class LunaDialogue(LocalDialogue):
    """No RAG wait, catalog fetch, local model or provider fallback per turn.

    Keep only four recent text messages; never send camera estimates, Twin
    memories or raw audio to Luna. The existing provider scrubs PII and uses
    store=false, stream=true and reasoning.effort=none.
    """
    def __init__(self, config, *, oauth_factory=None, provider_factory=None, http_client=None):
        self.config = config
        self.oauth_factory = oauth_factory or ChatGPTOAuthClient
        self.provider_factory = provider_factory or ChatGPTOAuthProvider
        self._oauth = None
        self._http = http_client

    def _account(self):
        if self._oauth is None:
            self._oauth = self.oauth_factory()
        return self._oauth

    @property
    def configured(self):
        try:
            status = self._account().status()
            return bool(status.get('connected') and status.get('plan_access'))
        except Exception:
            return False

    @property
    def provider_label(self):
        return 'GPT-6 Luna · cloud · reasoning none'

    async def context(self, text, history):
        return ''  # No retrieval/model warm-up on the critical voice path.

    async def stream(self, text, *, history, context='', summary='', visual_hint='', twin_context='', uncertain=False, allow_cloud=lambda:False):
        if not allow_cloud():
            raise CloudReplyUnavailable('Start a session to allow online replies')
        account = await asyncio.to_thread(self._account)
        if self._http is None:
            self._http = httpx.AsyncClient(trust_env=False, follow_redirects=False,
                limits=httpx.Limits(max_connections=4, max_keepalive_connections=4, keepalive_expiry=90))
        provider = self.provider_factory(
            base_url=account.config.api_base_url,
            model=self.config.reply_model,
            reasoning_effort=self.config.reasoning_effort,
            timeout=self.config.llm_timeout,
            token_provider=account.refresh_access_token,
            transport=_ConsentTransport(self._http, allow_cloud),
        )
        prompt = VOICE_PROMPT + ('\nASR confidence is low: briefly clarify the user\'s meaning instead of assuming details.' if uncertain else '')
        messages = [{'role':'system', 'content':prompt}]
        messages.extend({'role':row['role'], 'content':str(row['text'])[:500]}
                        for row in history[-4:] if row.get('role') in {'user','assistant'})
        messages.append({'role':'user', 'content':text[:4000]})
        request = ChatRequest(messages=messages, model=self.config.reply_model, consent_granted=True)
        async with aclosing(provider.stream_chat(request)) as stream:
            async for event in stream:
                if not allow_cloud():
                    raise CloudReplyUnavailable('Video cloud-reply consent was revoked')
                if isinstance(event, StreamDelta) and event.delta:
                    yield event.delta

    async def aclose(self):
        if self._http is not None:
            await self._http.aclose()
            self._http = None
