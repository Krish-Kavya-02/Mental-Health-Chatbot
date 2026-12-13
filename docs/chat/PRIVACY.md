# Chat privacy contract

## What may leave this device

Only when cloud-AI consent is enabled and a provider is connected:

- the current message;
- a short bounded conversation history;
- small retrieved snippets when retrieval is enabled; and
- a minimal, consent-gated Twin style summary.

When voice consent is enabled, the selected audio recording is sent to the configured Groq transcription adapter for transcription. Raw audio is never stored by MindMate.

Attachments are held in memory, extracted locally, capped, and included in the cloud provider request only after the one-time attachment notice is acknowledged and cloud-AI consent is enabled. Attachment files are never persisted by the chat page.

## What stays local

- deterministic input/output safety checks;
- the verified crisis resource configuration and crisis latch;
- explicitly saved notes;
- history only when the device-history setting is enabled; and
- consent choices with a timestamp and schema version.

Settings and Chat share `data/consent.json` and the session OAuth client. OAuth tokens remain in the existing protected credential store. The fallback-read repair does not copy or export credentials: a new client selects the established encrypted store if the Windows keyring is empty. Explicit logout is respected and tested. Logs and debug metrics contain provider/timing/fallback metadata only, not message text, prompts, responses, tokens, or audio.

## Honest UI wording

- Connected with cloud consent: `Private · Cloud AI`.
- No usable connection or cloud consent off: `AI not connected` with a Connect action. An account can remain signed in while generation consent is off.
- Offline/fixture mode: `Offline`.

The Conversation notes footer changes with the same state and never claims local processing when a cloud provider is used.
