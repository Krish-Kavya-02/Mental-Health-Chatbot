# Automatic voice and echo protection

## Capture and playback

The current path is echo-safe half-duplex:

- Disable microphone tracks/uplink while assistant audio is queued, decoding or
  playing, including gaps between sentences.
- Wait for the configured echo tail (default **600 ms**) before resuming.
- Timestamp worklet frames; reject pre-resume and more-than-250-ms-late frames.
- Independently discard pending/playback/tail PCM before server VAD/STT. Incoming
  PCM also cannot cancel an active STT/generation turn.
- Use **Talk now** to explicitly interrupt playback; M toggles mute.
- Playback acknowledgements/watchdogs prevent a lost player from blocking capture
  indefinitely. Early audio packets wait for their matching caption metadata.

AEC/noise suppression/AGC supplement these checks; they are not the sole defense.
Half-duplex cannot hear speech over an assistant reply. Physical room acoustics
and capture accuracy require actual device testing, not just browser fixtures.

`MINDMATE_VIDEO_ECHO_TAIL_MS` permits 300–2000 ms; restart after changing it.

## Recognition and generation

Start discloses online voice/text processing and enables recognition/replies with
version-2 acknowledgement. Opening the page/dialog alone does not capture media,
upload speech, run inference or change consent. Camera, analysis and saving are
separate choices. New sessions precheck microphone; text-only users can disable it.

1. AudioWorklet produces mono 16 kHz PCM. VAD uses 400 ms pre-roll, 60 ms onset,
   default 450 ms silence endpoint, and a 20-second utterance bound.
2. Speech-level checks and bounded gain prepare an in-memory WAV for Groq
   `whisper-large-v3`. No local Whisper fallback or raw-media saving.
3. Shared ASR filters reject silence/outro-like results. Standalone thank-you
   phrases are currently rejected too, so genuine thanks can be dropped. These
   heuristics cannot prove the transcript exactly matches the speaker.
4. Accepted text auto-submits. Saved OAuth uses Luna/none with limited recent
   text context, no camera/Twin/RAG content on this path.
5. Guarded sentences use device-local browser voice where available, otherwise
   local Piper. Missing cloud generation is labelled local support.

Keys stay server-side; cloud revocation is rechecked before upload/delivery.
Unknown/low confidence does not qualify Twin learning. Local crisis detection and
verified resources bypass cloud generation and suppress personalization.

## Verification

Run `scripts/verify_video_chat_ui.py` for synthetic browser/echo tests and
`scripts/verify_video_groq_production.py` for read-only production checks. Outputs
belong in `artifacts/video-chat/`.

A fresh live synthetic benchmark requires explicit flags:

```bash
.venv/Scripts/python.exe scripts/benchmark_video_luna.py --live --allow-groq --allow-luna --runs 2
```

This uses Groq uploads and account allowance, not personal recordings. Old reports
have been deleted. No sub-second response or perfect-recognition claim is made.
