"""Versioned control contract, mirrored in web/app.js and PROTOCOL.md."""
from __future__ import annotations
from datetime import datetime, timezone
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field
import struct

PROTOCOL_VERSION = 1
AUDIO_HEADER = struct.Struct('!4sII')


class Consents(BaseModel):
    model_config = ConfigDict(extra='forbid')
    microphone: bool = False
    voice_groq: bool = False
    cloud_ai: bool = False
    camera: bool = False
    analysis: bool = False
    save_transcript: bool = False
    twin_learning: bool = False
    personalization: bool = False
    version: int = 1

    def checked(self):
        return self.model_copy(update={
            'analysis': self.analysis and self.camera,
            'voice_groq': self.voice_groq and self.microphone,
        })


class Control(BaseModel):
    model_config = ConfigDict(extra='forbid')
    type: Literal['session.start', 'session.end', 'settings.update', 'consent.update', 'text.submit', 'mute', 'interrupt', 'playback.started', 'playback.ended', 'device.error', 'ping']
    consents: Consents | None = None
    text: str = Field(default='', max_length=4000)
    turn_id: int = Field(default=0, ge=0)
    seq: int = Field(default=0, ge=0)
    muted: bool = False
    played: bool = True
    code: str = Field(default='', max_length=64)
    rate: float = Field(default=1.0, ge=0.7, le=1.4)
    voice: Literal['piper', 'browser'] = 'piper'


class SaveSelection(BaseModel):
    model_config = ConfigDict(extra='forbid')
    journal: list[int] = Field(default_factory=list, max_length=20)
    twin: list[int] = Field(default_factory=list, max_length=20)


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def pack_audio(turn_id: int, seq: int, wav: bytes) -> bytes:
    return AUDIO_HEADER.pack(b'MMVA', turn_id, seq) + wav
