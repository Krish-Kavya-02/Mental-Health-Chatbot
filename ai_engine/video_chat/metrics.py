"""Timing-only instrumentation; never includes transcript content."""
from __future__ import annotations
from dataclasses import dataclass, field
import time


@dataclass
class TurnMetrics:
    turn_id: int
    start: float = field(default_factory=time.perf_counter)
    points: dict[str, float] = field(default_factory=dict)

    def mark(self, name: str):
        self.points.setdefault(name, round((time.perf_counter() - self.start) * 1000, 2))

    def payload(self):
        return {'turn_id': self.turn_id, **self.points}


STATES = {'IDLE', 'LISTENING', 'USER_SPEAKING', 'ENDPOINTING', 'TRANSCRIBING', 'THINKING', 'SPEAKING', 'DEGRADED', 'ENDED'}
ALLOWED = {
    'IDLE': {'LISTENING', 'DEGRADED', 'ENDED'},
    'LISTENING': {'USER_SPEAKING', 'THINKING', 'TRANSCRIBING', 'DEGRADED', 'ENDED'},
    'USER_SPEAKING': {'ENDPOINTING', 'THINKING', 'LISTENING', 'DEGRADED', 'ENDED'},
    'ENDPOINTING': {'TRANSCRIBING', 'LISTENING', 'DEGRADED', 'ENDED'},
    'TRANSCRIBING': {'THINKING', 'LISTENING', 'USER_SPEAKING', 'DEGRADED', 'ENDED'},
    'THINKING': {'SPEAKING', 'LISTENING', 'USER_SPEAKING', 'TRANSCRIBING', 'DEGRADED', 'ENDED'},
    'SPEAKING': {'USER_SPEAKING', 'LISTENING', 'THINKING', 'TRANSCRIBING', 'DEGRADED', 'ENDED'},
    'DEGRADED': {'LISTENING', 'USER_SPEAKING', 'TRANSCRIBING', 'THINKING', 'SPEAKING', 'ENDED'},
    'ENDED': set(),
}


@dataclass
class StateMachine:
    state: str = 'IDLE'
    transitions: list[dict] = field(default_factory=list)

    def move(self, target: str):
        if target == self.state:
            return False
        if target not in ALLOWED[self.state]:
            raise ValueError(f'Invalid video state transition: {self.state} -> {target}')
        self.transitions.append({'from': self.state, 'to': target, 'at': round(time.perf_counter(), 4)})
        self.transitions = self.transitions[-100:]
        self.state = target
        return True
