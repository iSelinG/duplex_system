"""Keep ordered per-session runtime events for UI and diagnostics."""

from threading import RLock
from typing import Any, Dict, List, Optional

from ..domain.messages import RuntimeEvent


class EventStore:
    """Keep ordered bounded events for a single session and cursor-based reads."""
    def __init__(self, session_id: str, capacity: int = 2000) -> None:
        self.session_id = session_id
        self.capacity = capacity
        self._events: List[RuntimeEvent] = []
        self._sequence = 0
        self._lock = RLock()

    def publish(
        self,
        source: str,
        event_type: str,
        payload: Optional[Dict[str, Any]] = None,
        turn_id: Optional[str] = None,
        task_id: Optional[str] = None,
        audio_time_ms: Optional[float] = None,
        causation_id: Optional[str] = None,
    ) -> RuntimeEvent:
        with self._lock:
            self._sequence += 1
            event = RuntimeEvent(
                session_id=self.session_id,
                sequence=self._sequence,
                source=source,
                event_type=event_type,
                payload=payload or {},
                turn_id=turn_id,
                task_id=task_id,
                audio_time_ms=audio_time_ms,
                causation_id=causation_id,
            )
            self._events.append(event)
            if len(self._events) > self.capacity:
                self._events = self._events[-self.capacity :]
            return event

    def after(self, sequence: int) -> List[RuntimeEvent]:
        with self._lock:
            return [event for event in self._events if event.sequence > sequence]

    @property
    def last_sequence(self) -> int:
        with self._lock:
            return self._sequence
