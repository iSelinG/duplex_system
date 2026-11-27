"""保存活动会话，并根据 HTTP 请求中的会话 ID 查找。"""

from threading import RLock
from typing import Callable, Dict, Optional


class SessionRegistry:
    """把 HTTP 会话 ID 映射到正在运行的 SessionApplication。"""
    def __init__(self, factory: Callable[[], object]) -> None:
        self.factory = factory
        self._sessions: Dict[str, object] = {}
        self._lock = RLock()

    def create(self, factory: Optional[Callable[[], object]] = None):
        session = (factory or self.factory)()
        with self._lock:
            self._sessions[session.id] = session
        return session

    def get(self, session_id: str) -> Optional[object]:
        with self._lock:
            return self._sessions.get(session_id)
