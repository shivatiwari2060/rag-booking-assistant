import json
from functools import lru_cache
from typing import Any

import redis

from app.config import get_settings


class ChatMemory:
    """Stores recent messages and booking progress per session in Redis.

    Keys:
      chat:<session_id>:messages  -> list of JSON {"role", "content"}, newest last
      chat:<session_id>:booking   -> JSON with the booking fields collected so far
    Both keys expire after `ttl` seconds of inactivity.
    """

    def __init__(self, client: redis.Redis, limit: int, ttl: int) -> None:
        self.redis: redis.Redis = client
        self.limit: int = limit
        self.ttl: int = ttl

    def _messages_key(self, session_id: str) -> str:
        return f"chat:{session_id}:messages"

    def _booking_key(self, session_id: str) -> str:
        return f"chat:{session_id}:booking"

    def session_exists(self, session_id: str) -> bool:
        return bool(self.redis.exists(self._messages_key(session_id)))

    def add_message(self, session_id: str, role: str, content: str) -> None:
        key = self._messages_key(session_id)
        pipe = self.redis.pipeline()
        pipe.rpush(key, json.dumps({"role": role, "content": content}))
        pipe.ltrim(key, -self.limit, -1)
        pipe.expire(key, self.ttl)
        pipe.execute()

    def get_history(self, session_id: str) -> list[dict[str, str]]:
        raw: list[str] = self.redis.lrange(self._messages_key(session_id), 0, -1)  # type: ignore[assignment]
        return [json.loads(item) for item in raw]

    def get_booking_state(self, session_id: str) -> dict[str, Any] | None:
        raw = self.redis.get(self._booking_key(session_id))
        return json.loads(raw) if raw else None  # type: ignore[arg-type]

    def save_booking_state(self, session_id: str, state: dict[str, Any]) -> None:
        self.redis.set(self._booking_key(session_id), json.dumps(state), ex=self.ttl)

    def clear_booking_state(self, session_id: str) -> None:
        self.redis.delete(self._booking_key(session_id))


@lru_cache
def get_memory() -> ChatMemory:
    s = get_settings()
    client = redis.Redis.from_url(s.redis_url, decode_responses=True)
    return ChatMemory(client, s.history_limit, s.history_ttl_seconds)
