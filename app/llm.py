import json
import logging
import time
from functools import lru_cache
from typing import TypeVar

import groq
from pydantic import BaseModel, ValidationError

from app.config import get_settings

logger = logging.getLogger(__name__)

Message = dict[str, str]
ModelT = TypeVar("ModelT", bound=BaseModel)


class LLMError(Exception):
    """Groq call failed (bad key, network problem, server error, unusable output)."""


class LLMRateLimitError(LLMError):
    """Groq kept returning 429 even after retrying."""


class GroqClient:
    """Thin wrapper over the Groq SDK with retries for the free-tier rate limits."""

    def __init__(self, api_key: str, model: str, timeout: float, max_retries: int) -> None:
        self.model: str = model
        self.max_retries: int = max_retries
        self.client: groq.Groq | None = None
        if api_key:
            self.client = groq.Groq(api_key=api_key, timeout=timeout, max_retries=0)

    def chat(
        self, messages: list[Message], json_mode: bool = False, temperature: float = 0.2
    ) -> str:
        """Send messages to Groq and return the reply text.

        On a 429 it waits 1s, 2s, 4s... (or whatever Retry-After says) and tries again.
        """
        if self.client is None:
            raise LLMError("GROQ_API_KEY is not set. Add it to your .env file.")


        response_format = {"type": "json_object"} if json_mode else groq.NOT_GIVEN

        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,  # type: ignore[arg-type]
                    temperature=temperature,
                    response_format=response_format,  # type: ignore[arg-type]
                )
                return response.choices[0].message.content or ""
            except groq.RateLimitError as exc:
                if attempt == self.max_retries:
                    raise LLMRateLimitError("Groq rate limit reached") from exc
                wait = _retry_after(exc) or 2**attempt
                logger.warning("Groq 429, retrying in %.1fs (attempt %d)", wait, attempt + 1)
                time.sleep(wait)
            except groq.APITimeoutError as exc:
                raise LLMError("Groq request timed out") from exc
            except groq.APIError as exc:
                raise LLMError(f"Groq request failed: {exc}") from exc
        raise LLMError("unreachable")

    def chat_json(self, messages: list[Message], model: type[ModelT]) -> ModelT:
        """Ask for JSON output and validate it with a Pydantic model.

        If the reply isn't valid, I send the error back once and let the model fix it.
        """
        reply = self.chat(messages, json_mode=True, temperature=0)
        try:
            return model.model_validate(json.loads(reply))
        except (json.JSONDecodeError, ValidationError) as exc:
            logger.warning("Invalid JSON from Groq, retrying once: %s", exc)
            fix_request = f"That JSON was invalid ({exc}). Reply with corrected JSON only."
            retry_messages = messages + [
                {"role": "assistant", "content": reply},
                {"role": "user", "content": fix_request},
            ]
            reply = self.chat(retry_messages, json_mode=True, temperature=0)
            try:
                return model.model_validate(json.loads(reply))
            except (json.JSONDecodeError, ValidationError) as exc2:
                raise LLMError("Groq returned invalid JSON twice") from exc2


def _retry_after(exc: groq.RateLimitError) -> float | None:
    value = exc.response.headers.get("retry-after")
    try:
        return min(float(value), 10.0) if value else None  
    except ValueError:
        return None


@lru_cache
def get_llm() -> GroqClient:
    s = get_settings()
    return GroqClient(s.groq_api_key, s.groq_model, s.groq_timeout_seconds, s.groq_max_retries)
