"""LLM access: the `LLMClient` protocol, the Gemini implementation, rate limiting, retries and
the mandatory disk cache. All Gemini-specific code lives in this module.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import re
import tempfile
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generic, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)

WINDOW_S = 60.0


class LLMError(RuntimeError):
    """Base class for LLM call failures."""


class DailyQuotaExhaustedError(LLMError):
    """The daily request quota is used up; stop the run and resume tomorrow from the cache."""


class LLMCallFailedError(LLMError):
    """A call failed permanently (non-retryable error, or retries exhausted)."""


@dataclass(frozen=True)
class LLMResult(Generic[T]):
    """One structured-output call. `parsed` is None when the output failed schema validation."""

    parsed: T | None
    raw_text: str
    validation_error: str | None
    input_tokens: int
    output_tokens: int
    latency_s: float
    cached: bool = False


class LLMClient(Protocol):
    """Provider-agnostic structured-output interface."""

    async def generate_structured(
        self, prompt: str, schema: type[T], *, temperature: float
    ) -> LLMResult[T]: ...


def parse_structured(schema: type[T], raw_text: str) -> tuple[T | None, str | None]:
    """Validate raw JSON against `schema`, returning (parsed, error_message)."""
    if not raw_text.strip():
        return None, "The response was empty."
    try:
        return schema.model_validate_json(raw_text), None
    except ValidationError as exc:
        return None, str(exc)


# --------------------------------------------------------------------------- rate limiting


Clock = Callable[[], float]
Sleep = Callable[[float], Awaitable[None]]


class RateLimiter:
    """Async limiter for requests/min, tokens/min and requests/day.

    Uses a rolling 60 s window rather than a classic token bucket: a full bucket can burst up to
    2x the limit inside one minute, which free-tier quotas reject. `clock`/`sleep` are injectable
    so tests can drive time deterministically.
    """

    def __init__(
        self,
        rpm: int,
        tpm: int,
        rpd: int,
        clock: Clock = time.monotonic,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        if min(rpm, tpm, rpd) <= 0:
            raise ValueError("rpm, tpm and rpd must all be positive")
        self.rpm, self.tpm, self.rpd = rpm, tpm, rpd
        self._clock, self._sleep = clock, sleep
        self._window: deque[tuple[float, int]] = deque()  # (timestamp, tokens)
        self._window_tokens = 0
        self.requests_today = 0
        self._lock = asyncio.Lock()

    def _purge(self, now: float) -> None:
        while self._window and self._window[0][0] <= now - WINDOW_S:
            self._window_tokens -= self._window.popleft()[1]

    def _wait_time(self, tokens: int, now: float) -> float:
        """Seconds until a request of `tokens` fits; 0 if it fits now."""
        wait = 0.0
        if len(self._window) >= self.rpm:
            wait = self._window[len(self._window) - self.rpm][0] + WINDOW_S - now
        excess = self._window_tokens + tokens - self.tpm
        if excess > 0:
            freed = 0
            for ts, used in self._window:
                freed += used
                if freed >= excess:
                    wait = max(wait, ts + WINDOW_S - now)
                    break
        return max(wait, 0.0)

    async def acquire(self, tokens: int) -> None:
        """Block until one request of ~`tokens` can be sent without exceeding any limit."""
        if tokens > self.tpm:
            raise ValueError(f"A single request of {tokens} tokens exceeds SB_TPM={self.tpm}")
        async with self._lock:
            if self.requests_today >= self.rpd:
                raise DailyQuotaExhaustedError(
                    f"Reached SB_RPD={self.rpd} requests this run. Completed results are cached; "
                    "re-run tomorrow (or raise SB_RPD if your quota allows) to resume."
                )
            while True:
                now = self._clock()
                self._purge(now)
                wait = self._wait_time(tokens, now)
                if wait <= 0:
                    self._window.append((now, tokens))
                    self._window_tokens += tokens
                    self.requests_today += 1
                    return
                await self._sleep(wait)


def estimate_tokens(text: str, chars_per_token: float) -> int:
    """Cheap, offline token estimate used for rate-limit planning."""
    return max(1, int(len(text) / chars_per_token))


# --------------------------------------------------------------------------- retry policy


def _error_details(payload: object) -> list[dict[str, Any]]:
    if isinstance(payload, dict):
        inner = payload.get("error", payload)
        details = inner.get("details", []) if isinstance(inner, dict) else []
        return [d for d in details if isinstance(d, dict)]
    return []


def retry_delay_from_error(payload: object) -> float | None:
    """Server-suggested retry delay in seconds (google.rpc.RetryInfo), if any."""
    for d in _error_details(payload):
        if d.get("@type", "").endswith("RetryInfo"):
            match = re.fullmatch(r"([\d.]+)s", str(d.get("retryDelay", "")))
            if match:
                return float(match.group(1))
    return None


def is_daily_quota_error(payload: object) -> bool:
    """True if a 429 names a per-day quota (which no amount of waiting today will fix)."""
    for d in _error_details(payload):
        for v in d.get("violations", []):
            if isinstance(v, dict) and "perday" in str(v.get("quotaId", "")).lower():
                return True
    return False


def backoff_delay(attempt: int, base_s: float, max_s: float, rng: random.Random) -> float:
    """Exponential backoff with full jitter for the 0-based `attempt`."""
    return rng.uniform(0, min(max_s, base_s * 2**attempt))


# --------------------------------------------------------------------------- Gemini


class GeminiClient:
    """`LLMClient` backed by the Google Gemini API (`google-genai` SDK), with limits and retries."""

    def __init__(
        self,
        api_key: str,
        model: str,
        limiter: RateLimiter,
        *,
        max_attempts: int,
        backoff_base_s: float,
        backoff_max_s: float,
        output_token_allowance: int,
        chars_per_token: float,
        thinking_level: str | None = None,
        rng: random.Random | None = None,
    ) -> None:
        from google import genai  # imported lazily: cached/offline runs never need the SDK

        self._client = genai.Client(api_key=api_key)
        self._model = model
        self._limiter = limiter
        self._max_attempts = max_attempts
        self._backoff = (backoff_base_s, backoff_max_s)
        self._allowance = output_token_allowance
        self._chars_per_token = chars_per_token
        self._thinking_level = thinking_level
        self._rng = rng or random.Random()

    def _config(self, schema: type[BaseModel], temperature: float) -> Any:
        from google.genai import types

        return types.GenerateContentConfig(
            temperature=temperature,
            response_mime_type="application/json",
            response_schema=schema,
            thinking_config=(
                types.ThinkingConfig(thinking_level=self._thinking_level)
                if self._thinking_level
                else None
            ),
        )

    async def generate_structured(
        self, prompt: str, schema: type[T], *, temperature: float
    ) -> LLMResult[T]:
        """Call Gemini with structured output, honouring rate limits and retrying 429/5xx."""
        from google.genai import errors

        planned = estimate_tokens(prompt, self._chars_per_token) + self._allowance
        config = self._config(schema, temperature)
        for attempt in range(self._max_attempts):
            await self._limiter.acquire(planned)
            start = time.perf_counter()
            try:
                response = await self._client.aio.models.generate_content(
                    model=self._model, contents=prompt, config=config
                )
            except errors.APIError as exc:
                retryable = exc.code == 429 or exc.code >= 500
                if exc.code == 429 and is_daily_quota_error(exc.details):
                    raise DailyQuotaExhaustedError(
                        f"Gemini daily quota exhausted for {self._model}. Completed results are "
                        "cached; re-run after the quota resets to resume."
                    ) from exc
                if not retryable or attempt == self._max_attempts - 1:
                    raise LLMCallFailedError(
                        f"Gemini call failed after {attempt + 1} attempt(s): {exc.code} "
                        f"{exc.status}: {exc.message}"
                    ) from exc
                delay = retry_delay_from_error(exc.details)
                if delay is None:
                    delay = backoff_delay(attempt, *self._backoff, self._rng)
                await asyncio.sleep(delay)
                continue
            latency = time.perf_counter() - start
            usage = response.usage_metadata
            raw = response.text or ""
            parsed, error = parse_structured(schema, raw)
            return LLMResult(
                parsed=parsed,
                raw_text=raw,
                validation_error=error,
                input_tokens=(usage.prompt_token_count or 0) if usage else 0,
                output_tokens=(
                    (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)
                )
                if usage
                else 0,
                latency_s=latency,
            )
        raise AssertionError("unreachable: the loop always returns or raises")


# --------------------------------------------------------------------------- disk cache


class CachedResponse(BaseModel):
    """What the cache stores for one call: the raw output plus usage, never the parsed object."""

    raw_text: str
    input_tokens: int
    output_tokens: int
    latency_s: float


def schema_hash(schema: type[BaseModel]) -> str:
    """Stable hash of a Pydantic model's JSON schema."""
    dumped = json.dumps(schema.model_json_schema(), sort_keys=True)
    return hashlib.sha256(dumped.encode()).hexdigest()


def cache_key(
    model: str, prompt_version: str, schema: type[BaseModel], temperature: float, prompt: str
) -> str:
    """sha256 over everything that can change a response."""
    parts = [model, prompt_version, schema_hash(schema), repr(temperature), prompt]
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()


class ResponseCache:
    """Content-addressed JSON files under `root/<key[:2]>/<key>.json`, written atomically."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> CachedResponse | None:
        path = self._path(key)
        if not path.exists():
            return None
        return CachedResponse.model_validate_json(path.read_text(encoding="utf-8"))

    def put(self, key: str, value: CachedResponse) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(value.model_dump_json())
            Path(tmp).replace(path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise


class CachedLLMClient:
    """`LLMClient` that serves from the disk cache and only builds the real client on a miss."""

    def __init__(
        self,
        inner_factory: Callable[[], LLMClient],
        cache: ResponseCache,
        *,
        model: str,
        prompt_version: str,
    ) -> None:
        self._factory = inner_factory
        self._inner: LLMClient | None = None
        self._cache = cache
        self._model = model
        self._prompt_version = prompt_version
        self.api_calls = 0
        self.cache_hits = 0

    async def generate_structured(
        self, prompt: str, schema: type[T], *, temperature: float
    ) -> LLMResult[T]:
        key = cache_key(self._model, self._prompt_version, schema, temperature, prompt)
        hit = self._cache.get(key)
        if hit is not None:
            self.cache_hits += 1
            parsed, error = parse_structured(schema, hit.raw_text)
            return LLMResult(
                parsed,
                hit.raw_text,
                error,
                hit.input_tokens,
                hit.output_tokens,
                hit.latency_s,
                cached=True,
            )
        if self._inner is None:
            self._inner = self._factory()
        self.api_calls += 1
        result = await self._inner.generate_structured(prompt, schema, temperature=temperature)
        self._cache.put(
            key,
            CachedResponse(
                raw_text=result.raw_text,
                input_tokens=result.input_tokens,
                output_tokens=result.output_tokens,
                latency_s=result.latency_s,
            ),
        )
        return result
