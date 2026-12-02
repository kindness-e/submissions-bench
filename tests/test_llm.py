"""Rate limiter (fake clock), retry helpers and the disk cache."""

from __future__ import annotations

import random
from pathlib import Path

import pytest
from pydantic import BaseModel

from submission_bench.extract.llm import (
    CachedLLMClient,
    DailyQuotaExhaustedError,
    LLMResult,
    RateLimiter,
    ResponseCache,
    T,
    backoff_delay,
    cache_key,
    is_daily_quota_error,
    retry_delay_from_error,
)


class FakeClock:
    """Manual clock: `sleep` advances time instantly and records each wait."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def make_limiter(clock: FakeClock, rpm: int = 3, tpm: int = 1000, rpd: int = 100) -> RateLimiter:
    return RateLimiter(rpm, tpm, rpd, clock=clock, sleep=clock.sleep)


async def test_requests_per_minute_rolling_window() -> None:
    clock = FakeClock()
    limiter = make_limiter(clock, rpm=3)
    times = []
    for _ in range(7):
        await limiter.acquire(1)
        times.append(clock.now)
    assert times == [0, 0, 0, 60, 60, 60, 120]
    # never more than rpm requests in any 60 s window
    assert all(sum(t <= s < t + 60 for s in times) <= 3 for t in times)


async def test_tokens_per_minute() -> None:
    clock = FakeClock()
    limiter = make_limiter(clock, rpm=100, tpm=1000)
    await limiter.acquire(600)
    clock.now = 10
    await limiter.acquire(300)
    await limiter.acquire(400)  # 1300 > 1000: must wait for the t=0 request to expire
    assert clock.now == 60


async def test_oversized_request_rejected() -> None:
    with pytest.raises(ValueError, match="SB_TPM"):
        await make_limiter(FakeClock(), tpm=100).acquire(101)


async def test_daily_limit_raises() -> None:
    limiter = make_limiter(FakeClock(), rpm=10, rpd=2)
    await limiter.acquire(1)
    await limiter.acquire(1)
    with pytest.raises(DailyQuotaExhaustedError, match="SB_RPD"):
        await limiter.acquire(1)


QUOTA_429 = {
    "error": {
        "code": 429,
        "status": "RESOURCE_EXHAUSTED",
        "details": [
            {
                "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                "violations": [{"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}],
            },
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "37s"},
        ],
    }
}
DAILY_429 = {
    "error": {
        "details": [
            {
                "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}],
            }
        ]
    }
}


def test_retry_info_parsing() -> None:
    assert retry_delay_from_error(QUOTA_429) == 37.0
    assert retry_delay_from_error(DAILY_429) is None
    assert retry_delay_from_error(None) is None
    assert not is_daily_quota_error(QUOTA_429)
    assert is_daily_quota_error(DAILY_429)


def test_backoff_is_bounded_and_grows() -> None:
    rng = random.Random(0)
    for attempt in range(8):
        assert 0 <= backoff_delay(attempt, 2.0, 60.0, rng) <= min(60.0, 2.0 * 2**attempt)


class Answer(BaseModel):
    value: int


class CountingClient:
    def __init__(self, raw: str = '{"value": 7}') -> None:
        self.calls = 0
        self.raw = raw

    async def generate_structured(
        self, prompt: str, schema: type[T], *, temperature: float
    ) -> LLMResult[T]:
        self.calls += 1
        return LLMResult(schema.model_validate_json(self.raw), self.raw, None, 10, 5, 0.1)


async def test_cache_second_call_makes_no_api_call(tmp_path: Path) -> None:
    inner = CountingClient()
    cache = ResponseCache(tmp_path)

    def build() -> CachedLLMClient:
        return CachedLLMClient(lambda: inner, cache, model="m", prompt_version="v1")

    first = await build().generate_structured("p", Answer, temperature=0.0)
    again = build()
    second = await again.generate_structured("p", Answer, temperature=0.0)
    assert inner.calls == 1
    assert again.api_calls == 0 and again.cache_hits == 1
    assert first.parsed == second.parsed == Answer(value=7)
    assert second.cached and (second.input_tokens, second.output_tokens) == (10, 5)
    assert not list(tmp_path.rglob("*.tmp"))


async def test_cached_client_never_builds_inner_on_hit(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path)
    await CachedLLMClient(
        CountingClient, cache, model="m", prompt_version="v1"
    ).generate_structured("p", Answer, temperature=0.0)

    def explode() -> CountingClient:
        raise AssertionError("must not construct a real client when fully cached")

    client = CachedLLMClient(explode, cache, model="m", prompt_version="v1")
    assert (await client.generate_structured("p", Answer, temperature=0.0)).parsed is not None


def test_cache_key_covers_all_inputs() -> None:
    base = cache_key("m", "v1", Answer, 0.0, "p")
    assert base == cache_key("m", "v1", Answer, 0.0, "p")
    assert (
        len(
            {
                base,
                cache_key("m2", "v1", Answer, 0.0, "p"),
                cache_key("m", "v2", Answer, 0.0, "p"),
                cache_key("m", "v1", Answer, 0.5, "p"),
                cache_key("m", "v1", Answer, 0.0, "q"),
            }
        )
        == 5
    )
