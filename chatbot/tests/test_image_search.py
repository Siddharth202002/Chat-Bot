"""
Image search via Serper (Google Images): provider, normalization, cache, limits.

Every HTTP call goes to a FakePost; a test that forgets to script one fails
loudly instead of reaching google.serper.dev. The key is a dummy set per test,
so the real key in .env is never read.
"""

from __future__ import annotations

import asyncio

import logging
from typing import Any

import pytest
import requests

import image_search
import service_cache
from conftest import FakeResponse, unreadable_response

DUMMY_KEY = "test-serper-key-123456"


class TextResponse(FakeResponse):
    """A FakeResponse with a raw body and headers, for error statuses."""

    def __init__(self, status_code: int, text: str = "", headers: dict | None = None):
        super().__init__(None, status_code)
        self.text = text
        self.headers = headers or {}


class FakePost:
    """A recording stand-in for ``requests.post``, answering from a script."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.script: list[Any] = []
        self.default: Any = None
        # url -> response, checked before the script (for the two endpoints a
        # search with facts fires concurrently).
        self.routes: dict[str, Any] = {}

    def __call__(self, url, json=None, headers=None, timeout=None, **kwargs):
        self.calls.append(
            {"url": url, "json": dict(json or {}), "headers": dict(headers or {}), "timeout": timeout}
        )
        if url in self.routes:
            target = self.routes[url]
        else:
            target = self.script.pop(0) if self.script else self.default
        if target is None:
            raise AssertionError(f"A test made an unscripted request to {url!r}")
        if isinstance(target, type) and issubclass(target, BaseException):
            raise target("stubbed transport failure")
        if isinstance(target, BaseException):
            raise target
        return target


def item(n: int, **overrides):
    base = {
        "title": f"Snowy mountain peak {n}",
        "imageUrl": f"https://images.example.com/mountain-{n}.jpg",
        "imageWidth": 1600,
        "imageHeight": 1067,
        "thumbnailUrl": f"https://encrypted-tbn0.gstatic.com/images?q=tbn:{n}",
        "thumbnailWidth": 300,
        "thumbnailHeight": 200,
        "source": "Example Travel",
        "domain": "www.example.com",
        "link": f"https://www.example.com/mountains/{n}",
        "googleUrl": "https://www.google.com/imgres?x",
        "position": n,
    }
    base.update(overrides)
    return base


def body(*items):
    return {"searchParameters": {"q": "x", "type": "images"}, "images": list(items), "credits": 1}


@pytest.fixture(autouse=True)
def clean_state(monkeypatch):
    service_cache.reset_for_tests()
    image_search.reset_for_tests()
    monkeypatch.setenv("SERPER_API_KEY", DUMMY_KEY)
    monkeypatch.setenv("SERPER_RETRY_BASE_DELAY", "0")
    # Most tests count image requests exactly; the facts tests turn it back on.
    monkeypatch.setenv("IMAGE_SEARCH_FACTS", "false")
    for name in (
        "IMAGE_SEARCH_USER_LIMIT",
        "IMAGE_SEARCH_PER_PAGE",
        "SERPER_MAX_ATTEMPTS",
        "SERPER_GL",
        "SERPER_HL",
        "IMAGE_SEARCH_CACHE_TTL",
    ):
        monkeypatch.delenv(name, raising=False)
    yield
    service_cache.reset_for_tests()
    image_search.reset_for_tests()


@pytest.fixture
def fake_post(monkeypatch) -> FakePost:
    fake = FakePost()
    monkeypatch.setattr(image_search.requests, "post", fake)
    return fake


# --------------------------------------------------------------------------
# Success
# --------------------------------------------------------------------------


async def test_a_successful_search_is_normalized(fake_post):
    fake_post.default = FakeResponse(body(item(1), item(2)))

    result = await image_search.search_images("Mountains", user_id="u1")

    assert result.status == "success"
    assert result.type == "image_search"
    assert result.provider == "serper"
    assert result.query == "mountains"
    assert len(result.images) == 2
    first = result.images[0]
    assert first.title == "Snowy mountain peak 1"
    assert first.thumbnail_url == "https://encrypted-tbn0.gstatic.com/images?q=tbn:1"
    assert first.image_url == "https://images.example.com/mountain-1.jpg"
    assert first.source_url == "https://www.example.com/mountains/1"
    assert first.source == "Example Travel"
    assert first.domain == "www.example.com"
    assert (first.width, first.height) == (1600, 1067)
    assert len(first.id) == 16
    assert result.retrieved_at


async def test_the_request_is_safe_and_authenticated_by_header(fake_post, monkeypatch):
    monkeypatch.setenv("SERPER_GL", "IN")
    monkeypatch.setenv("SERPER_HL", "en")
    fake_post.default = FakeResponse(body(item(1)))

    await image_search.search_images("  Golden   Retriever puppies ")

    call = fake_post.calls[0]
    assert call["url"] == "https://google.serper.dev/images"
    assert call["json"] == {
        "q": "golden retriever puppies",
        "num": 10,
        "page": 1,
        "safe": "active",
        "gl": "in",
        "hl": "en",
    }
    assert call["headers"]["X-API-KEY"] == DUMMY_KEY
    # The key is in the header only, never in the body or the URL.
    assert DUMMY_KEY not in str(call["json"]) and DUMMY_KEY not in call["url"]
    assert call["timeout"] == image_search.timeout_seconds()


async def test_an_invalid_country_code_is_ignored(fake_post, monkeypatch):
    monkeypatch.setenv("SERPER_GL", "india")
    fake_post.default = FakeResponse(body(item(1)))

    await image_search.search_images("delhi")

    assert "gl" not in fake_post.calls[0]["json"]


async def test_results_are_capped_at_per_page(fake_post, monkeypatch):
    monkeypatch.setenv("IMAGE_SEARCH_PER_PAGE", "3")
    fake_post.default = FakeResponse(body(*(item(i) for i in range(1, 9))))

    result = await image_search.search_images("mountains")

    assert len(result.images) == 3


# --------------------------------------------------------------------------
# Empty, missing and unsafe fields
# --------------------------------------------------------------------------


@pytest.mark.parametrize("payload", [body(), {"searchParameters": {}}])
async def test_no_images_is_empty_not_an_error(fake_post, payload):
    fake_post.default = FakeResponse(payload)

    result = await image_search.search_images("qwxz nothing")

    assert result.status == "empty"
    assert result.images == []
    assert result.total_results == 0


async def test_missing_optional_fields_are_left_out(fake_post):
    sparse = {"imageUrl": "https://cdn.example.org/only.jpg"}
    fake_post.default = FakeResponse(body(sparse))

    result = await image_search.search_images("houses")

    image = result.images[0]
    assert image.thumbnail_url == image.image_url == "https://cdn.example.org/only.jpg"
    assert image.width is None and image.height is None
    assert image.source_url == "https://cdn.example.org/only.jpg"
    assert image.source is None and image.domain is None
    assert image.title == "Image result"


async def test_the_domain_is_derived_from_the_page_link(fake_post):
    fake_post.default = FakeResponse(
        body({"thumbnailUrl": "https://encrypted-tbn0.gstatic.com/a", "link": "https://blog.example.net/post"})
    )

    result = await image_search.search_images("houses")

    assert result.images[0].domain == "blog.example.net"
    assert result.images[0].title == "blog.example.net"


async def test_unusable_results_are_dropped(fake_post):
    items = [
        {"title": "no urls"},
        item(2, imageUrl="http://insecure.example.com/x.jpg", thumbnailUrl=None),
        item(3, imageUrl="javascript:alert(1)", thumbnailUrl="data:image/png;base64,AAA"),
        item(4, imageUrl="https://127.0.0.1/x.jpg", thumbnailUrl="https://localhost/x.jpg"),
        item(5, imageUrl="https://user:pw@evil.example.com/x.jpg", thumbnailUrl=None),
        item(6),
        item(6),  # the same image twice
        "not a dict",
    ]
    fake_post.default = FakeResponse(body(*items))

    result = await image_search.search_images("mountain")

    assert [image.title for image in result.images] == ["Snowy mountain peak 6"]


async def test_an_http_image_falls_back_to_the_https_thumbnail(fake_post):
    fake_post.default = FakeResponse(body(item(1, imageUrl="http://old.example.com/x.jpg")))

    result = await image_search.search_images("mountain")

    image = result.images[0]
    assert image.image_url == image.thumbnail_url
    assert image.image_url.startswith("https://encrypted-tbn0.gstatic.com/")


async def test_an_http_source_page_is_still_linked(fake_post):
    fake_post.default = FakeResponse(body(item(1, link="http://old.example.com/page")))

    result = await image_search.search_images("mountain")

    assert result.images[0].source_url == "http://old.example.com/page"


async def test_a_blank_query_never_reaches_the_provider(fake_post):
    with pytest.raises(image_search.ImageSearchError) as exc:
        await image_search.search_images("  ?!  ")
    assert exc.value.code == image_search.IMAGE_SEARCH_INVALID_QUERY
    assert fake_post.calls == []


# --------------------------------------------------------------------------
# Failures
# --------------------------------------------------------------------------


async def test_a_missing_key_is_reported_without_a_request(fake_post, monkeypatch):
    monkeypatch.delenv("SERPER_API_KEY")

    with pytest.raises(image_search.ImageSearchError) as exc:
        await image_search.search_images("dogs")

    assert exc.value.code == image_search.IMAGE_SEARCH_NOT_CONFIGURED
    assert fake_post.calls == []
    assert not image_search.is_configured()


@pytest.mark.parametrize(
    "response",
    [
        TextResponse(403, '{"message":"Unauthorized.","statusCode":403}'),
        TextResponse(401, "Unauthorized"),
    ],
)
async def test_an_invalid_key_maps_to_unauthorized(fake_post, response):
    fake_post.default = response

    with pytest.raises(image_search.ImageSearchError) as exc:
        await image_search.search_images("dogs")

    assert exc.value.code == image_search.IMAGE_SEARCH_UNAUTHORIZED
    assert DUMMY_KEY not in exc.value.message
    assert len(fake_post.calls) == 1  # not retried


@pytest.mark.parametrize(
    "response",
    [TextResponse(402, "Payment required"), TextResponse(400, '{"message":"Not enough credits"}')],
)
async def test_running_out_of_credits_has_its_own_code(fake_post, response):
    fake_post.default = response

    with pytest.raises(image_search.ImageSearchError) as exc:
        await image_search.search_images("dogs")

    assert exc.value.code == image_search.IMAGE_SEARCH_QUOTA_EXCEEDED


async def test_a_timeout_is_retried_then_reported(fake_post, monkeypatch):
    monkeypatch.setenv("SERPER_MAX_ATTEMPTS", "3")
    fake_post.default = requests.Timeout

    with pytest.raises(image_search.ImageSearchError) as exc:
        await image_search.search_images("dogs")

    assert exc.value.code == image_search.IMAGE_SEARCH_TIMEOUT
    assert len(fake_post.calls) == 3


async def test_a_transient_failure_recovers_on_retry(fake_post):
    fake_post.script = [requests.ConnectionError("reset"), FakeResponse(body(item(1)))]

    result = await image_search.search_images("mountains")

    assert result.status == "success"
    assert len(fake_post.calls) == 2


async def test_a_rate_limit_is_not_retried(fake_post, monkeypatch):
    monkeypatch.setenv("SERPER_MAX_ATTEMPTS", "3")
    fake_post.default = TextResponse(429, "Too many requests", {"X-RateLimit-Remaining": "0"})

    with pytest.raises(image_search.ImageSearchError) as exc:
        await image_search.search_images("dogs")

    assert exc.value.code == image_search.IMAGE_SEARCH_RATE_LIMITED
    assert len(fake_post.calls) == 1


async def test_a_server_error_is_unavailable(fake_post):
    fake_post.default = TextResponse(503, "down")

    with pytest.raises(image_search.ImageSearchError) as exc:
        await image_search.search_images("dogs")

    assert exc.value.code == image_search.IMAGE_SEARCH_UNAVAILABLE


@pytest.mark.parametrize(
    "response",
    [
        unreadable_response(),
        FakeResponse(["not", "an", "object"]),
        FakeResponse({"images": "nope"}),
    ],
)
async def test_malformed_json_is_an_error_not_an_empty_result(fake_post, response):
    fake_post.default = response

    with pytest.raises(image_search.ImageSearchError) as exc:
        await image_search.search_images("dogs")

    assert exc.value.code == image_search.IMAGE_SEARCH_MALFORMED_RESPONSE


async def test_the_key_never_appears_in_logs(fake_post, caplog):
    caplog.set_level(logging.DEBUG)
    fake_post.script = [TextResponse(503, "down"), TextResponse(503, "down"), FakeResponse(body(item(1)))]

    with pytest.raises(image_search.ImageSearchError):
        await image_search.search_images("dogs")
    await image_search.search_images("cats")

    assert caplog.records
    assert DUMMY_KEY not in caplog.text


async def test_errors_are_not_cached(fake_post):
    fake_post.script = [TextResponse(503, "down"), TextResponse(503, "down"), FakeResponse(body(item(1)))]

    with pytest.raises(image_search.ImageSearchError):
        await image_search.search_images("mountains")
    result = await image_search.search_images("mountains")

    assert result.status == "success"


# --------------------------------------------------------------------------
# Cache
# --------------------------------------------------------------------------


async def test_a_repeat_search_is_served_from_cache(fake_post):
    fake_post.default = FakeResponse(body(item(1)))

    first = await image_search.search_images("Mountains")
    second = await image_search.search_images("  mountains ")

    assert len(fake_post.calls) == 1
    assert second.model_dump() == first.model_dump()


async def test_empty_results_are_cached_too(fake_post):
    fake_post.default = FakeResponse(body())

    await image_search.search_images("zzzz")
    await image_search.search_images("zzzz")

    assert len(fake_post.calls) == 1


async def test_the_cache_defaults_to_24_hours():
    assert image_search.cache_ttl_seconds() == 24 * 60 * 60


async def test_an_expired_entry_is_fetched_again(fake_post, monkeypatch):
    fake_post.default = FakeResponse(body(item(1)))
    clock = [1000.0]
    monkeypatch.setattr(service_cache, "monotonic", lambda: clock[0])

    await image_search.search_images("dogs")
    clock[0] += 24 * 60 * 60 - 1
    await image_search.search_images("dogs")
    assert len(fake_post.calls) == 1

    clock[0] += 2
    await image_search.search_images("dogs")
    assert len(fake_post.calls) == 2


async def test_different_pages_are_cached_separately(fake_post):
    fake_post.default = FakeResponse(body(item(1)))

    await image_search.search_images("dogs", page=1)
    await image_search.search_images("dogs", page=2)

    assert [c["json"]["page"] for c in fake_post.calls] == [1, 2]


# --------------------------------------------------------------------------
# Per-user rate limit
# --------------------------------------------------------------------------


async def test_a_user_over_the_limit_is_refused(fake_post, monkeypatch):
    monkeypatch.setenv("IMAGE_SEARCH_USER_LIMIT", "2")
    fake_post.default = FakeResponse(body(item(1)))

    await image_search.search_images("a1", user_id="alice")
    await image_search.search_images("a2", user_id="alice")
    with pytest.raises(image_search.ImageSearchError) as exc:
        await image_search.search_images("a3", user_id="alice")

    assert exc.value.code == image_search.IMAGE_SEARCH_USER_RATE_LIMITED
    # Another user is unaffected, and cached queries cost nothing.
    await image_search.search_images("b1", user_id="bob")
    await image_search.search_images("a1", user_id="alice")
    assert len(fake_post.calls) == 3


# --------------------------------------------------------------------------
# What the model sees
# --------------------------------------------------------------------------


async def test_the_model_summary_carries_no_urls(fake_post):
    fake_post.default = FakeResponse(body(item(1), item(2)))

    result = await image_search.search_images("mountains")
    summary = image_search.summary_for_model(result)

    assert summary["images_shown"] == 2
    assert summary["sources"] == ["Example Travel"]
    assert "http" not in str(summary)


async def test_a_gallery_that_misses_the_model_is_marked_closest(fake_post):
    older = item(1, title="Apple iPhone 15 Pro review")
    fake_post.default = FakeResponse(body(older))

    closest = await image_search.search_images("iphone 18 pro")
    exact = await image_search.search_images("iphone 15 pro")

    assert closest.exact_match is False
    assert "closest matches" in image_search.summary_for_model(closest)["note"]
    assert exact.exact_match is True
    assert "closest" not in image_search.summary_for_model(exact)["note"]


async def test_request_words_and_plurals_do_not_break_an_exact_match(fake_post):
    fake_post.default = FakeResponse(body(item(1, title="Tropical beach at sunset")))

    result = await image_search.search_images("beautiful beaches")

    assert result.exact_match is True


# --------------------------------------------------------------------------
# Gallery size and subject facts (LLM, in parallel with Serper)
# --------------------------------------------------------------------------

IMAGES_URL = "https://google.serper.dev/images"


def facts_from(*points, delay: float = 0.0, error: Exception | None = None):
    calls: list[str] = []

    async def provider(query: str):
        calls.append(query)
        if delay:
            await asyncio.sleep(delay)
        if error:
            raise error
        return image_search.clean_points(list(points))

    provider.calls = calls  # type: ignore[attr-defined]
    return provider


async def test_the_gallery_shows_four_images_by_default(fake_post):
    fake_post.default = FakeResponse(body(*(item(i) for i in range(1, 9))))

    result = await image_search.search_images("mountains")

    assert len(result.images) == 4


async def test_facts_come_from_the_llm_and_cost_one_serper_call(fake_post, monkeypatch):
    monkeypatch.setenv("IMAGE_SEARCH_FACTS", "true")
    fake_post.default = FakeResponse(body(item(1, title="Apple iPhone 18 Pro Glacier")))
    provider = facts_from("A smartphone made by Apple.", "- Has a 6.3-inch display.")

    result = await image_search.search_images("iphone 18 pro", facts_provider=provider)

    assert [c["url"] for c in fake_post.calls] == [IMAGES_URL]  # one credit only
    assert provider.calls == ["iphone 18 pro"]
    assert result.facts.points == ["A smartphone made by Apple.", "Has a 6.3-inch display."]
    summary = image_search.summary_for_model(result)
    assert summary["facts"] == result.facts.points
    assert "bullets" in summary["note"]


async def test_images_and_facts_run_in_parallel(fake_post, monkeypatch):
    monkeypatch.setenv("IMAGE_SEARCH_FACTS", "true")
    started: list[str] = []

    class SlowPost(FakePost):
        def __call__(self, *args, **kwargs):
            started.append("images")
            import time
            time.sleep(0.2)
            return super().__call__(*args, **kwargs)

    slow = SlowPost()
    slow.default = FakeResponse(body(item(1)))
    monkeypatch.setattr(image_search.requests, "post", slow)

    async def provider(query):
        started.append("facts")
        await asyncio.sleep(0.2)
        return image_search.clean_points(["A point."])

    loop = asyncio.get_running_loop()
    t0 = loop.time()
    result = await image_search.search_images("mountains", facts_provider=provider)
    elapsed = loop.time() - t0

    assert set(started) == {"images", "facts"}
    assert elapsed < 0.35  # ~0.2s in parallel, not 0.4s in sequence
    assert result.facts.points == ["A point."]


async def test_a_facts_failure_never_fails_the_gallery(fake_post, monkeypatch):
    monkeypatch.setenv("IMAGE_SEARCH_FACTS", "true")
    fake_post.default = FakeResponse(body(item(1)))

    result = await image_search.search_images(
        "mountains", facts_provider=facts_from(error=RuntimeError("all providers down"))
    )

    assert result.status == "success" and result.facts is None
    assert "do not state any specifications" in image_search.summary_for_model(result)["note"]


async def test_slow_facts_are_dropped_after_the_timeout(fake_post, monkeypatch):
    monkeypatch.setenv("IMAGE_SEARCH_FACTS", "true")
    monkeypatch.setenv("IMAGE_SEARCH_FACTS_TIMEOUT", "1")
    fake_post.default = FakeResponse(body(item(1)))

    result = await image_search.search_images(
        "mountains", facts_provider=facts_from("late", delay=3)
    )

    assert result.status == "success" and result.facts is None


async def test_facts_are_cached_with_the_images(fake_post, monkeypatch):
    monkeypatch.setenv("IMAGE_SEARCH_FACTS", "true")
    fake_post.default = FakeResponse(body(item(1)))
    provider = facts_from("A point.")

    first = await image_search.search_images("mountains", facts_provider=provider)
    second = await image_search.search_images("mountains", facts_provider=provider)

    assert len(fake_post.calls) == 1 and len(provider.calls) == 1
    assert second.facts == first.facts


async def test_facts_can_be_turned_off_and_skip_later_pages(fake_post, monkeypatch):
    fake_post.default = FakeResponse(body(item(1)))
    provider = facts_from("A point.")
    monkeypatch.setenv("IMAGE_SEARCH_FACTS", "false")
    await image_search.search_images("mountains", facts_provider=provider)
    monkeypatch.setenv("IMAGE_SEARCH_FACTS", "true")
    await image_search.search_images("lakes", page=2, facts_provider=provider)

    assert provider.calls == []


def test_clean_points_trims_dedupes_and_drops_links():
    facts = image_search.clean_points(
        ["  - One.", "One.", "", 5, "1) Two.", "See https://x.example", "Three.", "Four.", "Five."]
    )
    assert facts.points == ["One.", "Two.", "Three.", "Four."]
    assert image_search.clean_points([]) is None
    assert image_search.clean_points("not a list") is None
