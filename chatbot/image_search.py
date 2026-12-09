"""
Image search: real photos from Google Images (via Serper), shown in the chat.

Three layers, kept in one module because each is small:

  SerperProvider       the HTTP edge. POSTs to Serper's images endpoint, owns
                       the timeout and the bounded retry, and maps every
                       upstream failure onto an ``ImageSearchError`` code.
                       Knows Serper's field names and nothing about the chat.
  normalize_results    Serper's ``images`` -> ``ImageResult`` models. Every field
                       is treated as optional, so each one is validated and a
                       result without a usable https image is dropped, never
                       patched.
  search_images        the service the agent tool and the REST endpoint call.
                       Normalizes the query, applies the per-user limit, serves
                       the cache, and returns an ``ImageSearchResponse``.

Serper contract (verified against the live API):
  POST https://google.serper.dev/images, header X-API-KEY, JSON body
  {"q", "num", "page", "safe", "gl", "hl"}. Response {"images": [{title,
  imageUrl, imageWidth, imageHeight, thumbnailUrl, thumbnailWidth,
  thumbnailHeight, source, domain, link, googleUrl, position}]}.
  A bad key answers 403; rate-limit headers are X-RateLimit-*.

What this module guarantees:
  * SafeSearch is always on (``safe: active``).
  * Results are Google's, never invented: an empty answer is "empty", not a
    substitute search.
  * The images are third-party files. Nothing here downloads or stores them;
    each result keeps its source site and page so the client can credit and
    link it. The gallery grid uses Google's own thumbnail host, which loads
    reliably; the full-size URL is the original site's and may refuse
    hotlinking, which the client handles by falling back to the thumbnail.
  * Searches are cached (24h by default) so a repeated question costs no
    Serper credit.

The API key travels only in the X-API-KEY request header. It is not in a
response body, a log line, an error message, a URL or a cache key.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
from collections import deque
from datetime import datetime, timezone
from time import monotonic
from typing import Any, Awaitable, Callable, Literal
from urllib.parse import urlsplit

import requests
from pydantic import BaseModel, Field, field_validator

import service_cache

logger = logging.getLogger("chatbot.image_search")

PROVIDER_NAME = "serper"
SERPER_IMAGES_URL = "https://google.serper.dev/images"

# Stable error codes. The agent's tool docstring lists them, and the client
# maps them to wording; neither ever shows a raw provider message.
IMAGE_SEARCH_NOT_CONFIGURED = "IMAGE_SEARCH_NOT_CONFIGURED"
IMAGE_SEARCH_UNAUTHORIZED = "IMAGE_SEARCH_UNAUTHORIZED"
IMAGE_SEARCH_QUOTA_EXCEEDED = "IMAGE_SEARCH_QUOTA_EXCEEDED"
IMAGE_SEARCH_RATE_LIMITED = "IMAGE_SEARCH_RATE_LIMITED"
IMAGE_SEARCH_USER_RATE_LIMITED = "IMAGE_SEARCH_USER_RATE_LIMITED"
IMAGE_SEARCH_TIMEOUT = "IMAGE_SEARCH_TIMEOUT"
IMAGE_SEARCH_UNAVAILABLE = "IMAGE_SEARCH_UNAVAILABLE"
IMAGE_SEARCH_MALFORMED_RESPONSE = "IMAGE_SEARCH_MALFORMED_RESPONSE"
IMAGE_SEARCH_INVALID_QUERY = "IMAGE_SEARCH_INVALID_QUERY"

MAX_QUERY_CHARS = 120
MIN_PER_PAGE = 3
MAX_PER_PAGE = 20
MAX_PAGE = 10
# Results requested from Serper per search: one page of Google Images. A few
# are usually dropped (http-only or missing URLs), so this leaves headroom
# over the gallery size without paying for a second page.
PROVIDER_RESULTS = 10


# --------------------------------------------------------------------------
# Configuration (read per call, like location_config, so tests and operators
# can change it without a restart)
# --------------------------------------------------------------------------


def _env_float(name: str, default: float, minimum: float, maximum: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError:
        logger.warning("Ignoring non-numeric %s; using %s.", name, default)
        return default
    return min(max(value, minimum), maximum)


def _env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    return int(_env_float(name, default, minimum, maximum))


def _env_code(name: str) -> str | None:
    """A two-letter country/language code, or None when unset or invalid."""
    value = (os.getenv(name) or "").strip().lower()
    return value if re.fullmatch(r"[a-z]{2}", value) else None


def api_key() -> str | None:
    key = (os.getenv("SERPER_API_KEY") or "").strip()
    return key or None


def is_configured() -> bool:
    return api_key() is not None


def timeout_seconds() -> float:
    return _env_float("SERPER_TIMEOUT", 15.0, 1.0, 30.0)


def max_attempts() -> int:
    """Total tries for one request: the first plus bounded retries."""
    return _env_int("SERPER_MAX_ATTEMPTS", 2, 1, 4)


def retry_base_delay() -> float:
    return _env_float("SERPER_RETRY_BASE_DELAY", 0.5, 0.0, 5.0)


def default_per_page() -> int:
    return _env_int("IMAGE_SEARCH_PER_PAGE", 4, MIN_PER_PAGE, MAX_PER_PAGE)


def facts_enabled() -> bool:
    """Whether a search also asks the LLM for summary points (no Serper credit)."""
    return (os.getenv("IMAGE_SEARCH_FACTS") or "true").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def facts_timeout_seconds() -> float:
    return _env_float("IMAGE_SEARCH_FACTS_TIMEOUT", 12.0, 1.0, 30.0)


def cache_ttl_seconds() -> float:
    return _env_float("IMAGE_SEARCH_CACHE_TTL", 24 * 60 * 60, 60, 7 * 86400)


def user_limit() -> int:
    """Searches one user may make per window. Cache hits do not count."""
    return _env_int("IMAGE_SEARCH_USER_LIMIT", 30, 1, 1000)


def user_window_seconds() -> float:
    return _env_float("IMAGE_SEARCH_USER_WINDOW", 600.0, 10.0, 86400.0)


# --------------------------------------------------------------------------
# Schemas
# --------------------------------------------------------------------------


class ImageSearchRequest(BaseModel):
    """What the REST endpoint accepts (the agent tool takes only a query)."""

    query: str = Field(min_length=1, max_length=200)
    page: int = Field(default=1, ge=1, le=MAX_PAGE)
    per_page: int | None = Field(default=None, ge=MIN_PER_PAGE, le=MAX_PER_PAGE)

    @field_validator("query")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not normalize_query(value):
            raise ValueError("query must contain letters or numbers")
        return value


class ImageResult(BaseModel):
    """One image as the client renders it. Provider-neutral."""

    id: str
    title: str
    thumbnail_url: str
    image_url: str
    # The page the image appears on, and the site that published it. Shown
    # with every image: these are other people's pictures.
    source_url: str
    source: str | None = None
    domain: str | None = None
    width: int | None = None
    height: int | None = None
    tags: list[str] = Field(default_factory=list)
    author: str | None = None


class SubjectFacts(BaseModel):
    """Short summary points about the searched subject, written by the LLM."""

    points: list[str] = Field(default_factory=list)

    def is_empty(self) -> bool:
        return not self.points


# Produces summary points for a normalized query; runs alongside the image
# request. Supplied by the caller so this module stays free of LLM code.
FactsProvider = Callable[[str], Awaitable["SubjectFacts | None"]]


class ImageSearchResponse(BaseModel):
    """The app-level contract: an SSE frame, a tool artifact and a REST body."""

    type: Literal["image_search"] = "image_search"
    query: str
    status: Literal["success", "empty", "error"]
    total_results: int = 0
    page: int = 1
    images: list[ImageResult] = Field(default_factory=list)
    provider: str = PROVIDER_NAME
    source_name: str = "Google Images"
    source_url: str = "https://images.google.com/"
    retrieved_at: str
    # False when the titles do not mention every specific word asked for
    # (a model name, a year): the images only approximate the request.
    exact_match: bool = True
    # Summary points about the subject from the LLM, generated in parallel
    # with the image request. None when not requested or not available.
    facts: SubjectFacts | None = None
    error: dict[str, str] | None = None


class ImageSearchError(Exception):
    """A search failed in a way the caller is expected to handle."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message

    def as_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": self.message}


# --------------------------------------------------------------------------
# Normalization
# --------------------------------------------------------------------------

_WHITESPACE = re.compile(r"\s+")
_WORD = re.compile(r"[^\W_]+", re.UNICODE)


def normalize_query(query: str) -> str:
    """
    The canonical form of a query: the cache key and what Serper receives.

    Lower-cased (so "Mountains" and "mountains" share a cache entry),
    whitespace collapsed, and clipped on a word boundary.
    """
    text = _WHITESPACE.sub(" ", str(query or "")).strip().lower()
    if not any(ch.isalnum() for ch in text):
        return ""
    if len(text) > MAX_QUERY_CHARS:
        clipped = text[:MAX_QUERY_CHARS]
        text = clipped.rsplit(" ", 1)[0] if " " in clipped else clipped
    return text


def _is_public_host(host: str) -> bool:
    if host in ("localhost",) or host.endswith((".local", ".localhost", ".internal")):
        return False
    # A bare IP address is never how a real image result is published.
    if re.fullmatch(r"[\d.]+", host) or ":" in host:
        return False
    return "." in host


def safe_url(value: Any, *, schemes: tuple[str, ...] = ("https",)) -> str | None:
    """
    A URL with an allowed scheme on a public host, or None.

    The client puts these straight into <img src> and <a href>. Images must
    be https (an http image on an https page is blocked as mixed content);
    source links may also be http. javascript:, data:, credentials in the
    URL, bare IPs and local hostnames are refused.
    """
    if not isinstance(value, str) or not value or len(value) > 2048:
        return None
    try:
        parts = urlsplit(value)
    except ValueError:
        return None
    if parts.scheme not in schemes or not parts.hostname:
        return None
    if parts.username or parts.password:
        return None
    if not _is_public_host(parts.hostname.lower()):
        return None
    return value


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and value > 0 and value == value:
        return int(value)
    return None


def _text(value: Any, limit: int) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = _WHITESPACE.sub(" ", value).strip()
    return cleaned[:limit] if cleaned else None


def normalize_result(item: Any) -> ImageResult | None:
    """One Serper image as an ImageResult, or None when it cannot be shown."""
    if not isinstance(item, dict):
        return None

    thumbnail = safe_url(item.get("thumbnailUrl"))
    full = safe_url(item.get("imageUrl"))
    # The grid needs something that loads; the preview prefers the original.
    if thumbnail is None and full is None:
        return None
    thumbnail = thumbnail or full
    full = full or thumbnail
    assert thumbnail is not None and full is not None

    page = safe_url(item.get("link"), schemes=("https", "http"))
    domain = _text(item.get("domain"), 80)
    if domain is None and page is not None:
        domain = urlsplit(page).hostname
    source = _text(item.get("source"), 80) or domain
    title = _text(item.get("title"), 140) or source or "Image result"

    return ImageResult(
        # Stable across repeat searches, so a re-run turn keeps its keys.
        id=hashlib.sha1(full.encode("utf-8")).hexdigest()[:16],
        title=title,
        thumbnail_url=thumbnail,
        image_url=full,
        source_url=page or full,
        source=source,
        domain=domain,
        width=_positive_int(item.get("imageWidth")),
        height=_positive_int(item.get("imageHeight")),
    )


def normalize_results(payload: Any, limit: int) -> list[ImageResult]:
    """
    Images from a Serper response body.

    A body that is not an object, or whose ``images`` is not a list, is
    malformed: that is a provider fault, not "no results", and saying "nothing
    matched" would be a lie. A body with no ``images`` key at all is Google
    finding nothing.
    """
    if not isinstance(payload, dict):
        raise ImageSearchError(
            IMAGE_SEARCH_MALFORMED_RESPONSE,
            "The image search service returned a response that could not be read.",
        )
    items = payload.get("images", [])
    if not isinstance(items, list):
        raise ImageSearchError(
            IMAGE_SEARCH_MALFORMED_RESPONSE,
            "The image search service returned a response that could not be read.",
        )
    images: list[ImageResult] = []
    seen: set[str] = set()
    for item in items:
        image = normalize_result(item)
        if image is None or image.id in seen:
            continue
        seen.add(image.id)
        images.append(image)
        if len(images) >= limit:
            break
    return images


# Words about the request or the look of the picture, never its subject.
_REQUEST_WORDS = frozenset(
    """a an and the of in on at for with to from by or me my our some any few
    show find search see get give want look looks like what does do photo photos
    photograph photographs picture pictures pic pics image images img wallpaper
    wallpapers beautiful nice pretty cute amazing awesome cool best great good
    stunning gorgeous lovely hd 4k high quality real""".split()
)


def _stem(word: str) -> str:
    """Plural-insensitive form: puppies/puppy, beaches/beach, houses/house."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("ches", "shes", "sses", "xes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _specific_words(normalized: str) -> set[str]:
    """Everything that pins the subject down: subject, edition and number words."""
    return {
        _stem(word)
        for word in _WORD.findall(normalized)
        if word.isdigit() or (word not in _REQUEST_WORDS and len(word) >= 2)
    }


def is_exact_match(normalized: str, images: list[ImageResult]) -> bool:
    """
    True when the result titles between them mention every specific word
    asked for. "iphone 18 pro" answered only with older iPhones is not.
    """
    wanted = _specific_words(normalized)
    shown: set[str] = set()
    for image in images:
        shown.update(_stem(w) for w in _WORD.findall(image.title.lower()))
    return wanted <= shown


# --------------------------------------------------------------------------
# Provider
# --------------------------------------------------------------------------


class SerperProvider:
    """The HTTP edge. Stateless; one instance per call is fine."""

    def __init__(self, key: str) -> None:
        self._key = key

    async def search(self, query: str, *, page: int, num: int) -> Any:
        body: dict[str, Any] = {"q": query, "num": num, "page": page, "safe": "active"}
        country, language = _env_code("SERPER_GL"), _env_code("SERPER_HL")
        if country:
            body["gl"] = country
        if language:
            body["hl"] = language

        attempts = max_attempts()
        for attempt in range(1, attempts + 1):
            try:
                return await self._post(body)
            except ImageSearchError as exc:
                # Only transport trouble is worth a second try. A 429 means the
                # budget is spent, and 4xx/malformed answers will not change.
                retryable = exc.code in (IMAGE_SEARCH_TIMEOUT, IMAGE_SEARCH_UNAVAILABLE)
                if not retryable or attempt == attempts:
                    raise
                delay = retry_base_delay() * (2 ** (attempt - 1))
                logger.info(
                    "Serper request failed (%s); retrying in %.2fs (attempt %s of %s).",
                    exc.code,
                    delay,
                    attempt + 1,
                    attempts,
                )
                if delay:
                    await asyncio.sleep(delay)
        raise AssertionError("unreachable")  # pragma: no cover

    async def _post(self, body: dict[str, Any]) -> Any:
        # The key is only in the header dict, which is never logged.
        started = monotonic()
        try:
            response = await asyncio.to_thread(
                requests.post,
                SERPER_IMAGES_URL,
                json=body,
                headers={"X-API-KEY": self._key, "Content-Type": "application/json"},
                timeout=timeout_seconds(),
            )
        except requests.Timeout as exc:
            logger.warning("Serper request timed out after %.1fs.", monotonic() - started)
            raise ImageSearchError(
                IMAGE_SEARCH_TIMEOUT, "The image search service took too long to respond."
            ) from exc
        except requests.RequestException as exc:
            logger.warning("Serper request failed: %s", type(exc).__name__)
            raise ImageSearchError(
                IMAGE_SEARCH_UNAVAILABLE, "The image search service could not be reached."
            ) from exc

        status = int(getattr(response, "status_code", 0) or 0)
        headers = getattr(response, "headers", None) or {}
        logger.info(
            "Serper image search: status=%s latency_ms=%d rate_remaining=%s",
            status,
            (monotonic() - started) * 1000,
            headers.get("X-RateLimit-Remaining", "?"),
        )
        _raise_for_status(status, _body_text(response))
        try:
            return response.json()
        except (ValueError, TypeError) as exc:
            raise ImageSearchError(
                IMAGE_SEARCH_MALFORMED_RESPONSE,
                "The image search service returned a response that could not be read.",
            ) from exc


def _body_text(response: Any) -> str:
    try:
        text = response.text
    except Exception:
        return ""
    return text[:300] if isinstance(text, str) else ""


def _raise_for_status(status: int, body: str) -> None:
    if status == 200:
        return
    lowered = body.lower()
    if status == 429:
        raise ImageSearchError(
            IMAGE_SEARCH_RATE_LIMITED,
            "The image search service is rate limiting requests. Try again shortly.",
        )
    if status == 402 or "credit" in lowered:
        raise ImageSearchError(
            IMAGE_SEARCH_QUOTA_EXCEEDED,
            "The image search service has run out of credits.",
        )
    if status in (401, 403):
        raise ImageSearchError(
            IMAGE_SEARCH_UNAUTHORIZED,
            "The image search service rejected the configured credentials.",
        )
    if status == 400:
        raise ImageSearchError(
            IMAGE_SEARCH_INVALID_QUERY, "The image search service could not search for that."
        )
    raise ImageSearchError(
        IMAGE_SEARCH_UNAVAILABLE,
        f"The image search service returned an error (HTTP {status}).",
    )


# --------------------------------------------------------------------------
# Subject facts (summary points, produced by the caller's LLM)
# --------------------------------------------------------------------------

MAX_FACT_POINTS = 4
_MAX_POINT_CHARS = 200


def clean_points(points: Any) -> SubjectFacts | None:
    """Keep up to four short, non-empty, unique text points; None if none."""
    if not isinstance(points, list):
        return None
    kept: list[str] = []
    for point in points:
        text = _text(point, _MAX_POINT_CHARS)
        if not text:
            continue
        text = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", text).strip()
        if text and text not in kept and "http" not in text.lower():
            kept.append(text)
        if len(kept) >= MAX_FACT_POINTS:
            break
    return SubjectFacts(points=kept) if kept else None


async def _safe_facts(provider: FactsProvider, query: str) -> SubjectFacts | None:
    """
    Best effort: the gallery never fails or waits past the timeout because
    the summary could not be written.
    """
    try:
        return await asyncio.wait_for(provider(query), facts_timeout_seconds())
    except Exception as exc:
        logger.info("Subject facts unavailable: %s.", type(exc).__name__)
        return None


# --------------------------------------------------------------------------
# Per-user rate limit
# --------------------------------------------------------------------------

# A sliding window of request times per user. In-process, like service_cache:
# a multi-worker deployment would move this to Redis behind the same calls.
_user_windows: dict[str, deque[float]] = {}


def _check_user_budget(user_id: str | None) -> None:
    if not user_id:
        return
    now = monotonic()
    window = _user_windows.setdefault(user_id, deque())
    horizon = now - user_window_seconds()
    while window and window[0] <= horizon:
        window.popleft()
    if len(window) >= user_limit():
        raise ImageSearchError(
            IMAGE_SEARCH_USER_RATE_LIMITED,
            "Too many image searches in a short time. Try again in a few minutes.",
        )
    window.append(now)


def reset_for_tests() -> None:
    _user_windows.clear()


# --------------------------------------------------------------------------
# Service
# --------------------------------------------------------------------------


def _cache() -> service_cache.CacheBackend:
    return service_cache.get_cache("image_search", max_entries=512)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def error_response(query: str, error: ImageSearchError, page: int = 1) -> ImageSearchResponse:
    return ImageSearchResponse(
        query=query,
        status="error",
        page=page,
        retrieved_at=_now_iso(),
        error=error.as_dict(),
    )


async def search_images(
    query: str,
    *,
    user_id: str | None = None,
    page: int = 1,
    per_page: int | None = None,
    facts_provider: FactsProvider | None = None,
) -> ImageSearchResponse:
    """
    Search Google Images through Serper and return normalized results.

    Raises ImageSearchError on every failure; an empty result is a success with
    ``status="empty"``, never an error and never a substitute search.
    """
    normalized = normalize_query(query)
    if not normalized:
        raise ImageSearchError(
            IMAGE_SEARCH_INVALID_QUERY, "Say what you would like to see pictures of."
        )
    page = min(max(int(page or 1), 1), MAX_PAGE)
    size = min(max(int(per_page or default_per_page()), MIN_PER_PAGE), MAX_PER_PAGE)

    key = api_key()
    if key is None:
        raise ImageSearchError(
            IMAGE_SEARCH_NOT_CONFIGURED, "Image search is not configured on this server."
        )

    cache_key = f"{PROVIDER_NAME}|{normalized}|{page}|{size}"
    cache = _cache()
    cached = await cache.get(cache_key)
    if cached is not None:
        logger.info("Image search cache hit: query=%r page=%s", normalized, page)
        # Rebuilt, not handed out: cached values are shared and read-only.
        return ImageSearchResponse.model_validate(cached)

    # Only requests that will reach Serper count against a user's budget.
    _check_user_budget(user_id)

    # Serper (images, one credit) and the LLM (summary points, no credit)
    # are independent, so they run in parallel.
    images_call = SerperProvider(key).search(
        normalized, page=page, num=max(size, PROVIDER_RESULTS)
    )
    if facts_provider is not None and facts_enabled() and page == 1:
        payload, facts = await asyncio.gather(
            images_call, _safe_facts(facts_provider, normalized)
        )
    else:
        payload, facts = await images_call, None
    images = normalize_results(payload, size)
    response = ImageSearchResponse(
        query=normalized,
        status="success" if images else "empty",
        total_results=len(images),
        page=page,
        images=images,
        retrieved_at=_now_iso(),
        exact_match=bool(images) and is_exact_match(normalized, images),
        facts=facts if images else None,
    )
    await cache.set(cache_key, response.model_dump(), cache_ttl_seconds())
    logger.info(
        "Image search: query=%r page=%s results=%s exact=%s",
        normalized,
        page,
        len(images),
        response.exact_match,
    )
    return response


def summary_for_model(response: ImageSearchResponse) -> dict[str, Any]:
    """
    What the LLM reads back from a search.

    The gallery is rendered from the structured payload, so the model needs
    only enough to write one sentence about it. Leaving the URLs out is what
    stops it pasting a list of links (or inventing more of them) into the text.
    """
    if response.status == "error":
        return {"error": response.error or {}}
    if not response.images:
        return {
            "status": response.status,
            "query": response.query,
            "images_shown": 0,
            "note": "No matching images were found. Say so; do not suggest unrelated images.",
        }

    if response.exact_match:
        intro = (
            "The images are already displayed to the user as a gallery, each "
            "credited to and linked to its source website. Start with one short "
            "line introducing them."
        )
    else:
        intro = (
            "The images are already displayed to the user as a gallery, but "
            "their titles do not mention everything that was asked for (the "
            "specific model, version or number). Start with one short line "
            "saying these are the closest matches found, not confirmed photos "
            "of that exact item."
        )
    if response.facts is not None:
        summary = (
            " Then add a brief summary of the subject: present the `facts` "
            "points as 3 or 4 short bullets, rephrased lightly if needed. Do "
            "not add specifications, numbers, prices or dates beyond them."
        )
    else:
        summary = (
            " Then give a brief 2-3 sentence description of the subject only if "
            "it is a well-known, general thing (an animal, a place, a kind of "
            "object). For a specific product, model or recent release, do not "
            "state any specifications, prices or dates."
        )
    result: dict[str, Any] = {
        "status": response.status,
        "query": response.query,
        "exact_match": response.exact_match,
        "images_shown": len(response.images),
        "titles": [image.title for image in response.images],
        "sources": sorted({image.source for image in response.images if image.source}),
        "note": intro + summary + " Never list image URLs or links.",
    }
    if response.facts is not None:
        result["facts"] = response.facts.points
    return result
