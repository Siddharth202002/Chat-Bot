"""
Image search inside the agent: the LangGraph tool, the SSE stream, history.

The agent tests run the real graph and AsyncSqliteSaver on a temp database
(the `backend` fixture from test_branching) with a scripted provider, so they
prove what a real turn stores and what a reloaded conversation gets back.
The provider is always faked at the image_search.search_images seam.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient

import api_server
import chatbot_backend
import image_search
from test_branching import ALICE, BOB, _Backend, backend  # noqa: F401  (fixture)

IMG_HOST = "https://encrypted-tbn0.gstatic.com"


def response_for(query: str, n: int = 2, status: str | None = None) -> image_search.ImageSearchResponse:
    images = [
        image_search.ImageResult(
            id=f"{query}-{i}",
            title=f"{query.capitalize()} {i}",
            thumbnail_url=f"{IMG_HOST}/get/{query}-{i}_640.jpg",
            image_url=f"{IMG_HOST}/get/{query}-{i}_1280.jpg",
            source_url=f"{IMG_HOST}/photos/{query}-{i}/",
            width=1200,
            height=800,
            tags=[query],
        )
        for i in range(n)
    ]
    return image_search.ImageSearchResponse(
        query=query,
        status=status or ("success" if images else "empty"),
        total_results=len(images),
        images=images,
        retrieved_at="2026-12-08T10:00:00+00:00",
    )


@pytest.fixture
def fake_search(monkeypatch):
    """Replace the provider seam; records each call."""
    calls: list[dict[str, Any]] = []
    behaviour: dict[str, Any] = {}
    providers: list[Any] = []

    async def fake(query, *, user_id=None, page=1, per_page=None, facts_provider=None):
        calls.append({"query": query, "user_id": user_id, "page": page})
        providers.append(facts_provider)
        error = behaviour.get("error")
        if error is not None:
            raise error
        normalized = image_search.normalize_query(query)
        return response_for(normalized, behaviour.get("count", 2))

    monkeypatch.setattr(image_search, "search_images", fake)
    fake.calls = calls  # type: ignore[attr-defined]
    fake.behaviour = behaviour  # type: ignore[attr-defined]
    fake.providers = providers  # type: ignore[attr-defined]
    return fake


@pytest.fixture
def real_tools(monkeypatch):
    """The real registry (other test modules may have swapped it)."""
    monkeypatch.setattr(
        chatbot_backend, "tools_by_name", {t.name: t for t in chatbot_backend.base_tools}
    )


async def collect(stream) -> list[Any]:
    return [event async for event in stream]


def text_of(events: list[Any]) -> str:
    text = ""
    for event in events:
        if event is chatbot_backend.STREAM_RESET:
            text = ""
        elif isinstance(event, str):
            text += event
    return text


def galleries(events: list[Any]) -> list[dict[str, Any]]:
    return [e.payload for e in events if isinstance(e, chatbot_backend.StreamImageResults)]


# --------------------------------------------------------------------------
# The tool
# --------------------------------------------------------------------------


def test_the_image_tool_is_registered_alongside_the_others():
    names = {t.name for t in chatbot_backend.base_tools}
    assert "search_images" in names
    # Nothing it replaced: RAG, weather and the rest are all still there.
    assert {"rag_search", "get_weather", "news_search", "get_stock_price"} <= names


def test_the_tool_description_separates_seeing_from_discussing():
    doc = " ".join(chatbot_backend.search_images.description.split())
    assert "show me photos" in doc.lower()
    assert "how does image search work" in doc.lower()
    assert "never list image URLs" in doc


def test_the_image_policy_is_injected_on_every_turn():
    sections = chatbot_backend._context_sections([])
    assert chatbot_backend.IMAGE_SEARCH_POLICY in sections.system
    assert chatbot_backend.LOCATION_WEATHER_POLICY in sections.system


async def test_invoking_the_tool_returns_a_summary_and_an_artifact(fake_search):
    token = chatbot_backend._active_user_id.set(ALICE)
    try:
        content, artifact = await chatbot_backend._run_tool_call(
            chatbot_backend.search_images, "search_images", {"query": "Mountains"}, "call-1"
        )
    finally:
        chatbot_backend._active_user_id.reset(token)

    summary = json.loads(content)
    assert summary["images_shown"] == 2
    assert "http" not in content  # the model never sees a URL
    assert artifact["type"] == "image_search"
    assert artifact["images"][0]["image_url"].startswith(IMG_HOST)
    assert fake_search.calls == [{"query": "Mountains", "user_id": ALICE, "page": 1}]


async def test_a_provider_failure_becomes_a_structured_error(fake_search):
    fake_search.behaviour["error"] = image_search.ImageSearchError(
        image_search.IMAGE_SEARCH_TIMEOUT, "slow"
    )

    content, artifact = await chatbot_backend._run_tool_call(
        chatbot_backend.search_images, "search_images", {"query": "dogs"}, "c"
    )

    assert json.loads(content) == {"error": {"code": "IMAGE_SEARCH_TIMEOUT", "message": "slow"}}
    assert artifact["status"] == "error"


async def test_an_unexpected_exception_never_escapes_the_tool(fake_search):
    fake_search.behaviour["error"] = RuntimeError("boom with secret detail")

    content, artifact = await chatbot_backend._run_tool_call(
        chatbot_backend.search_images, "search_images", {"query": "dogs"}, "c"
    )

    assert "boom" not in content
    assert artifact["error"]["code"] == image_search.IMAGE_SEARCH_UNAVAILABLE


async def test_the_graph_tool_node_keeps_the_artifact(fake_search, real_tools):
    from langchain_core.messages import AIMessage

    state = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[{"name": "search_images", "args": {"query": "dogs"}, "id": "c1"}],
            )
        ]
    }
    out = await chatbot_backend.tool_node(state)

    message = out["messages"][0]
    assert message.artifact["type"] == "image_search"
    assert "http" not in message.content


# --------------------------------------------------------------------------
# Streaming turns
# --------------------------------------------------------------------------


async def test_an_image_turn_streams_the_gallery_then_the_text(backend: _Backend, fake_search, real_tools):
    backend.script(("tool", "search_images", {"query": "mountains"}, "Here are some photos of mountains."))

    events = await collect(
        chatbot_backend.get_response_stream("Show me photos of mountains", thread_id="t1", user_id=ALICE)
    )

    kinds = [type(e).__name__ for e in events]
    first_gallery = kinds.index("StreamImageResults")
    first_text = next(i for i, e in enumerate(events) if isinstance(e, str) and e)
    assert first_gallery < first_text
    [payload] = galleries(events)
    assert payload["query"] == "mountains" and len(payload["images"]) == 2
    assert text_of(events) == "Here are some photos of mountains."
    # Turn ids still arrive, so edit/retry keep working.
    committed = [e for e in events if isinstance(e, chatbot_backend.StreamTurnCommitted)]
    assert committed and committed[0].assistant_message_id


async def test_a_normal_message_does_not_search(backend: _Backend, fake_search, real_tools):
    backend.script("Cameras focus light through a lens onto a sensor.")

    events = await collect(
        chatbot_backend.get_response_stream("Explain how cameras work", thread_id="t1", user_id=ALICE)
    )

    assert fake_search.calls == []
    assert galleries(events) == []
    history = await backend.history()
    assert "images" not in history[-1]


async def test_history_restores_the_gallery_on_its_answer(backend: _Backend, fake_search, real_tools):
    # The fake provider consumes one scripted reply per model call, so each
    # turn gets its own script.
    backend.script("Hello!")
    await backend.send("hi")
    backend.script(("tool", "search_images", {"query": "beaches"}, "Here are some beaches."))
    await backend.send("show me beautiful beaches")
    backend.script("Glad you liked them.")
    await backend.send("thanks")

    history = await backend.history()

    assert [(m["role"], m["content"]) for m in history] == [
        ("user", "hi"),
        ("assistant", "Hello!"),
        ("user", "show me beautiful beaches"),
        ("assistant", "Here are some beaches."),
        ("user", "thanks"),
        ("assistant", "Glad you liked them."),
    ]
    assert "images" not in history[1]
    [gallery] = history[3]["images"]
    assert gallery["query"] == "beaches"
    assert gallery["images"][0]["thumbnail_url"].startswith(IMG_HOST)
    assert gallery["id"]  # the tool call id, matching the live frame
    assert "images" not in history[5]


async def test_multiple_searches_in_one_conversation(backend: _Backend, fake_search, real_tools):
    backend.script(("tool", "search_images", {"query": "dogs"}, "Dogs."))
    first = await collect(chatbot_backend.get_response_stream("dogs pics", thread_id="t1", user_id=ALICE))
    backend.script(("tool", "search_images", {"query": "cats"}, "Cats."))
    second = await collect(chatbot_backend.get_response_stream("cats pics", thread_id="t1", user_id=ALICE))

    assert [g["query"] for g in galleries(first)] == ["dogs"]
    assert [g["query"] for g in galleries(second)] == ["cats"]
    history = await backend.history()
    assert [g["query"] for g in history[1]["images"]] == ["dogs"]
    assert [g["query"] for g in history[3]["images"]] == ["cats"]


async def test_a_failed_search_still_finishes_the_turn(backend: _Backend, fake_search, real_tools):
    fake_search.behaviour["error"] = image_search.ImageSearchError(
        image_search.IMAGE_SEARCH_RATE_LIMITED, "busy"
    )
    backend.script(("tool", "search_images", {"query": "dogs"}, "Image search is unavailable right now."))

    events = await collect(chatbot_backend.get_response_stream("dog photos", thread_id="t1", user_id=ALICE))

    tool_frames = [e for e in events if isinstance(e, chatbot_backend.StreamToolActivity)]
    assert tool_frames[-1].status == "error"
    [payload] = galleries(events)
    assert payload["status"] == "error"
    assert text_of(events) == "Image search is unavailable right now."


async def test_another_user_cannot_read_the_gallery(backend: _Backend, fake_search, real_tools):
    backend.script(("tool", "search_images", {"query": "dogs"}, "Dogs."))
    await backend.send("dog photos")

    with pytest.raises(chatbot_backend.ForbiddenError):
        await chatbot_backend.get_chat_history("t1", BOB)


# --------------------------------------------------------------------------
# SSE frames
# --------------------------------------------------------------------------


async def sse_frames(stream) -> list[dict[str, Any]]:
    frames = []
    async for chunk in api_server._sse_events(stream, label="test"):
        assert chunk.startswith("data: ") and chunk.endswith("\n\n")
        frames.append(json.loads(chunk[6:]))
    return frames


async def test_the_sse_stream_carries_tool_image_and_text_frames(backend: _Backend, fake_search, real_tools):
    backend.script(("tool", "search_images", {"query": "delhi"}, "Here are photos of Delhi."))

    frames = await sse_frames(
        chatbot_backend.get_response_stream("search for images of Delhi", thread_id="t1", user_id=ALICE)
    )

    tool = [f["tool"] for f in frames if "tool" in f]
    assert [t["status"] for t in tool] == ["running", "done"]
    [image_frame] = [f["image_search"] for f in frames if "image_search" in f]
    assert image_frame["id"] == tool[0]["id"]
    assert image_frame["type"] == "image_search"
    assert image_frame["query"] == "delhi"
    assert "".join(f["token"] for f in frames if "token" in f) == "Here are photos of Delhi."
    assert any("message_ids" in f for f in frames)
    assert frames[-1] == {"done": True}
    # The key is never in anything the browser receives.
    assert "key" not in json.dumps(frames).lower().replace("monkey", "")


async def test_an_sse_error_frame_is_unchanged():
    async def failing():
        yield chatbot_backend.StreamImageResults("c1", response_for("dogs").model_dump())
        raise chatbot_backend.AllProvidersUnavailable("All providers are busy.")

    frames = await sse_frames(failing())

    assert "image_search" in frames[0]
    assert frames[-1] == {"error": "All providers are busy."}


# --------------------------------------------------------------------------
# REST refresh endpoint
# --------------------------------------------------------------------------


@pytest.fixture
def as_alice():
    api_server.app.dependency_overrides[api_server.current_user] = lambda: {"id": ALICE, "email": "a@x"}
    yield
    api_server.app.dependency_overrides.clear()


def client() -> AsyncClient:
    return AsyncClient(transport=ASGITransport(app=api_server.app), base_url="http://testserver")


async def test_the_refresh_endpoint_returns_fresh_results(as_alice, fake_search):
    async with client() as c:
        res = await c.post("/api/images/search", json={"query": "Mountains", "page": 2})

    assert res.status_code == 200
    assert res.json()["query"] == "mountains"
    assert fake_search.calls == [{"query": "Mountains", "user_id": ALICE, "page": 2}]


async def test_the_refresh_endpoint_maps_errors_to_statuses(as_alice, fake_search):
    fake_search.behaviour["error"] = image_search.ImageSearchError(
        image_search.IMAGE_SEARCH_USER_RATE_LIMITED, "slow down"
    )
    async with client() as c:
        res = await c.post("/api/images/search", json={"query": "dogs"})

    assert res.status_code == 429
    assert res.json()["status"] == "error"
    assert res.json()["error"]["code"] == image_search.IMAGE_SEARCH_USER_RATE_LIMITED


async def test_the_refresh_endpoint_requires_sign_in(fake_search):
    async with client() as c:
        res = await c.post("/api/images/search", json={"query": "dogs"})

    assert res.status_code == 401
    assert fake_search.calls == []


async def test_the_refresh_endpoint_rejects_a_blank_query(as_alice, fake_search):
    async with client() as c:
        res = await c.post("/api/images/search", json={"query": "  ?? "})

    assert res.status_code == 422
    assert fake_search.calls == []


async def test_the_tool_asks_the_llm_for_facts_alongside_the_search(fake_search, monkeypatch):
    await chatbot_backend.search_images.ainvoke(
        {"type": "tool_call", "id": "c1", "name": "search_images", "args": {"query": "mountains"}}
    )
    assert fake_search.providers == [chatbot_backend._llm_subject_facts]


async def test_llm_facts_parse_a_json_array(monkeypatch):
    from langchain_core.messages import AIMessage

    seen: list[Any] = []

    async def fake_llm(messages):
        seen.append(messages)
        return AIMessage(content='Sure:\n["A large mountain range.", "Snow-capped peaks."]')

    monkeypatch.setattr(chatbot_backend, "_ainvoke_with_fallback", fake_llm)
    facts = await chatbot_backend._llm_subject_facts("himalayas")

    assert facts.points == ["A large mountain range.", "Snow-capped peaks."]
    assert "himalayas" in seen[0][-1].content
    assert "never guess specifications" in seen[0][0].content


async def test_llm_facts_fall_back_to_bullet_lines_and_empty(monkeypatch):
    from langchain_core.messages import AIMessage

    replies = iter([AIMessage(content="- Friendly dogs.\n- Golden coat."), AIMessage(content="[]")])

    async def fake_llm(messages):
        return next(replies)

    monkeypatch.setattr(chatbot_backend, "_ainvoke_with_fallback", fake_llm)

    assert (await chatbot_backend._llm_subject_facts("golden retriever")).points == [
        "Friendly dogs.",
        "Golden coat.",
    ]
    assert await chatbot_backend._llm_subject_facts("iphone 30") is None
