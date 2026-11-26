"""Isolated tests for the operations agent and its HTTP boundary."""

from __future__ import annotations

import base64
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from mtsd_detector.agent import OperationsAgent, _decode_image
from mtsd_detector.config import AgentSettings, RabbitSettings


def _tool_call(name: str, arguments: str = "{}") -> SimpleNamespace:
    return SimpleNamespace(
        id="call-1",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def _completion(*, content: str | None = None, calls: list | None = None):
    message = SimpleNamespace(
        content=content,
        tool_calls=calls or [],
        model_dump=lambda **_kwargs: {
            "role": "assistant",
            "tool_calls": [],
        },
    )
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def test_decode_image_accepts_supported_data_url_and_limits_size() -> None:
    encoded = base64.b64encode(b"image-bytes").decode()
    image = _decode_image(f"data:image/png;base64,{encoded}", 20)
    assert image is not None
    assert image.media_type == "image/png"
    assert image.data_base64 == encoded

    with pytest.raises(ValueError, match="supported image types"):
        _decode_image(f"data:image/gif;base64,{encoded}", 20)
    with pytest.raises(ValueError, match="exceeds"):
        _decode_image(encoded, 3)


@pytest.mark.asyncio
async def test_chat_uses_read_tool_and_returns_grounded_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FTII_LLM_API_KEY", "unit-test-key")
    agent = OperationsAgent(AgentSettings(), RabbitSettings())
    agent._pipeline_snapshot = AsyncMock(return_value={"ok": True, "ready": 3})
    create = AsyncMock(
        side_effect=[
            _completion(calls=[_tool_call("get_pipeline_snapshot")]),
            _completion(content="В очереди 3 сообщения."),
        ],
    )
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
    )
    monkeypatch.setattr(agent, "_get_client", lambda _key: fake_client)

    reply = await agent.chat(
        message="Сколько задач в очереди?",
        image_base64=None,
        allow_actions=False,
        app_state=SimpleNamespace(),
    )

    assert reply.answer == "В очереди 3 сообщения."
    assert reply.tool_calls == [
        {"tool": "get_pipeline_snapshot", "result": {"ok": True, "ready": 3}},
    ]
    assert "submit_for_detection" not in str(create.await_args_list[0].kwargs["tools"])


@pytest.mark.asyncio
async def test_submit_action_is_only_exposed_with_image_and_explicit_consent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FTII_LLM_API_KEY", "unit-test-key")
    agent = OperationsAgent(AgentSettings(), RabbitSettings())
    create = AsyncMock(return_value=_completion(content="Готово."))
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
    )
    monkeypatch.setattr(agent, "_get_client", lambda _key: fake_client)
    encoded = base64.b64encode(b"rgb image").decode()

    await agent.chat(
        message="Определи знаки на картинке",
        image_base64=encoded,
        allow_actions=False,
        app_state=SimpleNamespace(),
    )
    assert "submit_for_detection" not in str(create.await_args_list[0].kwargs["tools"])

    await agent.chat(
        message="Отправь изображение в пайплайн детекции",
        image_base64=encoded,
        allow_actions=True,
        app_state=SimpleNamespace(),
    )
    assert "submit_for_detection" in str(create.await_args_list[1].kwargs["tools"])


@pytest.mark.asyncio
async def test_agent_endpoint_returns_503_when_gateway_key_is_missing(
    client_ok_db,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("FTII_LLM_API_KEY", raising=False)
    response = await client_ok_db.post(
        "/api/v1/agent/chat",
        json={"message": "Проверь очередь"},
    )
    assert response.status_code == 503
    assert "not configured" in response.json()["detail"]
