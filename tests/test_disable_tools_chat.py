from unittest.mock import MagicMock, patch

from holmes.config import Config
from holmes.core.models import ChatRequest
from holmes.core.tool_calling_llm import LLMResult
from server import _build_toolless_chat_messages, app


def test_chat_request_disable_tools_default_and_override():
    req_default = ChatRequest(ask="hello")
    assert req_default.disable_tools is False

    req_disabled = ChatRequest(ask="hello", disable_tools=True)
    assert req_disabled.disable_tools is True


def test_build_toolless_chat_messages_uses_clean_prompt():
    msgs = _build_toolless_chat_messages(
        ask="Distill a skill",
        conversation_history=[
            {"role": "system", "content": "ignored system"},
            {"role": "user", "content": "prior user"},
            {"role": "assistant", "content": "prior assistant"},
        ],
        additional_system_prompt="You are a skill distiller.",
    )
    assert msgs == [
        {"role": "system", "content": "You are a skill distiller."},
        {"role": "user", "content": "prior user"},
        {"role": "assistant", "content": "prior assistant"},
        {"role": "user", "content": "Distill a skill"},
    ]


def test_create_toolcalling_llm_disable_tools_skips_tool_executor():
    cfg = Config()
    fake_llm = MagicMock()
    with (
        patch.object(Config, "_get_llm", return_value=fake_llm) as mock_get_llm,
        patch.object(Config, "create_tool_executor") as mock_exec,
    ):
        ai = cfg.create_toolcalling_llm(model="test-model", disable_tools=True)

    mock_get_llm.assert_called_once()
    mock_exec.assert_not_called()
    assert ai.max_steps == 1
    assert ai.tool_executor.tools_by_name == {}
    assert ai.tool_executor.enabled_toolsets == []


def test_api_chat_disable_tools_skips_investigation_prompt_and_tools():
    from fastapi.testclient import TestClient

    captured = {}

    class FakeAI:
        def __init__(self):
            self.llm = MagicMock()
            self.llm.model = "test-model"
            self.tool_executor = MagicMock()
            self.tool_executor.tools_by_name = {}

        def call(self, messages, trace_span=None, response_format=None, request_context=None):
            captured["messages"] = messages
            captured["response_format"] = response_format
            return LLMResult(
                result='{"name":"测试技能"}',
                tool_calls=[],
                messages=messages,
                metadata={},
            )

    fake_ai = FakeAI()
    with (
        patch.object(Config, "create_toolcalling_llm", return_value=fake_ai) as mock_create,
        patch.object(Config, "get_skill_catalog") as mock_skills,
        patch("server.build_chat_messages") as mock_build_chat,
        patch("server.inject_frontend_tools") as mock_inject_fe,
        patch("server.dal.get_global_instructions_for_account") as mock_global_inst,
    ):
        client = TestClient(app)
        resp = client.post(
            "/api/chat",
            json={
                "ask": "请提炼标准 Skill",
                "additional_system_prompt": "你是 Skill 提炼器",
                "disable_tools": True,
                "stream": False,
            },
        )

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["analysis"] == '{"name":"测试技能"}'
    assert body["follow_up_actions"] == []
    mock_create.assert_called_once()
    assert mock_create.call_args.kwargs.get("disable_tools") is True
    mock_skills.assert_not_called()
    mock_build_chat.assert_not_called()
    mock_inject_fe.assert_not_called()
    mock_global_inst.assert_not_called()
    assert captured["messages"] == [
        {"role": "system", "content": "你是 Skill 提炼器"},
        {"role": "user", "content": "请提炼标准 Skill"},
    ]
