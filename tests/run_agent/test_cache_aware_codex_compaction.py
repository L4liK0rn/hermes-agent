from types import SimpleNamespace

from agent.context_compressor import ContextCompressor
from agent.conversation_compression import _run_cache_aware_codex_summary


class _Transport:
    def preflight_kwargs(self, kwargs, allow_stream=False):
        assert allow_stream is False
        return kwargs

    def normalize_response(self, response):
        return SimpleNamespace(content=response.output_text)


class _Agent:
    def __init__(self):
        self._cached_system_prompt = "stable system"
        self.ephemeral_system_prompt = None
        self.stream_delta_callback = object()
        self.reasoning_callback = object()
        self._codex_on_first_delta = object()
        self.session_id = "session-1"
        self.built = None
        self.sent = None
        self.transport = _Transport()

    def _build_system_prompt(self, _):
        raise AssertionError("cached system prompt should be reused")

    def _build_api_kwargs(self, messages):
        self.built = messages
        return {
            "model": "gpt-5.6-sol",
            "tools": [{"type": "function", "name": "terminal"}],
            "tool_choice": "auto",
            "prompt_cache_key": "pck_stable",
        }

    def _get_transport(self):
        return self.transport

    def _run_codex_stream(self, kwargs):
        self.sent = dict(kwargs)
        assert self.stream_delta_callback is None
        assert self.reasoning_callback is None
        return SimpleNamespace(
            output_text="summary body",
            usage={"input_tokens": 10, "input_tokens_details": {"cached_tokens": 8}},
        )


def test_cache_aware_summary_reuses_normal_prefix_and_suppresses_tools():
    agent = _Agent()
    original_callbacks = (
        agent.stream_delta_callback,
        agent.reasoning_callback,
        agent._codex_on_first_delta,
    )
    history = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "answer"},
    ]

    result = _run_cache_aware_codex_summary(
        agent,
        history,
        "ignored",
        "compact now",
        max_tokens=4321,
    )

    assert result == "summary body"
    assert agent.built == [
        {"role": "system", "content": "stable system"},
        *history,
        {"role": "user", "content": "compact now"},
    ]
    assert agent.sent["tools"] == [{"type": "function", "name": "terminal"}]
    assert agent.sent["prompt_cache_key"] == "pck_stable"
    assert agent.sent["tool_choice"] == "none"
    assert "max_output_tokens" not in agent.sent
    assert (
        agent.stream_delta_callback,
        agent.reasoning_callback,
        agent._codex_on_first_delta,
    ) == original_callbacks


def test_compressor_uses_cache_aware_callback_without_duplicating_turns(monkeypatch):
    compressor = ContextCompressor(model="test", quiet_mode=True)
    captured = {}

    def callback(prompt, *, max_tokens):
        captured["prompt"] = prompt
        captured["max_tokens"] = max_tokens
        return "## Historical Task Snapshot\nNone."

    compressor._cache_aware_summary_callback = callback
    turns = [{"role": "user", "content": "UNIQUE_SOURCE_TEXT"}]

    summary = compressor._generate_summary(turns)

    assert summary is not None
    assert "UNIQUE_SOURCE_TEXT" not in captured["prompt"]
    assert "complete conversation" in captured["prompt"]
    assert captured["max_tokens"] > 0


def test_compressor_falls_back_to_auxiliary_when_cache_path_fails(monkeypatch):
    compressor = ContextCompressor(model="test", quiet_mode=True)
    compressor._cache_aware_summary_callback = lambda *args, **kwargs: (_ for _ in ()).throw(
        RuntimeError("cache path unavailable")
    )

    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="fallback summary"))]
    )
    monkeypatch.setattr("agent.context_compressor.call_llm", lambda **kwargs: response)

    summary = compressor._generate_summary([{"role": "user", "content": "source"}])

    assert summary is not None
    assert "fallback summary" in summary
    assert compressor._last_cache_aware_summary_error == "cache path unavailable"
