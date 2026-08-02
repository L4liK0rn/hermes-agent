import threading
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest


class _Store:
    def __init__(self, key, entry, history):
        self._entries = {key: entry}
        self._lock = threading.RLock()
        self.history = history
        self.rewrites = []
        self.saves = 0

    def _ensure_loaded(self):
        return None

    def load_transcript(self, session_id):
        return list(self.history)

    def rewrite_transcript(self, session_id, messages):
        self.rewrites.append((session_id, messages))
        return True

    def _save(self):
        self.saves += 1


def _runner_and_agent(*, idle_minutes=40, prompt_tokens=80_000):
    from gateway.run import GatewayRunner

    key = "agent:main:discord:thread:1"
    entry = SimpleNamespace(
        session_id="old-session",
        session_key=key,
        updated_at=datetime.now(timezone.utc) - timedelta(minutes=idle_minutes),
        last_prompt_tokens=prompt_tokens,
        expiry_finalized=False,
        origin=SimpleNamespace(),
        metadata={},
    )
    compressor = SimpleNamespace(
        context_length=272_000,
        has_content_to_compress=lambda messages: True,
    )
    agent = SimpleNamespace(
        provider="openai-codex",
        api_mode="codex_responses",
        session_id="old-session",
        context_compressor=compressor,
        status_callback=object(),
        notice_callback=object(),
        notice_clear_callback=object(),
    )

    def compress(messages, *args, **kwargs):
        assert agent.status_callback is None
        assert kwargs["force"] is True
        agent.session_id = "new-session"
        return ([{"role": "user", "content": "compacted"}], "system")

    agent._compress_context = compress
    history = [
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "two"},
        {"role": "user", "content": "three"},
        {"role": "assistant", "content": "four"},
    ]
    runner = GatewayRunner.__new__(GatewayRunner)
    runner._agent_cache = {key: (agent, "sig", 4, "old-session")}
    runner._agent_cache_lock = threading.Lock()
    runner._running_agents = {}
    runner.session_store = _Store(key, entry, history)
    runner._sync_telegram_topic_binding = lambda *args, **kwargs: None
    runner._evicted = []
    runner._evict_cached_agent = runner._evicted.append
    return runner, agent, entry, key


@pytest.mark.asyncio
async def test_idle_heavy_codex_session_compacts_and_preserves_activity_time():
    runner, agent, entry, key = _runner_and_agent()
    original_updated_at = entry.updated_at

    count = await runner._compact_idle_cached_agents()

    assert count == 1
    assert entry.session_id == "new-session"
    assert entry.last_prompt_tokens == 0
    assert entry.updated_at == original_updated_at
    assert runner.session_store.rewrites == [
        ("new-session", [{"role": "user", "content": "compacted"}])
    ]
    assert runner._evicted == [key]
    assert agent.status_callback is not None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "idle_minutes,prompt_tokens",
    [(20, 80_000), (55, 80_000), (40, 10_000)],
)
async def test_idle_compaction_skips_outside_warm_heavy_window(
    idle_minutes, prompt_tokens
):
    runner, _agent, entry, _key = _runner_and_agent(
        idle_minutes=idle_minutes,
        prompt_tokens=prompt_tokens,
    )

    count = await runner._compact_idle_cached_agents()

    assert count == 0
    assert entry.session_id == "old-session"
    assert runner.session_store.rewrites == []


@pytest.mark.asyncio
async def test_idle_compaction_rehydrates_agent_after_gateway_restart():
    runner, agent, entry, key = _runner_and_agent()
    runner._agent_cache = {}
    entry.metadata["idle_compaction_prefix_key"] = "same-prefix"
    entry.metadata["idle_compaction_ephemeral_prompt"] = "discord-context"
    rehydrated = []
    released = []

    def rebuild(session_key, candidate):
        assert session_key == key
        assert candidate is entry
        rehydrated.append(session_key)
        return agent

    runner._rehydrate_idle_compaction_agent = rebuild
    runner._release_evicted_agent_soft = released.append

    count = await runner._compact_idle_cached_agents()

    assert count == 1
    assert rehydrated == [key]
    assert released == [agent]
    assert entry.session_id == "new-session"
    assert entry.last_prompt_tokens == 0
