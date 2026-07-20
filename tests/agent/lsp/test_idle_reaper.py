"""Regression tests for idle LSP client lifecycle management."""
from __future__ import annotations

import asyncio
import time
from typing import Any, Callable, Optional
from unittest.mock import AsyncMock

from agent.lsp.client import LSPClient
from agent.lsp.manager import LSPService


class _FakeClient(LSPClient):
    def __init__(self, server_id: str, workspace_root: str) -> None:
        self.server_id = server_id
        self.workspace_root = workspace_root
        self.shutdown_calls = 0
        self.on_wait: Optional[Callable[[], None]] = None

    @property
    def is_running(self) -> bool:
        return True

    async def open_file(self, path: str, *, language_id: str = "plaintext") -> int:
        return 1

    async def save_file(self, path: str) -> None:
        return None

    async def wait_for_diagnostics(
        self, path: str, version: int, *, mode: str = "document"
    ) -> None:
        if self.on_wait is not None:
            self.on_wait()

    def diagnostics_for(self, path: str) -> list[dict[str, Any]]:
        return []

    async def shutdown(self) -> None:
        self.shutdown_calls += 1


def _service(*, idle_timeout: float = 600.0) -> LSPService:
    return LSPService(
        enabled=False,
        wait_mode="document",
        wait_timeout=2.0,
        install_strategy="manual",
        idle_timeout=idle_timeout,
    )


def test_create_from_config_reads_idle_timeout(monkeypatch) -> None:
    from hermes_cli import config

    monkeypatch.setattr(
        config,
        "load_config",
        lambda: {"lsp": {"enabled": False, "idle_timeout": 42}},
    )

    svc = LSPService.create_from_config()

    assert svc is not None
    assert svc._idle_timeout == 42.0


def test_snapshot_tracks_request_while_client_is_in_use() -> None:
    svc = _service(idle_timeout=10.0)
    key = ("typescript", "/repo")
    client = _FakeClient(*key)
    observed = []
    client.on_wait = lambda: observed.append(svc._in_flight.get(key, 0))
    svc._get_or_spawn = AsyncMock(return_value=client)

    asyncio.run(svc._snapshot_async("/repo/x.ts"))

    assert observed == [1]
    assert key not in svc._in_flight


def test_enabled_service_reaps_idle_clients_periodically() -> None:
    svc = LSPService(
        enabled=True,
        wait_mode="document",
        wait_timeout=2.0,
        install_strategy="manual",
        idle_timeout=0.05,
    )
    key = ("typescript", "/repo")
    client = _FakeClient(*key)
    svc._clients[key] = client
    svc._last_used[key] = time.time() - 1.0

    try:
        deadline = time.monotonic() + 1.0
        while client.shutdown_calls == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert client.shutdown_calls == 1
        assert key not in svc._clients
    finally:
        svc.shutdown()


def test_request_completion_does_not_restore_removed_client_state() -> None:
    svc = _service(idle_timeout=10.0)
    key = ("typescript", "/repo")
    client = _FakeClient(*key)
    svc._clients[key] = client
    svc._begin_client_request(client)
    svc._clients.pop(key)
    svc._last_used.pop(key)

    svc._end_client_request(key)

    assert key not in svc._last_used
    assert key not in svc._in_flight


def test_request_tracking_protects_client_then_refreshes_idle_clock() -> None:
    svc = _service(idle_timeout=10.0)
    key = ("typescript", "/repo")
    client = _FakeClient(*key)
    svc._last_used[key] = 1.0

    tracked_key = svc._begin_client_request(client)

    assert tracked_key == key
    assert svc._in_flight[key] == 1
    assert svc._last_used[key] > 1.0

    svc._end_client_request(key)

    assert key not in svc._in_flight
    assert svc._last_used[key] > 1.0


def test_reap_idle_keeps_client_with_in_flight_request() -> None:
    svc = _service(idle_timeout=10.0)
    key = ("typescript", "/repo")
    client = _FakeClient(*key)
    svc._clients[key] = client
    svc._last_used[key] = time.time() - 11.0
    svc._in_flight[key] = 1

    reaped = asyncio.run(svc._reap_idle_async())

    assert reaped == 0
    assert client.shutdown_calls == 0
    assert svc._clients[key] is client


def test_reap_idle_closes_client_past_timeout() -> None:
    svc = _service(idle_timeout=10.0)
    key = ("typescript", "/repo")
    client = _FakeClient(*key)
    svc._clients[key] = client
    svc._last_used[key] = time.time() - 11.0

    reaped = asyncio.run(svc._reap_idle_async())

    assert reaped == 1
    assert client.shutdown_calls == 1
    assert key not in svc._clients
    assert key not in svc._last_used
