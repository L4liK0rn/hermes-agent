"""Regression tests for idle LSP client lifecycle management."""
from __future__ import annotations

import asyncio
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional
from unittest.mock import AsyncMock

from agent.lsp import manager as manager_module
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


class _SlowShutdownClient(_FakeClient):
    def __init__(self, server_id: str, workspace_root: str) -> None:
        super().__init__(server_id, workspace_root)
        self.shutdown_started = threading.Event()
        self.shutdown_release = threading.Event()
        self.shutdown_cancelled = False

    async def shutdown(self) -> None:
        self.shutdown_calls += 1
        self.shutdown_started.set()
        try:
            while not self.shutdown_release.is_set():
                await asyncio.sleep(0.01)
        except asyncio.CancelledError:
            self.shutdown_cancelled = True
            raise


class _BlockingDiagnosticsClient(_FakeClient):
    def __init__(self, server_id: str, workspace_root: str) -> None:
        super().__init__(server_id, workspace_root)
        self.wait_started = threading.Event()
        self.wait_release = threading.Event()

    async def wait_for_diagnostics(
        self, path: str, version: int, *, mode: str = "document"
    ) -> None:
        self.wait_started.set()
        while not self.wait_release.is_set():
            await asyncio.sleep(0.01)


class _BlockingStartClient(_FakeClient):
    instances: list["_BlockingStartClient"] = []

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(kwargs["server_id"], kwargs["workspace_root"])
        self.start_started = threading.Event()
        self.start_release = threading.Event()
        self.start_cancelled = False
        self.__class__.instances.append(self)

    async def start(self) -> None:
        self.start_started.set()
        try:
            while not self.start_release.is_set():
                await asyncio.sleep(0.01)
        except asyncio.CancelledError:
            self.start_cancelled = True
            raise

    async def shutdown(self) -> None:
        self.shutdown_calls += 1
        self.start_release.set()


def _service(*, idle_timeout: float = 600.0) -> LSPService:
    return LSPService(
        enabled=False,
        wait_mode="document",
        wait_timeout=2.0,
        install_strategy="manual",
        idle_timeout=idle_timeout,
    )


def _run_async(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.run_until_complete(loop.shutdown_asyncgens())
        loop.close()


@unittest.skipIf(sys.platform == "win32", "symlink requires privileges")
def test_alias_paths_share_one_canonical_client(tmp_path, monkeypatch) -> None:
    physical_root = tmp_path / "workspace" / "repo"
    physical_root.mkdir(parents=True)
    physical_file = physical_root / "app.ts"
    physical_file.write_text("const value = 1;\n")
    alias_parent = tmp_path / "mission-local"
    alias_parent.symlink_to(tmp_path / "workspace", target_is_directory=True)
    alias_file = alias_parent / "repo" / "app.ts"

    instances: list[_FakeClient] = []
    opened_paths: list[str] = []

    class _RecordingClient(_FakeClient):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(kwargs["server_id"], kwargs["workspace_root"])
            instances.append(self)

        async def start(self) -> None:
            return None

        async def open_file(
            self, path: str, *, language_id: str = "plaintext"
        ) -> int:
            opened_paths.append(path)
            return 1

    server = SimpleNamespace(
        server_id="typescript",
        seed_first_push=False,
        resolve_root=lambda file_path, workspace_root: workspace_root,
        build_spawn=lambda workspace_root, context: SimpleNamespace(
            workspace_root=workspace_root,
            command=["fake-language-server"],
            env=None,
            cwd=workspace_root,
            initialization_options=None,
            seed_diagnostics_on_first_push=False,
        ),
    )
    monkeypatch.setattr(manager_module, "find_server_for_file", lambda _: server)
    monkeypatch.setattr(
        manager_module,
        "resolve_workspace_for_file",
        lambda file_path: (str(Path(file_path).parent), True),
    )
    monkeypatch.setattr(manager_module, "LSPClient", _RecordingClient)
    svc = _service()

    async def open_both() -> None:
        await svc._open_and_wait_async(str(alias_file))
        await svc._open_and_wait_async(str(physical_file))

    _run_async(open_both())

    assert len(instances) == 1
    assert list(svc._clients) == [("typescript", str(physical_root))]
    assert opened_paths == [str(physical_file), str(physical_file)]


def test_create_from_config_reads_idle_timeout(monkeypatch) -> None:
    from hermes_cli import config

    monkeypatch.setattr(
        config,
        "load_config_readonly",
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

    _run_async(svc._snapshot_async("/repo/x.ts"))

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
    svc._last_used[key] = time.monotonic() - 1.0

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
    svc._last_used[key] = time.monotonic() - 11.0
    svc._in_flight[key] = 1

    reaped = _run_async(svc._reap_idle_async())

    assert reaped == 0
    assert client.shutdown_calls == 0
    assert svc._clients[key] is client


def test_reap_idle_closes_client_past_timeout() -> None:
    svc = _service(idle_timeout=10.0)
    key = ("typescript", "/repo")
    client = _FakeClient(*key)
    svc._clients[key] = client
    svc._last_used[key] = time.monotonic() - 11.0

    reaped = _run_async(svc._reap_idle_async())

    assert reaped == 1
    assert client.shutdown_calls == 1
    assert key not in svc._clients
    assert key not in svc._last_used


def test_shutdown_waits_for_reaper_client_cleanup_without_cancelling_it() -> None:
    svc = LSPService(
        enabled=True,
        wait_mode="document",
        wait_timeout=2.0,
        install_strategy="manual",
        idle_timeout=0.05,
    )
    key = ("typescript", "/repo")
    client = _SlowShutdownClient(*key)
    with svc._state_lock:
        svc._clients[key] = client
        svc._last_used[key] = -1.0

    assert client.shutdown_started.wait(timeout=1.0)
    timer = threading.Timer(0.2, client.shutdown_release.set)
    timer.start()
    try:
        svc.shutdown()
    finally:
        timer.cancel()
        client.shutdown_release.set()

    assert client.shutdown_calls == 1
    assert client.shutdown_cancelled is False


def test_mark_broken_defers_shutdown_while_another_request_is_active(
    monkeypatch,
) -> None:
    svc = LSPService(
        enabled=True,
        wait_mode="document",
        wait_timeout=2.0,
        install_strategy="manual",
        idle_timeout=0,
    )
    key = ("typescript", "/repo")
    client = _FakeClient(*key)
    server = SimpleNamespace(
        server_id="typescript",
        resolve_root=lambda file_path, workspace_root: workspace_root,
    )
    monkeypatch.setattr(manager_module, "find_server_for_file", lambda _: server)
    monkeypatch.setattr(
        manager_module, "resolve_workspace_for_file", lambda _: ("/repo", True)
    )
    with svc._state_lock:
        svc._clients[key] = client
        svc._last_used[key] = 1.0
        svc._in_flight[key] = 1

    svc._mark_broken_for_file("/repo/x.ts", TimeoutError("timed out"))

    assert client.shutdown_calls == 0
    assert svc._clients[key] is client
    assert svc._in_flight[key] == 1

    async def finish_request() -> None:
        svc._end_client_request(key)
        await asyncio.sleep(0.05)

    svc._loop.run(finish_request(), timeout=1.0)
    assert client.shutdown_calls == 1
    assert key not in svc._clients
    svc.shutdown()


def test_shutdown_cancels_and_cleans_client_spawn_in_progress(monkeypatch) -> None:
    _BlockingStartClient.instances.clear()
    svc = LSPService(
        enabled=True,
        wait_mode="document",
        wait_timeout=2.0,
        install_strategy="manual",
        idle_timeout=0,
    )
    server = SimpleNamespace(
        server_id="typescript",
        seed_first_push=False,
        resolve_root=lambda file_path, workspace_root: workspace_root,
        build_spawn=lambda workspace_root, context: SimpleNamespace(
            workspace_root=workspace_root,
            command=["fake-language-server"],
            env=None,
            cwd=workspace_root,
            initialization_options=None,
            seed_diagnostics_on_first_push=False,
        ),
    )
    monkeypatch.setattr(manager_module, "find_server_for_file", lambda _: server)
    monkeypatch.setattr(
        manager_module, "resolve_workspace_for_file", lambda _: ("/repo", True)
    )
    monkeypatch.setattr(manager_module, "LSPClient", _BlockingStartClient)

    request_future = svc._loop.submit(svc._get_or_spawn("/repo/x.ts"))
    deadline = time.monotonic() + 1.0
    while not _BlockingStartClient.instances and time.monotonic() < deadline:
        time.sleep(0.01)
    assert _BlockingStartClient.instances
    client = _BlockingStartClient.instances[0]
    assert client.start_started.wait(timeout=1.0)

    svc.shutdown()

    assert request_future.done()
    assert client.start_cancelled is True
    assert client.shutdown_calls == 1
    assert svc._spawning == {}


def test_periodic_reaper_does_not_close_a_really_blocked_request() -> None:
    svc = LSPService(
        enabled=True,
        wait_mode="document",
        wait_timeout=2.0,
        install_strategy="manual",
        idle_timeout=0.05,
    )
    key = ("typescript", "/repo")
    client = _BlockingDiagnosticsClient(*key)
    svc._get_or_spawn = AsyncMock(return_value=client)
    with svc._state_lock:
        svc._clients[key] = client
        svc._last_used[key] = -1.0

    request = svc._loop.submit(svc._snapshot_async("/repo/x.ts"))
    assert client.wait_started.wait(timeout=1.0)
    time.sleep(0.15)
    assert client.shutdown_calls == 0
    assert svc._in_flight[key] == 1

    client.wait_release.set()
    request.result(timeout=1.0)
    deadline = time.monotonic() + 1.0
    while client.shutdown_calls == 0 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert client.shutdown_calls == 1
    svc.shutdown()


def test_shutdown_waits_for_active_request_before_closing_client() -> None:
    svc = LSPService(
        enabled=True,
        wait_mode="document",
        wait_timeout=2.0,
        install_strategy="manual",
        idle_timeout=0,
    )
    key = ("typescript", "/repo")
    client = _BlockingDiagnosticsClient(*key)
    svc._get_or_spawn = AsyncMock(return_value=client)
    with svc._state_lock:
        svc._clients[key] = client
        svc._last_used[key] = time.monotonic()

    request = svc._loop.submit(svc._snapshot_async("/repo/x.ts"))
    assert client.wait_started.wait(timeout=1.0)
    shutdown_thread = threading.Thread(target=svc.shutdown)
    shutdown_thread.start()
    time.sleep(0.1)
    assert shutdown_thread.is_alive()
    assert client.shutdown_calls == 0

    client.wait_release.set()
    shutdown_thread.join(timeout=2.0)
    assert not shutdown_thread.is_alive()
    assert request.done()
    assert client.shutdown_calls == 1


def test_shutdown_grace_expiry_cancels_request_and_cleans_client() -> None:
    svc = LSPService(
        enabled=True,
        wait_mode="document",
        wait_timeout=2.0,
        install_strategy="manual",
        idle_timeout=0,
    )
    key = ("typescript", "/repo")
    client = _BlockingDiagnosticsClient(*key)
    svc._get_or_spawn = AsyncMock(return_value=client)
    svc._shutdown_request_grace = 0.05
    with svc._state_lock:
        svc._clients[key] = client
        svc._last_used[key] = time.monotonic()

    request = svc._loop.submit(svc._snapshot_async("/repo/x.ts"))
    assert client.wait_started.wait(timeout=1.0)
    shutdown_future = svc._loop.submit(svc._shutdown_async())
    try:
        shutdown_future.result(timeout=0.5)
        assert client.shutdown_calls == 1
        assert svc._clients == {}
        assert svc._in_flight == {}
        assert request.done()
    finally:
        client.wait_release.set()
        if not shutdown_future.done():
            shutdown_future.cancel()
        svc.shutdown()


def test_request_counter_tracks_two_concurrent_users() -> None:
    svc = _service()
    key = ("typescript", "/repo")
    client = _FakeClient(*key)
    svc._clients[key] = client

    svc._begin_client_request(client)
    svc._begin_client_request(client)
    assert svc._in_flight[key] == 2
    svc._end_client_request(key)
    assert svc._in_flight[key] == 1
    svc._end_client_request(key)
    assert key not in svc._in_flight


def test_spawn_is_not_published_after_key_becomes_broken(monkeypatch) -> None:
    _BlockingStartClient.instances.clear()
    svc = LSPService(
        enabled=True,
        wait_mode="document",
        wait_timeout=2.0,
        install_strategy="manual",
        idle_timeout=0,
    )
    server = SimpleNamespace(
        server_id="typescript",
        seed_first_push=False,
        resolve_root=lambda file_path, workspace_root: workspace_root,
        build_spawn=lambda workspace_root, context: SimpleNamespace(
            workspace_root=workspace_root,
            command=["fake-language-server"],
            env=None,
            cwd=workspace_root,
            initialization_options=None,
            seed_diagnostics_on_first_push=False,
        ),
    )
    monkeypatch.setattr(manager_module, "find_server_for_file", lambda _: server)
    monkeypatch.setattr(
        manager_module, "resolve_workspace_for_file", lambda _: ("/repo", True)
    )
    monkeypatch.setattr(manager_module, "LSPClient", _BlockingStartClient)

    request = svc._loop.submit(svc._get_or_spawn("/repo/x.ts"))
    deadline = time.monotonic() + 1.0
    while not _BlockingStartClient.instances and time.monotonic() < deadline:
        time.sleep(0.01)
    client = _BlockingStartClient.instances[0]
    assert client.start_started.wait(timeout=1.0)
    svc._mark_broken_for_file("/repo/x.ts", TimeoutError("timed out"))
    client.start_release.set()

    assert request.result(timeout=1.0) is None
    assert client.shutdown_calls == 1
    assert svc._clients == {}
    assert ("typescript", "/repo") in svc._broken
    svc.shutdown()


def test_idle_timeout_zero_creates_no_reaper_task() -> None:
    svc = LSPService(
        enabled=True,
        wait_mode="document",
        wait_timeout=2.0,
        install_strategy="manual",
        idle_timeout=0,
    )
    try:
        assert svc._idle_reaper_future is None
    finally:
        svc.shutdown()


def test_immediate_shutdown_observes_reaper_termination() -> None:
    svc = LSPService(
        enabled=True,
        wait_mode="document",
        wait_timeout=2.0,
        install_strategy="manual",
        idle_timeout=600,
    )
    svc.shutdown()
    assert svc._idle_reaper_stopped.is_set()


def test_respawn_waits_until_previous_client_reap_finishes(monkeypatch) -> None:
    _BlockingStartClient.instances.clear()
    svc = LSPService(
        enabled=True,
        wait_mode="document",
        wait_timeout=2.0,
        install_strategy="manual",
        idle_timeout=0,
    )
    key = ("typescript", "/repo")
    old_client = _SlowShutdownClient(*key)
    server = SimpleNamespace(
        server_id="typescript",
        seed_first_push=False,
        resolve_root=lambda file_path, workspace_root: workspace_root,
        build_spawn=lambda workspace_root, context: SimpleNamespace(
            workspace_root=workspace_root,
            command=["fake-language-server"],
            env=None,
            cwd=workspace_root,
            initialization_options=None,
            seed_diagnostics_on_first_push=False,
        ),
    )
    monkeypatch.setattr(manager_module, "find_server_for_file", lambda _: server)
    monkeypatch.setattr(
        manager_module, "resolve_workspace_for_file", lambda _: ("/repo", True)
    )
    monkeypatch.setattr(manager_module, "LSPClient", _BlockingStartClient)

    old_shutdown = svc._loop.submit(
        svc._shutdown_client_tracked(key, old_client)
    )
    assert old_client.shutdown_started.wait(timeout=1.0)
    request = svc._loop.submit(svc._get_or_spawn("/repo/x.ts"))
    time.sleep(0.1)
    assert _BlockingStartClient.instances == []

    old_client.shutdown_release.set()
    old_shutdown.result(timeout=1.0)
    deadline = time.monotonic() + 1.0
    while not _BlockingStartClient.instances and time.monotonic() < deadline:
        time.sleep(0.01)
    assert _BlockingStartClient.instances
    new_client = _BlockingStartClient.instances[0]
    assert new_client.start_started.wait(timeout=1.0)
    new_client.start_release.set()
    assert request.result(timeout=1.0) is new_client
    svc.shutdown()
    assert new_client.shutdown_calls == 1


def test_idle_age_uses_monotonic_clock(monkeypatch) -> None:
    svc = _service(idle_timeout=10.0)
    key = ("typescript", "/repo")
    client = _FakeClient(*key)
    svc._clients[key] = client
    svc._last_used[key] = time.monotonic() - 11.0
    monkeypatch.setattr(manager_module.time, "time", lambda: 0.0)

    assert _run_async(svc._reap_idle_async()) == 1
    assert client.shutdown_calls == 1
