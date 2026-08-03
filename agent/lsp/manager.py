"""Service-level orchestration for LSP clients.

The :class:`LSPService` is the bridge between the synchronous
file_operations layer and the async :class:`agent.lsp.client.LSPClient`.

Design choices:

- A **single asyncio event loop** runs in a background thread.  All
  client work happens on that loop.  Synchronous callers from
  ``tools/file_operations.py`` use :meth:`get_diagnostics_sync` to
  open + wait + drain in one blocking call.

- One client per ``(server_id, workspace_root)`` key.  Lazy spawn:
  the first request for a key spawns the client; subsequent requests
  re-use it.

- A **broken-set** records ``(server_id, workspace_root)`` pairs that
  failed to spawn or initialize.  These are never retried for the
  life of the service.  Mirrors OpenCode's design.

- A **delta baseline** map keeps "diagnostics-as-of-the-last-snapshot"
  per file.  ``snapshot_baseline()`` is called BEFORE a write; the
  next ``get_diagnostics_sync()`` returns only diagnostics that
  weren't in the baseline.  This is the lift from Claude Code's
  ``beforeFileEdited`` / ``getNewDiagnostics`` pattern, except wired
  to the local LSP layer instead of MCP IDE RPC.

The service is **off by default** — call :meth:`is_active` to check
whether it's actually doing anything.  When LSP is disabled in
config, when no git workspace can be detected, when all configured
servers are missing binaries and auto-install is off, ``is_active``
returns False and the file_operations layer falls through to the
in-process syntax check.
"""
from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from agent.lsp import eventlog
from agent.lsp.client import (
    DIAGNOSTICS_DOCUMENT_WAIT,
    LSPClient,
)
from agent.lsp.servers import (
    ServerContext,
    find_server_for_file,
    language_id_for,
)
from agent.lsp.workspace import (
    clear_cache,
    resolve_workspace_for_file,
)

logger = logging.getLogger("agent.lsp.manager")

DEFAULT_IDLE_TIMEOUT = 600  # seconds; servers idle for >10min get reaped
MIN_IDLE_TIMEOUT = 30  # floor for config values; must exceed any per-op wait budget


class _BackgroundLoop:
    """A daemon thread that owns one asyncio event loop.

    Provides :meth:`run` for synchronous callers — submits a coroutine
    to the loop and blocks until it finishes (or a timeout fires).
    """

    def __init__(self) -> None:
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._ready = threading.Event()

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._run_forever,
            name="hermes-lsp-loop",
            daemon=True,
        )
        self._thread.start()
        self._ready.wait(timeout=5.0)

    def _run_forever(self) -> None:
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        self._ready.set()
        try:
            loop.run_forever()
        finally:
            try:
                loop.close()
            except Exception:  # noqa: BLE001
                pass

    def submit(self, coro):
        """Submit a coroutine without blocking and return its future."""
        from agent.async_utils import safe_schedule_threadsafe
        if self._loop is None:
            if asyncio.iscoroutine(coro):
                coro.close()
            raise RuntimeError("background loop not started")
        fut = safe_schedule_threadsafe(coro, self._loop)
        if fut is None:
            raise RuntimeError("background loop not running")
        return fut

    def run(self, coro, *, timeout: Optional[float] = None) -> Any:
        """Submit a coroutine to the loop and block until done.

        Returns the coroutine's result, or raises its exception.
        """
        fut = self.submit(coro)
        try:
            return fut.result(timeout=timeout)
        except Exception:
            fut.cancel()
            raise

    def stop(self) -> None:
        loop = self._loop
        if loop is None:
            return
        try:
            loop.call_soon_threadsafe(loop.stop)
        except RuntimeError:
            pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._loop = None
        self._thread = None


def _canonical_path(path: str) -> str:
    """Return one physical absolute spelling for an agent-facing path."""
    return os.path.realpath(os.path.abspath(path))


class LSPService:
    """The process-wide LSP service.

    Created once via :meth:`create_from_config`; the
    :func:`agent.lsp.get_service` accessor manages the singleton.
    Most callers should use that accessor rather than constructing
    :class:`LSPService` directly.
    """

    # ------------------------------------------------------------------
    # construction + factory
    # ------------------------------------------------------------------

    def __init__(
        self,
        *,
        enabled: bool,
        wait_mode: str,
        wait_timeout: float,
        install_strategy: str,
        binary_overrides: Optional[Dict[str, List[str]]] = None,
        env_overrides: Optional[Dict[str, Dict[str, str]]] = None,
        init_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
        disabled_servers: Optional[List[str]] = None,
        idle_timeout: float = DEFAULT_IDLE_TIMEOUT,
    ) -> None:
        self._enabled = enabled
        self._wait_mode = wait_mode if wait_mode in {"document", "full"} else "document"
        self._wait_timeout = wait_timeout
        self._install_strategy = install_strategy
        self._binary_overrides = binary_overrides or {}
        self._env_overrides = env_overrides or {}
        self._init_overrides = init_overrides or {}
        self._disabled_servers = set(disabled_servers or [])
        self._idle_timeout = idle_timeout

        self._loop = _BackgroundLoop()

        # Per-(server_id, workspace_root) state
        self._clients: Dict[Tuple[str, str], LSPClient] = {}
        self._broken: set = set()
        self._spawning: Dict[Tuple[str, str], asyncio.Task] = {}
        self._reaping: Dict[Tuple[str, str], asyncio.Task] = {}
        self._retire_when_idle: set[Tuple[str, str]] = set()
        self._last_used: Dict[Tuple[str, str], float] = {}
        self._in_flight: Dict[Tuple[str, str], int] = {}
        self._request_tasks: Dict[
            Tuple[str, str], set[asyncio.Task[Any]]
        ] = {}
        # Must stay below the 20s synchronous shutdown timeout so the
        # coroutine can cancel stuck requests and close clients itself.
        self._shutdown_request_grace = 15.0
        self._closing = False
        self._state_lock = threading.Lock()

        # Delta baseline: file path → snapshot of diagnostics taken
        # immediately before a write.  ``get_diagnostics_sync`` filters
        # out anything in the baseline so the agent only sees errors
        # introduced by the current edit.
        self._delta_baseline: Dict[str, List[Dict[str, Any]]] = {}
        self._idle_reaper_future = None
        # Retain the upstream introspection name while the reaper itself is
        # owned by the background-loop future.
        self._idle_reaper_task = None
        self._idle_reaper_stopped = threading.Event()

        if self._enabled:
            self._loop.start()
            if self._idle_timeout > 0:
                self._idle_reaper_future = self._loop.submit(
                    self._idle_reaper_loop()
                )
                self._idle_reaper_task = self._idle_reaper_future

    @classmethod
    def create_from_config(cls) -> Optional["LSPService"]:
        """Build a service from ``hermes_cli.config`` settings.

        Returns ``None`` if the config can't be loaded.  The service
        itself returns ``is_active()`` False when LSP is disabled.
        """
        try:
            from hermes_cli.config import load_config_readonly
            cfg = load_config_readonly()
        except Exception as e:  # noqa: BLE001
            logger.debug("LSP config load failed: %s", e)
            return None

        lsp_cfg = (cfg.get("lsp") or {}) if isinstance(cfg, dict) else {}
        if not isinstance(lsp_cfg, dict):
            lsp_cfg = {}

        enabled = bool(lsp_cfg.get("enabled", True))
        wait_mode = lsp_cfg.get("wait_mode", "document")
        wait_timeout = float(lsp_cfg.get("wait_timeout", DIAGNOSTICS_DOCUMENT_WAIT))
        install_strategy = lsp_cfg.get("install_strategy", "auto")
        try:
            idle_timeout = float(lsp_cfg.get("idle_timeout", DEFAULT_IDLE_TIMEOUT))
        except (TypeError, ValueError):
            idle_timeout = DEFAULT_IDLE_TIMEOUT
        if 0 < idle_timeout < MIN_IDLE_TIMEOUT:
            # A timeout below the per-operation wait budget could reap a
            # client mid-flight; the resulting outer timeout would then
            # mark the (server, workspace) pair broken for the process
            # lifetime.  Clamp to a safe floor (0 still disables).
            idle_timeout = MIN_IDLE_TIMEOUT
        servers_cfg = lsp_cfg.get("servers") or {}
        disabled = []
        binary_overrides: Dict[str, List[str]] = {}
        env_overrides: Dict[str, Dict[str, str]] = {}
        init_overrides: Dict[str, Dict[str, Any]] = {}
        if isinstance(servers_cfg, dict):
            for name, sub in servers_cfg.items():
                if not isinstance(sub, dict):
                    continue
                if sub.get("disabled"):
                    disabled.append(name)
                cmd = sub.get("command")
                if isinstance(cmd, list) and cmd:
                    binary_overrides[name] = cmd
                env = sub.get("env")
                if isinstance(env, dict):
                    env_overrides[name] = {k: str(v) for k, v in env.items()}
                init = sub.get("initialization_options")
                if isinstance(init, dict):
                    init_overrides[name] = init

        return cls(
            enabled=enabled,
            wait_mode=wait_mode,
            wait_timeout=wait_timeout,
            install_strategy=install_strategy,
            idle_timeout=idle_timeout,
            binary_overrides=binary_overrides,
            env_overrides=env_overrides,
            init_overrides=init_overrides,
            disabled_servers=disabled,
        )

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------

    def is_active(self) -> bool:
        """Return True iff this service should be consulted at all."""
        return self._enabled

    def enabled_for(self, file_path: str) -> bool:
        """Return True iff LSP should run for this specific file.

        Gates on workspace detection (file or cwd inside a git worktree),
        on whether any registered server matches the extension, and
        on whether the (server_id, workspace_root) pair is in the
        broken-set from a previous spawn failure.

        Files in already-broken pairs return False so the file_operations
        layer skips the LSP path entirely — no spawn attempts, no
        timeout cost — until the service is restarted (``hermes lsp
        restart``) or the process exits.
        """
        file_path = _canonical_path(file_path)
        if not self._enabled:
            return False
        srv = find_server_for_file(file_path)
        if srv is None or srv.server_id in self._disabled_servers:
            return False
        ws_root, gated_in = resolve_workspace_for_file(file_path)
        if not (ws_root and gated_in):
            return False
        # Broken-set short-circuit.  Use the per-server root if we can
        # compute one cheaply; otherwise fall back to the workspace
        # root as the broken key (which is what _get_or_spawn would
        # have used anyway when it failed).
        try:
            per_server_root = srv.resolve_root(file_path, ws_root) or ws_root
        except Exception:  # noqa: BLE001
            per_server_root = ws_root
        with self._state_lock:
            return (
                not self._closing
                and (srv.server_id, per_server_root) not in self._broken
            )

    def snapshot_baseline(self, file_path: str) -> None:
        """Snapshot current diagnostics for ``file_path`` as the delta baseline.

        Called BEFORE a write so the next ``get_diagnostics_sync()``
        can filter out pre-existing errors.  Best-effort — failures
        are silently swallowed so a flaky server can't break a write.

        Outer timeouts (e.g. server hangs during initialize) mark the
        (server_id, workspace_root) pair as broken so subsequent edits
        skip it instantly instead of re-paying the timeout cost.
        """
        file_path = _canonical_path(file_path)
        if not self.enabled_for(file_path):
            return
        try:
            # Outer join budget must exceed the inner wait budget or a
            # slow-but-alive server gets falsely marked broken.
            t = max(8.0, self._wait_timeout + 3.0)
            diags = self._loop.run(self._snapshot_async(file_path), timeout=t)
            self._delta_baseline[os.path.abspath(file_path)] = diags or []
        except Exception as e:  # noqa: BLE001
            logger.debug("baseline snapshot failed for %s: %s", file_path, e)
            self._mark_broken_for_file(file_path, e)
            self._delta_baseline[os.path.abspath(file_path)] = []

    def get_diagnostics_sync(
        self,
        file_path: str,
        *,
        delta: bool = True,
        timeout: Optional[float] = None,
        line_shift: Optional[Callable[[int], Optional[int]]] = None,
    ) -> List[Dict[str, Any]]:
        """Synchronously open ``file_path`` in the right server, wait for
        diagnostics, return them.

        If ``delta`` is True (default), the result is filtered against
        any baseline previously captured via :meth:`snapshot_baseline`.
        Diagnostics present in the baseline are removed so the caller
        only sees errors introduced by the current edit.

        When ``line_shift`` is provided, baseline diagnostics are
        remapped through it before the set-difference.  This handles
        the case where the edit deleted or inserted lines, causing
        pre-existing diagnostics below the edit point to surface at
        different line numbers in the post-edit snapshot — without
        the shift, they'd all look "introduced by this edit".  Pass
        a callable built by
        :func:`agent.lsp.range_shift.build_line_shift` (pre_text,
        post_text).  Omit when pre/post content isn't available;
        the unshifted comparison still catches diagnostics that
        didn't move.

        Returns an empty list when LSP is disabled, when no workspace
        can be detected, when no server matches, or when the server
        can't be spawned.  Never raises.
        """
        file_path = _canonical_path(file_path)
        if not self.enabled_for(file_path):
            return []

        # Resolve server_id eagerly so we can emit structured logs even
        # when the request errors out below.
        srv = find_server_for_file(file_path)
        server_id = srv.server_id if srv else "?"

        try:
            t = timeout if timeout is not None else self._wait_timeout + 2.0
            diags = self._loop.run(self._open_and_wait_async(file_path), timeout=t)
        except asyncio.TimeoutError as e:
            eventlog.log_timeout(server_id, file_path)
            logger.debug("LSP diagnostics timeout for %s: %s", file_path, e)
            self._mark_broken_for_file(file_path, e)
            return []
        except Exception as e:  # noqa: BLE001
            eventlog.log_server_error(server_id, file_path, e)
            logger.debug("LSP diagnostics fetch failed for %s: %s", file_path, e)
            self._mark_broken_for_file(file_path, e)
            return []

        if diags is None:
            # The server is alive but never produced diagnostics for the
            # post-edit content within the wait budget (common for
            # tsserver on large projects).  Report "no data" rather than
            # whatever stale state is in the stores — surfacing the
            # previous edit's errors as if they were current is the
            # ghost-diagnostics bug.  The server is NOT marked broken:
            # slow is not dead, and the next edit may well succeed.
            eventlog.log_timeout(server_id, file_path, kind="fresh diagnostics")
            return []

        abs_path = os.path.abspath(file_path)
        if delta:
            baseline = self._delta_baseline.get(abs_path) or []
            if baseline:
                if line_shift is not None:
                    # Remap baseline diagnostics into post-edit
                    # coordinates so shifted-but-otherwise-identical
                    # entries hash equal under _diag_key.  Entries
                    # that mapped into a deleted region drop out
                    # silently — they no longer apply.
                    from agent.lsp.range_shift import shift_baseline
                    baseline = shift_baseline(baseline, line_shift)
                seen = {_diag_key(d) for d in baseline}
                diags = [d for d in diags if _diag_key(d) not in seen]
            # Roll baseline forward — next call returns deltas relative
            # to the just-emitted state, mirroring claude-code's
            # diagnosticTracking.
            try:
                fresh = self._loop.run(self._current_diags_async(file_path), timeout=2.0) or []
            except Exception:  # noqa: BLE001
                fresh = []
            if fresh:
                self._delta_baseline[abs_path] = fresh

        if diags:
            eventlog.log_diagnostics(server_id, file_path, len(diags))
        else:
            eventlog.log_clean(server_id, file_path)
        return diags

    def _mark_broken_for_file(self, file_path: str, exc: BaseException) -> None:
        """Mark the (server_id, workspace_root) pair as broken so subsequent
        edits skip it instantly instead of re-paying timeout cost.

        Called when the outer ``_loop.run`` timeout cancels an in-flight
        spawn/initialize that the inner ``_get_or_spawn`` task was still
        holding open.  Without this, every subsequent write would re-enter
        the spawn path and re-pay the full ``snapshot_baseline``
        timeout (8s) until the binary is fixed.

        Also kills any orphan client process that survived the cancelled
        future, and emits a single eventlog WARNING so the user knows
        which server gave up.

        ``exc`` is whatever exception the outer wrapper caught — used
        only for logging, never re-raised.
        """
        file_path = _canonical_path(file_path)
        srv = find_server_for_file(file_path)
        if srv is None:
            return
        ws_root, gated = resolve_workspace_for_file(file_path)
        if not (ws_root and gated):
            return
        try:
            per_server_root = srv.resolve_root(file_path, ws_root) or ws_root
        except Exception:  # noqa: BLE001
            per_server_root = ws_root
        key = (srv.server_id, per_server_root)
        with self._state_lock:
            already_broken = key in self._broken
            self._broken.add(key)
            client = self._clients.get(key)
            if client is not None and self._in_flight.get(key, 0) > 0:
                self._retire_when_idle.add(key)
                client = None
            elif client is not None:
                self._clients.pop(key, None)
                self._last_used.pop(key, None)
                self._in_flight.pop(key, None)
        if client is not None:
            try:
                self._loop.run(
                    self._shutdown_client_tracked(key, client), timeout=3.0
                )
            except Exception:  # noqa: BLE001
                pass

        if not already_broken:
            eventlog.log_spawn_failed(srv.server_id, per_server_root, exc)

    def shutdown(self) -> None:
        """Tear down all clients and stop the background loop."""
        if not self._enabled:
            return
        completed = False
        try:
            self._loop.run(self._shutdown_async(), timeout=20.0)
            completed = True
        except Exception as e:  # noqa: BLE001
            logger.debug("LSP shutdown error: %s", e)
        if self._idle_reaper_future is not None:
            self._idle_reaper_future.cancel()
            self._idle_reaper_stopped.wait(timeout=2.0)
            try:
                self._idle_reaper_future.result(timeout=2.0)
            except Exception:  # noqa: BLE001
                pass
            self._idle_reaper_future = None
            self._idle_reaper_task = None
        if not completed:
            return
        self._loop.stop()
        clear_cache()

    def _begin_client_request(self, client: LSPClient) -> Tuple[str, str]:
        """Mark a client as busy and refresh its idle clock."""
        key = (client.server_id, client.workspace_root)
        try:
            task = asyncio.current_task()
        except RuntimeError:
            task = None
        with self._state_lock:
            self._in_flight[key] = self._in_flight.get(key, 0) + 1
            self._last_used[key] = time.monotonic()
            if task is not None:
                self._request_tasks.setdefault(key, set()).add(task)
        return key

    def _end_client_request(self, key: Tuple[str, str]) -> None:
        """Release a busy client and start its idle clock from now."""
        client = None
        try:
            task = asyncio.current_task()
        except RuntimeError:
            task = None
        with self._state_lock:
            if task is not None:
                tasks = self._request_tasks.get(key)
                if tasks is not None:
                    tasks.discard(task)
                    if not tasks:
                        self._request_tasks.pop(key, None)
            remaining = self._in_flight.get(key, 0) - 1
            if remaining > 0:
                self._in_flight[key] = remaining
            else:
                self._in_flight.pop(key, None)
            if remaining <= 0 and key in self._retire_when_idle:
                self._retire_when_idle.discard(key)
                client = self._clients.pop(key, None)
                self._last_used.pop(key, None)
            elif key in self._clients:
                self._last_used[key] = time.monotonic()
        if client is not None:
            self._start_tracked_shutdown(key, client)

    # ------------------------------------------------------------------
    # async internals
    # ------------------------------------------------------------------

    async def _snapshot_async(self, file_path: str) -> List[Dict[str, Any]]:
        file_path = _canonical_path(file_path)
        client = await self._get_or_spawn(file_path)
        if client is None:
            return []
        key = self._begin_client_request(client)
        try:
            try:
                version = await client.open_file(
                    file_path, language_id=language_id_for(file_path)
                )
                fresh = await client.wait_for_diagnostics(
                    file_path, version, mode=self._wait_mode
                )
            except Exception as e:  # noqa: BLE001
                logger.debug("snapshot open/wait failed: %s", e)
                return []
            if not fresh:
                # Never seed a baseline from stale diagnostics.
                return []
            return list(client.diagnostics_for(file_path, fresh_only=True))
        finally:
            self._end_client_request(key)

    async def _open_and_wait_async(self, file_path: str) -> Optional[List[Dict[str, Any]]]:
        """Open + wait for FRESH diagnostics.

        Returns the fresh diagnostic list, or ``None`` when the server
        never produced post-change data within the wait budget.  The
        distinction matters: ``[]`` means "server checked the new
        content, it's clean", ``None`` means "no verdict" — the caller
        must not substitute stale data for either.
        """
        file_path = _canonical_path(file_path)
        client = await self._get_or_spawn(file_path)
        if client is None:
            return None
        key = self._begin_client_request(client)
        try:
            try:
                version = await client.open_file(
                    file_path, language_id=language_id_for(file_path)
                )
                await client.save_file(file_path)
                fresh = await client.wait_for_diagnostics(
                    file_path,
                    version,
                    mode=self._wait_mode,
                    timeout=self._wait_timeout,
                )
            except Exception as e:  # noqa: BLE001
                logger.debug("open/wait failed for %s: %s", file_path, e)
                return None
            if not fresh:
                return None
            return list(client.diagnostics_for(file_path, fresh_only=True))
        finally:
            self._end_client_request(key)

    async def _current_diags_async(self, file_path: str) -> List[Dict[str, Any]]:
        file_path = _canonical_path(file_path)
        ws, gated = resolve_workspace_for_file(file_path)
        srv = find_server_for_file(file_path)
        if not (ws and gated and srv):
            return []
        with self._state_lock:
            client = self._clients.get((srv.server_id, ws))
        if client is None:
            return []
        return list(client.diagnostics_for(file_path, fresh_only=True))

    async def _get_or_spawn(self, file_path: str) -> Optional[LSPClient]:
        file_path = _canonical_path(file_path)
        srv = find_server_for_file(file_path)
        if srv is None:
            return None
        if srv.server_id in self._disabled_servers:
            eventlog.log_disabled(srv.server_id, file_path, "disabled in config")
            return None
        ws_root, gated = resolve_workspace_for_file(file_path)
        if not (ws_root and gated):
            eventlog.log_no_project_root(srv.server_id, file_path)
            return None
        per_server_root = srv.resolve_root(file_path, ws_root)
        if per_server_root is None:
            eventlog.log_disabled(
                srv.server_id, file_path, "exclude marker hit (server gated off)"
            )
            return None

        key = (srv.server_id, per_server_root)
        with self._state_lock:
            if self._closing or key in self._broken:
                return None
            reaping = self._reaping.get(key)
            client = self._clients.get(key)
            if reaping is None and client is not None and client.is_running:
                self._last_used[key] = time.monotonic()
                eventlog.log_active(srv.server_id, per_server_root)
                return client
            spawning = self._spawning.get(key) if reaping is None else None
            if reaping is None and spawning is None:
                spawning = asyncio.create_task(
                    self._spawn_client(key, srv, per_server_root)
                )
                self._spawning[key] = spawning
        if reaping is not None:
            try:
                await asyncio.shield(reaping)
            except Exception:  # noqa: BLE001
                pass
            return await self._get_or_spawn(file_path)
        assert spawning is not None
        try:
            return await asyncio.shield(spawning)
        except asyncio.CancelledError:
            if spawning.cancelled():
                return None
            raise
        except Exception:  # noqa: BLE001
            return None

    async def _spawn_client(
        self,
        key: Tuple[str, str],
        srv: Any,
        per_server_root: str,
    ) -> Optional[LSPClient]:
        client: Optional[LSPClient] = None
        try:
            ctx = ServerContext(
                workspace_root=per_server_root,
                install_strategy=self._install_strategy,
                binary_overrides=self._binary_overrides,
                env_overrides=self._env_overrides,
                init_overrides=self._init_overrides,
            )
            spec = srv.build_spawn(per_server_root, ctx)
            if spec is None:
                eventlog.log_server_unavailable(srv.server_id, srv.server_id)
                with self._state_lock:
                    self._broken.add(key)
                return None
            client = LSPClient(
                server_id=srv.server_id,
                workspace_root=spec.workspace_root,
                command=spec.command,
                env=spec.env,
                cwd=spec.cwd,
                initialization_options=spec.initialization_options,
                seed_diagnostics_on_first_push=(
                    spec.seed_diagnostics_on_first_push or srv.seed_first_push
                ),
            )
            await client.start()
            with self._state_lock:
                publish = not self._closing and key not in self._broken
                if publish:
                    self._clients[key] = client
                    self._last_used[key] = time.monotonic()
            if not publish:
                await asyncio.shield(client.shutdown())
                return None
            eventlog.log_active(srv.server_id, per_server_root)
            return client
        except asyncio.CancelledError:
            if client is not None:
                try:
                    await asyncio.shield(client.shutdown())
                except Exception:  # noqa: BLE001
                    pass
            raise
        except Exception as exc:  # noqa: BLE001
            eventlog.log_spawn_failed(srv.server_id, per_server_root, exc)
            with self._state_lock:
                self._broken.add(key)
            if client is not None:
                try:
                    await asyncio.shield(client.shutdown())
                except Exception:  # noqa: BLE001
                    pass
            return None
        finally:
            current = asyncio.current_task()
            with self._state_lock:
                if self._spawning.get(key) is current:
                    self._spawning.pop(key, None)

    def _start_tracked_shutdown(
        self, key: Tuple[str, str], client: LSPClient
    ) -> asyncio.Task:
        """Start one owned shutdown task for a client and retain it until done."""
        with self._state_lock:
            existing = self._reaping.get(key)
            if existing is not None:
                return existing
            task = asyncio.create_task(client.shutdown())
            self._reaping[key] = task

        def cleanup(done: asyncio.Task) -> None:
            try:
                done.exception()
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
            with self._state_lock:
                if self._reaping.get(key) is done:
                    self._reaping.pop(key, None)

        task.add_done_callback(cleanup)
        return task

    async def _shutdown_client_tracked(
        self, key: Tuple[str, str], client: LSPClient
    ) -> None:
        task = self._start_tracked_shutdown(key, client)
        await asyncio.shield(task)

    async def _reap_idle_async(self) -> int:
        """Shut down clients whose last successful use exceeds the idle timeout."""
        if self._idle_timeout <= 0:
            return 0
        cutoff = time.monotonic() - self._idle_timeout
        with self._state_lock:
            if self._closing:
                return 0
            stale_keys = [
                key
                for key, last_used in self._last_used.items()
                if last_used < cutoff
                and key in self._clients
                and self._in_flight.get(key, 0) == 0
            ]
            clients = [(key, self._clients.pop(key)) for key in stale_keys]
            for key in stale_keys:
                self._last_used.pop(key, None)
                self._in_flight.pop(key, None)
        tasks = [self._start_tracked_shutdown(key, client) for key, client in clients]
        await asyncio.gather(
            *(asyncio.shield(task) for task in tasks),
            return_exceptions=True,
        )
        if clients:
            eventlog.log_reaped(
                [(client.server_id, client.workspace_root) for _, client in clients],
                self._idle_timeout,
            )
        return len(clients)

    async def _reap_idle_once(self) -> int:
        """Compatibility name for one guarded idle-reaper sweep."""
        return await self._reap_idle_async()

    async def _idle_reaper_loop(self) -> None:
        """Periodically reap idle clients for the lifetime of the service."""
        interval = max(0.01, min(60.0, self._idle_timeout / 2.0))
        try:
            while True:
                await asyncio.sleep(interval)
                try:
                    await self._reap_idle_once()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    logger.debug("LSP idle reaper failed: %s", exc)
        finally:
            self._idle_reaper_stopped.set()

    async def _shutdown_async(self) -> None:
        with self._state_lock:
            self._closing = True
            spawning = list(self._spawning.values())
        for task in spawning:
            task.cancel()
        if spawning:
            await asyncio.gather(*spawning, return_exceptions=True)

        deadline = time.monotonic() + self._shutdown_request_grace
        while True:
            with self._state_lock:
                active = bool(self._in_flight)
            if not active or time.monotonic() >= deadline:
                break
            await asyncio.sleep(0.01)

        with self._state_lock:
            request_tasks = {
                task
                for tasks in self._request_tasks.values()
                for task in tasks
                if not task.done()
            }
        for task in request_tasks:
            task.cancel()
        if request_tasks:
            await asyncio.gather(*request_tasks, return_exceptions=True)

        with self._state_lock:
            clients = list(self._clients.items())
            self._clients.clear()
            self._last_used.clear()
            self._in_flight.clear()
            self._request_tasks.clear()
            self._retire_when_idle.clear()
        for key, client in clients:
            self._start_tracked_shutdown(key, client)
        with self._state_lock:
            shutdown_tasks = list(self._reaping.values())
        if shutdown_tasks:
            await asyncio.gather(
                *(asyncio.shield(task) for task in shutdown_tasks),
                return_exceptions=True,
            )
        with self._state_lock:
            self._broken.clear()

    # ------------------------------------------------------------------
    # status / introspection (used by ``hermes lsp status``)
    # ------------------------------------------------------------------

    def get_status(self) -> Dict[str, Any]:
        """Return a snapshot of the service for the CLI status command."""
        with self._state_lock:
            clients = [
                {
                    "server_id": k[0],
                    "workspace_root": k[1],
                    "state": c.state,
                    "running": c.is_running,
                }
                for k, c in self._clients.items()
            ]
            broken = list(self._broken)
        return {
            "enabled": self._enabled,
            "wait_mode": self._wait_mode,
            "wait_timeout": self._wait_timeout,
            "idle_timeout": self._idle_timeout,
            "install_strategy": self._install_strategy,
            "clients": clients,
            "broken": broken,
            "disabled_servers": sorted(self._disabled_servers),
        }


def _diag_key(d: Dict[str, Any]) -> str:
    """Content equality key used for cross-edit delta filtering.

    Includes the diagnostic's position range — when used together
    with :func:`agent.lsp.range_shift.shift_baseline`, the baseline
    is line-shifted into post-edit coordinates BEFORE this key is
    computed, so identical-but-shifted diagnostics hash equal.  Two
    genuinely distinct diagnostics at different lines (e.g. the same
    error class introduced at a second site) hash differently and
    are surfaced as new.

    Mirrors :func:`agent.lsp.client._diagnostic_key`; intentionally
    identical so the two layers agree on diagnostic identity.
    """
    rng = d.get("range") or {}
    start = rng.get("start") or {}
    end = rng.get("end") or {}
    code = d.get("code")
    if code is not None and not isinstance(code, str):
        code = str(code)
    return "\x00".join(
        [
            str(d.get("severity") or 1),
            str(code or ""),
            str(d.get("source") or ""),
            str(d.get("message") or "").strip(),
            f"{start.get('line', 0)}:{start.get('character', 0)}-{end.get('line', 0)}:{end.get('character', 0)}",
        ]
    )


__all__ = ["LSPService"]
