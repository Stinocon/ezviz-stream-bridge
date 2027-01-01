"""Tests for the in-process proxy's connection bookkeeping.

The streaming itself needs a real camera and is exercised by hand; what is unit-tested
here is the logic that has edge cases: the per-connection id and the active-connection
counter that the logs report, which must stay correct under concurrent connect/close.
"""

from __future__ import annotations

import http.client
import json
import logging
import socket
import threading
import time
from pathlib import Path

import pytest
from pyezvizapi.exceptions import EzvizAuthTokenExpired, PyEzvizError

from ezviz_stream_bridge import __version__, parameter_cache
from ezviz_stream_bridge import proxy as proxy_module
from ezviz_stream_bridge.lan import LanSession
from ezviz_stream_bridge.proxy import PEER_POLL_INTERVAL, ProxyServer, _parse_args, watch_peer
from ezviz_stream_bridge.session import (
    CloudSession,
    CodecInitializationError,
    SessionMetrics,
)
from ezviz_stream_bridge.token import SESSION_REJECTED_EXIT

# The shared secret the reboot tests configure on the server and send as a header.
REBOOT_TOKEN = "test-reboot-token"  # noqa: S105 - a fixture value, not a credential
_REBOOT_HEADERS = {"X-Reboot-Token": REBOOT_TOKEN}


@pytest.fixture
def server() -> ProxyServer:
    # Bind to an ephemeral port; the server is never asked to serve, only to account
    # for connections. The client is a placeholder: no request is dispatched here.
    srv = ProxyServer(
        ("127.0.0.1", 0),
        client=object(),
        serial="BB1234567",
        path="/BB1234567.ts",
        ffmpeg_path="ffmpeg",
    )
    yield srv
    srv.server_close()


def test_connection_ids_are_monotonic(server: ProxyServer) -> None:
    assert [server.next_id() for _ in range(4)] == [1, 2, 3, 4]


def test_active_count_tracks_open_and_close(server: ProxyServer) -> None:
    assert server.opened() == 1
    assert server.opened() == 2
    assert server.closed() == 1
    assert server.opened() == 2
    assert server.closed() == 1
    assert server.closed() == 0


def test_counters_are_consistent_under_concurrency(server: ProxyServer) -> None:
    # daemon_threads means many handlers touch these counters at once; the lock has to
    # hold or the active count drifts and the "active=N" log lines become fiction.
    def churn() -> None:
        for _ in range(1000):
            server.opened()
            server.next_id()
            server.closed()

    threads = [threading.Thread(target=churn) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert server.opened() == 1
    assert server.closed() == 0
    # 8 threads * 1000 ids consumed 1..8000; the next id is 8001. opened()/closed()
    # do not touch the id counter.
    assert server.next_id() == 8 * 1000 + 1


def test_watch_peer_fires_when_the_consumer_hangs_up() -> None:
    """The detector that replaces "find out on the next write".

    A stream consumer never sends anything after its GET, so a readable socket with
    nothing on it is the consumer having closed -- which is the only signal available
    while the camera is asleep and there is nothing to write to it.
    """
    near, far = socket.socketpair()
    stop = threading.Event()
    gone = threading.Event()
    watcher = threading.Thread(target=watch_peer, args=(near, stop, gone.set), daemon=True)
    watcher.start()
    try:
        assert not gone.wait(PEER_POLL_INTERVAL * 2), "fired while the peer was still there"
        far.close()
        assert gone.wait(PEER_POLL_INTERVAL * 6), "did not notice the peer closing"
    finally:
        stop.set()
        watcher.join(timeout=2.0)
        near.close()


def test_watch_peer_ignores_a_client_that_sends_something() -> None:
    """Unexpected inbound bytes are not a disconnect, and must not become a spin."""
    near, far = socket.socketpair()
    stop = threading.Event()
    gone = threading.Event()
    watcher = threading.Thread(target=watch_peer, args=(near, stop, gone.set), daemon=True)
    watcher.start()
    try:
        far.send(b"unexpected")
        assert not gone.wait(PEER_POLL_INTERVAL * 3)
    finally:
        stop.set()
        watcher.join(timeout=2.0)
        near.close()
        far.close()


def test_watch_peer_treats_a_socket_timeout_as_a_spurious_wakeup() -> None:
    """select reported the socket readable but recv timed out: not a disconnect.

    TimeoutError is an OSError subclass, so it has to be caught before the OSError
    branch or a healthy consumer would be read as gone.
    """

    class TimeoutSocket:
        def __init__(self, sock: socket.socket) -> None:
            self._sock = sock

        def fileno(self) -> int:
            return self._sock.fileno()

        def recv(self, *_args: object, **_kwargs: object) -> bytes:
            raise TimeoutError("timed out")

    near, far = socket.socketpair()
    stop = threading.Event()
    gone = threading.Event()
    watcher = threading.Thread(
        target=watch_peer, args=(TimeoutSocket(near), stop, gone.set), daemon=True  # type: ignore[arg-type]
    )
    watcher.start()
    try:
        far.send(b"x")  # make the socket readable, so select returns and recv times out
        assert not gone.wait(PEER_POLL_INTERVAL * 3)
    finally:
        stop.set()
        watcher.join(timeout=2.0)
        near.close()
        far.close()


class FakeClock:
    """A monotonic clock and sleep that advance together, so cooldown waits stay fast."""

    def __init__(self) -> None:
        self.value = 1000.0

    def now(self) -> float:
        return self.value

    def sleep(self, seconds: float) -> None:
        self.value += seconds


def _cooldown_server(timeout_cooldown: float) -> tuple[ProxyServer, FakeClock]:
    clock = FakeClock()
    server = ProxyServer(
        ("127.0.0.1", 0),
        client=object(),
        serial="BB1234567",
        path="/BB1234567.ts",
        ffmpeg_path="ffmpeg",
        timeout_cooldown=timeout_cooldown,
        monotonic=clock.now,
        sleep=clock.sleep,
    )
    return server, clock


def test_start_cooldown_sets_a_deadline() -> None:
    """A camera timeout arms the cooldown; a new wake-up is delayed by exactly it."""
    server, clock = _cooldown_server(30.0)
    server.start_cooldown()
    assert server._cooldown_until == clock.now() + 30.0
    server.server_close()


def test_start_cooldown_disabled_when_configured_to_zero() -> None:
    """`timeout_cooldown=0` must keep today's behaviour: no delay at all."""
    server, clock = _cooldown_server(0.0)
    server.start_cooldown()
    assert server._cooldown_until == 0.0
    server.server_close()


def test_wait_for_cooldown_returns_when_there_is_nothing_to_wait() -> None:
    """With no cooldown armed, the handler proceeds straight to opening the VTM."""
    server, clock = _cooldown_server(30.0)
    session = CloudSession(object(), "BB1234567")
    before = clock.now()
    server.wait_for_cooldown(session)
    assert clock.now() == before
    server.server_close()


def test_wait_for_cooldown_blocks_until_the_cooldown_elapses() -> None:
    """After a timeout the next session is withheld for the whole cooldown."""
    server, clock = _cooldown_server(30.0)
    server.start_cooldown()
    session = CloudSession(object(), "BB1234567")
    before = clock.now()
    server.wait_for_cooldown(session)
    assert clock.now() >= before + 30.0
    server.server_close()


def test_consecutive_failures_double_the_cooldown_up_to_the_cap() -> None:
    """Each failed wake-up doubles the pause, so a sleeping camera gets minutes of peace.

    A fixed cooldown would hold every failure back by the same short delay, and a
    camera that stayed undeliverable would be knocked on every half minute, forever.
    The cap keeps a long outage from growing the wait past `MAX_WAKE_COOLDOWN`.
    """
    server, clock = _cooldown_server(30.0)
    durations = []
    for _ in range(6):
        server.start_cooldown()
        durations.append(server._cooldown_until - clock.now())
    assert durations == [30.0, 60.0, 120.0, 240.0, 300.0, 300.0]
    assert server.wake_failures == 6
    assert server.cooldown_remaining == 300.0
    server.server_close()


def test_the_cache_log_names_a_warm_cache_and_a_cold_one(tmp_path, caplog) -> None:
    """A persisted cache makes 'starts cold' false; the startup line has to tell them apart."""
    parameter_cache.clear()
    parameter_cache.use_file(tmp_path / "ezviz_parameter_sets.json")
    with caplog.at_level(logging.INFO):
        proxy_module._log_parameter_cache_state("BB1234567")
        assert "starts cold" in caplog.text

        parameter_cache.remember("BB1234567", "h264", 96, b"\x00\x00\x00\x01\x67")
        caplog.clear()
        proxy_module._log_parameter_cache_state("BB1234567")
        assert "are loaded" in caplog.text
        assert "starts cold" not in caplog.text
    parameter_cache.clear()


def test_no_video_arms_the_cooldown_like_a_camera_timeout() -> None:
    """A camera that never woke holds the next wake-up back the same way."""
    server, _clock = _cooldown_server(30.0)
    assert proxy_module._on_no_video(server, 1) == "no video"
    assert server.wake_failures == 1
    assert server.cooldown_remaining == 30.0
    server.server_close()


def test_a_stream_request_during_the_wake_cooldown_is_refused_with_retry_after() -> None:
    """HTTP-04: the 200 used to go out before the subscribe that waits out the
    cooldown, so a consumer could hold a successful response with not one byte
    of body for the whole cooldown. The refusal names when to come back, and
    the status probe -- which is not a stream request -- keeps answering."""
    server, _clock = _cooldown_server(30.0)
    server.start_cooldown()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/BB1234567.ts")
        response = conn.getresponse()
        assert response.status == 503
        assert response.getheader("Retry-After") == "30"
        response.read()
        conn.close()

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/status")
        assert conn.getresponse().status == 200
        conn.close()
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def test_a_connection_that_never_completes_its_request_head_is_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M-2: the per-read timeout bounds every recv but not the connection, so a
    peer dripping bytes just inside it would park a handler thread forever.
    The watchdog shuts the socket at the absolute deadline whatever the drip
    rate -- here the head simply never completes."""
    monkeypatch.setattr(proxy_module, "REQUEST_HEAD_DEADLINE", 0.3)
    server = ProxyServer(
        ("127.0.0.1", 0),
        client=object(),
        serial="BB1234567",
        path="/BB1234567.ts",
        ffmpeg_path="ffmpeg",
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with socket.create_connection(("127.0.0.1", server.server_address[1]), timeout=5) as conn:
            # A request line and one header, but no terminating blank line.
            conn.sendall(b"GET /BB1234567.ts HTTP/1.1\r\nHost: test\r\n")
            conn.settimeout(5)
            # The watchdog's shutdown ends the blocked read as an EOF, not a
            # timeout: the connection is gone well inside the read timeout.
            assert conn.recv(1024) == b""
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def test_connections_over_the_cap_are_closed_at_accept(server: ProxyServer) -> None:
    """M-2: over the cap the socket is closed in the accept loop, before a
    handler thread exists for it -- the flood spends a syscall per connection
    instead of a thread and a socket each."""
    for _ in range(proxy_module.MAX_CONNECTIONS):
        assert server._connection_slots.acquire(blocking=False)  # noqa: SLF001 - the cap is the test
    refused = socket.socket()
    try:
        server.process_request(refused, ("127.0.0.1", 12345))
        assert refused.fileno() == -1, "the refused socket must be closed"
    finally:
        refused.close()
        for _ in range(proxy_module.MAX_CONNECTIONS):
            server._connection_slots.release()


def test_connection_slots_are_all_returned_after_a_request_completes() -> None:
    """M-2 accounting: every slot taken at accept is released when the
    connection closes -- a leak here would turn the cap into a slow self-DoS."""
    server = ProxyServer(
        ("127.0.0.1", 0),
        client=object(),
        serial="BB1234567",
        path="/BB1234567.ts",
        ffmpeg_path="ffmpeg",
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
        conn.request("GET", "/status")
        conn.getresponse().read()
        conn.close()

        acquired = 0
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and acquired < proxy_module.MAX_CONNECTIONS:
            if server._connection_slots.acquire(blocking=False):  # noqa: SLF001 - the cap is the test
                acquired += 1
            else:
                time.sleep(0.05)
        for _ in range(acquired):
            server._connection_slots.release()
        assert acquired == proxy_module.MAX_CONNECTIONS, "a connection slot leaked"
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def test_no_parameter_sets_arms_the_cooldown_like_a_camera_timeout() -> None:
    """A stream that cannot be opened holds the next wake-up back instead of looping.

    Measured on a CPD5 doorbell (2026-12-31): a session that found no parameter sets
    ended, the consumer reconnected at once, and the bridge ran 219 sessions in 7 h,
    one cloud session and one camera wake-up each, for one served stream.
    """
    server, _clock = _cooldown_server(30.0)
    err = CodecInitializationError("FFmpeg exited with status 234: no parameter sets")

    assert proxy_module._on_cloud_error(server, 1, err) == "no parameter sets"
    assert server.wake_failures == 1
    assert server.cooldown_remaining == 30.0
    server.server_close()


def test_a_plain_cloud_error_does_not_arm_the_cooldown() -> None:
    """The cooldown is for streams that could not be served, not for every cloud hiccup."""
    server, _clock = _cooldown_server(30.0)

    assert proxy_module._on_cloud_error(server, 1, PyEzvizError("HTTP 500")) == "error"
    assert server.wake_failures == 0
    assert server.cooldown_remaining == 0.0
    server.server_close()


def test_first_video_clears_the_failure_count() -> None:
    """A camera that delivers again starts the next failure from the shortest pause."""
    server, clock = _cooldown_server(30.0)
    server.start_cooldown()
    server.start_cooldown()
    assert server.wake_failures == 2
    server._on_session_event("first-video", 0.25)
    assert server.wake_failures == 0
    server.start_cooldown()
    assert server._cooldown_until - clock.now() == 30.0
    server.server_close()


def test_wait_for_cooldown_returns_when_the_consumer_has_gone() -> None:
    """A consumer that leaves during the cooldown must not be made to wait for it."""
    server, clock = _cooldown_server(30.0)
    server.start_cooldown()
    session = CloudSession(object(), "BB1234567")
    session.abort("client gone")
    before = clock.now()
    server.wait_for_cooldown(session)
    assert clock.now() == before  # returned immediately, no sleep
    server.server_close()


DURATION_FLAGS = (
    "--first-video-timeout",
    "--timeout-cooldown",
    "--max-stream-duration",
    "--audio-window",
)


def _duration_args(tmp_path: Path, flag: str, value: str) -> list[str]:
    return [
        "--serial",
        "BB1234567",
        "--port",
        "8558",
        "--token-file",
        str(tmp_path / "ezviz_token.json"),
        "--region",
        "apiieu.ezvizlife.com",
        flag,
        value,
    ]


@pytest.mark.parametrize("flag", DURATION_FLAGS)
@pytest.mark.parametrize("value", ["nan", "inf", "-1", "2s"])
def test_a_duration_the_bridge_cannot_use_is_refused_at_the_command_line(
    tmp_path: Path, flag: str, value: str
) -> None:
    """Every duration option refuses non-finite and negative values.

    `float()` accepts `nan` and `inf`, and every
    comparison against them is false afterwards, so a no-video budget set to `nan` never fires and
    a cooldown set to `inf` never ends.
    """
    with pytest.raises(SystemExit):
        _parse_args(_duration_args(tmp_path, flag, value))


@pytest.mark.parametrize("flag", DURATION_FLAGS)
@pytest.mark.parametrize("value", ["0", "1.5", "0.25"])
def test_a_usable_duration_survives_the_command_line(
    tmp_path: Path, flag: str, value: str
) -> None:
    args = _parse_args(_duration_args(tmp_path, flag, value))

    # `0` is not a mistake at any of the three: it is how each one is disabled.
    assert getattr(args, flag.lstrip("-").replace("-", "_")) == float(value)




# -- stepping aside when the cloud stops accepting the session ---------------------------------
#
# The proxy holds the token and not the password, so once the cloud refuses to renew the
# session, every stream it opens fails the same way until somebody logs in again -- and only
# the supervisor can. Before 0.1.18 the proxy kept serving those failures until the add-on was
# restarted by hand; now it stops, and says why with its exit code.


class _RejectedSession:
    """A session whose stream fails the way an expired login does."""

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        self.metrics = SessionMetrics()
        self.abort_reason: str | None = None

    def abort(self, reason: str) -> None:
        self.abort_reason = self.abort_reason or reason

    def run(self, _output: object) -> None:
        raise EzvizAuthTokenExpired("the refresh session has expired")


def _get(port: int, path: str = "/BB1234567.ts") -> bytes:
    with socket.create_connection(("127.0.0.1", port), timeout=5) as conn:
        conn.sendall(f"GET {path} HTTP/1.1\r\nHost: test\r\n\r\n".encode())
        chunks = []
        while chunk := conn.recv(65536):
            chunks.append(chunk)
        return b"".join(chunks)


def _serve(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[dict, threading.Thread]:
    """Run the proxy's `main` on an ephemeral port; returns its result box and thread."""
    created: list[ProxyServer] = []

    class Recording(ProxyServer):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)
            created.append(self)

    monkeypatch.setattr(proxy_module, "ProxyServer", Recording)
    monkeypatch.setattr(proxy_module, "_load_client", lambda *_args: object())
    # `main` sets logging up with `force=True`, which would take the capture handler with it.
    monkeypatch.setattr(proxy_module, "configure_logging", lambda _level: None)
    result: dict = {}
    argv = _duration_args(tmp_path, "--timeout-cooldown", "0")
    argv[argv.index("--port") + 1] = "0"
    thread = threading.Thread(target=lambda: result.update(code=proxy_module.main(argv)))
    thread.start()
    deadline = time.monotonic() + 2
    while not created and time.monotonic() < deadline:
        time.sleep(0.01)
    if not created:
        pytest.fail("proxy main() did not construct the server within 2s")
    result["server"] = created[0]
    return result, thread


def test_a_rejected_session_stops_the_proxy_with_its_own_exit_code(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(proxy_module, "CloudSession", _RejectedSession)
    result, thread = _serve(monkeypatch, tmp_path)

    _get(result["server"].server_address[1])
    thread.join(timeout=10)

    assert not thread.is_alive(), "the proxy kept serving on a session the cloud refused"
    assert result["code"] == SESSION_REJECTED_EXIT
    messages = [record.getMessage() for record in caplog.records]
    assert any("no longer accepts the session" in line for line in messages)
    assert any("reason='session expired'" in line for line in messages)


def test_a_restart_ends_the_streams_still_running_and_logs_each_close(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    sessions: list[_RejectedSession] = []
    producer_started = threading.Event()
    reject_session = threading.Event()

    def next_session(*args: object, **kwargs: object) -> _RejectedSession:
        class DelayedRejected(_RejectedSession):
            def run(self, _output: object) -> None:
                producer_started.set()
                reject_session.wait(5)
                raise EzvizAuthTokenExpired("the refresh session has expired")

        sessions.append(DelayedRejected(*args, **kwargs))
        return sessions[-1]

    monkeypatch.setattr(proxy_module, "CloudSession", next_session)
    result, thread = _serve(monkeypatch, tmp_path)
    port = result["server"].server_address[1]

    first = threading.Thread(target=_get, args=(port,), daemon=True)
    second = threading.Thread(target=_get, args=(port,), daemon=True)
    first.start()
    assert producer_started.wait(5)
    second.start()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        with result["server"].hub._condition:
            if len(result["server"].hub._subscribers) == 2:
                break
        time.sleep(0.01)
    else:
        reject_session.set()
        pytest.fail("the second HTTP consumer did not join the shared upstream")
    reject_session.set()
    thread.join(timeout=10)
    first.join(timeout=5)
    second.join(timeout=5)

    assert result["code"] == SESSION_REJECTED_EXIT
    assert len(sessions) == 1
    closes = [r.getMessage() for r in caplog.records if "subscription closed" in r.getMessage()]
    assert len(closes) == 2, closes


def test_concurrent_http_consumers_share_one_cloud_session(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sessions: list[object] = []

    class StreamingSession:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            self.metrics = SessionMetrics()
            self.abort_reason: str | None = None
            self.stopped = threading.Event()
            sessions.append(self)

        def abort(self, reason: str) -> None:
            self.abort_reason = self.abort_reason or reason
            self.stopped.set()

        def run(self, output: object) -> None:
            self.stopped.wait(PEER_POLL_INTERVAL * 1.5)
            while not self.stopped.is_set():
                output.write(b"x" * 188)  # type: ignore[attr-defined]
                self.metrics.video_packets += 1
                self.stopped.wait(0.01)

    monkeypatch.setattr(proxy_module, "CloudSession", StreamingSession)
    result, thread = _serve(monkeypatch, tmp_path)
    port = result["server"].server_address[1]
    first = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    second = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    first.request("GET", "/BB1234567.ts")
    first_response = first.getresponse()
    assert first_response.status == 200
    assert len(first_response.read(188)) == 188

    second.request("GET", "/BB1234567.ts")
    second_response = second.getresponse()
    assert second_response.status == 200
    assert len(second_response.read(188)) == 188
    assert len(sessions) == 1

    first.close()
    first_response.close()
    time.sleep(PEER_POLL_INTERVAL * 2)
    assert sessions[0].abort_reason is None  # type: ignore[attr-defined]
    assert len(second_response.read(188)) == 188

    second.close()
    second_response.close()
    assert sessions[0].stopped.wait(2)  # type: ignore[attr-defined]
    result["server"].shutdown()
    thread.join(timeout=5)
    assert not thread.is_alive()


def test_an_ordinary_cloud_error_does_not_stop_the_proxy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class Failing(_RejectedSession):
        def run(self, _output: object) -> None:
            raise PyEzvizError("Could not find VTM server for resource 1")

    monkeypatch.setattr(proxy_module, "CloudSession", Failing)
    result, thread = _serve(monkeypatch, tmp_path)
    server = result["server"]

    _get(server.server_address[1])
    thread.join(timeout=1)

    try:
        assert thread.is_alive(), "a cloud error that says nothing about the session stopped it"
        assert not server.restart_requested
    finally:
        server.shutdown()
        thread.join(timeout=5)
    assert result["code"] == 0


def test_a_restart_is_requested_once_however_many_streams_ask(server: ProxyServer) -> None:
    calls = []
    server.shutdown = lambda: calls.append(1)  # type: ignore[method-assign]

    for _ in range(5):
        server.request_restart()
    for _ in range(50):
        if calls:
            break
        time.sleep(0.01)

    assert server.restart_requested
    assert calls == [1]


def test_version_flag_prints_the_installed_version_and_exits(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    with pytest.raises(SystemExit) as exc:
        _parse_args(_duration_args(tmp_path, "--timeout-cooldown", "0") + ["--version"])

    assert exc.value.code == 0
    assert capsys.readouterr().out.strip().endswith(__version__)


def test_status_endpoint_reports_the_camera_state(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`/status` answers who is watching and for how long, without touching the stream path."""
    result, thread = _serve(monkeypatch, tmp_path)
    server = result["server"]
    port = server.server_address[1]
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/status")
        response = conn.getresponse()
        body = response.read()
        # A trailing slash is the same endpoint, not a 404 with a misleading message.
        conn.request("GET", "/status/")
        response2 = conn.getresponse()
        body2 = response2.read()
        conn.close()

        assert response.status == 200
        assert response.getheader("Content-Type") == "application/json"
        assert response2.status == 200
        payload = json.loads(body)
        payload2 = json.loads(body2)
        assert payload["uptime_seconds"] >= 0
        # uptime moves between the two requests; everything else must be identical.
        del payload["uptime_seconds"]
        del payload2["uptime_seconds"]
        assert payload2 == payload
        assert payload["serial"] == "BB1234567"
        assert payload["active_connections"] == 0
        assert payload["open_sessions"] == 0
        assert payload["sessions_opened"] == 0
        assert payload["wake_failures"] == 0
        assert payload["cooldown_remaining"] == 0.0
    finally:
        server.shutdown()
        thread.join(timeout=5)
    assert not thread.is_alive()


def test_status_path_is_reserved_and_refused_as_a_stream_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """--path /status would shadow the status endpoint; refuse it at start-up."""
    monkeypatch.setattr(proxy_module, "_load_client", lambda *_args: object())
    monkeypatch.setattr(proxy_module, "configure_logging", lambda _level: None)
    argv = _duration_args(tmp_path, "--timeout-cooldown", "0")
    argv[argv.index("--port") + 1] = "0"
    argv += ["--path", "/status"]

    assert proxy_module.main(argv) == 1


def test_status_requests_are_logged_like_stream_connections(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A probe of /status must leave a trace, not silently answer."""
    caplog.set_level(logging.INFO)
    result, thread = _serve(monkeypatch, tmp_path)
    server = result["server"]
    try:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
        conn.request("GET", "/status")
        conn.getresponse().read()
        conn.close()
    finally:
        server.shutdown()
        thread.join(timeout=5)

    assert any(
        "status from=" in record.getMessage() and "conn=" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.parametrize(
    ("base", "failures", "expected"),
    [
        (30.0, 1, 30.0),
        (30.0, 5, 300.0),
        (30.0, 2000, 300.0),  # far past the clamp: the arithmetic must not overflow
        (600.0, 1, 600.0),  # a configured base above the cap is honoured, never shortened
        (600.0, 9, 600.0),
    ],
)
def test_the_cooldown_duration_doubles_and_caps_honestly(
    base: float, failures: int, expected: float
) -> None:
    """One computation, three properties: doubling, a cap that never shortens the
    configured base, and an exponent that cannot overflow however long the outage."""
    assert proxy_module._cooldown_duration(base, failures) == expected


# -- adversarial round 0.3.5: the HTTP surface -------------------------------------------------


def test_a_silent_connection_is_not_parked_forever(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A client that connects and sends nothing must lose its handler thread.

    Without a read timeout the handler blocks in `readline` forever -- a parked
    thread and socket per connection, invisible in the connection log because
    `do_GET` never ran. On a mapped port that is an unauthenticated exhaustion
    vector the log cannot even see.
    """
    # The production default, not something the test installs: without it the
    # socket never times out and the handler thread is parked for its life.
    assert proxy_module._ProxyHandler.timeout is not None
    monkeypatch.setattr(proxy_module._ProxyHandler, "timeout", 0.5)
    result, thread = _serve(monkeypatch, tmp_path)
    try:
        port = result["server"].server_address[1]
        with socket.create_connection(("127.0.0.1", port), timeout=5) as conn:
            conn.settimeout(5)
            # The server hangs up on a client that never sent a request line.
            assert conn.recv(4096) == b""
    finally:
        result["server"].shutdown()
        thread.join(timeout=5)


def test_the_sigterm_handler_stops_serving(server: ProxyServer) -> None:
    """SIGTERM must reach the drain path, not kill the process where it stands.

    The handler's action is the same one `request_restart` takes: `shutdown()`
    from a thread of its own, because a signal handler runs on the main thread
    inside `serve_forever` and a blocking call there would never return.
    """
    serving = threading.Thread(target=server.serve_forever, daemon=True)
    serving.start()
    assert serving.is_alive()

    proxy_module._stop_serving(server)

    serving.join(timeout=5)
    assert not serving.is_alive(), "the SIGTERM action must end serve_forever"


def test_client_headers_are_redacted_sanitized_and_limited(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The log is the artifact users paste: nothing a client sends may forge or leak it.

    A folded (obs-fold) header value survives parsing with its CRLF embedded, so a
    client can inject fake log lines through the User-Agent -- and a credential in
    a custom header was printed verbatim at debug. Values are flattened to one line,
    and only a known-safe few are logged by value at all.
    """
    caplog.set_level(logging.DEBUG)

    class Streaming:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            self.metrics = SessionMetrics()
            self.abort_reason: str | None = None
            self.stopped = threading.Event()

        def abort(self, reason: str) -> None:
            self.abort_reason = self.abort_reason or reason
            self.stopped.set()

        def run(self, output: object) -> None:
            self.stopped.wait(5)

    monkeypatch.setattr(proxy_module, "CloudSession", Streaming)
    result, thread = _serve(monkeypatch, tmp_path)
    try:
        port = result["server"].server_address[1]
        with socket.create_connection(("127.0.0.1", port), timeout=5) as conn:
            conn.sendall(

                    b"GET /BB1234567.ts HTTP/1.1\r\n"
                    b"Host: test\r\n"
                    b"User-Agent: probe\r\n 2026-01-01 [ERROR] forged event\r\n"
                    b"X-Api-Key: broker-secret\r\n"
                    b"\r\n"

            )
            conn.settimeout(2)
            conn.recv(4096)
    finally:
        result["server"].shutdown()
        thread.join(timeout=5)

    messages = [record.getMessage() for record in caplog.records]
    assert not any("broker-secret" in message for message in messages), (
        "a custom header's value must never reach the log"
    )
    assert not any("\n" in message or "\r" in message for message in messages), (
        "a folded header must not inject log lines"
    )
    lowered = [message.lower() for message in messages]
    redacted = [message for message in lowered if "x-api-key" in message]
    assert redacted and "<redacted>" in redacted[0]
    shown = [message for message in lowered if "user-agent" in message]
    assert shown and "probe 2026-01-01" in shown[0], (
        "a folded User-Agent is flattened, not hidden: it still names the client"
    )


def test_a_late_subscriber_is_refused_once_the_drain_begins(server: ProxyServer) -> None:
    """A consumer that arrives during the drain must not open a session nothing will end.

    The drain aborts the sessions it can see; a handler that subscribes after it
    runs would create a producer no later step ever aborts -- a camera wake-up
    attempt during a shutdown, killed mid-flight with no close line.
    """
    server.begin_drain()
    serving = threading.Thread(target=server.serve_forever, daemon=True)
    serving.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
        conn.request("GET", "/BB1234567.ts")
        response = conn.getresponse()
        assert response.status == 503
        response.read()
        conn.close()
    finally:
        server.shutdown()
        serving.join(timeout=5)


def test_the_stop_path_arms_the_drain_gate_itself(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`main`'s own stop path has to arm the gate the late-subscriber refusal reads.

    The gate exists in two pieces -- the flag, and the call that sets it -- and
    the call lived only in a test until round 3 caught that: `main` never armed
    it, and the refusal was dead code on the real path.
    """
    result, thread = _serve(monkeypatch, tmp_path)
    server = result["server"]

    server.shutdown()
    thread.join(timeout=10)

    assert not thread.is_alive()
    assert server.draining, "the stop path must arm the drain gate itself"


def test_a_lan_preferred_camera_gets_a_lan_session_wrapping_the_cloud_one() -> None:
    """`prefer_lan` swaps which session the hub opens, not how the hub runs it.

    The LAN session owns a cloud session of its own -- the fallback it serves when
    the camera's LAN stream is unreachable -- so the hub never learns the
    difference: one session object either way.
    """
    server = ProxyServer(
        ("127.0.0.1", 0),
        client=object(),
        serial="BB1234567",
        path="/BB1234567.ts",
        ffmpeg_path="ffmpeg",
        prefer_lan=True,
    )
    try:
        session = server._make_session(1)
        assert isinstance(session, LanSession)
        assert session._serial == "BB1234567"
        assert session._cloud._serial == "BB1234567"
    finally:
        server.server_close()


def test_a_camera_without_the_lan_preference_gets_the_cloud_session(
    server: ProxyServer,
) -> None:
    session = server._make_session(1)
    assert type(session) is CloudSession


def _proxy_args(tmp_path: Path) -> list[str]:
    """The minimum command line `_parse_args` accepts, in the shape `main` builds it."""
    return [
        "--serial",
        "BB1234567",
        "--port",
        "8558",
        "--token-file",
        str(tmp_path / "ezviz_token.json"),
        "--region",
        "apiieu.ezvizlife.com",
    ]


def test_the_lan_preference_is_a_command_line_flag(tmp_path: Path) -> None:
    args = _parse_args(_proxy_args(tmp_path) + ["--prefer-lan"])
    assert args.prefer_lan is True

    args = _parse_args(_proxy_args(tmp_path))
    assert args.prefer_lan is False


def test_the_reboot_endpoint_asks_the_camera_to_restart(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """`POST /reboot` is the one deliberate mutation on the stream's own port.

    The reboot a dry camera may need -- the cloud accepts the request, the
    camera restarts, and the next LAN attempt meets it in the state where its
    first command-port login has been observed to reach the encoder. The endpoint
    requires the shared secret the reboot_token option configures, sent as the
    X-Reboot-Token header.
    """
    caplog.set_level(logging.INFO)
    requested: list[str] = []

    class RebootClient:
        def reboot_camera(self, serial: str, **_kwargs: object) -> bool:
            requested.append(serial)
            return True

    result, thread = _serve(monkeypatch, tmp_path)
    server = result["server"]
    server.client = RebootClient()  # type: ignore[assignment]
    server.reboot_token = REBOOT_TOKEN
    try:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
        conn.request("POST", "/reboot", headers=_REBOOT_HEADERS)
        response = conn.getresponse()
        body = response.read()
    finally:
        server.shutdown()
        thread.join(timeout=5)
    assert not thread.is_alive()

    assert response.status == 200
    assert requested == ["BB1234567"]
    assert json.loads(body)["reboot"] is True
    assert "reboot requested" in caplog.text


def test_a_camera_that_refuses_the_reboot_gets_a_502(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)

    class RefusingClient:
        def reboot_camera(self, serial: str, **_kwargs: object) -> bool:
            raise PyEzvizError("the cloud refused the reboot request")

    result, thread = _serve(monkeypatch, tmp_path)
    server = result["server"]
    server.client = RefusingClient()  # type: ignore[assignment]
    server.reboot_token = REBOOT_TOKEN
    try:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
        conn.request("POST", "/reboot", headers=_REBOOT_HEADERS)
        response = conn.getresponse()
        response.read()
    finally:
        server.shutdown()
        thread.join(timeout=5)
    assert not thread.is_alive()

    assert response.status == 502
    assert "did not accept the reboot" in caplog.text


def test_a_post_anywhere_else_is_not_found(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    result, thread = _serve(monkeypatch, tmp_path)
    server = result["server"]
    try:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
        conn.request("POST", "/status")
        response = conn.getresponse()
        response.read()
    finally:
        server.shutdown()
        thread.join(timeout=5)
    assert not thread.is_alive()

    assert response.status == 404


def test_the_reboot_endpoint_can_target_one_of_the_kits_own_serials(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A doorbell kit is named by the account as one hyphenated pair; the camera
    and the chime answer the cloud by their own halves. A reboot for the pair
    that the cloud acknowledges without moving the device is the known failure,
    so the endpoint lets the caller ask for the camera's own serial."""
    requested: list[str] = []

    class RebootClient:
        def reboot_camera(self, serial: str, **_kwargs: object) -> bool:
            requested.append(serial)
            return True

    result, thread = _serve(monkeypatch, tmp_path)
    server = result["server"]
    server.serial = "BK2099082-BK2096757"
    server.client = RebootClient()  # type: ignore[assignment]
    server.reboot_token = REBOOT_TOKEN
    try:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
        conn.request("POST", "/reboot?serial=BK2099082", headers=_REBOOT_HEADERS)
        response = conn.getresponse()
        response.read()
    finally:
        server.shutdown()
        thread.join(timeout=5)
    assert not thread.is_alive()

    assert response.status == 200
    assert requested == ["BK2099082"]


def test_the_reboot_endpoint_refuses_a_serial_this_camera_does_not_own(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    requested: list[str] = []

    class RebootClient:
        def reboot_camera(self, serial: str, **_kwargs: object) -> bool:
            requested.append(serial)
            return True

    result, thread = _serve(monkeypatch, tmp_path)
    server = result["server"]
    server.client = RebootClient()  # type: ignore[assignment]
    server.reboot_token = REBOOT_TOKEN
    try:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
        conn.request("POST", "/reboot?serial=DD0000000", headers=_REBOOT_HEADERS)
        response = conn.getresponse()
        response.read()
    finally:
        server.shutdown()
        thread.join(timeout=5)
    assert not thread.is_alive()

    assert response.status == 404
    assert requested == []


def test_the_reboot_endpoint_refuses_every_request_without_a_configured_token(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """No reboot_token option: the endpoint refuses, and the log names the option.

    The stream on the port is unauthenticated by design, but a reboot mutates a
    physical device, and a header-less POST needs no CORS preflight -- so the
    default must be refused, not open.
    """
    caplog.set_level(logging.INFO)
    result, thread = _serve(monkeypatch, tmp_path)
    server = result["server"]
    try:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
        conn.request("POST", "/reboot")
        response = conn.getresponse()
        response.read()
    finally:
        server.shutdown()
        thread.join(timeout=5)
    assert not thread.is_alive()

    assert response.status == 403
    assert "reboot_token" in caplog.text


def test_the_reboot_endpoint_refuses_a_wrong_token_without_logging_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A wrong guess is refused, and the guessed value never reaches the log."""
    caplog.set_level(logging.INFO)
    result, thread = _serve(monkeypatch, tmp_path)
    server = result["server"]
    server.reboot_token = REBOOT_TOKEN
    try:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
        conn.request("POST", "/reboot", headers={"X-Reboot-Token": "wrong-guess"})
        response = conn.getresponse()
        response.read()
    finally:
        server.shutdown()
        thread.join(timeout=5)
    assert not thread.is_alive()

    assert response.status == 403
    assert "wrong-guess" not in caplog.text


def test_the_status_answer_closes_the_connection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The response is EOF-delimited (no length, no chunked), so the socket must close.

    Sending the header "Connection: close" alone does not close anything -- the
    stdlib derives close_connection from the request, never the response -- and
    without an explicit close the handler would park in readline() until the
    30 s request timeout. Reading to EOF within 3 s pins the real behavior.
    """
    result, thread = _serve(monkeypatch, tmp_path)
    server = result["server"]
    try:
        with socket.create_connection(("127.0.0.1", server.server_address[1]), timeout=5) as sock:
            sock.settimeout(3)
            sock.sendall(b"GET /status HTTP/1.1\r\nHost: localhost\r\n\r\n")
            received = b""
            while True:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                received += chunk
    finally:
        server.shutdown()
        thread.join(timeout=5)
    assert not thread.is_alive()

    assert received.startswith(b"HTTP/1.1 200")


def test_a_post_body_is_drained_and_never_parsed_as_a_request(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A body the endpoint never looks at must not become the next request line."""
    caplog.set_level(logging.DEBUG)
    result, thread = _serve(monkeypatch, tmp_path)
    server = result["server"]

    class RebootClient:
        def reboot_camera(self, serial: str, **_kwargs: object) -> bool:
            return True

    server.client = RebootClient()  # type: ignore[assignment]
    server.reboot_token = REBOOT_TOKEN
    try:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
        conn.request("POST", "/reboot", body=b"GET /status HTTP/1.1\r\n", headers=_REBOOT_HEADERS)
        response = conn.getresponse()
        response.read()
    finally:
        server.shutdown()
        thread.join(timeout=5)
    assert not thread.is_alive()

    assert response.status == 200
    assert "Bad request syntax" not in caplog.text
