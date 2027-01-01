from __future__ import annotations

import logging
import threading
import time
from types import SimpleNamespace

import pytest

from ezviz_stream_bridge import hub as hub_module
from ezviz_stream_bridge.hub import StreamHub, Subscription


class _FakeSession:
    def __init__(self, *_args: object) -> None:
        self.abort_reason: str | None = None
        self.metrics = SimpleNamespace(video_packets=0)
        self.stopped = threading.Event()
        self.finished = threading.Event()

    def abort(self, reason: str) -> None:
        self.abort_reason = self.abort_reason or reason
        self.stopped.set()

    def run(self, output: object) -> None:
        while not self.stopped.is_set():
            output.write(b"transport-stream-chunk")  # type: ignore[attr-defined]
            self.metrics.video_packets += 1
            self.stopped.wait(0.005)
        self.finished.set()


def _hub(
    *, max_duration: float = 0, before_start: object = None
) -> tuple[StreamHub, list[_FakeSession]]:
    sessions: list[_FakeSession] = []

    def make_session(_connection_id: int) -> _FakeSession:
        session = _FakeSession()
        sessions.append(session)
        return session

    return (
        StreamHub(
            make_session=make_session,  # type: ignore[arg-type]
            before_start=before_start or (lambda _session: None),  # type: ignore[arg-type]
            on_track=lambda _session: None,
            on_untrack=lambda _session: None,
            on_camera_timeout=lambda _conn_id, _err: "camera timeout",
            on_cloud_error=lambda _conn_id, _err: "error",
            on_permanent_error=lambda _conn_id, _err: "error",
            on_no_video=lambda _conn_id: "no video",
            max_duration=max_duration,
        ),
        sessions,
    )


def _wait_for_data(subscription: Subscription) -> bytes:
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        chunk = subscription.read(timeout=0.05)
        if chunk:
            return chunk
    raise AssertionError("the shared producer did not publish data")


def test_concurrent_consumers_share_one_upstream_and_late_join_gets_replay() -> None:
    hub, sessions = _hub()
    first = hub.subscribe(1)
    first_chunk = _wait_for_data(first)
    second = hub.subscribe(2)

    try:
        assert sessions == [first.session]
        replayed = second.read(timeout=0.1)
        assert replayed is not None
        assert first_chunk in replayed

        hub.unsubscribe(first)
        assert first.session.abort_reason is None
        assert _wait_for_data(second)
    finally:
        hub.unsubscribe(second)

    assert first.session.finished.wait(2)
    assert first.session.abort_reason == "client gone"


def test_last_consumer_leaving_aborts_upstream_and_next_join_starts_a_new_one() -> None:
    hub, sessions = _hub()
    first = hub.subscribe(1)
    _wait_for_data(first)
    hub.unsubscribe(first)
    assert first.session.finished.wait(2)

    second = hub.subscribe(2)
    try:
        assert len(sessions) == 2
        assert second.session is not first.session
    finally:
        hub.unsubscribe(second)
    assert second.session.finished.wait(2)


def test_a_new_consumer_waits_out_an_aborted_session_instead_of_joining_it() -> None:
    """An aborted session with a consumer still on it is dying, not joinable.

    Joining it would hand the newcomer a replay tail and then an immediate end; waiting
    for the producer to clear starts a fresh session instead.
    """
    hub, sessions = _hub()
    first = hub.subscribe(1)
    _wait_for_data(first)
    first.session.abort("client gone")

    second = hub.subscribe(2)
    try:
        assert len(sessions) == 2
        assert second.session is not first.session
    finally:
        hub.unsubscribe(second)
        hub.unsubscribe(first)


def test_a_stuck_producer_is_called_out_and_the_wait_falls_back_to_joining(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """If a producer ever stops honoring abort, subscribers must not wait forever silently.

    Past the warn threshold the subscribe gives up waiting and joins the aborted session
    (the old behavior) with a warning in the log, instead of wedging every later consumer.
    """
    monkeypatch.setattr(hub_module, "_SUBSCRIBE_WAIT_POLL", 0.01)
    monkeypatch.setattr(hub_module, "_SUBSCRIBE_WAIT_WARN", 0.05)
    release = threading.Event()
    hub, sessions = _hub(before_start=lambda _session: release.wait(10))

    first = hub.subscribe(1)
    first.session.abort("client gone")
    with caplog.at_level(logging.WARNING):
        second = hub.subscribe(2)

    try:
        assert second.session is first.session
        assert len(sessions) == 1
        assert any("aborted but its producer" in record.getMessage() for record in caplog.records)
    finally:
        release.set()
        hub.unsubscribe(second)
        hub.unsubscribe(first)
    # run() is never reached while before_start blocks, so wait on the producer clearing.
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        with hub._condition:
            if hub._producer is None:
                break
        time.sleep(0.01)
    else:
        raise AssertionError("the stuck producer never cleared after being released")


def test_max_stream_duration_closes_every_consumer_and_is_measured_from_start() -> None:
    hub, _sessions = _hub(max_duration=0.05)
    subscription = hub.subscribe(1)
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        chunk = subscription.read(timeout=0.05)
        if chunk is None:
            break
    assert subscription.reason == "max duration"


def test_slow_consumer_is_closed_when_its_bounded_buffer_fills() -> None:
    session = _FakeSession()
    subscription = Subscription(session)  # type: ignore[arg-type]

    assert not subscription._push(b"x" * (1024 * 1024 + 1))
    assert subscription.read(timeout=0) is None
    assert subscription.reason == "slow consumer"


def test_a_temporary_gap_in_output_is_not_treated_as_end_of_stream() -> None:
    subscription = Subscription(_FakeSession())  # type: ignore[arg-type]

    assert subscription.read(timeout=0) == b""
    assert subscription.reason is None
    subscription._finish("finished")
    assert subscription.read(timeout=0) is None


def test_a_session_that_never_saw_video_hands_the_cooldown_its_reason() -> None:
    """A camera that stayed silent for its whole budget is the cooldown's business.

    The session ends itself with `no video`; the hub owes that outcome the same
    callback a mid-stream camera timeout gets, or the consumer's reconnect loop
    would knock on the sleeping camera again with no pause in between.
    """
    calls: list[int] = []

    def make_session(_connection_id: int) -> _FakeSession:
        session = _FakeSession()

        def run(_output: object) -> None:
            session.abort("no video")
            session.finished.set()

        session.run = run  # type: ignore[method-assign]
        return session

    hub = StreamHub(
        make_session=make_session,  # type: ignore[arg-type]
        before_start=lambda _session: None,
        on_track=lambda _session: None,
        on_untrack=lambda _session: None,
        on_camera_timeout=lambda _conn_id, _err: "camera timeout",
        on_cloud_error=lambda _conn_id, _err: "error",
        on_permanent_error=lambda _conn_id, _err: "error",
        on_no_video=lambda conn_id: calls.append(conn_id) or "no video",
        max_duration=0,
    )
    subscription = hub.subscribe(1)
    try:
        deadline = time.monotonic() + 2
        while not calls and time.monotonic() < deadline:
            time.sleep(0.01)
        assert calls == [1], "the no-video session never reached the cooldown callback"
    finally:
        hub.unsubscribe(subscription)


def test_an_unsubscribed_consumers_read_ends_instead_of_spinning() -> None:
    """`unsubscribe` is the path every consumer disconnect takes -- the peer
    closing its HTTP connection, the normal go2rtc/Frigate reconnect cycle. The
    subscription it discards must be finished: the handler thread serves the
    consumer from `read()`, and a discarded-but-unfinished subscription makes
    every read time out as an empty chunk forever -- one leaked thread and one
    leaked socket per disconnect, plus a `/status` count that never comes down."""
    hub, sessions = _hub()
    subscription = hub.subscribe(1)
    _wait_for_data(subscription)

    hub.unsubscribe(subscription)

    # The handler's loop ends: read() reports the end instead of an endless
    # run of empty timeouts.
    deadline = time.monotonic() + 2
    result: bytes | None = b""
    while result == b"" and time.monotonic() < deadline:
        result = subscription.read(timeout=0.05)
    assert result is None
    assert subscription.reason == "client gone"


def test_a_camera_side_ending_is_a_camera_timeout_whatever_the_wire_looked_like() -> None:
    """Regression: a clean EOF and a TCP reset were once classified as errors.

    Both mean the camera ended the stream -- going back to sleep, or dropping the
    connection -- and the reconnect that follows has to be held back, or it knocks
    on a sleeping battery camera with no pause. A cloud error is a different
    outcome with a different answer, and neither of these is one.
    """

    def route_of(ending: BaseException) -> tuple[str | None, list[str]]:
        routes: list[str] = []

        def make_session(_connection_id: int) -> _FakeSession:
            session = _FakeSession()

            def run(_output: object) -> None:
                raise ending

            session.run = run  # type: ignore[method-assign]
            return session

        hub = StreamHub(
            make_session=make_session,  # type: ignore[arg-type]
            before_start=lambda _session: None,  # type: ignore[arg-type]
            on_track=lambda _session: None,
            on_untrack=lambda _session: None,
            on_camera_timeout=lambda _conn_id, _err: routes.append("camera timeout")
            or "camera timeout",
            on_cloud_error=lambda _conn_id, _err: routes.append("cloud error") or "error",
            on_permanent_error=lambda _conn_id, _err: routes.append("permanent") or "error",
            on_no_video=lambda _conn_id: "no video",
            max_duration=0,
        )
        subscription = hub.subscribe(1)
        deadline = time.monotonic() + 2
        while subscription.reason is None and time.monotonic() < deadline:
            time.sleep(0.01)
        return subscription.reason, routes

    from pyezvizapi.streaming.cloud.protocol import VtmStreamEOF  # noqa: PLC0415

    for ending in (
        VtmStreamEOF("Peer closed at a complete packet boundary."),
        ConnectionResetError("connection reset by peer"),
    ):
        reason, routes = route_of(ending)

        assert reason == "camera timeout", ending
        assert routes == ["camera timeout"], ending


def test_the_track_callback_runs_outside_the_hub_condition() -> None:
    """The lifecycle callbacks take the proxy's active-session lock, so invoking
    them under the hub condition ordered the two locks -- and the first path
    through the proxy lock back into the hub would deadlock. A callback that
    re-enters the hub pins the order: publish() takes the condition, which is
    not reentrant, so a callback run under it would hang. The guarded thread
    turns that hang into a failure instead of a wedged test."""
    hub, _sessions = _hub()
    hub._on_track = lambda _session: hub.publish(b"tracked")  # noqa: SLF001 - the ordering pin

    subscribed: list[Subscription] = []

    def subscribe() -> None:
        subscribed.append(hub.subscribe(1))

    subscriber = threading.Thread(target=subscribe, daemon=True)
    subscriber.start()
    subscriber.join(2)
    assert not subscriber.is_alive(), "subscribe() deadlocked inside a lifecycle callback"
    assert subscribed, "subscribe() never returned"
    subscription = subscribed[0]
    try:
        # The callback's publish completed before the producer even started, so
        # it is the subscription's very first chunk.
        assert _wait_for_data(subscription) == b"tracked"
    finally:
        hub.unsubscribe(subscription)


def test_a_producer_that_cannot_start_rolls_back_and_untracks_outside_the_condition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The failed-start path rolls the hub's state back under the condition and
    calls the untrack callback outside it, the same lock order the track
    callback lives by -- or a callback that re-enters the hub there would hang
    the subscribing thread with the condition held."""
    calls: list[str] = []
    hub, sessions = _hub()
    hub._on_track = lambda _session: calls.append("track")  # noqa: SLF001 - the ordering pin
    hub._on_untrack = lambda _session: (  # noqa: SLF001 - the ordering pin
        calls.append("untrack"),
        hub.publish(b"untracked"),
    )

    class _UnstartableThread(threading.Thread):
        def start(self) -> None:
            raise RuntimeError("can't start new thread")

    raised: list[RuntimeError] = []

    def subscribe() -> None:
        try:
            hub.subscribe(1)
        except RuntimeError as err:
            raised.append(err)

    # Built before the patch: the guard thread itself has to start normally.
    subscriber = threading.Thread(target=subscribe, daemon=True)
    monkeypatch.setattr(hub_module.threading, "Thread", _UnstartableThread)
    subscriber.start()
    subscriber.join(2)
    assert not subscriber.is_alive(), "subscribe() deadlocked inside a lifecycle callback"
    assert len(raised) == 1
    assert calls == ["track", "untrack"], "the session was not tracked and untracked once each"
    # The state was rolled back: the next consumer can start a fresh session.
    with hub._condition:  # noqa: SLF001 - reading the state the rollback reset
        assert hub._producer is None
        assert hub._session is None
        assert not hub._subscribers
    assert sessions[0].abort_reason == "error"
