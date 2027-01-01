"""The LAN session: one camera's own stream, opened on its own network.

The LAN path exists for the cameras whose cloud stream never repeats its parameter
sets in-band: the camera's own SDK stream starts with a keyframe, so a consumer
that opens one is served from the first frame instead of waiting for a keyframe
the cloud relay may never carry. Everything here is fake-injected: the transport
is `pyezvizapi`'s, and the tests drive the session the way the hub does.
"""

from __future__ import annotations

import logging
import threading
import time
from types import SimpleNamespace

import pytest
from pyezvizapi.exceptions import EzvizApiError, EzvizNoMediaError, PyEzvizError

from ezviz_stream_bridge.lan import DEFAULT_LAN_BUDGET, LAN_PHASE_BUDGET, LanSession


class _FakeLiveStream:
    """Stands in for `LiveMpegtsStream`: chunks, then EOF, an error, or a stall."""

    def __init__(self, chunks: list[bytes], then: Exception | None = None) -> None:
        self._chunks = list(chunks)
        self._then = then
        self.closed = False

    def read(self, size: int = 65536) -> bytes:
        if self._chunks:
            return self._chunks.pop(0)
        if self._then is not None:
            raise self._then
        return b""

    def close(self) -> None:
        self.closed = True


class _FakeCloud:
    """Stands in for the fallback `CloudSession` the proxy hands the LAN session."""

    def __init__(self) -> None:
        self.abort_reason: str | None = None
        self.ran = threading.Event()
        self.output: object = None
        self.metrics = SimpleNamespace(video_packets=42, bytes_out=0)

    def abort(self, reason: str) -> None:
        self.abort_reason = self.abort_reason or reason

    def run(self, output: object) -> None:
        self.output = output
        self.ran.set()


class _Sink:
    """Stands in for the hub's fan-out output."""

    def __init__(self) -> None:
        self.chunks: list[bytes] = []

    def write(self, chunk: bytes) -> int:
        self.chunks.append(chunk)
        return len(chunk)

    def flush(self) -> None:
        return


def _session(
    fake_stream_factory, cloud: _FakeCloud | None = None, *, budget: float = 25.0
) -> LanSession:
    events: list[tuple[str, float]] = []

    def on_event(event: str, elapsed: float) -> None:
        events.append((event, elapsed))

    return LanSession(
        client=object(),
        serial="BK2099082-BK2096757",
        cloud=cloud or _FakeCloud(),  # type: ignore[arg-type]
        ffmpeg_path="ffmpeg",
        first_video_timeout=budget,
        connection_id=1,
        on_event=on_event,
        open_live=fake_stream_factory,
    )


def _factory(stream: _FakeLiveStream):
    return lambda *args, **kwargs: (stream, SimpleNamespace(capture_result={"packets_yielded": 3}))


def test_the_cameras_own_stream_is_served_chunk_by_chunk(caplog) -> None:
    stream = _FakeLiveStream(chunks=[b"one", b"two", b"three"])
    cloud = _FakeCloud()
    session = _session(_factory(stream), cloud)
    sink = _Sink()

    session.run(sink)

    assert sink.chunks == [b"one", b"two", b"three"]
    assert session.metrics.bytes_out == 11
    # The camera-side packet count, from the source's own accounting, not a byte count.
    assert session.metrics.video_packets == 3
    assert stream.closed
    # The cloud session was never started, and never aborted.
    assert not cloud.ran.is_set()
    assert cloud.abort_reason is None


def test_the_first_chunk_is_the_first_video_event(caplog) -> None:
    stream = _FakeLiveStream(chunks=[b"one"])
    events: list[tuple[str, float]] = []

    def on_event(event: str, elapsed: float) -> None:
        events.append((event, elapsed))

    session = LanSession(
        client=object(),
        serial="BK2099082-BK2096757",
        cloud=_FakeCloud(),  # type: ignore[arg-type]
        ffmpeg_path="ffmpeg",
        first_video_timeout=25.0,
        connection_id=1,
        on_event=on_event,
        open_live=_factory(stream),
    )
    session.run(_Sink())

    assert [event for event, _ in events] == ["first-video"]


def test_an_unreachable_lan_stream_falls_back_to_the_cloud_session(caplog) -> None:
    def refusing_factory(*args, **kwargs):
        raise PyEzvizError("No local endpoint is available for automatic playback")

    cloud = _FakeCloud()
    session = _session(refusing_factory, cloud)
    sink = _Sink()

    with caplog.at_level(logging.WARNING):
        session.run(sink)

    assert cloud.ran.is_set()
    assert cloud.output is sink
    assert "the camera's LAN stream" in caplog.text
    assert "cloud" in caplog.text


def test_a_deadline_before_the_first_chunk_falls_back_to_the_cloud_session() -> None:
    stream = _FakeLiveStream(chunks=[], then=EzvizNoMediaError("no output before deadline"))
    cloud = _FakeCloud()
    session = _session(_factory(stream), cloud)
    sink = _Sink()

    session.run(sink)

    assert cloud.ran.is_set()
    assert sink.chunks == []


def test_a_mid_stream_failure_is_not_replaced_by_the_cloud_session() -> None:
    stream = _FakeLiveStream(chunks=[b"one"], then=ConnectionResetError("camera dropped"))
    cloud = _FakeCloud()
    session = _session(_factory(stream), cloud)

    with pytest.raises(ConnectionResetError):
        session.run(_Sink())

    assert not cloud.ran.is_set()


def test_abort_ends_the_session_and_closes_the_lan_stream() -> None:
    read_started = threading.Event()

    class _StalledStream(_FakeLiveStream):
        def read(self, size: int = 65536) -> bytes:
            read_started.set()
            deadline = time.monotonic() + 2
            while not self.closed and time.monotonic() < deadline:
                time.sleep(0.005)
            return b""

    stream = _StalledStream(chunks=[])
    session = _session(_factory(stream))
    finished = threading.Event()

    def _run() -> None:
        session.run(_Sink())
        finished.set()

    runner = threading.Thread(target=_run, daemon=True)
    runner.start()
    assert read_started.wait(2)
    session.abort("client gone")
    assert finished.wait(2)
    assert stream.closed
    assert session.abort_reason == "client gone"


def test_abort_reason_and_metrics_follow_the_cloud_fallback() -> None:
    def refusing_factory(*args, **kwargs):
        raise PyEzvizError("refused")

    cloud = _FakeCloud()
    session = _session(refusing_factory, cloud)
    session.run(_Sink())
    cloud.abort("no video")

    assert session.abort_reason == "no video"
    assert session.metrics.video_packets == 42


class _StallingCloud:
    """A fallback session whose abort_reason blocks until the test allows it."""

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()

    @property
    def abort_reason(self) -> str | None:
        self.entered.set()
        self.release.wait(2)
        return "no video"

    def abort(self, _reason: str) -> None:
        return

    def run(self, _output: object) -> None:
        return


def test_the_cloud_fallback_is_asked_outside_the_lan_lock() -> None:
    """`abort_reason` reads the delegation flag under the LAN lock but asks the
    cloud session outside it. The abort path takes the LAN lock first, so a read
    that nested the cloud call inside the LAN lock would order the two locks the
    other way round -- the classic deadlock. A reader parked inside the cloud
    session's answer must leave the LAN lock free for anyone else."""
    cloud = _StallingCloud()
    session = LanSession(client=object(), serial="BB1234567", cloud=cloud)  # type: ignore[arg-type]
    session._delegated = True  # noqa: SLF001 - the state the reader must consult

    results: list[str | None] = []
    reader = threading.Thread(target=lambda: results.append(session.abort_reason), daemon=True)
    reader.start()
    assert cloud.entered.wait(2), "abort_reason never reached the cloud session"

    lan_lock_taken: list[bool] = []

    def take_the_lan_lock() -> None:
        with session._lock:  # noqa: SLF001 - pinning the lock order is the point
            lan_lock_taken.append(True)

    taker = threading.Thread(target=take_the_lan_lock, daemon=True)
    taker.start()
    taker.join(2)
    assert lan_lock_taken == [True], "the LAN lock was held across the cloud session's answer"

    cloud.release.set()
    reader.join(2)
    assert results == ["no video"]


def test_a_close_failure_after_serving_is_logged_not_fatal(caplog) -> None:
    class _UnclosableStream(_FakeLiveStream):
        def close(self) -> None:
            raise PyEzvizError("Live MPEG-TS shutdown timed out; stream owner retained")

    stream = _UnclosableStream(chunks=[b"one"])
    session = _session(_factory(stream))
    sink = _Sink()

    with caplog.at_level(logging.WARNING):
        session.run(sink)

    assert sink.chunks == [b"one"]
    assert "could not be verified" in caplog.text or "shut down" in caplog.text


def test_a_zero_budget_uses_the_lan_phase_budget() -> None:
    seen: dict[str, float] = {}

    def noting_factory(  # noqa: PLR0913 - the LAN open call, every value named
        client,
        serial,
        *,
        cas_serial=None,
        ffmpeg_path,
        startup_timeout,
        close_timeout,
    ):
        seen["startup_timeout"] = startup_timeout
        return _FakeLiveStream(chunks=[]), SimpleNamespace(
            capture_result={"packets_yielded": 0}
        )

    session = _session(noting_factory, budget=0)
    session.run(_Sink())

    # The LAN attempt's budget is the phase's budget, capped by the configured one:
    # an unbounded first_video_timeout still gets a positive, finite deadline.
    assert seen["startup_timeout"] == pytest.approx(LAN_PHASE_BUDGET)
    assert LAN_PHASE_BUDGET < DEFAULT_LAN_BUDGET


def test_the_lan_attempts_share_one_deadline() -> None:
    """A LAN phase that burns its budget falls back to the cloud instead of retrying.

    Each candidate used to be handed a full first_video_timeout: on a doorbell kit
    (serial, two halves, command port) that put the cloud fallback 29-35 s after the
    consumer connected -- past go2rtc's 30 s source timeout, so the fallback could
    never serve the consumer whose request had paid for the LAN attempts.
    """
    clock = {"t": 0.0}
    calls: list[tuple[str | None, float]] = []

    def burning(client, serial, *, cas_serial=None, startup_timeout, **kwargs):  # noqa: ANN001, ANN003
        calls.append((cas_serial, startup_timeout))
        clock["t"] += startup_timeout
        raise PyEzvizError("nothing answered on the LAN")

    cloud = _FakeCloud()
    session = LanSession(
        client=object(),
        serial="BK2099082-BK2096757",
        cloud=cloud,  # type: ignore[arg-type]
        ffmpeg_path="ffmpeg",
        first_video_timeout=25.0,
        connection_id=1,
        open_live=burning,
        monotonic=lambda: clock["t"],
    )
    session.run(_Sink())

    # One attempt got the whole phase's budget; the second candidate was never tried.
    assert [written for written, _ in calls] == [None]
    assert calls[0][1] == pytest.approx(LAN_PHASE_BUDGET)
    assert cloud.ran.is_set()


def test_the_command_port_draws_from_the_same_deadline() -> None:
    """What is left of the LAN budget is what the command port gets, not a fresh one."""
    clock = {"t": 0.0}
    seen: dict[str, float] = {}

    def refused_quickly(client, serial, *, cas_serial=None, startup_timeout, **kwargs):  # noqa: ANN001, ANN003
        clock["t"] += 1.0  # a candidate that dies fast leaves budget for the command port
        return _FakeLiveStream(
            chunks=[],
            then=EzvizApiError("CAS get-encryption response is missing Session"),
        ), SimpleNamespace(capture_result={"packets_yielded": 0})

    def command_port(client, serial, *, media_key, timeout):  # noqa: ANN001, ANN003
        seen["timeout"] = timeout
        raise PyEzvizError("[Errno 104] Connection reset by peer")

    cloud = _FakeCloud()
    session = LanSession(
        client=object(),
        serial="BK2099082-BK2096757",
        cloud=cloud,  # type: ignore[arg-type]
        ffmpeg_path="ffmpeg",
        first_video_timeout=25.0,
        connection_id=1,
        media_key="key",
        open_live=refused_quickly,
        open_command_port=command_port,
        monotonic=lambda: clock["t"],
    )
    session.run(_Sink())

    assert seen["timeout"] == pytest.approx(LAN_PHASE_BUDGET - 3.0)
    assert cloud.ran.is_set()


def _refusing_then_working_factory(calls: list, chunks: list[bytes] | None) -> object:
    """A factory whose first stream is refused by the cloud CAS, later ones work.

    Records every serial it was asked to hand credentials for: `None` is the
    streaming serial as the account names it, and the strings are the kit's
    own device serials a doorbell pair is tried under.
    """
    def factory(client, serial, *, cas_serial=None, **kwargs):  # noqa: ANN001, ANN003
        calls.append(cas_serial)
        if cas_serial is None:
            refused = _FakeLiveStream(
                chunks=[],
                then=EzvizApiError(
                    "CAS get-encryption response is missing Session (Result=1052170)"
                ),
            )
            return refused, SimpleNamespace(capture_result={"packets_yielded": 0})
        assert chunks is not None
        return _FakeLiveStream(chunks=list(chunks)), SimpleNamespace(
            capture_result={"packets_yielded": 3}
        )

    return factory


def test_a_kit_serial_refused_by_the_cloud_cas_is_retried_with_its_own_serials(
    caplog,
) -> None:
    """A doorbell kit is named by the account as camera-chime, one hyphenated
    serial; the CAS platform hands out a device's credentials by the device's
    own serial. A refusal before anything was served tries the kit's halves.
    """
    calls: list[str | None] = []
    stream = _session(_refusing_then_working_factory(calls, [b"frame"]))
    sink = _Sink()

    with caplog.at_level(logging.INFO):
        stream.run(sink)

    assert calls == [None, "BK2099082"]
    assert sink.chunks == [b"frame"]
    # Each refusal names itself before the next serial is tried, with the
    # source's own account of its transports.
    assert "ended without serving" in caplog.text
    assert "the transport's own account" in caplog.text


def test_when_every_kit_serial_is_refused_the_cloud_session_serves() -> None:
    calls: list[str | None] = []

    def refusing_all(client, serial, *, cas_serial=None, **kwargs):  # noqa: ANN001, ANN003
        calls.append(cas_serial)
        return _FakeLiveStream(
            chunks=[],
            then=EzvizApiError("CAS get-encryption response is missing Session"),
        ), SimpleNamespace(capture_result={"packets_yielded": 0})

    cloud = _FakeCloud()
    session = _session(refusing_all, cloud)
    session.run(_Sink())

    assert calls == [None, "BK2099082", "BK2096757"]
    assert cloud.ran.is_set()


def test_a_camera_with_one_serial_is_tried_once() -> None:
    calls: list[str | None] = []

    def noting(client, serial, *, cas_serial=None, **kwargs):  # noqa: ANN001, ANN003
        calls.append(cas_serial)
        return _FakeLiveStream(chunks=[]), SimpleNamespace(capture_result={"packets_yielded": 0})

    session = LanSession(
        client=object(),
        serial="BB1234567",
        cloud=_FakeCloud(),  # type: ignore[arg-type]
        ffmpeg_path="ffmpeg",
        first_video_timeout=25.0,
        connection_id=1,
        on_event=None,
        open_live=noting,
    )
    session.run(_Sink())

    assert calls == [None]


class _FakeCommandStream:
    """Stands in for the generated command-port media stream."""

    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


def _command_port_factory(copier, calls: list) -> object:
    """A CAS path that never serves, so the command-port phase always runs."""

    def cas_factory(client, serial, *, cas_serial=None, **kwargs):  # noqa: ANN001, ANN003
        return _FakeLiveStream(
            chunks=[],
            then=EzvizApiError("CAS get-encryption response is missing Session"),
        ), SimpleNamespace(capture_result={"packets_yielded": 0})

    def open_command_port(client, serial, *, media_key, timeout):  # noqa: ANN001, ANN003
        calls.append(media_key)
        return _FakeCommandStream()

    def make_session(media_key: str | None) -> LanSession:
        return LanSession(
            client=object(),
            serial="BK2099082-BK2096757",
            cloud=_FakeCloud(),  # type: ignore[arg-type]
            media_key=media_key,
            ffmpeg_path="ffmpeg",
            first_video_timeout=25.0,
            connection_id=1,
            on_event=lambda event, elapsed: None,
            open_live=cas_factory,
            open_command_port=open_command_port,
            copy_to_output=copier,
        )

    return make_session


def test_a_refused_camera_with_a_stored_key_is_tried_on_the_command_port() -> None:
    """The CAS dialect is the app's first LAN choice, not its only one: a camera
    that opens the CAS transport and never speaks is tried on the port-8000
    HCNetSDK preview, with the stored verification code as its password."""
    calls: list[str | None] = []
    copied: list[object] = []

    def copier(stream, output, **kwargs):  # noqa: ANN001, ANN003
        copied.append((stream, output))
        output.write(b"command-port-bytes")

    factory = _command_port_factory(copier, calls)
    session = factory(media_key="CODE1234")
    sink = _Sink()

    session.run(sink)

    assert calls == ["CODE1234"]
    # The remux writes through the session's counting wrapper, which forwards
    # to the hub's output and keeps the session's own accounting.
    assert copied
    assert sink.chunks == [b"command-port-bytes"]
    # The copy's first write is the camera's stream starting to flow.
    assert session.metrics.bytes_out == len(b"command-port-bytes")
    assert session.abort_reason is None


def test_without_a_stored_key_the_command_port_is_not_tried() -> None:
    calls: list[str | None] = []
    cloud = _FakeCloud()

    def copier(stream, output, **kwargs):  # noqa: ANN001, ANN003
        raise AssertionError("the command port must not run without a key")

    factory = _command_port_factory(copier, calls)
    session = factory(media_key=None)
    session._cloud = cloud  # noqa: SLF001 - the fallback this run must take

    session.run(_Sink())

    assert calls == []
    assert cloud.ran.is_set()


def test_a_command_port_failure_falls_back_to_the_cloud_session() -> None:
    cloud = _FakeCloud()

    def copier(stream, output, **kwargs):  # noqa: ANN001, ANN003
        raise EzvizApiError("HCNetSDK login was refused")

    factory = _command_port_factory(copier, [])
    session = factory(media_key="CODE1234")
    session._cloud = cloud  # noqa: SLF001 - the fallback this run must take

    session.run(_Sink())

    assert cloud.ran.is_set()


def test_a_successful_cas_lan_stream_never_reaches_the_command_port() -> None:
    cas_calls: list[str | None] = []

    def cas_factory(client, serial, *, cas_serial=None, **kwargs):  # noqa: ANN001, ANN003
        cas_calls.append(cas_serial)
        return _FakeLiveStream(chunks=[b"cas-bytes"]), SimpleNamespace(
            capture_result={"packets_yielded": 1}
        )

    def open_command_port(client, serial, *, media_key, timeout):  # noqa: ANN001, ANN003
        raise AssertionError("the command port must not run when the CAS stream serves")

    session = LanSession(
        client=object(),
        serial="BK2099082-BK2096757",
        cloud=_FakeCloud(),  # type: ignore[arg-type]
        media_key="CODE1234",
        ffmpeg_path="ffmpeg",
        first_video_timeout=25.0,
        connection_id=1,
        on_event=lambda event, elapsed: None,
        open_live=cas_factory,
        open_command_port=open_command_port,
        copy_to_output=lambda *a, **k: None,
    )
    sink = _Sink()
    session.run(sink)

    assert cas_calls == [None]
    assert sink.chunks == [b"cas-bytes"]


def test_abort_ends_a_command_port_stream_and_closes_it() -> None:
    calls: list[str | None] = []
    copy_started = threading.Event()

    def copier(stream, output, **kwargs):  # noqa: ANN001, ANN003
        copy_started.set()
        deadline = time.monotonic() + 2
        while not stream.closed and time.monotonic() < deadline:
            time.sleep(0.005)

    factory = _command_port_factory(copier, calls)
    session = factory(media_key="CODE1234")
    finished = threading.Event()

    def _run() -> None:
        session.run(_Sink())
        finished.set()

    runner = threading.Thread(target=_run, daemon=True)
    runner.start()
    assert copy_started.wait(2)
    session.abort("client gone")
    assert finished.wait(2)
    assert session.abort_reason == "client gone"
