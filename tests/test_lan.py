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

from ezviz_stream_bridge.lan import DEFAULT_LAN_BUDGET, LanSession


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


def test_a_zero_budget_uses_the_default_lan_budget() -> None:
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

    assert seen["startup_timeout"] == DEFAULT_LAN_BUDGET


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
