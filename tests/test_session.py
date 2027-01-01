"""Tests for the session lifecycle -- above all, that it can always be torn down.

The bug these exist for: while the camera sends nothing, both ends of the session sit
in blocking reads. Nothing is written to the consumer, so a consumer that goes away is
invisible, and the cloud session outlives it indefinitely (the keepalives holding it
open are the bridge's own). Every test here therefore runs the real machinery -- real
threads, a real socket pair, a real child process -- because the failure mode is
entirely about what blocks and what unblocks. A mock would prove nothing.

The stand-in for FFmpeg is `cat`: same pipes, same EOF semantics, and it copies stdin
to stdout so the forwarding path can be checked without a camera.
"""

from __future__ import annotations

import contextlib
import io
import itertools
import logging
import os
import socket
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from Crypto.Cipher import AES
from pyezvizapi.exceptions import PyEzvizError
from pyezvizapi.streaming.cloud.protocol import VtmChannel

from ezviz_stream_bridge import parameter_cache
from ezviz_stream_bridge import pipes as pipes_module
from ezviz_stream_bridge import session as session_module
from ezviz_stream_bridge.mpeg_ps import make_prelude
from ezviz_stream_bridge.rtp import H264, HEVC, AacHbrDepacketizer, RtpDepacketizer, adts_frame
from ezviz_stream_bridge.session import CloudSession, classify_payload

# Generous: the teardown paths under test are meant to take milliseconds. These bounds
# only need to fail loudly if something blocks, which before 0.1.3 it did forever.
TEARDOWN_LIMIT = 5.0
SETTLE = 2.0


@pytest.fixture(autouse=True)
def _clear_parameter_sets() -> None:
    """The bridge caches the parameter sets it sees, per camera, across sessions.

    Every test therefore starts from an empty cache: the cache is what a second session of
    the same camera reads, and a test would otherwise depend on whichever test ran before
    it and warmed it. The packet counter is reset here for the same reason -- a packet's
    sequence number must depend on its own test's traffic, not on the tests that ran
    before it.
    """
    global _next_sequence  # noqa: PLW0603 - per-test state, and this fixture is its reset
    _next_sequence = itertools.count(0xB3A3)
    parameter_cache.clear()
    yield
    parameter_cache.clear()


@dataclass
class FakePacket:
    """The parts of a VtmPacket this code depends on."""

    channel: int
    body: bytes = b""

    @property
    def encrypted(self) -> bool:
        return self.channel in (VtmChannel.ENCRYPTED_MESSAGE, VtmChannel.ENCRYPTED_STREAM)


def video(body: bytes) -> FakePacket:
    return FakePacket(channel=VtmChannel.STREAM, body=body)


def control(body: bytes = b"keepalive") -> FakePacket:
    return FakePacket(channel=VtmChannel.MESSAGE, body=body)


# The value that sits in an EZVIZ camera's SSRC field, and the one pyezvizapi's local frame
# parser uses as its IDMX sentinel -- four bytes, in the same place either way, which is the
# point when the whole header is only twelve.
RTP_SENTINEL = b"\x55\x66\x77\x88"

# Annex-B start code, which is what an RTP payload has to be turned into before FFmpeg can
# read it as an elementary stream.
START_CODE = b"\x00\x00\x00\x01"

# One MPEG-PS pack start code with a body: enough for the transport verdict, for the tests
# whose subject is not the RTP path.
PS_PACKET = b"\x00\x00\x01\xba" + b"data"

# Real HEVC parameter sets (libx265, 160x90): the program-stream inspector keeps only units that
# read as what they claim to be, so a cache test needs sets a decoder would accept.
HEVC_VPS = bytes.fromhex("40010c01ffff01600000030090000003000003001e959809")
HEVC_SPS = bytes.fromhex(
    "42010101600000030090000003000003001ea0142061f265959a4932bc05a020000003002000000300a1"
)
HEVC_PPS = bytes.fromhex("4401c172b46240")

# The CPD5 doorphone's own H.264 parameter sets (the same bytes tests/test_h264.py
# carries as positives): real sets, because the inspector and the streamhead now
# validate H.264 sets structurally (h264.sps_problem/pps_problem) and an 8-byte
# shape that ends before its fields do is correctly no longer a parameter set.
SPS_PAYLOAD = b"\x67\x42\x00\x1e\x95\xa8\xc0\x4b\x20"


# The camera numbers its packets, and the fixtures have to as well: the depacketizer
# enforces RTP continuity, and every packet claiming the same sequence number would read
# as one long conflict. The counter advances one packet at a time and wraps at the
# field's sixteen bits, exactly as RFC 3550 says a sender's does; the autouse fixture
# above resets it, and a test that needs a specific number still passes one.
_next_sequence = itertools.count(0xB3A3)


def rtp_packet(  # noqa: PLR0913 - one per header field the tests vary, all keyword-only
    payload: bytes,
    *,
    sequence: int | None = None,
    timestamp: int = 0xFB3D75B8,
    payload_type: int = 112,
    csrc_count: int = 0,
    extension: bytes | None = None,
    padding: int = 0,
) -> bytes:
    """A video packet as an RTP-transport camera sends it: header fields, then the media.

    With `extension` set the X bit is set and the four extension bytes carry the profile and
    the length in 32-bit words, which pushes the media 4 + 4*words bytes further in -- the
    case no 24-byte head can show, and the reason the packet dump exists. `csrc_count` moves
    it forward four bytes per source, and `padding` appends its own count, which a demux has
    to read from the last byte of the packet rather than from its header.
    """
    if sequence is None:
        sequence = next(_next_sequence) & 0xFFFF
    first = 0x80
    if extension is not None:
        first |= 0x10
    if padding:
        first |= 0x20
    fixed = (
        bytes([first | csrc_count, 0x80 | payload_type])
        + sequence.to_bytes(2, "big")
        + timestamp.to_bytes(4, "big")
        + RTP_SENTINEL
    )
    body = fixed + b"".join(
        (0x0A000000 + index).to_bytes(4, "big") for index in range(csrc_count)
    )
    if extension is not None:
        body += b"\x00\x01" + (len(extension) // 4).to_bytes(2, "big") + extension
    body += payload
    if padding:
        body += b"\x00" * (padding - 1) + bytes([padding])
    return body


class FakeVtmStream:
    """A VTM client whose silence is a real blocking read on a real socket.

    After the scripted packets are exhausted it does what the real client does when the
    camera has nothing to send: block in `recv`. That is the state the session has to be
    able to escape, and it can only be escaped by shutting the socket down.
    """

    def __init__(self, sock: socket.socket, packets: list[FakePacket], *, silent_after: bool):
        self._sock = sock
        self._packets = packets
        self._silent_after = silent_after
        self.started = False
        self.closed = False
        self.iterating = threading.Event()

    def start(self) -> None:
        self.started = True

    def iter_packets(self, *, include_control: bool = False, **_: Any):
        self.iterating.set()
        for packet in self._packets:
            if include_control or packet.channel in (
                VtmChannel.STREAM,
                VtmChannel.ENCRYPTED_STREAM,
            ):
                yield packet
        if not self._silent_after:
            return
        while True:
            data = self._sock.recv(4096)
            if not data:  # shutdown or peer close
                return
            if include_control:
                yield control(data)

    def close(self) -> None:
        self.closed = True
        self._sock.close()


class ChattyVtmStream(FakeVtmStream):
    """A VTM that never stops talking, and never sends video.

    The real client's `iter_packets` swallows control traffic, so a session whose camera
    is asleep but whose connection is busy would never hand control back. This is what
    `include_control=True` is for: `stopped` only gets set if the reader is given the
    chance to see the cancel flag.
    """

    def __init__(self, sock: socket.socket, packets: list[FakePacket] | None = None) -> None:
        # The scripted packets are deliberately ignored: this fake exists to never send video.
        super().__init__(sock, [], silent_after=False)
        self.stopped = threading.Event()

    def iter_packets(self, *, include_control: bool = False, **_: Any):
        self.iterating.set()
        try:
            while True:
                time.sleep(0.01)
                if include_control:
                    yield control()
        finally:
            self.stopped.set()


class WedgedVtmStream(FakeVtmStream):
    """A VTM reader that no socket shutdown can wake, once its packets are handed over.

    Stands in for anything that leaves the reader stuck where the session cannot reach it --
    and, in production, for an FFmpeg that will not act on SIGTERM while it is probing an
    input that never delivers. The scripted packets are yielded first, because they are what
    the session reads before starting FFmpeg; the wedge is what follows. The session still
    has to end.
    """

    def __init__(self, sock: socket.socket, packets: list[FakePacket] | None = None) -> None:
        super().__init__(sock, list(packets or []), silent_after=False)
        self.release = threading.Event()

    def iter_packets(self, *, include_control: bool = False, **_: Any):
        self.iterating.set()
        yield from self._packets
        self.release.wait(30)
        return
        yield  # pragma: no cover - makes this a generator


class Sink:
    """Stands in for the HTTP response body."""

    def __init__(self) -> None:
        self.data = bytearray()

    def write(self, chunk: bytes) -> int:
        self.data += chunk
        return len(chunk)

    def flush(self) -> None:
        return None


@pytest.fixture
def fake_ffmpeg(tmp_path: Path) -> str:
    """A stand-in for the remux: copies stdin to stdout and ignores the arguments."""
    script = tmp_path / "fake-ffmpeg"
    script.write_text("#!/bin/sh\nexec cat\n")
    script.chmod(0o755)
    return str(script)


class StubbornFfmpeg:
    """A remux that ignores SIGTERM, which is what the real one does.

    Found by running the real thing: an FFmpeg still probing an input that never
    delivers a byte sits inside the read, not in its event loop, so it does not act on
    the terminate. A session that waited for its EOF would hang in exactly the case this
    release exists to fix.

    `wait_until_stubborn` exists because the trap is not installed until the shell gets
    to it: without it a test can terminate the process during that first millisecond and
    quietly prove nothing.
    """

    def __init__(self, path: Path, ready: Path) -> None:
        self.path = str(path)
        self._ready = ready

    def wait_until_stubborn(self, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._ready.exists():
                return True
            time.sleep(0.01)
        return False


@pytest.fixture
def stubborn_ffmpeg(tmp_path: Path) -> StubbornFfmpeg:
    script = tmp_path / "stubborn-ffmpeg"
    ready = tmp_path / "trap-installed"
    script.write_text(f"#!/bin/sh\ntrap '' TERM\n: > '{ready}'\nwhile :; do sleep 1; done\n")
    script.chmod(0o755)
    return StubbornFfmpeg(script, ready)


@pytest.fixture
def vtm(monkeypatch: pytest.MonkeyPatch):
    """Wire `open_cloud_stream` to a FakeVtmStream backed by a real socket pair.

    The returned helper builds the stream the session will use; the far end of the pair
    stays with the test, so it can feed traffic or hang up like a VTM server would.
    """
    made: dict[str, Any] = {}

    def build(
        packets: list[FakePacket],
        *,
        silent_after: bool = True,
        stream_class: type[FakeVtmStream] | None = None,
    ) -> dict[str, Any]:
        near, far = socket.socketpair()
        made["far"] = far

        def fake_create_connection(address: Any, timeout: Any = None) -> socket.socket:
            return near

        def fake_open_cloud_stream(client, serial, *, timeout, socket_factory):
            sock = socket_factory(("vtm.invalid", 8666), timeout)
            if stream_class is not None:
                stream: FakeVtmStream = stream_class(sock, packets)
            else:
                stream = FakeVtmStream(sock, packets, silent_after=silent_after)
            made["stream"] = stream
            return stream

        monkeypatch.setattr(session_module.socket, "create_connection", fake_create_connection)
        monkeypatch.setattr(session_module, "open_cloud_stream", fake_open_cloud_stream)
        return made

    yield build

    far = made.get("far")
    if far is not None:
        far.close()


def run_in_thread(
    session: CloudSession, sink: Sink
) -> tuple[threading.Thread, list[BaseException]]:
    errors: list[BaseException] = []

    def target() -> None:
        try:
            session.run(sink)
        except BaseException as err:  # noqa: BLE001 - re-raised by the assertions
            errors.append(err)

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    return thread, errors


def test_abort_tears_down_while_the_camera_is_silent(vtm, fake_ffmpeg) -> None:
    """The 0.1.2 bug: a consumer disappearing with no video flowing left the VTM open.

    Nothing has been written to the consumer, so the only thing that can end the session
    is the abort path itself.
    """
    made = vtm([])
    session = CloudSession(object(), "BB1234567", ffmpeg_path=fake_ffmpeg, first_video_timeout=0)
    sink = Sink()
    thread, errors = run_in_thread(session, sink)

    assert made["stream"].iterating.wait(SETTLE), "session never reached the read loop"

    started = time.monotonic()
    session.abort("client gone")
    thread.join(timeout=TEARDOWN_LIMIT)
    elapsed = time.monotonic() - started

    assert not thread.is_alive(), "session did not tear down after abort()"
    assert elapsed < TEARDOWN_LIMIT
    assert errors == []
    assert session.abort_reason == "client gone"
    assert made["stream"].closed, "the VTM session was left open"
    assert bytes(sink.data) == b""


def test_no_video_within_the_timeout_ends_the_session(vtm, fake_ffmpeg) -> None:
    """The safety net: a camera that never wakes must not hold a cloud session."""
    made = vtm([])
    session = CloudSession(object(), "BB1234567", ffmpeg_path=fake_ffmpeg, first_video_timeout=0.3)
    sink = Sink()
    started = time.monotonic()
    thread, errors = run_in_thread(session, sink)

    thread.join(timeout=TEARDOWN_LIMIT)
    elapsed = time.monotonic() - started

    assert not thread.is_alive()
    assert errors == []
    assert session.abort_reason == "no video"
    assert elapsed >= 0.3, "closed before the timeout it was given"
    assert made["stream"].closed


def test_keepalives_do_not_hold_a_silent_session_open(vtm, fake_ffmpeg) -> None:
    """Control traffic must not look like video to the deadline.

    This is the shape of the original failure: the session stayed alive because the
    keepalives kept the socket busy. They are wake-ups, not video.
    """
    made = vtm([])
    session = CloudSession(object(), "BB1234567", ffmpeg_path=fake_ffmpeg, first_video_timeout=0.5)
    sink = Sink()
    thread, errors = run_in_thread(session, sink)
    assert made["stream"].iterating.wait(SETTLE)

    stop = threading.Event()

    def keepalives() -> None:
        while not stop.wait(0.05):
            try:
                made["far"].send(b"keepalive")
            except OSError:
                return

    chatter = threading.Thread(target=keepalives, daemon=True)
    chatter.start()
    try:
        thread.join(timeout=TEARDOWN_LIMIT)
    finally:
        stop.set()
        chatter.join(timeout=1.0)

    assert not thread.is_alive()
    assert errors == []
    assert session.abort_reason == "no video"
    assert session.metrics.first_video_at is None
    assert session.metrics.video_packets == 0


def test_video_is_forwarded_and_timings_recorded(vtm, fake_ffmpeg) -> None:
    """Control packets are wake-ups only; video reaches the consumer and is timed."""
    packets = [control(b"not video"), video(b"first"), video(b"second")]
    events: list[str] = []
    vtm(packets, silent_after=False)
    session = CloudSession(
        object(),
        "BB1234567",
        ffmpeg_path=fake_ffmpeg,
        first_video_timeout=0,
        on_event=lambda event, _elapsed: events.append(event),
    )
    sink = Sink()
    thread, errors = run_in_thread(session, sink)
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive()
    assert errors == []
    assert bytes(sink.data) == b"firstsecond", "control packet body must not be remuxed"
    assert session.metrics.video_packets == 2
    assert session.metrics.bytes_out == len(b"firstsecond")
    assert session.metrics.first_video_at is not None
    assert session.metrics.first_byte_at is not None
    assert session.metrics.first_byte_at >= session.metrics.first_video_at
    assert events == ["opened", "first-video", "first-byte"]


def test_encrypted_stream_packet_is_reported(vtm, fake_ffmpeg) -> None:
    """A failure in the reader thread has to surface to the caller, not vanish."""
    vtm([FakePacket(channel=VtmChannel.ENCRYPTED_STREAM, body=b"x")], silent_after=False)
    session = CloudSession(object(), "BB1234567", ffmpeg_path=fake_ffmpeg, first_video_timeout=0)
    sink = Sink()
    thread, errors = run_in_thread(session, sink)
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive()
    assert len(errors) == 1
    assert isinstance(errors[0], PyEzvizError)


def test_control_traffic_lets_an_idle_session_notice_the_cancel(vtm, fake_ffmpeg) -> None:
    """The reader must get the chance to see the cancel flag, not only the socket.

    Without `include_control=True` the library handles control packets internally and
    this reader would spin inside the iterator, out of reach of `abort()`.
    """
    made = vtm([], stream_class=ChattyVtmStream)
    session = CloudSession(object(), "BB1234567", ffmpeg_path=fake_ffmpeg, first_video_timeout=0)
    sink = Sink()
    thread, errors = run_in_thread(session, sink)
    assert made["stream"].iterating.wait(SETTLE)

    session.abort("client gone")
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive()
    assert errors == []
    assert made["stream"].stopped.wait(SETTLE), "the reader never noticed the cancel"


def test_session_ends_even_if_the_reader_cannot_be_woken(
    vtm, fake_ffmpeg, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Terminating FFmpeg is the second lever, and it must be enough on its own.

    The reader here ignores the socket entirely, so the shutdown does nothing, and a
    real FFmpeg stuck probing a mute input would not act on the terminate either. The
    consumer pump has to end the session on the cancel flag alone.
    """
    monkeypatch.setattr(session_module, "_WRITER_JOIN_TIMEOUT", 0.5)
    made = vtm([video(PS_PACKET) for _ in range(8)], stream_class=WedgedVtmStream)
    session = CloudSession(object(), "BB1234567", ffmpeg_path=fake_ffmpeg, first_video_timeout=0)
    sink = Sink()
    thread, errors = run_in_thread(session, sink)
    assert made["stream"].iterating.wait(SETTLE)

    try:
        session.abort("client gone")
        thread.join(timeout=TEARDOWN_LIMIT)

        assert not thread.is_alive(), "a wedged reader must not hold the session open"
        assert errors == []
        assert made["stream"].closed
    finally:
        made["stream"].release.set()


def test_session_ends_even_if_ffmpeg_ignores_the_terminate(
    vtm, stubborn_ffmpeg, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Neither end cooperates: the reader is wedged and FFmpeg ignores SIGTERM.

    This is the real combination -- a mute camera keeps FFmpeg inside its input probe --
    and it is why the consumer pump stops on the cancel flag instead of waiting for an
    EOF that would never come.
    """
    monkeypatch.setattr(session_module, "_WRITER_JOIN_TIMEOUT", 0.5)
    made = vtm([video(PS_PACKET) for _ in range(8)], stream_class=WedgedVtmStream)
    session = CloudSession(
        object(), "BB1234567", ffmpeg_path=stubborn_ffmpeg.path, first_video_timeout=0
    )
    sink = Sink()
    thread, errors = run_in_thread(session, sink)
    assert made["stream"].iterating.wait(SETTLE)
    assert stubborn_ffmpeg.wait_until_stubborn(SETTLE), "the stand-in never became stubborn"

    try:
        session.abort("client gone")
        thread.join(timeout=TEARDOWN_LIMIT)

        assert not thread.is_alive(), "a stubborn FFmpeg must not hold the session open"
        assert errors == []
        assert made["stream"].closed
    finally:
        made["stream"].release.set()


def test_a_failed_open_aborts_the_session_and_shuts_the_socket(
    monkeypatch: pytest.MonkeyPatch, fake_ffmpeg
) -> None:
    """SESS-02: `open_cloud_stream` was called outside the try/finally, so a library
    raise after the socket factory stored a live socket leaked it -- nothing else
    closes the stored reference, and `run()`'s teardown never runs without a stream.
    The session aborts on the way out, which is the one path that reaches the socket,
    and the failure still reaches the caller."""
    near, far = socket.socketpair()

    def fake_create_connection(address: Any, timeout: Any = None) -> socket.socket:
        return near

    def failing_open_cloud_stream(
        client: Any, serial: str, *, timeout: Any, socket_factory: Any
    ) -> Any:
        sock = socket_factory(("vtm.invalid", 8666), timeout)
        assert sock is near, "the factory must have stored the live socket first"
        raise PyEzvizError("the VTM handshake was refused")

    monkeypatch.setattr(session_module.socket, "create_connection", fake_create_connection)
    monkeypatch.setattr(session_module, "open_cloud_stream", failing_open_cloud_stream)
    session = CloudSession(
        object(), "BB1234567", ffmpeg_path=fake_ffmpeg, first_video_timeout=0
    )

    with pytest.raises(PyEzvizError):
        session.run(Sink())

    assert session.abort_reason == "open failed"
    # The stored socket was shut down: its peer sees EOF, not a connection the session
    # holds open for as long as it exists.
    far.settimeout(SETTLE)
    assert far.recv(1) == b"", "the socket the factory stored was never released"
    far.close()
    near.close()


def test_reaping_gives_up_on_an_ffmpeg_that_survives_the_kill(
    monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    """SESS-03: the wait after `kill()` used to be unbounded, and a process the kernel
    cannot reap -- D state, a hung filesystem -- ignores SIGKILL the way it ignored
    SIGTERM. The teardown polls against a deadline and then says so, instead of holding
    the session's thread for as long as the kernel keeps the process."""

    class UnreapableFfmpeg:
        """A remux no signal and no wait can collect: `poll` never reports an exit."""

        def __init__(self) -> None:
            self.killed = False
            self.stdin = None
            self.stdout = None

        def poll(self) -> int | None:
            return None

        def terminate(self) -> None:
            return None

        def kill(self) -> None:
            self.killed = True

        def wait(self, timeout: float | None = None) -> int:
            raise subprocess.TimeoutExpired("ffmpeg", timeout)

    monkeypatch.setattr(session_module, "_FFMPEG_KILL_WAIT", 0.1)
    monkeypatch.setattr(session_module, "_FFMPEG_KILL_POLL", 0.01)
    caplog.set_level(logging.WARNING)
    ffmpeg = UnreapableFfmpeg()
    session = CloudSession(object(), "KK1234567", ffmpeg_path="unused", first_video_timeout=0)

    started = time.monotonic()
    session._reap_ffmpeg(ffmpeg)  # noqa: SLF001 - the teardown is the subject
    elapsed = time.monotonic() - started

    assert ffmpeg.killed, "the kill is still sent; only the wait for it is bounded"
    assert elapsed < TEARDOWN_LIMIT, "a D-state process must not hold the teardown forever"
    assert any(
        "did not exit even after SIGKILL" in record.getMessage()
        for record in caplog.records
    ), "giving up has to be visible, not silent"


def test_a_failing_remux_is_reported(vtm, tmp_path: Path) -> None:
    """A session that ends by itself still has to check how FFmpeg exited.

    Easy to lose: the teardown aborts unconditionally, so anything conditioned on the
    cancel flag after it would never run.
    """
    broken = tmp_path / "broken-ffmpeg"
    broken.write_text("#!/bin/sh\nexit 3\n")
    broken.chmod(0o755)
    vtm([video(b"data")], silent_after=False)
    session = CloudSession(object(), "BB1234567", ffmpeg_path=str(broken), first_video_timeout=0)
    sink = Sink()
    thread, errors = run_in_thread(session, sink)
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive()
    assert len(errors) == 1
    assert isinstance(errors[0], PyEzvizError)
    assert "status 3" in str(errors[0])


def test_abort_is_idempotent_and_keeps_the_first_reason() -> None:
    """Two watchdogs can fire at once; the first reason is the true one."""
    session = CloudSession(object(), "BB1234567")
    session.abort("client gone")
    session.abort("no video")
    assert session.abort_reason == "client gone"


def test_abort_before_run_is_harmless() -> None:
    """There may be no socket and no FFmpeg yet. abort() must not care."""
    session = CloudSession(object(), "BB1234567")
    session.abort("client gone")
    assert session.abort_reason == "client gone"


def _arg_recording_ffmpeg(
    tmp_path: Path, *, stderr_lines: int, line_padding: int = 0
) -> tuple[str, Path]:
    """A fake remux that records its argv and emits a known number of stderr lines.

    `printf '%s\n' "$@"` is the only way to observe the arguments FFmpeg was started
    with, which is how the test checks that the level really was raised to `info`.
    `line_padding` grows each line so a test can exceed the OS pipe buffer.
    """
    script = tmp_path / "noisy-ffmpeg"
    args_file = tmp_path / "noisy-ffmpeg.args"
    padding = "x" * line_padding
    script.write_text(
        "#!/bin/sh\n"
        f'printf \'%s\\n\' "$@" > "{args_file}"\n'
        "i=0\n"
        f'while [ "$i" -lt {stderr_lines} ]; do\n'
        f'  printf \'demux complaint %s {padding}\\n\' "$i" >&2\n'
        "  i=$((i+1))\n"
        "done\n"
        "exec cat\n"
    )
    script.chmod(0o755)
    return str(script), args_file


def _loglevel_arg(args_file: Path) -> str:
    args = args_file.read_text(encoding="utf-8").splitlines()
    return args[args.index("-loglevel") + 1]


def _video_plan(demuxer: str, *, audio: int | None = None) -> Any:
    """A payload plan just complete enough to build FFmpeg's argv from, which is the subject."""
    codec = None if demuxer == "mpeg" else demuxer
    return session_module._PayloadPlan("RTP", demuxer, codec, 96 if codec else None, (), audio)


def audio_packet(unit: bytes, *, payload_type: int = 104) -> bytes:
    """One AAC-hbr packet as this camera sends it: the AU header section, then the Access Unit.

    The single-Unit shape 0x1408 implies -- a 16-bit AU-headers-length and one 13-bit size
    beside a 3-bit index -- rather than the general builder, because these tests are about what
    the session does with such a packet and not about how one is assembled.
    """
    section = (16).to_bytes(2, "big") + (len(unit) << 3).to_bytes(2, "big")
    return rtp_packet(section + unit, payload_type=payload_type)


def test_ffmpeg_stderr_is_captured_and_bounded(vtm, tmp_path, caplog) -> None:
    """The diagnostic the issue asked for: FFmpeg's own words, not DEVNULL.

    Bounded because a broken demux repeats one complaint per frame, and at `info`
    because a remux stuck in its input probe says nothing at `error` -- the exact case
    that has to be explained. The stderr is far larger than the OS pipe buffer, so the
    test also proves the reader keeps draining after the logging bound: if it stopped,
    the fake FFmpeg would block on the write and never reach `cat`.
    """
    caplog.set_level(logging.INFO)
    packet_body = b"\x00\x00\x01\xba" + b"data"
    ffmpeg_path, args_file = _arg_recording_ffmpeg(
        tmp_path, stderr_lines=1000, line_padding=200
    )
    vtm([video(packet_body)], silent_after=False)
    session = CloudSession(
        object(),
        "BB1234567",
        ffmpeg_path=ffmpeg_path,
        first_video_timeout=0,
        ffmpeg_stderr=True,
        connection_id=7,
    )
    sink = Sink()
    thread, errors = run_in_thread(session, sink)
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive()
    assert errors == []
    assert _loglevel_arg(args_file) == "info"
    assert bytes(sink.data) == packet_body, "the fake FFmpeg blocked on stderr and never drained"

    lines = [
        record.getMessage() for record in caplog.records if "[FFmpeg]" in record.getMessage()
    ]
    complaints = [line for line in lines if "demux complaint" in line]
    assert len(complaints) == session_module._FFMPEG_STDERR_MAX_LINES
    assert any("further stderr suppressed" in line for line in lines)
    payload_lines = [line for line in lines if "payload transport=" in line]
    assert len(payload_lines) == 1, "the sniff must log once, not once per packet"
    assert "transport=MPEG_PS at offset=0" in payload_lines[0]
    assert all("conn=7" in line for line in lines)


def test_an_rtp_stream_reaches_ffmpeg_as_annex_b(vtm, tmp_path: Path) -> None:
    """The failure this whole path exists for. The CS-C8c sends RFC 6184 H.264 -- SPS, PPS and
    a fragmented IDR -- and FFmpeg's `mpeg` demuxer produces nothing at all from it. What has
    to reach FFmpeg is the elementary stream, with the codec named as the input format."""
    ffmpeg_path, args_file = _arg_recording_ffmpeg(tmp_path, stderr_lines=0)
    sps = b"\x67\x4d\x00\x32\x8d\x8d\x40\x14"
    pps = b"\x68\xee\x38\x80"
    vtm(
        [
            video(rtp_packet(sps)),
            video(rtp_packet(pps)),
            video(rtp_packet(b"\x7c\x85" + b"\x11" * 4)),
            video(rtp_packet(b"\x7c\x45" + b"\x22" * 2)),
        ],
        silent_after=False,
    )
    session = CloudSession(object(), "BB1234567", ffmpeg_path=ffmpeg_path, first_video_timeout=0)
    sink = Sink()
    thread, errors = run_in_thread(session, sink)
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive()
    assert errors == []
    assert bytes(sink.data) == (
        START_CODE + sps + START_CODE + pps + START_CODE + b"\x65" + b"\x11" * 4 + b"\x22" * 2
    )
    args = args_file.read_text(encoding="utf-8").splitlines()
    assert args[args.index("-f") + 1] == "h264"


def test_an_mpeg_ps_stream_is_forwarded_untouched(vtm, fake_ffmpeg) -> None:
    """The path that already works does not change: an MPEG-PS payload is not depacketized
    and not reinterpreted, only moved through the prefix that decides its demuxer."""
    first = b"\x00\x00\x01\xba" + b"\x20" * 4
    second = b"\x00\x00\x01\xbb" + b"\x30" * 2
    vtm([video(first), video(second)], silent_after=False)
    session = CloudSession(object(), "BB1234567", ffmpeg_path=fake_ffmpeg, first_video_timeout=0)
    sink = Sink()
    thread, errors = run_in_thread(session, sink)
    thread.join(timeout=TEARDOWN_LIMIT)

    assert errors == []
    assert bytes(sink.data) == first + second


def test_mpeg_ps_mid_gop_join_gets_cached_hevc_sets(vtm, fake_ffmpeg, caplog) -> None:
    caplog.set_level(logging.INFO)
    pack = bytes.fromhex("000001ba2100010001c33367")
    start = b"\x00\x00\x01"
    vps, sps, pps = HEVC_VPS, HEVC_SPS, HEVC_PPS

    def pes(payload: bytes) -> bytes:
        return start + b"\xe0" + (len(payload) + 3).to_bytes(2, "big") + b"\x80\x00\x00" + payload

    slices = pack + pes(start + b"\x02\x01\x80")
    opened = pack + pes(b"".join(start + unit for unit in (vps, sps, pps, b"\x26\x01\x80")))
    # The first eight packets decide the demuxer, but the valid sets only arrive once the
    # pump has started; that session still has to warm the cache for the following join.
    vtm([video(slices) for _ in range(8)] + [video(opened)], silent_after=False)
    first = CloudSession(object(), "PS1234567", ffmpeg_path=fake_ffmpeg, first_video_timeout=0)
    sink = Sink()
    thread, errors = run_in_thread(first, sink)
    thread.join(timeout=TEARDOWN_LIMIT)
    assert not thread.is_alive()
    assert errors == []
    cached = parameter_cache.cached_ps("PS1234567")
    assert cached is not None
    # The sets the wait found are written at the head as a prelude too, so FFmpeg opens on
    # them without walking to that keyframe (0.5.6).
    assert bytes(sink.data) == make_prelude(cached) + slices * 8 + opened

    joined = pack + pes(start + b"\x02\x01\x80")
    vtm([video(joined)], silent_after=False)
    second = CloudSession(object(), "PS1234567", ffmpeg_path=fake_ffmpeg, first_video_timeout=0)
    sink = Sink()
    thread, errors = run_in_thread(second, sink)
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive()
    assert errors == []
    cached = parameter_cache.cached_ps("PS1234567")
    assert cached is not None
    assert bytes(sink.data) == make_prelude(cached) + joined
    assert any("MPEG-PS joined mid-GOP" in record.getMessage() for record in caplog.records)


def test_mpeg_ps_sets_that_do_not_read_are_named_and_never_cached(
    vtm, fake_ffmpeg, caplog
) -> None:
    """Issue #2, the BC1C: a camera with video encryption on keeps each NAL header and encrypts
    the rest, so its VPS/SPS/PPS still look like parameter sets from the outside. 0.1.17 cached
    them and handed them to every join; FFmpeg refused them each time. Now the session says
    what that usually means, once, and the next join gets nothing rather than the same noise."""
    caplog.set_level(logging.INFO)
    pack = bytes.fromhex("000001ba2100010001c33367")
    start = b"\x00\x00\x01"

    def pes(payload: bytes) -> bytes:
        return start + b"\xe0" + (len(payload) + 3).to_bytes(2, "big") + b"\x80\x00\x00" + payload

    def scrambled(unit: bytes) -> bytes:
        return unit[:2] + bytes((index * 151 + 89) & 0xFF for index in range(len(unit) - 2))

    opened = pack + pes(
        b"".join(start + scrambled(unit) for unit in (HEVC_VPS, HEVC_SPS, HEVC_PPS))
        + start
        + b"\x26\x01\x80"
    )
    vtm([video(opened), video(opened)], silent_after=False)
    first = CloudSession(object(), "PS7654321", ffmpeg_path=fake_ffmpeg, first_video_timeout=0)
    thread, errors = run_in_thread(first, Sink())
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive()
    assert errors == []
    assert parameter_cache.cached_ps("PS7654321") is None
    warnings = [r.getMessage() for r in caplog.records if "do not read" in r.getMessage()]
    assert len(warnings) == 1, warnings
    assert "Video Encryption" in warnings[0]

    joined = pack + pes(start + b"\x02\x01\x80")
    vtm([video(joined)], silent_after=False)
    second = CloudSession(object(), "PS7654321", ffmpeg_path=fake_ffmpeg, first_video_timeout=0)
    sink = Sink()
    thread, errors = run_in_thread(second, sink)
    thread.join(timeout=TEARDOWN_LIMIT)

    # Since 0.5.4 a join that carries no sets of its own (the cache is deliberately cold
    # here) is refused once the wait for a keyframe ends, naming the packet count, instead
    # of being handed to FFmpeg to produce nothing.
    assert len(errors) == 1
    assert isinstance(errors[0], session_module.CodecInitializationError)
    assert bytes(sink.data) == b""


def test_mpeg_ps_readable_sets_later_in_the_stream_still_warm_the_cache(
    vtm, fake_ffmpeg, caplog
) -> None:
    """The warning is about a stream whose sets never read. One unreadable unit followed by
    sets that do is not that stream, and the cache must still be warmed from it."""
    caplog.set_level(logging.INFO)
    pack = bytes.fromhex("000001ba2100010001c33367")
    start = b"\x00\x00\x01"

    def pes(payload: bytes) -> bytes:
        return start + b"\xe0" + (len(payload) + 3).to_bytes(2, "big") + b"\x80\x00\x00" + payload

    readable = pack + pes(
        b"".join(start + unit for unit in (HEVC_VPS, HEVC_SPS, HEVC_PPS, b"\x26\x01\x80"))
    )
    vtm([video(pack + pes(start + b"\x02\x01\x80"))] * 8 + [video(readable)], silent_after=False)
    session = CloudSession(object(), "PS1111111", ffmpeg_path=fake_ffmpeg, first_video_timeout=0)
    thread, errors = run_in_thread(session, Sink())
    thread.join(timeout=TEARDOWN_LIMIT)

    assert errors == []
    cached = parameter_cache.cached_ps("PS1111111")
    assert cached is not None and cached.complete
    assert not any("do not read" in r.getMessage() for r in caplog.records)


def _ps_pes(annexb: bytes) -> bytes:
    return (
        b"\x00\x00\x01\xe0" + (len(annexb) + 3).to_bytes(2, "big") + b"\x80\x00\x00" + annexb
    )


H264_PPS = b"\x68\xee\x31\x12"


def test_an_h264_ps_join_waits_for_the_keyframe_and_caches_its_sets(
    vtm, fake_ffmpeg
) -> None:
    """The CPD5 case: a mid-GOP MPEG-PS join with no sets reads on for the keyframe.

    FFmpeg's probe used to be the only wait, and it lost the race at ~25.45 s. The session
    reads for the sets itself now: the join is served from the keyframe that carries them,
    and they are cached for every later join.
    """
    pack = bytes.fromhex("000001ba2100010001c33367")
    slices = b"\x00\x00\x01\x41\x9a\x22\x33\x44"
    keyframe = b"".join(
        b"\x00\x00\x01" + unit
        for unit in (SPS_PAYLOAD, H264_PPS, b"\x65\x88\x84\x27")
    )
    vtm(
        [video(pack + _ps_pes(slices)), video(pack + _ps_pes(keyframe))],
        silent_after=False,
    )
    session = CloudSession(object(), "HH1234567", ffmpeg_path=fake_ffmpeg, first_video_timeout=0)
    sink = Sink()
    thread, errors = run_in_thread(session, sink)
    thread.join(timeout=TEARDOWN_LIMIT)

    assert errors == []
    cached = parameter_cache.cached_ps("HH1234567")
    assert cached is not None
    assert cached.codec == H264
    assert cached.sps and cached.pps
    assert SPS_PAYLOAD in sink.data


def test_an_mpeg_ps_join_with_no_sets_at_all_is_refused_with_its_packet_count(
    vtm, fake_ffmpeg
) -> None:
    """A stream that never carries its sets ends with a clear error, not a silent 25 s.

    That is what FFmpeg's probe used to do for it: exit 234, after the camera had been
    woken and the cloud session held. The session says so itself, and the proxy holds the
    next wake-up back.
    """
    pack = bytes.fromhex("000001ba2100010001c33367")
    slices = b"\x00\x00\x01\x41\x9a\x22\x33\x44"
    vtm(
        [video(pack + _ps_pes(slices)), video(pack + _ps_pes(slices))],
        silent_after=False,
    )
    session = CloudSession(object(), "HH7654321", ffmpeg_path=fake_ffmpeg, first_video_timeout=0)
    sink = Sink()
    thread, errors = run_in_thread(session, sink)
    thread.join(timeout=TEARDOWN_LIMIT)

    assert len(errors) == 1
    assert isinstance(errors[0], session_module.CodecInitializationError)
    assert "MPEG-PS packets" in str(errors[0])
    assert bytes(sink.data) == b""
    assert parameter_cache.cached_ps("HH7654321") is None


def test_classify_payload_recognises_mpeg_ps_at_any_offset() -> None:
    # The prefix starts mid-pack; the pack start code is what makes it PS, and it sits 100
    # bytes in. A per-packet check of the first byte could never see it.
    data = b"\x11" * 100 + b"\x00\x00\x01\xba" + b"\x22" * 50

    assert classify_payload(data) == ("MPEG_PS", 100)


def test_classify_payload_recognises_mpeg_ts_on_the_sync_grid() -> None:
    data = (
        bytes([0x47])
        + b"\x00" * 187
        + bytes([0x47])
        + b"\x00" * 187
        + bytes([0x47])
        + b"\x00" * 10
    )

    assert classify_payload(data) == ("MPEG_TS", 0)


def test_classify_payload_needs_three_sync_bytes_for_mpeg_ts() -> None:
    # Two 0x47 bytes 188 apart occur by chance in random data about one time in nine; on a
    # real RTP stream or an unrecognised payload that was reported as MPEG-TS.
    data = bytes([0x47]) + b"\x00" * 187 + bytes([0x47]) + b"\x00" * 100

    assert classify_payload(data) == ("UNKNOWN", -1)


def test_classify_payload_prefers_the_ts_grid_over_an_rtp_byte() -> None:
    # A TS stream starting mid-packet whose first byte happens to carry RTP's version bits
    # (0x80-0xBF) must be MPEG-TS, not RTP: the grid is the stronger evidence.
    data = (
        bytes([0x90])
        + b"\x00" * 4
        + bytes([0x47])
        + b"\x00" * 187
        + bytes([0x47])
        + b"\x00" * 187
        + bytes([0x47])
        + b"\x00" * 10
    )

    assert classify_payload(data) == ("MPEG_TS", 5)


def test_classify_payload_does_not_call_a_lone_sync_byte_mpeg_ts() -> None:
    assert classify_payload(b"\x00" * 10 + bytes([0x47]) + b"\x00" * 10) == ("UNKNOWN", -1)


def test_classify_payload_distinguishes_rtp_from_unknown() -> None:
    assert classify_payload(bytes([0x80]) + b"\x00" * 8) == ("RTP", 0)
    assert classify_payload(b"\x00" * 8) == ("UNKNOWN", -1)


def test_classify_payload_on_a_bare_pack_header() -> None:
    assert classify_payload(b"\x00\x00\x01\xba") == ("MPEG_PS", 0)


def test_transport_sniff_buffers_across_packet_boundaries(vtm, fake_ffmpeg, caplog) -> None:
    """The whole point of the buffered sniff: the signature arrives in a later packet."""
    caplog.set_level(logging.INFO)
    vtm(
        [video(b"\x11" * 200), video(b"\x00\x00\x01\xba" + b"\x22" * 100)],
        silent_after=False,
    )
    session = CloudSession(
        object(),
        "BB1234567",
        ffmpeg_path=fake_ffmpeg,
        first_video_timeout=0,
        ffmpeg_stderr=True,
    )
    sink = Sink()
    thread, errors = run_in_thread(session, sink)
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive()
    assert errors == []
    lines = [
        record.getMessage()
        for record in caplog.records
        if "payload transport=" in record.getMessage()
    ]
    assert len(lines) == 1
    assert "transport=MPEG_PS at offset=200" in lines[0]


def test_the_transport_is_reported_while_the_stream_is_still_running(
    vtm, fake_ffmpeg, caplog
) -> None:
    """Logged when the leading set is in hand, not at the end of the session: a session that
    is still streaming has to be able to say what it settled on, and it must say it once."""
    caplog.set_level(logging.INFO)
    made = vtm(
        [video(b"\x00\x00\x01\xba" + b"\x22" * 40) for _ in range(12)], silent_after=True
    )
    session = CloudSession(
        object(),
        "BB1234567",
        ffmpeg_path=fake_ffmpeg,
        first_video_timeout=0,
        ffmpeg_stderr=True,
    )
    sink = Sink()
    thread, errors = run_in_thread(session, sink)
    try:
        assert made["stream"].iterating.wait(SETTLE)
        deadline = time.monotonic() + SETTLE
        sniff_lines: list[str] = []
        while time.monotonic() < deadline:
            sniff_lines = [
                record.getMessage()
                for record in caplog.records
                if "payload transport=" in record.getMessage()
            ]
            if sniff_lines:
                break
            time.sleep(0.01)
        # The fake VTM blocks after its packets, so the stream is still running here: the
        # line came from the threshold path, not from the end-of-stream flush.
        assert thread.is_alive(), "the sniff must fire while the stream is still running"
        assert len(sniff_lines) == 1, "the sniff must log once, not once per packet"
        assert "transport=MPEG_PS" in sniff_lines[0]
    finally:
        session.abort("client gone")
        thread.join(timeout=TEARDOWN_LIMIT)
    assert not thread.is_alive()
    assert errors == []


@pytest.mark.parametrize("capturing", [False, True])
def test_stderr_pipe_matches_the_diagnostic_flag(fake_ffmpeg, capturing: bool) -> None:
    """`DEVNULL` off, a pipe on -- the thing that distinguishes the two modes."""
    session = CloudSession(
        object(), "BB1234567", ffmpeg_path=fake_ffmpeg, ffmpeg_stderr=capturing
    )
    process = session._start_ffmpeg(_video_plan("mpeg"))
    try:
        assert (process.stderr is None) is not capturing
    finally:
        process.terminate()
        process.wait(timeout=TEARDOWN_LIMIT)
        if process.stderr is not None:
            process.stderr.close()


@pytest.mark.parametrize(
    ("demuxer", "wallclock"), [("h264", True), ("hevc", True), ("mpeg", False)]
)
def test_ffmpeg_is_told_what_it_is_reading(
    tmp_path: Path, demuxer: str, wallclock: bool
) -> None:
    """FFmpeg cannot read RTP out of a pipe, so for an RTP payload the session hands it the
    depacketized elementary stream and names the codec as the input format. Such a stream has
    no container to carry a timestamp, which is what `-use_wallclock_as_timestamps` supplies --
    and without which HEVC remuxed to MPEG-TS fails outright."""
    ffmpeg_path, args_file = _arg_recording_ffmpeg(tmp_path, stderr_lines=0)
    session = CloudSession(object(), "BB1234567", ffmpeg_path=ffmpeg_path)

    process = session._start_ffmpeg(_video_plan(demuxer))  # noqa: SLF001 - the argv is the subject
    try:
        process.stdin.close()
        process.wait(timeout=TEARDOWN_LIMIT)
    finally:
        process.stdout.close()

    args = args_file.read_text(encoding="utf-8").splitlines()
    assert args[args.index("-f") + 1] == demuxer
    assert ("-use_wallclock_as_timestamps" in args) is wallclock


def test_stderr_capture_tears_down_with_a_live_ffmpeg(
    vtm, stubborn_ffmpeg, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The path where the reap-join-close ordering matters: the reader is blocked on a
    live FFmpeg's stderr while the session aborts, and FFmpeg ignores the terminate."""
    monkeypatch.setattr(session_module, "_WRITER_JOIN_TIMEOUT", 0.5)
    monkeypatch.setattr(session_module, "_FFMPEG_REAP_TIMEOUT", 0.2)
    made = vtm([video(PS_PACKET) for _ in range(8)], stream_class=WedgedVtmStream)
    session = CloudSession(
        object(),
        "BB1234567",
        ffmpeg_path=stubborn_ffmpeg.path,
        first_video_timeout=0,
        ffmpeg_stderr=True,
    )
    sink = Sink()
    thread, errors = run_in_thread(session, sink)
    assert made["stream"].iterating.wait(SETTLE)
    assert stubborn_ffmpeg.wait_until_stubborn(SETTLE), "the stand-in never became stubborn"

    try:
        session.abort("client gone")
        thread.join(timeout=TEARDOWN_LIMIT)

        assert not thread.is_alive(), "a blocked stderr reader must not hold the session open"
        assert errors == []
        assert made["stream"].closed
    finally:
        made["stream"].release.set()


def test_ffmpeg_stderr_is_discarded_by_default(vtm, tmp_path, caplog) -> None:
    """Off by default: the level stays `error` and nothing is logged."""
    caplog.set_level(logging.INFO)
    ffmpeg_path, args_file = _arg_recording_ffmpeg(tmp_path, stderr_lines=5)
    vtm([video(b"data")], silent_after=False)
    session = CloudSession(object(), "BB1234567", ffmpeg_path=ffmpeg_path, first_video_timeout=0)
    sink = Sink()
    thread, errors = run_in_thread(session, sink)
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive()
    assert errors == []
    assert _loglevel_arg(args_file) == "error"
    assert not [r for r in caplog.records if "[FFmpeg]" in r.getMessage()]


def _diagnostic_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records if "[FFmpeg]" in record.getMessage()]


def _run_one_video_packet(vtm, fake_ffmpeg, body: bytes, *, stderr: bool):
    """Run a session over a single video packet and return its log lines."""
    vtm([video(body)], silent_after=False)
    session = CloudSession(
        object(),
        "BB1234567",
        ffmpeg_path=fake_ffmpeg,
        first_video_timeout=0,
        ffmpeg_stderr=stderr,
    )
    thread, errors = run_in_thread(session, Sink())
    thread.join(timeout=TEARDOWN_LIMIT)
    assert not thread.is_alive()
    assert errors == []
    return session


def test_packet_dump_slices_the_payload_past_an_rtp_extension(vtm, fake_ffmpeg, caplog) -> None:
    """The question the 24-byte head cannot answer: X is set, so where does the media start?

    Twelve fixed bytes plus a four-byte extension header plus twelve words puts the payload
    at byte 64 -- twice as far in as the transport line prints. The dump decodes the header
    and slices the payload out at the offset pyezvizapi's own unwrap computes, so the line
    is what a demux would actually be handed.
    """
    caplog.set_level(logging.INFO)
    payload = b"\x40\x01\x0c\x01\xff\xff\x04\x08" + b"\xaa" * 56
    _run_one_video_packet(
        vtm,
        fake_ffmpeg,
        rtp_packet(payload, extension=bytes(range(48))) + b"\xbb" * 60,
        stderr=True,
    )
    lines = _diagnostic_lines(caplog)

    assert any("payload transport=RTP at offset=0" in line for line in lines)
    header = next(line for line in lines if "packet[0] len=" in line)
    assert "rtp=V2 P0 X1 CC0 M1 PT112 seq=0xb3a3 ts=0xfb3d75b8" in header
    assert "head=90 f0 b3 a3 fb 3d 75 b8 55 66 77 88 00 01 00 0c" in header
    unwrapped = next(line for line in lines if "rtp payload+64=" in line)
    assert unwrapped.endswith(payload[:64].hex(" "))


def test_packet_dump_explains_a_packet_whose_extension_overruns_it(
    vtm, fake_ffmpeg, caplog
) -> None:
    """The reporter's own 24-byte head: the extension declares 48 bytes, the head has none.

    No unwrap can succeed on a packet the log only shows the start of, so the dump must say
    which of the two it is -- an overrun, or a payload -- instead of printing an offset that
    was never reached. The session then says in a warning that no codec could be named and
    leaves the payload on the demuxer it has always used: a transport read wrong is not a
    reason to refuse a session that would have worked.
    """
    caplog.set_level(logging.INFO)
    head = bytes.fromhex(
        "90 f0 b3 a3 fb 3d 75 b8 55 66 77 88 00 01 00 0c 40 0e 48 4b 00 02 1a 9b"
    )
    _run_one_video_packet(vtm, fake_ffmpeg, head, stderr=True)
    messages = [record.getMessage() for record in caplog.records]
    lines = _diagnostic_lines(caplog)

    assert any("payload transport=RTP at offset=0" in line for line in lines)
    assert any(
        "packet[0] rtp payload: RTP extension payload exceeds packet length" in line
        for line in lines
    )
    assert any("carries an H.264 or HEVC parameter set" in message for message in messages)
    assert any("leaving it to FFmpeg's `mpeg` demuxer" in message for message in messages)


def test_a_mid_gop_join_serves_the_parameter_sets_cached_by_an_earlier_session(
    vtm, two_input_ffmpeg, caplog
) -> None:
    """The black-screen attempts of issue #1, end to end.

    A second connection opens a new VTM session on a camera whose stream is already in
    flight, and joins it mid-GOP: slices, no parameter set of its own, for as long as the
    camera's keyframe interval -- which on a battery camera is longer than any client
    waits. Every such join produced nothing at all (`bytes=0`, the warning about the mpeg
    demuxer) until it was closed. The bridge keeps the parameter sets a fresh session
    opens with, per camera, and writes them ahead of a join that arrived without its own:
    the stream opens on the cached sets and is clean from the next keyframe.
    """
    caplog.set_level(logging.INFO)
    ffmpeg_path, video_file, _ = two_input_ffmpeg
    pps = b"\x68\xee\x38\x80"
    vtm(
        [
            video(rtp_packet(SPS_PAYLOAD, payload_type=96)),
            video(rtp_packet(pps, payload_type=96)),
            video(rtp_packet(b"\x65\x88\x84\x21" + bytes(range(64)), payload_type=96)),
        ],
        silent_after=False,
    )
    first = CloudSession(object(), "JG1234567", ffmpeg_path=ffmpeg_path, first_video_timeout=0)
    thread, errors = run_in_thread(first, Sink())
    thread.join(timeout=TEARDOWN_LIMIT)
    assert not thread.is_alive()
    assert errors == []

    vtm(
        [
            video(rtp_packet(b"\x41\x9a\x00" + bytes([index]), payload_type=96))
            for index in range(8)
        ],
        silent_after=False,
    )
    second = CloudSession(object(), "JG1234567", ffmpeg_path=ffmpeg_path, first_video_timeout=0)
    thread, errors = run_in_thread(second, Sink())
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive()
    assert errors == []
    served = video_file.read_bytes()
    assert served.startswith(
        START_CODE + SPS_PAYLOAD + START_CODE + pps + START_CODE + b"\x41\x9a\x00\x00"
    ), "the cached sets go ahead of the join's own slices"
    messages = [record.getMessage() for record in caplog.records]
    assert any("an earlier session of this camera cached" in message for message in messages)
    assert not any("leaving it to FFmpeg's `mpeg` demuxer" in message for message in messages)


def test_a_metadata_packet_does_not_count_as_the_first_video(vtm, fake_ffmpeg) -> None:
    """A packet on the video channel is not the same thing as video on it. The CS-C8c opens a
    session with two 64- and 44-byte payload-type-112 packets whose header extension consumes
    the whole packet, and taking those for a picture would disarm the no-video budget for a
    camera that then sent nothing else -- the one case that budget exists for."""
    # An empty body, and a packet whose whole body is its header extension: neither is media.
    vtm(
        [video(b""), video(rtp_packet(b"", extension=bytes(48)))],
        silent_after=False,
    )
    session = CloudSession(object(), "BB1234567", ffmpeg_path=fake_ffmpeg, first_video_timeout=0)
    sink = Sink()
    thread, errors = run_in_thread(session, sink)
    thread.join(timeout=TEARDOWN_LIMIT)

    assert errors == []
    assert session.metrics.video_packets == 2, "the packets were still counted on the channel"
    assert session.metrics.first_video_at is None, "no media ever arrived"


def test_packets_the_depacketizer_could_not_read_are_reported(
    vtm, fake_ffmpeg, caplog
) -> None:
    """Silence is not an explanation. When packets arrive that the depacketizer cannot make
    sense of, the count is the only thing that tells "the camera sent nothing" apart from "the
    bridge misread what it sent" -- the distinction every failure in this project has turned
    on."""
    caplog.set_level(logging.INFO)
    vtm(
        [
            video(rtp_packet(b"\x67\x4d\x00\x32")),
            video(rtp_packet(b"\x7c\x05" + b"\xaa" * 4)),  # a continuation with no start
            video(rtp_packet(b"\x7c\x85" + b"\xbb" * 4)),  # a fragment that never ends
        ],
        silent_after=False,
    )
    session = CloudSession(object(), "BB1234567", ffmpeg_path=fake_ffmpeg, first_video_timeout=0)
    thread, errors = run_in_thread(session, Sink())
    thread.join(timeout=TEARDOWN_LIMIT)

    assert errors == []
    messages = [record.getMessage() for record in caplog.records]
    assert any(
        "dropped 2 unreadable packet(s) and skipped 0" in message for message in messages
    )


def test_the_payload_type_breakdown_says_what_was_discarded(
    vtm, fake_ffmpeg, caplog
) -> None:
    """`skipped` says how much of another payload type was dropped and nothing about what it
    was. A second media stream and more of the camera's metadata are the same number and
    nothing alike in their bytes, and a stream that arrives without audio is exactly the case
    where the count alone leaves the question open."""
    caplog.set_level(logging.INFO)
    vtm(
        [
            video(rtp_packet(b"\x67\x4d\x00\x32", payload_type=96)),
            video(rtp_packet(b"", extension=bytes(48))),
            video(rtp_packet(b"\xff\xf1\x50\x80", payload_type=112, sequence=0x6168)),
            video(rtp_packet(b"\xff\xf1\x50\x80\x00", payload_type=112, sequence=0x6169)),
        ],
        silent_after=False,
    )
    session = CloudSession(
        object(),
        "BB1234567",
        ffmpeg_path=fake_ffmpeg,
        first_video_timeout=0,
        ffmpeg_stderr=True,
    )
    thread, errors = run_in_thread(session, Sink())
    thread.join(timeout=TEARDOWN_LIMIT)

    assert errors == []
    lines = _diagnostic_lines(caplog)
    assert any(
        "payload type PT112: 3 packet(s), 2 carrying media, 1 with an empty payload, "
        "payload 4..5 byte(s)" in line
        for line in lines
    ), "the extension-only packet belongs to its type, and to no media count"
    detail = next(line for line in lines if "payload type PT112 first media packet:" in line)
    assert "seq=0x6168" in detail, "the header of the first packet that carried media"
    assert "ssrc=0x55667788" in detail
    assert detail.endswith("payload=ff f1 50 80")


def test_one_payload_type_is_not_reported(vtm, fake_ffmpeg, caplog) -> None:
    """One payload type is the shape of a stream that works: the breakdown exists to explain a
    second one, and printing the first on every session would be noise."""
    caplog.set_level(logging.INFO)
    vtm([video(rtp_packet(b"\x67\x4d\x00\x32", payload_type=96))], silent_after=False)
    session = CloudSession(
        object(),
        "BB1234567",
        ffmpeg_path=fake_ffmpeg,
        first_video_timeout=0,
        ffmpeg_stderr=True,
    )
    thread, errors = run_in_thread(session, Sink())
    thread.join(timeout=TEARDOWN_LIMIT)

    assert errors == []
    assert not any("payload type PT" in line for line in _diagnostic_lines(caplog))


def test_the_breakdown_bytes_need_the_diagnostic_flag(vtm, fake_ffmpeg, caplog) -> None:
    """The counts have to be visible without the flag -- a second stream dropped on the floor
    is what the session is reporting, not a detail of it -- while the bytes are the diagnostic,
    like the leading-packet dump they answer the same question as."""
    caplog.set_level(logging.INFO)
    vtm(
        [
            video(rtp_packet(b"\x67\x4d\x00\x32", payload_type=96)),
            video(rtp_packet(b"\xff\xf1\x50\x80", payload_type=112)),
        ],
        silent_after=False,
    )
    session = CloudSession(object(), "BB1234567", ffmpeg_path=fake_ffmpeg, first_video_timeout=0)
    thread, errors = run_in_thread(session, Sink())
    thread.join(timeout=TEARDOWN_LIMIT)

    assert errors == []
    lines = _diagnostic_lines(caplog)
    assert any("payload type PT112: 1 packet(s), 1 carrying media" in line for line in lines)
    assert not any("first media packet:" in line for line in lines)


def test_a_depacketizer_without_a_payload_type_filter_reports_every_type(caplog) -> None:
    """No session builds one -- in `_decide` a codec always comes with the payload type it was
    named from -- so this is the contract the unit callers get rather than something a camera
    depends on: with no elementary stream type to compare against, nothing here can tell a
    foreign type from its own, and every type is reported."""
    caplog.set_level(logging.INFO)
    depacketizer = RtpDepacketizer(H264)
    depacketizer.feed(rtp_packet(b"\x67\x4d\x00\x32", payload_type=96))

    CloudSession(object(), "BB1234567")._report_payload_types(depacketizer)

    assert any("payload type PT96" in line for line in _diagnostic_lines(caplog))


def test_packet_dump_covers_the_leading_set(vtm, fake_ffmpeg, caplog) -> None:
    """The dump is the evidence the decision rests on: the whole leading set the session read
    before starting FFmpeg, in order, and after the verdict rather than before it."""
    caplog.set_level(logging.INFO)
    packets = [video(rtp_packet(b"\x40\x01" + bytes([index]) * 3000)) for index in range(12)]
    vtm(packets, silent_after=False)
    session = CloudSession(
        object(),
        "BB1234567",
        ffmpeg_path=fake_ffmpeg,
        first_video_timeout=0,
        ffmpeg_stderr=True,
    )
    thread, errors = run_in_thread(session, Sink())
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive()
    assert errors == []
    lines = _diagnostic_lines(caplog)
    verdict = next(index for index, line in enumerate(lines) if "payload transport=" in line)
    numbered = [
        (index, line) for index, line in enumerate(lines) if " packet[" in line and " len=" in line
    ]
    assert [line.split("packet[")[1].split("]")[0] for _, line in numbered] == [
        str(index) for index in range(8)
    ]
    assert verdict < numbered[0][0], "the dump must come after the verdict, never before it"


def test_packet_dump_is_silent_for_an_mpeg_ps_stream(vtm, fake_ffmpeg, caplog) -> None:
    """A PS stream needs none of it: FFmpeg identifies its codec, and eight packets of noise
    per session is what an opt-in diagnostic must not turn into by default."""
    caplog.set_level(logging.INFO)
    _run_one_video_packet(vtm, fake_ffmpeg, b"\x00\x00\x01\xba" + b"\x22" * 100, stderr=True)
    lines = _diagnostic_lines(caplog)

    assert any("payload transport=MPEG_PS at offset=0" in line for line in lines)
    assert not [line for line in lines if "packet[" in line]


def test_packet_dump_stops_after_the_leading_packets(vtm, fake_ffmpeg, caplog) -> None:
    """Bounded, and in order: the leading packets only, once each."""
    caplog.set_level(logging.INFO)
    packets = [video(rtp_packet(b"\x40\x01" + bytes([index]) * 30)) for index in range(12)]
    vtm(packets, silent_after=False)
    session = CloudSession(
        object(),
        "BB1234567",
        ffmpeg_path=fake_ffmpeg,
        first_video_timeout=0,
        ffmpeg_stderr=True,
    )
    thread, errors = run_in_thread(session, Sink())
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive()
    assert errors == []
    numbered = [
        line for line in _diagnostic_lines(caplog) if " packet[" in line and " len=" in line
    ]
    assert [line.split("packet[")[1].split("]")[0] for line in numbered] == [
        str(index) for index in range(8)
    ]


def test_packet_dump_reads_padding_from_the_real_end_of_the_packet(
    vtm, fake_ffmpeg, caplog
) -> None:
    """P is a count in the last byte of the packet, so the dump has to keep the whole packet:
    a truncated copy strips a byte count taken from the middle of the media and reports an
    offset that is simply wrong. No cap, however generous, would be safe here."""
    caplog.set_level(logging.INFO)
    payload = b"\x40\x01" + b"\xaa" * 6000
    _run_one_video_packet(vtm, fake_ffmpeg, rtp_packet(payload, padding=8), stderr=True)
    lines = _diagnostic_lines(caplog)

    assert any(f"packet[0] len={6000 + 2 + 12 + 8} rtp=V2 P1" in line for line in lines)
    unwrapped = next(line for line in lines if "packet[0] rtp payload+" in line)
    assert "packet[0] rtp payload+20=" in unwrapped
    assert unwrapped.endswith(payload[:64].hex(" "))


def test_packet_dump_skips_the_csrc_list(vtm, fake_ffmpeg, caplog) -> None:
    """CC moves the media forward four bytes per source: the header line must report it and
    the payload line must land past it, not on the first source identifier."""
    caplog.set_level(logging.INFO)
    payload = b"\x67\xf4\x00\x0b" + b"\xcc" * 60
    _run_one_video_packet(vtm, fake_ffmpeg, rtp_packet(payload, csrc_count=2), stderr=True)
    lines = _diagnostic_lines(caplog)

    assert any("rtp=V2 P0 X0 CC2 M1 PT112" in line for line in lines)
    unwrapped = next(line for line in lines if "packet[0] rtp payload+" in line)
    assert "packet[0] rtp payload+20=" in unwrapped
    assert unwrapped.endswith(payload[:64].hex(" "))


def test_packet_dump_covers_a_stream_that_ended_early(vtm, fake_ffmpeg, caplog) -> None:
    """A stream that ends before the leading set is full is still explained by what it sent:
    the dump is bounded by the prefix that was read, not padded out with what never came."""
    caplog.set_level(logging.INFO)
    packets = [video(rtp_packet(b"\x40\x01" + bytes([index]) * 4000)) for index in range(5)]
    vtm(packets, silent_after=False)
    session = CloudSession(
        object(),
        "BB1234567",
        ffmpeg_path=fake_ffmpeg,
        first_video_timeout=0,
        ffmpeg_stderr=True,
    )
    thread, errors = run_in_thread(session, Sink())
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive()
    assert errors == []
    lines = _diagnostic_lines(caplog)
    assert any("payload transport=RTP" in line for line in lines)
    numbered = [line for line in lines if " packet[" in line and " len=" in line]
    assert [line.split("packet[")[1].split("]")[0] for line in numbered] == [
        str(index) for index in range(5)
    ]


def test_packet_dump_covers_a_payload_that_is_not_rtp_either(vtm, fake_ffmpeg, caplog) -> None:
    """UNKNOWN is a verdict too, and the dump is what says why: the header bytes are not an
    RTP header, and the unwrap says so in words rather than printing an offset that is not
    there."""
    caplog.set_level(logging.INFO)
    _run_one_video_packet(vtm, fake_ffmpeg, b"\x11" * 200, stderr=True)
    lines = _diagnostic_lines(caplog)

    assert any("payload transport=UNKNOWN at offset=-1" in line for line in lines)
    assert any("packet[0] len=200 rtp=none" in line for line in lines)
    assert any("packet[0] rtp payload: Unsupported RTP version" in line for line in lines)


def test_packet_dump_flushes_when_the_session_is_aborted_mid_sniff(
    vtm, fake_ffmpeg, caplog
) -> None:
    """Two packets and then silence: with less than a full set, the verdict and the dump both
    come from the teardown. Evidence that exists at the moment of an abort has to survive it."""
    caplog.set_level(logging.INFO)
    made = vtm(
        [video(rtp_packet(b"\x40\x01" + b"\xaa" * 30)) for _ in range(2)], silent_after=True
    )
    session = CloudSession(
        object(),
        "BB1234567",
        ffmpeg_path=fake_ffmpeg,
        first_video_timeout=0,
        ffmpeg_stderr=True,
    )
    thread, errors = run_in_thread(session, Sink())
    assert made["stream"].iterating.wait(SETTLE)
    deadline = time.monotonic() + SETTLE
    while time.monotonic() < deadline and session.metrics.video_packets < 2:
        time.sleep(0.01)

    try:
        session.abort("client gone")
        thread.join(timeout=TEARDOWN_LIMIT)
        assert not thread.is_alive()
        assert errors == []
    finally:
        # Nothing to release for this fake: the abort already shut its socket down, which is
        # exactly how the reader escapes the blocking recv.
        pass

    lines = _diagnostic_lines(caplog)
    assert any("payload transport=RTP" in line for line in lines)
    numbered = [line for line in lines if " packet[" in line and " len=" in line]
    assert [line.split("packet[")[1].split("]")[0] for line in numbered] == ["0", "1"]


def test_an_abort_during_the_prefix_is_not_blamed_on_the_payload(vtm, fake_ffmpeg) -> None:
    """A consumer that leaves while the leading packets are being read is a disconnect, not a
    stream this bridge cannot read. The codec check would otherwise report "no parameter set"
    for a stream that was simply cut off -- the wrong reason, in the log line an operator uses
    to tell the two apart."""
    made = vtm(
        [video(rtp_packet(b"\x7c\x05" + b"\xaa" * 30)) for _ in range(2)], silent_after=True
    )
    session = CloudSession(object(), "BB1234567", ffmpeg_path=fake_ffmpeg, first_video_timeout=0)
    thread, errors = run_in_thread(session, Sink())
    assert made["stream"].iterating.wait(SETTLE)
    deadline = time.monotonic() + SETTLE
    while time.monotonic() < deadline and session.metrics.video_packets < 2:
        time.sleep(0.01)

    session.abort("client gone")
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive()
    assert errors == []
    assert session.abort_reason == "client gone"


def test_packet_dump_needs_the_diagnostic_flag(vtm, fake_ffmpeg, caplog) -> None:
    """Off by default, like the rest of the capture: an RTP payload must not change that.

    The payload is a real, readable VPS: since 0.3.5 an unreadable parameter set
    with no key configured is a warning in its own right, and a garbage set would
    make this test assert on that instead of on the packet dump.
    """
    caplog.set_level(logging.INFO)
    _run_one_video_packet(vtm, fake_ffmpeg, rtp_packet(HEVC_VPS), stderr=False)
    assert not _diagnostic_lines(caplog)


# -- the audio path --------------------------------------------------------------------


class SlowVtmStream(FakeVtmStream):
    """A VTM that hands packets over one at a time, with a pause between them.

    The pause is what makes the window observable: the deadline is checked as packets arrive, so
    a stream that never pauses cannot overrun it, and a stream that does pause is the case where
    the window runs out while the camera is still talking.
    """

    PAUSE = 0.03

    def __init__(self, sock: socket.socket, packets: list[FakePacket] | None = None) -> None:
        super().__init__(sock, list(packets or []), silent_after=False)

    def iter_packets(self, *, include_control: bool = False, **_: Any):
        self.iterating.set()
        for packet in self._packets:
            yield packet
            time.sleep(self.PAUSE)
        return
        yield  # pragma: no cover - makes this a generator


class BareStream:
    """Just the one method `_read_prefix` uses, so a plan can be read without a socket."""

    def __init__(self, packets: list[FakePacket]) -> None:
        self._packets = packets

    def iter_packets(self, *, include_control: bool = False):
        return iter(self._packets)


@pytest.fixture
def two_input_ffmpeg(tmp_path: Path) -> tuple[str, Path, Path]:
    """A remux that reads the video pipe on stdin and every other pipe it was handed, and
    keeps both in files.

    In Python rather than a shell one-liner because the audio descriptor number only exists
    once the session has made the pipe, so no fixed argv can name it here.
    """
    script = tmp_path / "two-input-ffmpeg"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import os\n"
        "import sys\n"
        "\n"
        "def drain(fd):\n"
        "    out = b''\n"
        "    while True:\n"
        "        chunk = os.read(fd, 65536)\n"
        "        if not chunk:\n"
        "            return out\n"
        "        out += chunk\n"
        "\n"
        "extra = [\n"
        "    int(arg.split(':')[1])\n"
        "    for arg in sys.argv[1:]\n"
        "    if arg.startswith('pipe:') and arg not in ('pipe:0', 'pipe:1')\n"
        "]\n"
        "video = sys.stdin.buffer.read()\n"
        "audio = b''.join(drain(fd) for fd in extra)\n"
        "for suffix, payload in (('.video', video), ('.audio', audio)):\n"
        "    with open(sys.argv[0] + suffix, 'wb') as handle:\n"
        "        handle.write(payload)\n"
    )
    script.chmod(0o755)
    return str(script), Path(f"{script}.video"), Path(f"{script}.audio")


def test_ffmpeg_is_given_a_second_input_reading_adts(tmp_path: Path) -> None:
    """The audio is a second input on its own descriptor: it cannot share the video pipe, and
    it cannot be a file. `pipe:<fd>` beside `pass_fds` is the only way to name a descriptor
    FFmpeg did not open itself, and the video stays the first input it reads."""
    ffmpeg_path, args_file = _arg_recording_ffmpeg(tmp_path, stderr_lines=0)
    session = CloudSession(object(), "BB1234567", ffmpeg_path=ffmpeg_path)

    process = session._start_ffmpeg(_video_plan("h264", audio=104))
    try:
        process.stdin.close()
        process.wait(timeout=TEARDOWN_LIMIT)
    finally:
        process.stdout.close()

    args = args_file.read_text(encoding="utf-8").splitlines()
    assert args[args.index("-f") + 1] == "h264"
    audio_at = args.index("aac")
    assert args[audio_at - 1] == "-f"
    assert args[audio_at + 1] == "-i"
    assert int(args[audio_at + 2].split(":")[1]) > 2, "a descriptor of our own, not a standard one"
    assert session._audio_pipe is not None
    session._close_audio()
    assert session._audio_pipe is None, "the write end is released by the teardown"


def test_the_camera_audio_reaches_ffmpeg_as_adts(vtm, two_input_ffmpeg, caplog) -> None:
    """The whole path over the bytes a camera sends: a second payload type carrying an AU header
    section is detected in the prefix, depacketized, reframed as ADTS and written to the
    descriptor FFmpeg was handed, while the video keeps going to its own pipe untouched."""
    caplog.set_level(logging.INFO)
    ffmpeg_path, video_file, audio_file = two_input_ffmpeg
    unit = bytes(range(200)) + b"\xaa" * 56
    vtm(
        [
            video(rtp_packet(SPS_PAYLOAD, payload_type=96)),
            video(audio_packet(unit)),
            video(audio_packet(unit)),
        ],
        silent_after=False,
    )
    session = CloudSession(object(), "BB1234567", ffmpeg_path=ffmpeg_path, first_video_timeout=0)

    thread, errors = run_in_thread(session, Sink())
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive()
    assert errors == []
    assert audio_file.read_bytes() == adts_frame(unit) * 2
    assert video_file.read_bytes() == START_CODE + SPS_PAYLOAD
    line = next(line for line in _diagnostic_lines(caplog) if " audio:" in line)
    assert "PT104 aac-hbr config=0x1408" in line
    assert "AAC-LC, 16000 Hz, mono" in line
    assert "2 packet(s), 2 AU(s), 0 unreadable" in line
    assert "first media at +" in line and "(video at +" in line


@pytest.fixture
def jamming_ffmpeg(tmp_path: Path) -> tuple[str, Path]:
    """A remux that drains its extra (audio) descriptors but never reads its video stdin.

    This is the shape the real FFmpeg takes while its interleaver waits for the audio: the
    audio input's wallclock begins after the video's probe, so the muxer keeps asking for
    the next audio packet before it drains the video, and once the OS stdin is full a pump
    written to a blocking stdin is a pump that can no longer feed the audio pipe -- the
    deadlock that muted the reporter's sessions, broken only by the stall watchdog, five
    seconds after the last audio packet. `cat` cannot stand in for it: it drains both pipes;
    this one jams the video on purpose.
    """
    script = tmp_path / "jamming-ffmpeg"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import os\n"
        "import sys\n"
        "\n"
        "extra = [\n"
        "    int(arg.split(':')[1])\n"
        "    for arg in sys.argv[1:]\n"
        "    if arg.startswith('pipe:') and arg not in ('pipe:0', 'pipe:1')\n"
        "]\n"
        "audio = b''\n"
        "for fd in extra:\n"
        "    while True:\n"
        "        chunk = os.read(fd, 65536)\n"
        "        if not chunk:\n"
        "            break\n"
        "        audio += chunk\n"
        "with open(sys.argv[0] + '.audio', 'wb') as handle:\n"
        "    handle.write(audio)\n"
    )
    script.chmod(0o755)
    return str(script), Path(f"{script}.audio")


def test_a_full_video_stdin_must_not_starve_the_audio_pipe(vtm, jamming_ffmpeg, caplog) -> None:
    """The 0.1.13 deadlock, end to end.

    FFmpeg probes the video input before it opens the audio one, so the audio's wallclock
    starts late and the interleaver asks for the next audio packet before it drains the
    video: the video stdin fills up, the single pump thread parks writing it, the audio
    pipe runs dry, and FFmpeg waits on the empty pipe -- a cycle only the stall watchdog
    can break, and it breaks it by ending the audio, which is the muted session the
    reporter saw. The stdin write must never park the pump: the video to FFmpeg goes
    through the same bounded, non-blocking queue as the audio, and a jammed stdin
    degrades to counted drops instead of a mute.
    """
    caplog.set_level(logging.INFO)
    ffmpeg_path, audio_file = jamming_ffmpeg
    unit = bytes(range(200)) + b"\xaa" * 56
    # enough video to fill the OS stdin (~64 KiB) several times over: a blocking write
    # parks the pump before half the audio has been served, and the audio packets behind
    # the parked write never reach the pipe the jammed remux is reading
    packets = [video(rtp_packet(SPS_PAYLOAD, payload_type=96))]
    for index in range(90):
        packets.append(
            video(rtp_packet(b"\x41\x9a\x00" + bytes([index]) + b"\xaa" * 1090, payload_type=96))
        )
        if index % 2 == 0:
            packets.append(video(audio_packet(unit + bytes([index]))))
    vtm(packets, silent_after=False)
    session = CloudSession(object(), "BB1234567", ffmpeg_path=ffmpeg_path, first_video_timeout=0)

    thread, errors = run_in_thread(session, Sink())
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive(), (
        "the pump is parked writing the full stdin; the session cannot end"
    )
    assert errors == []
    served = audio_file.read_bytes()
    assert served == b"".join(
        adts_frame(unit + bytes([index])) for index in range(0, 90, 2)
    ), "every AU has to reach the pipe even while the video stdin is jammed"
    assert not [line for line in _diagnostic_lines(caplog) if "nothing from the camera" in line]


def test_video_over_the_queue_bound_drops_the_oldest_and_says_so(
    vtm, jamming_ffmpeg, caplog, monkeypatch
) -> None:
    """The bound is a degradation, and a degradation nobody can see is a bug.

    A stdin this far behind is a stalled consumer, and the queue cannot hold the camera's
    video forever: the oldest chunks are dropped -- whole, never split -- and the session
    says how many. The audio is the other half of the contract: its packets sit in the
    stream behind the video ones, so they must keep flowing while the video is being
    dropped.
    """
    caplog.set_level(logging.WARNING)
    monkeypatch.setattr(pipes_module, "_VIDEO_PENDING_BYTES", 64 * 1024)
    ffmpeg_path, audio_file = jamming_ffmpeg
    unit = bytes(range(200)) + b"\xaa" * 56
    packets = [video(rtp_packet(SPS_PAYLOAD, payload_type=96))]
    for index in range(90):
        packets.append(
            video(rtp_packet(b"\x41\x9a\x00" + bytes([index]) + b"\xaa" * 1090, payload_type=96))
        )
        if index % 2 == 0:
            packets.append(video(audio_packet(unit + bytes([index]))))
    vtm(packets, silent_after=False)
    session = CloudSession(object(), "BB1234567", ffmpeg_path=ffmpeg_path, first_video_timeout=0)

    thread, errors = run_in_thread(session, Sink())
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive()
    assert errors == []
    served = audio_file.read_bytes()
    assert served == b"".join(
        adts_frame(unit + bytes([index])) for index in range(0, 90, 2)
    ), "the audio keeps flowing while the video queue is dropping"
    line = next(
        line for line in _diagnostic_lines(caplog) if "never reached FFmpeg" in line
    )
    assert "dropped" in line and "chunks" in line


def test_the_window_reads_on_until_a_late_audio_payload_arrives(vtm, two_input_ffmpeg) -> None:
    """What the window is for: the codec is named in the first packets, the audio starts a few
    packets later, and the session keeps reading until it does. Reading on is the whole reason
    an RTP session can carry audio at all -- FFmpeg has to be told about the second input before
    it starts, and it cannot be told about a stream nobody has seen yet."""
    ffmpeg_path, _, audio_file = two_input_ffmpeg
    unit = bytes(range(64))
    packets = [video(rtp_packet(SPS_PAYLOAD, payload_type=96))]
    packets += [
        video(rtp_packet(b"\x41\x9a\x00" + bytes(index), payload_type=96))
        for index in range(7)
    ]
    vtm([*packets, video(audio_packet(unit))], silent_after=False)
    session = CloudSession(object(), "BB1234567", ffmpeg_path=ffmpeg_path, first_video_timeout=0)

    thread, errors = run_in_thread(session, Sink())
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive()
    assert errors == []
    assert audio_file.read_bytes() == adts_frame(unit)


def test_audio_that_starts_past_the_window_is_measured_not_guessed(
    vtm, two_input_ffmpeg, caplog
) -> None:
    """The window is one number, and when it is too short the session has to say what it
    missed: the time the second payload type's media actually started, beside the window it was
    given. A stream served without audio and a log that does not explain it is a number nobody
    can correct -- which is the one thing the local shape of this path has to get right."""
    caplog.set_level(logging.INFO)
    ffmpeg_path, _, audio_file = two_input_ffmpeg
    packets = [video(rtp_packet(SPS_PAYLOAD, payload_type=96))]
    packets += [
        video(rtp_packet(b"\x41\x9a\x00" + bytes(index), payload_type=96)) for index in range(10)
    ]
    packets.append(video(audio_packet(bytes(range(32)))))
    made = vtm(packets, stream_class=SlowVtmStream)
    session = CloudSession(
        object(),
        "BB1234567",
        ffmpeg_path=ffmpeg_path,
        first_video_timeout=0,
        audio_window=0.05,
    )

    thread, errors = run_in_thread(session, Sink())
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive()
    assert errors == []
    assert made["stream"].iterating.wait(SETTLE)
    assert audio_file.read_bytes() == b"", "the audio was never handed to FFmpeg"
    line = next(line for line in _diagnostic_lines(caplog) if "carried media, first at" in line)
    assert "PT104" in line
    assert "started after the 0.05s audio window closed" in line


def test_a_zero_audio_window_reads_no_further() -> None:
    """Zero is off, and off has to mean no read as well as no audio: the window is the only
    thing that makes a session wait for a payload it may never get, so `0` has to remove the
    wait rather than merely ignore what it finds."""
    session = CloudSession(object(), "BB1234567", audio_window=0)

    def never_read():
        raise AssertionError("the session read past the prefix with the window off")
        yield  # pragma: no cover - makes this a generator

    plan = session._with_audio(_video_plan("h264"), never_read())

    assert plan.audio_payload_type is None
    assert plan.packets == ()


def test_an_mpeg_ps_session_does_not_read_on_for_audio() -> None:
    """The window belongs to the RTP path. An MPEG-PS session carries whatever it carries and
    is not made to wait for a second payload type it was never going to be asked about -- the
    latency is only ever bought where the question can arise, and it is bought before FFmpeg
    exists, which is what makes it expensive."""
    session = CloudSession(object(), "BB1234567", audio_window=10.0)
    stream = BareStream([video(PS_PACKET) for _ in range(20)])

    plan, _ = session._read_prefix(stream)

    assert plan.transport == "MPEG_PS"
    assert plan.codec is None
    assert plan.audio_payload_type is None
    assert len(plan.packets) == session_module._PREFIX_PACKETS


def _clocked(clock: list[float], step: float, packets: list[FakePacket]):
    """Hand packets over while pushing the injected clock forward, so a deadline is reachable."""
    for packet in packets:
        clock[0] += step
        yield packet


def test_a_control_packet_cannot_extend_the_audio_window() -> None:
    """A camera that has stopped sending media still sends keepalives, and every one of them
    used to skip the deadline -- so the window could not close while control traffic lasted,
    with the no-video budget already disarmed by the video it had seen and a socket that was
    never idle long enough to time out. The deadline is checked for every packet now."""
    clock = [100.0]
    session = CloudSession(object(), "BB1234567", audio_window=0.5, monotonic=lambda: clock[0])
    packets = [
        control(b"keepalive"),
        control(b"keepalive"),
        video(rtp_packet(SPS_PAYLOAD, payload_type=96)),
        video(audio_packet(bytes(8))),
    ]

    plan = session._with_audio(_video_plan("h264"), _clocked(clock, 0.3, packets))

    assert plan.audio_payload_type is None, "the window closed before the audio was reached"
    assert plan.packets == (), "a control packet is not a body to replay"


def test_a_stalled_audio_input_is_ended_so_the_video_keeps_flowing(monkeypatch) -> None:
    """FFmpeg reads a packet from every input before it muxes any, so an audio input the camera
    has stopped feeding is not silence to it: its demuxer thread blocks in `read`, the muxer
    waits behind that stream and the session produces nothing at all while the camera keeps
    streaming. A stack sample of the stalled process sits in `read` on the audio descriptor, and
    the write end being closed is what brings the video back. Hence the guard, and hence the
    price stated with it: from here on this session has no sound."""
    monkeypatch.setattr(session_module, "_AUDIO_STALL_POLL", 0.01)
    clock = [100.0]
    audio = io.BytesIO()
    sinks = session_module._Sinks(
        video=io.BytesIO(),
        depacketizer=None,
        audio=audio,
        audio_depacketizer=AacHbrDepacketizer(payload_type=104),
        now=lambda: clock[0],
    )
    session = CloudSession(object(), "BB1234567", monotonic=lambda: clock[0])
    stop = threading.Event()
    watcher = threading.Thread(  # noqa: S101 - the assertions below are the point
        target=session._watch_audio_stall, args=(sinks, stop), daemon=True
    )
    watcher.start()
    try:
        time.sleep(0.05)
        assert sinks.audio is not None, "the clock starts with the input, not at the epoch"

        clock[0] += 1.0
        time.sleep(0.05)
        assert sinks.audio is not None, "a second of silence is a pause, not a stall"

        clock[0] += session_module._AUDIO_STALL_SECONDS + 1
        deadline = time.monotonic() + SETTLE
        while time.monotonic() < deadline and sinks.audio is not None:
            time.sleep(0.01)
    finally:
        stop.set()
        watcher.join(timeout=SETTLE)

    assert sinks.audio is None, "the input is given up rather than left to block FFmpeg"
    assert audio.closed
    assert sinks.owns_audio(audio_packet(bytes(8))) is False, (
        "with the input gone its packets belong to the video depacketizer's skip count, as they "
        "did before this path existed"
    )
    assert session._audio_ended_at is not None


class BlockedConsumer:
    """A consumer that stops accepting bytes, which is what a stalled FFmpeg looks like."""

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.released = threading.Event()

    def write(self, chunk: bytes) -> int:
        self.entered.set()
        self.released.wait(SETTLE)
        return len(chunk)

    def flush(self) -> None:
        return None


def test_the_watchdog_gives_the_audio_up_while_the_pump_is_blocked(monkeypatch) -> None:
    """Why the decision is a thread and not a check in the pump's loop.

    The pump is the thread that would make it, and it is blocked in `stdin.write` by the time
    the decision is due: FFmpeg stops draining the video pipe as soon as its audio demuxer starts
    waiting, and a pipe holds well under a second of a 1080p stream -- measured, 1 Mbit/s of
    video stopped the writer 1.6 s after the audio did. A check between packets would therefore
    never run, which is exactly the shape the first version of this guard had.
    """
    monkeypatch.setattr(session_module, "_AUDIO_STALL_POLL", 0.01)
    clock = [100.0]
    audio = io.BytesIO()
    consumer = BlockedConsumer()
    sinks = session_module._Sinks(
        video=consumer,
        depacketizer=None,
        audio=audio,
        audio_depacketizer=AacHbrDepacketizer(payload_type=104),
        now=lambda: clock[0],
    )
    session = CloudSession(object(), "BB1234567", monotonic=lambda: clock[0])
    stop = threading.Event()
    watcher = threading.Thread(target=session._watch_audio_stall, args=(sinks, stop), daemon=True)
    pump = threading.Thread(target=sinks.feed, args=(b"\x41\x9a\x00\x01",), daemon=True)
    watcher.start()
    pump.start()
    try:
        assert consumer.entered.wait(SETTLE), "the pump never reached the blocked write"
        clock[0] += session_module._AUDIO_STALL_SECONDS + 1
        deadline = time.monotonic() + SETTLE
        while time.monotonic() < deadline and sinks.audio is not None:
            time.sleep(0.01)
        assert audio.closed, "the watchdog has to act while the writer cannot"
    finally:
        consumer.released.set()
        stop.set()
        pump.join(timeout=SETTLE)
        watcher.join(timeout=SETTLE)


def test_giving_the_audio_up_mid_packet_loses_frames_not_the_session(monkeypatch) -> None:
    """The watchdog can fire between `owns_audio` and the write, and that has to cost a frame.

    `owns_audio` checks that the input is there, and the write used to look at the attribute
    again -- with the whole Access Unit parse in between. A give-up landing there raised
    `AttributeError` on `None`, which is neither an OSError nor a ValueError: it escaped the
    guard, reached the pump's `except Exception` and ended the session with a spurious error at
    exactly the moment the watchdog was rescuing it. The reference is bound once now.
    """
    audio = io.BytesIO()
    sinks = session_module._Sinks(
        video=io.BytesIO(),
        depacketizer=None,
        audio=audio,
        audio_depacketizer=AacHbrDepacketizer(payload_type=104),
    )
    parse = sinks.audio_depacketizer.feed

    def parse_then_give_up(body: bytes) -> bytes:
        frames = parse(body)
        sinks.give_up_audio()  # the watchdog, between the parse and the write
        return frames

    monkeypatch.setattr(sinks.audio_depacketizer, "feed", parse_then_give_up)

    sinks.feed(audio_packet(bytes(8)))  # must not raise

    assert sinks.audio is None
    assert audio.closed
    assert sinks.dropped_audio_bytes == len(adts_frame(bytes(8))), (
        "the frames the give-up orphaned are counted, not vanished"
    )


def cpe_packet(size: int = 32) -> bytes:
    """An audio packet whose Access Unit opens with a channel pair element: stereo audio."""
    return audio_packet(bytes([0b001_00000]) + bytes(size - 1))


def test_the_channel_count_is_read_from_the_camera_s_own_bytes(vtm, two_input_ffmpeg, caplog):
    """The sample rate is not in the payload, so the config has to come from the family's SDP
    convention -- but the channel count is readable: an Access Unit opens with its element id.
    A stereo camera whose stream is framed with the mono default comes out of the mux as a
    broken pair of channels, and no amount of convention prevents that. The bytes do."""
    caplog.set_level(logging.INFO)
    ffmpeg_path, _, audio_file = two_input_ffmpeg
    unit = bytes([0b001_00000]) + bytes(255)
    vtm(
        [
            video(rtp_packet(SPS_PAYLOAD, payload_type=96)),
            video(cpe_packet(256)),
            video(cpe_packet(256)),
        ],
        silent_after=False,
    )
    session = CloudSession(object(), "BB1234567", ffmpeg_path=ffmpeg_path, first_video_timeout=0)

    thread, errors = run_in_thread(session, Sink())
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive()
    assert errors == []
    assert audio_file.read_bytes() == adts_frame(unit, 0x1410) * 2, (
        "the ADTS frames declare the stereo the Access Units actually carry"
    )
    line = next(line for line in _diagnostic_lines(caplog) if " audio:" in line)
    assert "config=0x1410" in line
    assert "AAC-LC, 16000 Hz, 2 channels" in line
    assert "channels read from the stream" in line


def test_a_primer_fill_element_does_not_decide_the_channel_count(
    vtm, two_input_ffmpeg, caplog
) -> None:
    """FFmpeg's own AAC encoder opens a stream with a fill element that names no channel, so a
    reading taken from the first Access Unit alone would say "no channels" on an ordinary
    stereo stream. The scan keeps looking through the packets the session already parsed."""
    caplog.set_level(logging.INFO)
    ffmpeg_path, _, audio_file = two_input_ffmpeg
    primer = bytes([0b110_00000]) + bytes(63)
    stereo = bytes([0b001_00000]) + bytes(63)
    vtm(
        [
            video(rtp_packet(SPS_PAYLOAD, payload_type=96)),
            video(audio_packet(primer)),
            video(audio_packet(stereo)),
        ],
        silent_after=False,
    )
    session = CloudSession(object(), "BB1234567", ffmpeg_path=ffmpeg_path, first_video_timeout=0)

    thread, errors = run_in_thread(session, Sink())
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive()
    assert errors == []
    assert audio_file.read_bytes() == (
        adts_frame(primer, 0x1410) + adts_frame(stereo, 0x1410)
    ), "both frames declare the stereo the second Access Unit named"
    line = next(line for line in _diagnostic_lines(caplog) if " audio:" in line)
    assert "channels read from the stream" in line, "the second Access Unit is the one that says"


def test_a_channel_count_nothing_in_the_prefix_names_is_declared_as_a_default(
    vtm, two_input_ffmpeg, caplog
) -> None:
    """When no Access Unit in the prefix names a channel, the session uses the family's default
    -- and says so, because four hex digits otherwise look the same whether they were read from
    the camera or assumed on its behalf."""
    caplog.set_level(logging.INFO)
    ffmpeg_path, _, audio_file = two_input_ffmpeg
    primer = bytes([0b110_00000]) + bytes(63)
    vtm(
        [video(rtp_packet(SPS_PAYLOAD, payload_type=96)), video(audio_packet(primer))],
        silent_after=False,
    )
    session = CloudSession(object(), "BB1234567", ffmpeg_path=ffmpeg_path, first_video_timeout=0)

    thread, errors = run_in_thread(session, Sink())
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive()
    assert errors == []
    assert audio_file.read_bytes() == adts_frame(primer)  # the mono default, unchanged
    line = next(line for line in _diagnostic_lines(caplog) if " audio:" in line)
    assert "config=0x1408" in line
    assert "channels from the family default" in line


def test_the_cadence_is_measured_from_the_packets_not_assumed() -> None:
    """The rate is the one part of the config nothing in the payload carries, so it stays the
    family's 16 kHz -- and the log has to carry the reading that confirms or contradicts it,
    which is the interval between the packets the session actually received."""
    clock = [100.0]
    session = CloudSession(object(), "BB1234567", monotonic=lambda: clock[0])
    for _ in range(3):
        session._accept(FakePacket(channel=VtmChannel.STREAM, body=audio_packet(bytes(8))))
        clock[0] += 0.064

    cadence = session._packet_cadence(104)

    assert "3 packet(s) over 0.1s" in cadence
    assert "64.0 ms each" in cadence
    assert "16.0 kHz" in cadence


def test_a_cadence_needs_more_than_one_packet_to_mean_anything() -> None:
    session = CloudSession(object(), "BB1234567")

    assert session._packet_cadence(104) == ""
    session._accept(FakePacket(channel=VtmChannel.STREAM, body=audio_packet(bytes(8))))
    assert session._packet_cadence(104) == ""


def test_the_window_reads_on_until_the_audio_says_what_it_is(
    vtm, two_input_ffmpeg, caplog
) -> None:
    """Finding the audio and knowing what it is are two questions, and the first answer is not
    the second: the packet that ends the wait can be the one that says nothing about channels.
    The window keeps reading until an Access Unit names one, which is what makes the channel
    count a reading rather than a default on a camera whose first frame is a fill element."""
    caplog.set_level(logging.INFO)
    ffmpeg_path, _, audio_file = two_input_ffmpeg
    primer = bytes([0b110_00000]) + bytes(63)
    stereo = bytes([0b001_00000]) + bytes(63)
    packets = [video(rtp_packet(SPS_PAYLOAD, payload_type=96))]
    packets += [
        video(rtp_packet(b"\x41\x9a\x00" + bytes(index), payload_type=96)) for index in range(7)
    ]
    vtm(
        [*packets, video(audio_packet(primer)), video(audio_packet(stereo))],
        silent_after=False,
    )
    session = CloudSession(object(), "BB1234567", ffmpeg_path=ffmpeg_path, first_video_timeout=0)

    thread, errors = run_in_thread(session, Sink())
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive()
    assert errors == []
    assert audio_file.read_bytes() == (
        adts_frame(primer, 0x1410) + adts_frame(stereo, 0x1410)
    )
    line = next(line for line in _diagnostic_lines(caplog) if " audio:" in line)
    assert "channels read from the stream" in line


def test_audio_in_the_prefix_reads_on_when_its_first_frame_names_no_channel(
    vtm, two_input_ffmpeg, caplog
) -> None:
    """The fast path is not allowed to skip the reading.

    When the audio is already inside the eight packets the demuxer is chosen from, there is
    nothing to wait for -- but "it is here" and "we know what it is" are two questions, and
    returning on the first one locks the family's mono default into a session whose *second*
    Access Unit says stereo. Timing decides which of the two paths is taken, and it must not
    decide the answer.
    """
    caplog.set_level(logging.INFO)
    ffmpeg_path, _, audio_file = two_input_ffmpeg
    primer = bytes([0b110_00000]) + bytes(63)
    stereo = bytes([0b001_00000]) + bytes(63)
    packets = [video(rtp_packet(SPS_PAYLOAD, payload_type=96))]
    packets += [
        video(rtp_packet(b"\x41\x9a\x00" + bytes(index), payload_type=96)) for index in range(6)
    ]
    # Seven video packets and the audio's first frame: the audio is in the prefix, and the only
    # Access Unit in that prefix names no channel.
    vtm(
        [*packets, video(audio_packet(primer)), video(audio_packet(stereo))],
        silent_after=False,
    )
    session = CloudSession(object(), "BB1234567", ffmpeg_path=ffmpeg_path, first_video_timeout=0)

    thread, errors = run_in_thread(session, Sink())
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive()
    assert errors == []
    assert audio_file.read_bytes() == (
        adts_frame(primer, 0x1410) + adts_frame(stereo, 0x1410)
    )
    line = next(line for line in _diagnostic_lines(caplog) if " audio:" in line)
    assert "config=0x1410" in line
    assert "channels read from the stream" in line


def test_a_second_video_stream_is_not_reported_as_a_sample_rate() -> None:
    """The interval between packets is a fact for any payload type; the sample rate it implies
    is a reading of AAC frames and of nothing else. A second video stream at 25 packets a second
    has a 40 ms interval, and the plausibility guard cannot tell it from a sample rate -- so the
    inference is not printed for a type that is only known to have carried media."""
    session = CloudSession(object(), "BB1234567")
    # Twenty-six packets over a second: twenty-five gaps of 40 ms, which is 25 packets a second.
    session._media[113] = session_module._MediaSpan(first=100.0, last=101.0, packets=26)

    measured = session._packet_cadence(113, audio=False)

    assert "40.0 ms each" in measured
    assert "kHz" not in measured, "nothing there says these are AAC frames"
    assert "kHz" in session._packet_cadence(113), "on the real audio stream the reading is made"


def bulk_audio_packet(units: int = 2, unit_bytes: int = 8180) -> bytes:
    """An audio packet carrying the largest Access Units the AU header can describe.

    Two of them, so one packet is ~16 KiB of ADTS: seven of these are more than a pipe holds,
    which is the shape that parks a writer on the audio pipe.
    """
    section = (units * 16).to_bytes(2, "big") + b"".join(
        ((unit_bytes << 3) | index).to_bytes(2, "big") for index in range(units)
    )
    body = b"".join(bytes([0b001_00000]) + bytes(unit_bytes - 1) for _ in range(units))
    return rtp_packet(section + body, payload_type=104)


@pytest.fixture
def video_first_ffmpeg(tmp_path: Path) -> tuple[str, Path, Path]:
    """A remux that reads the video pipe before the audio one, the way FFmpeg does.

    FFmpeg opens its inputs in order and probes the video input before it opens the audio one at
    all, so this is the order that matters: a session that offers the whole audio buffer first,
    blocking, parks against a reader that is waiting for video, and neither ever moves.
    """
    script = tmp_path / "video-first-ffmpeg"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import os\n"
        "import sys\n"
        "\n"
        "extra = [\n"
        "    int(arg.split(':')[1])\n"
        "    for arg in sys.argv[1:]\n"
        "    if arg.startswith('pipe:') and arg not in ('pipe:0', 'pipe:1')\n"
        "]\n"
        "# The video probe: read it before touching the audio descriptor.\n"
        "video = sys.stdin.buffer.read(65536)\n"
        "audio = b''\n"
        "for fd in extra:\n"
        "    while True:\n"
        "        chunk = os.read(fd, 65536)\n"
        "        if not chunk:\n"
        "            break\n"
        "        audio += chunk\n"
        "video += sys.stdin.buffer.read()\n"
        "for suffix, payload in (('.video', video), ('.audio', audio)):\n"
        "    with open(sys.argv[0] + suffix, 'wb') as handle:\n"
        "        handle.write(payload)\n"
    )
    script.chmod(0o755)
    return str(script), Path(f"{script}.video"), Path(f"{script}.audio")


def test_a_large_audio_buffer_cannot_park_the_session(
    vtm, video_first_ffmpeg, caplog
) -> None:
    """The deadlock the audio-first order could cause, pinned.

    FFmpeg opens the video input first and probes it before it opens the audio one, so a session
    that writes its whole audio buffer before any video parks in `write` against a reader waiting
    for video -- and closing that pipe from the watchdog does not wake a thread already inside
    `write`. Seven 16 KiB audio packets fill a 64 KiB pipe on their own, which is what this feeds:
    the session has to get its video out regardless, and finish.
    """
    caplog.set_level(logging.INFO)
    ffmpeg_path, video_file, audio_file = video_first_ffmpeg
    packets = [video(rtp_packet(SPS_PAYLOAD, payload_type=96))]
    packets += [video(bulk_audio_packet()) for _ in range(7)]
    vtm(packets, silent_after=False)
    session = CloudSession(object(), "BB1234567", ffmpeg_path=ffmpeg_path, first_video_timeout=0)

    started = time.monotonic()
    thread, errors = run_in_thread(session, Sink())
    thread.join(timeout=TEARDOWN_LIMIT)
    elapsed = time.monotonic() - started

    assert not thread.is_alive(), "the session parked: the audio pipe held a reader that waited"
    assert errors == []
    assert elapsed < TEARDOWN_LIMIT
    assert video_file.read_bytes() == START_CODE + SPS_PAYLOAD, "the video still reached FFmpeg"
    # Conserved, not merely positive: what FFmpeg took plus what never got out has to be every
    # byte the depacketizer produced. "Some audio arrived" would pass on half of it, which is the
    # blind spot the session's own count exists to remove.
    produced = 7 * 2 * (7 + 8180)
    assert len(audio_file.read_bytes()) + session._audio_lost == produced
    # And the count has to be *said*, which is what the decision record claims of it: a bare
    # counter nobody prints is the defect this assertion was written after.
    assert any(
        "never reached FFmpeg" in line for line in _diagnostic_lines(caplog)
    ), "the audio that never got out was not reported"


def test_the_audio_pipe_never_parks_and_keeps_what_it_cannot_write() -> None:
    """Nobody reading, 300 KiB offered: every call returns, and nothing is lost unaccounted for.

    The bound is what makes that true of a long session too: past it the OLDEST whole chunks go,
    which is a gap in the audio rather than a corrupted frame, and the count is reported.
    """
    read_fd, write_fd = os.pipe()
    os.set_blocking(read_fd, False)
    pipe = session_module._AudioPipe(write_fd)
    # More than the pipe (64 KiB) and the pending bound together, so the bound has to be reached.
    offered = 400 * 1024
    try:
        for _ in range(400):
            pipe.write(bytes(1024))  # returns every time: that is the whole point
        assert pipe.dropped > 0, "the pending bound was never reached with nobody reading"

        taken = 0
        for _ in range(20):  # alternate: what the pipe frees, the pipe tries again
            try:
                while True:
                    chunk = os.read(read_fd, 65536)
                    if not chunk:
                        break
                    taken += len(chunk)
            except BlockingIOError:
                pass
            pipe.flush()
        assert taken + pipe.dropped == offered, "bytes went missing without being accounted for"
        assert taken > 0, "the pipe never took anything"
    finally:
        pipe.close()
        os.close(read_fd)


def test_an_unserved_payload_type_inside_the_window_is_not_blamed_on_the_window(
    vtm, fake_ffmpeg, caplog
) -> None:
    """The one line whose purpose is to be corrected from says only what was measured.

    A second payload type that starts inside the window and is not AAC-hbr was not dropped for
    want of a longer window, and telling an operator to raise `audio_window` sends them to change
    a number that was never the cause.
    """
    caplog.set_level(logging.INFO)
    not_audio = b"\xff\xf1\x50\x80\x00"  # ADTS-shaped bytes, not an AU header section
    packets = [video(rtp_packet(SPS_PAYLOAD, payload_type=96))]
    packets += [video(rtp_packet(not_audio, payload_type=8)) for _ in range(3)]
    vtm(packets, silent_after=False)
    session = CloudSession(
        object(), "BB1234567", ffmpeg_path=fake_ffmpeg, first_video_timeout=0
    )

    thread, errors = run_in_thread(session, Sink())
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive()
    assert errors == []
    line = next(line for line in _diagnostic_lines(caplog) if "was not served" in line)
    assert "started before the 2s audio window closed" in line, line
    assert "after the" not in line, "a window that was still open is not the cause"


# -- encrypted streams (Video Encryption on) ------------------------------------------
#
# The camera keeps the container framing and the NAL headers clear and encrypts the
# leading 4096 bytes of each NAL body, AES-ECB with the media key zero-padded to 16.
# The fixtures below build exactly that from the real parameter sets the rest of the
# file already uses.

MEDIA_KEY = "ABCDEF"  # noqa: S105 - a test media key
PS_PACK = bytes.fromhex("000001ba2100010001c33367")


def _media_cipher() -> AES:
    return AES.new(MEDIA_KEY.encode().ljust(16, b"\0")[:16], AES.MODE_ECB)


def _encrypted_nal(unit: bytes) -> bytes:
    """One HEVC NAL unit the way a camera with Video Encryption on sends it."""
    body = unit[2:]
    blocks = min(len(body), 4096) // 16
    encrypted_body = (
        _media_cipher().encrypt(body[: blocks * 16]) + body[blocks * 16 :]
        if blocks
        else body
    )
    return START_CODE + unit[:2] + encrypted_body


def _encrypted_ps_bodies() -> list[FakePacket]:
    """A program stream whose HEVC parameter sets are encrypted, in VTM bodies.

    The slice behind the sets is clear, as the camera sends it: only the head of a body
    is ever encrypted, and a slice body this short has none. It is also what closes the
    PPS -- a set only reads once the next start code bounds it.
    """
    annexb = (
        b"".join(_encrypted_nal(unit) for unit in (HEVC_VPS, HEVC_SPS, HEVC_PPS))
        + START_CODE
        + b"\x02\x01\x80"
    )
    pes = (
        b"\x00\x00\x01\xe0"
        + (len(annexb) + 3).to_bytes(2, "big")
        + b"\x80\x00\x00"
        + annexb
    )
    stream = PS_PACK + pes
    size = -(-len(stream) // 4)
    return [
        FakePacket(channel=VtmChannel.ENCRYPTED_STREAM, body=stream[i : i + size])
        for i in range(0, len(stream), size)
    ]


def test_an_encrypted_ps_stream_is_served_decrypted(vtm, fake_ffmpeg) -> None:
    """The sets arrive unreadable and the channel says encrypted; the key makes them read.

    The whole chain has to hold: the prefix is classified as MPEG-PS from its clear
    framing, the unreadable sets send the session to the key, the decrypted sets are what
    gets cached, and FFmpeg receives the stream decrypted.
    """
    vtm(_encrypted_ps_bodies(), silent_after=False)
    session = CloudSession(
        object(),
        "BB1234567",
        ffmpeg_path=fake_ffmpeg,
        first_video_timeout=0,
        media_key=MEDIA_KEY,
    )
    sink = Sink()
    thread, errors = run_in_thread(session, sink)
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive()
    assert errors == []
    # The clear parameter sets reached FFmpeg; the ciphertext did not.
    assert HEVC_VPS in sink.data
    assert HEVC_SPS in sink.data
    assert _media_cipher().encrypt(HEVC_VPS[2:18]) not in sink.data
    # And the cache holds them decrypted, for the joins that come without any.
    cached = parameter_cache.cached_ps("BB1234567")
    assert cached is not None
    assert HEVC_VPS in cached.as_annex_b()
    # The slice's one-byte body is a partial AES block: it rides inside the decryptor
    # until the stream ends, and the teardown flush is what must still deliver it.
    assert bytes(sink.data).endswith(b"\x02\x01\x80"), "the held tail never reached FFmpeg"


def test_an_encrypted_stream_without_a_key_names_the_setting_and_the_option(
    vtm, fake_ffmpeg
) -> None:
    made = vtm(_encrypted_ps_bodies(), silent_after=False)
    session = CloudSession(object(), "BB1234567", ffmpeg_path=fake_ffmpeg, first_video_timeout=0)
    sink = Sink()
    thread, errors = run_in_thread(session, sink)
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive()
    assert len(errors) == 1
    assert "decrypt_encrypted_video" in str(errors[0])
    assert made["stream"].closed


H264_SPS_LONG = (
    b"\x67\x4d\x00\x32\x8d\x8d\x40\x14\x07\x0b\x0b\x0c\x0d\xe1\xe2\xe3\xe4\xe5\xe6"
)


def _encrypted_h264_sps() -> bytes:
    """An H.264 SPS long enough that its profile byte sits inside the first AES block.

    The camera encrypts whole 16-byte blocks of the NAL body, so a set as short as the
    eight-byte one the clear tests use never gets encrypted at all. Real SPSs run
    longer than a block; this one is the shape that makes the clear detection fail and
    the decrypted one succeed.
    """
    body = H264_SPS_LONG[1:]
    return b"\x67" + _media_cipher().encrypt(body[:16]) + body[16:]


def _encrypted_rtp_nal(unit: bytes) -> bytes:
    """One NAL as an RTP payload: the unit itself, no Annex-B start code.

    RTP carries the NAL bare -- the depacketizer adds the delimiter -- so an encrypted
    one is the encrypted NAL with its header left clear, nothing more.
    """
    return _encrypted_nal(unit)[len(START_CODE):]


def test_an_encrypted_h264_rtp_stream_is_named_by_the_key(vtm, fake_ffmpeg) -> None:
    """An H.264 SPS cannot name its codec once encrypted -- its profile byte is body.

    The clear detection finds nothing, so the key tries both header sizes, and the
    candidate whose sets read once decrypted is the codec the plan names.
    """
    sps = _encrypted_h264_sps()
    assert sps != H264_SPS_LONG, "the fixture must carry real ciphertext"
    packets = [
        FakePacket(channel=VtmChannel.ENCRYPTED_STREAM, body=rtp_packet(sps, payload_type=96))
        for _ in range(4)
    ]
    vtm(packets, silent_after=False)
    session = CloudSession(
        object(),
        "BB1234567",
        ffmpeg_path=fake_ffmpeg,
        first_video_timeout=0,
        media_key=MEDIA_KEY,
    )
    sink = Sink()
    thread, errors = run_in_thread(session, sink)
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive()
    assert errors == []
    assert H264_SPS_LONG in sink.data, "the decrypted SPS never reached FFmpeg"
    assert _encrypted_h264_sps() not in sink.data, "ciphertext must not reach FFmpeg"


def test_an_encrypted_h264_rtp_stream_names_a_key_that_does_not_decrypt(
    vtm, fake_ffmpeg, caplog
) -> None:
    """The README promises the log names a key that does not look like the camera's.

    The H.264 path had no such line: an encrypted SPS cannot name its codec (its
    profile byte is body, and encrypted), so with a wrong or stale key the clear
    detection found nothing, the key's own trial refused the stream -- and the
    session fell through to the `mpeg` demuxer saying nothing at all. On the wire
    that read as "no parameter set in the first packets", and the one fix that
    helps -- setting the camera's verification_code -- was never mentioned.
    """
    caplog.set_level(logging.WARNING)
    sps = _encrypted_h264_sps()
    packets = [
        FakePacket(channel=VtmChannel.ENCRYPTED_STREAM, body=rtp_packet(sps, payload_type=96))
        for _ in range(4)
    ]
    vtm(packets, silent_after=False)
    session = CloudSession(
        object(),
        "BB1234567",
        ffmpeg_path=fake_ffmpeg,
        first_video_timeout=0,
        media_key="WRONGKEY",  # noqa: S106 - the point of the test
    )
    sink = Sink()
    thread, errors = run_in_thread(session, sink)
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive()
    assert errors == []
    assert any(
        "does not look like this camera's" in record.getMessage()
        for record in caplog.records
        if record.levelno >= logging.WARNING
    )


def test_a_wrong_key_is_named_even_when_the_camera_streams_on_the_clear_channel(
    vtm, fake_ffmpeg, caplog
) -> None:
    """Some encrypted cameras use the plain STREAM channel, not ENCRYPTED_STREAM.

    Measured on a C6N with Video Encryption on: its packets carry the encrypted
    channel's content over the regular stream channel, so `packet.encrypted` is
    False and the channel flag cannot be what the wrong-key verdict hangs on.
    The parameter-set shapes are the evidence that stands on their own -- a join
    never carries them -- so the verdict reads those, whatever the channel.
    """
    caplog.set_level(logging.WARNING)
    sps = _encrypted_h264_sps()
    packets = [
        FakePacket(channel=VtmChannel.STREAM, body=rtp_packet(sps, payload_type=96))
        for _ in range(4)
    ]
    vtm(packets, silent_after=False)
    session = CloudSession(
        object(),
        "BB1234567",
        ffmpeg_path=fake_ffmpeg,
        first_video_timeout=0,
        media_key="WRONGKEY",  # noqa: S106 - the point of the test
    )
    sink = Sink()
    thread, errors = run_in_thread(session, sink)
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive()
    assert errors == []
    assert any(
        "does not look like this camera's" in record.getMessage()
        for record in caplog.records
        if record.levelno >= logging.WARNING
    )


def test_an_encrypted_hevc_rtp_join_is_decrypted_on_the_cached_sets(
    vtm, fake_ffmpeg
) -> None:
    """The session that opens the stream caches its sets decrypted; a join uses them.

    The join carries slices only, so nothing in its own prefix can prove the key: the
    channel says encrypted and the cache says HEVC, and those two together have to be
    enough to decrypt -- or every join of an encrypted RTP camera serves a clear
    prelude followed by nothing.
    """
    slice_unit = b"\x26\x01\x80" + b"\x55" * 100
    first_packets = [
        FakePacket(
            channel=VtmChannel.ENCRYPTED_STREAM, body=rtp_packet(_encrypted_rtp_nal(unit))
        )
        for unit in (HEVC_VPS, HEVC_SPS, HEVC_PPS, slice_unit)
    ]
    vtm(first_packets, silent_after=False)
    opener = CloudSession(
        object(),
        "RR1234567",
        ffmpeg_path=fake_ffmpeg,
        first_video_timeout=0,
        media_key=MEDIA_KEY,
    )
    sink = Sink()
    thread, _errors = run_in_thread(opener, sink)
    thread.join(timeout=TEARDOWN_LIMIT)
    assert not thread.is_alive()
    # The opener's sets are cached decrypted, or the join has nothing to open on.
    cached = parameter_cache.cached("RR1234567")
    assert cached is not None
    assert HEVC_VPS in cached[2]

    # The join: slices only, nothing readable in its prefix.
    join_packets = [
        FakePacket(
            channel=VtmChannel.ENCRYPTED_STREAM, body=rtp_packet(_encrypted_rtp_nal(slice_unit))
        )
        for _ in range(4)
    ]
    vtm(join_packets, silent_after=False)
    join = CloudSession(
        object(),
        "RR1234567",
        ffmpeg_path=fake_ffmpeg,
        first_video_timeout=0,
        media_key=MEDIA_KEY,
    )
    join_sink = Sink()
    join_thread, join_errors = run_in_thread(join, join_sink)
    join_thread.join(timeout=TEARDOWN_LIMIT)

    assert not join_thread.is_alive()
    assert join_errors == []
    # The cached sets opened the stream, and the slices arrived decrypted behind them.
    assert HEVC_VPS in join_sink.data
    assert slice_unit in join_sink.data, "the encrypted slices were never decrypted"
    assert _encrypted_rtp_nal(slice_unit) not in join_sink.data


def _ps_bodies_of(annexb: bytes, count: int = 4) -> list[FakePacket]:
    """An Annex-B elementary stream wrapped in one video PES, split across VTM bodies."""
    pes = (
        b"\x00\x00\x01\xe0"
        + (len(annexb) + 3).to_bytes(2, "big")
        + b"\x80\x00\x00"
        + annexb
    )
    stream = PS_PACK + pes
    size = -(-len(stream) // count)
    return [
        FakePacket(channel=VtmChannel.ENCRYPTED_STREAM, body=stream[i : i + size])
        for i in range(0, len(stream), size)
    ]


def test_an_encrypted_ps_join_mid_gop_engages_and_caches_the_next_keyframe(
    vtm, fake_ffmpeg
) -> None:
    """The join that carries no sets at all: the channel is the only evidence.

    The prefix is slices, so nothing proves the key -- the encrypted channel and the
    camera's key decide together, decryption starts from the join, and the keyframe
    that follows has to reach the parameter-set inspector decrypted, or this session
    warms no cache and the next join starts as blind as this one.
    """
    slice_unit = b"\x26\x01\x80" + b"\x55" * 100
    join_bodies = _ps_bodies_of(_encrypted_nal(slice_unit), count=2) * 4
    keyframe = _ps_bodies_of(
        b"".join(_encrypted_nal(u) for u in (HEVC_VPS, HEVC_SPS, HEVC_PPS))
        + _encrypted_nal(slice_unit),
        count=2,
    )
    vtm(join_bodies + keyframe, silent_after=False)
    session = CloudSession(
        object(),
        "PJ1234567",
        ffmpeg_path=fake_ffmpeg,
        first_video_timeout=0,
        media_key=MEDIA_KEY,
    )
    sink = Sink()
    thread, errors = run_in_thread(session, sink)
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive()
    assert errors == []
    assert slice_unit in sink.data, "the joined slices were served still encrypted"
    assert _encrypted_nal(slice_unit) not in sink.data
    # The keyframe's sets reached the inspector decrypted, and the cache holds them.
    cached = parameter_cache.cached_ps("PJ1234567")
    assert cached is not None, "the session that engaged never cached the keyframe's sets"
    assert HEVC_VPS in cached.as_annex_b()


def test_an_encrypted_ps_join_asks_for_the_long_ffmpeg_probe(
    vtm, fake_ffmpeg, monkeypatch
) -> None:
    """The set-less encrypted join cannot use the session's wait: FFmpeg keeps the long probe."""
    slice_unit = b"\x26\x01\x80" + b"\x55" * 100
    join_bodies = _ps_bodies_of(_encrypted_nal(slice_unit), count=2) * 4
    vtm(join_bodies, silent_after=False)
    captured: dict[str, object] = {}
    real = session_module.CloudSession._launch_remux

    def spy(self, plan):  # noqa: ANN001, ANN202 - a bound method shape the test spies on
        captured["plan"] = plan
        return real(self, plan)

    monkeypatch.setattr(session_module.CloudSession, "_launch_remux", spy)
    session = CloudSession(
        object(),
        "EK7654321",
        ffmpeg_path=fake_ffmpeg,
        first_video_timeout=0,
        media_key=MEDIA_KEY,
    )
    thread, errors = run_in_thread(session, Sink())
    thread.join(timeout=TEARDOWN_LIMIT)

    assert errors == []
    plan = captured["plan"]
    assert plan.long_probe is True


def test_a_key_that_failed_the_prefix_trial_is_not_engaged_mid_stream(
    vtm, fake_ffmpeg
) -> None:
    """A wrong key names itself once, at the trial -- and never decrypts with it.

    Engaging the same key a function call later would corrupt a stream that was being
    served as it arrived: the trial's refusal is a verdict about the key, and the
    mid-stream observer has to respect it.
    """
    bodies = _encrypted_ps_bodies()
    vtm(bodies, silent_after=False)
    session = CloudSession(
        object(),
        "BB1234567",
        ffmpeg_path=fake_ffmpeg,
        first_video_timeout=0,
        media_key="WRONGKEY",  # noqa: S106 - the point of the test
    )
    sink = Sink()
    thread, errors = run_in_thread(session, sink)
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive()
    assert errors == []
    assert session._ps_decryptor is None, "a refused key must not be engaged later"
    # Served as it arrived: the ciphertext is what the consumer got.
    assert bytes(sink.data) == b"".join(body.body for body in bodies)


def _overshadowed_ps_bodies() -> list[FakePacket]:
    """The camera's real layout: each set its own PES, the IDR a PES of its own.

    The IDR PES is far larger than the eight packets the prefix reads, exactly as
    the camera's sixty-odd-kilobyte keyframe is against its own prefix: the start
    code that would close the PPS sits in packets the prefix never reaches. Only
    closing the last NAL at the end of the prefix reads the third set, and this
    fixture is the regression for the key that was tried and refused on a stream
    it had already decrypted.
    """
    def pes(payload: bytes) -> bytes:
        return (
            b"\x00\x00\x01\xe0"
            + (len(payload) + 3).to_bytes(2, "big")
            + b"\x80\x00\x00"
            + payload
        )

    idr = START_CODE + b"\x26\x01" + b"\x66" * 900
    stream = (
        PS_PACK
        + pes(_encrypted_nal(HEVC_VPS))
        + pes(_encrypted_nal(HEVC_SPS))
        + pes(_encrypted_nal(HEVC_PPS))
        + pes(idr)
    )
    size = 24  # small enough that eight packets end deep inside the IDR's PES
    return [
        FakePacket(channel=VtmChannel.ENCRYPTED_STREAM, body=stream[i : i + size])
        for i in range(0, len(stream), size)
    ]


def test_an_encrypted_ps_stream_whose_idr_pes_outlives_the_prefix_still_engages(
    vtm, fake_ffmpeg
) -> None:
    """The trial closes the prefix's last NAL; a set is not refused for its delimiter.

    The camera sends its IDR in a PES whose declared length exceeds the whole prefix,
    which leaves the PPS waiting for a start code inside it. Without closing the
    inspection at the end of the prefix, a correct key is tried and refused with a
    stream that says nothing was found at all.
    """
    vtm(_overshadowed_ps_bodies(), silent_after=False)
    session = CloudSession(
        object(),
        "BB1234567",
        ffmpeg_path=fake_ffmpeg,
        first_video_timeout=0,
        media_key=MEDIA_KEY,
    )
    sink = Sink()
    thread, errors = run_in_thread(session, sink)
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive()
    assert errors == []

    def elementary(data: bytes) -> bytes:
        """FFmpeg's own view: PES headers stripped, payloads joined in order.

        A set this stream keeps its own PES is contiguous here and nowhere else --
        its body continues past the next PES header, and the served PS carries
        that header between its halves.
        """
        out = bytearray()
        i = 0
        while i + 6 <= len(data):
            if data[i : i + 4] == PS_PACK:
                i += len(PS_PACK)
            elif data[i : i + 4] == b"\x00\x00\x01\xe0":
                length = int.from_bytes(data[i + 4 : i + 6], "big") - 3
                out += data[i + 9 : i + 9 + length]
                i += 9 + length
            else:
                out += data[i : i + 1]
                i += 1
        return bytes(out)

    # The clear parameter sets reached FFmpeg: the trial engaged on them.
    es = elementary(sink.data)
    assert HEVC_VPS in es
    assert HEVC_SPS in es
    assert HEVC_PPS in es
    assert _media_cipher().encrypt(HEVC_VPS[2:18]) not in es


def test_a_wrong_media_key_ends_the_session_instead_of_wedging_it(
    vtm, fake_ffmpeg
) -> None:
    """Regression: the wrong-key case used to spin `_decrypt_rtp_prefix` forever.

    The walk's `continue` skipped its own advance, so the exact case the function
    exists for -- parameter sets that do not read under the stored key -- pinned
    the run thread on the same bytes at 100% CPU until the add-on was restarted.
    The advance now precedes the decision, and the refusal is final.
    """
    packets = [
        FakePacket(
            channel=VtmChannel.ENCRYPTED_STREAM, body=rtp_packet(_encrypted_rtp_nal(unit))
        )
        for unit in (HEVC_VPS, HEVC_SPS, HEVC_PPS)
    ]
    vtm(packets, silent_after=False)
    session = CloudSession(
        object(),
        "WW1234567",
        ffmpeg_path=fake_ffmpeg,
        first_video_timeout=0,
        media_key="WRONGKEY",  # noqa: S106 - the point of the test
    )
    sink = Sink()
    thread, errors = run_in_thread(session, sink)
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive(), "the wrong-key walk never returned"
    assert errors == []


def test_audio_frames_offered_after_close_are_counted_as_dropped() -> None:
    """Regression: a frame handed over as the pipe closed vanished uncounted.

    `dropped` is the number the session's audio report reads, and it must count
    every byte that never reached FFmpeg -- including the ones a feed offered
    after the stall watchdog had already closed the pipe.
    """
    read_end, write_end = os.pipe()
    try:
        pipe = pipes_module._AudioPipe(write_end)
        pipe.close()
        pipe.write(b"abcde")
        assert pipe.dropped == 5
    finally:
        os.close(read_end)


# -- adversarial round 0.3.5: the encrypted-RTP verdict and the teardown edge --------------


def test_an_encrypted_hevc_stream_without_a_key_is_named_and_not_cached(
    vtm, fake_ffmpeg, caplog
) -> None:
    """The no-key branch of the RTP path owes the same honesty the MPEG-PS path gives.

    A C6N with Video Encryption on streams its encrypted content over the plain
    STREAM channel, so the packet-level refusal never fires; the sets do not read,
    and before 0.3.5 the session served ciphertext as `hevc` saying nothing, and
    cached the unreadable sets for every later join. The MPEG-PS path already
    names Video Encryption in exactly this case; the README promises it for the
    encrypted stream in general.
    """
    caplog.set_level(logging.WARNING)
    packets = [
        FakePacket(channel=VtmChannel.STREAM, body=rtp_packet(_encrypted_rtp_nal(unit)))
        for unit in (HEVC_VPS, HEVC_SPS, HEVC_PPS)
    ] + [
        FakePacket(channel=VtmChannel.STREAM, body=rtp_packet(b"\x26\x01\x80" + b"\x55" * 100))
        for _ in range(4)
    ]
    vtm(packets, silent_after=False)
    session = CloudSession(
        object(),
        "NN1234567",
        ffmpeg_path=fake_ffmpeg,
        first_video_timeout=0,
        media_key=None,
    )
    sink = Sink()
    thread, errors = run_in_thread(session, sink)
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive()
    assert errors == []
    assert any(
        "Video Encryption" in record.getMessage()
        for record in caplog.records
        if record.levelno >= logging.WARNING
    ), "an encrypted stream without a key must name Video Encryption"
    assert parameter_cache.cached("NN1234567") is None, (
        "unreadable parameter sets must not be cached for later joins"
    )


def test_a_hevc_filler_does_not_name_a_wrong_key(vtm, fake_ffmpeg, caplog) -> None:
    """A filler-data NAL (type 36, bytes 48 01...) is not an H.264 PPS claim.

    The claim check decides between a wrong key and a mid-GOP join. Its H.264
    reading accepted byte0 alone, and 0x48 & 0x1F is 8, a PPS -- so one filler
    NAL in an encrypted HEVC join made the session log a wrong-key verdict and
    refuse the join the cache exists for. The codec detection itself refuses a
    bare PPS for exactly this collision; the claim check must not be weaker.
    """
    caplog.set_level(logging.WARNING)
    filler = b"\x48\x01\x80" + b"\xaa" * 8
    packets = [
        FakePacket(
            channel=VtmChannel.ENCRYPTED_STREAM,
            body=rtp_packet(b"\x26\x01\x80" + b"\x55" * 100),
        ),
        FakePacket(channel=VtmChannel.ENCRYPTED_STREAM, body=rtp_packet(filler)),
        FakePacket(
            channel=VtmChannel.ENCRYPTED_STREAM,
            body=rtp_packet(b"\x02\x01\x80" + b"\x66" * 60),
        ),
    ]
    vtm(packets, silent_after=False)
    session = CloudSession(
        object(),
        "FF1234567",
        ffmpeg_path=fake_ffmpeg,
        first_video_timeout=0,
        media_key="WRONGKEY",  # noqa: S106 - the point of the test
    )
    sink = Sink()
    thread, errors = run_in_thread(session, sink)
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive()
    assert errors == []
    assert not any(
        "does not look like this camera's" in record.getMessage()
        for record in caplog.records
        if record.levelno >= logging.WARNING
    ), "a filler NAL in a join must not read as a wrong key"
    assert any(
        "carries an H.264 or HEVC parameter set" in record.getMessage()
        for record in caplog.records
        if record.levelno >= logging.WARNING
    ), "the join falls through to the no-parameter-set verdict, not a refusal"


def test_a_fallback_payload_type_never_names_the_audio(fake_ffmpeg) -> None:
    """The payload-type fallback's evidence cannot include the audio's bodies.

    When every parameter set is fragmented across bodies, `_decrypt_rtp_prefix`
    falls back to the types of the bodies the depacketizer read -- and an AU
    header section reads as a whole unit under any codec, so an audio body put
    its payload type forward as the video's. A depacketizer built on it skips
    every video packet: the join would serve the cached prelude and nothing else.
    """
    sps = _encrypted_h264_sps()
    half = 1 + (len(sps) - 1) // 2
    # FU-A fragments carry the NAL body only; the header byte is reconstructed
    # from the FU indicator, which is what makes the reassembled set read whole.
    fragmented_sps = (
        rtp_packet(b"\x7c\x87" + sps[1:half], payload_type=96),
        rtp_packet(b"\x7c\x47" + sps[half:], payload_type=96),
    )
    unit = bytes(32)
    audio_headers = ((len(unit) << 3) | 0).to_bytes(2, "big")
    audio_body = rtp_packet(
        (2 * 8).to_bytes(2, "big") + audio_headers + unit, payload_type=104
    )
    session = CloudSession(
        object(),
        "AU1234567",
        ffmpeg_path=fake_ffmpeg,
        first_video_timeout=0,
        media_key=MEDIA_KEY,
    )

    found = session._decrypt_rtp_prefix((*fragmented_sps, audio_body))  # noqa: SLF001

    assert found is not None
    assert found[0] == H264
    assert found[1] != 104, "the audio payload type must never be the video's"


def test_an_h264_decrypt_trial_caches_a_complete_prelude(fake_ffmpeg) -> None:
    """RTP-05: the H.264 candidate never collected PPS units -- only an SPS passes
    `_detect_parameter_set`, which takes SPSs alone because 0x48 is also an HEVC filler
    unit -- so the prelude the trial built held kind 7 and never kind 8, the
    completeness check refused it, and the cache write never happened: a later join
    of an encrypted H.264 camera opened on nothing. A successful trial now caches the
    SPS and the PPS beside it, both already decrypted."""
    sps = _encrypted_h264_sps()
    pps = b"\x68\xee\x31\x12"
    session = CloudSession(
        object(),
        "HH1234567",
        ffmpeg_path=fake_ffmpeg,
        first_video_timeout=0,
        media_key=MEDIA_KEY,
    )

    found = session._decrypt_rtp_prefix(  # noqa: SLF001 - the trial is the subject
        (rtp_packet(sps, payload_type=96), rtp_packet(pps, payload_type=96))
    )

    assert found == (H264, 96)
    assert session._rtp_decryptor is not None, "the trial engages the stream's decryption"  # noqa: SLF001
    cached = parameter_cache.cached("HH1234567")
    assert cached is not None, "a successful H.264 trial must populate the cache"
    codec, payload_type, prelude = cached
    assert (codec, payload_type) == (H264, 96)
    assert H264_SPS_LONG in prelude, "the SPS is cached decrypted, not as ciphertext"
    assert pps in prelude, "the PPS is cached beside it, or a join cannot open on it"


def test_prelude_completeness_requires_every_set_a_decoder_opens_on() -> None:
    """H.264 opens on SPS+PPS and HEVC on VPS+SPS+PPS, judged from the units' own
    headers -- a prelude missing any of them makes FFmpeg refuse the join until the
    camera's next keyframe, and slices never complete one, whatever else they carry."""
    assert session_module._prelude_is_complete(
        START_CODE + SPS_PAYLOAD + START_CODE + H264_PPS, H264
    )
    assert not session_module._prelude_is_complete(START_CODE + SPS_PAYLOAD, H264)
    assert not session_module._prelude_is_complete(START_CODE + H264_PPS, H264)

    hevc_sets = START_CODE + HEVC_VPS + START_CODE + HEVC_SPS + START_CODE + HEVC_PPS
    assert session_module._prelude_is_complete(hevc_sets, HEVC)
    assert not session_module._prelude_is_complete(
        START_CODE + HEVC_VPS + START_CODE + HEVC_SPS, HEVC
    )
    assert not session_module._prelude_is_complete(
        START_CODE + b"\x02\x01\x80" + b"\x55" * 8, HEVC
    ), "a slice is not a set, and one alone cannot open a stream"
    assert not session_module._prelude_is_complete(b"", H264)


def test_prelude_completeness_scans_a_hundred_thousand_units_once() -> None:
    """M-7's other half: this scan had the same re-slicing shape as `parameter_sets`,
    and a prelude is the one Annex-B buffer the session builds without a packet-count
    bound on its way in. A hundred thousand units in front of the sets has to be read
    in seconds -- the re-slicing scan copied the remaining bytes once per unit."""
    started = time.monotonic()
    filler = b"".join(START_CODE + b"\x41\x9a\x00" + bytes(24) for _ in range(100_000))
    prelude = START_CODE + SPS_PAYLOAD + START_CODE + H264_PPS + filler

    complete = session_module._prelude_is_complete(prelude, H264)

    elapsed = time.monotonic() - started
    assert complete, "the sets are there, however much slice traffic sits in front of them"
    assert elapsed < 10.0, f"the scan took {elapsed:.1f}s over 100k units"


def test_a_partial_parameter_set_is_not_cached(vtm, fake_ffmpeg) -> None:
    """The prefix can cut a parameter set mid-fragment; a partial prelude must not be cached.

    The MPEG-PS path refuses partial sets (`PsParameterSets.complete`); the RTP
    path cached whatever the prefix held. A join handed a prelude with an SPS and
    no PPS reads `PPS id out of range` until the next keyframe -- the noise the
    completeness check exists to prevent.
    """
    pps_body = b"\x68\xee\x38\x80" + b"\x11" * 8
    packets = [
        FakePacket(channel=VtmChannel.STREAM, body=rtp_packet(SPS_PAYLOAD)),
        FakePacket(
            channel=VtmChannel.STREAM, body=rtp_packet(b"\x7c\x88" + pps_body[:4])
        ),
    ] + [
        FakePacket(
            channel=VtmChannel.STREAM, body=rtp_packet(b"\x65\x88\x00" + b"\x33" * 40)
        )
        for _ in range(6)
    ]
    vtm(packets, silent_after=False)
    session = CloudSession(
        object(),
        "PP1234567",
        ffmpeg_path=fake_ffmpeg,
        first_video_timeout=0,
    )
    sink = Sink()
    thread, errors = run_in_thread(session, sink)
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive()
    assert errors == []
    assert parameter_cache.cached("PP1234567") is None, (
        "a prelude without its PPS must not be served to later joins"
    )


def test_an_mpeg_ts_payload_gets_the_transport_stream_demuxer(fake_ffmpeg) -> None:
    """The classifier knows MPEG-TS by its 188-byte grid; the plan must not throw that away.

    A `MPEG_TS` verdict served with the MPEG-PS demuxer produces nothing, with an
    empty log -- the classifier's stronger evidence is paid for and then dropped.
    """
    ts_packet = bytes([0x47]) + b"\x00" * 187
    session = CloudSession(
        object(),
        "TT1234567",
        ffmpeg_path=fake_ffmpeg,
        first_video_timeout=0,
    )

    plan = session._decide(tuple(ts_packet for _ in range(4)))  # noqa: SLF001

    assert plan.transport == "MPEG_TS"
    assert plan.demuxer == "mpegts"


def test_a_close_cannot_race_the_video_pipe_drain(monkeypatch) -> None:
    """The video pipe's close must not land between the drain's check and its syscall.

    `_AudioPipe` holds a lock and sets its closed flag before the descriptor is
    released, so a close can never race a write into a recycled fd. `_VideoPipe`
    was the one writer without that discipline -- and its descriptor is closed
    by the teardown of a session whose pump may still be draining.
    """
    read_fd, write_fd = os.pipe()
    try:
        wrapper = os.fdopen(write_fd, "wb", buffering=0)
        pipe = pipes_module._VideoPipe(wrapper)
        entered = threading.Event()
        inside = threading.Event()
        original_write = os.write
        violations: list[str] = []

        def slowed(fd: int, data: bytes) -> int:
            if fd == write_fd:
                entered.set()
                if not inside.wait(5):
                    violations.append("the drain never ran")
                if pipe_closed.is_set():
                    violations.append("a write reached the descriptor after close")
                return original_write(fd, data)
            return original_write(fd, data)

        pipe_closed = threading.Event()
        monkeypatch.setattr(os, "write", slowed)
        writer = threading.Thread(target=pipe.write, args=(b"x" * 4096,))
        writer.start()
        assert entered.wait(5), "the drain never reached its syscall"

        def closer() -> None:
            pipe.close()
            pipe_closed.set()

        closing = threading.Thread(target=closer)
        closing.start()
        time.sleep(0.3)
        if pipe_closed.is_set():
            violations.append("close finished while the drain held the descriptor")
        inside.set()
        writer.join(timeout=5)
        closing.join(timeout=5)
        monkeypatch.setattr(os, "write", original_write)

        assert violations == []
        assert pipe_closed.is_set()
    finally:
        os.close(read_fd)


def test_reap_closes_the_video_pipe_rather_than_the_bare_descriptor() -> None:
    """A wedged pump must find the pipe closed, not just the fd underneath it.

    The pump survives the teardown's join timeout only in the wedged case, but
    that is exactly when `_reap_ffmpeg` used to close FFmpeg's stdin directly:
    the wrapper's fd was released while `_VideoPipe._closed` stayed False, and
    the pump's next drain wrote to whatever number the OS had handed the fd to.
    The reap must go through the pipe, so the flag is set before the fd is gone.
    """
    stdin_read, stdin_write = os.pipe()
    stdout_read, stdout_write = os.pipe()
    try:
        stdin = os.fdopen(stdin_write, "wb", buffering=0)
        stdout = os.fdopen(stdout_write, "rb")
        session = CloudSession(
            object(),
            "VV1234567",
            ffmpeg_path="/bin/cat",
            first_video_timeout=0,
        )
        video_pipe = pipes_module._VideoPipe(stdin)
        session._video_pipe = video_pipe  # noqa: SLF001

        class _Finished:
            def __init__(self) -> None:
                self.returncode = 0
                self.stdin = stdin
                self.stdout = stdout

            def poll(self) -> int:
                return 0

            def wait(self, timeout: float = 0) -> int:  # noqa: ARG004 - Popen shape
                return 0

        session._reap_ffmpeg(_Finished())  # type: ignore[arg-type]  # noqa: SLF001

        assert video_pipe._closed is True  # noqa: SLF001
    finally:
        for fd in (stdin_read, stdout_read, stdout_write):
            with contextlib.suppress(OSError):
                os.close(fd)


def test_a_fallback_payload_type_never_names_the_audio_on_hevc(fake_ffmpeg) -> None:
    """The audio exclusion has to work on the candidate that actually reads audio bodies.

    An AU header section reads as a whole unit under the HEVC codec reading (byte0
    0x00, type 0) but is DROPPED under the H.264 reading -- so the round-0 test,
    which fragmented an H.264 SPS, never exercised the exclusion in the failing
    direction. The HEVC candidate is the one whose fallback can be polluted by the
    audio's payload type, and the exclusion has to be evaluated against the RTP
    payload, not the whole VTM packet.
    """
    session = CloudSession(
        object(),
        "AU2234567",
        ffmpeg_path=fake_ffmpeg,
        first_video_timeout=0,
        media_key=MEDIA_KEY,
    )
    vps = _encrypted_rtp_nal(HEVC_VPS)
    half = 2 + (len(vps) - 2) // 2
    payload_header = bytes(((vps[0] & 0x81) | (49 << 1), vps[1]))
    fragmented = (
        rtp_packet(payload_header + b"\xa0" + vps[2:half], payload_type=96),
        rtp_packet(payload_header + b"\x60" + vps[half:], payload_type=96),
    )
    unit = bytes(32)
    audio_headers = ((len(unit) << 3) | 0).to_bytes(2, "big")
    audio_body = rtp_packet(
        (2 * 8).to_bytes(2, "big") + audio_headers + unit, payload_type=104
    )

    found = session._decrypt_rtp_prefix((*fragmented, audio_body))  # noqa: SLF001

    assert found is not None
    assert found[0] == HEVC
    assert found[1] != 104, "the audio payload type must never become the video's"


def test_a_mid_gop_ps_join_opens_on_the_handshake_stream_head(fake_ffmpeg) -> None:
    """The CPD5 failure: a PS stream that never repeats its parameter sets in-band.

    The prefix carries only slices, so the decision used to hand FFmpeg a stream it
    could never open. The head the VTM handshake carried is the join's parameter
    sets, wrapped in a pack of the camera's own framing.
    """
    from ezviz_stream_bridge import streamhead  # noqa: PLC0415 - local to the case

    pack = bytes.fromhex("000001ba2100010001c33367")
    slices = b"\x00\x00\x01\x41\x9a\x22\x33\x44"
    pes = b"\x00\x00\x01\xe0\x00\x0b\x80\x00\x00" + slices
    prefix = tuple(pack + pes for _ in range(8))

    session = CloudSession(
        object(),
        "BK2099082",
        ffmpeg_path=fake_ffmpeg,
        first_video_timeout=0,
    )
    head = streamhead.parameter_sets(
        b"\x00\x00\x00\x01\x67\x42\x00\x1e\x95\xa8\xc0\x4b\x20"
        b"\x00\x00\x00\x01\x68\xee\x31\x12"
    )
    assert head is not None
    session._head_sets = head  # noqa: SLF001 - the seam this test exists to pin

    plan = session._decide_mpeg_ps(prefix)  # noqa: SLF001

    assert plan.transport == "MPEG_PS"
    assert plan.container_prelude.startswith(pack + b"\x00\x00\x01\xe0")
    assert plan.container_prelude.endswith(
        b"\x00\x00\x00\x01\x67\x42\x00\x1e\x95\xa8\xc0\x4b\x20"
        b"\x00\x00\x00\x01\x68\xee\x31\x12"
    )


def test_a_mid_gop_ps_join_without_a_head_gets_no_prelude(fake_ffmpeg) -> None:
    pack = bytes.fromhex("000001ba2100010001c33367")
    slices = b"\x00\x00\x01\x41\x9a\x22\x33\x44"
    pes = b"\x00\x00\x01\xe0\x00\x0b\x80\x00\x00" + slices
    prefix = tuple(pack + pes for _ in range(8))

    session = CloudSession(
        object(),
        "BK2099082",
        ffmpeg_path=fake_ffmpeg,
        first_video_timeout=0,
    )

    plan = session._decide_mpeg_ps(prefix)  # noqa: SLF001

    assert plan.container_prelude == b""


def test_the_head_is_read_from_the_handshake(fake_ffmpeg, caplog) -> None:
    """Whatever the handshake carried, the session says so -- the head is diagnostic ground."""

    import base64  # noqa: PLC0415 - local to the case

    from ezviz_stream_bridge import streamhead  # noqa: PLC0415 - local to the case

    class Info:
        streamhead = base64.b64encode(
            b"\x00\x00\x00\x01\x67\x42\x00\x1e\x95\xa8\xc0\x4b\x20"
            b"\x00\x00\x00\x01\x68\xee\x31\x12"
        ).decode("ascii")

    class Stream:
        stream_info = Info()

    class Bare:
        pass

    session = CloudSession(
        object(),
        "BK2099082",
        ffmpeg_path=fake_ffmpeg,
        first_video_timeout=0,
    )

    head = session._read_head(Stream())  # noqa: SLF001
    assert head is not None and head.codec == "h264"
    assert session._head_sets is head  # noqa: SLF001

    assert session._read_head(Bare()) is None  # noqa: SLF001

    class NotBase64Info:
        streamhead = "definitely not base64!"

    class NotBase64Stream:
        stream_info = NotBase64Info()

    with caplog.at_level(logging.WARNING, logger="ezviz_stream_bridge.session"):
        assert session._read_head(NotBase64Stream()) is None  # noqa: SLF001
    assert any("cannot read" in message for message in caplog.messages)
    del streamhead


def test_an_rtp_join_waits_for_parameter_sets_past_the_prefix(vtm, fake_ffmpeg, caplog) -> None:
    """Issue #5: RTP slices with no parameter set in the first eight packets.

    The camera sends its parameter sets a few packets into the stream. Deciding on the
    eight-packet prefix alone handed the whole RTP stream to FFmpeg's `mpeg` demuxer,
    which cannot read a byte of it; reading on for a bounded window catches the sets
    and starts FFmpeg on the elementary stream they name.
    """
    caplog.set_level(logging.INFO)
    pps = b"\x68\xee\x38\x80"
    slices = [
        video(rtp_packet(b"\x41\x9a\x00" + bytes([index]), payload_type=96))
        for index in range(8)
    ]
    vtm(
        slices
        + [
            video(rtp_packet(SPS_PAYLOAD, payload_type=96)),
            video(rtp_packet(pps, payload_type=96)),
            video(rtp_packet(b"\x41\x9a\x00\xff", payload_type=96)),
        ],
        silent_after=False,
    )
    session = CloudSession(object(), "JG1234567", ffmpeg_path=fake_ffmpeg, first_video_timeout=0)
    sink = Sink()
    thread, errors = run_in_thread(session, sink)
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive()
    assert errors == []
    # The sets arrived in-band past the prefix, so they appear in stream order rather
    # than as a prelude: FFmpeg was started on the elementary stream they named.
    assert sink.data.startswith(START_CODE + b"\x41\x9a\x00\x00")
    assert (
        START_CODE + SPS_PAYLOAD + START_CODE + pps + START_CODE + b"\x41\x9a\x00\xff"
        in sink.data
    )
    assert not any("leaving it to FFmpeg's `mpeg` demuxer" in r.message for r in caplog.records)


def test_an_rtp_join_opens_on_the_handshake_stream_head(vtm, fake_ffmpeg, caplog) -> None:
    """A cold-cache RTP join can still open on the parameter sets the handshake carried.

    `_read_head` validates those sets for every session, but only the MPEG-PS path ever
    used them: an RTP join with a cold cache and no sets in its prefix fell back to the
    `mpeg` demuxer even when the handshake held exactly the sets it needed.
    """
    import base64  # noqa: PLC0415 - local to the case

    from ezviz_stream_bridge import streamhead  # noqa: PLC0415 - local to the case

    caplog.set_level(logging.INFO)
    pps = b"\x68\xee\x38\x80"
    head = streamhead.parameter_sets(START_CODE + SPS_PAYLOAD + START_CODE + pps)
    assert head is not None

    class HeadVtmStream(FakeVtmStream):
        stream_info = type(
            "Info",
            (),
            {"streamhead": base64.b64encode(START_CODE + SPS_PAYLOAD + START_CODE + pps).decode()},
        )()

        def __init__(
            self, sock: socket.socket, packets: list[FakePacket], *, silent_after: bool = False
        ):
            super().__init__(sock, packets, silent_after=False)

    vtm(
        [
            video(rtp_packet(b"\x41\x9a\x00" + bytes([index]), payload_type=96))
            for index in range(8)
        ],
        silent_after=False,
        stream_class=HeadVtmStream,
    )
    session = CloudSession(object(), "JG1234567", ffmpeg_path=fake_ffmpeg, first_video_timeout=0)
    sink = Sink()
    thread, errors = run_in_thread(session, sink)
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive()
    assert errors == []
    assert sink.data.startswith(
        START_CODE + SPS_PAYLOAD + START_CODE + pps + START_CODE + b"\x41\x9a\x00\x00"
    )
    assert not any("leaving it to FFmpeg's `mpeg` demuxer" in r.message for r in caplog.records)


def test_an_rtp_stream_with_no_sets_fails_instead_of_hanging_on_mpeg(
    vtm, fake_ffmpeg, caplog
) -> None:
    """Issue #5's dead end: confirmed RTP media, no parameter sets anywhere to open on.

    Handing that payload to FFmpeg's `mpeg` demuxer produced zero bytes for the whole
    session (45 seconds and 2,885 packets in the report). Ending the session with an
    explicit error instead closes the HTTP response at once and lets the consumer
    reconnect with a fresh VTM session that may open on a keyframe.
    """
    caplog.set_level(logging.INFO)
    vtm(
        [
            video(rtp_packet(b"\x41\x9a\x00" + bytes([index]), payload_type=96))
            for index in range(12)
        ],
        silent_after=False,
    )
    session = CloudSession(object(), "JG1234567", ffmpeg_path=fake_ffmpeg, first_video_timeout=0)
    sink = Sink()
    thread, errors = run_in_thread(session, sink)
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive()
    assert len(errors) == 1
    assert isinstance(errors[0], session_module.CodecInitializationError)
    assert "parameter set" in str(errors[0])
    assert "12" in str(errors[0])
    assert not sink.data
    assert not any("leaving it to FFmpeg's `mpeg` demuxer" in r.message for r in caplog.records)



def test_an_rtp_h264_stream_whose_sets_do_not_read_is_named_and_never_cached(
    vtm, fake_ffmpeg, caplog
) -> None:
    """The H.264 twin of the HEVC issue-#2 test (F16): the clear header names the
    codec, the body is ciphertext, so the session must say so once and cache
    nothing -- where the header-only check used to false-pass ~6% of the time."""
    caplog.set_level(logging.INFO)
    scrambled = SPS_PAYLOAD[:2] + bytes(
        (index * 151 + 89) & 0xFF for index in range(len(SPS_PAYLOAD) - 2)
    )
    vtm(
        [
            video(rtp_packet(scrambled, payload_type=96)),
            video(rtp_packet(b"\x65\x88\x84\x27", payload_type=96)),
        ],
        silent_after=False,
    )
    session = CloudSession(object(), "HH1234567", ffmpeg_path=fake_ffmpeg, first_video_timeout=0)
    thread, errors = run_in_thread(session, Sink())
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive()
    assert errors == []
    assert parameter_cache.cached("HH1234567") is None
    warnings = [r.getMessage() for r in caplog.records if "do not read" in r.getMessage()]
    assert len(warnings) == 1, warnings
    assert "Video Encryption" in warnings[0]


def test_a_failed_key_trial_on_a_named_codec_still_serves_the_stream(
    vtm, fake_ffmpeg, caplog
) -> None:
    """F1: a structural refusal of a clear-but-unusual set must not escalate into
    'the key is wrong' plus a plan that serves nothing. With a media key configured
    and a set that names the codec but does not read, the session serves the stream
    as named -- FFmpeg's own probe is what refuses garbage, not a sticky refusal."""
    caplog.set_level(logging.INFO)
    # Header names H.264 (type 7, profile 0x42); the body ends before its fields
    # do, so the structural reader refuses it while the clear reading names it.
    unusual = b"\x67\x42\x00\x1e"
    vtm(
        [
            video(rtp_packet(unusual, payload_type=96)),
            video(rtp_packet(b"\x65\x88\x84\x27", payload_type=96)),
        ],
        silent_after=False,
    )
    session = CloudSession(
        object(),
        "HH1234567",
        ffmpeg_path=fake_ffmpeg,
        first_video_timeout=0,
        media_key="ABCDEF",
    )
    sink = Sink()
    thread, errors = run_in_thread(session, sink)
    thread.join(timeout=TEARDOWN_LIMIT)

    assert not thread.is_alive()
    assert errors == []
    assert parameter_cache.cached("HH1234567") is None
    assert not session._rtp_key_refused  # noqa: SLF001 - the sticky refusal under test
    messages = [r.getMessage() for r in caplog.records]
    assert any("Serving the stream as named" in line for line in messages)
    assert not any("the key is wrong, or the stream is" in line for line in messages)
