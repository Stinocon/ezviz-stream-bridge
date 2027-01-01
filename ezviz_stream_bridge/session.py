"""One cancellable VTM reader/remux per camera hub, with teardown independent of data.

`pyezvizapi.cloud_stream.copy_cloud_stream_to_mpegts` does this job in a single call,
and 0.1.2 used it. The problem is that it owns both the FFmpeg process and the VTM
socket and exposes neither, so while the camera is asleep there is nothing to cancel:
both threads sit in blocking reads, the consumer that asked for the stream goes away
unnoticed -- the bridge only finds out it is gone when it next tries to write, and with
no video there is nothing to write -- and the cloud session outlives it. The keepalives
that hold that orphan session open are ours, not the cloud's: `iter_packets` sends one
every 5 seconds, so it never times out on its own.

The protocol still belongs to the library: handshake, framing, redirects and keepalives
all come from `open_cloud_stream` / `iter_packets`. What lives here is only the plumbing
that makes a session interruptible -- the socket comes from our own factory so it can be
shut down, and the FFmpeg process is ours so it can be terminated.

The rule that keeps the teardown deterministic: watchdogs only ever UNBLOCK (raise the
cancel flag, shut the socket down, terminate FFmpeg). The thread running `run()` is the
only one that joins, closes and reaps.
"""

from __future__ import annotations

import logging
import os
import select
import socket
import subprocess
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import suppress
from dataclasses import dataclass, replace
from typing import Any, BinaryIO

from pyezvizapi.exceptions import PyEzvizError
from pyezvizapi.streaming.cloud.bootstrap import open_cloud_stream
from pyezvizapi.streaming.cloud.protocol import VtmChannel, rtp_payload

from . import parameter_cache, streamhead
from .decrypt import NalBodyDecryptor, PsVideoDecryptor, decrypt_ps
from .h264 import pps_problem, sps_problem
from .hevc import unit_problem
from .mpeg_ps import DEFAULT_PACK_HEADER, ProgramStreamInspector
from .mpeg_ps import ParameterSets as PsParameterSets
from .mpeg_ps import make_prelude as make_ps_prelude
from .payload import (
    _MPEG_PS_DEMUXER,
    _MPEG_TS_DEMUXER,
    _audio_channels,
    _audio_config,
    _audio_payload,
    _carries_media,
    _codec_of,
    _describe_rtp_header,
    _payload_type_of,
    _PayloadPlan,
    _prefix_audio,
    _why_not_served,
    classify_payload,
)
from .pipes import _AudioPipe, _Sinks, _VideoPipe
from .remux import remux_argv
from .rtp import (
    _H264_PPS,
    _H264_SPS,
    _START_CODE,
    H264,
    HEVC,
    AacHbrDepacketizer,
    RtpDepacketizer,
    _annex_b_head,
    _detect_parameter_set,
    carries_aac_hbr,
    describe_config,
    parameter_sets,
)

_LOGGER = logging.getLogger(__name__)

# Channels that carry video. `iter_packets(include_control=True)` also yields control
# packets, and the caller has to filter them out exactly as the library does internally.
_STREAM_CHANNELS = (VtmChannel.STREAM, VtmChannel.ENCRYPTED_STREAM)

# The video stream id a prelude is written under when the prefix's PES packets never
# named one: the first of the range MPEG-PS reserves for video, and what a camera almost
# always sends.
_DEFAULT_VIDEO_STREAM_ID = 0xE0


class SessionConfigurationError(PyEzvizError):
    """A session failure the add-on's own configuration causes, not the camera's day.

    An FFmpeg that will not launch, a stream the camera encrypts while no media key is
    configured: every retry hits the same wall, and each attempt costs a battery camera
    a wake-up. The hub routes it to the handler that says so and holds the next wake-up
    back, instead of letting the consumer's reconnect loop knock for nothing.
    """


class CodecInitializationError(PyEzvizError):
    """A stream that sent media but never a readable parameter set to open it with.

    For RTP there is no demuxer that reads it out of a pipe: without a named codec the
    session cannot produce a single byte. For MPEG-PS the session can still hand FFmpeg
    the stream, and it is FFmpeg's probe that ends without codec parameters (exit 234).
    Either way ending it lets the consumer reconnect with a fresh VTM session that may
    open on a keyframe, instead of holding a silent HTTP response open, and the proxy
    holds the next wake-up back the same way it does for a sleeping camera.
    """


# FFmpeg's exit code when its input probe ends without usable stream parameters: measured
# on a CPD5 doorbell whose MPEG-PS stream carries its parameter sets rarely (`exit 234` at
# 25.45 s after the first video, 219 times in 7 h on 2026-12-31, against 2 sessions served).
_FFMPEG_PROBE_FAILED = 234


# Per-read timeout on the VTM socket, matching the library's own default.
VTM_SOCKET_TIMEOUT = 10.0

# Seconds to wait for the camera's first video packet before giving the session up.
# go2rtc's `exec` producer abandons a source that has not produced anything after 30s
# (hardcoded in v1.9.10), so staying under that guarantees the cloud session is released
# while our consumer is still there to notice, rather than being left behind.
DEFAULT_FIRST_VIDEO_TIMEOUT = 25.0

# Seconds to keep reading the leading packets after the video codec was named, in case the
# camera sends its audio under a second payload type. It is the price of the second FFmpeg
# input: FFmpeg opens its inputs before it reads them and blocks on one that has no frame yet,
# so whether there is audio to serve has to be known before FFmpeg is started. A camera that
# sends audio pays only until its first audio payload arrives, which at 64 ms a frame is a
# fraction of a second; a camera that sends none pays the whole window, once per session.
# Zero disables the audio path and the wait with it.
DEFAULT_AUDIO_WINDOW = 2.0

# The audio window's memory bound. The deadline is enough for the case the window is for -- a
# camera streaming as usual -- and this is what keeps a camera that is not doing that from
# turning the wait into an unbounded buffer of packets that are only held in order to be
# replayed. It is generous on purpose: the packets are 4 KiB in practice and the deadline is
# what normally ends the wait, so this only has to be a bound and not a second window.
_AUDIO_WINDOW_BYTES = 4 * 1024 * 1024


# Fewer packets than this and an interval says nothing: it would be one measurement with no way
# to tell a real cadence from the gap before the camera started talking. The same is true of a
# span this short -- packets handed over in one burst have an interval, but it is not a cadence.
_CADENCE_MIN_PACKETS = 2
_CADENCE_MIN_SECONDS = 0.001

# An AAC-LC frame is 1024 samples, and the sampling frequencies the format defines run from
# 7350 Hz to 96 kHz -- so a frame lasts between 10.7 and 139 ms. A span outside that is not a
# cadence worth printing: it is a session that was handed all of its packets at once, and the
# rate it would imply is one no encoder can produce. Measured the hard way: the first version
# of this line reported 722653.5 kHz for a test stream that arrived in a single burst.
_AAC_FRAME_SAMPLES = 1024
_AAC_FRAME_SECONDS = (_AAC_FRAME_SAMPLES / 96000, _AAC_FRAME_SAMPLES / 7350)

# Seconds of audio silence after which the audio input is ended, so the video keeps flowing.
# FFmpeg reads a packet from every input before it muxes any, and the demuxer thread for an
# input with nothing in it blocks in `read`: the muxer then waits for that stream, the video
# pipe fills, and the session stops producing altogether while the camera keeps streaming --
# measured, not inferred (a stack sample of a stalled FFmpeg sits in `read` on the audio
# descriptor, and closing the write end frees the video a few seconds later). The threshold is
# long because the price is the rest of the session's audio: at a frame every 64 ms, five
# seconds of silence is a stream that has stopped, not one that paused.
_AUDIO_STALL_SECONDS = 5.0

# How often the watchdog above looks at the clock. It is a thread rather than a check in the
# pump's loop because the pump is blocked in `stdin.write` by then: FFmpeg stops reading the
# video pipe as soon as its demuxer thread blocks on the audio, and the pipe holds less than a
# second of a 1080p stream -- measured, 1 Mbit/s of video stopped the writer 1.6 s after the
# audio stopped, so a check that only ran between packets would never run.
_AUDIO_STALL_POLL = 0.5

# FFmpeg -> consumer chunk size, matching the library's copy loop.
_READ_SIZE = 65536

# How long the consumer pump waits on FFmpeg's output before re-checking the cancel
# flag. Idle cost is two syscalls a second; while video flows, `select` returns at once.
_OUTPUT_POLL_INTERVAL = 0.5

# After the socket is shut down the writer returns in milliseconds; these are the
# "something is badly wrong" limits, not the expected wait.
_WRITER_JOIN_TIMEOUT = 5.0
_FFMPEG_REAP_TIMEOUT = 2.0

# The wait after SIGKILL is a poll against a deadline, not `Popen.wait()`: a process the
# kernel cannot reap -- D state, a hung filesystem, a wedged device -- ignores even the
# kill, and an unbounded wait there would hold the teardown, and the consumer's thread
# with it, for as long as the kernel keeps the process (SESS-03). A few seconds of
# polling, then a warning and the teardown moves on without the exit status.
_FFMPEG_KILL_WAIT = 3.0
_FFMPEG_KILL_POLL = 0.05

# FFmpeg exits with 0 when the input ends cleanly and with -15 when we terminate it;
# anything else is a real remux failure worth reporting.
_EXPECTED_FFMPEG_CODES = (0, -15)

# When the diagnostic capture is on, FFmpeg is run at `info` rather than `error`. The
# failure this exists to explain -- FFmpeg sitting in its input probe producing nothing --
# logs nothing at `error`, so capturing stderr without raising the level would change
# nothing. The bound is what keeps a remux that repeats the same complaint once per frame
# from turning into a second failure: an unbounded log.
_FFMPEG_LOG_LEVEL = "info"
_FFMPEG_STDERR_MAX_LINES = 20
_FFMPEG_STDERR_MAX_LINE = 500
_FFMPEG_STDERR_JOIN_TIMEOUT = 2.0

# Every session reads the leading video packets before it starts FFmpeg, because the demuxer
# depends on what they are: the same camera family sends either MPEG-PS or RTP, and FFmpeg has
# no single input format that reads both. The prefix is what the transport is classified from,
# and one packet's first byte cannot say -- a VTM packet may begin mid-pack, and a mid-stream
# byte that reads as RTP is exactly what 0.1.5's per-packet check kept reporting as a fault.
# It is bounded by the VTM framing itself: a 16-bit length, so under 64 KiB per packet.
_PREFIX_PACKETS = 8

# When an RTP prefix names no codec and neither the cache nor the handshake's head has
# parameter sets to open on, the sets belong to the camera's next keyframe, not to the
# start of this session. Read on for at most this long, and at most this many bytes,
# watching for a parameter set before deciding the stream cannot be served. The window
# stays under the no-video budget and go2rtc's 30 s source timeout; the byte bound is a
# safety limit for a sender that streams without ever reaching the deadline.
_PARAMETER_SET_WAIT = 10.0
# The same wait for an MPEG-PS join whose camera sent no parameter sets: FFmpeg's probe is
# the thing that used to cover this window, and it ended at 25.45 s -- at the same instant
# the sets arrived when they did at all (a CPD5 doorbell, 2026-12-31: two sessions served
# in 7 h, both first byte at ~25.45 s after the first video; 219 ended `exit 234`). The
# session's own inspector reads every packet through the pump, so it is the one place that
# can wait with the real bound instead of racing the probe. 30 s: past the measured 25.45 s
# arrival, short enough that a stream that never carries sets does not hold a session for
# minutes; a longer wait has no evidence behind it.
_PS_PARAMETER_SET_WAIT = 30.0
_PARAMETER_SET_WAIT_BYTES = 4 * 1024 * 1024

# HEVC's NAL header is two bytes, H.264's one: the sizes the decrypt trial tries, in this
# order, and the one whose reading the failure diagnostic reports.
_HEVC_NAL_HEADER_BYTES = 2

# The transport line answers "what is this payload?" with the first 24 bytes. For a payload the
# remux cannot use, that is not enough to answer the next question -- where does the video
# actually start, and what codec is it? An RTP header is 12 bytes plus up to 60 bytes of CSRC
# list plus a variable-length extension, so the media can begin well past byte 24 and a 24-byte
# head says nothing about it. These bound the per-packet dump that answers it.
_PACKET_DUMP_HEAD = 64
_PACKET_DUMP_PAYLOAD = 64

# The payload-type breakdown is one line per type, plus one when the diagnostic adds the
# packets' bytes. A session is expected to carry two or three types; the cap is what keeps a
# sender that stamps a fresh type on every packet from turning a diagnostic into a flood. The
# types past it are counted, and said to be counted, rather than printed.
_PAYLOAD_TYPE_REPORT_MAX = 6


def _prelude_is_complete(prelude: bytes, codec: str) -> bool:
    """Whether a cached prelude holds every parameter set a decoder needs to open.

    H.264 opens on SPS+PPS, HEVC on VPS+SPS+PPS: a prelude missing any of them
    makes FFmpeg refuse the join until the camera's next keyframe, which is the
    noise the PS path's `complete` check exists to prevent. Judged from the units'
    own headers, the same way `parameter_sets` collected them.

    The scan is a single pass with an integer offset, the same rewrite as
    `parameter_sets` (M-7): the re-slicing loop it replaces copied the remaining
    bytes once per unit, and a prelude is the one Annex-B buffer this module
    builds without a packet-count bound on its way in.
    """
    kinds: set[int] = set()
    offset = 0
    while (start := prelude.find(_START_CODE, offset)) >= 0:
        end = prelude.find(_START_CODE, start + len(_START_CODE))
        unit = (
            prelude[start + len(_START_CODE) :]
            if end < 0
            else prelude[start + len(_START_CODE) : end]
        )
        if unit:
            if codec == H264:
                kinds.add(unit[0] & 0x1F)
            else:
                kinds.add((unit[0] >> 1) & 0x3F)
        if end < 0:
            break
        offset = end
    if codec == H264:
        return _H264_SPS in kinds and _H264_PPS in kinds
    return all(kind in kinds for kind in (32, 33, 34))


def _has_rtp_payload(packets: tuple[bytes, ...]) -> bool:
    """Whether any packet's RTP payload was successfully unwrapped.

    The difference between an RTP stream with no readable parameter set and a payload
    whose first byte merely carried RTP's version bits is a real unwrapped payload. The
    former is a stream the bridge can name; the latter may be MPEG-PS starting mid-pack,
    which FFmpeg's `mpeg` demuxer will read just fine.
    """
    for body in packets:
        try:
            if rtp_payload(body):
                return True
        except PyEzvizError:
            continue
    return False


def _video_payload_type(packets: tuple[bytes, ...]) -> int | None:
    """The RTP payload type that carried video in the prefix, if any."""
    for body in packets:
        candidate = _payload_type_of(body)
        if candidate is None:
            continue
        try:
            payload = rtp_payload(body)
        except PyEzvizError:
            continue
        if payload and not carries_aac_hbr(payload):
            return candidate
    return None


def _is_unreadable_rtp(plan: _PayloadPlan) -> bool:
    """True when a plan leaves RTP on FFmpeg's MPEG demuxer, which cannot read it."""
    return plan.transport == "RTP" and plan.demuxer == _MPEG_PS_DEMUXER and plan.codec is None


@dataclass
class _MediaSpan:
    """What one payload type's media looked like in time: first, last, and how many packets.

    One record rather than three parallel dictionaries, because the three numbers are only
    meaningful together: a packet count without the span says nothing about a cadence, and the
    span without the count says nothing either. Mutable because it is filled as the session
    runs, packet by packet, and read once at the end.
    """

    first: float
    last: float
    packets: int = 1


@dataclass
class SessionMetrics:
    """Timings for one session, in seconds since the session object was created."""

    opened_at: float | None = None  # VTM handshake completed
    first_video_at: float | None = None  # first video packet from the camera
    first_byte_at: float | None = None  # first byte handed to the consumer
    video_packets: int = 0
    bytes_out: int = 0


class CloudSession:
    """A cancellable VTM -> MPEG-TS session for one camera, shared by every consumer
    the hub has attached."""

    def __init__(  # noqa: PLR0913 - every one of these is injected by a test
        self,
        client: Any,
        serial: str,
        *,
        ffmpeg_path: str = "ffmpeg",
        first_video_timeout: float = DEFAULT_FIRST_VIDEO_TIMEOUT,
        audio_window: float = DEFAULT_AUDIO_WINDOW,
        ffmpeg_stderr: bool = False,
        connection_id: int | None = None,
        media_key: str | None = None,
        on_event: Callable[[str, float], None] | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._client = client
        self._serial = serial
        self._ffmpeg_path = ffmpeg_path
        self._first_video_timeout = first_video_timeout
        self._audio_window = audio_window
        self._ffmpeg_stderr = ffmpeg_stderr
        self._connection_id = connection_id
        self._media_key = media_key
        self._on_event = on_event
        self._now = monotonic
        self._started = monotonic()

        self.metrics = SessionMetrics()
        # The no-video verdict and the first-video recording race here; see _on_deadline.
        self._first_video_lock = threading.Lock()

        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._abort_reason: str | None = None
        self._socket: socket.socket | None = None
        self._ffmpeg: subprocess.Popen[bytes] | None = None
        self._audio_pipe: _AudioPipe | None = None
        self._video_pipe: _VideoPipe | None = None
        # The parameter sets the VTM handshake's stream head carried, read once per
        # session after `start()`: a mid-GOP join's own opening when the stream never
        # repeats its sets in-band. None until read, and None for a handshake that
        # carried none.
        self._head_sets: streamhead.HeadSets | None = None
        # Engaged when a session decides its payload is encrypted and a media key is
        # available: one decryptor per transport, applied ahead of everything else so
        # the parameter-set inspector and FFmpeg both see clear bytes.
        self._ps_decryptor: PsVideoDecryptor | None = None
        self._rtp_decryptor: NalBodyDecryptor | None = None
        self._ps_header_size: int | None = None
        self._saw_encrypted = False
        # The parameter-set inspector reads through its own decryptor, same walk, own
        # position; made when decryption engages, whenever that is.
        self._inspect_decryptor: PsVideoDecryptor | None = None
        # Set when the prefix trial already tried the key and the sets still did not
        # read: the key is not this camera's, and engaging mid-session with it would
        # only corrupt a stream that was being served as it arrived.
        self._ps_key_refused = False
        # Same refusal, RTP side: the sets named their codec and the key did not open them.
        self._rtp_key_refused = False
        # Audio bytes that never reached FFmpeg, kept here because the pipe is released before the
        # session reports and its own counter would go with it.
        self._audio_lost = 0
        # Where the session stopped looking for the audio, session-relative, or None when the
        # audio path is off. This is what makes "it started past the window" a measured claim
        # instead of an inference from the configured number.
        self._window_closed_at: float | None = None
        # Seconds into the session at which the audio input was given up as stalled, or None.
        self._audio_ended_at: float | None = None
        self._writer_error: Exception | None = None
        # Set once the unreadable-parameter-set warning has been logged for this session.
        self._warned_unreadable_sets = False
        # Set when the MPEG-PS prefix carried no sets and neither the cache nor the
        # handshake's head had any: `_read_prefix` then waits for the camera's keyframe
        # instead of handing FFmpeg a probe with nothing to find.
        self._ps_prefix_without_sets = False
        # One `_MediaSpan` per payload type that carried media. Recorded for every type, not only
        # the one being served: a window that turned out to be too short is corrected from this,
        # and the span is what a packet rate is measured from.
        self._media: dict[int | None, _MediaSpan] = {}

    @property
    def abort_reason(self) -> str | None:
        """Why the session was asked to stop, or None if it ended on its own."""
        with self._lock:
            return self._abort_reason

    def abort(self, reason: str) -> None:
        """Ask the session to stop. Thread-safe, idempotent and non-blocking.

        This only unblocks, three ways, none of which depends on data arriving: the
        cancel flag ends the consumer pump, shutting the socket down wakes the reader out
        of `recv`, and terminating FFmpeg closes the pipes. Everything that can block --
        join, close, wait -- belongs to `run()`'s teardown, so a watchdog thread can
        never deadlock against it.
        """
        with self._lock:
            if self._cancel.is_set():
                return
            self._abort_reason = reason
            self._cancel.set()
            sock = self._socket
            ffmpeg = self._ffmpeg

        self._shutdown(sock)
        if ffmpeg is not None and ffmpeg.poll() is None:
            with suppress(OSError):
                ffmpeg.terminate()

    def run(self, output: BinaryIO) -> None:
        """Stream the camera to `output` until it ends, fails, or `abort()` is called."""
        stream = self._open_stream()

        ffmpeg: subprocess.Popen[bytes] | None = None
        writer: threading.Thread | None = None
        stderr_thread: threading.Thread | None = None
        deadline: threading.Timer | None = None
        try:
            stream.start()
            self._record("opened")
            self._read_head(stream)

            # The no-video budget is armed before the prefix is read, not after FFmpeg starts:
            # a camera that sends nothing at all has to be given up on while that read is in
            # progress, or the budget would begin counting only once it had already elapsed.
            if self._first_video_timeout > 0:
                deadline = threading.Timer(self._first_video_timeout, self._on_deadline)
                deadline.daemon = True
                deadline.start()

            # Before FFmpeg, because the leading packets decide its demuxer and no input
            # format reads both MPEG-PS and a raw elementary stream.
            plan, packets = self._read_prefix(stream)
            if self._cancel.is_set():
                # Aborted while the prefix was being read -- a consumer that left, or the
                # no-video budget. There is nothing to remux and no process to start.
                return

            ffmpeg, stderr_thread = self._launch_remux(plan)

            writer = threading.Thread(
                target=self._pump_vtm_to_ffmpeg,
                args=(packets, ffmpeg, plan),
                name=f"vtm-{self._serial}",
                daemon=True,
            )
            writer.start()

            self._pump_ffmpeg_to_consumer(ffmpeg, output)
        finally:
            if deadline is not None:
                deadline.cancel()

            # Unblock both ends first, whatever brought us here. Idempotent, so an
            # abort that already happened keeps its original reason.
            self.abort("finished")

            if writer is not None:
                writer.join(timeout=_WRITER_JOIN_TIMEOUT)
                if writer.is_alive():
                    # Should be unreachable: a shut-down socket cannot block a read.
                    _LOGGER.warning(
                        "VTM reader for %s did not stop; closing the socket anyway",
                        self._serial,
                    )

            # Only now. Closing the descriptor while another thread could still be
            # reading it risks that thread landing on a recycled fd.
            self._close_audio()
            with suppress(Exception):
                stream.close()

            # Reap first: once FFmpeg is dead its stderr write end closes, the drain
            # thread sees EOF and exits on its own, and only then is it safe to close
            # the read end underneath it.
            self._reap_ffmpeg(ffmpeg)
            if stderr_thread is not None:
                stderr_thread.join(timeout=_FFMPEG_STDERR_JOIN_TIMEOUT)
            if ffmpeg is not None and ffmpeg.stderr is not None:
                with suppress(OSError):
                    ffmpeg.stderr.close()

        if self._writer_error is not None:
            raise self._writer_error

        # Only a session that ran to its natural end can say anything about FFmpeg's exit
        # code -- the teardown above aborts unconditionally, so the cancel flag is always
        # set by now and testing it here would silently skip every check. `finished` is
        # the reason the teardown itself uses, so it means nobody aborted before the end.
        if ffmpeg is not None and self.abort_reason == "finished":
            code = ffmpeg.returncode
            if code is not None and code not in _EXPECTED_FFMPEG_CODES:
                if code == _FFMPEG_PROBE_FAILED:
                    raise CodecInitializationError(
                        f"FFmpeg exited with status {code}: its input probe ended without "
                        "usable parameter sets for this stream"
                    )
                raise PyEzvizError(f"FFmpeg exited with status {code}")

    # -- internals ---------------------------------------------------------------

    def _open_stream(self) -> Any:
        """Open the cloud stream, aborting the session if the library cannot.

        The library connects through our socket factory, so by the time it raises -- a
        refused handshake, a redirect that failed -- the factory has usually already
        stored a live socket, and without this abort it is nobody's to close: `run()`'s
        teardown never runs without a stream, so the session would hold the connection
        open for as long as it exists (SESS-02). Aborting is the one path that reaches
        the stored reference, and it is idempotent against the teardown's own call.
        """
        try:
            return open_cloud_stream(
                self._client,
                self._serial,
                timeout=VTM_SOCKET_TIMEOUT,
                socket_factory=self._make_socket,
            )
        except BaseException:
            self.abort("open failed")
            raise

    def _make_socket(self, address: tuple[str, int], timeout: float | None) -> Any:
        """Create the VTM socket and keep a reference so `abort()` can shut it down.

        `socket_factory` is a documented parameter of `open_cloud_stream`, which is what
        makes cancellation possible without reaching into the client's private state. It
        is called again when the VTM redirects, so the reference always tracks the live
        socket.
        """
        sock = socket.create_connection(address, timeout)
        with self._lock:
            self._socket = sock
            cancelled = self._cancel.is_set()
        if cancelled:
            # Aborted while connecting: this socket was created after abort() read the
            # reference, so shut it down here or the session would keep it open.
            self._shutdown(sock)
        return sock

    @staticmethod
    def _shutdown(sock: socket.socket | None) -> None:
        """Wake anything blocked on `sock` without releasing the descriptor.

        SHUT_RDWR rather than close(): close() is not guaranteed to wake a thread that
        is already inside recv(), and it frees the descriptor number for reuse while
        that thread may still be holding it.
        """
        if sock is None:
            return
        with suppress(OSError):
            sock.shutdown(socket.SHUT_RDWR)

    def _start_ffmpeg(self, plan: _PayloadPlan) -> subprocess.Popen[bytes]:
        """Start the remux `remux_argv` describes, with its inputs and its stderr wired up.

        Audio is a second input on its own descriptor. It cannot share the video pipe -- one
        pipe carries one elementary stream -- and it cannot be a file, because it is being
        produced as the camera sends it. The descriptor is created here, handed to the child
        with `pass_fds`, and the write end is kept for the pump and released by the teardown.
        Its offset is the arrival gap this session measured between its first audio packet and
        its first video one.

        Normally FFmpeg's stderr is discarded and its level kept at `error`. With the
        diagnostic on it is piped and the level raised to `info`, so the reason a remux
        produces nothing is visible instead of the process simply sitting there mute.
        """
        capturing = self._ffmpeg_stderr
        audio_read: int | None = None
        audio_write: int | None = None
        offset = 0.0
        if plan.audio_payload_type is not None:
            audio_read, audio_write = os.pipe()
            span = self._media.get(plan.audio_payload_type)
            first_video = self.metrics.first_video_at
            offset = span.first - first_video if span and first_video is not None else 0.0
        argv = remux_argv(
            self._ffmpeg_path,
            plan,
            log_level=_FFMPEG_LOG_LEVEL if capturing else "error",
            audio_fd=audio_read,
            audio_offset=offset,
        )
        try:
            process = subprocess.Popen(  # noqa: S603 - fixed argv, no shell
                argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE if capturing else subprocess.DEVNULL,
                pass_fds=() if audio_read is None else (audio_read,),
            )
        except OSError as err:
            # Both ends, because neither has a reader now and a leaked descriptor outlives
            # the session that made it.
            for descriptor in (audio_read, audio_write):
                if descriptor is not None:
                    os.close(descriptor)
            raise SessionConfigurationError(
                f"Could not launch FFmpeg at {self._ffmpeg_path!r}: {err}"
            ) from err
        if audio_read is not None and audio_write is not None:
            # The child holds its own copy of the read end now; keeping ours would mean an
            # input FFmpeg never sees the end of.
            os.close(audio_read)
            self._audio_pipe = _AudioPipe(audio_write)
            # The video goes through a bounded queue for the same reason the audio does:
            # with a second input to interleave, FFmpeg reads the video with a delay, and a
            # blocking stdin parks the pump that has to keep the audio moving. The wrapper,
            # not its descriptor number, so closing it is what closes it everywhere.
            stdin = process.stdin
            if stdin is None:  # pragma: no cover - Popen(stdin=PIPE) always provides one
                raise PyEzvizError("FFmpeg was started without a stdin pipe")
            self._video_pipe = _VideoPipe(stdin)
        return process

    def _launch_remux(
        self, plan: _PayloadPlan
    ) -> tuple[subprocess.Popen[bytes], threading.Thread | None]:
        """Start FFmpeg for this payload, plus the reader that drains its stderr.

        Two details that have to happen here and not at the call site: the process is
        registered under the lock so a concurrent `abort()` can terminate it, and if the
        cancel flag was already set while FFmpeg was starting then `abort()` could not see
        the process at all, so it is stopped here instead of being left running.
        """
        ffmpeg = self._start_ffmpeg(plan)
        with self._lock:
            self._ffmpeg = ffmpeg
            cancelled = self._cancel.is_set()
        if cancelled:
            with suppress(OSError):
                ffmpeg.terminate()

        if not (self._ffmpeg_stderr and ffmpeg.stderr is not None):
            return ffmpeg, None
        stderr_thread = threading.Thread(
            target=self._drain_ffmpeg_stderr,
            args=(ffmpeg.stderr,),
            name=f"ffmpeg-stderr-{self._serial}",
            daemon=True,
        )
        stderr_thread.start()
        return ffmpeg, stderr_thread

    def _label(self) -> str:
        """Prefix that ties an FFmpeg line back to its camera and connection."""
        if self._connection_id is None:
            return f"serial={self._serial} "
        return f"serial={self._serial} conn={self._connection_id} "

    def _drain_ffmpeg_stderr(self, stderr: BinaryIO) -> None:
        """Log FFmpeg's own diagnostics, bounded, so a silent remux is explainable.

        Reading continues past the bound so FFmpeg never blocks on a full stderr pipe,
        but logging stops: a broken demux can repeat one complaint once per frame, and
        an unbounded log would be a second failure on top of the first.
        """
        shown = 0
        suppressed = False
        try:
            for raw in iter(stderr.readline, b""):
                if shown < _FFMPEG_STDERR_MAX_LINES:
                    line = raw.decode("utf-8", "replace").rstrip()
                    if len(line) > _FFMPEG_STDERR_MAX_LINE:
                        line = line[:_FFMPEG_STDERR_MAX_LINE] + "..."
                    _LOGGER.info("[FFmpeg] %s%s", self._label(), line)
                    shown += 1
                elif not suppressed:
                    _LOGGER.info(
                        "[FFmpeg] %s... further stderr suppressed (%d lines shown)",
                        self._label(),
                        shown,
                    )
                    suppressed = True
        except (OSError, ValueError):
            # The pipe was closed during teardown. That is the expected way out.
            return

    def _read_prefix(self, stream: Any) -> tuple[_PayloadPlan, Iterator[Any]]:
        """Read the leading video packets and decide how FFmpeg has to read them.

        Returns the plan and the packet iterator it stopped in the middle of, which the pump
        resumes. One pass over the stream and one iterator: a second `iter_packets` call would
        work against the socket, but it would also restart the keepalive clock and leave the
        invariant "the stream is read once" to whichever library version is installed.

        `include_control=True` for the same reason the pump uses it: while the camera sleeps
        the only traffic is control packets, and without surfacing them this read would sit
        inside the iterator, out of reach of the cancel flag.

        It stops at `_PREFIX_PACKETS` bodies, or sooner if the stream ends, the session is
        aborted, or the camera falls silent long enough for the VTM socket to time out. A
        short prefix is still classified: a session that ended is explained by what it sent.
        """
        packets: list[bytes] = []
        packets_iter = stream.iter_packets(include_control=True)
        try:
            for packet in packets_iter:
                if self._cancel.is_set():
                    break
                body = self._accept(packet)
                if body is None:
                    continue
                if body:
                    packets.append(body)
                if len(packets) >= _PREFIX_PACKETS:
                    break
        except Exception:
            # A shut-down socket surfaces here as a DeviceException or an OSError, which is
            # how abort() stops this read: an outcome, not a failure. With nothing aborted,
            # it is a real error and belongs to the caller.
            if not self._cancel.is_set():
                raise

        prefix = tuple(packets)
        if self._ffmpeg_stderr:
            # Before the decision, not after: a payload whose codec cannot be named is
            # precisely the one whose bytes somebody needs to see.
            self._report_prefix(prefix)
        if self._cancel.is_set():
            # Aborted mid-read -- a consumer that left, or the no-video budget. What arrived
            # is reported above, but there is no demuxer to choose: nobody is waiting for it,
            # and "the payload names no codec" would be a misleading way to say so.
            return _PayloadPlan("UNKNOWN", _MPEG_PS_DEMUXER, None, None, prefix), packets_iter
        # The warning about an unreadable RTP payload belongs to the final verdict, not
        # to this first reading: a parameter set just past the prefix can still name the
        # codec, and warning before looking for it would describe a demuxer never used.
        plan = self._decide(prefix, warn=False)
        plan = self._settle_parameter_sets(plan, packets_iter)
        if plan.codec is not None:
            # Only for a payload the session depacketizes: an MPEG-PS session carries
            # whatever it carries, and making it wait for a second payload type would be a
            # latency bought for a question that path cannot have.
            plan = self._with_audio(plan, packets_iter)
        return plan, packets_iter

    def _settle_parameter_sets(
        self, plan: _PayloadPlan, packets_iter: Iterator[Any]
    ) -> _PayloadPlan:
        """Wait for the parameter sets the prefix did not carry, or say what FFmpeg must.

        RTP with no codec waits for the sets its next keyframe carries (since 0.5.3). An
        MPEG-PS join with no sets does the same (since 0.5.4), except for a stream that
        is encrypted or whose key was refused: its sets read only through the decryptor,
        mid-stream, so the session cannot wait for them and FFmpeg's probe keeps the long
        window that used to cover that case (`long_probe`).
        """
        if _is_unreadable_rtp(plan):
            return self._wait_for_parameter_sets(plan, packets_iter)
        if plan.transport == "MPEG_PS" and self._ps_prefix_without_sets:
            if self._saw_encrypted or self._ps_key_refused:
                return replace(plan, long_probe=True)
            return self._wait_for_ps_parameter_sets(plan, packets_iter)
        return plan

    def _wait_for_parameter_sets(
        self, plan: _PayloadPlan, packets_iter: Iterator[Any]
    ) -> _PayloadPlan:
        """Buffer RTP packets until a parameter set arrives, or end the session honestly.

        The eight-packet prefix can land mid-GOP, when the camera's parameter sets belong
        to a keyframe that has not arrived yet. Reading on from the same iterator keeps
        every packet in order for the pump; a codec named by a later packet changes the
        plan to an elementary stream before FFmpeg is started. If no set ever arrives and
        nothing was cached or carried by the handshake, the stream is refused rather than
        handed to a demuxer that cannot produce a byte from it.
        """
        packets = list(plan.packets)
        buffered = sum(len(body) for body in packets)
        deadline = self._now() + _PARAMETER_SET_WAIT
        try:
            while (
                not self._cancel.is_set()
                and not self._rtp_key_refused
                and self._now() < deadline
                and buffered < _PARAMETER_SET_WAIT_BYTES
            ):
                packet = next(packets_iter)
                body = self._accept(packet)
                if body is None:
                    continue
                if body:
                    packets.append(body)
                    buffered += len(body)
                    # Only re-decide on a body that could name a codec: a parameter set
                    # in clear bytes, or one whose clear header claims to be a set when
                    # the stored key may make it read. Everything else just waits.
                    if _codec_of(body) is not None or (
                        self._media_key is not None
                        and not self._rtp_key_refused
                        and self._prefix_claims_parameter_sets((body,))
                    ):
                        candidate = self._decide(tuple(packets), warn=False)
                        if not _is_unreadable_rtp(candidate):
                            return candidate
        except StopIteration:
            pass
        except Exception:
            # The same rule as the prefix read: a shut-down socket is how abort() stops
            # this, and only an abort makes that an outcome rather than an error.
            if not self._cancel.is_set():
                raise
        if self._cancel.is_set():
            return plan
        all_packets = tuple(packets)
        # A continuous RTP stream of unwrapped media that never carried a set, with no
        # key refusal or encrypted-channel verdict to explain it, is the case that used
        # to hang on FFmpeg's `mpeg` demuxer producing nothing. A short or undecodable
        # prefix, or one with a specific diagnostic already logged, keeps the old
        # warning-and-serve behaviour.
        should_fail = (
            len(all_packets) > _PREFIX_PACKETS
            and _has_rtp_payload(all_packets)
            and not self._saw_encrypted
            and not self._rtp_key_refused
        )
        final = self._decide(all_packets, warn=not should_fail)
        if should_fail and not self._rtp_key_refused and _is_unreadable_rtp(final):
            raise CodecInitializationError(
                f"{self._label()}the camera sent {len(all_packets)} RTP video packets "
                "without a readable H.264 or HEVC parameter set, and no earlier session "
                "or handshake supplied one; FFmpeg cannot open an RTP stream without "
                "its parameter sets. Enable decrypt_encrypted_video with the camera's "
                "verification_code if Video Encryption is on, or reconnect for a fresh "
                "session that may open on a keyframe"
            )
        return final

    def _wait_for_ps_parameter_sets(
        self, plan: _PayloadPlan, packets_iter: Iterator[Any]
    ) -> _PayloadPlan:
        """Read on for the parameter sets a mid-GOP MPEG-PS join arrived without.

        The RTP path has waited since 0.5.3; on MPEG-PS the wait was FFmpeg's own probe,
        which gave up at 25.45 s -- the same moment the camera's keyframe tended to arrive
        (a CPD5 doorbell: served twice in 7 h, both at ~25.45 s, 219 times `exit 234`).
        Reading here is the same idea applied to the transport where the probe lost the
        race: the session's own inspector reads every packet anyway, so it is the place
        that can wait for the sets and hand FFmpeg the stream from before them -- once
        they are in the packets, the probe has nothing left to look for. They are cached
        (and persisted) the moment they arrive, which is what turns the next join into an
        instant one. No sets within the window is an explicit error naming the packet
        count, so the consumer gets a straight answer instead of silently getting nothing.
        """
        packets = list(plan.packets)
        buffered = sum(len(body) for body in packets)
        inspector = ProgramStreamInspector()
        for body in packets:
            sets = inspector.feed(body)
            if sets is not None:
                return self._ps_plan_with_sets(plan, packets, sets)
        deadline = self._now() + _PS_PARAMETER_SET_WAIT
        try:
            while (
                not self._cancel.is_set()
                and self._now() < deadline
                and buffered < _PARAMETER_SET_WAIT_BYTES
            ):
                packet = next(packets_iter)
                body = self._accept(packet)
                if not body:
                    continue
                packets.append(body)
                buffered += len(body)
                sets = inspector.feed(body)
                if sets is not None:
                    return self._ps_plan_with_sets(plan, packets, sets)
        except StopIteration:
            pass
        except Exception:
            # As in the RTP wait: a shut-down socket is how abort() stops this read.
            if not self._cancel.is_set():
                raise
        if self._cancel.is_set():
            return plan
        raise CodecInitializationError(
            f"{self._label()}the camera sent {len(packets)} MPEG-PS packets without a "
            "readable H.264 or HEVC parameter set, and no earlier session or handshake "
            "supplied one; FFmpeg cannot open an MPEG-PS stream without them. Enable "
            "decrypt_encrypted_video with the camera's verification_code if Video "
            "Encryption is on, or reconnect for a fresh session that may open on a keyframe"
        )

    def _ps_plan_with_sets(
        self, plan: _PayloadPlan, packets: list[bytes], sets: PsParameterSets
    ) -> _PayloadPlan:
        """Take the sets the next keyframe just carried: cache them, and let FFmpeg in.

        No prelude is written ahead of the packets: the sets are in them (they arrived in
        the buffered keyframe), so FFmpeg sees them from the first packet it probes.
        """
        self._remember_ps_parameter_sets(sets)
        _LOGGER.info(
            "[FFmpeg] %sthe stream carried its %s parameter sets after %d MPEG-PS "
            "packets; opening the join on them",
            self._label(),
            sets.codec,
            len(packets),
        )
        # Prepended as a prelude too, the way the cached and head paths do: the sets are
        # somewhere inside the buffered packets, and FFmpeg opened on the head is what
        # lets its probe end at once instead of walking to that keyframe.
        return replace(
            plan, packets=tuple(packets), container_prelude=make_ps_prelude(sets)
        )

    def _with_audio(self, plan: _PayloadPlan, packets_iter: Iterator[Any]) -> _PayloadPlan:
        """Read on until the camera's audio shows up, or the window closes.

        A second RTP payload type carrying media is the camera's audio, and serving it needs a
        second FFmpeg input -- which has to be in argv before FFmpeg starts, because FFmpeg
        opens its inputs before it reads any of them and blocks on one that has no frame yet.
        That is what this read buys, and it is the only thing the video prefix cannot answer.

        The window is a deadline checked as packets arrive, which is the bound that matters for
        a camera streaming normally: one that sends no audio at all pays it in full, and one
        that does stops here as soon as its first audio payload arrives -- at a frame every
        64 ms, a fraction of a second. It is deliberately *not* a bound on how long a single
        read may block: a camera that falls silent at the prefix boundary holds this read until
        its next packet or the VTM socket timeout, which is exactly the bound the video prefix
        read above already runs under, and a shorter one here would mean either a second reader
        thread or a socket timeout that kills the iterator mid-stream.

        When the window closes without audio, the session still records when a second payload
        type's media started -- `_report_audio` prints it at the end -- so a window that was
        too short is corrected from a log line rather than guessed at again.

        A packet read here is kept rather than consumed: it goes out through the pump with the
        rest of the prefix.
        """
        if self._audio_window <= 0:
            # Also the answer for a session aborted mid-read: nothing more is served, and
            # "the audio never arrived" would be the wrong way to put it.
            return plan
        audio_payload_type = _prefix_audio(plan.payload_type, plan.packets)
        channels = (
            _audio_channels(audio_payload_type, plan.packets)
            if audio_payload_type is not None
            else None
        )
        if channels is not None:
            # The prefix answered both questions, which is the common case and costs nothing:
            # there is no window to open, and it is closed as soon as this returns. Recorded
            # rather than assumed, so a payload type that came later can be told which side of
            # this moment it fell on.
            # a camera that starts its audio with its video puts it inside the eight packets the
            # demuxer is chosen from. Note that both have to be answered -- finding the audio and
            # knowing its channel count are different questions, and returning on the first one
            # would lock in the family's default for a session whose second Access Unit says
            # otherwise.
            self._window_closed_at = self._now() - self._started
            return replace(
                plan, audio_payload_type=audio_payload_type, audio_channels=channels
            )
        self._window_closed_at = self._now() - self._started + self._audio_window
        deadline = self._now() + self._audio_window
        extra: list[bytes] = []
        buffered = 0
        try:
            for packet in packets_iter:
                if self._cancel.is_set():
                    break
                # The deadline is checked for every packet, control traffic included. A camera
                # that has stopped sending media still sends keepalives, and a session whose
                # video prefix has already been read has its no-video budget disarmed and its
                # socket never idle for a timeout -- so a check those packets could step around
                # would not be a check, and this read sits in `run`'s own thread, before FFmpeg
                # exists.
                body = self._accept(packet)
                if body:
                    extra.append(body)
                    buffered += len(body)
                    if audio_payload_type is None:
                        candidate = _payload_type_of(body)
                        if candidate != plan.payload_type and _audio_payload(body):
                            audio_payload_type = candidate
                    if audio_payload_type is not None and channels is None:
                        channels = _audio_channels(
                            audio_payload_type, plan.packets + tuple(extra)
                        )
                    # Read on past the packet that first looked like audio until an Access Unit
                    # names a channel count. An encoder's primer frame is a fill element that
                    # names none -- FFmpeg's own AAC encoder opens a stereo stream with one,
                    # measured -- so stopping at the first audio packet would settle for the
                    # family's default on a camera that was about to say otherwise. Two frames
                    # of patience, at 64 ms a frame, and the bounds below still bound it.
                    if channels is not None:
                        break
                if self._now() >= deadline or buffered >= _AUDIO_WINDOW_BYTES:
                    break
        except Exception:
            # The same rule as the prefix read: a shut-down socket is how abort() stops this,
            # and only an abort makes that an outcome rather than an error.
            if not self._cancel.is_set():
                raise
        return replace(
            plan,
            packets=plan.packets + tuple(extra),
            audio_payload_type=audio_payload_type,
            audio_channels=channels,
        )

    def _decide(  # noqa: PLR0911, PLR0912 - one way out and one branch per payload shape
        self, packets: tuple[bytes, ...], *, warn: bool = True
    ) -> _PayloadPlan:
        """Name the transport, and with it the demuxer FFmpeg will be started with.

        MPEG-PS keeps the demuxer it has always had. RTP is depacketized here, so FFmpeg is
        told which elementary stream it is getting -- and which one that is comes from the
        parameter set the stream opens with, never from a guess about the framing.

        RTP with no parameter set in the leading packets is a join against a stream that is
        already in flight, which no longer sends one: this camera keeps one encoder timeline
        across sessions, and the parameter sets belong to the keyframe the stream opened with,
        not to the session. `_wait_for_parameter_sets` reads on for those sets first; if the
        stream has none to offer, the cache another session filled or the handshake's stream
        head is written ahead of the join so FFmpeg reads from the first decodable frame.
        With none of those, a short or undecodable prefix still falls back to the `mpeg`
        demuxer with a warning: the transport can be read wrong in one direction -- a first
        byte carrying RTP's version bits is not rare -- and refusing to serve a stream that
        would have worked is worse than serving one that produces nothing. A continuous RTP
        stream of real media that never names its codec is refused by the wait instead.
        """
        data = b"".join(packets)
        transport = classify_payload(data)[0] if data else "UNKNOWN"
        if transport == "MPEG_PS":
            return self._decide_mpeg_ps(packets)
        if transport == "MPEG_TS":
            # The classifier paid for the stronger evidence -- a 0x47 grid, three sync
            # bytes deep -- and serving it on the MPEG-PS demuxer throws it away: `mpeg`
            # cannot read a transport stream, and the session would produce nothing
            # with an empty log. `mpegts` reads a pipe directly.
            _LOGGER.info(
                "[FFmpeg] %sthe payload is an MPEG transport stream; reading it with the "
                "mpegts demuxer",
                self._label(),
            )
            return _PayloadPlan(transport, _MPEG_TS_DEMUXER, None, None, packets)
        if transport != "RTP":
            return _PayloadPlan(transport, _MPEG_PS_DEMUXER, None, None, packets)

        codec = None
        payload_type = None
        for body in packets:
            codec = _codec_of(body)
            if codec is not None:
                payload_type = _payload_type_of(body)
                break
        if codec is not None:
            if self._rtp_sets_do_not_read(packets, codec, payload_type):
                if self._media_key is None:
                    # The sets do not read and there is no key to try: this is what a
                    # camera with Video Encryption on sends, and the MPEG-PS path
                    # already names it there. The sets are NOT cached -- a later join
                    # would be handed ciphertext as a prelude -- and the stream is
                    # still served: the warning is the fix's address, the same way
                    # the PS path serves with its warning.
                    _LOGGER.warning(
                        "[FFmpeg] %sthe camera's %s parameter sets do not read, and no "
                        "media key is configured: that is what a camera with Video "
                        "Encryption on sends. Turn on the add-on's "
                        "decrypt_encrypted_video with the camera's verification_code, "
                        "or turn Video Encryption off for this camera in the EZVIZ app "
                        "and open the stream again",
                        self._label(),
                        codec,
                    )
                    return _PayloadPlan(transport, codec, codec, payload_type, packets)
                # The NAL headers stayed clear and named the codec, but the sets themselves
                # are body-encrypted: hand the prefix to the key before caching anything.
                found = self._decrypt_rtp_prefix(packets)
                if found is not None:
                    found_codec, found_type = found
                    return _PayloadPlan(
                        transport, found_codec, found_codec, found_type, packets
                    )
                # The trial failed -- and that proves far less than it used to.
                # A structural refusal of a legal-but-unusual CLEAR set (an
                # unassigned level, a padded tail) looks exactly like a wrong key,
                # and the old response -- a sticky refusal plus the mpeg plan,
                # which serves nothing -- killed a clear stream and blamed the
                # operator's verification code for it (F1). Serve the stream as
                # the clear headers named it: if it is genuinely encrypted with
                # a wrong key, FFmpeg's own probe refuses the garbage inside its
                # normal budget, which is the same visible outcome without the
                # false accusation and without poisoning the session.
                _LOGGER.warning(
                    "[FFmpeg] %sthis %s stream's parameter sets do not read, and the "
                    "stored media key did not decrypt them: the key is wrong or "
                    "stale, or the sets are legal but unusual. Serving the stream "
                    "as named -- if the picture is garbage, set the camera's "
                    "verification_code and restart",
                    self._label(),
                    codec,
                )
                return _PayloadPlan(transport, codec, codec, payload_type, packets)
            self._remember_parameter_sets(packets, codec, payload_type)
            return _PayloadPlan(transport, codec, codec, payload_type, packets)
        if self._media_key is not None and not self._rtp_key_refused:
            # An encrypted H.264 SPS cannot name its codec -- its profile byte is body,
            # and encrypted -- so the clear detection above found nothing. The key
            # decides: the candidate whose sets read once decrypted is the codec.
            found = self._decrypt_rtp_prefix(packets)
            if found is not None:
                found_codec, found_type = found
                return _PayloadPlan(
                    transport, found_codec, found_codec, found_type, packets
                )
            if self._prefix_claims_parameter_sets(packets):
                # The prefix carries units whose clear headers say they are
                # parameter sets, and neither the clear reading nor the stored
                # key made them read, so the refusal is about the key, not
                # about a join -- a join's prefix is slices, never sets. The
                # channel flag is deliberately not part of this verdict: some
                # encrypted cameras (a C6N, measured) stream their encrypted
                # content on the plain STREAM channel, and hanging the verdict
                # on it kept this message silent for exactly those. Without
                # the message a stale cloud key read on the wire as "no
                # parameter sets", and advice pointed at the wrong problem.
                self._rtp_key_refused = True
                _LOGGER.warning(
                    "[FFmpeg] %sthe stored media key does not look like this camera's: "
                    "it decrypted none of the camera's video, and the key is wrong or "
                    "stale. Set the camera's verification_code -- the code on the "
                    "device label, or the EZVIZ app's Video Encryption screen -- and "
                    "restart the add-on",
                    self._label(),
                )
                return _PayloadPlan(transport, _MPEG_PS_DEMUXER, None, None, packets)
        cached = self._cached_parameter_sets()
        if cached is not None:
            codec, payload_type, prelude = cached
            return self._rtp_prelude_plan(
                codec=codec,
                payload_type=payload_type,
                prelude=prelude,
                packets=packets,
                source="this stream joined one already in flight, so the video opens "
                "on the sets an earlier session of this camera cached",
            )
        if self._head_sets is not None and self._head_sets.complete:
            payload_type = _video_payload_type(packets)
            if payload_type is not None:
                return self._rtp_prelude_plan(
                    codec=self._head_sets.codec,
                    payload_type=payload_type,
                    prelude=self._head_sets.as_annex_b(),
                    packets=packets,
                    source="the video opens on the parameter sets the VTM handshake carried",
                )
        if warn:
            _LOGGER.warning(
                "[FFmpeg] %spayload transport=RTP but none of the first %d video packets "
                "carries an H.264 or HEVC parameter set; leaving it to FFmpeg's `%s` demuxer, "
                "which cannot read an RTP stream",
                self._label(),
                len(packets),
                _MPEG_PS_DEMUXER,
            )
        return _PayloadPlan(transport, _MPEG_PS_DEMUXER, None, None, packets)

    def _rtp_prelude_plan(  # noqa: PLR0913 - one per fact the plan needs, named at the call site
        self,
        *,
        codec: str,
        payload_type: int | None,
        prelude: bytes,
        packets: tuple[bytes, ...],
        source: str,
    ) -> _PayloadPlan:
        """Open a setless RTP join on parameter sets obtained outside its own packets."""
        if (
            self._saw_encrypted
            and self._media_key is not None
            and self._rtp_decryptor is None
            and not self._rtp_key_refused
        ):
            # An encrypted RTP stream joined one already in flight: the sets came from
            # an earlier session or the handshake, and this one's slices are encrypted
            # the same way -- without a decryptor of its own, the prelude would be the
            # only clear thing it ever serves.
            self._rtp_decryptor = NalBodyDecryptor(
                self._media_key,
                nalu_header_size=2 if codec == HEVC else 1,
            )
            _LOGGER.info(
                "[FFmpeg] %sthis encrypted RTP stream joined one already in flight: "
                "decrypting its slices with the camera's media key, on sets obtained "
                "outside this session",
                self._label(),
            )
        _LOGGER.info(
            "[FFmpeg] %snone of the first %d video packets carries a parameter set: %s, "
            "and the picture is clean from the next keyframe on",
            self._label(),
            len(packets),
            source,
        )
        return _PayloadPlan(
            "RTP", codec, codec, payload_type, packets, parameter_prelude=prelude
        )

    def _read_head(self, stream: Any) -> streamhead.HeadSets | None:
        """Read the stream head the VTM handshake carried, and say what it was.

        The head is the one out-of-band place a camera's parameter sets exist, and a
        camera whose PS stream never repeats them in-band (a CPD5 doorphone, measured:
        twenty-five seconds of packets, no readable set) cannot be served without it.
        The outcomes each say so in the log, because the head is also the diagnostic
        ground for exactly this failure.
        """
        info = getattr(stream, "stream_info", None)
        text = getattr(info, "streamhead", None) if info is not None else None
        data = streamhead.decode(text)
        if data is None:
            if text:
                _LOGGER.warning(
                    "[FFmpeg] %sthe VTM handshake carried a stream head the bridge cannot "
                    "read (%d characters, not base64): a stream that never repeats its "
                    "parameter sets in-band cannot be served without it",
                    self._label(),
                    len(text),
                )
            else:
                # Most cameras repeat their parameter sets in-band and never need the
                # head, so its absence is debug ground, not a line per session.
                _LOGGER.debug(
                    "[FFmpeg] %sthe VTM handshake carried no stream head", self._label()
                )
            self._head_sets = None
            return None
        sets = streamhead.parameter_sets(data)
        if sets is None:
            _LOGGER.warning(
                "[FFmpeg] %sthe VTM handshake carried %d bytes of stream head with no "
                "complete readable parameter sets in it (head: %s)",
                self._label(),
                len(data),
                data[:256].hex(" "),
            )
        else:
            _LOGGER.info(
                "[FFmpeg] %sthe VTM handshake carried the stream head: %s parameter "
                "sets, %d bytes a mid-GOP join can open on",
                self._label(),
                sets.codec,
                len(data),
            )
        self._head_sets = sets
        return sets

    def _decide_mpeg_ps(self, packets: tuple[bytes, ...]) -> _PayloadPlan:
        inspector = ProgramStreamInspector()
        current = None
        for body in packets:
            current = inspector.feed(body) or current
        # The prefix ended, so its last NAL is closed here rather than left waiting
        # for a delimiter the next packets carry: the sets a keyframe PES overshadows
        # are complete in what the prefix already holds.
        current = inspector.flush() or current
        if current is not None:
            self._remember_ps_parameter_sets(current)
            return _PayloadPlan("MPEG_PS", _MPEG_PS_DEMUXER, None, None, packets)
        if inspector.rejected:
            # The camera sent parameter sets, and none of them read. With a media key the
            # first question is whether they read once decrypted: that is what a camera
            # with Video Encryption on sends, and the cached sets of an earlier session
            # would not help -- the camera's own come after them, under the same ids.
            trial_failure = None
            if self._media_key is not None:
                trial_failure = self._try_decrypt_ps_prefix(packets)
                if trial_failure is None:
                    return _PayloadPlan("MPEG_PS", _MPEG_PS_DEMUXER, None, None, packets)
                # The key had its trial and the sets still do not read: it is not this
                # camera's, and the mid-stream observer must not engage it either.
                self._ps_key_refused = True
            self._warn_unreadable_parameter_sets(inspector, trial_failure)
            return _PayloadPlan("MPEG_PS", _MPEG_PS_DEMUXER, None, None, packets)
        if self._saw_encrypted and self._media_key is not None:
            # Encrypted stream channel, no sets in the prefix to prove the key with: a
            # join against a stream already in flight. Engage on the channel's own
            # evidence; the first keyframe says whether the key was the right one.
            self._engage_ps_decryption(2)
            _LOGGER.info(
                "[FFmpeg] %sencrypted MPEG-PS joined mid-GOP with no parameter sets to "
                "prove the key with: decrypting on the channel's evidence",
                self._label(),
            )
        cached_ps = self._cached_ps_parameter_sets()
        if cached_ps is not None:
            prelude = make_ps_prelude(cached_ps)
            if prelude:
                _LOGGER.info(
                    "[FFmpeg] %sMPEG-PS joined mid-GOP; prepending cached %s parameter "
                    "sets from an earlier session",
                    self._label(),
                    cached_ps.codec,
                )
                return _PayloadPlan(
                    "MPEG_PS",
                    _MPEG_PS_DEMUXER,
                    None,
                    None,
                    packets,
                    container_prelude=prelude,
                )
        if self._head_sets is not None:
            # The camera never repeats its parameter sets in-band, so neither the prefix
            # nor the cache has any: the handshake's head is the join's only opening.
            # The framing comes from the camera's own prefix where it showed any -- the
            # pack a PES of these sets is written into has to be one the demuxer reads.
            sets = PsParameterSets(
                inspector.video_stream_id
                if inspector.video_stream_id is not None
                else _DEFAULT_VIDEO_STREAM_ID,
                inspector.pack_header or DEFAULT_PACK_HEADER,
                self._head_sets.vps,
                self._head_sets.sps,
                self._head_sets.pps,
                codec=self._head_sets.codec,
            )
            prelude = make_ps_prelude(sets)
            if prelude:
                _LOGGER.info(
                    "[FFmpeg] %sMPEG-PS joined mid-GOP with no parameter sets of its "
                    "own; opening on the ones the VTM handshake carried",
                    self._label(),
                )
                return _PayloadPlan(
                    "MPEG_PS",
                    _MPEG_PS_DEMUXER,
                    None,
                    None,
                    packets,
                    container_prelude=prelude,
                )
        # No sets in the prefix, none cached, none in the handshake: the join has nothing
        # to open on, when the prefix really was video -- the wait `_read_prefix` then
        # does reads for the camera's next keyframe rather than letting FFmpeg's probe
        # be the one that guesses.
        self._ps_prefix_without_sets = inspector.video_stream_id is not None
        return _PayloadPlan("MPEG_PS", _MPEG_PS_DEMUXER, None, None, packets)

    def _remember_parameter_sets(
        self, packets: tuple[bytes, ...], codec: str, payload_type: int | None
    ) -> None:
        """Keep the parameter sets this stream opened with, per camera, for the next join.

        The cache is the whole fix: a camera whose stream is already in flight does not send
        them to a session that joins mid-GOP, and the join is served from here. It is per
        serial, process-wide, and never expires -- a camera does not change its parameter
        sets between sessions of the same stream, and the next session that opens one
        overwrites whatever this holds. Stale sets would decode as artifacts until the next
        keyframe, which is the join's own failure mode and better than thirty seconds of
        nothing.
        """
        if payload_type is None:
            return
        prelude = parameter_sets(packets, codec, payload_type)
        if not prelude:
            return
        if not _prelude_is_complete(prelude, codec):
            # The prefix can cut a set mid-fragment: the prelude then holds an SPS
            # with no PPS (or a VPS/SPS with no PPS), and FFmpeg refuses it at the
            # join -- `PPS id out of range` -- until the next keyframe. The PS path
            # refuses partial sets for exactly this reason; an empty cache is the
            # honest state until some session catches the sets whole.
            return
        parameter_cache.remember(self._serial, codec, payload_type, prelude)

    def _cached_parameter_sets(self) -> tuple[str, int, bytes] | None:
        """What an earlier session of this camera opened with, when there is any."""
        return parameter_cache.cached(self._serial)

    def _remember_ps_parameter_sets(self, sets: PsParameterSets) -> None:
        """Keep a complete HEVC parameter set and its PS framing for a later join."""
        if not sets.complete:
            return
        parameter_cache.remember_ps(self._serial, sets)

    def _cached_ps_parameter_sets(self) -> PsParameterSets | None:
        return parameter_cache.cached_ps(self._serial)

    # -- encrypted streams ---------------------------------------------------------

    _HEVC_SET_KINDS = {32: "vps", 33: "sps", 34: "pps"}
    _HEVC_NAL_HEADER_BYTES = 2

    def _hevc_set_kind(self, unit: bytes) -> str | None:
        """The kind of HEVC parameter set a NAL unit claims to be, from its clear header."""
        if (
            len(unit) < self._HEVC_NAL_HEADER_BYTES
            or unit[0] & 0x80
            or unit[0] & 0x01
            or unit[1] & 0x07 == 0
        ):
            return None
        return self._HEVC_SET_KINDS.get((unit[0] >> 1) & 0x3F)

    def _rtp_sets_do_not_read(
        self, packets: tuple[bytes, ...], codec: str, payload_type: int | None
    ) -> bool:
        """True when the parameter sets this prefix carries cannot be read as such.

        A set names itself in its clear NAL header, so plain detection finds a codec
        even on an encrypted stream; whether the set is usable is a question about
        its body, which is where the encryption lives. Both codecs have a structural
        reader now (hevc.unit_problem, h264.sps_problem/pps_problem), so an H.264
        set whose body is ciphertext is refused the same way -- before the header-
        only check's ~6% false-pass could cache it and serve it as a prelude.

        The depacketize is filtered to the video's own payload type when the caller
        knows it: a second payload type's bytes (metadata) must not be structurally
        parsed as this video's sets, where one refusal would condemn the stream.
        """
        annex = self._depacketize_prefix(packets, codec, payload_type=payload_type)
        rest = annex
        while (unit := _annex_b_head(rest)) is not None:
            if codec == HEVC:
                kind = self._hevc_set_kind(unit)
                if kind is not None and unit_problem(kind, unit) is not None:
                    return True
            elif unit:
                kind = unit[0] & 0x1F
                if kind == _H264_SPS and sps_problem(unit) is not None:
                    return True
                if kind == _H264_PPS and pps_problem(unit) is not None:
                    return True
            start = rest.find(_START_CODE)
            rest = rest[start + len(unit) + len(_START_CODE) :]
        return False

    def _depacketize_prefix(
        self, packets: tuple[bytes, ...], codec: str, *, payload_type: int | None
    ) -> bytes:
        """The prefix as one Annex-B buffer, per the depacketizer's own reading."""
        depacketizer = RtpDepacketizer(codec, payload_type=payload_type)
        annex = bytearray()
        for body in packets:
            annex += depacketizer.feed(body)
        depacketizer.flush()
        return bytes(annex)

    def _prefix_claims_parameter_sets(self, packets: tuple[bytes, ...]) -> bool:
        """True when a prefix unit's clear NAL header claims to be a parameter set.

        The one fact that separates a wrong key from a join: an encrypted prefix
        carrying set-shaped units that do not read under the stored key means the
        key, while a prefix of slices means the stream joined one already in
        flight -- its sets live in the cache, and refusing it would be refusing
        the very case the cache exists for. Both codec readings are walked because
        an encrypted H.264 SPS cannot name its own codec, and a wrong-key refusal
        over a join is a camera turned off for nothing.
        """
        for candidate in (HEVC, H264):
            annex = self._depacketize_prefix(packets, candidate, payload_type=None)
            rest = annex
            while (unit := _annex_b_head(rest)) is not None:
                start = rest.find(_START_CODE)
                rest = rest[start + len(unit) + len(_START_CODE) :]
                if not unit:
                    continue
                if candidate == HEVC:
                    if self._hevc_set_kind(unit) is not None:
                        return True
                elif unit[0] & 0x1F == _H264_SPS:
                    # SPS-shaped only, never a bare PPS: 0x48 -- an HEVC filler-data
                    # unit (type 36, layer 0) -- reads as a PPS on byte0 alone, and
                    # claiming on it refused mid-GOP joins with a wrong-key verdict.
                    # `_detect_parameter_set` refuses a bare PPS for exactly this
                    # collision; the claim check must not be weaker than it.
                    return True
        return False

    def _decrypt_rtp_prefix(  # noqa: PLR0912 - one branch per way a candidate can fail
        self, packets: tuple[bytes, ...]
    ) -> tuple[str, int] | None:
        """Name an encrypted RTP payload by trying the media key, and engage decryption.

        Each candidate is a codec with its NAL header size: the prefix is depacketized,
        decrypted with that header size, and read again. The candidate whose parameter
        sets read is the codec -- an H.264 set reading is itself the proof, because the
        byte that names its profile was encrypted; an HEVC set is checked field by
        field, because its clear header would accept anything. An H.264 candidate also
        collects the PPS units behind the SPS that named it: the completeness rule the
        cache write goes through demands both kinds, and a PPS is only identifiable
        once the codec is named (RTP-05). On success the session decrypts its
        elementary stream from here on, and the sets are cached already decrypted, so
        a later join is handed clear ones.
        """
        for candidate, header_size in ((HEVC, 2), (H264, 1)):
            annex = self._depacketize_prefix(packets, candidate, payload_type=None)
            if not annex:
                continue
            decryptor = NalBodyDecryptor(self._media_key, nalu_header_size=header_size)
            decrypted = decryptor.feed(annex) + decryptor.flush()
            units = self._collect_decrypted_sets(decrypted, candidate)
            if not units:
                continue
            # The payload type has to be the one that carried the sets -- a plurality
            # over the whole prefix would let an audio or metadata packet win it, and a
            # depacketizer built on their type skips every video packet it is handed.
            accepted = set(units)
            types = []
            contributed = []
            for body in packets:
                alone = RtpDepacketizer(candidate, payload_type=None)
                annex = alone.feed(body)
                alone.flush()
                kind = _payload_type_of(body)
                # `carries_aac_hbr` reads an AU header section from the RTP payload;
                # handing it the whole VTM packet would read the version and payload
                # type bytes as a section length and refuse everything, and the
                # exclusion below would never fire.
                if annex and kind is not None and not carries_aac_hbr(rtp_payload(body)):
                    # A non-audio body the depacketizer read under this codec: the
                    # fallback's evidence, for the set no single body held whole.
                    # Audio bodies are excluded on purpose -- an AU header section
                    # reads as a whole unit under any codec, and its payload type
                    # filtered into the video's depacketizer would skip every
                    # video packet. A fragment's bodies emit nothing until the
                    # fragment is complete, so a fragmented set contributes its
                    # type only through a body that held it whole.
                    contributed.append(kind)
                    alone_decryptor = NalBodyDecryptor(
                        self._media_key, nalu_header_size=header_size
                    )
                    annex = alone_decryptor.feed(annex) + alone_decryptor.flush()
                rest = annex
                while (unit := _annex_b_head(rest)) is not None:
                    if unit in accepted:
                        if kind is not None:
                            types.append(kind)
                        break
                    start = rest.find(_START_CODE)
                    if start < 0:
                        break
                    rest = rest[start + len(unit) + len(_START_CODE) :]
            if not types:
                # A set fragmented across bodies names no single one of them; the
                # bodies that carried its fragments do, and that is a better answer
                # than none -- a depacketizer with no type filters in whatever else
                # the stream happens to carry.
                types = contributed
            payload_type = max(set(types), key=types.count) if types else None
            self._rtp_decryptor = NalBodyDecryptor(
                self._media_key, nalu_header_size=header_size
            )
            prelude = b"".join(_START_CODE + unit for unit in units)
            # The same completeness rule the clear path enforces: a prefix that cut
            # a set mid-fragment leaves a prelude a join cannot open, and the noise
            # the rule exists to prevent is the same whichever path cached it. The
            # decryption itself is engaged either way -- this session is served.
            if _prelude_is_complete(prelude, candidate):
                parameter_cache.remember(self._serial, candidate, payload_type, prelude)
            _LOGGER.info(
                "[FFmpeg] %sthis RTP stream is encrypted; its parameter sets read once "
                "decrypted with the camera's media key, so the video is served decrypted",
                self._label(),
            )
            return candidate, payload_type
        return None

    def _collect_decrypted_sets(self, decrypted: bytes, candidate: str) -> list[bytes]:
        """The parameter-set units a decrypted prefix reads under this candidate.

        Only a set that reads names the candidate, and only those units open the list --
        an H.264 SPS reading once decrypted is itself the proof, and an HEVC set is
        checked field by field because its clear header would accept anything. Behind
        the SPS that named an H.264 candidate the PPS units are collected too: a PPS
        cannot name the candidate (`_detect_parameter_set` takes SPSs only, because 0x48
        is also an HEVC filler unit), but once the candidate is named a type-8 unit is
        identifiable, and without it the prelude the trial builds never holds kinds
        {7, 8} -- the completeness check refused every successful H.264 trial and the
        cache write never happened, so a later join of an encrypted H.264 camera opened
        on nothing (RTP-05).
        """
        units: list[bytes] = []
        named = False
        rest = decrypted
        while (unit := _annex_b_head(rest)) is not None:
            # Advance before deciding anything about the unit: the decision's
            # `continue` must not skip the advance, or an unreadable set would
            # pin this loop on its own bytes forever.
            start = rest.find(_START_CODE)
            rest = rest[start + len(unit) + len(_START_CODE) :]
            if _detect_parameter_set(unit) == candidate:
                if candidate == HEVC:
                    kind = self._hevc_set_kind(unit)
                    if kind is None or unit_problem(kind, unit) is not None:
                        continue
                elif sps_problem(unit) is not None:
                    # A wrong key decrypts to garbage that false-passes the clear
                    # header ~6% of the time; only a set that reads structurally
                    # proves the key, the same rule the HEVC candidate applies.
                    continue
                named = True
                units.append(unit)
            elif (
                candidate == H264
                and named
                and unit
                and unit[0] & 0x1F == _H264_PPS
                and pps_problem(unit) is None
            ):
                units.append(unit)
        return units if named else []

    def _engage_ps_decryption(self, nalu_header_size: int) -> None:
        """Turn on the session's program-stream decryption with the given header size.

        The parameter-set inspector gets its own decryptor here -- the same
        deterministic walk over the same bytes, keeping a position of its own -- or a
        session that engaged mid-stream would keep showing it ciphertext and never
        cache the sets that do read once decrypted.
        """
        self._ps_decryptor = PsVideoDecryptor(
            self._media_key, nalu_header_size=nalu_header_size
        )
        self._ps_header_size = nalu_header_size
        if self._inspect_decryptor is None:
            self._inspect_decryptor = PsVideoDecryptor(
                self._media_key, nalu_header_size=nalu_header_size
            )

    def _try_decrypt_ps_prefix(self, packets: tuple[bytes, ...]) -> str | None:
        """Decrypt a prefix whose parameter sets did not read, and see whether they do.

        The header size is part of the trial -- HEVC first, because every PS camera of
        this family so far is HEVC, H.264 second. Engaging means every body is decrypted
        ahead of the parameter-set inspector and of FFmpeg alike, and the sets the
        stream opened with are cached already decrypted.

        Returns None when the trial succeeded and decryption is engaged; otherwise the
        reading the trial itself made of the decrypted prefix, and the bytes around
        its parameter sets, so the log names where the key failed instead of leaving
        the failure indistinguishable from a wrong key.
        """
        data = b"".join(packets)
        # The HEVC trial is the first and the one that names a real failure; the
        # placeholder only satisfies the type checker, the loop always runs.
        first_trial = ProgramStreamInspector()
        for header_size in (_HEVC_NAL_HEADER_BYTES, 1):
            decrypted = decrypt_ps(data, self._media_key, nalu_header_size=header_size)
            trial = ProgramStreamInspector()
            # The prefix is a bounded buffer, and its last NAL is still a NAL: the
            # flush closes it. Without it a keyframe PES whose declared length
            # outlives the prefix -- the camera's IDR runs to sixty-odd kilobytes --
            # holds the delimiter of the set before it, and a correct key is tried
            # and refused for a set the walk never finished reading.
            current = trial.feed(decrypted) or trial.flush()
            if current is not None:
                self._engage_ps_decryption(header_size)
                self._remember_ps_parameter_sets(current)
                _LOGGER.info(
                    "[FFmpeg] %sthis MPEG-PS stream is encrypted; its parameter sets "
                    "read once decrypted with the camera's media key, so the video is "
                    "served decrypted",
                    self._label(),
                )
                return None
            if header_size == _HEVC_NAL_HEADER_BYTES:
                first_trial = trial
        at = data.find(b"\x00\x00\x01\x40")
        # Generous on purpose: the story of a miswalked prefix usually begins well
        # before the sets -- the audio packet, the system header -- and the bytes are
        # what turns a guess into a reproduction.
        region = b"" if at < 0 else data[max(0, at - 512) : at + 256]
        rejection = first_trial.rejection or "no parameter set was found in the decrypted prefix"
        return (
            f"the HEVC trial's own reading of the decrypted prefix: "
            f"{first_trial.rejected} refused, first: {rejection}; bytes around the "
            f"first VPS: {region.hex(' ')}"
        )

    def _feed_video_decryptor(self, chunk: bytes) -> bytes:
        """The video-path transform: clear bytes out, whatever the camera sent in.

        Read at call time rather than wired at start, so a decryptor engaged mid-session
        -- the mid-GOP join whose first keyframe is still ahead -- picks up from the next
        NAL boundary without the pump knowing it happened.
        """
        if self._ps_decryptor is not None:
            return self._ps_decryptor.feed(chunk)
        if self._rtp_decryptor is not None:
            return self._rtp_decryptor.feed(chunk)
        return chunk

    def _observe_ps_parameter_sets(
        self, inspector: ProgramStreamInspector | None, bodies: Iterable[bytes]
    ) -> None:
        if inspector is None:
            return
        for body in bodies:
            sets = inspector.feed(body)
            if sets is not None:
                self._remember_ps_parameter_sets(sets)
        if inspector.rejected and not inspector.complete:
            if (
                self._saw_encrypted
                and self._media_key is not None
                and self._ps_decryptor is None
                and not self._ps_key_refused
            ):
                # Sets arrived unreadable on the encrypted channel with the stream
                # already running: a camera with Video Encryption on, whose prefix joined
                # mid-GOP and carried none. The channel is the evidence -- a clear
                # stream whose sets do not read is served as it arrives, and a key the
                # prefix already tried without success is not tried again either. Engage
                # now -- the decryptor syncs at the next NAL boundary, so the picture
                # arrives with the keyframe that carried them -- and say what it means
                # if it does not.
                self._engage_ps_decryption(2)
                _LOGGER.info(
                    "[FFmpeg] %sthe stream's parameter sets arrived unreadable "
                    "mid-session: decrypting from the next keyframe on. If no picture "
                    "follows, the stored media key is not this camera's",
                    self._label(),
                )
                return
            self._warn_unreadable_parameter_sets(inspector)

    def _warn_unreadable_parameter_sets(
        self, inspector: ProgramStreamInspector, trial_failure: str | None = None
    ) -> None:
        """Say, once per session, that the camera's parameter sets do not read, and why.

        The FFmpeg errors this replaces as the first thing in the log -- `VPS 6 does not
        exist`, `PPS id out of range` -- name the symptom and not the cause, and the cause is
        nearly always one setting on the camera. The sets are not cached either: handing them
        to the next join would only repeat the failure there.

        `trial_failure` carries what the key trial itself saw in the decrypted prefix: the
        check its sets failed and the bytes around them, so a failure that is not a wrong
        key -- a stream the decryptor walks differently than the camera writes it -- says
        so in the log instead of reading as one.
        """
        if self._warned_unreadable_sets:
            return
        self._warned_unreadable_sets = True
        if self._media_key is not None:
            _LOGGER.warning(
                "[FFmpeg] %sthe camera's %s parameter sets do not read (%d refused, first: %s), "
                "and the stored media key did not make them read either: the key is likely "
                "not this camera's -- the cloud's copy can be stale. Put the camera's "
                "verification code (the add-on's verification_code option, printed on the "
                "device) in and restart, or turn Video Encryption off for this camera in "
                "the EZVIZ app. %s",
                self._label(),
                inspector.codec,
                inspector.rejected,
                inspector.rejection,
                trial_failure or "",
            )
            return
        _LOGGER.warning(
            "[FFmpeg] %sthe camera's %s parameter sets do not read (%d refused, first: %s), "
            "so FFmpeg cannot decode this stream and they are not cached. That is what a "
            "camera with Video Encryption on sends: turn on the add-on's "
            "decrypt_encrypted_video with the camera's verification_code, or turn Video "
            "Encryption off for this camera in the EZVIZ app and open the stream again",
            self._label(),
            inspector.codec,
            inspector.rejected,
            inspector.rejection,
        )

    def _accept(self, packet: Any) -> bytes | None:
        """Check one VTM packet, and return its body when it is video.

        None means the packet was not on a video channel; an empty body means it was a video
        packet with nothing in it. Three things happen here rather than at each of the two call
        sites -- the prefix read and the pump -- because they must happen the same way in both:
        a video packet is counted once, `first-video` is recorded once, on the first packet that
        actually carries media, and each payload type is timestamped the first time it does.
        """
        if packet.channel not in _STREAM_CHANNELS:
            return None
        if packet.encrypted:
            # The camera has Video Encryption on: the body arrives on the encrypted
            # stream channel, with the container framing and NAL headers clear and the
            # NAL bodies' leading bytes encrypted. With a key the session decrypts
            # downstream; without one the stream is unusable and the message names the
            # setting and the option that fixes it.
            if self._media_key is None:
                raise SessionConfigurationError(
                    "Received an encrypted VTM stream packet, and no media key is "
                    "configured: turn Video Encryption off for this camera in the EZVIZ "
                    "app, or enable decrypt_encrypted_video so the bridge can fetch and "
                    "use the camera's media key"
                )
            self._saw_encrypted = True
        self.metrics.video_packets += 1
        body = packet.body
        if body and _carries_media(body):
            elapsed = self._now() - self._started
            if self.metrics.first_video_at is None:
                self._record("first-video")
            # The first packet of each payload type that carried media, and the last so far. This
            # is what the audio window is measured against, and the reading that turns "the
            # audio is missing" into the one number that says how long a window would have had
            # to be.
            payload_type = _payload_type_of(body)
            span = self._media.get(payload_type)
            if span is None:
                self._media[payload_type] = _MediaSpan(first=elapsed, last=elapsed)
            else:
                span.last = elapsed
                span.packets += 1
        return body

    def _report_prefix(self, packets: tuple[bytes, ...]) -> None:
        """Log what the leading packets are, and where the video starts in them.

        Diagnostic only -- the decision is made either way -- and for a payload the remux
        cannot use the packets are printed one by one. An RTP header is 12 bytes plus up to 60
        bytes of CSRC list plus a variable-length extension, so the media can begin well past
        what a 24-byte head shows; a few consecutive packets are what answers "where does the
        video start, and what codec is it".
        """
        data = b"".join(packets)
        transport, offset = classify_payload(data) if data else ("UNKNOWN", -1)
        _LOGGER.info(
            "[FFmpeg] %spayload transport=%s at offset=%d head=%s",
            self._label(),
            transport,
            offset,
            data[:24].hex(" "),
        )
        if transport == "MPEG_PS":
            # FFmpeg identifies a PS codec on its own, so the dump would only be noise.
            return
        for index, body in enumerate(packets):
            _LOGGER.info(
                "[FFmpeg] %spacket[%d] len=%d rtp=%s head=%s",
                self._label(),
                index,
                len(body),
                _describe_rtp_header(body),
                body[:_PACKET_DUMP_HEAD].hex(" "),
            )
            try:
                payload = rtp_payload(body)
            except PyEzvizError as err:
                _LOGGER.info(
                    "[FFmpeg] %spacket[%d] rtp payload: %s",
                    self._label(),
                    index,
                    err,
                )
                continue
            _LOGGER.info(
                "[FFmpeg] %spacket[%d] rtp payload+%d=%s",
                self._label(),
                index,
                len(body) - len(payload),
                payload[:_PACKET_DUMP_PAYLOAD].hex(" "),
            )

    def _pump_vtm_to_ffmpeg(  # noqa: PLR0912 - one pump, every packet's way through it
        self, packets: Iterator[Any], ffmpeg: subprocess.Popen[bytes], plan: _PayloadPlan
    ) -> None:
        """VTM packets -> FFmpeg's pipes, until the stream ends or the session aborts.

        The leading packets were read before FFmpeg was started, because they are what chose
        its demuxer, so they go in first and the iterator then continues from the packet that
        read stopped at. An RTP payload goes through the depacketizer one packet at a time:
        what FFmpeg is reading is an elementary stream, and RTP is not one.
        """
        stdin = ffmpeg.stdin
        if stdin is None:  # pragma: no cover - Popen(stdin=PIPE) always provides one
            raise PyEzvizError("FFmpeg was started without a stdin pipe")
        # With audio to interleave, the video goes through the bounded queue: FFmpeg probes
        # the video before it opens the audio, and its interleaver reads the video with a
        # delay a blocking stdin turns into a parked pump -- the deadlock that muted
        # sessions whose camera kept sending audio. Without audio there is no interleaver
        # and the blocking stdin is the backpressure that reaches the camera.
        video_pipe = self._video_pipe
        video_sink = video_pipe if video_pipe is not None else stdin
        depacketizer = (
            RtpDepacketizer(plan.codec, payload_type=plan.payload_type)
            if plan.codec is not None
            else None
        )
        audio_depacketizer = (
            AacHbrDepacketizer(
                config=_audio_config(plan), payload_type=plan.audio_payload_type
            )
            if plan.audio_payload_type is not None
            else None
        )
        sinks = _Sinks(
            video=video_sink,
            depacketizer=depacketizer,
            audio=self._audio_pipe,
            audio_depacketizer=audio_depacketizer,
            now=self._now,
            video_transform=self._feed_video_decryptor,
        )
        # Armed only when there is an audio input to give up, and stopped by the teardown below.
        # A silent camera's audio must not be able to hold the video behind it, and only a
        # thread can notice that while the pump is blocked writing.
        stall_stop, stall_watchdog = self._start_stall_watchdog(sinks, audio_depacketizer)
        ps_inspector = ProgramStreamInspector() if plan.transport == "MPEG_PS" else None
        # The inspector reads through its own decryptor when the session decrypts: the
        # same deterministic walk over the same bytes, keeping a position of its own.
        # `_engage_ps_decryption` makes it, at decision time or mid-stream -- reading
        # the session's decryptor at call time is what lets a late engagement reach it.
        try:
            self._observe_ps_parameter_sets(
                ps_inspector, self._inspect_bodies(self._inspect_decryptor, plan.packets)
            )
            if audio_depacketizer is None:
                self._replay_prefix(sinks, plan)
            else:
                # The audio half of the prefix first, and this is an ordering the process
                # depends on rather than a preference. FFmpeg opened the video input and, if
                # it has no frame in its pipe yet, blocks there without ever reaching the
                # audio input; the prefix is already in memory, so the packets are written in
                # the only order that cannot fill a pipe waiting for a reader that is waiting
                # for the pipe.
                self._replay_prefix(sinks, plan, audio=True)
                self._replay_prefix(sinks, plan, audio=False)

            # include_control=True is what makes an idle session interruptible: while
            # the camera sleeps the only traffic is control packets, which the library
            # otherwise handles and swallows -- and then this loop would never come back
            # to check the cancel flag.
            for packet in packets:
                if self._cancel.is_set():
                    break
                body = self._accept(packet)
                if body is not None:
                    self._observe_ps_parameter_sets(
                        ps_inspector, self._inspect_bodies(self._inspect_decryptor, (body,))
                    )
                    sinks.feed(body)
        except BrokenPipeError:
            # FFmpeg is gone; the reader side reports why the session ended. A
            # ConnectionResetError is not this clause's business: it is the camera
            # dropping the connection, and it goes to the error record so the hub
            # can classify it as a camera-side ending, not a clean one.
            return
        except Exception as err:  # noqa: BLE001 - handed to run() to raise in its thread
            # A shut-down socket surfaces here as an OSError or a DeviceException. That
            # is how abort() stops this loop, so it is an outcome, not a failure.
            if not self._cancel.is_set():
                self._writer_error = err
        finally:
            stall_stop.set()
            if stall_watchdog is not None:
                stall_watchdog.join(timeout=_AUDIO_STALL_POLL + _WRITER_JOIN_TIMEOUT)
            # Whatever the decryptors still hold is clear video the camera sent; it
            # belongs in the pipe before the pipe closes, not lost to the teardown.
            for decryptor in (self._ps_decryptor, self._rtp_decryptor):
                if decryptor is not None:
                    with suppress(OSError, ValueError):
                        tail = decryptor.flush()
                        if tail:
                            video_sink.write(tail)
            # Before the report, and the order is the point: releasing the pipe is what turns the
            # audio still queued in it into a counted loss, and the report is where the count is
            # read. FFmpeg gets its EOF here rather than a few lines below, which is where it was
            # always going to come from anyway.
            self._close_audio()
            # Frames the depacketizer produced while the watchdog was giving the audio
            # up never reached the pipe at all, so the pipe's own count cannot see them:
            # folded in here, they surface in the same close-path report, or the loss
            # would be undercounted by exactly the packets in flight at the give-up.
            self._audio_lost += sinks.dropped_audio_bytes
            self._finish_video_pipe(video_pipe)
            if depacketizer is not None:
                self._finish_depacketizer(depacketizer)
                self._report_audio(audio_depacketizer, plan)
            # EOF for FFmpeg, which is what ends a session that stopped on its own. With
            # the video queue the wrapper is already closed above and this close is the
            # same idempotent one; without it, this is the only close there is.
            with suppress(OSError):
                stdin.close()

    def _report_payload_types(self, depacketizer: RtpDepacketizer) -> None:
        """Log what each RTP payload type carried, for a session that carried more than one.

        The count of the payload type that is not the elementary stream says how much was
        discarded and nothing about what it was, and those are different faults: a second media
        stream dropped on the floor is a stream to go and read, more of the camera's metadata is
        the session working as intended. The count of packets carrying media is the first thing
        that separates them, and the first bytes of each type's media are what names it.

        A session whose only payload type is the elementary stream's own says nothing: that is
        the shape of every stream that works, and printing it once per session would be noise.
        The bytes are behind the diagnostic flag, like the leading-packet dump that answers the
        same question about the start of a session; the counts are not, because a discarded
        second stream has to be visible without one.
        """
        stats = depacketizer.payload_types
        own = depacketizer.payload_type
        if own is not None and all(stat.payload_type == own for stat in stats):
            # Only the type the codec was named from. Without one -- a depacketizer built
            # without a filter -- there is nothing to compare against, and every type it saw is
            # one the caller does not already know about, so it is reported.
            return
        for stat in stats[:_PAYLOAD_TYPE_REPORT_MAX]:
            sizes = f", payload {stat.smallest}..{stat.largest} byte(s)" if stat.media else ""
            _LOGGER.info(
                "[FFmpeg] %spayload type PT%s: %d packet(s), %d carrying media, "
                "%d with an empty payload%s",
                self._label(),
                stat.payload_type,
                stat.packets,
                stat.media,
                stat.packets - stat.media,
                sizes,
            )
            if self._ffmpeg_stderr and stat.payload:
                _LOGGER.info(
                    "[FFmpeg] %spayload type PT%s first media packet: %s payload=%s",
                    self._label(),
                    stat.payload_type,
                    _describe_rtp_header(stat.header),
                    stat.payload.hex(" "),
                )
        if len(stats) > _PAYLOAD_TYPE_REPORT_MAX:
            _LOGGER.info(
                "[FFmpeg] %s%d further payload type(s) not shown",
                self._label(),
                len(stats) - _PAYLOAD_TYPE_REPORT_MAX,
            )

    def _finish_video_pipe(self, video_pipe: _VideoPipe | None) -> None:
        """Close the video queue, and say what it lost: same release as the audio's pipe.

        Closing is what turns what never reached FFmpeg into a counted loss -- the queue is
        not flushed, because the session is over -- and the count is reported here so the
        report is read once the number is final. FFmpeg gets its EOF from the descriptor
        the close releases.
        """
        if video_pipe is None:
            return
        video_pipe.close()
        if video_pipe.dropped:
            _LOGGER.warning(
                "[FFmpeg] %s%d byte(s) of the video never reached FFmpeg: the session "
                "dropped %d of the chunks queued for a stdin that stayed full, and "
                "the stream jumps where they were",
                self._label(),
                video_pipe.dropped,
                video_pipe.dropped_chunks,
            )

    def _end_stalled_audio(self, sinks: _Sinks) -> None:
        """Give the audio input up when it has gone quiet long enough to hold the video back.

        Nothing about this is optional. FFmpeg reads a packet from every input before it muxes
        any, so an input the camera has stopped feeding is not silence to FFmpeg, it is a demuxer
        thread blocked in `read` -- with the muxer behind it waiting for that stream, the video
        pipe filling, and the session producing nothing at all while the camera keeps streaming.
        Measured: a stack sample of the stalled process sits in `read` on the audio descriptor,
        and closing its write end brings the video back within a few seconds. The alternative to
        this is a session that dies silently the first time the camera pauses its audio.

        What it costs is stated where it is decided: from here on this session has no sound. The
        threshold and the reason it is long are on `_AUDIO_STALL_SECONDS`.
        """
        if not sinks.give_up_audio():
            return
        self._audio_ended_at = sinks.now() - self._started
        _LOGGER.warning(
            "[FFmpeg] %saudio: nothing from the camera for %gs, so the audio input is ended "
            "and this session keeps the video only; FFmpeg stops muxing altogether on an "
            "input with no data in it",
            self._label(),
            _AUDIO_STALL_SECONDS,
        )

    def _start_stall_watchdog(
        self, sinks: _Sinks, audio_depacketizer: AacHbrDepacketizer | None
    ) -> tuple[threading.Event, threading.Thread | None]:
        """Arm the audio-stall watchdog. Returns its stop signal, and the thread when there is
        an audio input for it to give up."""
        stop = threading.Event()
        if audio_depacketizer is None:
            return stop, None
        watchdog = threading.Thread(
            target=self._watch_audio_stall,
            args=(sinks, stop),
            name=f"audio-stall-{self._serial}",
            daemon=True,
        )
        watchdog.start()
        return stop, watchdog

    def _watch_audio_stall(self, sinks: _Sinks, stop: threading.Event) -> None:
        """Call `_end_stalled_audio` when the clock says so, whatever the pump is doing.

        A thread, because the pump is the one that would otherwise make the decision and it is
        the one that is blocked by then: the video pipe stops being drained the moment FFmpeg's
        audio demuxer starts waiting, and it holds well under a second of a 1080p stream, so the
        pump is inside `stdin.write` long before a silent audio input has been silent long
        enough. Daemon and polling, so a session that ends normally leaves nothing behind.
        """
        while not stop.wait(_AUDIO_STALL_POLL):
            if sinks.audio is None:
                return
            if sinks.now() - sinks.audio_at > _AUDIO_STALL_SECONDS:
                self._end_stalled_audio(sinks)
                return

    def _inspect_bodies(
        self, decryptor: PsVideoDecryptor | None, bodies: Iterable[bytes]
    ) -> tuple[bytes, ...]:
        """The bodies as the parameter-set inspector should see them: decrypted, when
        the session decrypts and the inspector has a decryptor of its own."""
        if decryptor is None:
            return tuple(bodies)
        return tuple(decryptor.feed(body) for body in bodies)

    def _replay_prefix(
        self, sinks: _Sinks, plan: _PayloadPlan, *, audio: bool | None = None
    ) -> None:
        """Write the leading packets, in one pass, or in the audio half of one.

        `audio` selects which half: None writes all of them in order, True only the audio
        packet(s), False only the rest. It exists because the audio has to be in its pipe
        before anything can fill the video pipe -- see the pump -- and because doing that here,
        once, keeps the two passes from being two loops that quietly disagree about which
        packet belongs to which half.

        A join whose packets carry no parameter sets opens on the cached ones, written before
        the replay and for the same reason the replay exists: FFmpeg's probe reads what is at
        the head of its stdin, and a probe that finds slices with no sets names no codec.
        """
        if audio is not False and plan.parameter_prelude:
            sinks.video.write(plan.parameter_prelude)
        if audio is not False and plan.container_prelude:
            sinks.video.write(plan.container_prelude)
        for body in plan.packets:
            owns = sinks.owns_audio(body)
            if audio is None or owns == audio:
                sinks.feed(body)

    def _finish_depacketizer(self, depacketizer: RtpDepacketizer) -> None:
        """Flush and report one codec's depacketizer, where the stream ends rather than where
        it breaks.

        A fragment whose end never arrived is media that did not make it out, and it belongs
        in the counts rather than in silence; and the difference between "the camera sent
        nothing" and "the camera sent something this bridge misread" is the whole reason
        those counts exist, so a non-zero one is said loudly and not only printed.
        """
        depacketizer.flush()
        self._report_payload_types(depacketizer)
        if depacketizer.dropped or depacketizer.skipped:
            _LOGGER.warning(
                "[FFmpeg] %sthe %s depacketizer dropped %d unreadable packet(s) and "
                "skipped %d carrying another RTP payload type",
                self._label(),
                depacketizer.codec,
                depacketizer.dropped,
                depacketizer.skipped,
            )

    def _packet_cadence(self, payload_type: int | None, *, audio: bool = True) -> str:
        """The interval measured between a type's packets, and the rate it implies. Empty when
        the session is too short to say anything.

        A cross-check, never a decision: the sample rate is not in the payload at all, so the
        one this session uses comes from the family's SDP convention, and this is the reading
        that confirms or contradicts it -- in the log, where it can be compared, rather than in
        a comment nobody can check. Per packet, which for `AAC-hbr` is per Access Unit (the mode
        puts one in each), so a camera that bundled several would skew it.

        `audio=False` for a payload type that is only known to have carried media: 40 ms between
        packets is an ordinary second video stream and a nonsense sample rate for one, and the
        plausibility guard below cannot tell those apart -- it tests the interval, not the kind
        of stream it came from. That caller gets the interval and no reading of it.
        """
        span = self._media.get(payload_type)
        if (
            span is None
            or span.packets < _CADENCE_MIN_PACKETS
            or span.last - span.first < _CADENCE_MIN_SECONDS
        ):
            return ""
        per_packet = (span.last - span.first) / (span.packets - 1)
        interval = (
            f", {span.packets} packet(s) over {span.last - span.first:.1f}s = "
            f"{per_packet * 1000:.1f} ms each"
        )
        if not audio:
            return interval
        if not _AAC_FRAME_SECONDS[0] <= per_packet <= _AAC_FRAME_SECONDS[1]:
            return ""
        return f"{interval}, " + (
            f"{_AAC_FRAME_SAMPLES / per_packet / 1000:.1f} kHz if a frame is "
            f"{_AAC_FRAME_SAMPLES} samples"
        )

    def _report_audio(
        self, audio: AacHbrDepacketizer | None, plan: _PayloadPlan
    ) -> None:
        """Say what became of the camera's audio, including when nothing did.

        The line that matters when this goes wrong is the one carrying the time a second
        payload type's media actually started, beside the time the video did and the window
        the session was willing to wait: the window is the one number that decides whether a
        camera's audio is served, and a number nobody can correct from a log is a number that
        stays wrong. That is why the offset is recorded for every payload type, not only for
        the one being served -- the case worth explaining is the one where the audio is never
        handed to FFmpeg at all.

        The config is printed with the provenance of its channel count, because that is the
        only part of it the payload can answer: a session reading it from the camera's bytes
        and one falling back to the family's default are the same four hex digits otherwise,
        and the difference is exactly what somebody debugging a stereo camera needs to see.
        """
        others = {
            payload_type: span
            for payload_type, span in self._media.items()
            if payload_type is not None and payload_type != plan.payload_type
        }
        video = self._media.get(plan.payload_type)
        video_at = video.first if video is not None else 0.0
        audio_span = self._media.get(audio.payload_type) if audio is not None else None
        audio_at = audio_span.first if audio_span is not None else video_at
        if audio is not None:
            source = (
                "channels read from the stream"
                if plan.audio_channels is not None
                else "channels from the family default"
            )
            _LOGGER.info(
                "[FFmpeg] %saudio: PT%s %s config=%#06x (%s; %s), %d packet(s), %d AU(s), "
                "%d unreadable%s, first media at +%.3fs (video at +%.3fs)",
                self._label(),
                audio.payload_type,
                audio.codec,
                audio.config,
                describe_config(audio.config),
                source,
                audio.packets,
                audio.aus,
                audio.dropped,
                self._packet_cadence(audio.payload_type),
                audio_at,
                video_at,
            )
            if self._audio_ended_at is not None:
                _LOGGER.info(
                    "[FFmpeg] %sthe audio input was ended at +%.3fs of silence from the camera; "
                    "what was written before that is in the stream",
                    self._label(),
                    self._audio_ended_at,
                )
            if self._audio_lost:
                _LOGGER.warning(
                    "[FFmpeg] %s%d byte(s) of the camera's audio never reached FFmpeg: the "
                    "session could not hand over everything it was given",
                    self._label(),
                    self._audio_lost,
                )
            if audio.dropped:
                _LOGGER.warning(
                    "[FFmpeg] %sthe %s depacketizer dropped %d packet(s): the camera's audio "
                    "is not the shape this bridge reads it as",
                    self._label(),
                    audio.codec,
                    audio.dropped,
                )
            return
        for payload_type, span in others.items():
            _LOGGER.info(
                "[FFmpeg] %spayload type PT%s carried media, first at +%.3fs, last at +%.3fs "
                "(video at +%.3fs), and was not served: %s%s",
                self._label(),
                payload_type,
                span.first,
                span.last,
                video_at,
                _why_not_served(self._audio_window, self._window_closed_at, span.first),
                self._packet_cadence(payload_type, audio=False),
            )
        if not others and self._audio_window > 0 and self._ffmpeg_stderr:
            # Behind the diagnostic, unlike the two lines above: it is the shape of every RTP
            # session whose camera has no audio, which is not a fault and not something to
            # print on every session that runs. The lines above are not, because a second
            # stream being thrown away is exactly what somebody has to be able to see.
            _LOGGER.info(
                "[FFmpeg] %saudio: no media on a second payload type within %gs of the video "
                "prefix; serving video only",
                self._label(),
                self._audio_window,
            )

    def _close_audio(self) -> None:
        """Release the audio pipe, once, whichever path is tearing the session down."""
        with self._lock:
            pipe, self._audio_pipe = self._audio_pipe, None
        if pipe is not None:
            # Idempotent: the stall watchdog may have closed it already. The first close is the one
            # that counts the tail still queued, which is why the count is read after it.
            pipe.close()
            self._audio_lost = pipe.dropped

    def _pump_ffmpeg_to_consumer(self, ffmpeg: subprocess.Popen[bytes], output: BinaryIO) -> None:
        """FFmpeg stdout -> the consumer, until EOF or the session is cancelled.

        Deliberately not "block on read until FFmpeg dies". A real FFmpeg that is still
        probing an input which never delivers a byte does not act on SIGTERM -- it is
        inside the read, not in its event loop -- so a session whose camera stayed mute
        would hang here even though everything else had been told to stop. Waiting with
        a timeout and checking the cancel flag makes the exit ours rather than FFmpeg's.

        `read1` rather than `read`: `read` only returns once it has filled the whole
        buffer, which would hold up to 64 KiB of a live stream back and put that delay
        into the `first-byte` measurement. `read1` returns what has arrived, and since it
        never leaves anything buffered behind, `select` stays authoritative.
        """
        stdout = ffmpeg.stdout
        if stdout is None:  # pragma: no cover - Popen(stdout=PIPE) always provides one
            raise PyEzvizError("FFmpeg was started without a stdout pipe")
        while True:
            if self._cancel.is_set():
                return
            try:
                ready, _, _ = select.select([stdout], [], [], _OUTPUT_POLL_INTERVAL)
            except (OSError, ValueError):
                return
            if not ready:
                continue
            chunk = stdout.read1(_READ_SIZE)
            if not chunk:
                return
            if self.metrics.first_byte_at is None:
                self._record("first-byte")
            output.write(chunk)
            output.flush()
            self.metrics.bytes_out += len(chunk)

    def _on_deadline(self) -> None:
        """No video within the budget: let the camera go back to sleep.

        Keyed on the first VTM video packet rather than the first byte out, because
        FFmpeg needs a few frames before it emits anything and that delay is ours, not
        the camera's. The check and the recording share a lock: the budget expiring and
        the first video arriving are two threads racing over one verdict, and a session
        that delivered a frame must not be closed -- and charged to the cooldown -- as
        one that never woke.
        """
        with self._first_video_lock:
            if self.metrics.first_video_at is None:
                self.abort("no video")

    def _record(self, event: str) -> None:
        """Timestamp a lifecycle event and report it while it is happening."""
        elapsed = self._now() - self._started
        if event == "opened":
            self.metrics.opened_at = elapsed
        elif event == "first-video":
            with self._first_video_lock:
                self.metrics.first_video_at = elapsed
        elif event == "first-byte":
            self.metrics.first_byte_at = elapsed
        if self._on_event is not None:
            self._on_event(event, elapsed)

    def _reap_ffmpeg(self, ffmpeg: subprocess.Popen[bytes] | None) -> None:
        """Make sure the remux process is gone before the session is considered over."""
        if ffmpeg is None:
            return
        if ffmpeg.poll() is None:
            with suppress(OSError):
                ffmpeg.terminate()
        try:
            ffmpeg.wait(timeout=_FFMPEG_REAP_TIMEOUT)
        except subprocess.TimeoutExpired:
            ffmpeg.kill()
            # Bounded, deadline-based: an unbounded `wait()` here is the one place a
            # process outside this module could hold the teardown forever, and SIGKILL
            # is not a guarantee either -- see the constants above (SESS-03).
            deadline = time.monotonic() + _FFMPEG_KILL_WAIT
            while ffmpeg.poll() is None and time.monotonic() < deadline:
                time.sleep(_FFMPEG_KILL_POLL)
            if ffmpeg.poll() is None:
                _LOGGER.warning(
                    "[FFmpeg] %sdid not exit even after SIGKILL; giving up on reaping it",
                    self._label(),
                )
        # The video's stdin goes through the pipe when one owns it: a wedged pump may
        # still be draining, and closing the bare wrapper would free the descriptor
        # while the pipe's own closed flag still says open -- the one place the
        # teardown could hand a recycled fd to a write. The pipe sets its flag before
        # releasing the fd; the pump's own finish finds it closed and does nothing.
        video_pipe = self._video_pipe
        if video_pipe is not None:
            video_pipe.close()
        elif ffmpeg.stdin is not None:
            with suppress(OSError):
                ffmpeg.stdin.close()
        if ffmpeg.stdout is not None:
            with suppress(OSError):
                ffmpeg.stdout.close()
