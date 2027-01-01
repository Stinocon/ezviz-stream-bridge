"""One camera's own stream, opened on the camera's own network.

The cloud session joins a stream the camera is already sending: a camera that never
repeats its parameter sets in-band then serves nothing at all, because the join
arrives between keyframes and waits for a keyframe the relay may never carry. The
LAN session is the other way in: the camera's own SDK stream, requested from the
camera itself, which starts with a keyframe because there was nothing before it.

The transport is `pyezvizapi`'s live layer -- source selection, the CAS handshake,
the remux. What this module owns is the lifecycle the hub already knows: one
session object per camera, `run` feeding the shared output, `abort` from the
outside, and a fallback -- when the camera's LAN stream cannot be established, the
cloud session this object wraps takes over, so a `prefer_lan` camera is never
served worse than the same camera without the option.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Any, BinaryIO

from pyezvizapi.exceptions import PyEzvizError
from pyezvizapi.streaming.capture import AutoClipSource
from pyezvizapi.streaming.live import LiveMpegtsStream
from pyezvizapi.streaming.local.hcnetsdk.protocol_types.endpoints import HcNetSdkLanEndpoint
from pyezvizapi.streaming.local.session import (
    copy_local_stream_to_mpegts,
    hcnetsdk_command_port_native_lan_live_view_plan,
    open_hcnetsdk_command_port_generated_multi_socket_stream,
)
from pyezvizapi.streaming.local.transport import get_local_sdk_stream_credentials_from_client
from pyezvizapi.streaming.selection import AutoMediaStream

from .session import DEFAULT_FIRST_VIDEO_TIMEOUT, CloudSession, SessionMetrics

_LOGGER = logging.getLogger(__name__)

# The LAN attempt's budget when the configured one cannot apply. `first_video_timeout`
# reaches the proxy as "0 waits indefinitely", but the LAN transport needs a positive
# finite startup deadline of its own, so an unbounded budget falls back to the default
# rather than becoming an error about a number the user never chose.
DEFAULT_LAN_BUDGET = DEFAULT_FIRST_VIDEO_TIMEOUT

# How long the WHOLE LAN phase may take: every LAN candidate a camera has (its own serial,
# the kit's halves, the command port) draws from this one deadline, instead of each getting
# a full `first_video_timeout`. Measured on a CPD5 doorbell kit (2026-12-31): a kit serial
# plus two halves plus the command port, each with its own 25 s, put the cloud fallback at
# 29-35 s after the consumer connected -- past the 30 s go2rtc gives a source that has not
# produced anything, so the fallback could never serve the consumer whose request paid for
# it and the camera looped (219 sessions in 7 h, 1 served). The arithmetic for the bound:
# go2rtc abandons a silent source at 30 s; a cloud fallback needs its handshake (~0.7 s
# measured) plus FFmpeg's 25.45 s probe to reach a first byte, so at most ~3.8 s is left to
# spend on LAN and still leave the cloud path reachable within the same consumer.
# Every camera that works over its LAN stream starts with a keyframe and answers quickly;
# a slower LAN answer would arrive after the consumer was gone anyway.
LAN_PHASE_BUDGET = 3.5


class _LanUnavailableError(Exception):
    """The camera's LAN stream could not be established; the cloud session takes over.

    Raised only while nothing has been served, so the fallback never replaces a
    stream a consumer was already reading.
    """

    def __init__(self, cause: BaseException) -> None:
        super().__init__(str(cause))
        self.cause = cause


def _open_live_stream(  # noqa: PLR0913 - each value is one the tests inject separately
    client: Any,
    serial: str,
    *,
    cas_serial: str | None = None,
    ffmpeg_path: str,
    startup_timeout: float,
    close_timeout: float,
) -> tuple[LiveMpegtsStream, AutoMediaStream]:
    """Open the camera's own MPEG-TS stream the way `pyezvizapi`'s live layer does.

    Local first, cloud nowhere: the transport's own cloud fallback is turned off,
    because it would hand the consumer the same mid-GOP join this path exists to
    avoid, silently -- the bridge's cloud session is the fallback here, and its
    serving keeps every diagnostic line the cloud path has always logged.

    `cas_serial` names the device to the cloud CAS when the streaming serial is not
    the one the CAS knows it by: a doorbell kit streams under the pair's hyphenated
    serial, while the CAS hands a device's credentials to the device's own one.
    None asks the transport to do what it has always done.
    """
    options: AutoClipSource
    if cas_serial is None:
        options = AutoClipSource(mode="auto", allow_cloud_fallback=False, timeout=startup_timeout)
    else:
        options = AutoClipSource(
            mode="auto",
            allow_cloud_fallback=False,
            timeout=startup_timeout,
            credentials=get_local_sdk_stream_credentials_from_client(
                client,
                serial,
                cas_serial=cas_serial,
                fetch_media_key=False,
            ),
        )
    source = AutoMediaStream(client, serial, options)
    stream = LiveMpegtsStream(
        source,
        ffmpeg_path,
        startup_timeout=startup_timeout,
        close_timeout=close_timeout,
    )
    return stream, source


def _command_port_endpoint_from_client(client: Any, serial: str) -> HcNetSdkLanEndpoint:
    """The camera's LAN endpoint, from the metadata the account already holds.

    The same lookup `pyezvizapi`'s own capture path runs: the pagelist entry's
    CONNECTION mapping, with the command port the camera declares or 8000.
    """
    devices = client.get_device_infos(serial)
    device = None
    if isinstance(devices, dict):
        if isinstance(devices.get("CONNECTION"), dict):
            device = devices
        else:
            for value in devices.values():
                if isinstance(value, dict) and isinstance(value.get("CONNECTION"), dict):
                    device = value
                    break
    if not isinstance(device, dict):
        raise PyEzvizError(f"Could not find CONNECTION metadata for {serial}")
    return HcNetSdkLanEndpoint.from_connection(serial, device.get("CONNECTION"))


def _open_command_port_stream(
    client: Any,
    serial: str,
    *,
    media_key: str,
    timeout: float,
) -> Any:
    """Open the camera's port-8000 HCNetSDK preview stream, the app's other way in.

    The CAS dialect is the app's first choice, and this is the other one: the
    Hikvision command port, logged in with the camera's verification code --
    the same code the bridge already keeps as the camera's media key -- running
    the app-observed live-view plan, whose last step asks the camera for an
    I-frame. A camera that answers here is served from its own network, and a
    camera that does not is no worse off than the fallback it reaches next.
    """
    endpoint = _command_port_endpoint_from_client(client, serial)
    _LOGGER.info(
        "[LAN]  the command port of %s is at %s:%d, username admin",
        serial,
        endpoint.host,
        endpoint.command_port,
    )
    return open_hcnetsdk_command_port_generated_multi_socket_stream(
        endpoint,
        hcnetsdk_command_port_native_lan_live_view_plan(),
        password=media_key,
        timeout=timeout,
    )


class _CountingOutput:
    """The hub's output, with the session's own accounting kept honest.

    The command-port remux is `pyezvizapi`'s, and it owns the packet pump: what
    the session still owns is the moment the first byte reaches the consumer
    and how many bytes left through it.
    """

    def __init__(self, session: LanSession, output: BinaryIO) -> None:
        self._session = session
        self._output = output
        self.started = False

    def write(self, chunk: bytes) -> int:
        if not self.started:
            self.started = True
            self._session._record_first_video()
        self._session._own_metrics.bytes_out += len(chunk)
        return self._output.write(chunk)

    def flush(self) -> None:
        return self._output.flush()


class LanSession:
    """A cancellable camera-LAN -> MPEG-TS session, with the cloud session as fallback.

    Built by the proxy around a `CloudSession` it did not start: if the LAN stream
    cannot be established, that cloud session runs instead, and the hub never
    learns the difference -- one session object, one set of lifecycle lines.
    """

    def __init__(  # noqa: PLR0913 - every one of these is injected by a test
        self,
        client: Any,
        serial: str,
        cloud: CloudSession,
        *,
        ffmpeg_path: str = "ffmpeg",
        first_video_timeout: float = DEFAULT_FIRST_VIDEO_TIMEOUT,
        connection_id: int | None = None,
        on_event: Callable[[str, float], None] | None = None,
        media_key: str | None = None,
        verification_code_in_use: bool = False,
        open_live: Callable[..., tuple[Any, Any]] | None = None,
        open_command_port: Callable[..., Any] | None = None,
        copy_to_output: Callable[..., None] | None = None,
        close_timeout: float = 15.0,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._client = client
        self._serial = serial
        self._cloud = cloud
        self._ffmpeg_path = ffmpeg_path
        self._first_video_timeout = first_video_timeout
        self._connection_id = connection_id
        self._on_event = on_event
        # The camera's verification code, which the command-port login answers
        # with. None skips that attempt: without it there is nothing to log in
        # with, and the cloud session is the honest next step.
        self._media_key = media_key
        # Whether that stored key is the camera's verification code from the options: the
        # command-port login wants that code, and a cloud-fetched media key is not
        # guaranteed to be it.
        self._verification_code_in_use = verification_code_in_use
        self._open_live = open_live or _open_live_stream
        self._open_command_port = open_command_port or _open_command_port_stream
        self._copy_to_output = copy_to_output or copy_local_stream_to_mpegts
        self._close_timeout = close_timeout
        self._now = monotonic
        self._started = monotonic()

        self._own_metrics = SessionMetrics()
        # The AutoMediaStream's own accounting, read once the session has ended, for
        # the close line's packet count: a camera-side number, not a byte count.
        self._source: Any = None
        self._lock = threading.Lock()
        self._abort_reason: str | None = None
        self._stream: Any = None
        self._delegated = False

    @property
    def abort_reason(self) -> str | None:
        """Why the session ended, or None while it is still live.

        Follows the cloud session once the fallback has taken over, because from
        that moment the cloud session is the one whose ending the log describes.
        """
        with self._lock:
            # The flag is written by run() on its own thread and read here from
            # any thread; the lock gives the read the same happens-before the
            # write does. The cloud session is asked OUTSIDE the lock: nesting
            # this lock with the cloud session's own would order them, and the
            # abort path takes this one first -- the reverse order elsewhere
            # would deadlock.
            delegated = self._delegated
            reason = self._abort_reason
        if delegated:
            return self._cloud.abort_reason
        return reason

    @property
    def metrics(self) -> SessionMetrics:
        """The timings and counts of whichever session actually served."""
        with self._lock:
            delegated = self._delegated
            own = self._own_metrics
        if delegated:
            # Outside the lock, same rule as abort_reason above.
            return self._cloud.metrics
        return own

    def abort(self, reason: str) -> None:
        """End the session: close the LAN stream, and say why in the close line."""
        with self._lock:
            if self._abort_reason is None:
                self._abort_reason = reason
        self._close_stream_quietly()
        # The fallback, started or not: a cloud session that never ran keeps only
        # the reason, and one that is running is the stream the abort must reach.
        self._cloud.abort(reason)

    def run(self, output: BinaryIO) -> None:
        """Serve the camera's own stream until it ends or `abort` is called.

        Read/close contract: the LAN stream's socket is this object's alone. It
        is closed by `abort` (from any thread) or by the pump/copy when the
        stream ends -- never by the consumer, and never left to the process's
        exit. After the close, the pump's next read returns an empty chunk: a
        clean end reported as the session finishing, not an error, and one that
        already served is never replaced by the cloud fallback.
        """
        if self.abort_reason is not None:
            return
        try:
            self._run_lan(output)
        except _LanUnavailableError as unavailable:
            _LOGGER.warning(
                "[LAN]  conn=%s the camera's LAN stream is unavailable (%s); "
                "serving the cloud stream instead",
                self._connection_id,
                unavailable,
            )
            # Under the lock: abort_reason/metrics read this flag from other
            # threads, and the delegation is one decision -- a reader that
            # saw the not-yet-delegated flag together with the reset
            # accounting would report a session that is no longer the one
            # serving.
            with self._lock:
                self._delegated = True
                self._own_metrics = SessionMetrics()
            self._cloud.run(output)
        finally:
            self._refresh_packet_count()

    def _run_lan(self, output: BinaryIO) -> None:
        """Pump the camera's own MPEG-TS to the shared output, trying its serials.

        Every candidate draws from one deadline (`_lan_phase_budget`): a refusal that
        burned the budget ends the LAN phase instead of handing the next candidate a
        fresh one, so the cloud fallback still opens inside the consumer's window.
        """
        candidates = self._cas_candidates()
        deadline = self._now() + self._lan_phase_budget()
        failure: _LanUnavailableError | None = None
        for index, cas_serial in enumerate(candidates):
            remaining = deadline - self._now()
            if remaining <= 0:
                _LOGGER.info(
                    "[LAN]  conn=%s the LAN phase spent its %.1fs budget; falling back "
                    "to the cloud without trying serial %r",
                    self._connection_id,
                    self._lan_phase_budget(),
                    cas_serial,
                )
                break
            if index:
                _LOGGER.info(
                    "[LAN]  conn=%s the camera's LAN stream was refused under the "
                    "serial it streams by; retrying with the kit's own device "
                    "serial %r",
                    self._connection_id,
                    cas_serial,
                )
            try:
                stream, source = self._open_live(
                    self._client,
                    self._serial,
                    cas_serial=cas_serial,
                    ffmpeg_path=self._ffmpeg_path,
                    startup_timeout=remaining,
                    close_timeout=self._close_timeout,
                )
            except Exception as err:
                failure = _LanUnavailableError(err)
                continue
            self._source = source
            with self._lock:
                if self._abort_reason is not None:
                    # Aborted while the handshake ran: the consumer is gone, and
                    # there is nothing left to serve on any transport.
                    self._stream = None
                    stream.close()
                    return
                self._stream = stream
            try:
                self._pump(stream, output)
                return
            except _LanUnavailableError as err:
                # A refusal before anything was served: name it, with the source's
                # own account of its transports, because where a LAN attempt died
                # is the whole diagnosis -- the cloud said no, or the camera did,
                # or nothing answered at all. The next candidate, when there is
                # one, is the kit's own device serial.
                _LOGGER.info(
                    "[LAN]  conn=%s the LAN attempt under serial %r ended without "
                    "serving (%s)",
                    self._connection_id,
                    cas_serial or self._serial,
                    err.cause,
                )
                self._log_transport(source)
                failure = err
                continue
        if failure is None:  # pragma: no cover - the loop always sets it before ending
            failure = _LanUnavailableError(PyEzvizError("no LAN serial was tried"))
        if self._media_key is None:
            raise failure
        remaining = deadline - self._now()
        if remaining <= 0:
            raise failure
        try:
            self._run_command_port(output, timeout=remaining)
            return
        except _LanUnavailableError as err:
            _LOGGER.info(
                "[LAN]  conn=%s the command-port attempt ended without serving (%s)",
                self._connection_id,
                err.cause,
            )
            failure = err
        raise failure

    def _run_command_port(self, output: BinaryIO, *, timeout: float) -> None:
        """Serve the camera's port-8000 HCNetSDK preview to the shared output."""
        _LOGGER.info(
            "[LAN]  conn=%s trying the HCNetSDK command port (%.1fs of the LAN budget left), "
            "logging in with %s",
            self._connection_id,
            timeout,
            "the verification code from the add-on options"
            if self._verification_code_in_use
            else "the stored media key (the camera's verification_code is not configured: "
            "set it if the login is refused)",
        )
        counting = _CountingOutput(self, output)
        try:
            # The login runs inside the copy for most failures, but a refusal at the
            # open itself -- a socket reset before any media, the CPD5's case -- is
            # the same "this LAN path cannot serve" answer and is wrapped the same.
            stream = self._open_command_port(
                self._client,
                self._serial,
                media_key=self._media_key,
                timeout=timeout,
            )
            with self._lock:
                if self._abort_reason is not None:
                    stream.close()
                    return
                self._stream = stream
            # Unbounded on purpose: this is a live session, and the bounds the
            # capture path offers are the clip's. It ends when the camera ends
            # the stream, or when abort closes it.
            self._copy_to_output(stream, counting, ffmpeg_path=self._ffmpeg_path)
        except (PyEzvizError, OSError) as err:
            if not counting.started:
                raise _LanUnavailableError(err) from err
            raise
        finally:
            self._close_stream_quietly()

    def _pump(self, stream: Any, output: BinaryIO) -> None:
        """Read the camera's stream to the shared output until it ends or aborts."""
        served = False
        try:
            while True:
                with self._lock:
                    if self._abort_reason is not None:
                        break
                chunk = stream.read()
                if not chunk:
                    # A clean end on a packet boundary, or the close an abort
                    # brought about: either way the stream is over, not failed.
                    return
                if not served:
                    served = True
                    self._record_first_video()
                output.write(chunk)
                self._own_metrics.bytes_out += len(chunk)
        except (PyEzvizError, OSError) as err:
            # Nothing served yet means the failure was in establishing: the
            # deadline, the handshake, the camera or its cloud refusing the
            # session. Something already served means the camera ended a working
            # stream, and that ending is the hub's to classify, not a reason to
            # silently start a cloud one.
            if not served:
                raise _LanUnavailableError(err) from err
            raise
        finally:
            self._close_stream_quietly()

    def _log_transport(self, source: Any) -> None:
        """The source's own account of its transport attempts, for the log.

        `pyezvizapi`'s automatic stream counts what it tried and how each try
        ended; the exception alone says the last error, this says the journey.
        """
        result = getattr(source, "capture_result", None)
        if not isinstance(result, dict):
            return
        keys = (
            "status",
            "source_kind",
            "transport_attempts",
            "transports_opened",
            "error_type",
            "stop_reason",
            "packets_yielded",
        )
        account = {key: result[key] for key in keys if key in result}
        _LOGGER.info(
            "[LAN]  conn=%s the transport's own account: %s",
            self._connection_id,
            account,
        )

    def _cas_candidates(self) -> list[str | None]:
        """The serials the cloud CAS may know this camera by.

        A doorbell kit pairs camera and chime under one hyphenated serial, and
        the account API names the pair that way -- but the CAS platform hands a
        device's stream credentials to the device's own serial, and nothing in
        the metadata says which half of the pair is the camera. The streaming
        serial goes first, so a camera with one serial is tried exactly as it
        always was; the halves follow, each tried only when the serial before
        it was refused before anything was served.
        """
        if "-" not in self._serial:
            return [None]
        left, _, right = self._serial.partition("-")
        return [None, left, right]

    def _budget(self) -> float:
        """A positive, finite startup deadline for the LAN transport."""
        if not self._first_video_timeout or self._first_video_timeout <= 0:
            return DEFAULT_LAN_BUDGET
        return self._first_video_timeout

    def _lan_phase_budget(self) -> float:
        """The single deadline the LAN phase shares; see `LAN_PHASE_BUDGET`."""
        return min(self._budget(), LAN_PHASE_BUDGET)

    def _record_first_video(self) -> None:
        """The camera's stream is flowing through the remux: the first MPEG-TS chunk."""
        elapsed = self._now() - self._started
        self._own_metrics.first_video_at = elapsed
        if self._on_event is not None:
            self._on_event("first-video", elapsed)

    def _close_stream_quietly(self) -> None:
        """Close the LAN stream, logging a close that fails rather than raising one."""
        with self._lock:
            stream, self._stream = self._stream, None
        if stream is None:
            return
        try:
            stream.close()
        except Exception as err:  # noqa: BLE001 - the reason is logged and the session ends
            _LOGGER.warning(
                "[LAN]  conn=%s the camera's LAN stream could not be shut down "
                "cleanly (%s); its socket dies with the process if it is still held",
                self._connection_id,
                err,
            )

    def _refresh_packet_count(self) -> None:
        """Read the source's own packet count into the metrics the close line prints."""
        result = getattr(self._source, "capture_result", None)
        packets = result.get("packets_yielded") if isinstance(result, dict) else None
        if isinstance(packets, int):
            self._own_metrics.video_packets = packets


__all__ = ["DEFAULT_LAN_BUDGET", "LAN_PHASE_BUDGET", "LanSession"]
