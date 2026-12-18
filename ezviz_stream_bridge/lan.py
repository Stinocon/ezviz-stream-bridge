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
from pyezvizapi.streaming.local.transport import get_local_sdk_stream_credentials_from_client
from pyezvizapi.streaming.selection import AutoMediaStream

from .session import DEFAULT_FIRST_VIDEO_TIMEOUT, CloudSession, SessionMetrics

_LOGGER = logging.getLogger(__name__)

# The LAN attempt's budget when the configured one cannot apply. `first_video_timeout`
# reaches the proxy as "0 waits indefinitely", but the LAN transport needs a positive
# finite startup deadline of its own, so an unbounded budget falls back to the default
# rather than becoming an error about a number the user never chose.
DEFAULT_LAN_BUDGET = DEFAULT_FIRST_VIDEO_TIMEOUT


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
        open_live: Callable[..., tuple[Any, Any]] | None = None,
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
        self._open_live = open_live or _open_live_stream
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
        if self._delegated:
            return self._cloud.abort_reason
        with self._lock:
            return self._abort_reason

    @property
    def metrics(self) -> SessionMetrics:
        """The timings and counts of whichever session actually served."""
        if self._delegated:
            return self._cloud.metrics
        return self._own_metrics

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
        """Serve the camera's own stream until it ends or `abort` is called."""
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
            self._delegated = True
            self._own_metrics = SessionMetrics()
            self._cloud.run(output)
        finally:
            self._refresh_packet_count()

    def _run_lan(self, output: BinaryIO) -> None:
        """Pump the camera's own MPEG-TS to the shared output, trying its serials."""
        candidates = self._cas_candidates()
        failure: _LanUnavailableError | None = None
        for index, cas_serial in enumerate(candidates):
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
                    startup_timeout=self._budget(),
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
        raise failure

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


__all__ = ["DEFAULT_LAN_BUDGET", "LanSession"]
