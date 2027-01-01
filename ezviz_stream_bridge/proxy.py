"""In-process instrumented MPEG-TS proxy for a single camera.

This replaces the `pyezvizapi stream proxy` subprocess. The reason is not to
reimplement the protocol -- the VTM session and the remux still come from
`pyezvizapi.cloud_stream` -- but to own the HTTP layer, so every connection can be
logged with an id, its source address, its User-Agent, and the exact moment it
opens and closes. Without that, "who keeps requesting the stream?" is unanswerable,
and that question is the whole point of the on-demand design.

The lifecycle is on-demand by construction: concurrent GETs for one camera share a VTM
session and remux, and the session closes as soon as the last client goes away. No client,
no VTM, no camera battery drain. Every GET in the log is therefore an inbound request
from a real consumer, never something the bridge generated itself.

The one deliberate exception is the post-timeout cooldown: when a session ends because
the camera went offline mid-stream, the next wake-up is delayed so a reconnect loop in
the consumer cannot keep a battery camera permanently awake. That is a pause between
requests, never a request the bridge originates.

"the instant the client goes away" is the part that needed work, and is why this module
now watches the request socket for a peer close instead of finding out on the next
write. A consumer that disconnects while the camera is asleep produces no write at all,
so before 0.1.3 the session simply stayed open, holding the camera's cloud session with
it. See `session.py`.
"""

from __future__ import annotations

import argparse
import contextlib
import hmac
import itertools
import json
import logging
import math
import select
import signal
import socket
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast
from urllib.parse import parse_qs, urlparse

from pyezvizapi.client import EzvizClient
from pyezvizapi.exceptions import PyEzvizError

from . import __version__, parameter_cache
from .hub import StreamHub, Subscription
from .lan import LanSession
from .log import configure_logging, level_for, single_line
from .session import (
    DEFAULT_AUDIO_WINDOW,
    DEFAULT_FIRST_VIDEO_TIMEOUT,
    CloudSession,
    CodecInitializationError,
)
from .token import (
    SESSION_REJECTED_EXIT,
    read_token_file,
    session_rejected,
    stored_feature_code,
    warn_if_not_owner_only,
)

_LOGGER = logging.getLogger(__name__)

# How often the peer watchdog looks at the request socket. Half a second is far below
# any downstream timeout that matters and costs two syscalls per second per connection.
PEER_POLL_INTERVAL = 0.5

# How long a connection gets to send its request line and headers. Only the request
# itself: once the stream is under way the handler writes, and a slow consumer is the
# subscriber buffer's business, not this one.
REQUEST_READ_TIMEOUT = 30.0

# The absolute deadline for a connection's whole request head, on top of the per-read
# timeout above (M-2). The per-read timeout bounds every single recv, so a slowloris
# that drips one byte just inside it keeps a handler thread parked forever -- and
# ThreadingHTTPServer spawns those threads unbounded, one per connection. The watchdog
# arms at accept and shuts the socket down at the deadline unless the request head
# completed, which ends the blocked read whatever the drip rate. A real consumer --
# go2rtc, the status probe -- sends its head in milliseconds.
REQUEST_HEAD_DEADLINE = 30.0

# The most connections the server holds at once (M-2). Each one parks a handler
# thread for the life of its stream, and the threads are otherwise unbounded; a
# handful of stream consumers is the normal shape here, so the cap sits far above
# it and far below what a flood could spend. A connection over the cap is closed
# at accept, before a handler thread exists for it.
MAX_CONNECTIONS = 64

# The largest request body do_POST will read and discard. A reboot request carries no
# body at all; the bound exists so a client announcing a huge Content-Length is not
# read indefinitely -- the connection closes after the response either way.
_MAX_REQUEST_BODY_BYTES = 64 * 1024

# How long a new VTM session is withheld after a wake-up that did not deliver. A timeout
# means the camera went offline mid-stream and is back to sleep; no video within the budget
# means it never woke at all. Either way, opening a session the instant the consumer
# reconnects would knock on a sleeping camera again -- the loop that flattens a battery
# doorbell. The cooldown grows with each consecutive failure and resets on the first frame
# that actually arrives. 0 disables the cooldown.
TIMEOUT_COOLDOWN = 30.0
# The cap of that growth: 30 s, 60 s, 120 s, 240 s, then 300 s for as long as the camera
# stays undeliverable. A camera that keeps failing needs minutes of peace, not a knock
# every half minute.
MAX_WAKE_COOLDOWN = 300.0
# 2**20 cooldowns outlast any outage the doubling can reach; the clamp keeps the
# exponent from overflowing the float conversion on a very long one.
_WAKE_DOUBLING_CAP = 20


def _cooldown_duration(base: float, failures: int) -> float:
    """The pause for consecutive failed wake-ups: doubling from the configured base.

    The cap is a ceiling on the *doubling*, never a shortening of the base itself -- a
    configured cooldown above the cap is the user's own decision, honoured as it always
    was. The exponent is clamped so a camera that stays undeliverable for weeks cannot
    overflow the arithmetic and disarm the very cooldown that protects it.
    """
    return min(
        base * 2 ** min(failures - 1, _WAKE_DOUBLING_CAP),
        max(MAX_WAKE_COOLDOWN, base),
    )
CLIENT_WRITE_TIMEOUT = 5.0

# How long a proxy that is stepping aside for a new login waits for its other streams to tear
# down cleanly before it exits anyway. Their FFmpeg and VTM socket die with the process either
# way; waiting is only so that each one logs its own close line instead of vanishing.
RESTART_DRAIN = 5.0


class ProxyServer(ThreadingHTTPServer):
    """Threaded HTTP server holding the shared client and per-camera settings.

    Threaded so each HTTP consumer can read independently from the per-camera hub; daemon
    threads keep shutdown from being held up by a consumer that will not leave on its own.
    """

    daemon_threads = True
    allow_reuse_address = True

    def __init__(  # noqa: PLR0913 - one per camera setting, all named at the call site
        self,
        address: tuple[str, int],
        *,
        client: EzvizClient,
        serial: str,
        path: str,
        ffmpeg_path: str,
        first_video_timeout: float = DEFAULT_FIRST_VIDEO_TIMEOUT,
        timeout_cooldown: float = TIMEOUT_COOLDOWN,
        max_stream_duration: float = 0,
        ffmpeg_stderr: bool = False,
        audio_window: float = DEFAULT_AUDIO_WINDOW,
        media_key: str | None = None,
        prefer_lan: bool = False,
        verification_code_in_use: bool = False,
        reboot_token: str | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.client = client
        self.serial = serial
        self.path = path
        self.ffmpeg_path = ffmpeg_path
        self.first_video_timeout = first_video_timeout
        self.timeout_cooldown = timeout_cooldown
        self.ffmpeg_stderr = ffmpeg_stderr
        self.audio_window = audio_window
        self.media_key = media_key
        self.prefer_lan = prefer_lan
        # Whether the media key the proxy holds was typed into the camera's options as its
        # verification code: the command-port login wants that code, not the cloud's key.
        self.verification_code_in_use = verification_code_in_use
        # The shared secret POST /reboot requires, or None when no reboot_token option
        # is configured -- in which case the endpoint refuses every request (403).
        self.reboot_token = reboot_token
        self._now = monotonic
        self._sleep = sleep
        self._started_at = monotonic()
        self._cooldown_until = 0.0
        self._wake_failures = 0
        self._sessions_opened = 0
        self._last_connection_id = 0  # the session the log lines talk about, once one opens
        self._cooldown_lock = threading.Lock()
        self._ids = itertools.count(1)
        self._active = 0
        self._active_lock = threading.Lock()
        self._sessions: set[CloudSession | LanSession] = set()
        self._restart_requested = False
        self._draining = False
        # The connection cap's slots (M-2): acquired in process_request before a
        # handler thread exists, released when that thread's connection closes.
        self._connection_slots = threading.BoundedSemaphore(MAX_CONNECTIONS)
        super().__init__(address, _ProxyHandler)
        self.hub = StreamHub(
            make_session=self._make_session,
            before_start=self.wait_for_cooldown,
            on_track=self.track,
            on_untrack=self.untrack,
            on_camera_timeout=lambda conn_id, err: _on_camera_timeout(self, conn_id, err),
            on_cloud_error=lambda conn_id, err: _on_cloud_error(self, conn_id, err),
            on_permanent_error=lambda conn_id, err: _on_permanent_error(self, conn_id, err),
            on_no_video=lambda conn_id: _on_no_video(self, conn_id),
            max_duration=max_stream_duration,
        )

    def process_request(self, request: socket.socket, client_address: tuple[str, int]) -> None:
        """Take a connection slot before the handler thread exists (M-2).

        Over the cap the socket is closed here, in the accept loop, rather than
        spawning a thread that would park on a read: the flood spends a syscall
        per connection instead of a thread and a socket each. The slot is
        released in process_request_thread when the connection closes, and here
        again if spawning the thread itself fails.
        """
        if not self._connection_slots.acquire(blocking=False):
            _LOGGER.warning(
                "[HTTP] connection from=%s refused: %d connections already open",
                client_address[0],
                MAX_CONNECTIONS,
            )
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._connection_slots.release()
            raise

    def process_request_thread(
        self, request: socket.socket, client_address: tuple[str, int]
    ) -> None:
        """Release the connection slot when the handler thread's work is done."""
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._connection_slots.release()

    def _make_session(self, conn_id: int) -> CloudSession | LanSession:
        with self._active_lock:
            self._sessions_opened += 1
            self._last_connection_id = conn_id
        cloud = CloudSession(
            self.client,
            self.serial,
            ffmpeg_path=self.ffmpeg_path,
            first_video_timeout=self.first_video_timeout,
            audio_window=self.audio_window,
            ffmpeg_stderr=self.ffmpeg_stderr,
            connection_id=conn_id,
            on_event=self._on_session_event,
            media_key=self.media_key,
        )
        # A `prefer_lan` camera's session is the LAN one, owning the cloud session as
        # its fallback: the hub runs whichever it is handed the same way, and a camera
        # whose LAN stream cannot be established is served exactly as it always was.
        session: CloudSession | LanSession
        if self.prefer_lan:
            session = LanSession(
                self.client,
                self.serial,
                cloud,
                ffmpeg_path=self.ffmpeg_path,
                first_video_timeout=self.first_video_timeout,
                connection_id=conn_id,
                on_event=self._on_session_event,
                # The camera's verification code: the command-port login's
                # password, present only where `decrypt_encrypted_video` fetched
                # and kept one.
                media_key=self.media_key,
                verification_code_in_use=self.verification_code_in_use,
            )
        else:
            session = cloud
        if self.draining:
            # The drain began while this consumer was still arriving -- past the
            # 503, or parked in the hub's wait on a session the drain was about to
            # abort. Handing the session out already finished keeps the hub's
            # bookkeeping intact while the producer never opens a VTM session: no
            # wake-up attempt during a shutdown, and the consumer's close line
            # names the reason.
            session.abort("shutting down")
        return session

    def _on_session_event(self, event: str, elapsed: float) -> None:
        """Session milestones, logged as they happen; a delivered frame clears the failures.

        The event callback carries no id of its own, so the session the hub most recently
        created is the one talking: only one shared session runs at a time per camera.
        """
        _log_session_event(self._last_connection_id, event, elapsed)
        if event == "first-video":
            # The camera answered: the next failure starts from the shortest cooldown again.
            with self._cooldown_lock:
                if self._wake_failures:
                    _LOGGER.info(
                        "[VTM] the camera delivered again after %d failed wake-up(s); "
                        "the cooldown is back to %.0fs",
                        self._wake_failures,
                        self.timeout_cooldown,
                    )
                self._wake_failures = 0

    def next_id(self) -> int:
        """A monotonically increasing connection id for correlating log lines."""
        return next(self._ids)

    @property
    def sessions_opened(self) -> int:
        """How many shared cloud sessions this proxy has opened since it started."""
        with self._active_lock:
            return self._sessions_opened

    @property
    def active(self) -> int:
        """How many HTTP consumers are connected right now."""
        with self._active_lock:
            return self._active

    @property
    def session_count(self) -> int:
        """How many cloud sessions are in flight."""
        with self._active_lock:
            return len(self._sessions)

    @property
    def uptime(self) -> float:
        """Seconds since the proxy started."""
        return self._now() - self._started_at

    def opened(self) -> int:
        """Record a new active connection and return the new active count."""
        with self._active_lock:
            self._active += 1
            return self._active

    def closed(self) -> int:
        """Record a finished connection and return the remaining active count."""
        with self._active_lock:
            self._active -= 1
            return self._active

    def track(self, session: CloudSession | LanSession) -> None:
        """Remember a session in flight, so a restart can end it cleanly."""
        with self._active_lock:
            self._sessions.add(session)

    def untrack(self, session: CloudSession | LanSession) -> None:
        """Forget a session that has finished."""
        with self._active_lock:
            self._sessions.discard(session)

    @property
    def restart_requested(self) -> bool:
        """True once a handler has found that the cloud no longer accepts the session."""
        with self._active_lock:
            return self._restart_requested

    def request_restart(self) -> None:
        """Stop serving, so the supervisor can renew the session and start this proxy again.

        Called from a handler thread. `shutdown()` blocks until `serve_forever()` has
        returned, which happens on the main thread, so it is handed to a thread of its own:
        the handler that asked must still be free to finish and log its close line.
        Idempotent, because every stream that fails after the session expired asks again.
        """
        with self._active_lock:
            if self._restart_requested:
                return
            self._restart_requested = True
        threading.Thread(target=self.shutdown, name="proxy-restart", daemon=True).start()

    def begin_drain(self) -> None:
        """Refuse new stream consumers: the drain is running and nothing will serve them.

        Set before `end_sessions`, so a handler that finished parsing its headers just
        as `serve_forever` stopped cannot subscribe to a hub whose next session nothing
        will ever abort -- a wake-up attempt during a shutdown, ending in a producer
        killed mid-flight with no close line of its own.
        """
        with self._active_lock:
            self._draining = True

    @property
    def draining(self) -> bool:
        """True once the drain has begun and new stream consumers are refused."""
        with self._active_lock:
            return self._draining

    def end_sessions(self, reason: str) -> None:
        """Abort every session still in flight. Non-blocking: each one tears itself down."""
        with self._active_lock:
            sessions = list(self._sessions)
        for session in sessions:
            session.abort(reason)

    def wait_idle(self, timeout: float) -> bool:
        """Wait, at most `timeout` seconds, for every connection to close. True if they did."""
        deadline = self._now() + timeout
        while True:
            with self._active_lock:
                if self._active <= 0:
                    return True
            if self._now() >= deadline:
                return False
            self._sleep(min(PEER_POLL_INTERVAL, max(0.0, deadline - self._now())))

    @property
    def wake_failures(self) -> int:
        """Consecutive wake-ups that did not deliver, since the last frame that did."""
        with self._cooldown_lock:
            return self._wake_failures

    @property
    def cooldown_remaining(self) -> float:
        """Seconds left before the next wake-up is allowed; 0 when there is no cooldown."""
        with self._cooldown_lock:
            return max(0.0, self._cooldown_until - self._now())

    def start_cooldown(self) -> None:
        """Count one failed wake-up and withhold the next for a growing, capped delay.

        A failed wake-up means the camera went offline mid-stream or never answered at
        all, and the consumer's reconnect loop is about to ask again. Each consecutive
        failure doubles the pause, capped at `MAX_WAKE_COOLDOWN`, so a camera that stays
        undeliverable gets minutes of peace rather than a knock every `timeout_cooldown`.
        The first frame that does arrive resets the count. No-op when
        `timeout_cooldown` is 0.
        """
        if self.timeout_cooldown <= 0:
            return
        with self._cooldown_lock:
            self._wake_failures += 1
            self._cooldown_until = self._now() + _cooldown_duration(
                self.timeout_cooldown, self._wake_failures
            )

    def wait_for_cooldown(self, session: CloudSession) -> None:
        """Block until the cooldown has elapsed, or the consumer has gone away.

        Called on the handler thread before a VTM session is opened. If the consumer
        disconnects while we wait, the peer watchdog aborts `session` and this returns
        immediately, so a dead connection never turns into a wake-up.
        """
        while session.abort_reason is None:
            with self._cooldown_lock:
                remaining = self._cooldown_until - self._now()
            if remaining <= 0:
                return
            self._sleep(min(remaining, PEER_POLL_INTERVAL))


def watch_peer(sock: socket.socket, stop: threading.Event, on_gone: Callable[[], None]) -> None:
    """Call `on_gone` when the consumer closes its end, without writing to it.

    This is the detector the bridge was missing: an HTTP client that goes away while no
    video is flowing produces no error anywhere, because nothing is ever written to it.
    A readable socket with nothing to read is EOF, which is exactly what a closed peer
    looks like -- and MSG_PEEK leaves the byte in place for a client that did send
    something, which no stream consumer does.
    """
    while not stop.wait(PEER_POLL_INTERVAL):
        try:
            readable, _, _ = select.select([sock], [], [], 0)
        except (OSError, ValueError):
            on_gone()
            return
        if not readable:
            continue
        try:
            if sock.recv(1, socket.MSG_PEEK) == b"":
                on_gone()
                return
        except (BlockingIOError, InterruptedError):
            continue
        except TimeoutError:
            # select reported the socket readable but the byte was not there by the time
            # recv ran. That is a spurious wakeup, not a close -- and TimeoutError is an
            # OSError subclass, so it has to be caught before the OSError below or a healthy
            # consumer would be read as gone.
            continue
        except OSError:
            on_gone()
            return
        # The client sent something unexpected. Not our business, and the poll interval
        # keeps this from becoming a spin.


# The headers logged by value at debug: the few a stream consumer legitimately carries
# that say something about the consumer itself. Everything else is named and redacted
# whatever it holds -- a custom credential header (X-Api-Key, a vendor token) is
# indistinguishable from noise, and the log is the one artifact users are asked to
# paste. A deny list was the earlier shape, and it guessed which names consumers
# would pick for their credentials; this side does not have to guess.
_LOGGABLE_HEADERS = frozenset(
    {"user-agent", "host", "accept", "range", "referer", "connection", "content-length"}
)

# How a session's abort reason reads in the connection log.
_REASONS = {
    "client gone": "client disconnected",
    "slow consumer": "slow consumer",
    "no video": "no video",
    "finished": "stream ended",
    "session expired": "session expired",
    "max duration": "maximum stream duration reached",
}


def _log_session_event(conn_id: int, event: str, elapsed: float) -> None:
    """Log a session milestone as it happens.

    As it happens, not at close: the value of these lines is their own timestamp, which
    is what lines the bridge up against Frigate's, go2rtc's and Home Assistant's logs.
    `first-video` is the camera starting to send; `first-byte` is the consumer starting
    to receive, and the gap between them is FFmpeg's probe, not the camera's fault.
    """
    if event == "opened":
        _LOGGER.info("[VTM]  conn=%d session opened after=%.3fs", conn_id, elapsed)
    elif event == "first-video":
        _LOGGER.info("[VTM]  conn=%d first-video after=%.3fs", conn_id, elapsed)
    elif event == "first-byte":
        _LOGGER.info("[VTM]  conn=%d first-remux-byte after=%.3fs", conn_id, elapsed)


def _on_camera_timeout(server: ProxyServer, conn_id: int, err: Exception) -> str:
    """Log a camera-side ending, arm the cooldown, and name the close reason.

    Asleep, waking slowly, or gone -- a mid-stream timeout, a clean close at a packet
    boundary, a reset: all of them are the camera deciding the stream is over, and the
    consumer will retry with a fresh GET -- which is what the cooldown holds back, so
    the camera is not woken again the instant it has fallen asleep.
    """
    server.start_cooldown()
    _LOGGER.warning("[VTM]  conn=%d %s", conn_id, err)
    if server.timeout_cooldown > 0:
        _LOGGER.info(
            "[VTM]  conn=%d camera went offline mid-stream; next wake-up held back for %.0fs",
            conn_id,
            _cooldown_duration(server.timeout_cooldown, server.wake_failures),
        )
    return "camera timeout"


def _on_no_video(server: ProxyServer, conn_id: int) -> str:
    """Log a camera that never woke, and hold the next wake-up back the same way.

    A camera that stays silent for the whole no-video budget is the one the cooldown was
    built for and the case it missed until now: the consumer reconnects the instant the
    response closes, and without a pause that loop knocks on a sleeping camera every
    budget period, forever. Same treatment as a mid-stream timeout, on the same counter.
    """
    server.start_cooldown()
    _LOGGER.warning(
        "[VTM]  conn=%d the camera sent no video within its budget; it is asleep or "
        "unreachable, and the next wake-up is held back",
        conn_id,
    )
    return "no video"


def _on_permanent_error(server: ProxyServer, conn_id: int, err: PyEzvizError) -> str:
    """Log a session the add-on's own configuration doomed, and hold the next wake-up back.

    An FFmpeg that will not launch, a camera that encrypts what no media key can decode:
    the retry cannot fix either, and by the time the session fails the camera has already
    been woken once. The consumer's reconnect loop would knock again for the same nothing,
    so the cooldown is armed here -- the user fixes the option, and the next wake-up is
    the one that can work.
    """
    server.start_cooldown()
    _LOGGER.error(
        "[VTM]  conn=%d %s",
        conn_id,
        err,
    )
    if server.timeout_cooldown > 0:
        _LOGGER.info(
            "[VTM]  conn=%d this failure is permanent until the configuration is "
            "fixed; the next wake-up is held back for %.0fs",
            conn_id,
            _cooldown_duration(server.timeout_cooldown, server.wake_failures),
        )
    return "error"


def _on_cloud_error(server: ProxyServer, conn_id: int, err: PyEzvizError) -> str:
    """Log a session that failed in the cloud, and return the reason its close line gives.

    One failure is different from the rest: the cloud no longer accepting the session. Every
    stream after it would fail the same way, and the fix is a login this process cannot do --
    it was deliberately given the token and not the password. So it steps aside, and the
    supervisor renews the session and starts it again.

    A stream the bridge could not open for lack of parameter sets (a mid-GOP join of a camera
    that sends its sets rarely, or never) is the other one: the camera has already been woken
    once for nothing, and the consumer's reconnect loop would wake it again immediately. It is
    held back exactly like a sleeping camera, so a camera that cannot be served now costs one
    wake-up per cooldown instead of one per minute (219 sessions in 7 h, measured on a CPD5
    doorbell, 2026-12-31).
    """
    if isinstance(err, CodecInitializationError):
        server.start_cooldown()
        _LOGGER.warning("[VTM]  conn=%d %s", conn_id, err)
        if server.timeout_cooldown > 0:
            _LOGGER.info(
                "[VTM]  conn=%d the stream carried no usable parameter sets; the next "
                "wake-up is held back for %.0fs",
                conn_id,
                _cooldown_duration(server.timeout_cooldown, server.wake_failures),
            )
        return "no parameter sets"
    if not session_rejected(err):
        _LOGGER.error("[VTM]  conn=%d %s", conn_id, err)
        return "error"
    _LOGGER.error(
        "[VTM]  conn=%d the EZVIZ cloud no longer accepts the session (%s); "
        "restarting this camera's proxy so the supervisor can log in again",
        conn_id,
        err,
    )
    server.request_restart()
    return "session expired"


def _kit_serials(serial: str) -> frozenset[str]:
    """The serials this camera may be known by: its own, and a doorbell kit's halves.

    The account names a kit as one hyphenated pair, and its camera and chime answer
    the cloud by their own halves -- a reboot the pair acknowledges without the device
    moving is the known failure this set exists for.
    """
    if "-" not in serial:
        return frozenset({serial})
    left, _, right = serial.partition("-")
    return frozenset({serial, left, right})


class _ProxyHandler(BaseHTTPRequestHandler):
    server_version = "ezviz-stream-bridge/1"
    protocol_version = "HTTP/1.1"
    # A client that connects and never sends its request line would park a handler
    # thread and a socket forever -- invisible in the connection log, because
    # `do_GET` and its lines never ran. The stdlib applies this to the accepted
    # socket and turns the expiry into a discarded connection, which bounds every
    # half-open connection to one timeout's worth of thread.
    timeout = REQUEST_READ_TIMEOUT

    def setup(self) -> None:
        """Arm the request-head watchdog (M-2) once the socket exists.

        The per-read timeout above bounds every recv but not the connection: a
        peer that drips one byte per timeout keeps its handler thread forever.
        The watchdog fires once, at the absolute deadline, and shuts the socket
        down unless the request head completed by then -- a shutdown ends a
        blocked readline whatever the drip rate, and the handler thread exits
        through the stdlib's own error path.
        """
        super().setup()
        self._request_dispatched = threading.Event()
        self._head_watchdog = threading.Timer(REQUEST_HEAD_DEADLINE, self._kill_slow_connection)
        self._head_watchdog.daemon = True
        self._head_watchdog.start()

    def _kill_slow_connection(self) -> None:
        if self._request_dispatched.is_set():
            return
        _LOGGER.warning(
            "[HTTP] connection from=%s gave no complete request within %.0fs: closing it",
            self.client_address[0],
            REQUEST_HEAD_DEADLINE,
        )
        with contextlib.suppress(OSError):
            self.connection.shutdown(socket.SHUT_RDWR)

    def _mark_dispatched(self) -> None:
        """The request head completed: disarm the watchdog for this connection."""
        self._request_dispatched.set()
        self._head_watchdog.cancel()

    def finish(self) -> None:
        self._head_watchdog.cancel()
        super().finish()

    def do_GET(self) -> None:  # noqa: N802, PLR0912, PLR0915 - one complete HTTP lifecycle
        self._mark_dispatched()
        server = cast(ProxyServer, self.server)
        # One answer per connection, always: the response carries no Content-Length
        # and no chunked encoding, so the body is EOF-delimited and the socket must
        # actually close when the handler returns. Sending the header "Connection:
        # close" alone does not do it -- the stdlib derives close_connection from the
        # request, never from the response -- and without this line the handler would
        # loop back into readline() and park until the socket timeout.
        self.close_connection = True
        path = urlparse(self.path).path
        if path.rstrip("/") == "/status":
            # Logged like a stream connection, so a probe of the port is visible in the log
            # instead of silently answering.
            _LOGGER.info(
                "[HTTP] conn=%d status from=%s ua=%s",
                server.next_id(),
                self.client_address[0],
                single_line(self.headers.get("User-Agent", "-")),
            )
            # The status client going away mid-answer is the same outcome as a stream
            # client that disconnects, and at status size there is nothing worth a log line.
            with contextlib.suppress(OSError):
                self._send_status(server)
            return
        if path != server.path:
            self.send_error(404, "Stream not found")
            return

        if server.draining:
            self.send_error(503, "Shutting down")
            return
        # HTTP-04: with no session running, the subscribe below is what waits out
        # the wake cooldown -- and the 200 used to go out before it, so a consumer
        # could hold a successful response with not one byte of body for the whole
        # cooldown (up to MAX_WAKE_COOLDOWN). Refuse up front instead, with
        # Retry-After telling the consumer when to come back; a consumer that is
        # already attached to a running session is never refused here.
        cooldown_left = server.cooldown_remaining
        if server.session_count == 0 and cooldown_left > 0:
            retry_after = max(1, math.ceil(cooldown_left))
            _LOGGER.info(
                "[HTTP] stream request from=%s refused during the wake cooldown: "
                "%.0fs left, Retry-After %d",
                self.client_address[0],
                cooldown_left,
                retry_after,
            )
            self.send_response(503)
            self.send_header("Retry-After", str(retry_after))
            self.send_header("Connection", "close")
            self.end_headers()
            return
        conn_id = server.next_id()
        peer = f"{self.client_address[0]}:{self.client_address[1]}"
        # Flattened: a folded User-Agent carries the CRLFs that would forge log lines,
        # and this line is the one every diagnosis starts from.
        user_agent = single_line(self.headers.get("User-Agent", "-"))
        active = server.opened()
        started = time.monotonic()
        _LOGGER.info(
            "[HTTP] conn=%d connected from=%s ua=%s active=%d",
            conn_id,
            peer,
            user_agent,
            active,
        )

        if self.headers and _LOGGER.isEnabledFor(logging.DEBUG):
            for name, value in self.headers.items():
                # A consumer may send credentials of its own -- a go2rtc source with a
                # user:password URL puts one in Authorization, and anything outside the
                # allowlist may be one under a name this bridge has never seen. Those
                # are named, not shown; the ones that are shown are flattened, because
                # a folded header value carries the CRLFs that would forge log lines.
                if name.lower() not in _LOGGABLE_HEADERS:
                    _LOGGER.debug("[HTTP] conn=%d header %s: <redacted>", conn_id, name)
                    continue
                _LOGGER.debug("[HTTP] conn=%d header %s: %s", conn_id, name, single_line(value))

        subscription: Subscription | None = None
        stop_watching = threading.Event()
        watcher: threading.Thread | None = None

        reason = "stream ended"
        first_byte_logged = False
        try:
            self.connection.settimeout(CLIENT_WRITE_TIMEOUT)
            self.send_response(200)
            self.send_header("Content-Type", "video/MP2T")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            subscription = server.hub.subscribe(conn_id)

            # One upstream serves every concurrent consumer. A disconnect removes only its
            # subscription; the last consumer leaving aborts the upstream session.
            watcher = threading.Thread(
                target=watch_peer,
                args=(
                    self.connection,
                    stop_watching,
                    lambda: (
                        server.hub.unsubscribe(subscription) if subscription is not None else None
                    ),
                ),
                name=f"peer-{conn_id}",
                daemon=True,
            )
            watcher.start()
            _LOGGER.info("[HTTP] conn=%d subscribed to shared stream", conn_id)
            while True:
                chunk = subscription.read()
                if chunk is None:
                    terminal = subscription.reason or "stream ended"
                    reason = _REASONS.get(terminal, terminal)
                    break
                if not chunk:
                    continue
                if not first_byte_logged:
                    _LOGGER.info(
                        "[HTTP] conn=%d first-byte after=%.3fs",
                        conn_id,
                        time.monotonic() - started,
                    )
                    first_byte_logged = True
                self.wfile.write(chunk)
                self.wfile.flush()
        except OSError:
            reason = "client disconnected"
        except Exception:
            # The handler thread itself: subscribe only constructs and starts, and the
            # session's own failures are classified where the session ran, in the hub's
            # producer thread -- re-classifying them here would count one wake-up
            # failure twice.
            reason = "error"
            _LOGGER.exception("[HTTP] conn=%d request handler failed", conn_id)
        finally:
            if subscription is not None:
                server.hub.unsubscribe(subscription)
            stop_watching.set()
            if watcher is not None:
                watcher.join(timeout=PEER_POLL_INTERVAL * 4)
            remaining = server.closed()
            _LOGGER.info("[HTTP] conn=%d subscription closed", conn_id)
            _LOGGER.info(
                "[HTTP] conn=%d closed after=%.3fs reason=%r bytes=%d "
                "session-video-packets=%d active=%d",
                conn_id,
                time.monotonic() - started,
                reason,
                subscription.bytes_out if subscription is not None else 0,
                # The session's own counter, not this connection's: every concurrent
                # consumer reads the same stream, so the label says whose number it is.
                subscription.session.metrics.video_packets if subscription is not None else 0,
                remaining,
            )

    def do_POST(self) -> None:  # noqa: N802
        self._mark_dispatched()
        server = cast(ProxyServer, self.server)
        self.close_connection = True
        self._drain_request_body()
        path = urlparse(self.path).path
        if path.rstrip("/") != "/reboot":
            self.send_error(404, "Not found")
            return
        conn_id = server.next_id()
        if server.reboot_token is None:
            # No shared secret configured: the endpoint refuses, and the log names
            # the option that arms it. The stream on this port is unauthenticated by
            # design, but a reboot is a state-changing action on a physical device --
            # and a POST with no custom headers is a CORS "simple request", so a web
            # page visited by anyone on the LAN could drive it without any preflight.
            _LOGGER.error(
                "[HTTP] conn=%d reboot refused from=%s: no reboot_token is configured; "
                "set the add-on's reboot_token option to enable POST /reboot",
                conn_id,
                self.client_address[0],
            )
            self.send_error(403, "Reboot is disabled: set the reboot_token option")
            return
        presented = (self.headers.get("X-Reboot-Token") or "").encode("utf-8")
        if not hmac.compare_digest(presented, server.reboot_token.encode("utf-8")):
            # Constant-time, and the presented value is never logged: it is a
            # credential guess, and the log is the one place users are asked to paste.
            _LOGGER.warning(
                "[HTTP] conn=%d reboot refused from=%s: wrong or missing X-Reboot-Token header",
                conn_id,
                self.client_address[0],
            )
            self.send_error(403, "Wrong or missing X-Reboot-Token header")
            return
        target = server.serial
        requested = (parse_qs(urlparse(self.path).query).get("serial") or [None])[0]
        if requested is not None and requested not in _kit_serials(server.serial):
            self.send_error(404, "Not one of this camera's serials")
            return
        if requested is not None:
            target = requested
        _LOGGER.info(
            "[HTTP] conn=%d reboot requested for %s from=%s",
            conn_id,
            target,
            self.client_address[0],
        )
        try:
            acknowledged = bool(server.client.reboot_camera(target))
        except Exception as err:  # noqa: BLE001 - the reason is logged, not raised
            _LOGGER.error(
                "[HTTP] conn=%d the camera did not accept the reboot request (%s)",
                conn_id,
                err,
            )
            self.send_error(502, "The camera did not accept the reboot request")
            return
        if not acknowledged:
            _LOGGER.error("[HTTP] conn=%d the cloud did not acknowledge the reboot", conn_id)
        body = json.dumps({"serial": server.serial, "reboot": acknowledged}).encode()
        self.connection.settimeout(CLIENT_WRITE_TIMEOUT)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _drain_request_body(self) -> None:
        """Read and discard the request body, within a bound.

        do_POST never looks at a body, but a client that sent one and kept the
        connection open would have its leftover bytes parsed as the next request
        line. The connection closes after this response either way
        (close_connection is set), so a body over the bound is simply not read.
        """
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return
        if length <= 0 or length > _MAX_REQUEST_BODY_BYTES:
            return
        try:
            remaining = length
            while remaining > 0:
                chunk = self.rfile.read(min(remaining, 65536))
                if not chunk:
                    break
                remaining -= len(chunk)
        except OSError:
            # A client that stops mid-body is gone; there is nothing to drain.
            pass

    def _send_status(self, server: ProxyServer) -> None:
        """A small JSON status on the same port as the stream, for whoever mapped it.

        It answers "who is watching this camera right now" without digging through the log.
        The port is only reachable once mapped, and the stream on it is unauthenticated
        anyway -- but note this endpoint does name the serial, which is also the stream's
        path, so it should not be mapped onto an untrusted network.
        """
        payload = json.dumps(
            {
                "serial": server.serial,
                "active_connections": server.active,
                "open_sessions": server.session_count,
                "uptime_seconds": round(server.uptime, 3),
                "sessions_opened": server.sessions_opened,
                "wake_failures": server.wake_failures,
                "cooldown_remaining": round(server.cooldown_remaining, 1),
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        # One answer per connection: a status client that holds the socket open must not
        # park a handler thread, the way an HTTP/1.1 keep-alive would.
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: Any) -> None:
        # Silence BaseHTTPRequestHandler's default per-request line: this handler emits
        # its own richer connect/close lines above, and the default one would duplicate
        # them without the id, the source address or the User-Agent.
        return

    def log_error(self, format: str, *args: Any) -> None:  # noqa: A002 - stdlib signature
        # The stdlib's own diagnostics -- a request that timed out mid-headers, a
        # request line it could not parse -- are the only trace a probe leaves, and
        # `log_message` above would swallow them whole. Debug level: a port being
        # probed is worth a line when you are looking for it, not on every run.
        if _LOGGER.isEnabledFor(logging.DEBUG):
            _LOGGER.debug(
                "[HTTP] from=%s %s",
                self.client_address[0],
                # Flattened like every other client-controlled value: the stdlib's
                # messages embed the raw request line, and the log must not carry
                # control bytes a probe chose to send.
                single_line(format % args),
            )


def _load_client(token_file: Path, region: str) -> EzvizClient:
    """Build an EZVIZ client from the token the supervisor already validated."""
    token = read_token_file(token_file)
    if token is None:
        raise PyEzvizError(
            f"No usable EZVIZ token in {token_file}. The supervisor is expected to "
            "establish one before starting the proxy."
        )
    return EzvizClient(token=token, url=region, feature_code=stored_feature_code(token))


def _finite_seconds(text: str) -> float:
    """A duration argument that is a finite, non-negative number of seconds.

    `float()` accepts `nan` and `inf`, and every comparison against them is then False -- so an
    `--audio-window nan` would disarm the deadline it was meant to set, which is the one thing
    that number exists to bound. The add-on options go through `BridgeConfig._as_seconds`, which
    refuses both; a value typed on the command line has to meet the same rule or the two doors
    disagree about what a duration is.
    """
    try:
        value = float(text)
    except ValueError as err:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number of seconds") from err
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError(f"{text!r} is not a finite number of seconds")
    return value


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="ezviz-stream-bridge-proxy",
        description="Instrumented MPEG-TS proxy for one EZVIZ camera.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--serial", required=True)
    parser.add_argument("--host", default="0.0.0.0")  # noqa: S104 - see supervisor note
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--region", required=True)
    parser.add_argument("--path", default=None, help="default: /<serial>.ts")
    parser.add_argument("--ffmpeg-path", default="ffmpeg")
    parser.add_argument("--log-level", default="info")
    parser.add_argument(
        "--first-video-timeout",
        type=_finite_seconds,
        default=DEFAULT_FIRST_VIDEO_TIMEOUT,
        help=(
            "seconds to wait for the camera's first video packet before closing the "
            f"session (default: {DEFAULT_FIRST_VIDEO_TIMEOUT:g}, 0 disables it)"
        ),
    )
    parser.add_argument(
        "--timeout-cooldown",
        type=_finite_seconds,
        default=TIMEOUT_COOLDOWN,
        help=(
            "seconds to wait after a camera timeout before opening a new VTM session "
            f"(default: {TIMEOUT_COOLDOWN:g}, 0 disables it)"
        ),
    )
    parser.add_argument(
        "--max-stream-duration",
        type=_finite_seconds,
        default=0,
        help="maximum seconds one shared camera stream stays open (default: 0, disabled)",
    )
    parser.add_argument(
        "--audio-window",
        type=_finite_seconds,
        default=DEFAULT_AUDIO_WINDOW,
        help=(
            "seconds to keep reading the leading packets for the camera's audio before "
            "starting FFmpeg, which is what lets a stream carry its sound; 0 serves video "
            f"only (default: {DEFAULT_AUDIO_WINDOW:g})"
        ),
    )
    parser.add_argument(
        "--log-ffmpeg-stderr",
        action="store_true",
        help=(
            "capture FFmpeg's stderr at `info` level and log it, bounded, instead of "
            "discarding it; for diagnosing a remux that produces no output"
        ),
    )
    parser.add_argument(
        "--media-key-file",
        type=Path,
        default=None,
        help="JSON file of per-camera media keys, for serving a camera with Video Encryption on",
    )
    parser.add_argument(
        "--parameter-cache-file",
        type=Path,
        default=None,
        help=(
            "JSON file the parameter sets each camera's stream opened with are kept in, so "
            "a mid-GOP join after a restart is served without waiting for a keyframe again"
        ),
    )
    parser.add_argument(
        "--prefer-lan",
        action="store_true",
        help=(
            "serve this camera from its own LAN stream first, with the cloud stream "
            "as the fallback"
        ),
    )
    parser.add_argument(
        "--verification-code-in-use",
        action="store_true",
        help=(
            "the media key the proxy holds is the camera's verification code from the "
            "options: the credential a command-port login wants"
        ),
    )
    parser.add_argument(
        "--reboot-token-file",
        type=Path,
        default=None,
        help=(
            "JSON file holding the shared secret POST /reboot requires in its "
            "X-Reboot-Token header; without it the endpoint refuses every request"
        ),
    )
    return parser.parse_args(argv)


def _load_media_key(path: Path, serial: str) -> str | None:
    """The media key for `serial` from the keys file, or None when there is none.

    Only a non-empty string counts: anything else in the file's slot is damage,
    and handing it to the decryptor would surface as an unrelated failure inside
    the session instead of a diagnosis at start-up.
    """
    warn_if_not_owner_only(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    value = data.get(serial)
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        _LOGGER.warning(
            "The media key for %s in %s is not a key: ignoring it.",
            serial,
            path,
        )
        return None
    return value


def _load_reboot_token(path: Path | None) -> str | None:
    """The shared secret for POST /reboot, or None when the endpoint stays refused.

    Read from a file rather than the command line, the same rule as every other
    credential: a value on the argv would sit in the process table. A file that
    cannot be read or holds no non-empty string means None -- refused, not open.
    """
    if path is None:
        return None
    warn_if_not_owner_only(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    token = data.get("token")
    return token if isinstance(token, str) and token else None


def _stop_serving(server: ProxyServer) -> None:
    """What SIGTERM runs: the same stop `request_restart` asks for, from a thread.

    `shutdown()` blocks until `serve_forever()` has returned, and a signal handler
    runs on the main thread -- inside that very loop -- so the blocking call goes
    to a thread of its own and the handler returns at once.
    """
    threading.Thread(target=server.shutdown, name="proxy-stop", daemon=True).start()


def _log_parameter_cache_state(serial: str) -> None:
    """Say whether the cache handed this proxy sets, or starts cold.

    A restart used to be the one moment the cache was empty; since the cache is persisted
    (`--parameter-cache-file`, 0.5.4) the file decides, and calling a warm file cold would
    send the next diagnosis the wrong way.
    """
    if parameter_cache.cached(serial) is not None or parameter_cache.cached_ps(serial) is not None:
        _LOGGER.info(
            "Parameter-set cache: the sets an earlier session stored are loaded; "
            "a mid-GOP join opens on them."
        )
        return
    # Said once at start-up because a cold start is the one moment there is nothing to hand
    # a join that starts mid-GOP before any session has opened the stream.
    _LOGGER.info(
        "Parameter-set cache starts cold: a mid-GOP join may produce no video until a "
        "session opens the stream with its own parameter sets."
    )


def main(argv: list[str] | None = None) -> int:
    """Serve one camera's stream until terminated. Returns a process exit code."""
    args = _parse_args(argv)
    configure_logging(level_for(args.log_level))
    # The routing compares against urlparse's path, which always starts with a slash:
    # normalize here, or a --path without one binds and then 404s every request.
    path = "/" + (args.path or f"{args.serial}.ts").lstrip("/")
    if path.rstrip("/") == "/status":
        _LOGGER.error("--path /status is reserved for the proxy's status endpoint.")
        return 1

    if args.parameter_cache_file:
        parameter_cache.use_file(args.parameter_cache_file)

    media_key = _load_media_key(args.media_key_file, args.serial) if args.media_key_file else None
    if args.media_key_file and media_key is None:
        _LOGGER.warning(
            "No media key for %s in %s: a camera with Video Encryption on will be "
            "refused, naming the option that fixes it.",
            args.serial,
            args.media_key_file,
        )

    reboot_token = _load_reboot_token(args.reboot_token_file)
    if args.reboot_token_file and reboot_token is None:
        _LOGGER.warning(
            "No usable reboot token in %s: POST /reboot will refuse every request (403).",
            args.reboot_token_file,
        )

    try:
        client = _load_client(args.token_file, args.region)
    except PyEzvizError as err:
        _LOGGER.error("%s", err)
        return 1

    try:
        server = ProxyServer(
            (args.host, args.port),
            client=client,
            serial=args.serial,
            path=path,
            ffmpeg_path=args.ffmpeg_path,
            first_video_timeout=args.first_video_timeout,
            timeout_cooldown=args.timeout_cooldown,
            max_stream_duration=args.max_stream_duration,
            audio_window=args.audio_window,
            ffmpeg_stderr=args.log_ffmpeg_stderr,
            media_key=media_key,
            prefer_lan=args.prefer_lan,
            verification_code_in_use=args.verification_code_in_use,
            reboot_token=reboot_token,
        )
    except OSError as err:
        _LOGGER.error("Could not bind proxy to %s:%d: %s", args.host, args.port, err)
        return 1

    _LOGGER.info(
        "Proxy for %s listening on %s:%d%s (on-demand: no client, no stream)",
        args.serial,
        args.host,
        args.port,
        path,
    )
    if args.prefer_lan:
        _LOGGER.info(
            "This camera is served from its own LAN stream first, with the cloud "
            "stream as the fallback."
        )
    _log_parameter_cache_state(args.serial)
    # s6 stops the add-on with SIGTERM. Without a handler the default disposition kills
    # the process where it stands -- no close lines, no drain, and the supervisor's
    # 10-second grace never engages -- so the signal is routed into the same clean stop
    # a rejected session takes. In a non-main thread there is no signal machinery to
    # install it with; the supervisor always runs this process in its own main thread.
    with contextlib.suppress(ValueError):
        signal.signal(signal.SIGTERM, lambda *_args: _stop_serving(server))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()

    # The listening socket is closed, so no new stream can start on the dead session.
    # The ones already running are ended here rather than by the exit, so each one logs
    # how it closed -- on a step-aside for a new login as much as on a plain stop. The
    # drain gate is armed first: a consumer still arriving must not open a session
    # nothing downstream will ever end.
    server.begin_drain()
    server.end_sessions("session expired" if server.restart_requested else "finished")
    if not server.wait_idle(RESTART_DRAIN):
        _LOGGER.warning(
            "Proxy for %s: streams still open after %.0fs; exiting anyway.",
            args.serial,
            RESTART_DRAIN,
        )
    return SESSION_REJECTED_EXIT if server.restart_requested else 0


if __name__ == "__main__":
    raise SystemExit(main())
