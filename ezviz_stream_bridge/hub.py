"""Share one on-demand cloud session among concurrent HTTP stream consumers."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable

from pyezvizapi.exceptions import DeviceException, PyEzvizError
from pyezvizapi.streaming.cloud.protocol import VtmStreamEOF

from .lan import LanSession
from .session import CloudSession, SessionConfigurationError

_LOGGER = logging.getLogger(__name__)

# Either session a hub can be handed: the cloud one, or the LAN one that owns a
# cloud session of its own as its fallback. The hub runs whichever it gets the
# same way; the alias exists so the annotations say so.
HubSession = CloudSession | LanSession
_REPLAY_BYTES = 512 * 1024
_SUBSCRIBER_BYTES = 1024 * 1024

# A new consumer waits out an aborted session by polling the condition; these are the poll
# step and the point past which the wait is said out loud, because a producer that never
# clears would otherwise wedge every later subscribe without a trace.
_SUBSCRIBE_WAIT_POLL = 5.0
_SUBSCRIBE_WAIT_WARN = 60.0


class Subscription:
    """One bounded reader of a shared remuxed stream."""

    def __init__(self, session: HubSession, initial: bytes = b"") -> None:
        self.session = session
        self.bytes_out = 0
        self.reason: str | None = None
        self._chunks: deque[bytes] = deque()
        self._buffered = 0
        self._closed = False
        self._condition = threading.Condition()
        if initial:
            self._chunks.append(initial)
            self._buffered = len(initial)

    def _push(self, chunk: bytes) -> bool:
        with self._condition:
            if self._closed:
                return False
            if self._buffered + len(chunk) > _SUBSCRIBER_BYTES:
                self.reason = "slow consumer"
                self._chunks.clear()
                self._buffered = 0
                self._closed = True
                self._condition.notify_all()
                return False
            self._chunks.append(chunk)
            self._buffered += len(chunk)
            self._condition.notify()
            return True

    def _finish(self, reason: str) -> None:
        with self._condition:
            if not self._closed:
                self.reason = reason
                self._closed = True
                self._condition.notify_all()

    def read(self, timeout: float = 0.5) -> bytes | None:
        """Return the next buffered chunk, or None when the subscription is finished."""
        with self._condition:
            deadline = time.monotonic() + timeout
            while not self._chunks and not self._closed:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return b""
                self._condition.wait(remaining)
            if self._chunks:
                chunk = self._chunks.popleft()
                self._buffered -= len(chunk)
                self.bytes_out += len(chunk)
                return chunk
            return None


class _HubOutput:
    """The output sink CloudSession writes to; each write is fanned out once."""

    def __init__(self, hub: StreamHub) -> None:
        self._hub = hub

    def write(self, chunk: bytes) -> int:
        self._hub.publish(chunk)
        return len(chunk)

    def flush(self) -> None:
        return


class StreamHub:
    """An upstream session that exists only while at least one consumer is subscribed.

    Late subscribers receive a small rolling MPEG-TS tail. This lets the demuxer find the next
    repeated tables and keyframe without buffering the camera's whole stream or making a slow
    client back-pressure every other consumer.
    """

    def __init__(  # noqa: PLR0913 - each callback marks one lifecycle boundary
        self,
        *,
        make_session: Callable[[int], HubSession],
        before_start: Callable[[HubSession], None],
        on_track: Callable[[HubSession], None],
        on_untrack: Callable[[HubSession], None],
        on_camera_timeout: Callable[[int, Exception], str],
        on_cloud_error: Callable[[int, PyEzvizError], str],
        on_permanent_error: Callable[[int, PyEzvizError], str],
        on_no_video: Callable[[int], str],
        max_duration: float = 0,
    ) -> None:
        self._make_session = make_session
        self._before_start = before_start
        self._on_track = on_track
        self._on_untrack = on_untrack
        self._on_camera_timeout = on_camera_timeout
        self._on_cloud_error = on_cloud_error
        self._on_permanent_error = on_permanent_error
        self._on_no_video = on_no_video
        self._max_duration = max_duration
        self._condition = threading.Condition()
        self._subscribers: set[Subscription] = set()
        self._replay = bytearray()
        self._session: HubSession | None = None
        self._producer: threading.Thread | None = None

    def subscribe(self, connection_id: int) -> Subscription:
        """Join the active stream, or start one if the camera currently has no consumers."""
        with self._condition:
            # Wait out a session that is already aborted, whatever is still subscribed to it:
            # joining a dying session hands the consumer a replay tail and then an immediate
            # end, where waiting a moment for the producer to clear starts a fresh one. The
            # producer's teardown always clears and notifies, so the wait ends -- but only
            # because the callbacks honor abort; the warn below is the visible sign if one
            # of them ever stops doing that. Narrow residual race: abort() does not take
            # this lock, so a session aborted a moment after the check still joins briefly.
            wait_started = time.monotonic()
            while (
                self._producer is not None
                and self._session is not None
                and self._session.abort_reason is not None
            ):
                self._condition.wait(timeout=_SUBSCRIBE_WAIT_POLL)
                # Elapsed, not poll steps: a notify per unsubscribe would otherwise count
                # as waited time and trip the warn long before the producer is actually stuck.
                waited = time.monotonic() - wait_started
                if waited >= _SUBSCRIBE_WAIT_WARN:
                    _LOGGER.warning(
                        "A shared stream session is aborted but its producer has not "
                        "finished after %.0fs; new consumers are waiting for it to clear.",
                        waited,
                    )
                    break

            if self._producer is None:
                session = self._make_session(connection_id)
                self._session = session
                self._replay.clear()
                # The thread is created (and so made visible to later joins)
                # before it is started: a consumer arriving in the window below
                # finds a producer to join instead of starting a second session.
                self._producer = threading.Thread(
                    target=self._run,
                    args=(connection_id, session),
                    name=f"stream-hub-{connection_id}",
                    daemon=True,
                )
                subscription = Subscription(session)
                self._subscribers.add(subscription)
            else:
                session = self._session
                if session is None:
                    raise RuntimeError("stream hub producer has no session")
                subscription = Subscription(session, bytes(self._replay))
                self._subscribers.add(subscription)
                return subscription

        # The lifecycle callbacks run outside the condition: they take the proxy's
        # active-session lock, and holding this condition across another lock's body
        # orders the two locks -- an ordering some future path through that lock back
        # into the hub would deadlock on. The window this opens is benign: a second
        # consumer can join between the release and the producer's start, but the
        # replay buffer was cleared a moment ago so its tail is empty, and its read()
        # blocks until the producer publishes -- exactly the wait the consumer that
        # paid for the session performs. The one hazard the window adds is a start
        # failure with a joiner already parked on the never-started producer; the
        # rollback below finishes every subscription still on this session so no
        # consumer waits on a stream that will never publish.
        self._on_track(session)
        try:
            self._producer.start()
        except RuntimeError:
            with self._condition:
                self._subscribers.discard(subscription)
                # Everything still subscribed joined during the window above (the
                # not-None producer kept any other session from being created), so
                # finishing the set finishes exactly this session's consumers.
                for joined in tuple(self._subscribers):
                    joined._finish("error")
                self._subscribers.clear()
                self._session = None
                self._producer = None
                self._condition.notify_all()
            # Outside the condition, same rule as _on_track above; the producer
            # thread never existed, so this is the session's only untrack.
            self._on_untrack(session)
            session.abort("error")
            raise
        return subscription

    def unsubscribe(self, subscription: Subscription) -> None:
        """Remove one consumer and abort the upstream only after the last one leaves."""
        with self._condition:
            self._subscribers.discard(subscription)
            # The discarded subscription must be finished here, not left for the
            # producer's teardown (which only sees subscriptions still in the set):
            # the consumer's handler thread serves `read()` until it reports None,
            # and an unfinished-but-discarded subscription makes every read time out
            # as an empty chunk forever -- one leaked thread and socket per
            # disconnect, on exactly the path every consumer reconnect takes.
            subscription._finish("client gone")
            if not self._subscribers and self._session is not None:
                self._session.abort("client gone")
            self._condition.notify_all()

    def publish(self, chunk: bytes) -> None:
        """Fan out bytes without allowing an individual slow consumer to stall the source."""
        if not chunk:
            return
        with self._condition:
            self._replay.extend(chunk)
            if len(self._replay) > _REPLAY_BYTES:
                del self._replay[: len(self._replay) - _REPLAY_BYTES]
            for subscription in tuple(self._subscribers):
                if not subscription._push(chunk):
                    self._subscribers.discard(subscription)
                    _LOGGER.warning(
                        "[HTTP] a stream consumer was disconnected after its buffer "
                        "exceeded %d bytes",
                        _SUBSCRIBER_BYTES,
                    )
            if not self._subscribers and self._session is not None:
                self._session.abort("client gone")

    def _run(self, connection_id: int, session: HubSession) -> None:
        timer: threading.Timer | None = None
        reason = "stream ended"
        try:
            self._before_start(session)
            if session.abort_reason is None:
                if self._max_duration > 0:
                    timer = threading.Timer(
                        self._max_duration,
                        lambda: session.abort("max duration"),
                    )
                    timer.daemon = True
                    timer.start()
                _LOGGER.info("[VTM] conn=%d shared session opening", connection_id)
                session.run(_HubOutput(self))  # type: ignore[arg-type]
            reason = session.abort_reason or "finished"
            if reason == "no video":
                # A camera that never woke looks asleep to the consumer's retry loop, exactly
                # like a camera that fell offline mid-stream: the cooldown below is armed for
                # both, or the reconnects would keep knocking on a sleeping camera without a
                # pause.
                reason = self._on_no_video(connection_id)
        except DeviceException as err:
            reason = self._on_camera_timeout(connection_id, err)
        except VtmStreamEOF as err:
            # The peer closed on a packet boundary: for a battery camera that is going
            # back to sleep just as much as a timeout is, and the reconnect that follows
            # must be held back the same way or it knocks on a sleeping camera.
            reason = self._on_camera_timeout(connection_id, err)
        except ConnectionResetError as err:
            # The camera side dropped the connection mid-packet. The pump records it as
            # the writer's error and this is where it lands: a camera-side ending, with
            # the cooldown that keeps the consumer's reconnect from waking it again.
            reason = self._on_camera_timeout(connection_id, err)
        except SessionConfigurationError as err:
            reason = self._on_permanent_error(connection_id, err)
        except PyEzvizError as err:
            reason = self._on_cloud_error(connection_id, err)
        except Exception:
            reason = "error"
            _LOGGER.exception("[VTM] conn=%d shared stream failed", connection_id)
        finally:
            if timer is not None:
                timer.cancel()
            self._on_untrack(session)
            with self._condition:
                consumer_count = len(self._subscribers)
                for subscription in tuple(self._subscribers):
                    subscription._finish(reason)
                self._subscribers.clear()
                self._session = None
                self._producer = None
                self._condition.notify_all()
            _LOGGER.info(
                "[VTM] conn=%d shared session closed reason=%r consumers=%d",
                connection_id,
                reason,
                consumer_count,
            )


__all__ = ["HubSession", "StreamHub", "Subscription"]
