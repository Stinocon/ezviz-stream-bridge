"""Telemetry process: camera status and alarms, published to a local MQTT broker.

The video path (a proxy per camera) never touches this: telemetry is a separate
process the supervisor keeps alive the same way, so a crash here costs a minute of
battery updates, not the streams. What it does:

- one MQTT connection to the *local* broker, with Home Assistant discovery for
  every camera, so entities appear on their own and the official EZVIZ
  integration can be dropped;
- one push connection to the EZVIZ cloud for alarms in real time, for the day
  that channel delivers -- on this account it has not yet (Finding 13).
  pyezvizapi 2.x serves push only through its channel-99 worker, which owns
  the connection and reconnects by itself; this loop never re-registers, it
  watches the worker's diagnostics and exits only for the failures a fresh
  process fixes. The push's health is published as one bridge-level sensor
  (`ezviz/bridge/push`: connected / down / off / failed), so the migration's
  outcome is visible in Home Assistant and not only in this log. A token that
  has not migrated to the channel-99 profile means running without push, not
  dying over it: the poll carries the motion and the next login migrates;
- one status poll per interval: battery, switches and the rest, and the motion
  itself -- the status carries `Motion_Trigger`, the same sixty-second-fresh
  signal the official integration's sensor ran on. That window is exactly
  sixty seconds, so the poll has to sit clearly inside it: the default is
  thirty, and the next poll is scheduled from the pass's own start, so the
  request's duration never stretches the interval into the window it was
  supposed to catch.

Local-only is not on offer for these cameras: the push and the status come from
the same cloud the video does, and `docs/investigation.md` is the record of why
the camera has nothing else to talk to. What stays local is the broker -- every
byte of telemetry is published in-house and read in-house.

Thread layout, because it decides most of the code below: `on_push` runs on the
EZVIZ push client's network thread, `on_message` on the local broker's network
thread, and `tick` on the main thread. The two callbacks therefore do the cheap
thing -- publish a state, queue a command -- and everything that talks to the
cloud happens on the main thread, where a slow request cannot stall a broker
connection and a session problem can stop the process cleanly.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import secrets
import signal
import sys
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import paho.mqtt.client as mqtt
from pyezvizapi.client import EzvizClient
from pyezvizapi.exceptions import (
    EzvizAuthTokenExpired,
    EzvizPushFatalError,
    PyEzvizError,
)

from . import __version__
from .config import (
    DEFAULT_REGION,
    MOTION_OFF_DELAY_DEFAULT,
    TELEMETRY_POLL_INTERVAL_DEFAULT,
    ConfigError,
    valid_discovery_prefix,
    valid_serial,
)
from .device_adapter import CloudCameras
from .log import configure_logging, single_line
from .telemetry_model import (
    BRIDGE_AVAILABILITY_TOPIC,
    DEFAULT_DISCOVERY_PREFIX,
    OFF,
    OFFLINE,
    ON,
    ONLINE,
    PUSH_CONNECTED,
    PUSH_DOWN,
    PUSH_FAILED,
    PUSH_OFF,
    Published,
    alert_serial,
    availability_message,
    discovery_messages,
    motion_should_be_off,
    push_discovery_message,
    push_state_message,
    retired_camera_messages,
    retired_discovery_messages,
    sound_mode_command,
    state_messages,
    switch_command,
)
from .token import (
    SESSION_REJECTED_EXIT,
    read_token_file,
    session_rejected,
    store_renewal,
    stored_feature_code,
    warn_if_not_owner_only,
    write_owner_only,
)

_LOGGER = logging.getLogger(__name__)

# The loop wakes this often. Motion expiry is timed against it, so a large value
# would let the motion entity linger past its delay; a small one costs nothing.
TICK_SECONDS = 1.0

# How many account-poll passes may fail in a row before the cameras are marked
# offline: one blip publishes nothing (it says nothing about the cameras), an
# outage this long says the states are stale, and the first successful pass
# clears the marking through its normal path.
SUSTAINED_POLL_FAILURES = 3

# A push asks for one immediate status pass, to refresh the alarm fields; a burst
# of pushes seconds apart must not turn that into one pass per second. Within
# this window only the first push asks.
PUSH_POLL_DEBOUNCE = 10.0

# The channel-99 worker retries by itself, one attempt every 30 s, and a
# broker cut mid-session is its normal diet. This loop re-registers nothing:
# the only thing left to watch is whether the worker EVER gets connected, and
# a channel that stays without "connected" this long has failed several of
# its own attempts -- nothing a second attempt from this process would fix,
# but a fresh process (and a fresh token check) might. The window sits above
# an ordinary outage on purpose: the poll, which actually carries the motion,
# survives the same outage, so restarting the process every five minutes of a
# dead ISP would buy nothing but log noise.
PUSH_DOWN_EXIT_AFTER = 600.0

# The command topic shape: ezviz/<serial>/<entity>/set -- four segments, the first
# and last fixed. A named length instead of a bare 4, so the shape reads as a shape.
_COMMAND_SEGMENTS = 4


def parse_command_topic(topic: str) -> tuple[str, str] | None:
    """`ezviz/<serial>/<entity>/set` -> (serial, entity), or None if not a command.

    Kept strict about the shape: anything else on the bus -- state topics,
    discovery topics, some other add-on's topics -- must be a no-op here, not a
    command the telemetry tries to run.
    """
    parts = topic.split("/")
    if len(parts) == _COMMAND_SEGMENTS and parts[0] == "ezviz" and parts[3] == "set":
        return parts[1], parts[2]
    return None


class Telemetry:
    """The decision-making core: pushes, expiry, polls, commands.

    Everything it needs is injected -- the camera adapter, the publish sink, the
    clock -- so the tests drive it with fakes and no broker at all. The process
    wiring in `main()` is a thin translation layer around it.
    """

    def __init__(  # noqa: PLR0913 - one keyword per dependency the tests inject
        self,
        *,
        client: CloudCameras,
        publish: Callable[[list[Published]], None],
        serials: set[str],
        poll_interval: float,
        motion_off_delay: float,
        now: Callable[[], float],
        discovery_prefix: str = DEFAULT_DISCOVERY_PREFIX,
    ) -> None:
        self._client = client
        self._publish = publish
        self.serials = set(serials)
        self._poll_interval = poll_interval
        self._motion_off_delay = motion_off_delay
        self._now = now
        self._discovery_prefix = discovery_prefix
        # Serial -> monotonic time of its last alarm. Presence in the mapping is
        # "the motion window is open"; the value is what expiry compares against.
        self._last_alert_at: dict[str, float] = {}
        self._next_poll_at = 0.0
        self._last_push_poll_at = -PUSH_POLL_DEBOUNCE
        self._poll_soon = False
        # Commands validated on the broker's thread, applied on the main thread.
        # Keyed by (serial, entity): a repeated command replaces the one it
        # repeats, so a burst of toggles on one entity is one cloud request,
        # not a queue of them all asking for the same thing.
        self._commands: dict[tuple[str, str], tuple[str, Callable[[CloudCameras], Any]]] = {}
        self._commands_lock = threading.Lock()
        # Motion ONs the push thread queued, published by the loop's next pass.
        # Every `ezviz/<serial>/motion` publish happens on the loop's thread: the
        # push thread publishing directly raced a state publish that had snapshotted
        # motion a moment earlier, and a stale OFF could land after a fresh ON.
        self._pending_motion: set[str] = set()
        self._motion_lock = threading.Lock()
        # Consecutive account-poll failures: a blip publishes nothing, a sustained
        # outage is marked once and the first successful pass clears it.
        self._consecutive_poll_failures = 0

    def start(self) -> None:
        """Retire discovery this bridge no longer owns, then poll every camera once,
        so the broker has something to say at once."""
        for serial in sorted(self.serials):
            self._publish(
                retired_discovery_messages(serial, discovery_prefix=self._discovery_prefix)
            )
        self._poll_all()

    def retire(self, serials: set[str]) -> None:
        """Publish the full retirement of cameras the options no longer list.

        Called before `start()`'s first poll, with the serials the previous run
        published and this one does not configure: their discovery configs and
        their retained `online` availability would otherwise outlive the
        configuration on the broker, a device in Home Assistant forever
        available with frozen states.
        """
        for serial in sorted(serials):
            _LOGGER.info(
                "Camera %s is no longer in the configuration: retiring its Home "
                "Assistant entities and marking it offline.",
                serial,
            )
            self._publish(
                retired_camera_messages(serial, discovery_prefix=self._discovery_prefix)
            )

    def on_push(self, decoded: Mapping[str, Any]) -> None:
        """A push arrived from the EZVIZ cloud.

        Runs on the push client's network thread, so it stays cheap: mark, queue
        the motion ON for the loop to publish, ask for one status pass, and let
        the loop do the rest. The ON is not published here -- every motion
        publish belongs to the loop's thread, or a state publish that snapshotted
        motion a moment earlier could land its stale OFF after it.
        """
        serial = alert_serial(decoded, self.serials)
        if serial is None:
            return
        now = self._now()
        with self._motion_lock:
            # The mapping is written here on the push thread and read on the
            # loop's thread (_expire_motion, _publish_status): every access
            # takes this lock, or a push landing mid-iteration raises
            # "dictionary changed size during iteration" and costs a pass.
            self._last_alert_at[serial] = now
            self._pending_motion.add(serial)
        if now - self._last_push_poll_at >= PUSH_POLL_DEBOUNCE:
            # One immediate pass refreshes the alarm fields; further pushes in
            # the same burst only keep the motion window open.
            self._last_push_poll_at = now
            self._poll_soon = True
        # A push is a camera that can talk, so it is online even before the poll.
        self._publish([availability_message(serial, online=True)])

    def on_message(self, topic: str, payload: str) -> None:
        """A command from the broker: someone toggled a switch or the sound mode.

        Runs on the broker's network thread: validate cheaply against the fixed
        payload vocabulary, queue the action, and let `tick` do the cloud
        roundtrip. An unrecognised command is logged and dropped -- the log line
        says what arrived, which is the whole diagnosis for a typo'd topic.
        """
        parsed = parse_command_topic(topic)
        if parsed is None:
            return
        serial, key = parsed
        if serial not in self.serials:
            return
        command = payload.strip()

        switch = switch_command(key, command)
        if switch is not None:
            switch_type, enable = switch
            with self._commands_lock:
                self._commands[(serial, key)] = (
                    serial,
                    lambda c: c.set_switch(serial, switch_type, enable),
                )
            return

        if key == "alarm_sound_mod":
            code = sound_mode_command(command)
            if code is not None:
                with self._commands_lock:
                    self._commands[(serial, key)] = (
                        serial,
                        lambda c: c.set_sound_mode(serial, code),
                    )
                return

        # Flattened like every other client-controlled value: a topic level may
        # legally carry control characters, and the log must not lend a publisher
        # a line of its own (the proxy learned the same lesson for headers).
        _LOGGER.warning(
            "Ignored a command I cannot run: %s <- %s",
            single_line(topic),
            single_line(payload),
        )

    def tick(self) -> None:
        """One pass of the loop: apply commands, publish queued motion, expire, poll."""
        self._apply_commands()
        self._publish_pending_motion()
        self._expire_motion()
        now = self._now()
        if self._poll_soon or now >= self._next_poll_at:
            self._poll_soon = False
            self._poll_all()

    def _publish_pending_motion(self) -> None:
        """Publish the ONs the push thread queued, on this thread, before expiry runs.

        The loop runs a pass a second, so the ON costs that second; the ordering
        it buys is that motion is published from one thread only, in program
        order with the state publishes and the expiry it cannot race.
        """
        with self._motion_lock:
            pending = sorted(self._pending_motion)
            self._pending_motion.clear()
        if not pending:
            return
        self._publish([Published(f"ezviz/{serial}/motion", ON) for serial in pending])

    def _apply_commands(self) -> None:
        """Run one queued command, oldest first, at most one a pass.

        A command is a cloud round-trip followed by a repoll, and this runs on
        the loop's thread, where motion expiry and the publish cadence wait
        behind it: one a pass bounds the cost to what a one-second tick absorbs,
        and what waits, waits a second.
        """
        with self._commands_lock:
            if not self._commands:
                return
            # Insertion order is the order the broker delivered in.
            key = next(iter(self._commands))
            serial, action = self._commands.pop(key)
        # Run a camera command, then republish what the camera actually
        # reports. The repoll is the point: a command the camera refused
        # shows up as the state it already had, and the toggle in the UI
        # snaps back to the truth.
        try:
            action(self._client)
        except Exception as err:  # noqa: BLE001
            if session_rejected(err):
                # Same rule as the poll: never swallow the one error the
                # supervisor knows how to fix.
                raise
            _LOGGER.warning("Camera %s: command failed (%s).", serial, err)
        self._poll_serial(serial)

    def _expire_motion(self) -> None:
        """Turn off the motion entities whose window has closed.

        `on_push` re-arms serials on its own thread, so the mapping is only
        touched under the motion lock -- a serial refreshed mid-pass keeps its
        fresh timestamp, and the iteration cannot raise on a concurrent write.
        """
        now = self._now()
        # The whole snapshot-and-delete runs under the motion lock, which
        # on_push also takes for its write: the re-check against a re-armed
        # serial is then unnecessary -- the push either landed before this
        # pass (and its fresh timestamp is what this pass reads) or waits for
        # it. The publishes stay outside the lock: they are network I/O.
        expired: list[str] = []
        with self._motion_lock:
            for serial, alerted_at in list(self._last_alert_at.items()):
                if not motion_should_be_off(alerted_at, now, self._motion_off_delay):
                    continue
                del self._last_alert_at[serial]
                expired.append(serial)
        for serial in expired:
            # Not retained: a restart must not inherit a motion that may be
            # minutes old -- the official integration's sensor is equally
            # worthless after a gap, but here the gap is visible instead of
            # hidden in a stale "on".
            self._publish([Published(f"ezviz/{serial}/motion", OFF)])

    def _poll_all(self) -> None:
        """One status pass: one account fetch, every camera out of it."""
        # Scheduled from the pass's own start, not its end: the request's
        # duration must not stretch the interval, or a slow cloud would let
        # each pass start later than the one before until the interval that
        # was meant to sit inside the alarm's sixty-second window no longer
        # did.
        started = self._now()
        try:
            statuses = self._client.status_all(self.serials)
            self._consecutive_poll_failures = 0
        except Exception as err:  # noqa: BLE001
            if session_rejected(err):
                # The caller (the process loop) exits on this, and the supervisor
                # renews the session; swallowing it here would publish every
                # camera offline forever with a healthy-looking process.
                raise
            # A failed account fetch says the cloud could not be asked, not that
            # every camera went dark: publishing retained `offline` for all of
            # them at once made any `to: unavailable` automation flap on every
            # cloud hiccup, and the next pass flipped them all back. The cameras
            # keep their last state and availability; a camera that is genuinely
            # unreadable is the per-camera verdict, on a fetch that did answer.
            self._consecutive_poll_failures += 1
            _LOGGER.warning(
                "The status poll failed (%s); every camera keeps its last state.",
                err,
            )
            if self._consecutive_poll_failures >= SUSTAINED_POLL_FAILURES:
                # A blip says nothing about the cameras; an outage this long says
                # the states are stale, and the cameras are marked offline once --
                # the next successful pass republishes online through its normal
                # path. Without this, a pushless configuration had no outage
                # signal at all: the push sensor's word for "no push" and
                # "cloud down" is the same `off`.
                _LOGGER.error(
                    "The status poll has now failed %d passes in a row: the cloud "
                    "has been unreachable for a while, and every camera is marked "
                    "offline until a pass succeeds.",
                    self._consecutive_poll_failures,
                )
                for serial in sorted(self.serials):
                    self._publish([availability_message(serial, online=False)])
            self._publish([push_discovery_message(self._discovery_prefix)])
            self._next_poll_at = started + self._poll_interval
            return
        # The push sensor's discovery rides every poll, like the cameras' own:
        # a fixed retained payload, republished so a broker restart or a
        # connection gap heals on the next pass instead of leaving the sensor
        # silently absent from Home Assistant.
        self._publish([push_discovery_message(self._discovery_prefix)])
        for serial in sorted(self.serials):
            self._publish_status(serial, statuses.get(serial))
        self._next_poll_at = started + self._poll_interval

    def _poll_serial(self, serial: str) -> None:
        """Republish one camera, used after a command touched it."""
        try:
            status = self._client.status(serial)
        except Exception as err:  # noqa: BLE001
            if session_rejected(err):
                raise
            _LOGGER.warning("Camera %s: status poll failed (%s).", serial, err)
            status = None
        self._publish_status(serial, status)

    def _publish_status(
        self, serial: str, status: Mapping[str, Any] | None
    ) -> None:
        if not status:
            # No state, no discovery: an offline camera publishes its absence and
            # keeps its last known values where they are.
            self._publish([availability_message(serial, online=False)])
            return

        with self._motion_lock:
            motion_active = serial in self._last_alert_at
        # The poll is also a motion source. `Motion_Trigger` is the same
        # tz-aware, sixty-second-fresh signal the official integration ran its
        # motion on for years -- and, for accounts whose push channel delivers
        # nothing (Finding 13), the only one there is. The window is anchored to
        # the alarm's own time via `Seconds_Last_Trigger`, not to when the poll
        # happened to see it: the expiry is the alarm's sixty seconds, and a
        # slower poll stretches nothing. An alarm the status says is already
        # older than the configured delay is not armed at all: the fallback
        # anchor (now, no age reported) exists for a camera without the age,
        # not for an age this configuration considers over. Whichever source
        # sees the alarm first opens the window; both share the expiry clock.
        if status.get("Motion_Trigger"):
            age = status.get("Seconds_Last_Trigger")
            with self._motion_lock:
                if age is None or not isinstance(age, (int, float)) or age < 0:
                    self._last_alert_at[serial] = self._now()
                    motion_active = True
                elif age <= self._motion_off_delay:
                    self._last_alert_at[serial] = self._now() - age
                    motion_active = True
        self._publish(
            discovery_messages(status, discovery_prefix=self._discovery_prefix)
        )
        self._publish(state_messages(status, motion_active=motion_active))
        self._publish([availability_message(serial, online=True)])


class _BrokerPublish:
    """Turns `Published` messages into paho publishes on one client.

    Called from more than one thread on purpose -- the main loop's `tick`, and
    the EZVIZ push client's network thread (`on_push` publishes an availability
    message) -- and that is safe with this wiring: `_connect_broker` runs the
    broker's network loop on a thread of its own (`loop_start()`), and
    `Client.publish()` only queues the message for that loop to write, a queue
    paho documents as safe to feed from any thread. The one publish path that
    never goes through here is the broker's own network thread (`on_message`
    queues a command instead), which is what keeps a slow cloud roundtrip off
    the broker connection, not a thread-safety concern.
    """

    def __init__(self, client: mqtt.Client) -> None:
        self._client = client

    def __call__(self, messages: list[Published]) -> None:
        for message in messages:
            self._client.publish(message.topic, message.payload, retain=message.retain)


class _TokenSaver:
    """Persists the token snapshots the channel-99 worker renews.

    The callback runs on the worker's own thread while it holds the client's
    token lock, so every login, status call and export on this client waits
    behind it: it must be cheap. It must also never raise -- pyezvizapi turns
    an exception into a fatal push failure -- so a write that cannot complete
    is logged and swallowed: the worker's in-memory token stays valid, and
    the cost of one missed write is a fresh login after the next restart, not
    a dead push. Identical snapshots are skipped on the way to that: the
    worker hands over a full token on every rotation, and most rotations
    change nothing the file cares about.

    The write goes through token.store_renewal with the session this process
    started from as the base: when the supervisor has moved the file on to a
    newer session in the meantime, this process's older-chain renewal is
    dropped rather than clobbering it (M-5).
    """

    def __init__(self, path: Path, base_session_id: str | None = None) -> None:
        self._path = path
        self._base_session_id = base_session_id
        self._lock = threading.Lock()
        self._last_written: str | None = None

    def __call__(self, token: Mapping[str, Any]) -> None:
        with self._lock:
            try:
                payload = json.dumps(dict(token))
                if payload == self._last_written:
                    return
                if store_renewal(self._path, token, self._base_session_id):
                    self._base_session_id = token.get("session_id")
                    _LOGGER.info("The EZVIZ push worker renewed the session: token stored.")
                # Either way the payload is remembered: an unchanged snapshot is
                # not re-examined on every rotation, and a dropped one stays
                # dropped while the file holds the newer session.
                self._last_written = payload
            except (OSError, TypeError, ValueError) as err:
                _LOGGER.error(
                    "Could not persist the renewed EZVIZ token to %s: %s. "
                    "The session stays valid in memory; a restart will need a fresh login.",
                    self._path,
                    err,
                )


def _discovery_prefix_arg(text: str) -> str:
    """The same rule the configuration applies, at this door too.

    The supervisor passes a value the configuration already validated; a prefix
    typed on the command line meets the same rule or the two doors disagree
    about what silently breaks discovery.
    """
    try:
        return valid_discovery_prefix(text)
    except ConfigError as err:
        raise argparse.ArgumentTypeError(str(err)) from err


def _serial_arg(text: str) -> str:
    """The configuration's serial rule, at the command-line door too.

    A serial is interpolated into MQTT topic strings, so a hand-typed
    `--serial 'x/#'` would publish to topics the configuration door refuses.
    """
    try:
        return valid_serial(text)
    except ConfigError as err:
        raise argparse.ArgumentTypeError(str(err)) from err


def _positive_seconds(text: str) -> float:
    """A duration argument that is a finite, strictly positive number of seconds.

    The supervisor passes values the configuration already validated; a value
    typed on the command line has to meet the same rule or the two doors
    disagree. A zero interval is a cloud request a second; a NaN one is a
    deadline that never comes due, and the poll silently stops forever.
    """
    try:
        value = float(text)
    except ValueError as err:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number of seconds") from err
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a positive, finite number of seconds"
        )
    return value


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="ezviz-stream-bridge-telemetry",
        description="Publish EZVIZ camera status and alarms to a local MQTT broker.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--serial", action="append", required=True, dest="serials", type=_serial_arg
    )
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--region", default=DEFAULT_REGION)
    parser.add_argument("--log-level", default="info")
    parser.add_argument("--mqtt-host", required=True)
    parser.add_argument("--mqtt-port", type=int, default=1883)
    parser.add_argument(
        "--mqtt-tls",
        action="store_true",
        help=(
            "wrap the broker connection in TLS (system CAs); needed for any broker "
            "reached over the network, where credentials and state would otherwise "
            "travel in cleartext"
        ),
    )
    parser.add_argument(
        "--mqtt-credentials-file",
        type=Path,
        help="JSON file with the broker's username and password, when the broker wants them",
    )
    parser.add_argument(
        "--discovery-prefix", type=_discovery_prefix_arg, default=DEFAULT_DISCOVERY_PREFIX
    )
    parser.add_argument(
        "--published-serials-file",
        type=Path,
        default=None,
        help="JSON list of the serials the previous run discovered, so a camera "
        "removed from the options is retired on this one",
    )
    parser.add_argument(
        "--poll-interval", type=_positive_seconds, default=TELEMETRY_POLL_INTERVAL_DEFAULT
    )
    parser.add_argument(
        "--motion-off-delay", type=_positive_seconds, default=MOTION_OFF_DELAY_DEFAULT
    )
    return parser.parse_args(argv)


def _read_credentials(path: Path | None) -> tuple[str, str]:
    """The broker credentials out of their file, or two empty strings.

    A file and not a command-line flag, for the same reason the session token is
    a file: a flag is world-readable in the process table for the life of the
    process, and this credential opens the very topics that control the camera.
    """
    if path is None:
        return "", ""
    warn_if_not_owner_only(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as err:
        _LOGGER.error("Cannot read the MQTT credentials file %s: %s", path, err)
        sys.exit(1)
    if not isinstance(data, dict):
        # A file that parses but is not an object is damage the same way an
        # unreadable one is: a clean one-line exit, not a traceback at start-up.
        _LOGGER.error(
            "The MQTT credentials file %s does not hold an object; it is damage, "
            "not credentials.",
            path,
        )
        sys.exit(1)
    return str(data.get("username") or ""), str(data.get("password") or "")


def _read_published_serials(path: Path | None) -> set[str]:
    """The serials the previous run discovered, or an empty set when nothing is known.

    Read defensively on purpose: a missing file is a first run, and a damaged one
    is the same as a first run -- no retirements -- rather than a start-up crash.
    Every entry goes through the configuration's own serial rule (valid_serial):
    the file is a door a serial enters through, and the doors must not disagree --
    an entry that is not a serial would otherwise be interpolated into MQTT topic
    strings, metacharacters and all.
    """
    if path is None:
        return set()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    if not isinstance(data, list):
        return set()
    serials: set[str] = set()
    for item in data:
        if not isinstance(item, str) or not item:
            continue
        try:
            serials.add(valid_serial(item))
        except ConfigError:
            _LOGGER.warning("Ignoring a published-serials entry that is not a serial: %r", item)
    return serials


def _write_published_serials(path: Path | None, serials: set[str]) -> None:
    """Record the serials this run discovered, for the next run's retirement."""
    if path is None:
        return
    try:
        write_owner_only(path, json.dumps(sorted(serials)))
    except OSError as err:
        _LOGGER.warning(
            "Could not record the published cameras in %s (%s): a camera removed "
            "from the options will not be retired on the next start.",
            path,
            err,
        )


def main(argv: list[str] | None = None) -> int:
    """Wire the cloud, the broker and the core together, then run the loop."""
    args = _parse_args(argv)
    configure_logging(args.log_level)

    token = read_token_file(args.token_file)
    if token is None:
        _LOGGER.error(
            "No usable EZVIZ session in %s: the supervisor refreshes it and restarts me.",
            args.token_file,
        )
        return SESSION_REJECTED_EXIT

    try:
        client = EzvizClient(
            token=dict(token),
            url=args.region,
            # The installation identity the token was issued for: a channel-99
            # token is validated against it, and the default is this host's MAC
            # -- new every process here, new every container recreation in the
            # add-on.
            feature_code=stored_feature_code(token),
            # The channel-99 worker rotates its credentials and hands every
            # renewed token to this callback; without it the worker refuses to
            # start. The session this process started from is the renewal's
            # base, so a supervisor write that moved the file on wins (M-5).
            on_token_updated=_TokenSaver(args.token_file, token.get("session_id")),
        )
    except (EzvizAuthTokenExpired, EzvizPushFatalError, PyEzvizError) as err:
        # The construction itself validates the channel-99 identity and the
        # saved push state, and a token that cannot pass either is one only a
        # fresh login replaces -- dying as a generic crash would have the
        # supervisor restart this process on the same dead token, forever.
        _LOGGER.warning(
            "The stored EZVIZ session cannot be used (%s): exiting for a fresh login.", err
        )
        return SESSION_REJECTED_EXIT
    adapter = CloudCameras(client)

    telemetry = Telemetry(
        client=adapter,
        publish=lambda messages: None,  # replaced once the broker is up
        serials=set(args.serials),
        poll_interval=args.poll_interval,
        motion_off_delay=args.motion_off_delay,
        now=time.monotonic,
        discovery_prefix=args.discovery_prefix,
    )

    username, password = _read_credentials(args.mqtt_credentials_file)
    broker = _connect_broker(args, telemetry, username, password)
    telemetry._publish = _BrokerPublish(broker)  # noqa: SLF001 - same module wiring

    # Retire the cameras the previous run published and this one does not
    # configure, then record this run's: the file beside the token is what makes
    # the removal of a camera from the options visible on the broker at all.
    removed = _read_published_serials(args.published_serials_file) - set(args.serials)
    if removed:
        telemetry.retire(removed)
    if not removed or broker.is_connected():
        # Recorded only when the broker is there to have taken the retirement:
        # the retire messages are the one publish this process never repeats,
        # so a retirement that went nowhere must stay in the file and be retried
        # by the next start -- the empty retained payloads are idempotent. The
        # residual is QoS 0's own: a publish the broker accepted and then lost
        # before flushing stays lost, exactly like every other message class.
        _write_published_serials(args.published_serials_file, set(args.serials))
    else:
        _LOGGER.warning(
            "The broker connection is down; the retirement of %d removed camera(s) "
            "is not recorded and will be retried on the next start.",
            len(removed),
        )

    push = _connect_push(client, telemetry)

    # The first poll happens outside the loop's tick wrapper, and it talks to
    # the cloud too: a rejected session here must end the process the same way
    # the loop's would, with the exit code the supervisor knows to answer with a
    # fresh login -- not as a generic crash the next start retries on the dead
    # token.
    try:
        telemetry.start()
    except Exception as err:  # noqa: BLE001 - same rule as the loop's tick
        if session_rejected(err):
            _LOGGER.warning("The EZVIZ session expired: exiting for a fresh login.")
            return SESSION_REJECTED_EXIT
        raise

    if push is None:
        _LOGGER.info(
            "Telemetry up: %d camera(s), no alarm push yet (the token migrates on the "
            "next login); motion follows the %s:%d poll every %.0fs.",
            len(telemetry.serials),
            args.mqtt_host,
            args.mqtt_port,
            args.poll_interval,
        )
    else:
        _LOGGER.info(
            "Telemetry up: %d camera(s), pushing alarms to %s:%d, polling every %.0fs.",
            len(telemetry.serials),
            args.mqtt_host,
            args.mqtt_port,
            args.poll_interval,
        )

    return _run_until_stopped(telemetry, broker, push)


class _PushWatch:
    """The loop's eye on the channel-99 worker: what its diagnostics say, and
    whether any of it is worth exiting for.

    The worker's `last_error_type` is sticky -- it keeps the name of the last
    failure even after a reconnect -- so the session-expiry suspicion is not
    the field but a NEW failure: it is only armed when the failure count has
    moved past the one the last connected pass saw, and any connected pass
    clears it. A stale field with no new failure behind it arms nothing. The
    drop warning is only for a connection that HAD been up: a start-up still
    negotiating its first session is not a drop.
    """

    def __init__(self) -> None:
        self._down_since: float | None = None
        self._session_expired_seen = False
        self._failures_when_connected = 0
        self._ever_connected = False
        # What the push channel currently is, in telemetry_model's vocabulary.
        # Assigned on every return path of decide() before the loop reads it;
        # the loop publishes it whenever it changes, so Home Assistant sees the
        # push's health without reading this process's log.
        self.push_state = PUSH_DOWN

    def decide(self, push: Any, now: float) -> int | None:
        """One pass: None to keep running, or the exit code a failure demands.

        Fatal first, before any diagnosis of a state the fatal explains: the
        error is sticky in the worker and never cleared, so once it is there
        the only fix is the process restart the exit asks for -- except that a
        session the cloud stopped accepting is fatal in the worker too, and
        only a fresh login fixes that one, so it exits with the code that asks
        the supervisor for the login. Every exit sets push_state to `failed`:
        whatever the worker's internals were, the push leaves with the process,
        and a restart loop then reads as `failed` across restarts instead of
        an unchanged word nobody can distinguish from a healthy retry.
        """
        try:
            push.raise_if_failed()
        except EzvizPushFatalError as err:
            self.push_state = PUSH_FAILED
            if session_rejected(err) or "reauthentication required" in str(err):
                _LOGGER.warning("The EZVIZ session expired: exiting for a fresh login.")
                return SESSION_REJECTED_EXIT
            _LOGGER.error(
                "The EZVIZ push worker failed fatally (%s): restarting the telemetry.", err
            )
            return 1

        diagnostics = push.get_push_diagnostics()
        connected = _push_connected(diagnostics)
        self.push_state = PUSH_CONNECTED if connected else PUSH_DOWN
        failures = diagnostics.get("transient_failures") or 0
        if connected:
            self._ever_connected = True
            self._session_expired_seen = False
            self._failures_when_connected = failures
        elif (
            diagnostics.get("last_error_type") == "EzvizAuthTokenExpired"
            and failures != self._failures_when_connected
        ):
            # An identity the cloud stopped accepting surfaces here as a
            # transient the worker retries every 30 s, forever and silently --
            # it never reaches the fatal path. A failure the last connected
            # pass has not already counted is the one look that catches it, and
            # the exit code hands the fix (a fresh login) to the supervisor.
            self._session_expired_seen = True
        if self._session_expired_seen and not connected:
            self.push_state = PUSH_FAILED
            _LOGGER.warning("The EZVIZ session expired: exiting for a fresh login.")
            return SESSION_REJECTED_EXIT

        was_down = self._down_since is not None
        self._down_since, push_is_dead = _push_health(connected, self._down_since, now)
        if self._down_since is not None and not was_down and self._ever_connected:
            # One line per real drop, not one per second and not one per
            # start-up: the worker is already retrying on its own 30-second
            # rhythm, and the line is there so a log without it means the
            # connection held.
            _LOGGER.warning("The EZVIZ push connection dropped: the worker is retrying.")
        if push_is_dead:
            # The death is decided only after the worker has failed its own
            # attempts for the whole grace window: it reconnects cuts by
            # itself, so a restart sooner than that would only interrupt the
            # poll that actually carries the motion.
            self.push_state = PUSH_FAILED
            _LOGGER.error(
                "The EZVIZ push connection has been down for %.0fs: restarting the telemetry.",
                PUSH_DOWN_EXIT_AFTER,
            )
            return 1
        return None


def _run_until_stopped(
    telemetry: Telemetry, broker: mqtt.Client, push: Any
) -> int:
    """The main loop: one pass a second, stopped by a signal or a real failure.

    The channel-99 worker owns its connection and reconnects by itself, so
    this loop re-registers nothing -- it watches. Three failures are worth
    exiting for, because only a fresh process fixes them: a fatal worker error
    (raise_if_failed never clears -- the worker is dead for good), a token the
    cloud stopped accepting (the supervisor can renew it, and the worker's own
    retries would otherwise swallow the error forever), and a channel that
    never reaches "connected" again (every one of the worker's own attempts is
    failing). Without a push at all -- the token has not migrated yet -- the
    loop simply runs: the poll carries the motion, a warning said so at
    start-up, and the next login migrates. The local broker reconnects by
    itself, so a gap there costs only the publishes of that second and a
    warning.
    """
    stopping = False
    broker_warned = False
    watch = _PushWatch()
    # The push state as last published: the first tick publishes whatever the
    # channel is (including `off`, when there is no push to watch), and every
    # later publish is a real transition.
    push_state_published: str | None = None

    def _on_signal(signum: int, _frame: Any) -> None:
        nonlocal stopping
        stopping = True

    for received in (signal.SIGTERM, signal.SIGINT):
        signal.signal(received, _on_signal)

    exit_code = 0
    while not stopping:
        now = time.monotonic()

        if push is not None:
            try:
                failure = watch.decide(push, now)
            except Exception as err:  # noqa: BLE001 - a wedged worker is a reason to exit
                # decide() calls into the push worker; an unexpected exception
                # there must not propagate out of main and skip _shutdown (no
                # OFFLINE goodbyes, no broker disconnect). Exit 1: the supervisor
                # restarts with its capped backoff, same as any other failure.
                _LOGGER.error("The push watch failed (%s): restarting the telemetry.", err)
                exit_code = 1
                break
            push_state = watch.push_state
        else:
            failure = None
            push_state = PUSH_OFF

        # What the push channel is right now, in one word Home Assistant can
        # trigger on. Published when the word changes -- the dedup collapses
        # consecutive identical states, so a worker parked on one state costs
        # nothing while a flapping link still publishes per change. The
        # transitions are the story: `off` when the token has not migrated,
        # `down` while the worker negotiates or retries, `connected` the day
        # the migration succeeds, `failed` right before the exit it causes.
        if push_state != push_state_published:
            telemetry._publish([push_state_message(push_state)])  # noqa: SLF001 - loop wiring
            push_state_published = push_state

        if failure is not None:
            exit_code = failure
            break

        if not broker.is_connected():
            if not broker_warned:
                _LOGGER.warning("The MQTT broker connection is down; retrying.")
                broker_warned = True
        elif broker_warned:
            # The link just came back, and a publish during the gap was lost
            # without an error -- paho queues nothing while disconnected.
            # Forgetting the last published state makes the next tick
            # republish it, so the sensor converges with the truth instead of
            # holding whatever it last managed to send.
            broker_warned = False
            push_state_published = None

        try:
            telemetry.tick()
        except Exception as err:  # noqa: BLE001
            if session_rejected(err):
                _LOGGER.warning("The EZVIZ session expired: exiting for a fresh login.")
                exit_code = SESSION_REJECTED_EXIT
                break
            _LOGGER.error("A telemetry pass failed (%s); continuing.", err)
        time.sleep(TICK_SECONDS)

    _shutdown(broker, telemetry, push)
    return exit_code


def _shutdown(broker: mqtt.Client, telemetry: Telemetry, push: Any) -> None:
    """Tell the broker, then the push server, that this process is going away.

    A clean stop tells the broker so entities do not linger "available" behind
    a process that is gone; the last will covers the unclean case. The push
    stop is best-effort by design: it joins the worker's thread up to five
    seconds and can raise a TimeoutError when a negotiation is in flight --
    the worker is a daemon either way, so a stop that fails costs nothing but
    the goodbye, and a process running without a push (token not yet migrated)
    has nothing to say goodbye to. The broker is told first, so a failure there
    costs nothing but the unregistration -- which the next registration
    replaces anyway. It must never raise: the caller's exit code is the
    supervisor's contract (a rejected session demands a fresh login; a dead
    push, a restart), and a goodbye is not worth rewriting it.
    """
    for serial in telemetry.serials:
        broker.publish(f"ezviz/{serial}/availability", OFFLINE, retain=True)
    broker.publish(BRIDGE_AVAILABILITY_TOPIC, OFFLINE, retain=True)
    # Disconnect first, loop_stop after: the network loop is what flushes the
    # goodbyes just published and carries the DISCONNECT out. Stopping it
    # first would strand them in the queue, and the broker would learn of the
    # exit only from the last will -- which covers the bridge, not the cameras.
    broker.disconnect()
    broker.loop_stop()
    if push is None:
        return
    try:
        push.stop()
    except Exception as err:  # noqa: BLE001 - the exit code outranks the goodbye
        _LOGGER.debug("The push stop on shutdown failed (%s); exiting anyway.", err)


def _push_health(
    connected: bool, down_since: float | None, now: float
) -> tuple[float | None, bool]:
    """One pass of the push health decision: the new clock, and whether to exit.

    A drop starts the clock but exits nothing -- the worker reconnects cuts by
    itself. A drop that is still down past PUSH_DOWN_EXIT_AFTER is a death:
    the worker has failed every one of its own attempts, and the process
    restart (which renews the token on its way in) is the only fix left. A
    reconnect anywhere resets the clock.
    """
    if connected:
        return None, False
    if down_since is None:
        return now, False
    return down_since, (now - down_since) >= PUSH_DOWN_EXIT_AFTER


def _push_connected(diagnostics: Mapping[str, Any]) -> bool:
    """Whether the worker's diagnostics describe a live, negotiated session.

    pyezvizapi 2.x exposes no socket handle to inspect: the worker owns the
    connection, and `get_push_diagnostics()` is the one health source. Its
    "connected" state is synthesized -- true only while a negotiated session
    is ready -- so a worker still negotiating answers "connecting", which is
    presence, not an outage.
    """
    return diagnostics.get("state") == "connected"


def _connect_push(client: EzvizClient, telemetry: Telemetry) -> Any:
    """Register and connect the channel-99 push, or say why it cannot be had.

    `connect()` validates synchronously -- a token that never migrated to the
    channel-99 profile, a missing token-persistence callback, an identity
    mismatch -- and returns before the broker connection, which the worker
    negotiates on its own thread. A token the cloud stopped accepting is not
    one of these failures to die over: the poll is the session's authority
    (its own rejected session exits with the code that renews the token), and
    the push is best-effort -- an unmigrated token means running without push
    until the next login migrates, not a restart loop that spends a login per
    cycle on a token the cloud is still accepting. Anything else is a real
    start-up failure the supervisor should see.
    """
    try:
        push = client.get_mqtt_client(on_message_callback=telemetry.on_push)
        push.connect()
    except EzvizAuthTokenExpired as err:
        _LOGGER.warning(
            "The EZVIZ push is unavailable (%s): the token is not migrated to the "
            "channel-99 profile. Motion comes from the poll meanwhile, and the next "
            "login migrates.",
            err,
        )
        return None
    except Exception as err:  # noqa: BLE001 - reported to the supervisor, which retries
        _LOGGER.error("The EZVIZ push connection failed: %s", err)
        sys.exit(1)
    return push


def _connect_broker(
    args: argparse.Namespace, telemetry: Telemetry, username: str, password: str
) -> mqtt.Client:
    """Connect to the local broker and wire its messages into the core.

    Exits the process on a connection failure: the supervisor restarts it with a
    capped backoff, which is the same policy the video proxies get.
    """

    def on_connect(
        client: mqtt.Client,
        _userdata: Any,
        _flags: Any,
        reason_code: Any,
        _properties: Any,
    ) -> None:
        if getattr(reason_code, "is_failure", False):
            # The broker answered, and the answer was no: bad credentials, an
            # ACL refusal, a version the broker will not speak. paho would
            # retry the same refused handshake forever and the loop would
            # only ever say "connection down" -- this says why, and hands the
            # restart policy to the supervisor, which answers the same way it
            # answers an unreachable broker. The callback runs on the network
            # thread, where a plain exit only ends the thread: _exit is what
            # ends the process.
            _LOGGER.error(
                "The MQTT broker refused the connection (%s): check the broker "
                "address and the add-on's MQTT credentials.",
                reason_code,
            )
            os._exit(1)  # noqa: PLW0210 - the network thread is not the main one
        client.publish(BRIDGE_AVAILABILITY_TOPIC, ONLINE, retain=True)
        # One subscription covers every camera and every entity, current or
        # future: the command topics all share the ezviz/<serial>/<entity>/set shape.
        client.subscribe("ezviz/+/+/set")

    def on_message(_client: mqtt.Client, _userdata: Any, message: mqtt.MQTTMessage) -> None:
        telemetry.on_message(message.topic, message.payload.decode("utf-8", "replace"))

    broker = mqtt.Client(
        mqtt.CallbackAPIVersion.VERSION2,  # type: ignore[attr-defined]
        client_id=f"ezviz-bridge-telemetry-{_client_suffix()}",
    )
    broker.on_connect = on_connect
    broker.on_message = on_message
    if username:
        broker.username_pw_set(username, password)
    if args.mqtt_tls:
        # System CAs, server hostname checked: the default context paho builds.
        # Without this the broker credentials and every camera state travel in
        # cleartext to whatever host mqtt_host names.
        broker.tls_set()
        _LOGGER.info("MQTT broker connection wrapped in TLS.")
    broker.will_set(BRIDGE_AVAILABILITY_TOPIC, OFFLINE, retain=True)

    try:
        broker.connect(args.mqtt_host, args.mqtt_port)
    except OSError as err:
        _LOGGER.error(
            "Cannot reach the MQTT broker at %s:%d: %s", args.mqtt_host, args.mqtt_port, err
        )
        sys.exit(1)
    broker.loop_start()
    return broker


def _client_suffix() -> str:
    """A broker-unique suffix, so two add-on instances never collide on one broker."""
    return f"{int(time.time())}-{secrets.token_hex(4)}"


if __name__ == "__main__":
    raise SystemExit(main())
