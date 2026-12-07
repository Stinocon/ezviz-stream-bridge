"""Telemetry process: camera status and alarms, published to a local MQTT broker.

The video path (a proxy per camera) never touches this: telemetry is a separate
process the supervisor keeps alive the same way, so a crash here costs a minute of
battery updates, not the streams. What it does:

- one MQTT connection to the *local* broker, with Home Assistant discovery for
  every camera, so entities appear on their own and the official EZVIZ
  integration can be dropped;
- one push connection to the EZVIZ cloud for alarms in real time, for the day
  that channel delivers -- on this account it has not yet (Finding 13), and the
  loop re-registers it every cut to keep it ready;
- one status poll per interval: battery, switches and the rest, and the motion
  itself -- the status carries `Motion_Trigger`, the same sixty-second-fresh
  signal the official integration's sensor ran on. An interval at or under
  sixty seconds catches every alarm; thirty gives the motion the latency that
  sensor always had.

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
import queue
import signal
import sys
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import paho.mqtt.client as mqtt
from pyezvizapi.client import EzvizClient

from . import __version__
from .config import (
    DEFAULT_REGION,
    MOTION_OFF_DELAY_DEFAULT,
    TELEMETRY_POLL_INTERVAL_DEFAULT,
)
from .device_adapter import CloudCameras
from .log import configure_logging
from .telemetry_model import (
    BRIDGE_AVAILABILITY_TOPIC,
    DEFAULT_DISCOVERY_PREFIX,
    OFF,
    OFFLINE,
    ON,
    ONLINE,
    Published,
    alert_serial,
    availability_message,
    discovery_messages,
    motion_should_be_off,
    retired_discovery_messages,
    sound_mode_command,
    state_messages,
    switch_command,
)
from .token import SESSION_REJECTED_EXIT, read_token_file, session_rejected

_LOGGER = logging.getLogger(__name__)

# The loop wakes this often. Motion expiry is timed against it, so a large value
# would let the motion entity linger past its delay; a small one costs nothing.
TICK_SECONDS = 1.0

# A push asks for one immediate status pass, to refresh the alarm fields; a burst
# of pushes seconds apart must not turn that into one pass per second. Within
# this window only the first push asks.
PUSH_POLL_DEBOUNCE = 10.0

# The EZVIZ push server closes the connection about every keepalive (60 s), and
# on this account the channel has never delivered an alarm in any state tried
# (docs/investigation.md, Finding 13). The loop still re-registers at every
# cut: the connection stays registered and healthy for the day the channel
# starts delivering, and a re-registration is also the only recovery from the
# library's own stop() on a payload it cannot decode. A connection that stays
# down this long is genuinely dead -- every re-registration attempt is failing,
# and the process restart is the only fix. The window is a minimum: an attempt
# in flight can hold the loop past it for as long as its cloud calls take.
PUSH_DOWN_EXIT_AFTER = 120.0

# One re-registration attempt costs a stop and two cloud calls, and its
# connection comes up asynchronously. The loop waits this long before judging an
# attempt and trying another, so a slow handshake is not double-registered away.
PUSH_REREGISTER_SETTLE = 10.0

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
        # Serial -> the alarm time whose picture was last published. The cloud
        # re-signs the picture URL on every read, so the URL can't tell a new
        # picture from a re-signed old one; the alarm time can.
        self._published_alarm_time: dict[str, str] = {}
        self._next_poll_at = 0.0
        self._last_push_poll_at = -PUSH_POLL_DEBOUNCE
        self._poll_soon = False
        # Commands validated on the broker's thread, applied on the main thread.
        self._commands: queue.Queue[tuple[str, Callable[[CloudCameras], Any]]] = queue.Queue()

    def start(self) -> None:
        """Retire discovery this bridge no longer owns, then poll every camera once,
        so the broker has something to say at once."""
        for serial in sorted(self.serials):
            self._publish(
                retired_discovery_messages(serial, discovery_prefix=self._discovery_prefix)
            )
        self._poll_all()

    def on_push(self, decoded: Mapping[str, Any]) -> None:
        """A push arrived from the EZVIZ cloud.

        Runs on the push client's network thread, so it stays cheap: mark, publish
        the motion ON, ask for one status pass, and let the loop do the rest.
        """
        serial = alert_serial(decoded, self.serials)
        if serial is None:
            return
        now = self._now()
        self._last_alert_at[serial] = now
        if now - self._last_push_poll_at >= PUSH_POLL_DEBOUNCE:
            # One immediate pass refreshes the alarm fields; further pushes in
            # the same burst only keep the motion window open.
            self._last_push_poll_at = now
            self._poll_soon = True
        # A push is a camera that can talk, so it is online even before the poll.
        self._publish(
            [
                Published(f"ezviz/{serial}/motion", ON),
                availability_message(serial, online=True),
            ]
        )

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
            self._commands.put((serial, lambda c: c.set_switch(serial, switch_type, enable)))
            return

        if key == "alarm_sound_mod":
            code = sound_mode_command(command)
            if code is not None:
                self._commands.put((serial, lambda c: c.set_sound_mode(serial, code)))
                return

        _LOGGER.warning("Ignored a command I cannot run: %s <- %r", topic, payload)

    def tick(self) -> None:
        """One pass of the loop: apply commands, expire motions, poll when due."""
        self._apply_commands()
        self._expire_motion()
        now = self._now()
        if self._poll_soon or now >= self._next_poll_at:
            self._poll_soon = False
            self._poll_all()

    def _apply_commands(self) -> None:
        """Run what the broker thread queued, oldest first."""
        while True:
            try:
                serial, action = self._commands.get_nowait()
            except queue.Empty:
                return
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

        The mapping is snapshotted and re-checked before each deletion: `on_push`
        may re-arm a serial on its own thread while this runs, and a serial that
        was refreshed must not lose its fresh timestamp to an expiry computed
        from the old one.
        """
        now = self._now()
        for serial, alerted_at in list(self._last_alert_at.items()):
            if self._last_alert_at.get(serial) != alerted_at:
                continue  # re-armed by a push in the meantime
            if not motion_should_be_off(alerted_at, now, self._motion_off_delay):
                continue
            del self._last_alert_at[serial]
            # Not retained: a restart must not inherit a motion that may be
            # minutes old -- the official integration's sensor is equally
            # worthless after a gap, but here the gap is visible instead of
            # hidden in a stale "on".
            self._publish([Published(f"ezviz/{serial}/motion", OFF)])

    def _poll_all(self) -> None:
        """One status pass: one account fetch, every camera out of it."""
        try:
            statuses = self._client.status_all(self.serials)
        except Exception as err:  # noqa: BLE001
            if session_rejected(err):
                # The caller (the process loop) exits on this, and the supervisor
                # renews the session; swallowing it here would publish every
                # camera offline forever with a healthy-looking process.
                raise
            _LOGGER.warning("The status poll failed (%s).", err)
            statuses = dict.fromkeys(self.serials)
        for serial in sorted(self.serials):
            self._publish_status(serial, statuses.get(serial))
        self._next_poll_at = self._now() + self._poll_interval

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
            if age is None or not isinstance(age, (int, float)) or age < 0:
                self._last_alert_at[serial] = self._now()
                motion_active = True
            elif age <= self._motion_off_delay:
                self._last_alert_at[serial] = self._now() - age
                motion_active = True
        # The alarm picture is published only when its alarm is new; see
        # `state_messages` for why the URL itself can't decide that.
        alarm_time = status.get("last_alarm_time")
        alarm_pic_new = alarm_time is not None and alarm_time != self._published_alarm_time.get(
            serial
        )
        if alarm_pic_new:
            self._published_alarm_time[serial] = str(alarm_time)
        self._publish(
            discovery_messages(status, discovery_prefix=self._discovery_prefix)
        )
        self._publish(
            state_messages(
                status, motion_active=motion_active, alarm_pic_new=alarm_pic_new
            )
        )
        self._publish([availability_message(serial, online=True)])


class _BrokerPublish:
    """Turns `Published` messages into paho publishes on one client."""

    def __init__(self, client: mqtt.Client) -> None:
        self._client = client

    def __call__(self, messages: list[Published]) -> None:
        for message in messages:
            self._client.publish(message.topic, message.payload, retain=message.retain)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="ezviz-stream-bridge-telemetry",
        description="Publish EZVIZ camera status and alarms to a local MQTT broker.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--serial", action="append", required=True, dest="serials")
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--region", default=DEFAULT_REGION)
    parser.add_argument("--log-level", default="info")
    parser.add_argument("--mqtt-host", required=True)
    parser.add_argument("--mqtt-port", type=int, default=1883)
    parser.add_argument(
        "--mqtt-credentials-file",
        type=Path,
        help="JSON file with the broker's username and password, when the broker wants them",
    )
    parser.add_argument("--discovery-prefix", default=DEFAULT_DISCOVERY_PREFIX)
    parser.add_argument("--poll-interval", type=float, default=TELEMETRY_POLL_INTERVAL_DEFAULT)
    parser.add_argument("--motion-off-delay", type=float, default=MOTION_OFF_DELAY_DEFAULT)
    return parser.parse_args(argv)


def _read_credentials(path: Path | None) -> tuple[str, str]:
    """The broker credentials out of their file, or two empty strings.

    A file and not a command-line flag, for the same reason the session token is
    a file: a flag is world-readable in the process table for the life of the
    process, and this credential opens the very topics that control the camera.
    """
    if path is None:
        return "", ""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as err:
        _LOGGER.error("Cannot read the MQTT credentials file %s: %s", path, err)
        sys.exit(1)
    return str(data.get("username") or ""), str(data.get("password") or "")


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

    client = EzvizClient(token=dict(token), url=args.region)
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

    _LOGGER.info(
        "Telemetry up: %d camera(s), pushing alarms to %s:%d, polling every %.0fs.",
        len(telemetry.serials),
        args.mqtt_host,
        args.mqtt_port,
        args.poll_interval,
    )

    return _run_until_stopped(telemetry, broker, push)


def _run_until_stopped(
    telemetry: Telemetry, broker: mqtt.Client, push: Any
) -> int:
    """The main loop: one pass a second, stopped by a signal or a real failure.

    The push connection is re-registered at every cut, because a reconnected
    session does not deliver. The settle window keeps one attempt from colliding
    with the next, and a drop that survives all attempts past the grace window
    is a death: the process restart, which re-registers from scratch, is the
    only fix left. The local broker reconnects by itself, so a gap there costs
    only the publishes of that second and a warning.
    """
    stopping = False
    broker_warned = False
    push_down_since: float | None = None
    settle_until = 0.0

    def _on_signal(signum: int, _frame: Any) -> None:
        nonlocal stopping
        stopping = True

    for received in (signal.SIGTERM, signal.SIGINT):
        signal.signal(received, _on_signal)

    exit_code = 0
    while not stopping:
        now = time.monotonic()
        was_down = push_down_since is not None
        push_down_since, push_is_dead = _push_health(
            _push_connected(push), push_down_since, now
        )
        if push_down_since is not None and not was_down:
            # One line per drop, not one per second: the rhythm is normal, the
            # line is there so a log without it means the connection held.
            _LOGGER.warning("The EZVIZ push connection dropped: re-registering.")
        if push_is_dead:
            # The death is decided before another attempt: a final blocked
            # re-registration would only delay the restart this exit asks for.
            _LOGGER.error(
                "The EZVIZ push connection has been down for %.0fs: restarting the telemetry.",
                PUSH_DOWN_EXIT_AFTER,
            )
            exit_code = 1
            break
        if push_down_since is not None and not stopping:
            # No attempts once a stop was asked for: the calls block the main
            # thread, and the supervisor's shutdown grace is shorter than they
            # can take. An attempt already in flight when the signal lands can
            # still overrun it -- that much is inherent to the thread model.
            settle_until, session_exit = _push_recovery(
                push, now, settle_until
            )
            if session_exit is not None:
                exit_code = session_exit
                break

        if not broker.is_connected():
            if not broker_warned:
                _LOGGER.warning("The MQTT broker connection is down; retrying.")
                broker_warned = True
        else:
            broker_warned = False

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
    stop is best-effort by design: the server has usually already cut us off,
    and its stop endpoint hangs up mid-request. The broker is told first, so a
    failure there costs nothing but the unregistration -- which the next
    registration replaces anyway. It must never raise: the caller's exit code
    is the supervisor's contract (a rejected session demands a fresh login; a
    dead push, a restart), and a goodbye is not worth rewriting it.
    """
    for serial in telemetry.serials:
        broker.publish(f"ezviz/{serial}/availability", OFFLINE, retain=True)
    broker.publish(BRIDGE_AVAILABILITY_TOPIC, OFFLINE, retain=True)
    broker.loop_stop()
    broker.disconnect()
    try:
        push.stop()
    except Exception as err:  # noqa: BLE001 - the exit code outranks the goodbye
        _LOGGER.debug("The push stop on shutdown failed (%s); exiting anyway.", err)


def _push_health(
    connected: bool, down_since: float | None, now: float
) -> tuple[float | None, bool]:
    """One pass of the push health decision: the new clock, and whether to exit.

    A drop starts the clock but exits nothing -- the reconnect is usually a
    second away. A drop that is still down past PUSH_DOWN_EXIT_AFTER is a death:
    nothing reconnects it, and the process restart (which re-registers the
    push) is the only fix. A reconnect anywhere resets the clock.
    """
    if connected:
        return None, False
    if down_since is None:
        return now, False
    return down_since, (now - down_since) >= PUSH_DOWN_EXIT_AFTER


def _push_recovery(
    push: Any, now: float, settle_until: float
) -> tuple[float, int | None]:
    """One pass of the push recovery: re-register when due, or wait out a
    fresh attempt's settle window.

    Returns the new settle deadline and the exit code a rejected session
    demands (None = keep running). A failed re-registration is retried on the
    same settle rhythm: the grace window in the health check, not this
    function, decides when the failures have gone on long enough.
    """
    if now < settle_until:
        return settle_until, None
    try:
        _reregister_push(push)
    except Exception as err:  # noqa: BLE001 - the loop retries or exits
        if session_rejected(err):
            _LOGGER.warning("The EZVIZ session expired: exiting for a fresh login.")
            return settle_until, SESSION_REJECTED_EXIT
        _LOGGER.warning("The EZVIZ push re-registration failed (%s); retrying.", err)
    return now + PUSH_REREGISTER_SETTLE, None


def _reregister_push(push: Any) -> None:
    """Re-register a cut push session: stop the old one, register a fresh one.

    The channel has not delivered on this account in any state tried (Finding
    13), so this is not a delivery fix -- it is upkeep: the session stays
    freshly registered and healthy for the day the server starts serving it,
    and a fresh registration is also the only recovery from the library's own
    stop() on a payload it cannot decode. The stop must run even though it
    usually fails: it joins the old paho loop thread, and it is the only
    server-side unregistration the old registration ever gets -- without it,
    one zombie registration per cut would pile up at the server. Failures of
    the fresh registration travel up: the loop retries inside the grace window
    and exits past it.
    """
    try:
        push.stop()
    except Exception as err:  # noqa: BLE001 - the stop endpoint hangs up on a cut session
        _LOGGER.debug("The push stop before re-registration failed (%s); continuing.", err)
    push.connect()


def _push_connected(push: Any) -> bool:
    """Whether the EZVIZ push connection is carrying messages.

    pyezvizapi's MQTTClient has no `is_connected` of its own: the live connection
    is its `mqtt_client` attribute, None until `connect()` builds it. Reading
    through both is what keeps the loop's first pass from crashing -- and what
    notices the stop() the library calls on a payload it cannot decode, which is
    the one way the push dies with no exception and no reconnect.
    """
    paho_client = getattr(push, "mqtt_client", None)
    return paho_client is not None and bool(paho_client.is_connected())


def _connect_push(client: EzvizClient, telemetry: Telemetry) -> Any:
    """Register and connect the EZVIZ push channel, or say why it cannot be had."""
    try:
        push = client.get_mqtt_client(on_message_callback=telemetry.on_push)
        push.connect()
    except Exception as err:  # noqa: BLE001 - reported to the supervisor, which retries
        if session_rejected(err):
            sys.exit(SESSION_REJECTED_EXIT)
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
        _reason_code: Any,
        _properties: Any,
    ) -> None:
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
    return f"{int(time.time())}-{id(object()) & 0xFFFF:x}"


if __name__ == "__main__":
    raise SystemExit(main())
