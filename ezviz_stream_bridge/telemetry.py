"""Telemetry process: camera status and alarms, published to a local MQTT broker.

The video path (a proxy per camera) never touches this: telemetry is a separate
process the supervisor keeps alive the same way, so a crash here costs a minute of
battery updates, not the streams. What it does:

- one MQTT connection to the *local* broker, with Home Assistant discovery for
  every camera, so entities appear on their own and the official EZVIZ
  integration can be dropped;
- one push connection to the EZVIZ cloud for alarms in real time, because a
  battery camera cannot be polled for them -- it is asleep;
- one status poll per interval, because the push only carries alarms: battery,
  switches and the rest still need asking for.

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

# The EZVIZ push server closes the connection about every keepalive (60 s) and
# paho reconnects on its own; the official integration ran for years on that
# rhythm. A health check that exits on the first drop would restart the process
# every minute -- and every exit unregisters the push on the way out. A
# connection that stays down this long is genuinely dead (the library's own
# stop() on a malformed payload never reconnects), and that is the only case
# worth a restart for.
PUSH_DOWN_EXIT_AFTER = 120.0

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
        self._commands: queue.Queue[tuple[str, Callable[[CloudCameras], Any]]] = queue.Queue()

    def start(self) -> None:
        """Poll every camera once, so the broker has something to say at once."""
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
        self._publish(
            discovery_messages(status, discovery_prefix=self._discovery_prefix)
        )
        self._publish(state_messages(status, motion_active=motion_active))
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

    telemetry.start()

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

    The push connection gets a grace window because the server cuts it about
    every keepalive and paho reconnects on its own -- the official integration
    ran for years on that rhythm. The local broker reconnects by itself too, so
    a gap there costs only the publishes of that second and a warning.
    """
    stopping = False
    broker_warned = False
    push_down_since: float | None = None

    def _on_signal(signum: int, _frame: Any) -> None:
        nonlocal stopping
        stopping = True

    for received in (signal.SIGTERM, signal.SIGINT):
        signal.signal(received, _on_signal)

    exit_code = 0
    while not stopping:
        # A drop that STAYS down is a death (the library's own stop() on a
        # payload it cannot decode never reconnects), and then the supervisor
        # restarts the process, which registers the push again.
        was_down = push_down_since is not None
        push_down_since, push_is_dead = _push_health(
            _push_connected(push), push_down_since, time.monotonic()
        )
        if push_down_since is not None and not was_down:
            # One line per drop, not one per second: the rhythm is normal, the
            # line is there so a log without it means the connection held.
            _LOGGER.warning("The EZVIZ push connection dropped: waiting for its reconnect.")
        if push_is_dead:
            _LOGGER.error(
                "The EZVIZ push connection has been down for %.0fs: restarting the telemetry.",
                PUSH_DOWN_EXIT_AFTER,
            )
            exit_code = 1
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

    # A clean stop tells the broker so entities do not linger "available" behind
    # a process that is gone; the last will covers the unclean case.
    for serial in telemetry.serials:
        broker.publish(f"ezviz/{serial}/availability", OFFLINE, retain=True)
    broker.publish(BRIDGE_AVAILABILITY_TOPIC, OFFLINE, retain=True)
    broker.loop_stop()
    broker.disconnect()
    push.stop()
    return exit_code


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
