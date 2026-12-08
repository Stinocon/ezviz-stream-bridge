"""What the telemetry process publishes on MQTT, derived from camera status.

Everything here is pure: a decoded push payload or a `Camera.status()` mapping goes
in, MQTT messages come out. The network wiring lives in `telemetry.py`; keeping the
message shapes here means they are pinned by tests against captured payloads, not
rediscovered by trial and error against a live broker.

The entity set mirrors what the official EZVIZ integration exposes for a camera,
minus the camera entity itself (Frigate and go2rtc own the video) and the PTZ
buttons: motion, battery, the alarm fields, the switches the camera reports, the
sound mode, and the diagnostics. A field the camera does not report is simply not
published -- an absent sensor is honest, an "unknown" one is not.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from pyezvizapi.constants import DeviceSwitchType, SoundMode

from . import __version__

BRIDGE_AVAILABILITY_TOPIC = "ezviz/bridge/availability"
BRIDGE_PUSH_TOPIC = "ezviz/bridge/push"
DEFAULT_DISCOVERY_PREFIX = "homeassistant"

# Payloads are the words HA's MQTT integration compares against; spelling them out
# keeps the discovery payloads and the state payloads honest about each other.
ON = "ON"
OFF = "OFF"
ONLINE = "online"
OFFLINE = "offline"

# The push channel's states, published one level up from the cameras because the
# connection is account-wide: `connected` (worker negotiated), `down` (worker
# exists but is not connected -- a start-up negotiation or a retry), `off` (no
# push at all -- the token has not migrated to the channel-99 profile),
# `failed` (the process is exiting because of the push: a fatal worker, a dead
# session, or a channel that never connected past the grace window). The
# spelling is stable: an automation can trigger on these exact words.
PUSH_CONNECTED = "connected"
PUSH_DOWN = "down"
PUSH_OFF = "off"
PUSH_FAILED = "failed"


@dataclass(frozen=True)
class Published:
    """One MQTT message the telemetry wants on the wire."""

    topic: str
    payload: str
    retain: bool = False


@dataclass(frozen=True)
class _Entity:
    """One discovered entity, before the per-camera topics are filled in.

    `status_key` is the field this entity reads in `Camera.status()`, which does
    not always carry the name the entity publishes under: the cloud calls it
    `upgrade_available` while the entity is `update_available`, `PIR_Status` in
    the API's own casing, `version` for what reads better as the firmware.
    Empty means the two names are the same.
    """

    key: str
    domain: str
    name: str
    extra: Mapping[str, Any] = field(default_factory=dict)
    status_key: str = ""

    @property
    def source(self) -> str:
        """The `Camera.status()` key this entity reads."""
        return self.status_key or self.key


# The fixed entity set, in discovery order. Every entry reads one key out of
# `Camera.status()`; the switches and the sound-mode select are appended at
# runtime because their existence depends on what the camera reports.
_ENTITIES = (
    _Entity("motion", "binary_sensor", "Motion", {"device_class": "motion"}),
    _Entity("encrypted", "binary_sensor", "Encrypted"),
    _Entity("alarm_schedules_enabled", "binary_sensor", "Alarm schedules enabled"),
    _Entity(
        "update_available",
        "binary_sensor",
        "Update available",
        status_key="upgrade_available",
    ),
    _Entity(
        "battery_level",
        "sensor",
        "Battery level",
        {"device_class": "battery", "state_class": "measurement", "unit_of_measurement": "%"},
    ),
    _Entity("pir_status", "sensor", "PIR status", status_key="PIR_Status"),
    _Entity("last_alarm_type_code", "sensor", "Last alarm type code"),
    _Entity("last_alarm_type_name", "sensor", "Last alarm type name"),
    _Entity("last_alarm_time", "sensor", "Last alarm time"),
    # No last_alarm_pic entity, on purpose: the cloud hands that URL out Hik-encrypted
    # (`hikencodepicture`, opened only by the device's verification code) and with a
    # content type no HA entity accepts -- as a sensor its 300-plus-character state
    # sat over Home Assistant's 255 limit, as an image entity the bytes never render.
    # An absent entity is honest; the alarm's type, name and time remain.
    _Entity("local_ip", "sensor", "Local IP"),
    _Entity("wan_ip", "sensor", "WAN IP"),
    _Entity("supported_channels", "sensor", "Supported channels"),
    _Entity("firmware_version", "sensor", "Firmware version", status_key="version"),
)

# The switches worth exposing: the ones the official integration exposes too, and
# that make sense to toggle from Home Assistant. Sleep mode and privacy mode are
# here because a doorbell's chime, light and privacy are exactly what one wants to
# reach without the vendor app.
_SWITCH_BY_KEY = {
    "light": DeviceSwitchType.LIGHT,
    "sound": DeviceSwitchType.SOUND,
    "infrared": DeviceSwitchType.INFRARED_LIGHT,
    "sleep": DeviceSwitchType.SLEEP,
    "privacy": DeviceSwitchType.PRIVACY,
}

# The sound modes a camera can be set to: only the three the cloud's own
# `alarm_sound` endpoint accepts (its whitelist is 0, 1, 2 -- anything else it
# refuses). CUSTOM(3) and PLAN(4) exist in the library's inventory, but offering
# them would be offering two options that fail on every command. UNKNOWN (-1) is
# a reading, not a choice, and no more belongs in a select's options than in its
# commands.
_SOUND_MODES = {mode.name: mode.value for mode in SoundMode if mode.value in (0, 1, 2)}


def alert_serial(decoded: Mapping[str, Any], serials: set[str]) -> str | None:
    """The serial this push message is about, if it is one of ours.

    The push connection is account-wide, so every device on the account talks on
    it and a message for some other camera must not wake ours. Any alert code
    counts: the official integration's motion sensor is "an alarm within the last
    60 s", whatever kind, and this keeps the two comparable.
    """
    ext = decoded.get("ext")
    if not isinstance(ext, Mapping):
        return None
    serial = ext.get("device_serial")
    if serial in serials and ext.get("alert_type_code") is not None:
        return str(serial)
    return None


def motion_should_be_off(last_alert_at: float, now: float, off_delay: float) -> bool:
    """True when the last alarm is older than the off delay.

    The boundary is inclusive so a re-arm that lands exactly on the delay counts as
    expired -- matches the official sensor's "within the window" reading, which is
    false the instant the window ends.
    """
    return now - last_alert_at >= off_delay


def availability_message(serial: str, *, online: bool) -> Published:
    """The per-camera availability, retained so a restart does not strand sensors."""
    return Published(f"ezviz/{serial}/availability", ONLINE if online else OFFLINE, retain=True)


def push_discovery_message(discovery_prefix: str = DEFAULT_DISCOVERY_PREFIX) -> Published:
    """The retained discovery for the push-channel sensor, on the bridge's own device.

    The push connection is account-wide, so this does not belong to any camera's
    device: it is one sensor on one bridge device, diagnostic category -- it is
    how the push's health reaches Home Assistant, whose only other evidence is
    this process's log. Availability is the bridge's own LWT topic: when this
    process dies the sensor reads unavailable, whatever the retained state says.

    `default_entity_id` names the contract: without it MQTT composes the id from
    the device and entity names (`sensor.ezviz_stream_bridge_push_channel`), and
    anything that promises `sensor.ezviz_bridge_push` -- a README, an automation
    -- points at an entity that never exists. The identifiers are the bridge's
    own and never a camera's serial: the cameras' devices carry only their
    serial, and one shared identifier anywhere would merge them.
    """
    config = {
        "name": "Push channel",
        "unique_id": "ezviz_bridge_push",
        "state_topic": BRIDGE_PUSH_TOPIC,
        "availability": [{"topic": BRIDGE_AVAILABILITY_TOPIC}],
        "device": {
            "identifiers": ["ezviz_bridge"],
            "name": "EZVIZ Stream Bridge",
            "manufacturer": "Stinocon",
            "model": "ezviz-stream-bridge",
            "sw_version": __version__,
        },
        "entity_category": "diagnostic",
        "default_entity_id": "sensor.ezviz_bridge_push",
    }
    return Published(
        f"{discovery_prefix}/sensor/ezviz_bridge_push/config",
        json.dumps(config, sort_keys=True),
        retain=True,
    )


def push_state_message(state: str) -> Published:
    """One push-channel state, retained so a Home Assistant restart still reads it."""
    return Published(BRIDGE_PUSH_TOPIC, state, retain=True)


def retired_discovery_messages(
    serial: str, discovery_prefix: str = DEFAULT_DISCOVERY_PREFIX
) -> list[Published]:
    """Empty retained payloads that delete discovery configs this bridge no longer owns.

    A discovery config survives on the broker after the version that published it
    is gone: it is retained, and nothing retracts it. Two generations have to be
    cleared for the alarm picture: the sensor every version up to 0.2.13
    discovered (its state never fit in Home Assistant) and the image 0.2.14 did
    (the cloud's Hik-encrypted bytes never render). Published once per camera at
    startup; on a broker that never saw a config, an empty retained payload is a
    no-op.
    """
    return [
        Published(
            f"{discovery_prefix}/{domain}/ezviz_{serial}_last_alarm_pic/config",
            "",
            retain=True,
        )
        for domain in ("sensor", "image")
    ]


def retired_camera_messages(
    serial: str, discovery_prefix: str = DEFAULT_DISCOVERY_PREFIX
) -> list[Published]:
    """Everything that removes a camera Home Assistant no longer owns: the full retirement.

    A camera deleted from the options leaves its retained discovery configs and its
    retained `online` availability on the broker: without this, the device stays
    in Home Assistant, available, with frozen states, indefinitely. The topics are
    a superset of everything discovery ever published for the serial -- the fixed
    entities, the switches, the sound mode, both generations of the alarm picture
    -- because the entity set a camera discovered depended on what it reported,
    which this cannot know. An empty retained payload on a topic nobody owns is a
    no-op; a missed one is a ghost entity.
    """
    domains_and_keys = [(entity.domain, entity.key) for entity in _ENTITIES]
    domains_and_keys += [("switch", key) for key in _SWITCH_BY_KEY]
    domains_and_keys.append(("select", "alarm_sound_mod"))
    domains_and_keys += [("sensor", "last_alarm_pic"), ("image", "last_alarm_pic")]
    messages = [
        Published(
            f"{discovery_prefix}/{domain}/ezviz_{serial}_{key}/config", "", retain=True
        )
        for domain, key in domains_and_keys
    ]
    messages.append(availability_message(serial, online=False))
    return messages


def switch_command(key: str, payload: str) -> tuple[DeviceSwitchType, bool] | None:
    """Turn an MQTT command into the switch it sets and the state it asks for."""
    switch = _SWITCH_BY_KEY.get(key)
    if switch is None:
        return None
    if payload == ON:
        return switch, True
    if payload == OFF:
        return switch, False
    return None


def sound_mode_command(payload: str) -> int | None:
    """Turn a select command into the sound-mode code the camera API wants."""
    return _SOUND_MODES.get(payload)


def discovery_messages(
    status: Mapping[str, Any], discovery_prefix: str = DEFAULT_DISCOVERY_PREFIX
) -> list[Published]:
    """The retained discovery messages for one camera, one per entity.

    Published on every poll: idempotent on the broker, and a camera whose feature
    set changes (a firmware update that adds a switch) is then discovered without
    a restart or a manual re-arm of anything.
    """
    serial = str(status["serial"])
    device = _device_block(status)
    entities: list[_Entity] = []

    for entity in _ENTITIES:
        # Motion is always discovered: it is timing-driven, not a status field, so
        # there is no "does this camera report it" to ask. A sensor for any other
        # field the camera does not report would sit on "unknown" forever;
        # discovering only what exists keeps the device page truthful.
        if entity.key == "motion" or entity.source in status:
            entities.append(entity)

    for key, switch in _SWITCH_BY_KEY.items():
        if switch.value in (status.get("switches") or {}):
            entities.append(_Entity(key, "switch", key.capitalize()))

    if "alarm_sound_mod" in status:
        entities.append(_Entity("alarm_sound_mod", "select", "Alarm sound mode"))

    messages = []
    for entity in entities:
        config: dict[str, Any] = {
            "name": entity.name,
            "unique_id": f"ezviz_{serial}_{entity.key}",
            "state_topic": f"ezviz/{serial}/{entity.key}",
            # Two availabilities: the bridge's LWT covers a hard kill, the per-camera
            # topic covers the cloud losing just this one camera.
            "availability": [
                {"topic": BRIDGE_AVAILABILITY_TOPIC},
                {"topic": f"ezviz/{serial}/availability"},
            ],
            "device": device,
            **dict(entity.extra),
        }
        if entity.domain in {"binary_sensor", "switch"}:
            config["payload_on"] = ON
            config["payload_off"] = OFF
        if entity.domain in {"switch", "select"}:
            config["command_topic"] = f"ezviz/{serial}/{entity.key}/set"
        if entity.domain == "select":
            config["options"] = list(_SOUND_MODES)
        messages.append(
            Published(
                f"{discovery_prefix}/{entity.domain}/ezviz_{serial}_{entity.key}/config",
                json.dumps(config, sort_keys=True),
                retain=True,
            )
        )
    return messages


def state_messages(status: Mapping[str, Any], *, motion_active: bool) -> list[Published]:
    """The state messages for one camera, published after a poll or a push.

    Motion is passed separately because it is timing-driven, not a status field:
    a poll that sees the alarm already old would otherwise read "off" while the
    push-driven window is still open.
    """
    serial = str(status["serial"])
    topics: dict[str, str] = {"motion": ON if motion_active else OFF}

    for entity in _ENTITIES:
        if entity.key == "motion" or entity.source not in status:
            continue
        value = status[entity.source]
        if value is None or value == "":
            continue
        topics[entity.key] = _payload(value)
    if "alarm_sound_mod" in status:
        mode = str(status["alarm_sound_mod"])
        # A reading the select cannot represent -- the library's UNKNOWN, or an
        # inventory mode the cloud's whitelist refuses -- is not published at
        # all: a select state outside its own options makes Home Assistant
        # warn on every poll, and an absent state says "unknown" more honestly
        # than a wrong one.
        if mode in _SOUND_MODES:
            topics["alarm_sound_mod"] = mode

    switches = status.get("switches") or {}
    for key, switch in _SWITCH_BY_KEY.items():
        if switch.value in switches:
            topics[key] = ON if switches[switch.value] else OFF

    return [Published(f"ezviz/{serial}/{topic}", payload) for topic, payload in topics.items()]


def _payload(value: Any) -> str:
    """One status value as the payload HA expects: ON/OFF for booleans, text else."""
    if value is True:
        return ON
    if value is False:
        return OFF
    return str(value)


def _device_block(status: Mapping[str, Any]) -> dict[str, Any]:
    """The MQTT discovery device block: one device per camera serial, all entities in it.

    The serial is the whole identifier list. Home Assistant merges devices on ANY
    matching identifier, so one identifier shared by every camera folds the whole
    account into a single device -- its name, model and entity list whichever
    camera the registry happened to process first. Nothing bridge-wide belongs
    here; the push-channel sensor has a device of its own.
    """
    infos = status.get("deviceInfos")
    infos = infos if isinstance(infos, Mapping) else {}
    return {
        "identifiers": [str(status["serial"])],
        "name": str(infos.get("name") or status.get("name") or status["serial"]),
        "manufacturer": "EZVIZ",
        "model": str(infos.get("deviceType") or ""),
    }
